"""Hybrid execution (III-A, III-D and Appendix B) plus durable production receipts."""

import json

from .bank import new_id
from .compiler import contract
from .contracts import digest, dump, nonblank, require


class Executor:
    """Each initial request or resume owns one idempotent, crash-recoverable segment."""

    def __init__(self, bank, emit):
        self.bank, self.db, self.emit = bank, bank.db, emit

    def run(self, name, session, value, run_id=None):
        nonblank(session, "session_id")
        run_id = new_id() if run_id is None else nonblank(run_id, "run_id")
        with self.bank.lock():
            plan = self.bank.head(name)
            state = dict(name=name, session=session, version=plan["version"], run_id=run_id,
                         index=0, values={"input": value}, steps=[])
            key = digest(["run", session, run_id])
            request = digest([name, plan["version"], value])
            return self._segment(plan, key, request, state)

    def resume(self, name, session, checkpoint, value=None, *, asset_id=None):
        with self.bank.lock():
            plan = self.bank.head(name)
            state = self.bank.trace(checkpoint, session)
            if state["name"] != name or state["version"] != plan["version"]:
                raise ValueError("checkpoint belongs to a different skill or stale version")
            if state["status"] != "needs_agent":
                raise ValueError("trace has no pending operation")
            key = digest(["resume", session, checkpoint])
            request = digest([value, asset_id])
            return self._segment(plan, key, request, state, checkpoint, value, asset_id)

    def _segment(self, plan, key, request, state, parent=None, value=None, asset_id=None):
        existing = self.db.execute("SELECT * FROM segments WHERE id=?", (key,)).fetchone()
        if existing:
            if existing["request"] != request:
                raise ValueError("run_id or checkpoint already used for another request")
            if existing["receipt"]:
                return json.loads(existing["receipt"])
            state = json.loads(existing["state"])
        else:
            if parent:
                self._supply(plan, state, value, asset_id)
            reconcile = state.pop("reconcile", False)
            with self.db:
                self.db.execute("INSERT INTO segments VALUES(?,?,?,NULL)", (key, request, dump(state)))
                if parent:
                    self.db.execute("UPDATE traces SET resumed=1 WHERE id=?", (parent,))
                    if reconcile:
                        self.db.execute("UPDATE effects SET status='reconciled',receipt=? WHERE segment=? AND step=?",
                                        (dump(value), state["segment"], state["steps"][-1]["op_id"]))
        state["segment"] = key
        try:
            require(state["values"]["input"], plan["input_type"])
        except ValueError as exc:
            state.update(status="failed", error=str(exc))
            return self._finish(state)
        while state["index"] < len(plan["operations"]):
            step = plan["operations"][state["index"]]
            op = contract(step)
            args = op.bound(state["values"])
            choice = state.get("choice")
            orphan = self.db.execute("SELECT * FROM effects WHERE segment=? AND step=?",
                                     (key, op.op_id)).fetchone()
            if orphan:
                return self._pause(state, step, args, "interrupted after effect start", "program",
                                   asset=choice or step.get("assets", [None])[0], unknown=True)
            if op.mode == "agent_guided" and not choice and not step.get("assets"):
                return self._pause(state, step, args, step.get("reason", "agent judgment required"), "guidance")
            try:
                valid = self.bank.eligible(op, args, references=step["assets"])
            except (ValueError, OSError) as exc:
                return self._pause(state, step, args, str(exc), "preconditions")
            if not valid or (choice and choice not in valid):
                return self._pause(state, step, args, "inapplicable certificate or environment", "program")
            if len(valid) > 1 and not choice:
                return self._pause(state, step, args, "choose an eligible asset or supply an output",
                                   "selection", choices=list(valid))
            asset = choice or next(iter(valid))
            if op.effectful:
                self._begin_effect(key, op.op_id, args)
            try:
                output = self.bank.runner.invoke(op, valid[asset], args)
            except (ValueError, OSError, TimeoutError, KeyboardInterrupt) as exc:
                if isinstance(exc, KeyboardInterrupt) and not op.effectful:
                    raise
                return self._pause(state, step, args, str(exc) or "interrupted", "program",
                                   asset=asset, unknown=op.effectful)
            state.pop("choice", None)
            state["values"][op.op_id] = output
            state["steps"].append(dict(op_id=op.op_id, mode="programmatic", args=args, bind=op.bind,
                                       asset=asset, output=output, checked=True))
            state["index"] += 1
            with self.db:
                if op.effectful:
                    self.db.execute("UPDATE effects SET status='complete',receipt=? WHERE segment=? AND step=?",
                                    (dump(output), key, op.op_id))
                self.db.execute("UPDATE implementations SET uses=uses+1, successes=successes+1, active=1 WHERE id=?",
                                (asset,))
                self.db.execute("UPDATE segments SET state=? WHERE id=?", (dump(state), key))
        state.update(status="complete", output=state["steps"][-1]["output"])
        return self._finish(state)

    def _begin_effect(self, key, step, args):
        with self.db:
            self.db.execute("INSERT INTO effects VALUES(?,?,?,'started',NULL)", (key, step, digest(args)))

    def _supply(self, plan, state, value, asset):
        pending = state.pop("pending")
        op = contract(plan["operations"][state["index"]])
        if asset is not None:
            if asset not in pending.get("choices", []) or value is not None:
                raise ValueError("supply only a listed eligible asset")
            state["choice"] = asset
            return
        require(value, op.output_type)
        args = pending["args"]
        checked = bool(op.check and not pending.get("unchecked"))
        if checked:
            self.bank.runner.call(op, "resume", args=args, value=value)
        state.pop("choice", None)
        reconciled = pending.get("effect_outcome") == "unknown"
        if op.effectful:
            state["reconcile"] = True
        state["steps"].append(dict(op_id=op.op_id, mode="agent_guided", args=args, bind=op.bind,
                                   output=value, checked=checked, reconciled=reconciled))
        state["values"][op.op_id] = value
        state["index"] += 1

    def _pause(self, state, step, args, reason, component, *, asset=None, unknown=False, choices=None):
        op = contract(step)
        pending = dict(step=op.op_id, guidance=op.guidance, args=args, expected=op.postconditions,
                       output_type=op.output_type, diagnostic=reason, component=component,
                       effectful=op.effectful)
        if step.get("unchecked"):
            pending["unchecked"] = True
        if choices:
            pending["choices"] = choices
        if unknown:
            pending.update(effect_outcome="unknown",
                           recovery="Inspect actual state. Resume with the observed output. Do not repeat the effect.")
        elif op.effectful and not choices:
            self._begin_effect(state["segment"], op.op_id, args)
        if component not in ("guidance", "selection") or step.get("reason"):
            state["steps"].append(dict(op_id=op.op_id, mode=op.mode, args=args, bind=op.bind,
                                       asset=asset, checked=False, error=reason, component=component))
        state.update(status="needs_agent", pending=pending)
        return self._finish(state, failed_asset=asset)

    def _finish(self, state, failed_asset=None):
        trace_id = new_id()
        status = state["status"]
        receipt = {k: state[k] for k in ("name", "version", "status", "run_id", "output", "error") if k in state}
        receipt.update(trace_id=trace_id, program_steps=sum(bool(s.get("asset")) for s in state["steps"]),
                       agent_steps=sum(s["mode"] == "agent_guided" and "output" in s for s in state["steps"]))
        if status == "needs_agent":
            receipt.update(checkpoint=trace_id, **state["pending"])
        summary = receipt.get("diagnostic", receipt.get("error", "All steps completed"))
        with self.db:
            if failed_asset:
                self.db.execute("UPDATE implementations SET uses=uses+1, active=0 WHERE id=?", (failed_asset,))
            self.db.execute("INSERT INTO traces VALUES(?,?,?,?,?,?,?,0)",
                            (trace_id, state["session"], state["name"], state["version"], state["run_id"],
                             status, dump(state)))
            self.db.execute("UPDATE segments SET receipt=? WHERE id=?", (dump(receipt), state["segment"]))
            pending = state.get("pending", {})
            if status != "needs_agent" or pending.get("component") in ("program", "preconditions"):
                situation = state["name"] + " input " + dump(state["values"]["input"])[:600]
                actual = ("Observed output " + dump(state["output"])[:600]) if status == "complete" else summary
                detail = dict(status=status, version=state["version"], name=state["name"],
                              component=pending.get("component"), step=pending.get("step"),
                              effectful=pending.get("effectful", False))
                self.db.execute("INSERT INTO experiences(id,situation,actual,detail) VALUES(?,?,?,?)",
                                (trace_id, situation, actual, dump(detail)))
        self.emit("skill_executed", skill_name=state["name"], version=state["version"],
                  run_id=state["run_id"], status=status, program_steps=receipt["program_steps"],
                  agent_steps=receipt["agent_steps"], trace_id=trace_id, summary=summary[:240])
        return receipt
