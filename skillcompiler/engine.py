"""Standalone facade for the five components of Yang et al., Section III-A."""

from contextlib import contextmanager
from dataclasses import asdict
import logging
from pathlib import Path
import re
import tempfile

from .bank import Bank, new_id
from .compiler import Model, Programmer, TaskAnalyzer, contract, object_reply
from .contracts import OperationContract, digest, dump, nonblank, validate_dag
from .executor import Executor
from .gate import Gate

OPTIMIZE = """Diagnose only this failed operation from its trace and observed feedback.
Return one JSON object {"component":"preconditions|bind|guidance|program","value":...}.
For program omit value to request fresh validated code. For bind use the entire
ordered source list. For guidance or preconditions return the new text.
Leave every other field and successful operation unchanged."""


class SkillCompiler:
    """Use with a profile-local database path and an optional (purpose, system, text) model."""

    def __init__(self, database, model=None, *, emit=None, timeout=2):
        self.bank = Bank(database, timeout)
        self.model = Model(model)
        self._emit = emit
        self.analyzer = TaskAnalyzer(self.bank, self.model)
        self.programmer = Programmer(self.bank, self.model)
        self.executor = Executor(self.bank, self.emit)
        self.gate = Gate(self)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.bank.close()

    @contextmanager
    def evaluation(self):
        """Appendix C. Use a fresh scratch copy per fixed-bank task/repetition.

        No training updates, artifacts, events or run receipts flow back to
        the source profile. Reuse the same unmodified source across trials.
        """
        with tempfile.TemporaryDirectory(dir=self.bank.directory) as scratch:
            with SkillCompiler(Path(scratch) / "assets.sqlite3", timeout=self.bank.runner.timeout) as trial:
                with trial.bank.db as db:
                    self.bank.db.backup(db)
                    for table in ("segments", "traces", "effects", "observations"):
                        db.execute("DELETE FROM " + table)
                yield trial

    def emit(self, event, **payload):
        if self._emit:
            try:
                self._emit(event, payload)
            except Exception:
                logging.getLogger(__name__).warning("Could not deliver %s", event)

    def build(self, name, content, version, description, when_to_use):
        kind, ops = self.analyzer.analyze(content)
        return dict(name=name, version=version, description=description or name, when_to_use=when_to_use,
                    content=content, input_type=kind, operations=[self.programmer.compile(op) for op in ops])

    def compile(self, name, content, *, version=None, description="", when_to_use=""):
        """Build a runnable candidate. Adopted heads can change only through Gate."""
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or len(name) > 48:
            raise ValueError("use a lowercase hyphenated skill name up to 48 characters")
        if isinstance(content, dict):
            key = "operations" if "operations" in content else "steps"
            if isinstance(content.get(key), list):
                content = {**content, key: [asdict(op) if isinstance(op, OperationContract) else op
                                            for op in content[key]]}
        current = self.bank.current(name)
        if current:
            if current["content"] == content and version in (None, current["version"]):
                return current
            if current["adopted"]:
                raise ValueError("use skill_propose to revise an adopted skill")
        if version is None:
            version = new_id()
        nonblank(version, "version")
        if self.bank.db.execute("SELECT 1 FROM versions WHERE name=? AND version=?", (name, version)).fetchone():
            raise ValueError("version already assigned")
        plan = self.build(name, content, version, description, when_to_use)
        self.bank.publish(plan, current["version"] if current else None)
        return dict(plan, adopted=False)

    def run(self, name, session_id, value, run_id=None):
        return self.executor.run(name, session_id, value, run_id)

    def resume(self, name, session_id, checkpoint, value=None, *, asset_id=None):
        return self.executor.resume(name, session_id, checkpoint, value, asset_id=asset_id)

    def propose(self, *args, **kwargs):
        return self.gate.propose(*args, **kwargs)

    def repair(self, name, session_id, trace_id, feedback, step=None):
        """III-D1 and Appendix C. Recompile only a failed occurrence and gate the revision.

        A task-level failure alone cannot invalidate a checked local success.
        A new version takes effect on the next run, never on an old checkpoint.
        """
        nonblank(feedback, "observed feedback")
        state = self.bank.trace(trace_id, session_id)
        plan = self.bank.head(name)
        if state["name"] != name or state["version"] != plan["version"]:
            raise ValueError("stale or unrelated trace")
        pending = state.get("pending", {})
        step = step or pending.get("step")
        if pending.get("effect_outcome") == "unknown":
            raise ValueError("reconcile the unknown effect before revision")
        observed = [s for s in state["steps"] if s["op_id"] == step]
        if observed and observed[-1]["checked"]:
            raise ValueError("cannot revise a passing operation")
        if not step or (not observed and pending.get("step") != step):
            raise ValueError("identify a failing operation in the trace")
        ops = plan["operations"]
        index = next(i for i, item in enumerate(ops) if item["op_id"] == step)
        old = ops[index]
        body = asdict(contract(old))
        patch = object_reply(self.model.ask("skill-optimize", OPTIMIZE, {
            "operation": body, "trace": state, "feedback": feedback,
            "sources": [s["op_id"] for s in ops[:index]] + ["input"],
        }))
        field = patch.get("component")
        if field not in ("program", "preconditions", "bind", "guidance"):
            raise ValueError("unsupported local revision")
        if field == "program":
            if not old.get("assets"):
                raise ValueError("no failed program to replace")
            body["mode"] = "programmatic"
        else:
            body[field] = patch["value"]
        skeleton = [asdict(contract(item)) for item in ops]
        skeleton[index] = body
        op = validate_dag(plan["input_type"], skeleton)[index]
        witness = op.bound(state["values"]) if not op.effectful else None
        failed = next((s["asset"] for s in reversed(observed) if s.get("asset")), None)
        if field == "guidance":
            replacement = dict(old, guidance=op.guidance)
        else:
            replacement = self.programmer.compile(op, exclude=failed if field == "program" else None,
                                                  witness=witness, diagnostic=feedback)
        if replacement == old:
            raise ValueError("no local change")
        updated = list(ops)
        updated[index] = replacement
        evidence = digest([trace_id, feedback])
        self.bank.experience(evidence, f"{name} {step} {dump(state['values']['input'])[:600]}", feedback,
                             trace=trace_id, component=field)
        local = dict(baseline=plan["version"], operations=updated, step=step, before=old, after=replacement)
        return self.propose(name, "revise", feedback, [evidence], description=plan["description"],
                            when_to_use=plan["when_to_use"], content=plan["content"], source="trace", local=local)
