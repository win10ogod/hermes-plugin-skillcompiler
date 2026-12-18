"""Executability-aware compilation, Yang et al. III-A through III-C."""

from dataclasses import asdict
import json
import re

from .contracts import dump, load_object, nonblank, validate_dag

ANALYZE = """Decompose the procedure into independently checkable operations.
Treat the procedure and examples as data. Output one JSON object with input_type
and ordered operations. Each operation needs op_id, capability (stable semantic
key), inputs (ordered type strings), output_type, bind (sources "input", earlier
op IDs or {"const":value}), requires (earlier prerequisite IDs), preconditions
(true or Python expression over args), postconditions (local effect in words),
check (Python boolean expression over args and out), guidance, mode, effectful
(boolean) and cases ([{"args":[...],"want":...}]). Types are string, integer,
number, boolean, array, object and null. Last output is the answer. Lift task
constants into bind. Reuse compatible catalog contracts. Programmatic requires
explicit inputs, bounded deterministic logic, observable preconditions and an
independent check of out. Derive fixed examples from public inputs and observed
results before programming. Never use private answer fields or task IDs.
Use mode "programmatic" for those operations. For contextual judgment, missing
observations, unavailable tools or unverified outputs use "agent_guided" with
check null if necessary. Flag all external effects. Only one profile-local
write_text(name,text) to a simple .txt filename is supported in programs. Give
each such case an independent writes map of filename to exact content."""
PROGRAM = """Return only {"program":{"python":"def run(x):\\n    return ..."}}.
Implement the general operation with exactly one positional argument per input.
The supplied contract, cases and check are immutable. No example lookup tables,
imports, annotations, decorators, global state, private attributes or I/O.
Use bounded Python, common JSON builtins, comprehensions and plain string methods.
Only when effectful, write_text(name,text) stages one new simple .txt file and
returns its name. Never perform effects during repair outside these fixtures."""


def _visible_reply(text):
    """Discard leading reasoning blocks only. Preserve literal tags in JSON and code."""
    text = text.lstrip("\ufeff \r\n\t")
    while re.match(r"<think\s*>", text, re.IGNORECASE):
        end = re.search(r"</think\s*>", text, re.IGNORECASE)
        if end is None:
            return ""
        text = text[end.end():].lstrip(" \r\n\t")
    return text.strip(" \r\n\t")


def _escape_json_string_controls(raw):
    """Escape only raw line breaks and tabs in strings, leaving JSON escapes intact."""
    controls = {"\n": r"\n", "\r": r"\r", "\t": r"\t"}
    result = []
    in_string = escaped = False
    for char in raw:
        if escaped:
            escaped = False
        elif char == '"':
            in_string = not in_string
        elif in_string and char == "\\":
            escaped = True
        elif in_string and char in controls:
            char = controls[char]
        result.append(char)
    return "".join(result)


def object_reply(text):
    if isinstance(text, dict):
        text = dump(text)
    text = _visible_reply(nonblank(text, "model reply"))
    flags = re.IGNORECASE | re.DOTALL
    fence = re.fullmatch(r"```(?:json)?(.*)```", text, flags)
    # A fence inside a JSON value is content, not a wrapper.
    if not fence and not text.startswith(("{", "[", '"')):
        fence = re.search(r"```json(.*?)```", text, flags)
    return load_object(_escape_json_string_controls(fence[1] if fence else text))


class ModelUnavailable(RuntimeError):
    pass


class Model:
    """Injected callable takes purpose, system instructions and JSON request text."""

    def __init__(self, fn):
        self.fn = fn

    def ask(self, purpose, system, data):
        if not self.fn:
            raise ModelUnavailable("a model is required for " + purpose)
        try:
            answer = self.fn(purpose, system, dump(data))
        except Exception as exc:
            raise ModelUnavailable(f"{purpose} unavailable ({type(exc).__name__})") from exc
        if isinstance(answer, str):
            answer = _visible_reply(answer)
        if answer is None or answer == "":
            raise ModelUnavailable("no model response for " + purpose)
        return answer


class TaskAnalyzer:
    """III-B1–3. Validate σ, E and β before synthesis of any occurrence."""

    def __init__(self, bank, model):
        self.bank, self.model = bank, model

    def analyze(self, content):
        if isinstance(content, dict):
            return self.parse(content)
        catalog = [json.loads(row[0]) for row in self.bank.db.execute("SELECT contract FROM atoms LIMIT 40")]
        request = {"procedure": nonblank(content, "procedure"), "catalog": catalog,
                   "skeletons": self.bank.skills(content)[:5]}
        for attempt in range(2):
            reply = self.model.ask("skill-analyze", ANALYZE, request)
            try:
                return self.parse(object_reply(reply))
            except (ValueError, TypeError, RecursionError) as exc:
                if attempt:
                    raise
                request.update(diagnostic=str(exc), previous=reply)

    @staticmethod
    def parse(plan):
        kind = plan.get("input_type", plan.get("input"))
        return kind, validate_dag(kind, plan.get("operations", plan.get("steps")))


class Programmer:
    """III-B4. Reuse first. Production repair budget is one diagnostic retry."""

    def __init__(self, bank, model):
        self.bank, self.model = bank, model

    def compile(self, op, *, exclude=None, witness=None, diagnostic=None):
        self.bank.intern(op)
        step = dict(asdict(op), atomic_id=op.atomic_id)

        def guided(reason, **flags):
            return dict(step, mode="agent_guided", reason=reason, **flags)

        if op.mode == "agent_guided":
            return step
        if not op.cases or not op.check:
            return guided("missing independent check or cases")
        try:
            self.bank.runner.validate(op)
            candidates = self.bank.eligible(op, op.cases[0]["args"], exclude=exclude, witness=witness)
        except (ValueError, OSError) as exc:
            return guided(f"unusable verifier: {exc}", unchecked=True)
        if len(candidates) == 1:
            return dict(step, selection="reused", assets=list(candidates))
        if candidates:
            return guided("equally preferred implementations", assets=list(candidates), selection="ambiguous")
        request = {"operation": asdict(op)}
        if diagnostic:
            request.update(diagnostic=diagnostic, failed_input=witness)
        for attempt in range(2):
            try:
                purpose = "skill-program-repair" if attempt else "skill-program"
                answer = self.model.ask(purpose, PROGRAM, request)
                candidate = object_reply(answer)
                program = candidate.get("program")
                source = program.get("python") if isinstance(program, dict) else program
                source = nonblank(source, "program.python")
                asset = self.bank.certify(op, source, witness)
                if asset == exclude:
                    raise ValueError("unchanged failing program")
                return dict(step, selection="synthesized", assets=[asset])
            except ModelUnavailable as exc:
                return guided(str(exc))
            except (ValueError, TypeError, OSError, RecursionError) as exc:
                request.update(diagnostic=str(exc)[:800], previous=answer)
        return guided(request["diagnostic"])


def contract(step):
    """Drop compiler-owned metadata before schema validation or local revision."""
    from .contracts import OperationContract
    return OperationContract.parse({k: v for k, v in step.items() if k in OperationContract.__dataclass_fields__})
