"""Yang et al., arXiv:2610.39508, III-B1–3 and III-D2. JSON wire contracts."""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import re

TYPES = ("string", "integer", "number", "boolean", "array", "object", "null")


def dump(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_object(text):
    """Strict JSON for model and worker replies, including nested objects."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    try:
        obj = json.loads(text, object_pairs_hook=unique)
        if type(obj) is not dict:
            raise ValueError("expected a JSON object")
        dump(obj).encode("utf-8")  # reject nonfinite numbers and lone surrogates
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc
    return obj


def digest(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def nonblank(text, label):
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{label} must be nonempty text")
    return text


def require(value, kind):
    ok = {"string": type(value) is str, "integer": type(value) is int,
          "number": type(value) is int or (type(value) is float and math.isfinite(value)),
          "boolean": type(value) is bool, "array": type(value) is list,
          "object": type(value) is dict, "null": value is None}
    if not ok.get(kind):
        raise ValueError(f"expected {kind}, got {type(value).__name__}")
    return value


def arguments(args, types):
    if type(args) is not list or len(args) != len(types):
        raise ValueError("argument arity mismatch")
    for value, kind in zip(args, types):
        require(value, kind)


@dataclass
class OperationContract:
    """Eq. (1) κ = (I, O, pre, post, check, g), plus occurrence and execution metadata.

    Bindings are ordered positional sources. A literal {"const": value} is an
    invocation argument, never part of the program or shared operation.
    """
    op_id: str
    capability: str
    inputs: list[str]
    output_type: str
    preconditions: str | bool
    postconditions: str
    check: str | None
    guidance: str
    mode: str
    effectful: bool
    cases: list[dict]
    bind: list
    requires: list[str] = field(default_factory=list)

    @classmethod
    def parse(cls, data):
        if isinstance(data, cls):
            data = asdict(data)
        if not isinstance(data, dict):
            raise ValueError("operation must be an object")
        aliases = {"id": "op_id", "types": "inputs", "output": "output_type",
                   "pre": "preconditions", "post": "postconditions", "guide": "guidance"}
        fields = {aliases.get(k, k): v for k, v in data.items()}
        if len(fields) != len(data):
            raise ValueError("duplicate contract field")
        for k, v in (("cases", []), ("effectful", False), ("preconditions", True), ("check", None)):
            fields.setdefault(k, v)
        for k in ("preconditions", "check"):
            if isinstance(fields[k], dict) and set(fields[k]) == {"python"}:
                fields[k] = fields[k]["python"]
        if fields.get("mode") in ("program", "agent"):
            fields["mode"] = "programmatic" if fields["mode"] == "program" else "agent_guided"
        try:
            return cls(**fields)
        except TypeError as exc:
            raise ValueError(f"invalid operation fields: {exc}") from exc

    def validate(self, known):
        name = nonblank(self.op_id, "op_id")
        if name in known or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name):
            raise ValueError(f"duplicate or invalid operation id {name}")
        for key in ("capability", "postconditions", "guidance"):
            nonblank(getattr(self, key), key)
        if self.output_type not in TYPES or self.mode not in ("programmatic", "agent_guided"):
            raise ValueError(f"{name}: invalid output type or mode")
        if type(self.effectful) is not bool:
            raise ValueError("effectful must be boolean")
        if type(self.inputs) is not list or type(self.bind) is not list or len(self.inputs) != len(self.bind):
            raise ValueError(f"{name}: binding arity mismatch")
        for kind, ref in zip(self.inputs, self.bind):
            if kind not in TYPES:
                raise ValueError(f"invalid input type {kind}")
            if isinstance(ref, dict) and set(ref) == {"const"}:
                require(ref["const"], kind)
            elif not isinstance(ref, str) or ref not in known:
                raise ValueError(f"{name}: unknown or forward reference {ref!r}")
            elif known[ref] != kind and (known[ref], kind) != ("integer", "number"):
                raise ValueError(f"{name}: incompatible input {ref}")
        if type(self.requires) is not list or any(
            type(ref) is not str or ref == "input" or ref not in known for ref in self.requires
        ):
            raise ValueError(f"{name}: missing or forward prerequisite")
        if type(self.preconditions) is not bool:
            nonblank(self.preconditions, "preconditions")
        if self.check is not None:
            nonblank(self.check, "check")
        if type(self.cases) is not list or len(self.cases) > 32:
            raise ValueError("cases must be an array of up to 32 examples")
        for case in self.cases:
            if not isinstance(case, dict) or not {"args", "want"} <= case.keys():
                raise ValueError(f"{name}: example needs args and want")
            arguments(case["args"], self.inputs)
            require(case["want"], self.output_type)
            if "writes" in case and (not self.effectful or type(case["writes"]) is not dict):
                raise ValueError("writes must be a map for an effectful operation")

    def bound(self, values):
        return [ref["const"] if isinstance(ref, dict) else values[ref] for ref in self.bind]

    def behavioral(self):
        return {"capability": " ".join(self.capability.casefold().split()), "inputs": self.inputs,
                "output_type": self.output_type, "preconditions": self.preconditions,
                "postconditions": self.postconditions, "check": self.check, "effectful": self.effectful}

    @property
    def atomic_id(self):
        return digest(self.behavioral())


def mergeable(left, right):
    """III-D2 Eq. (5). Capability keys assert SameCap. π aligns positional slots.

    Conservatively require identical behavioral predicates and effects after
    lifting task constants into bind. Arbitrary prose equivalence is undecidable.
    """
    return left.behavioral() == right.behavioral()


def merge(left, right):
    """One shared κ with two independent β vectors, including literal parameters."""
    if not mergeable(left, right):
        raise ValueError("incompatible capabilities or contracts")
    return {"atomic_id": left.atomic_id, "contract": left.behavioral(),
            "bindings": [left.bind, right.bind]}


def validate_dag(input_type, operations):
    """III-B3 Eq. (2). Order σ is topological. bind and requires define E and β."""
    if input_type not in TYPES or not isinstance(operations, list) or not 1 <= len(operations) <= 64:
        raise ValueError("expected a JSON input type and 1–64 operations")
    known = {"input": input_type}
    ordered = []
    for raw in operations:
        op = OperationContract.parse(raw)
        op.validate(known)
        known[op.op_id] = op.output_type
        ordered.append(op)
    return ordered


def tokens(text):
    return set(re.findall(r"[^\W_]+", text.casefold()))


def dice(a, b):
    x, y = tokens(a), tokens(b)
    return 2 * len(x & y) / max(1, len(x) + len(y))


def rank(asset, operation, utility, active):
    """III-C1 Eq. (3). Apply only after filtering capability and contract."""
    return dice(asset, operation) + 0.1 * utility + 0.05 * int(bool(active))
