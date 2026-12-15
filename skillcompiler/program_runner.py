"""III-B4 and Appendix B. Bounded isolated Python and independent predicates.

The subprocess receives JSON over stdin. Only the parent can publish a staged
effect, after checking the worker response. This is defense in depth for a
small Python subset, not an OS security boundary.
"""

import ast
import builtins
import copy
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

if __name__ == "__main__":
    # -I -S deliberately excludes cwd, the user site and PYTHONPATH.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from contracts import arguments, dump, require
else:
    from .contracts import arguments, dump, require

CAP = 65536
ENVIRONMENT = f"json-python-v1/{sys.implementation.name}-{sys.version_info.major}.{sys.version_info.minor}"
BUILTINS = {name: getattr(builtins, name) for name in (
    "abs all any bool dict enumerate float int isinstance len list max min range "
    "reversed round sorted str sum tuple zip"
).split()}
METHODS = set((
    "capitalize casefold count endswith find index isalnum isalpha isdecimal isdigit "
    "islower isspace isupper join lower lstrip partition removeprefix removesuffix "
    "replace rfind rsplit rstrip split splitlines startswith strip title upper zfill "
    "get items keys values append extend"
).split())
ALLOWED = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign,
    ast.If, ast.IfExp, ast.For, ast.While, ast.Break, ast.Continue, ast.Pass, ast.Expr,
    ast.Load, ast.Store, ast.Name, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Slice,
    ast.Subscript, ast.Call, ast.keyword, ast.Attribute, ast.ListComp, ast.DictComp,
    ast.GeneratorExp, ast.comprehension, ast.BinOp, ast.BoolOp, ast.Compare, ast.UnaryOp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.And, ast.Or, ast.Not,
    ast.UAdd, ast.USub, ast.Eq, ast.NotEq, ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.In,
    ast.NotIn, ast.Is, ast.IsNot, ast.JoinedStr, ast.FormattedValue,
)


def function(source, entry, arity, write=None):
    """Accept one plain function, or a predicate expression over args and out."""
    if not isinstance(source, str) or not 0 < len(source) <= 12000:
        raise ValueError("expected bounded Python source")
    source = source.strip()
    predicate = entry != "run"
    expression = predicate and not source.startswith("def ")
    if expression:
        params = "args, out" if entry == "check" else "args"
        source = f"def {entry}({params}):\n    return ({source})"
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError(f"define only def {entry}")
    fn = tree.body[0]
    args = fn.args
    if fn.name != entry and not (entry == "pre" and fn.name == "check"):
        raise ValueError(f"expected def {entry}")
    if (fn.decorator_list or fn.returns or getattr(fn, "type_params", None) or args.defaults
            or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg
            or any(arg.annotation for arg in args.args)):
        raise ValueError("use plain positional parameters")
    if not expression and len(args.args) != arity + int(entry == "check"):
        raise ValueError("function arity mismatch")
    allowed = dict(BUILTINS)
    if write is not None:
        allowed["write_text"] = write
    nodes = list(ast.walk(tree))
    if len(nodes) > 800:
        raise ValueError("program too complex")
    for node in nodes:
        if not isinstance(node, ALLOWED) or (isinstance(node, ast.FunctionDef) and node is not fn):
            raise ValueError(f"forbidden syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("private names forbidden")
        if isinstance(node, ast.Attribute) and (node.attr not in METHODS or not isinstance(node.ctx, ast.Load)):
            raise ValueError(f"forbidden attribute {node.attr}")
        if isinstance(node, ast.Call) and not (
            isinstance(node.func, ast.Attribute) or
            isinstance(node.func, ast.Name) and node.func.id in allowed
        ):
            raise ValueError("forbidden call")
    if entry == "check" and not any(
        isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id == args.args[-1].arg for n in nodes
    ):
        raise ValueError("check must inspect the output")
    namespace = {"__builtins__": allowed}
    exec(compile(tree, "<operation>", "exec"), namespace)
    call = namespace[fn.name]

    def invoke(values, *extra):
        fields = [values] if expression else values
        return call(*copy.deepcopy([*fields, *extra]))

    return invoke


def same(a, b):
    if type(a) in (float, int) and type(b) in (float, int):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def execute(job):
    op = job["op"]
    arity = len(op["inputs"])
    writes = {}

    def stage(name, text):
        if writes or not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\.txt", name):
            raise ValueError("one simple .txt fixture name required")
        if not isinstance(text, str) or len(text.encode()) > CAP:
            raise ValueError("invalid text or output cap exceeded")
        writes[name] = text
        return name

    pre = op["preconditions"]
    if type(pre) is not bool:
        pre = function(pre, "pre", arity)
    check = function(op["check"], "check", arity) if op["check"] else None
    program = None
    if "source" in job:
        can_write = op["effectful"] and job["verified_writes"]
        program = function(job["source"], "run", arity, stage if can_write else None)
        if not check:
            raise ValueError("missing independent output predicate")

    def run(args, value=None):
        writes.clear()
        arguments(args, op["inputs"])
        if job["action"] != "resume" and (pre(args) if callable(pre) else pre) is not True:
            raise ValueError("precondition failed")
        if job["action"] == "pre":
            return True
        if program:
            value = program(args)
        require(value, op["output_type"])
        if len(dump(value).encode()) > CAP:
            raise ValueError("output cap exceeded")
        if check and check(args, value) is not True:
            raise ValueError("output check failed")
        return value

    if job["action"] == "validate":
        if not job["cases"]:
            raise ValueError("missing validation evidence")
        for i, case in enumerate(job["cases"], 1):
            try:
                output = run(case["args"], case["want"])
                if not same(output, case["want"]):
                    raise ValueError("result differs from independent want")
                if program and not same(writes, case.get("writes", {})):
                    raise ValueError("staged file effects differ from fixture")
            except Exception as exc:
                raise ValueError(f"case {i}: {exc}") from exc
        return {"value": True}
    value = run(job["args"], job.get("value"))
    return {"value": value, "writes": writes}


def worker():
    try:
        if os.name == "posix":
            import resource
            try:
                _, core_hard = resource.getrlimit(resource.RLIMIT_CORE)
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0 if core_hard != 0 else core_hard))
            except (ValueError, OSError):
                pass
            limits = [resource.RLIMIT_DATA] if hasattr(resource, "RLIMIT_DATA") else []
            if sys.platform.startswith("linux"):
                limits.append(resource.RLIMIT_AS)
            for key in limits:
                try:
                    soft, hard = resource.getrlimit(key)
                    bounded = [x for x in (soft, hard) if x >= 0 and x != resource.RLIM_INFINITY]
                    cap = min([192 * 1024 * 1024] + bounded)
                    new_hard = hard if (hard < 0 or hard == resource.RLIM_INFINITY) else min(cap, hard)
                    resource.setrlimit(key, (cap, new_hard))
                except (ValueError, OSError):
                    pass
        result = execute(json.loads(sys.stdin.buffer.read()))
        payload = dump(result).encode()
        if len(payload) > CAP:
            raise ValueError("output cap exceeded")
    except Exception as exc:
        payload = json.dumps({"error": (str(exc) or type(exc).__name__)[:600]}).encode()
    sys.stdout.buffer.write(payload)


class Runner:
    def __init__(self, directory, timeout=2.0):
        self.directory = Path(directory)
        self.timeout = timeout

    def call(self, op, action, **fields):
        data = dump({"op": op.behavioral(), "action": action,
                     "verified_writes": any(c.get("writes") for c in op.cases), **fields}).encode()
        if len(data) > 1024 * 1024:
            raise ValueError("worker input exceeds 1 MiB")
        try:
            with tempfile.TemporaryDirectory(dir=self.directory) as work:
                proc = subprocess.run(
                    [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve())],
                    cwd=work, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    env={}, timeout=self.timeout, check=False,
                )
            if proc.returncode or not 0 < len(proc.stdout) <= CAP:
                raise ValueError("worker exited without a bounded result")
            reply = json.loads(proc.stdout)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("worker timeout") from exc
        if "error" in reply:
            raise ValueError(reply["error"])
        return reply

    def validate(self, op, source=None):
        fields = {} if source is None else {"source": source}
        self.call(op, "validate", cases=op.cases, **fields)

    def invoke(self, op, source, args):
        reply = self.call(op, "run", source=source, args=args)
        for name, content in reply["writes"].items():
            if not op.effectful or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\.txt", name):
                raise ValueError("unexpected effect")
            folder = self.directory / "artifacts"
            folder.mkdir(mode=0o700, exist_ok=True)
            if folder.is_symlink():
                raise ValueError("invalid artifact directory")
            # Never overwrite an existing artifact, including a symbolic link.
            with (folder / name).open("x", encoding="utf-8", newline="") as handle:
                handle.write(content)
        return reply["value"]


if __name__ == "__main__":
    worker()
