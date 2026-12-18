"""Hermes v1.0.4+ public API adapter. No model calls or profile access at import."""

import json
from pathlib import Path
import sqlite3

from .compiler import ModelUnavailable
from .contracts import dump, nonblank
from .engine import SkillCompiler


def schema(name, description, required, /, **fields):
    properties = {k: {"type": v} if isinstance(v, str) else v for k, v in fields.items()}
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False}}


SCHEMAS = [
    schema("skill_compile", "Compile a named Hermes skill, Markdown procedure or typed plan as a candidate.",
           ["name"], name="string", content={"type": ["string", "object"]},
           version="string", description="string", when_to_use="string"),
    schema("skill_run", "Run a skill or resume in this session with input or asset_id. Repair needs trace and feedback.",
           ["name"], name="string", action={"type": "string", "enum": ["run", "resume", "repair"]},
           input={"description": "JSON input or observed output"}, load_only="boolean",
           checkpoint="string", trace_id="string", step="string", feedback="string", run_id="string",
           asset_id="string"),
    schema("skill_propose", "Gate an add, revision or retirement using past trace or Temir decision IDs.",
           ["name", "op", "purpose", "evidence"], name="string",
           op={"type": "string", "enum": ["add", "revise", "retire"]}, purpose="string",
           evidence={"type": "array", "items": {"type": "string"}}, description="string",
           when_to_use="string", content="string"),
    schema("skill_bank", "Inspect skills, assets, session traces, decisions, indexed skills or evidence IDs.",
           [], view={"type": "string", "enum": ["skills", "assets", "traces", "ledger", "catalog", "evidence"]},
           name="string", trace_id="string", asset_id="string", query="string"),
]


def _directory(ctx):
    try:
        from plugins.plugin_storage import plugin_data_dir
    except ImportError:
        return Path(ctx.state.data_dir)
    return plugin_data_dir("skillcompiler")


def _open(ctx):
    def model(purpose, system, text):
        result = ctx.llm.complete(messages=[{"role": "system", "content": system},
                                            {"role": "user", "content": text}],
                                  purpose=purpose, max_tokens=4096, timeout=90)
        return result.text

    return SkillCompiler(_directory(ctx) / "assets.sqlite3", model, emit=ctx.emit)


def _read_skill(name):
    from tools.skills_tool import locate_skill, skill_lookup_path_error, skill_search_dirs
    if problem := skill_lookup_path_error(name):
        raise ValueError(problem)
    roots, _ = skill_search_dirs()
    error, _, path = locate_skill(name, None, roots)
    if error:
        raise ValueError(error)
    path = Path(path).resolve()
    if path.name != "SKILL.md" or not any(path.is_relative_to(Path(root).resolve()) for _, root in roots):
        raise ValueError("invalid skill path")
    return path.read_text(encoding="utf-8")


def inspect_bank(bank, session, view="skills", query="", name=None, trace_id=None, asset_id=None):
    if view == "skills":
        return bank.head(name) if name else bank.skills(query)
    if view == "assets":
        return bank.asset_info(asset_id) if asset_id else bank.assets()
    if view == "ledger":
        return bank.ledger()
    if view == "catalog":
        return [dict(row) for row in bank.db.execute("SELECT * FROM catalog ORDER BY name")]
    if view == "evidence":
        return [{"id": r["id"], "situation": r["situation"][:160]} for r in bank.experiences()[:30]]
    if view == "traces":
        nonblank(session, "session_id")
        if trace_id:
            state = bank.trace(trace_id, session)
            observations = bank.db.execute("SELECT tool,ok,duration FROM observations WHERE trace=?", (trace_id,))
            return dict(state, observations=[dict(row) for row in observations])
        return [dict(row) for row in bank.db.execute(
            "SELECT id,name,version,run_id,status,resumed FROM traces WHERE session=? ORDER BY rowid DESC LIMIT 50",
            (session,))]
    raise ValueError("unknown view")


def dispatch(engine, tool, args, session):
    if tool == "skill_bank":
        return inspect_bank(engine.bank, session, **args)
    if tool == "skill_propose":
        return engine.propose(**args)
    name = args["name"]
    if tool == "skill_compile":
        if "content" not in args:
            args = dict(args, content=_read_skill(name))
        return engine.compile(**args)
    if tool != "skill_run":
        raise ValueError("unknown tool")
    if args.get("load_only"):
        return engine.bank.head(name)
    action = args.get("action", "run")
    if action == "run":
        return engine.run(name, session, args.get("input"), args.get("run_id"))
    if action == "resume":
        if "input" not in args and "asset_id" not in args:
            raise ValueError("supply an observed input or chosen asset_id")
        return engine.resume(name, session, args["checkpoint"], args.get("input"), asset_id=args.get("asset_id"))
    if action == "repair":
        return engine.repair(name, session, args.get("trace_id") or args.get("checkpoint"),
                             args["feedback"], args.get("step"))
    raise ValueError("unknown action")


def _json_call(ctx, fn):
    try:
        with _open(ctx) as engine:
            return dump(fn(engine))
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, sqlite3.Error, RecursionError) as exc:
        return dump({"status": "failed", "error": str(exc)})


def _handler(ctx, spec):
    def handle(args, **kwargs):
        def call(engine):
            if not isinstance(args, dict) or args.keys() - spec["parameters"]["properties"].keys():
                raise ValueError("unexpected or invalid tool arguments")
            session = kwargs.get("session_id") or kwargs.get("session_key") or kwargs.get("task_id")
            return dispatch(engine, spec["name"], args, session)
        return _json_call(ctx, call)
    return handle


def command(engine, raw, session):
    words = raw.strip().split(None, 1) or ["list"]
    action, rest = words[0], words[1] if len(words) > 1 else ""
    if action == "list":
        return engine.bank.skills(rest)
    if action == "bank":
        return inspect_bank(engine.bank, session, rest or "assets")
    if action == "review":
        return engine.gate.review()
    if action == "doctor":
        return {"database": engine.bank.db.execute("PRAGMA quick_check").fetchone()[0],
                "skills": len(engine.bank.skills()), "assets": len(engine.bank.assets())}
    if action == "compile" and rest:
        name, *content = rest.split(None, 1)
        return engine.compile(name, content[0] if content else _read_skill(name))
    if action == "run" and rest:
        name, value = rest.split(None, 1)
        return engine.run(name, session, json.loads(value))
    if action == "resume" and rest:
        name, checkpoint, value = rest.split(None, 2)
        return engine.resume(name, session, checkpoint, json.loads(value))
    raise ValueError("use list, run NAME JSON, resume NAME CHECKPOINT JSON, compile NAME, bank or review")


def register_plugin(ctx, skill_path):
    for spec in SCHEMAS:
        ctx.register_tool(name=spec["name"], toolset="skillcompiler", schema=spec, handler=_handler(ctx, spec))

    def slash(raw_args, **kwargs):
        session = kwargs.get("session_id") or kwargs.get("session_key")
        return _json_call(ctx, lambda e: command(e, raw_args, session))

    def setup(parser):
        parser.add_argument("action", choices=("list", "compile", "bank", "doctor"), nargs="?", default="list")
        parser.add_argument("name", nargs="?", default="")

    def cli(args):
        result = slash(f"{args.action} {args.name}")
        print(result)
        if isinstance(json.loads(result), dict) and json.loads(result).get("error"):
            raise SystemExit(1)

    def lifecycle(action, skill_name, provenance=None, **kwargs):
        if action not in ("created", "installed", "patched", "edited", "deleted", "archived"):
            return
        with _open(ctx) as engine, engine.bank.db as db:
            if action in ("deleted", "archived"):
                db.execute("DELETE FROM catalog WHERE name=?", (skill_name,))
            else:
                db.execute("INSERT OR REPLACE INTO catalog VALUES(?,?,?)", (skill_name, action, provenance))

    def post_tool_call(tool_name, session_id=None, status=None, duration_ms=0, **kwargs):
        if not session_id or tool_name in {spec["name"] for spec in SCHEMAS}:
            return
        if not (_directory(ctx) / "assets.sqlite3").exists():
            return
        with _open(ctx) as engine, engine.bank.db as db:
            db.execute("""INSERT INTO observations SELECT t.id,?,?,? FROM traces t
                       JOIN heads USING(name,version)
                       WHERE t.session=? AND t.status='needs_agent' AND NOT t.resumed
                       ORDER BY t.rowid DESC LIMIT 1""",
                       (tool_name, status == "ok", duration_ms, session_id))

    def deliberated(decision_id, stimulus, chosen_skill=None, **kwargs):
        with _open(ctx) as engine, engine.bank.db as db:
            plan = engine.bank.current(chosen_skill) if chosen_skill else None
            db.execute("INSERT OR REPLACE INTO deliberations VALUES(?,?)",
                       (decision_id, dump(dict(stimulus=stimulus, skill=chosen_skill,
                                               version=plan and plan["version"]))))

    def evaluated(decision_id, actual, reward=None, interpretation=None, lesson_ids=None, **kwargs):
        with _open(ctx) as engine:
            row = engine.bank.db.execute("SELECT body FROM deliberations WHERE id=?", (decision_id,)).fetchone()
            if row and actual:
                original = json.loads(row[0])
                if original["stimulus"]:
                    engine.bank.experience(decision_id, str(original["stimulus"]), str(actual), reward=reward,
                                           interpretation=interpretation, lesson_ids=lesson_ids,
                                           skill=original["skill"], version=original["version"])

    def idle(run):
        if not ctx.get_config("automatic_review", True):
            return "Automatic review disabled"
        with _open(ctx) as engine:
            try:
                result = engine.gate.review()
            except (ModelUnavailable, ValueError) as exc:
                return f"SkillCompiler skipped: {exc}"
            return "SkillCompiler " + result.get("status", result.get("verdict", "reviewed"))

    ctx.register_command("skillc", slash, description="Compile and run hybrid skills",
                         args_hint="list|run|resume|compile|bank|review")
    ctx.register_cli_command("skillcompiler", "Inspect or compile hybrid skills", setup, cli)
    ctx.register_skill("skillcompiler", skill_path, description="Compile, run, resume and review hybrid skills.")
    ctx.register_hook("on_skill_lifecycle", lifecycle)
    ctx.register_hook("post_tool_call", post_tool_call)
    ctx.register_idle_task("experience-review", idle, interval_hours=1, min_idle_hours=1/3)
    ctx.subscribe("temir:deliberation_completed", deliberated)
    ctx.subscribe("temir:outcome_evaluated", evaluated)
