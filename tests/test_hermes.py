"""Offline PluginContext double, using Hermes's keyword event dispatch shape."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from __init__ import register
from support import Case, Script, agent, decision, plan, program, trim


class Context:
    def __init__(self):
        self.tools, self.hooks, self.subscriptions, self.events = {}, {}, {}, []
        self.script = Script()
        self.llm = SimpleNamespace(complete=self.complete)

    def complete(self, *, messages, purpose, **kwargs):
        text = self.script(purpose, messages[0]["content"], messages[1]["content"])
        return SimpleNamespace(text=text, reasoning="never parse this")

    def register_tool(self, **kwargs):
        self.tools[kwargs["name"]] = kwargs

    def register_skill(self, name, path, **kwargs):
        self.skill = name, path

    def register_idle_task(self, name, fn, **kwargs):
        self.idle = fn

    def get_config(self, key, default):
        return default

    def register_command(self, name, handler, **kwargs):
        self.command, self.slash = name, handler

    def register_cli_command(self, name, help, setup_fn, handler_fn):
        self.cli = name, setup_fn, handler_fn

    def register_hook(self, name, callback):
        self.hooks[name] = callback

    def emit(self, event, payload):
        self.events.append((event, payload))

    def subscribe(self, event, callback):
        self.subscriptions[event] = callback

    def call(self, tool, session="s", **args):
        return json.loads(self.tools[tool]["handler"](args, session_id=session))


class Integration(Case):
    def setUp(self):
        super().setUp()
        self.ctx = Context()
        self.profile = self.folder / "p1"
        storage = SimpleNamespace(plugin_data_dir=lambda name: self.profile / name)
        modules = patch.dict(sys.modules, {"plugins.plugin_storage": storage})
        modules.start()
        self.addCleanup(modules.stop)
        register(self.ctx)

    def test_registration_and_cli(self):
        ctx = self.ctx
        self.assertEqual(set(ctx.tools), {"skill_compile", "skill_run", "skill_propose", "skill_bank"})
        self.assertTrue(all(t["toolset"] == "skillcompiler" for t in ctx.tools.values()))
        self.assertEqual(ctx.command, "skillc")
        self.assertEqual(ctx.skill[0], "skillcompiler")
        self.assertTrue(ctx.skill[1].is_file())
        self.assertEqual(ctx.cli[0], "skillcompiler")
        parser = argparse.ArgumentParser()
        ctx.cli[1](parser)
        with redirect_stdout(io.StringIO()) as out:
            ctx.cli[2](parser.parse_args(["doctor"]))
        self.assertEqual(json.loads(out.getvalue())["database"], "ok")

    def test_tools_commands_and_profile_isolation(self):
        ctx = self.ctx
        ctx.script.answers = [plan(trim(), agent(bind=["trim"])), program()]
        ctx.call("skill_compile", name="tone", content="trim and judge")
        self.assertEqual(ctx.call("skill_run", name="tone", load_only=True)["input_type"], "string")
        self.assertEqual(json.loads(ctx.slash("list"))[0]["name"], "tone")
        start = json.loads(ctx.slash('run tone " a b "', session_id="s"))
        self.assertEqual(start["args"], ["a b"])
        ctx.hooks["post_tool_call"](tool_name="lookup", status="ok", session_id="s", args={"key": "omit"})
        trace = ctx.call("skill_bank", view="traces", trace_id=start["trace_id"])
        self.assertEqual(trace["observations"][0]["tool"], "lookup")
        self.assertNotIn("omit", str(trace))
        self.assertEqual(ctx.call("skill_bank", session="other", view="traces"), [])
        done = json.loads(ctx.slash('resume tone ' + start["checkpoint"] + ' "好 語氣"', session_id="s"))
        self.assertEqual(done["output"], "好 語氣")
        asset = json.loads(ctx.slash("bank"))[0]
        self.assertEqual(asset["uses"], 1)
        info = ctx.call("skill_bank", view="assets", asset_id=asset["id"])
        self.assertIn("x.strip()", info["source"])
        self.assertEqual(info["certificates"][0]["evidence"], trim()["cases"])
        self.profile = self.folder / "p2"
        self.assertFalse(ctx.call("skill_bank"))
        self.assertEqual(ctx.call("skill_run", name="tone", session_id="s")["status"], "failed")
        self.assertTrue((self.profile / "skillcompiler" / "assets.sqlite3").exists())

    def test_exact_bus_payloads_and_hooks(self):
        ctx = self.ctx
        ctx.hooks["on_skill_lifecycle"](action="created", skill_name="tone", extra="ok")
        self.assertEqual(ctx.call("skill_bank", view="catalog")[0]["name"], "tone")
        ctx.subscriptions["temir:deliberation_completed"](decision_id="d1", session_id="s", stimulus="request",
            chosen_action="reply", chosen_skill="tone", chosen_skill_input=None, excluded_count=0)
        ctx.subscriptions["temir:outcome_evaluated"](decision_id="d1", reward=-1, actual="too long",
            interpretation="shorten", lesson_ids=["l1"])
        self.assertEqual(ctx.call("skill_bank", view="evidence")[0]["id"], "d1")
        ctx.script.answers = [dict(op="add", name="tone", description="tone", content="polite",
                                   purpose="improve", evidence=["d1"]), "wordy", "short", decision(), plan(agent())]
        self.assertIn("adopt", ctx.idle(None))
        ctx.call("skill_run", name="tone", input="hello")
        ctx.script.answers = ["terse", "better", decision(), plan(agent())]
        result = ctx.call("skill_propose", name="tone", op="revise", description="tone", content="brief",
                          purpose="shorter", evidence=["d1"])
        self.assertEqual(result["verdict"], "adopt")
        expected = {
            "skill_proposed": "skill_name op version purpose evidence source",
            "skill_adopted": "skill_name version description when_to_use input_schema op_count program_count",
            "skill_executed": "skill_name version run_id status program_steps agent_steps trace_id summary",
            "skill_revised": "skill_name version step_id reason repaired_ops",
        }
        self.assertEqual({e for e, _ in ctx.events}, set(expected))
        for event, fields in ctx.events:
            self.assertEqual(set(fields), set(expected[event].split()))

    def test_idle_skips_bad_or_unavailable_replies_and_retries(self):
        ctx = self.ctx
        ctx.call("skill_compile", name="tone", content=plan(agent()))
        pause = ctx.call("skill_run", name="tone", input="hello")
        ctx.call("skill_run", name="tone", action="resume", checkpoint=pause["checkpoint"], input="friendly")

        ctx.script.answers = ["not JSON", None, {"op": "none"}]
        for reply in ("malformed", "unavailable"):
            with self.subTest(reply=reply):
                result = ctx.idle(None)
                self.assertIsInstance(result, str)
                self.assertTrue(result.startswith("SkillCompiler skipped: "))
        self.assertIn("reviewed", ctx.idle(None))
        self.assertEqual([purpose for purpose, _ in ctx.script.calls], ["skill-review"] * 3)

    def test_catalog_compilation_reads_only_located_skill(self):
        skill = self.folder / "sample" / "SKILL.md"
        skill.parent.mkdir()
        skill.write_text("read me", encoding="utf-8")
        catalog = SimpleNamespace(locate_skill=lambda *args: (None, skill.parent, skill),
                                  skill_search_dirs=lambda: ([(1, self.folder)], self.folder),
                                  skill_lookup_path_error=lambda name: "invalid" if "/" in name else None)
        self.ctx.script.answers = [plan(agent())]
        with patch.dict(sys.modules, {"tools.skills_tool": catalog}):
            self.assertEqual(json.loads(self.ctx.slash("compile sample"))["content"], "read me")
            self.assertEqual(json.loads(self.ctx.slash("compile ../bad"))["status"], "failed")
