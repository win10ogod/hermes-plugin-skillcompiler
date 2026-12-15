from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from skillcompiler import SkillCompiler
from support import Case, agent, plan, program, trim


class Execution(Case):
    def test_frozen_repetitions_never_change_source(self):
        self.model.answers = [program()]
        self.engine.compile("a", plan(trim()))
        for _ in range(2):
            with self.engine.evaluation() as trial:
                self.assertEqual(trial.bank.assets()[0]["uses"], 0)
                self.assertEqual(trial.run("a", "s", " x ", "fixed")["output"], "x")
                self.assertEqual(trial.bank.assets()[0]["uses"], 1)
        self.assertEqual(self.bank.assets()[0]["uses"], 0)
        self.assertFalse(self.bank.experiences())
        self.assertFalse(self.events)

    def test_contiguous_steps_resume_after_restart_and_replay(self):
        self.model.answers = [program()]
        self.engine.compile("flow", plan(trim(), trim(op_id="again", bind=["trim"]),
                            agent(bind=["again"], requires=["trim"]), trim(op_id="last", bind=["judge"])))
        before = len(self.model.calls)
        pause = self.engine.run("flow", "s", " 茶 ", "run1")
        self.assertEqual((pause["status"], pause["args"], pause["program_steps"]), ("needs_agent", ["茶"], 2))
        self.assertEqual(pause, self.engine.run("flow", "s", " 茶 ", "run1"))
        with self.assertRaises(ValueError):
            self.engine.run("flow", "s", "other", "run1")
        engine = self.open()
        cp = pause["checkpoint"]
        with self.assertRaises(ValueError):
            engine.resume("flow", "unrelated", cp, " ok ")
        with self.assertRaises(ValueError):
            engine.resume("flow", "s", cp, 5)
        done = engine.resume("flow", "s", cp, " ok ")
        self.assertEqual((done["status"], done["output"], done["agent_steps"]), ("complete", "ok", 1))
        self.assertEqual(done, engine.resume("flow", "s", cp, " ok "))
        with self.assertRaises(ValueError):
            engine.resume("flow", "s", cp, "different")
        self.assertEqual(before, len(self.model.calls))
        self.assertEqual(self.bank.assets()[0]["uses"], 3)
        self.assertEqual(len(self.events), 2)

    def test_version_and_name_and_profile_bound(self):
        self.engine.compile("a", plan(agent()), version="1")
        cp = self.engine.run("a", "s", "input")["checkpoint"]
        self.engine.compile("b", plan(agent()), version="1")
        with self.assertRaises(ValueError):
            self.engine.resume("b", "s", cp, "b")
        with SkillCompiler(self.folder / "other" / "assets.sqlite3") as other:
            other.compile("a", plan(agent()), version="1")
            with self.assertRaises(ValueError):
                other.resume("a", "s", cp, "x")
        self.engine.compile("a", plan(agent()), version="2")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.engine.resume("a", "s", cp, "x")
        with self.assertRaises(ValueError):
            self.engine.compile("a", plan(agent()), version="1")

    def test_failed_input_and_failed_pre(self):
        self.model.answers = [program()]
        self.engine.compile("a", plan(trim(preconditions="args[0] != 'skip'")))
        self.assertEqual(self.engine.run("a", "s", 12)["status"], "failed")
        pause = self.engine.run("a", "s", "skip")
        self.assertEqual(pause["component"], "preconditions")
        with self.assertRaisesRegex(ValueError, "check failed"):
            self.engine.resume("a", "s", pause["checkpoint"], "different")
        self.assertEqual(self.engine.resume("a", "s", pause["checkpoint"], "skip")["output"], "skip")
        self.assertEqual(self.bank.assets()[0]["uses"], 0)

    def test_constant_lifting_and_checked_branches(self):
        prefix = trim(op_id="prefix", inputs=["string", "string"], bind=["input", {"const": "A"}],
                      capability="prefix", postconditions="prepend second input", check="out == args[1]+args[0]",
                      cases=[dict(args=["test", "z"], want="ztest")])
        self.model.answers = [program("def run(x,y): return y+x")]
        self.engine.compile("a", plan(prefix))
        self.engine.compile("b", plan(dict(prefix, bind=["input", {"const": "B"}])))
        self.assertEqual(self.engine.run("a", "s", "x")["output"], "Ax")
        self.assertEqual(self.engine.run("b", "s", "x")["output"], "Bx")
        self.assertEqual(len(self.bank.assets()), 1)

    def test_concurrent_run_id(self):
        self.model.answers = [program()]
        self.engine.compile("a", plan(trim()))
        def work(_):
            with SkillCompiler(self.path) as e:
                return e.run("a", "s", " a ", "same")
        with ThreadPoolExecutor(max_workers=3) as pool:
            replies = list(pool.map(work, range(3)))
        self.assertEqual(len({r["trace_id"] for r in replies}), 1)
        self.assertEqual(self.bank.assets()[0]["uses"], 1)


class Effects(Case):
    def test_real_timeout_never_repeats_effectful_worker(self):
        self.model.answers = [program("def run(x):\n while x == 'hang': pass\n return x.strip()")]
        self.engine.compile("write", plan(trim(effectful=True)))
        self.bank.runner.timeout = 1
        pending = self.engine.run("write", "s", "hang", "real-timeout")
        self.assertEqual(pending["diagnostic"], "worker timeout")
        self.assertEqual(pending["effect_outcome"], "unknown")
        self.assertEqual(self.open().run("write", "s", "hang", "real-timeout"), pending)
        self.assertEqual(self.bank.assets()[0]["uses"], 1)

    def build(self):
        self.model.answers = [program()]
        self.engine.compile("write", plan(trim(effectful=True)))

    def test_sandboxed_file_effect_never_runs_live_on_validation(self):
        self.model.answers = [program("def run(x): return write_text('receipt.txt',x)")]
        op = trim(effectful=True, cases=[dict(args=["fixture"], want="receipt.txt",
                                              writes={"receipt.txt": "fixture"})],
                  check="out == 'receipt.txt'", capability="write receipt", postconditions="save receipt")
        self.engine.compile("write", plan(op))
        path = self.folder / "artifacts" / "receipt.txt"
        self.assertFalse(path.exists())
        result = self.engine.run("write", "s", "real", "1")
        self.assertEqual(result["output"], "receipt.txt")
        self.assertEqual(path.read_text(), "real")
        self.assertEqual(self.engine.run("write", "s", "real", "1"), result)
        self.assertEqual(self.bank.db.execute("SELECT status FROM effects").fetchone()[0], "complete")

    def test_timeout_already_journaled_and_reconciliation(self):
        self.build()
        def timeout(*args):
            with SkillCompiler(self.path) as other:
                self.assertEqual(other.bank.db.execute("SELECT status FROM effects").fetchone()[0], "started")
            raise TimeoutError("timeout")
        with patch.object(self.bank.runner, "invoke", side_effect=timeout) as invoke:
            pause = self.engine.run("write", "s", " hello ", "x")
            self.assertEqual((pause["status"], pause["effect_outcome"]), ("needs_agent", "unknown"))
            self.assertEqual(self.engine.run("write", "s", " hello ", "x"), pause)
            with self.assertRaisesRegex(ValueError, "reconcile"):
                self.engine.repair("write", "s", pause["checkpoint"], "timed out")
            done = self.engine.resume("write", "s", pause["checkpoint"], "hello")
            self.assertEqual(done["output"], "hello")
            self.assertEqual(invoke.call_count, 1)
            self.assertEqual(self.bank.db.execute("SELECT status FROM effects").fetchone()[0], "reconciled")

    def test_interrupted_effect_not_replayed_after_reopen(self):
        self.build()
        with patch.object(self.bank.runner, "invoke", side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                self.engine.run("write", "s", " x ", "id")
        other = self.open()
        with patch.object(other.bank.runner, "invoke") as invoke:
            pending = other.run("write", "s", " x ", "id")
            self.assertEqual(pending["effect_outcome"], "unknown")
            invoke.assert_not_called()

    def test_agent_effect_is_journaled(self):
        self.engine.compile("act", plan(agent(effectful=True)))
        pending = self.engine.run("act", "s", "x")
        self.assertTrue(pending["effectful"])
        self.assertEqual(self.bank.db.execute("SELECT status FROM effects").fetchone()[0], "started")
        self.engine.resume("act", "s", pending["checkpoint"], "observed")
        self.assertEqual(self.bank.db.execute("SELECT status FROM effects").fetchone()[0], "reconciled")
