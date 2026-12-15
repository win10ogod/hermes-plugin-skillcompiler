import sqlite3

from support import Case, agent, decision, plan, program, trim


class GateTests(Case):
    def setUp(self):
        super().setUp()
        self.proposal = dict(name="tone", op="add", purpose="match tone", evidence=["past"],
                             description="judge tone", when_to_use="before replying", content="judge tone")

    def past(self):
        self.bank.experience("past", "reply to a request", "The reader asked for a shorter reply")

    def test_no_history_rejects(self):
        result = self.engine.propose(**self.proposal)
        self.assertEqual(result["verdict"], "reject")
        self.assertFalse(self.bank.skills())
        self.assertFalse(self.model.calls)
        self.assertEqual(self.bank.ledger()[0]["kind"], "decision")

    def test_malformed_reask_and_immutable_ledger(self):
        self.past()
        self.model.answers = ["long", "short", "broken", decision(), plan(agent())]
        result = self.engine.propose(**self.proposal)
        self.assertEqual(result["verdict"], "adopt")
        self.assertTrue(self.bank.head("tone")["adopted"])
        self.assertIn("diagnostic", self.model.calls[3][1])
        self.assertEqual(self.model.calls[2][1]["comparisons"]["S1"]["actual"],
                         "The reader asked for a shorter reply")
        self.assertNotIn("actual", self.model.calls[0][1])
        self.assertEqual([e for e, _ in self.events], ["skill_proposed", "skill_adopted"])
        for sql in ("UPDATE ledger SET kind='other'", "DELETE FROM ledger",
                    "INSERT OR REPLACE INTO ledger(seq) VALUES(1)"):
            with self.assertRaises(sqlite3.IntegrityError), self.bank.db:
                self.bank.db.execute(sql)
        with self.assertRaisesRegex(ValueError, "skill_propose"):
            self.engine.compile("tone", plan(trim()))

    def test_false_citation_identical_or_missing_observations(self):
        self.past()
        for before, after, answer in (("yes", "yes", decision()), ("a", "b", decision(label="S9")),
                                      ("a", "b", {"verdict": "adopt", "reasons": []})):
            self.model.answers = [before, after, answer, answer]
            self.assertEqual(self.engine.propose(**self.proposal)["verdict"], "reject")
            self.assertFalse(self.bank.skills())

    def test_revised_draft_is_compared_again(self):
        self.past()
        self.model.answers = ["old", "terse", decision("revise", revised={
            "description": "write politely", "whenToUse": "on request", "content": "short but polite"}),
            "old", "brief, polite", decision(), plan(agent())]
        self.engine.propose(**self.proposal)
        self.assertEqual(self.bank.head("tone")["content"], "short but polite")
        self.assertEqual([r["data"]["verdict"] for r in self.bank.ledger() if r["kind"] == "decision"],
                         ["adopt", "revise"])

    def test_unavailable_model_resumes_deferred_gate_before_new_review(self):
        self.past()
        self.model.answers = [None]
        pending = self.engine.propose(**self.proposal)
        self.assertEqual(pending["status"], "pending")
        self.model.answers = ["before", "after", decision("reject")]
        self.assertEqual(self.open().gate.review()["verdict"], "reject")
        self.model.answers = [dict(op="none")]
        self.assertEqual(self.engine.gate.review()["status"], "reviewed")
        self.assertEqual(self.engine.gate.review()["status"], "idle")

    def test_retirement_with_comparison_invalidates_pending_checkpoint(self):
        self.past()
        self.model.answers = ["before", "after", decision(), plan(agent())]
        self.engine.propose(**self.proposal)
        pause = self.engine.run("tone", "s", "input")
        self.model.answers = ["old", "improved", decision()]
        self.engine.propose("tone", "retire", "unhelpful", ["past"])
        self.assertFalse(self.bank.skills())
        with self.assertRaises(ValueError):
            self.engine.resume("tone", "s", pause["checkpoint"], "input")


class Revision(Case):
    def test_idle_optimizer_targets_one_recorded_failure(self):
        self.model.answers = [program()]
        self.engine.compile("fix", plan(trim(preconditions="args[0] != 'skip'")))
        pause = self.engine.run("fix", "s", "skip")
        self.model.answers = [dict(op="repair", trace_id=pause["trace_id"], feedback="valid input"),
                              dict(component="preconditions", value=True), program(),
                              "no output", "skip", decision()]
        result = self.engine.gate.review()
        self.assertEqual(result["verdict"], "adopt")
        self.assertEqual(self.engine.run("fix", "s", "skip")["output"], "skip")

    def test_locally_repair_buggy_program_and_retain_pass(self):
        buggy = program("def run(x): return x if x == ' z ' else x.strip()")
        self.model.answers = [program(), buggy]
        plan_before = self.engine.compile("fix", plan(trim(), trim(op_id="bad", capability="trim again")))
        pause = self.engine.run("fix", "s", " z ")
        self.assertEqual(pause["component"], "program")
        with self.assertRaisesRegex(ValueError, "passing"):
            self.engine.repair("fix", "s", pause["checkpoint"], "task failed", step="trim")
        self.model.answers = [{"component": "program"}, program(), "wrong", "fixed", decision()]
        result = self.engine.repair("fix", "s", pause["checkpoint"], "Keeps spaces on z")
        self.assertEqual(result["verdict"], "adopt")
        new = self.bank.head("fix")
        self.assertEqual(new["operations"][0], plan_before["operations"][0])
        self.assertNotEqual(new["operations"][1]["assets"], plan_before["operations"][1]["assets"])
        self.assertEqual(self.engine.run("fix", "s", " z ")["output"], "z")
        self.assertEqual(self.events[-2][0], "skill_revised")
        self.assertEqual(self.events[-2][1]["repaired_ops"], ["bad"])

    def test_precondition_revision(self):
        self.model.answers = [program()]
        self.engine.compile("fix", plan(trim(preconditions="args[0] != 'skip'")))
        pause = self.engine.run("fix", "s", "skip")
        self.model.answers = [{"component": "preconditions", "value": True}, program(),
                              "wrong", "fixed", decision()]
        result = self.engine.repair("fix", "s", pause["trace_id"], "skip is a legal word")
        self.assertEqual(result["verdict"], "adopt")
        self.assertEqual(self.engine.run("fix", "s", "skip")["output"], "skip")

    def test_repair_binding_and_guidance_reject_bad_edges(self):
        self.engine.compile("fix", plan(agent()))
        pause = self.engine.run("fix", "s", "x")
        self.model.answers = [{"component": "bind", "value": ["future"]}]
        with self.assertRaisesRegex(ValueError, "forward"):
            self.engine.repair("fix", "s", pause["trace_id"], "bad input")
        for component, value, count in (("bind", [{"const": "new"}], 1), ("guidance", "give a short label", 2)):
            self.model.answers = [{"component": component, "value": value}, *(["a", "b"] * count), decision()]
            result = self.engine.repair("fix", "s", pause["trace_id"], "wrong " + component)
            self.assertEqual(result["verdict"], "adopt")
            self.assertEqual(self.bank.head("fix")["operations"][0][component], value)
            pause = self.engine.run("fix", "s", "x")
