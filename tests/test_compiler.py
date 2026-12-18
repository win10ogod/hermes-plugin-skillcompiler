import unittest

from skillcompiler import OperationContract, merge, mergeable, validate_dag
from skillcompiler.contracts import load_object, rank, require
from skillcompiler.compiler import object_reply
from support import Case, agent, plan, program, trim


class Contracts(unittest.TestCase):
    def test_dag_rejects_duplicates_forward_references_and_bad_types(self):
        for ops in ([trim(), trim()], [trim(op_id="input")], [trim(bind=["later"])],
                    [trim(requires=["later"])], [trim(inputs=["integer"])], [trim(bind=[])],
                    [trim(effectful=1)], [trim(output_type="float")], [trim(inputs=["bad"])],
                    [trim(cases=[dict(args=["a"], want=3)])], [trim(bind=[{"const": 123}])],
                    [agent(), trim(bind=["judge"], inputs=["integer"])]):
            with self.subTest(ops=ops), self.assertRaises(ValueError):
                validate_dag("string", ops)

    def test_json_types_and_widening(self):
        validate_dag("integer", [agent(inputs=["number"])])
        for x, kind in [(False, "integer"), (True, "number"), (float("nan"), "number"), (1, "boolean")]:
            with self.assertRaises(ValueError):
                require(x, kind)

    def test_merge_parameterization_and_conflicts(self):
        a = OperationContract(**trim(bind=[{"const": " A "}]))
        b = OperationContract(**trim(bind=[{"const": " B "}], op_id="second"))
        self.assertEqual(merge(a, b)["bindings"], [a.bind, b.bind])
        self.assertEqual(a.atomic_id, b.atomic_id)
        for change in (dict(check="out == ''"), dict(preconditions=False), dict(output_type="integer"),
                       dict(postconditions="discard all"), dict(capability="trim prefix"), dict(effectful=True)):
            self.assertFalse(mergeable(a, OperationContract(**trim(**change))))

    def test_score_exact(self):
        self.assertAlmostEqual(rank("a a b", "b c d", 0.6, True), 2/5 + .06 + .05)
        self.assertEqual(rank("alpha", "beta", 0, False), 0)

    def test_strict_model_json(self):
        for s in ('{"a":1,"a":2}', '["guess"]', 'a', '{"a":NaN}'):
            with self.assertRaises(ValueError):
                object_reply(s)

    def test_raw_string_whitespace_is_model_only(self):
        reply = '{\n\t"text": "2\\"\npath\\\\\n\tend\r\n",\r"n": 1\n}'
        self.assertEqual(object_reply(reply), {"text": '2"\npath\\\n\tend\r\n', "n": 1})
        for char in "\n\r\t":
            with self.subTest(char=char), self.assertRaises(ValueError):
                load_object('{"text":"a' + char + 'b"}')

    def test_model_rejects_other_raw_controls_and_nested_duplicate_keys(self):
        for code in range(32):
            if chr(code) not in "\n\r\t":
                with self.subTest(code=code), self.assertRaises(ValueError):
                    object_reply('{"text":"a' + chr(code) + 'b"}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            object_reply('{"nested":{"a":"one\ntwo","a":2}}')

    def test_model_json_fences(self):
        reply = 'Here is the result.\n```json\n{"text":"a\nb"}\n```\nDone.'
        self.assertEqual(object_reply(reply), {"text": "a\nb"})
        self.assertEqual(object_reply('```\n{"a":1}\n```'), {"a": 1})
        self.assertEqual(object_reply('{"text":"```json{}```"}'), {"text": "```json{}```"})


class Compilation(Case):
    def test_dataclass_plan_round_trip(self):
        self.model.answers = [program()]
        original = plan(OperationContract(**trim()))
        self.engine.compile("a", original)
        self.assertEqual(self.open().compile("a", original)["content"]["operations"][0]["op_id"], "trim")
        self.assertEqual(len(self.model.calls), 1)

    def test_exact_rank_precedes_program_selection(self):
        op = OperationContract(**trim())
        other = OperationContract(**trim(guidance="normalize"))
        a = self.bank.certify(op, "def run(x): return x.strip()")
        b = self.bank.certify(other, "def run(x): return x.lstrip().rstrip()")
        self.assertEqual(list(self.bank.eligible(op, ["x"])), [a])
        self.assertEqual(list(self.bank.eligible(other, ["x"])), [b])
        with self.bank.db:
            self.bank.db.execute("UPDATE implementations SET successes=1,uses=2,active=0 WHERE id=?", (a,))
        self.assertAlmostEqual(self.bank.candidates(op)[0][0], 1.05)

    def test_analyzer_retry_and_diagnostic_repair(self):
        self.model.answers = [plan(trim(bind=["later"])), plan(trim()), program("def run(x): return x"), program()]
        compiled = self.engine.compile("clean", "Remove whitespace")
        self.assertEqual(compiled["operations"][0]["selection"], "synthesized")
        self.assertEqual([p for p, _ in self.model.calls],
                         ["skill-analyze", "skill-analyze", "skill-program", "skill-program-repair"])
        self.assertIn("case 1", self.model.calls[-1][1]["diagnostic"])
        self.assertEqual(self.engine.compile("clean", "Remove whitespace"), compiled)
        self.assertEqual(len(self.model.calls), 4)

    def test_bad_source_falls_back_after_one_retry(self):
        self.model.answers = ["not JSON", program("def run(x): return x.__class__")]
        op = self.engine.compile("clean", plan(trim()))["operations"][0]
        self.assertEqual(op["mode"], "agent_guided")
        self.assertEqual(len(self.model.calls), 2)
        self.assertEqual(self.bank.assets(), [])
        self.assertEqual(self.engine.run("clean", "s", " a ")["status"], "needs_agent")

    def test_no_verifier_or_invalid_reference(self):
        for i, op in enumerate([trim(check=None), trim(cases=[]), trim(check="True"),
                                trim(cases=[dict(args=[" input "], want="wrong")])]):
            step = self.engine.compile(f"case-{i}", plan(op))["operations"][0]
            self.assertEqual(step["mode"], "agent_guided")
        self.assertFalse(self.model.calls)

    def test_reuse_across_skills_revalidates_new_examples(self):
        self.model.answers = [program()]
        first = self.engine.compile("one", plan(trim()))
        other = self.open()
        second = other.compile("two", plan(trim(cases=[{"args": [" 茶 "], "want": "茶"}])))
        self.assertEqual(second["operations"][0]["selection"], "reused")
        self.assertEqual(first["operations"][0]["assets"], second["operations"][0]["assets"])
        self.assertEqual(self.bank.assets()[0]["certificates"], 2)
        self.assertEqual(len(self.model.calls), 1)

    def test_equal_candidates_choice_and_utility_preference(self):
        op = OperationContract(**trim())
        a = self.bank.certify(op, "def run(x): return x.strip()")
        b = self.bank.certify(op, "def run(x): return x.lstrip().rstrip()")
        self.engine.compile("two", plan(trim()))
        result = self.engine.run("two", "s", " Hello ")
        self.assertEqual(set(result["choices"]), {a, b})
        with self.assertRaises(ValueError):
            self.engine.resume("two", "s", result["checkpoint"], asset_id="unknown")
        answer = self.engine.resume("two", "s", result["checkpoint"], asset_id=b)
        self.assertEqual(answer["output"], "Hello")
        self.assertEqual(self.engine.compile("three", plan(trim()))["operations"][0]["assets"], [b])
        self.assertFalse(self.model.calls)

    def test_runtime_environment_and_certificate(self):
        self.model.answers = [program()]
        self.engine.compile("test", plan(trim()))
        with self.bank.db:
            self.bank.db.execute("UPDATE certificates SET signature='corrupt'")
        self.assertEqual(self.engine.run("test", "s", " A ")["status"], "needs_agent")
        self.bank.certify(OperationContract(**trim()), "def run(x): return x.strip()")
        with self.bank.db:
            self.bank.db.execute("UPDATE programs SET environment='other'")
        self.assertEqual(self.engine.run("test", "s", " A ")["status"], "needs_agent")
        self.assertEqual(self.bank.assets()[0]["uses"], 0)

    def test_incompatible_capability_never_reused(self):
        self.model.answers = [program(), program()]
        self.engine.compile("one", plan(trim()))
        self.engine.compile("two", plan(trim(capability="trim different")))
        self.assertEqual(len(self.bank.assets()), 2)


class Isolation(Case):
    def test_restricted_python_and_predicates(self):
        op = OperationContract(**trim())
        for source in ("import sys\ndef run(x): return x", "def run(x): return open(x)",
                       "def run(x): return x.__class__", "def run(x): return globals()",
                       "def run(x): return write_text('x.txt',x)", "def run(x): return 42"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.bank.runner.validate(op, source)
        for field in ("preconditions", "check"):
            with self.assertRaises(ValueError):
                self.bank.runner.validate(OperationContract(**trim(**{field: "open('x')"})))

    def test_timeout_output_cap_and_function_predicates(self):
        op = OperationContract(**trim(preconditions="def pre(x): return len(x) >= 0",
                                      check="def check(x, out): return out == x.strip()"))
        self.bank.runner.validate(op, "def run(x): return x.strip()")
        with self.assertRaisesRegex(ValueError, "output cap"):
            self.bank.runner.validate(op, "def run(x): return 'x' * 80000")
        self.bank.runner.timeout = .25
        with self.assertRaisesRegex(ValueError, "timeout"):
            self.bank.runner.validate(op, "def run(x):\n while True: pass")

    def test_program_cannot_move_independent_goalposts(self):
        op = OperationContract(**trim(inputs=["array"], output_type="array", check="out == args[0]",
                                      cases=[dict(args=[[1]], want=[1])]))
        with self.assertRaisesRegex(ValueError, "check failed"):
            self.bank.runner.validate(op, "def run(x):\n x.append(2)\n return x")
