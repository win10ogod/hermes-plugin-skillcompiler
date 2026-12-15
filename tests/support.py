"""Deterministic offline model double. Jobs still run in real Python subprocesses."""

import json
from pathlib import Path
import tempfile
import unittest

from skillcompiler import SkillCompiler


def trim(**fields):
    return dict(dict(op_id="trim", capability="trim text", inputs=["string"], output_type="string",
                     preconditions=True, postconditions="remove surrounding whitespace",
                     check="out == args[0].strip()", guidance="trim the text", mode="programmatic",
                     effectful=False, cases=[{"args": [" a "], "want": "a"}, {"args": [""], "want": ""}],
                     bind=["input"]), **fields)


def agent(**fields):
    return dict(dict(op_id="judge", capability="decide tone", inputs=["string"], output_type="string",
                     guidance="judge the tone", postconditions="tone label",
                     mode="agent_guided", bind=["input"]), **fields)


def plan(*ops, input_type="string"):
    return {"input_type": input_type, "operations": list(ops)}


def program(source="def run(x): return x.strip()"):
    return {"program": {"python": source}}


def decision(choice="adopt", label="S1", **extra):
    return dict(verdict=choice, reasons=[dict(situation=label, observation="Preserves the expected label")], **extra)


class Script:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, purpose, system, text):
        self.calls.append((purpose, json.loads(text)))
        if not self.answers:
            raise AssertionError("unexpected model request")
        answer = self.answers.pop(0)
        return json.dumps(answer) if isinstance(answer, dict) else answer


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "assets.sqlite3"
        self.events = []
        self.model = Script()
        self.engine = self.open()
        self.bank = self.engine.bank

    def open(self):
        engine = SkillCompiler(self.path, self.model, emit=lambda event, fields: self.events.append((event, fields)))
        self.addCleanup(engine.bank.close)
        return engine
