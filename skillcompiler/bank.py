"""Persistent Program Asset Bank (III-C, Appendix B) and production state."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid

from .contracts import arguments, dice, digest, dump, rank
from .program_runner import ENVIRONMENT, Runner


SCHEMA = """
CREATE TABLE IF NOT EXISTS atoms(
    id TEXT PRIMARY KEY, capability TEXT, contract TEXT, label TEXT);
CREATE TABLE IF NOT EXISTS programs(
    id TEXT PRIMARY KEY, source TEXT NOT NULL, environment TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS implementations(
    id TEXT PRIMARY KEY, atom TEXT REFERENCES atoms, program TEXT REFERENCES programs,
    label TEXT, successes INTEGER DEFAULT 0, uses INTEGER DEFAULT 0, active INTEGER DEFAULT 1);
CREATE INDEX IF NOT EXISTS by_atom ON implementations(atom);
CREATE TABLE IF NOT EXISTS certificates(
    asset TEXT REFERENCES implementations, evidence TEXT, signature TEXT,
    PRIMARY KEY(asset,evidence));
CREATE TABLE IF NOT EXISTS versions(
    name TEXT, version TEXT, plan TEXT, PRIMARY KEY(name,version));
CREATE TABLE IF NOT EXISTS heads(
    name TEXT PRIMARY KEY, version TEXT, adopted INTEGER,
    FOREIGN KEY(name,version) REFERENCES versions);
CREATE TABLE IF NOT EXISTS segments(
    id TEXT PRIMARY KEY, request TEXT, state TEXT, receipt TEXT);
CREATE TABLE IF NOT EXISTS traces(
    id TEXT PRIMARY KEY, session TEXT, name TEXT, version TEXT, run_id TEXT,
    status TEXT, state TEXT, resumed INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS by_session ON traces(session,name);
CREATE TABLE IF NOT EXISTS effects(
    segment TEXT, step TEXT, args_hash TEXT, status TEXT, receipt TEXT,
    PRIMARY KEY(segment,step));
CREATE TABLE IF NOT EXISTS ledger(
    seq INTEGER PRIMARY KEY, ts REAL, kind TEXT, proposal TEXT, data TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS one_decision ON ledger(proposal) WHERE kind='decision';
CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON ledger
    BEGIN SELECT RAISE(ABORT,'append-only ledger'); END;
CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON ledger
    BEGIN SELECT RAISE(ABORT,'append-only ledger'); END;
CREATE TABLE IF NOT EXISTS experiences(
    seq INTEGER PRIMARY KEY, id TEXT UNIQUE, situation TEXT, actual TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS deliberations(id TEXT PRIMARY KEY, body TEXT);
CREATE TABLE IF NOT EXISTS observations(trace TEXT, tool TEXT, ok INTEGER, duration REAL);
CREATE TABLE IF NOT EXISTS catalog(name TEXT PRIMARY KEY, action TEXT, provenance TEXT);
"""


def new_id():
    return uuid.uuid4().hex


class Bank:
    """One connection per call, under the currently bound profile."""

    def __init__(self, path, timeout=2):
        path = Path(path)
        self.directory = path.parent
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        self.db = sqlite3.connect(path, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("PRAGMA foreign_keys=ON; PRAGMA recursive_triggers=ON;\n" + SCHEMA)
        self.runner = Runner(self.directory, timeout)

    def close(self):
        self.db.close()

    @contextmanager
    def lock(self):
        """Serialize publication and segments across processes, surviving worker death.

        A separate SQLite writer lock allows a durable start before external
        work. Inference never holds the lock. Process exit releases the lock.
        """
        lock = sqlite3.connect(self.directory / "execution.lock", timeout=150)
        try:
            lock.execute("BEGIN IMMEDIATE")
            yield
        finally:
            lock.close()

    def current(self, name):
        row = self.db.execute(
            "SELECT plan,adopted FROM heads JOIN versions USING(name,version) WHERE name=?", (name,)
        ).fetchone()
        return {**json.loads(row["plan"]), "adopted": bool(row["adopted"])} if row else None

    def head(self, name):
        plan = self.current(name)
        if plan is None:
            raise ValueError(f"unknown or retired skill {name}")
        return plan

    def publish(self, plan, previous, *, adopted=False, decision=None):
        """Compare-and-swap under the same lock as checkpoint validation."""
        name = plan["name"]
        version = plan["version"]
        with self.lock(), self.db:
            current = self.current(name) or {}
            if current.get("version") != previous:
                raise ValueError("skill version changed during compilation or review")
            if current.get("adopted") and not adopted:
                raise ValueError("adopted skills must pass the revision gate")
            if adopted:
                proposal, verdict = decision
                if verdict["verdict"] != "adopt":
                    raise ValueError("adoption requires a passing decision")
                self.log("decision", proposal, verdict)
            if plan.get("retire"):
                self.db.execute("DELETE FROM heads WHERE name=?", (name,))
                return
            self.db.execute("INSERT INTO versions VALUES(?,?,?)", (name, version, dump(plan)))
            self.db.execute("INSERT OR REPLACE INTO heads VALUES(?,?,?)", (name, version, adopted))

    def skills(self, query=""):
        """III-C1. Skeleton discovery by lexical overlap, separate from atomic ranking."""
        plans = []
        rows = self.db.execute("SELECT plan,adopted FROM heads JOIN versions USING(name,version) ORDER BY name")
        for row in rows:
            plan = json.loads(row["plan"])
            fields = {k: plan[k] for k in ("name", "version", "description", "when_to_use", "input_type")}
            score = dice(query, " ".join(fields.values()))
            plans.append(dict(fields, adopted=bool(row["adopted"]), score=score))
        return sorted(plans, key=lambda p: -p["score"])

    def intern(self, op):
        """III-D2 Eq. (5). Share the parameterized operation, never occurrence bindings."""
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO atoms VALUES(?,?,?,?)",
                            (op.atomic_id, op.capability, dump(op.behavioral()), op.guidance))

    def certify(self, op, source, witness=None):
        """III-B4. Freeze independent cases and scope evidence to code, κ and environment."""
        self.runner.validate(op, source)
        if witness is not None:
            self.runner.call(op, "run", args=witness, source=source)
        program = digest([source, ENVIRONMENT])
        asset = digest([op.atomic_id, program])
        self.intern(op)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO programs VALUES(?,?,?)", (program, source, ENVIRONMENT))
            self.db.execute("INSERT OR IGNORE INTO implementations(id,atom,program,label) VALUES(?,?,?,?)",
                            (asset, op.atomic_id, program, op.guidance))
            self.db.execute("INSERT OR REPLACE INTO certificates VALUES(?,?,?)",
                            (asset, dump(op.cases), digest([asset, op.cases])))
        return asset

    def candidates(self, op):
        """III-C1 Eq. (3). Rank atomic skill versions after filtering by shared κ.

        Each realization retains its original lexical description, local
        invocation history and activation bit, even when κ has been merged.
        """
        rows = self.db.execute("""
            SELECT i.*, p.source,p.environment,a.capability,a.contract
            FROM implementations i JOIN atoms a ON i.atom=a.id JOIN programs p ON p.id=i.program
            WHERE i.atom=? ORDER BY i.id""", (op.atomic_id,))
        found = []
        for row in rows:
            if row["contract"] != dump(op.behavioral()):
                continue
            score = rank(row["capability"] + " " + row["label"], op.capability + " " + op.guidance,
                         row["successes"] / max(1, row["uses"]), row["active"])
            found.append((score, row))
        return sorted(found, key=lambda item: item[0], reverse=True)

    def certified(self, op, row, *, exact=True):
        if row["environment"] != ENVIRONMENT or row["program"] != digest([row["source"], ENVIRONMENT]):
            return False
        if row["id"] != digest([op.atomic_id, row["program"]]):
            return False
        certs = self.db.execute("SELECT * FROM certificates WHERE asset=?", (row["id"],))
        return any((not exact or c["evidence"] == dump(op.cases)) and
                   c["signature"] == digest([row["id"], json.loads(c["evidence"])]) for c in certs)

    def eligible(self, op, args, *, references=None, exclude=None, witness=None):
        """III-C1 Eq. (4). Bind ∧ Pre ∧ Env ∧ Cert. At compile time use case bindings.

        New fixtures need a new certificate. Execution only consumes existing
        evidence and explicit skeleton → implementation → program references.
        """
        arguments(args, op.inputs)
        self.runner.call(op, "pre", args=args)
        best = {}
        priority = None
        for preference, row in self.candidates(op):
            if priority is not None and preference < priority:
                break
            asset = row["id"]
            if asset == exclude or (references is not None and asset not in references):
                continue
            if not self.certified(op, row, exact=references is not None):
                continue
            if references is None:
                try:
                    self.certify(op, row["source"], witness)
                except ValueError:
                    continue
            priority = preference
            best[asset] = row["source"]
        return best

    def assets(self):
        rows = self.db.execute("""
            SELECT i.*,a.capability,p.environment,
                   (SELECT count(*) FROM certificates WHERE asset=i.id) AS certificates
            FROM implementations i JOIN atoms a ON i.atom=a.id JOIN programs p ON i.program=p.id
            ORDER BY i.id""")
        return [dict(r, utility=r["successes"] / max(1, r["uses"])) for r in rows]

    def asset_info(self, asset_id):
        """Expose the code and its actual evidence for agent-guided selection."""
        row = self.db.execute("""
            SELECT i.id,i.label,i.successes,i.uses,i.active,a.contract,p.source,p.environment
            FROM implementations i JOIN atoms a ON i.atom=a.id JOIN programs p ON i.program=p.id
            WHERE i.id=?""", (asset_id,)).fetchone()
        if row is None:
            raise ValueError("unknown asset")
        certs = self.db.execute("SELECT evidence,signature FROM certificates WHERE asset=?", (asset_id,))
        return dict(row, contract=json.loads(row["contract"]),
                    certificates=[dict(c, evidence=json.loads(c["evidence"])) for c in certs])

    def log(self, kind, proposal, data):
        """Append inside caller's transaction, including the head change on adoption."""
        self.db.execute("INSERT INTO ledger(ts,kind,proposal,data) VALUES(?,?,?,?)",
                        (time.time(), kind, proposal, dump(data)))

    def ledger(self, limit=30):
        rows = self.db.execute("SELECT * FROM ledger ORDER BY seq DESC LIMIT ?", (limit,))
        return [dict(r, data=json.loads(r["data"])) for r in rows]

    def experience(self, ident, situation, actual, **detail):
        if not situation or not actual:
            raise ValueError("a situation and observed outcome are required")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO experiences(id,situation,actual,detail) VALUES(?,?,?,?)",
                            (ident, situation, actual, dump(detail)))

    def experiences(self, since=0):
        rows = self.db.execute("SELECT * FROM experiences WHERE seq>? ORDER BY seq DESC LIMIT 200", (since,))
        return [dict(row, detail=json.loads(row["detail"])) for row in rows]

    def trace(self, trace_id, session):
        row = self.db.execute("SELECT state FROM traces WHERE id=? AND session=?", (trace_id, session)).fetchone()
        if not row:
            raise ValueError("unknown trace in this session")
        return json.loads(row["state"])
