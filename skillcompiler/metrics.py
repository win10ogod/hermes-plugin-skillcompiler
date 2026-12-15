"""Appendix A, arXiv:2610.39508. Evaluate one seed or frozen bank at a time.

Caller supplies benchmark scores, task-grouped repetitions and already
canonicalized paths. Keep failures in resource samples and discarded actions
out of accepted paths. No correctness thresholds are inferred from traces.
"""

from itertools import combinations
from math import isfinite, prod
from statistics import fmean, stdev


def score(scores):
    """Eq. (6), native scores in [0,1] to a per-run percentage."""
    scores = list(scores)
    if any(not 0 <= x <= 1 for x in scores):
        raise ValueError("scores outside [0,1]")
    return 100 * fmean(scores)


def _groups(groups):
    rows = [list(task) for task in groups]
    if not rows or len(rows[0]) < 2 or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("expected equal K >= 2 repetitions for each task")
    return rows


def repeated(outcomes):
    """Eqs. (7)–(8). RSR and EIR are rates over tasks."""
    rows = _groups(outcomes)
    if any(y not in (0, 1) for group in rows for y in group):
        raise ValueError("binary outcomes required")
    return {"RSR": fmean(prod(group) for group in rows),
            "EIR": fmean(0 < sum(group) < len(group) for group in rows),
            "mean": fmean(map(fmean, rows))}


def similarity(a, b):
    """Eq. (9), sequence Levenshtein similarity."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = nxt
    return 1 - row[-1] / max(len(a), len(b), 1)


def paths(groups, outcomes=None):
    """Eqs. (10)–(11). Exclude tasks without meaningful paths."""
    rows = _groups(groups)
    if outcomes is not None:
        outcomes = _groups(outcomes)
        if len(outcomes) != len(rows) or len(outcomes[0]) != len(rows[0]):
            raise ValueError("misaligned repetitions")
    aps, epr, success = [], [], []
    for i, task in enumerate(rows):
        if not any(task):
            continue
        aps.append(fmean(similarity(a, b) for a, b in combinations(task, 2)))
        epr.append(all(path == task[0] for path in task))
        if outcomes is not None:
            passed = [path for path, ok in zip(task, outcomes[i]) if ok]
            if len(passed) >= 2 and any(passed):
                success.append(fmean(similarity(a, b) for a, b in combinations(passed, 2)))
    return {"APS": fmean(aps) if aps else None, "EPR": fmean(epr) if epr else None,
            "success_APS": fmean(success) if success else None, "tasks": len(aps)}


def resources(groups):
    """Eq. (12), sample standard deviation. Report missing and zero coverage."""
    cvs, uses, missing, zeros = [], [], 0, 0
    for task in groups:
        observed = [q for q in task if q is not None]
        if any(not isfinite(q) or q < 0 for q in observed):
            raise ValueError("invalid resource quantity")
        missing += len(task) - len(observed)
        if len(observed) < 2:
            continue
        mean = fmean(observed)
        uses.append(mean)
        zeros += int(not mean)
        cvs.append(100 * stdev(observed) / mean if mean else 0)
    return {"CV": fmean(cvs) if cvs else None, "mean": fmean(uses) if uses else None,
            "tasks": len(cvs), "missing": missing, "all_zero": zeros}


def reuse(episodes, frozen_programs):
    """Appendix A counters from explicit evidence. One accepted episode per task.

    calls lists actual starts with program, skeleton, successful, consumed
    (trace-linked), and accepted canonical indices. action_count includes all
    accepted environment actions. Absent denominators are reported as None.
    """
    episodes = list(episodes)
    used = {}
    coverage = consumed = successes = calls = spans = actions = graphs = free = 0
    for episode in episodes:
        covered = False
        indices = set()
        for call in episode["calls"]:
            calls += 1
            successes += int(call["successful"])
            consumed += int(call.get("consumed") is True)
            indices.update(call.get("indices", ()))
            if call["program"] in frozen_programs:
                covered = True
                used.setdefault(call["program"], set()).add(call["skeleton"])
        spans += len(indices)
        actions += episode["action_count"]
        coverage += int(covered)
        graphs += int(episode["nontrivial_skeleton"])
        free += int(episode["model_requests"] == 0)

    def ratio(a, b):
        return a / b if b else None

    return {"PPC": ratio(coverage, len(episodes)), "CPO": ratio(consumed, calls),
            "CSR": ratio(sum(len(names) >= 2 for names in used.values()), len(used)),
            "PIS": ratio(successes, calls), "PAS": ratio(spans, actions),
            "GCC": ratio(graphs, len(episodes)), "llm_free": ratio(free, len(episodes))}
