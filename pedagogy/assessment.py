"""Transparent assessment engine and competency graph (guide section 13).

Scoring is deliberately simple and explainable: the score of a competency is
the share of correct answers. A competency is only reported as demonstrated
after it meets its threshold in at least two separate assessment sessions.
Thresholds are illustrative, not validated measures of mastery.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIN_ATTEMPTS = 2          # per competency before any status is reported
REPEATED_SESSIONS = 2     # sessions at/above threshold before "demonstrated"

NOT_ASSESSED = "Not yet assessed"
NEEDS_REVIEW = "Needs review"
ON_TRACK = "On track (single assessment)"
DEMONSTRATED = "Demonstrated in repeated assessments"


def load_graph(path: Path | None = None) -> dict:
    data = json.loads(Path(path or HERE / "competencies.json")
                      .read_text(encoding="utf-8"))
    graph = {k: v for k, v in data.items() if not k.startswith("_")}
    validate_graph(graph)
    return graph


def load_questions(path: Path | None = None) -> list[dict]:
    data = json.loads(Path(path or HERE / "question_bank.json")
                      .read_text(encoding="utf-8"))
    return data["questions"]


def validate_graph(graph: dict):
    for name, node in graph.items():
        for pre in node.get("prerequisites", []):
            if pre not in graph:
                raise ValueError(f"{name}: unknown prerequisite {pre}")
        if not 0 < node.get("threshold", 0) <= 1:
            raise ValueError(f"{name}: threshold must lie in (0, 1]")
    topological_order(graph)  # raises on cycles


def topological_order(graph: dict) -> list[str]:
    order, state = [], {}

    def visit(node):
        if state.get(node) == "done":
            return
        if state.get(node) == "active":
            raise ValueError(f"Cycle in competency graph at {node}")
        state[node] = "active"
        for pre in graph[node].get("prerequisites", []):
            visit(pre)
        state[node] = "done"
        order.append(node)

    for node in graph:
        visit(node)
    return order


def grade(question: dict, response) -> bool:
    if response is None or response == "":
        return False
    if question["type"] == "mcq":
        return int(response) == int(question["answer"])
    if question["type"] == "numeric":
        try:
            value = float(str(response).replace(",", "."))
        except ValueError:
            return False
        return abs(value - float(question["answer"])) <= float(
            question.get("tolerance", 1e-6))
    raise ValueError(f"Unknown question type {question['type']}")


def competency_report(attempts: list[dict], graph: dict) -> dict:
    """attempts: dicts with competency, correct (bool) and session_id."""
    by_comp = defaultdict(list)
    for a in attempts:
        by_comp[a["competency"]].append(a)
    report = {}
    for name, node in graph.items():
        items = by_comp.get(name, [])
        n = len(items)
        correct = sum(bool(a["correct"]) for a in items)
        sessions = defaultdict(list)
        for a in items:
            sessions[a["session_id"]].append(bool(a["correct"]))
        passed_sessions = sum(
            1 for s in sessions.values()
            if len(s) >= 1 and sum(s) / len(s) >= node["threshold"])
        score = correct / n if n else None
        if n < MIN_ATTEMPTS:
            status = NOT_ASSESSED
        elif score < node["threshold"]:
            status = NEEDS_REVIEW
        elif passed_sessions >= REPEATED_SESSIONS:
            status = DEMONSTRATED
        else:
            status = ON_TRACK
        report[name] = {"title": node.get("title", name), "attempts": n,
                        "correct": correct, "score": score,
                        "threshold": node["threshold"],
                        "sessions": len(sessions), "status": status}
    return report


def _unmet_prerequisites(name, graph, report, seen=None):
    """Deepest-first prerequisites of `name` that are not on track."""
    seen = seen if seen is not None else set()
    result = []
    for pre in graph[name].get("prerequisites", []):
        if pre in seen:
            continue
        seen.add(pre)
        result += _unmet_prerequisites(pre, graph, report, seen)
        if report[pre]["status"] in (NEEDS_REVIEW, NOT_ASSESSED):
            result.append(pre)
    return result


def recommendations(report: dict, graph: dict) -> list[dict]:
    """Ordered study recommendations derived from the graph."""
    recs, listed = [], set()
    order = topological_order(graph)
    for name in order:
        if report[name]["status"] != NEEDS_REVIEW:
            continue
        for pre in _unmet_prerequisites(name, graph, report):
            if pre not in listed:
                listed.add(pre)
                verb = ("Assess" if report[pre]["status"] == NOT_ASSESSED
                        else "Review")
                recs.append({"competency": pre, "action": verb,
                             "reason": f"prerequisite of {graph[name]['title']}"})
        if name not in listed:
            listed.add(name)
            recs.append({"competency": name, "action": "Review",
                         "reason": f"score {report[name]['score']:.0%} below "
                                   f"{report[name]['threshold']:.0%} threshold"})
    for name in order:  # next topic whose prerequisites are on track
        if name in listed or report[name]["status"] != NOT_ASSESSED:
            continue
        pres = graph[name].get("prerequisites", [])
        if all(report[p]["status"] in (ON_TRACK, DEMONSTRATED) for p in pres):
            recs.append({"competency": name, "action": "Assess",
                         "reason": "prerequisites on track"})
            break
    return recs


def select_questions(questions, competencies=None, per_competency=2,
                     answered_ids=(), seed=None):
    """Pick unseen questions first, `per_competency` per competency."""
    rng = random.Random(seed)
    pool = defaultdict(list)
    for q in questions:
        if competencies is None or q["competency"] in competencies:
            pool[q["competency"]].append(q)
    answered = set(answered_ids)
    chosen = []
    for comp in (competencies or list(pool)):
        items = pool.get(comp, [])
        rng.shuffle(items)
        items.sort(key=lambda q: q["id"] in answered)  # stable: unseen first
        chosen += items[:per_competency]
    return chosen
