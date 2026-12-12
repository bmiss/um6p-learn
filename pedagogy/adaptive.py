"""Adaptive difficulty for generated practice problems.

The rules are deliberately simple and shown to the student, in line with the
project's transparent-assessment principle. Evidence comes from two places:

* the **diagnostic** (multiple-choice and numeric items): sets the starting
  level for a topic;
* **guided practice sessions**: MIT's engine classifies every student message
  (wrong answer, numerical error, asks for the solution, complete solution,
  ...). We summarise a session from these labels and move the level up or
  down.

Thresholds are illustrative and need validation with real cohorts.
"""
from pedagogy import assessment as A
from pedagogy.problem_generator import LEVELS

MIN_LEVEL, MAX_LEVEL = min(LEVELS), max(LEVELS)

# MIT assessment labels (integrations/mit/guided_tutor.ASSESSMENT_LABELS)
SOLVED_LABEL = "complete solution"
ERROR_LABELS = {"wrong answer", "algebraic error", "numerical error"}
HELP_LABELS = {"asking for the solution", "asking for a calculation"}

MASTERED = "solved independently"
SUPPORTED = "solved with support"
NOT_SOLVED = "not solved"

MAX_ERRORS_FOR_MASTERY = 1
MAX_HELP_FOR_MASTERY = 1


def summarize_session(turns: list[dict], solved: bool | None = None,
                      wrong_submissions: int = 0) -> dict:
    """Outcome of one guided session.

    ``solved`` comes from the deterministic check of the student's final
    answers (problem_generator.check_answers). MIT's per-turn labels are
    used for the amount of support (errors, requests for the answer); they
    decide "solved" only when no answer check exists, because the
    model-based label proved inconsistent in testing.
    """
    labels = [set(t.get("assessment", [])) for t in turns]
    if solved is None:
        solved = any(SOLVED_LABEL in s for s in labels)
    errors = sum(bool(s & ERROR_LABELS) for s in labels) + wrong_submissions
    help_ = sum(bool(s & HELP_LABELS) for s in labels)
    if not solved:
        outcome = NOT_SOLVED
    elif errors <= MAX_ERRORS_FOR_MASTERY and help_ <= MAX_HELP_FOR_MASTERY:
        outcome = MASTERED
    else:
        outcome = SUPPORTED
    return {"outcome": outcome, "solved": bool(solved), "turns": len(turns),
            "errors": errors, "help_requests": help_}


def _clamp(level):
    return max(MIN_LEVEL, min(MAX_LEVEL, level))


def recommend_level(competency: str, report: dict,
                    history: list[dict]) -> tuple[int, str]:
    """Level for the next generated problem, with a reason to display.

    ``report``: pedagogy.assessment.competency_report output.
    ``history``: guided sessions (dicts with competency, level, outcome),
    most recent first.
    """
    past = [h for h in history if h["competency"] == competency]
    if past:
        last = past[0]
        lv = last["level"]
        name = LEVELS[lv]
        if last["outcome"] == MASTERED:
            if lv == MAX_LEVEL:
                return lv, (f"you solved the last {name} problem "
                            "independently: keep practising at the top level")
            return _clamp(lv + 1), (f"you solved the last {name} problem "
                                    "independently: moving up")
        if last["outcome"] == SUPPORTED:
            streak = 0
            for h in past:
                if h["level"] != lv or h["outcome"] == NOT_SOLVED:
                    break
                streak += 1
            if streak >= 2 and lv < MAX_LEVEL:
                return lv + 1, (f"you solved {streak} {name} problems in a "
                                "row: moving up")
            return lv, (f"you solved the last {name} problem with some "
                        "support: one more at this level")
        if lv == MIN_LEVEL:
            return lv, (f"the last {name} problem was not solved: another "
                        "one at this level")
        return lv - 1, (f"the last {name} problem was not solved: stepping "
                        "back one level")
    status = report.get(competency, {}).get("status", A.NOT_ASSESSED)
    if status == A.DEMONSTRATED:
        return 3, "diagnostic: demonstrated in repeated assessments"
    if status == A.ON_TRACK:
        return 2, "diagnostic: on track"
    if status == A.NEEDS_REVIEW:
        return 1, "diagnostic: below threshold, start with the foundations"
    return 1, "no evidence yet for this topic: start with the foundations"


def recommend_topic(report: dict, graph: dict,
                    history: list[dict]) -> tuple[str, str]:
    """Topic to practise next: diagnostic recommendations first, then the
    earliest topic (in prerequisite order) not yet mastered at the top
    level."""
    recs = A.recommendations(report, graph)
    if recs:
        r = recs[0]
        return r["competency"], f"{r['action'].lower()}: {r['reason']}"
    mastered_top = {h["competency"] for h in history
                    if h["level"] == MAX_LEVEL and h["outcome"] == MASTERED}
    for c in A.topological_order(graph):
        if c not in mastered_top:
            return c, "next topic in the course sequence"
    return A.topological_order(graph)[-1], "all topics mastered: free choice"
