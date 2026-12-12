import re

import pytest

from database.progress import ProgressStore
from pedagogy import adaptive
from pedagogy import assessment as A
from pedagogy.problem_generator import (GENERATORS, LEVELS, check_answers,
                                       generate, parse_number)
from stats_engine.inference import (chi_square_independence,
                                    mean_confidence_interval,
                                    two_proportion_z_test)
from stats_engine.probability import binomial

SEEDS = range(40)


def numbers(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]


def close(value, text, tol=1e-3):
    return any(abs(n - value) <= tol * max(1, abs(value))
               for n in numbers(text))


# --- generator ---------------------------------------------------------------

def test_every_competency_and_level_generates():
    assert set(GENERATORS) == set(A.load_graph())
    for c in GENERATORS:
        for lv in LEVELS:
            for seed in range(25):
                p = generate(c, lv, seed)
                assert p["competency"] == c and p["level"] == lv
                assert p["statement"] and p["solution"]
                assert not re.search(r"\bnan\b|\binf\b|None", p["statement"]
                                     + p["solution"])


def test_same_seed_same_problem_new_seed_new_problem():
    assert generate("probability", 2, 7) == generate("probability", 2, 7)
    statements = {generate("hypothesis_testing", 3, s)["statement"]
                  for s in SEEDS}
    assert len(statements) > 30
    assert generate("probability", 1)["seed"] is not None


def test_invalid_arguments():
    with pytest.raises(ValueError):
        generate("astrology", 1, 1)
    with pytest.raises(ValueError):
        generate("probability", 4, 1)


# Independent checks: re-read the numbers from the statement and recompute
# with the course statistics engine (a different code path).

def test_ab_test_solution_matches_stats_engine():
    for s in SEEDS:
        p = generate("hypothesis_testing", 3, s)
        n, xa, xb = map(int, re.search(
            r"(\d+) new users each\. A: (\d+) users subscribe; B: (\d+)",
            p["statement"]).groups())
        res = two_proportion_z_test(xa, n, xb, n)
        assert close(res["statistic"], p["solution"])
        assert close(res["ci_lower"], p["solution"], 2e-3)
        assert close(res["ci_upper"], p["solution"], 2e-3)


def test_mean_ci_solution_matches_stats_engine():
    for s in SEEDS:
        p = generate("confidence_intervals", 1, s)
        n, xbar, sd = re.search(r"sample of (\d+) online orders has mean "
                                r"value ([\d.]+) MAD and standard deviation "
                                r"([\d.]+)", p["statement"]).groups()
        ci = mean_confidence_interval(mean=float(xbar), sd=float(sd),
                                      n=int(n))
        assert close(ci["lower"], p["solution"], 1e-4)
        assert close(ci["upper"], p["solution"], 1e-4)


def test_binomial_solution_matches_stats_engine():
    for s in SEEDS:
        p = generate("random_variables", 1, s)
        n = int(re.search(r"Each of the (\d+) visitors", p["statement"])[1])
        prob = float(re.search(r"probability (\d+(?:\.\d+)?)", p["statement"])[1])
        k = int(re.search(r"P\(X = (\d+)\)", p["statement"])[1])
        assert close(binomial(n, prob, k)["P(X = k)"], p["solution"])


def test_chi_square_solution_matches_stats_engine():
    for s in SEEDS:
        p = generate("categorical_data", 1, s)
        a, b, c, d = map(int, re.findall(r"renewed (\d+)", p["statement"]))
        res = chi_square_independence([[a, b], [c, d]])
        assert close(res["statistic"], p["solution"])


def test_solution_never_in_statement():
    for c in GENERATORS:
        p = generate(c, 3, 3)
        assert p["solution"] not in p["statement"]


# --- adaptive rules -------------------------------------------------------------

def turn(*labels):
    return {"assessment": list(labels), "intents": []}


def test_summarize_session_outcomes():
    s = adaptive.summarize_session([turn("asking about concepts"),
                                    turn("complete solution")])
    assert s["outcome"] == adaptive.MASTERED and s["turns"] == 2
    s = adaptive.summarize_session([turn("wrong answer"),
                                    turn("numerical error"),
                                    turn("asking for the solution"),
                                    turn("complete solution")])
    assert s["outcome"] == adaptive.SUPPORTED and s["errors"] == 2
    s = adaptive.summarize_session([turn("wrong answer")])
    assert s["outcome"] == adaptive.NOT_SOLVED and not s["solved"]


def hist(level, outcome, comp="hypothesis_testing"):
    return {"competency": comp, "level": level, "outcome": outcome}


@pytest.fixture
def empty_report():
    return A.competency_report([], A.load_graph())


def test_level_starts_from_diagnostic(empty_report):
    c = "hypothesis_testing"
    assert adaptive.recommend_level(c, empty_report, [])[0] == 1
    report = {c: {"status": A.ON_TRACK}}
    assert adaptive.recommend_level(c, report, [])[0] == 2
    report = {c: {"status": A.DEMONSTRATED}}
    assert adaptive.recommend_level(c, report, [])[0] == 3


def test_level_moves_with_guided_outcomes(empty_report):
    c, r = "hypothesis_testing", empty_report
    assert adaptive.recommend_level(c, r, [hist(1, adaptive.MASTERED)])[0] == 2
    assert adaptive.recommend_level(c, r, [hist(3, adaptive.MASTERED)])[0] == 3
    assert adaptive.recommend_level(c, r, [hist(2, adaptive.SUPPORTED)])[0] == 2
    assert adaptive.recommend_level(
        c, r, [hist(2, adaptive.SUPPORTED), hist(2, adaptive.SUPPORTED)])[0] == 3
    assert adaptive.recommend_level(c, r, [hist(2, adaptive.NOT_SOLVED)])[0] == 1
    assert adaptive.recommend_level(c, r, [hist(1, adaptive.NOT_SOLVED)])[0] == 1
    # other topics' history is ignored
    other = [hist(3, adaptive.MASTERED, comp="probability")]
    assert adaptive.recommend_level(c, r, other)[0] == 1


def test_recommend_topic_follows_graph(empty_report):
    graph = A.load_graph()
    topic, _ = adaptive.recommend_topic(empty_report, graph, [])
    assert topic in graph and not graph[topic]["prerequisites"]


def test_store_records_guided_sessions(tmp_path):
    store = ProgressStore(tmp_path / "p.db")
    p = generate("probability", 2, 1)
    store.record_guided("synthetic-1", p, adaptive.summarize_session(
        [turn("complete solution")]))
    store.record_guided("synthetic-1", generate("probability", 3, 2),
                        adaptive.summarize_session([turn("wrong answer")]))
    h = store.guided_history("synthetic-1")
    assert [x["level"] for x in h] == [3, 2]  # most recent first
    assert h[0]["outcome"] == adaptive.NOT_SOLVED
    assert "statement" not in h[0]  # no problem or message text stored
    assert store.delete_learner("synthetic-1") == 2
    assert store.guided_history("synthetic-1") == []


# --- final-answer check ---------------------------------------------------------

def correct_responses(answers):
    return [a["value"] if a["type"] == "number" else a["answer"]
            for a in answers]


def test_every_problem_has_checkable_answers():
    for c in GENERATORS:
        for lv in LEVELS:
            for seed in range(30):
                answers = generate(c, lv, seed)["answers"]
                assert answers
                assert all(check_answers(answers, correct_responses(answers)))


def test_check_answers_formats_and_wrong_values():
    answers = generate("hypothesis_testing", 3, 7)["answers"]
    # z = 1.2108, p = 0.226, CI [-0.0046, 0.0196], "Extend the test"
    assert check_answers(answers, ["1.21", "0,226", "-0.0046", "1.96%", 2]) \
        == [True] * 5
    assert check_answers(answers, ["1.5", "", "abc", "1.96", 0]) \
        == [False] * 5  # a bare 1.96 is not read as 1.96%
    assert parse_number(" 1 250 ") == 1250 and parse_number("x") is None


def test_answer_check_decides_solved():
    s = adaptive.summarize_session([turn("asking about concepts")],
                                   solved=True, wrong_submissions=0)
    assert s["outcome"] == adaptive.MASTERED
    s = adaptive.summarize_session([turn("complete solution")], solved=False)
    assert s["outcome"] == adaptive.NOT_SOLVED  # MIT label does not override
    s = adaptive.summarize_session([], solved=True, wrong_submissions=2)
    assert s["outcome"] == adaptive.SUPPORTED and s["errors"] == 2
