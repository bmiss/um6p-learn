import math

import pytest
from scipy import stats

from database.progress import ProgressStore
from pedagogy import assessment as A


@pytest.fixture(scope="module")
def graph():
    return A.load_graph()


@pytest.fixture(scope="module")
def questions():
    return A.load_questions()


def attempts(comp, results, session="s1"):
    return [{"competency": comp, "correct": r, "session_id": session}
            for r in results]


def test_graph_valid_and_ordered(graph):
    order = A.topological_order(graph)
    for name, node in graph.items():
        for pre in node["prerequisites"]:
            assert order.index(pre) < order.index(name)


def test_cycle_detected():
    bad = {"a": {"prerequisites": ["b"], "threshold": 0.8},
           "b": {"prerequisites": ["a"], "threshold": 0.8}}
    with pytest.raises(ValueError, match="Cycle"):
        A.validate_graph(bad)


def test_question_bank_consistent(graph, questions):
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids))
    for q in questions:
        assert q["competency"] in graph
        if q["type"] == "mcq":
            assert 0 <= q["answer"] < len(q["options"])
    covered = {q["competency"] for q in questions}
    assert covered == set(graph), "every competency needs questions"
    assert all(sum(q["competency"] == c for q in questions) >= 3
               for c in graph)


def test_numeric_answer_keys_are_correct(questions):
    """Recompute every numeric key independently."""
    expected = {
        "D2": stats.tvar([4, 8, 6, 5, 7]),
        "P1": 0.3 * 0.5,
        "P2": 0.9 * 0.02 / (0.9 * 0.02 + 0.05 * 0.98),
        "R1": 0 * 0.5 + 1 * 0.3 + 2 * 0.2,
        "R2": stats.binom.pmf(0, 10, 0.1),
        "R3": 4 * 4,
        "R5": 4 + 9 + 2 * (-2),
        "S1": 12 / math.sqrt(36),
        "C1": 1.96 * 10 / math.sqrt(100),
        "C3": math.sqrt(0.4 * 0.6 / 600),
        "H3": 2 * stats.norm.sf(2.0),
        "K1": (2 - 1) * (3 - 1),
        "L1": 20 + 3 * 5,
        "L2": 0.8 ** 2,
        "L4": 0.5 * 10 / 2,
        "M4": 1 / (1 - 0.9),
        "G1": 1 / (1 + math.exp(0)),
        "G2": math.exp(0.693),
        "G3": 40 / (40 + 10),
    }
    numeric = {q["id"]: q for q in questions if q["type"] == "numeric"}
    assert set(numeric) == set(expected)
    for qid, value in expected.items():
        assert A.grade(numeric[qid], value), qid


def test_grading(questions):
    q_num = next(q for q in questions if q["id"] == "S1")
    assert A.grade(q_num, "2") and A.grade(q_num, "2,0")
    assert not A.grade(q_num, "2.5") and not A.grade(q_num, "abc")
    q_mcq = next(q for q in questions if q["id"] == "H2")
    assert A.grade(q_mcq, 0) and not A.grade(q_mcq, 1)
    assert not A.grade(q_mcq, None)


def test_status_requires_repeated_sessions(graph):
    one = A.competency_report(attempts("probability", [True, True]), graph)
    assert one["probability"]["status"] == A.ON_TRACK
    two = A.competency_report(attempts("probability", [True, True]) +
                              attempts("probability", [True, True], "s2"),
                              graph)
    assert two["probability"]["status"] == A.DEMONSTRATED
    weak = A.competency_report(attempts("probability", [True, False, False]),
                               graph)
    assert weak["probability"]["status"] == A.NEEDS_REVIEW
    few = A.competency_report(attempts("probability", [True]), graph)
    assert few["probability"]["status"] == A.NOT_ASSESSED


def test_recommends_prerequisites_before_weak_topic(graph):
    data = (attempts("simple_regression", [False, False]) +
            attempts("hypothesis_testing", [False, True, False]) +
            attempts("descriptive_statistics", [True, True]))
    recs = A.recommendations(A.competency_report(data, graph), graph)
    order = [r["competency"] for r in recs]
    assert order.index("hypothesis_testing") < order.index("simple_regression")
    assert order.index("sampling_distributions") < \
        order.index("hypothesis_testing")


def test_select_questions_prefers_unseen(questions):
    probs = [q["id"] for q in questions if q["competency"] == "probability"]
    chosen = A.select_questions(questions, ["probability"], 2,
                                answered_ids=probs[:2], seed=0)
    assert probs[2] in [q["id"] for q in chosen]


def test_progress_store_roundtrip(tmp_path, questions):
    store = ProgressStore(tmp_path / "p.db")
    sid = store.new_session_id()
    store.record("learner-x", sid, questions[0], 1, True)
    store.record("learner-x", sid, questions[1], "3", False)
    store.record("learner-y", sid, questions[0], 0, False)
    rows = store.attempts("learner-x")
    assert [r["correct"] for r in rows] == [True, False]
    assert rows[0]["competency"] == questions[0]["competency"]
    assert store.delete_learner("learner-x") == 2
    assert store.attempts("learner-x") == []
    assert len(store.attempts("learner-y")) == 1
