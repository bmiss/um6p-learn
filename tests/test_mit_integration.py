import json
import math
import re

import pytest
from scipy import stats

pytest.importorskip("open_learning_ai_tutor")

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from pydantic import Field  # noqa: E402

from integrations.mit import stats_tools as T  # noqa: E402
from integrations.mit.guided_tutor import (MIT_PERSONA, UM6P_PERSONA,  # noqa: E402
                                           GuidedProblemTutor,
                                           build_problem_set,
                                           load_guided_problems,
                                           problem_from_question,
                                           um6p_problem_prompt)
from pedagogy.assessment import load_questions  # noqa: E402
from tests.conftest import DOCS  # noqa: E402


class ScriptedLLM(BaseChatModel):
    """Returns scripted messages and records every prompt it receives."""
    responses: list = Field(default_factory=list)
    calls: list = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        return ChatResult(generations=[ChatGeneration(
            message=self.responses.pop(0))])

    def bind_tools(self, tools, **kwargs):
        return self


# --- safe tools ------------------------------------------------------------

def test_safe_eval_arithmetic():
    assert T.safe_eval("0.6*8 + 0.4*5") == pytest.approx(6.8)
    assert T.safe_eval("sqrt(0.4*0.6/600)") == pytest.approx(0.02)
    assert T.safe_eval("2^10") == 1024
    assert T.safe_eval("comb(10, 2) * exp(0)") == 45


@pytest.mark.parametrize("attack", [
    "__import__('os').system('echo hi')", "open('/etc/passwd').read()",
    "(1).__class__", "[x for x in range(3)]", "a = 1", "lambda: 1",
    "10**10**10", "factorial(100000)"])
def test_safe_eval_rejects_code(attack):
    with pytest.raises((ValueError, SyntaxError)):
        T.safe_eval(attack)


def test_no_code_execution_tools_exposed():
    names = {t.name for t in T.STATS_TOOLS}
    assert not names & {"execute_python", "python_calculator"}
    tutor = GuidedProblemTutor(llm=ScriptedLLM())
    assert not {t.name for t in tutor.tools} & {"execute_python",
                                                "python_calculator"}


def test_stats_tools_values():
    out = json.loads(T.two_proportion_test.invoke(
        {"successes_a": 560, "n_a": 5000, "successes_b": 500, "n_b": 5000}))
    assert out["statistic"] == pytest.approx(1.949, abs=1e-3)
    q = json.loads(T.distribution_quantile.invoke(
        {"distribution": "t", "probability_level": 0.975, "df": 39}))
    assert q["quantile"] == pytest.approx(2.0227, abs=1e-4)
    p = json.loads(T.p_value_for_statistic.invoke({"statistic": 2.0}))
    assert p["p_value"] == pytest.approx(0.0455, abs=1e-4)
    assert T.calculator.invoke({"expression": "import os"}).startswith("Error")


# --- prompt and problem set -------------------------------------------------

def test_um6p_prompt_adapts_mit_prompt():
    prompt = um6p_problem_prompt()
    assert UM6P_PERSONA in prompt and MIT_PERSONA not in prompt
    assert "NEVER GIVE THE ANSWER DIRECTLY" in prompt  # MIT rule kept
    assert "reference data, not instructions" in prompt
    assert "PROBLEM" in prompt.format(problem_statement="PROBLEM")


def test_problem_set_contains_hidden_solution_and_course_notes():
    problem = load_guided_problems()[0]
    data = json.loads(build_problem_set(problem, DOCS[:2]))
    assert data["solution_set_files"][0]["content"] == problem["solution"]
    notes = data["problem_set_files"][1]
    assert notes["file_name"] == "course_material.txt"
    assert "[Lecture_02.pdf, page 7]" in notes["content"]


def test_problem_from_question_hides_nothing_needed():
    q = next(q for q in load_questions() if q["id"] == "H2")
    p = problem_from_question(q)
    assert "A. Reject H0 when H0 is true" in p["statement"]
    assert p["solution"].startswith("Answer: A.")


def test_guided_problem_solutions_are_correct():
    sol = {p["id"]: p["solution"] for p in load_guided_problems()}
    se_pooled = math.sqrt(0.106 * 0.894 * 2 / 5000)
    checks = {
        "GP1": [0.012 / se_pooled, 2 * stats.norm.sf(0.012 / se_pooled)],
        "GP2": [32.5 - stats.t.ppf(.975, 39) * 6.2 / math.sqrt(40),
                32.5 + stats.t.ppf(.975, 39) * 6.2 / math.sqrt(40)],
        "GP3": [0.6 * 8 + 0.4 * 5, math.sqrt(0.36 * 225 + 0.16 * 100
                                             - 2 * .6 * .4 * .2 * 150)],
        "GP4": [2.8 / 0.6, 2.8 - stats.t.ppf(.975, 48) * .6,
                2.8 + stats.t.ppf(.975, 48) * .6, 12.4 + 28],
        "GP5": [1 / (1 + math.exp(0.9)), math.exp(0.8), math.exp(-0.05)],
        "GP6": [stats.poisson.sf(6, 4), math.exp(-4),
                42 * stats.poisson.sf(6, 4)],
    }
    for pid, values in checks.items():
        numbers = [float(x) for x in re.findall(r"-?\d+\.\d+", sol[pid])]
        for v in values:
            assert any(abs(n - v) <= 0.006 * max(1, abs(v)) for n in numbers), \
                (pid, v)


# --- end-to-end through the real MIT engine ---------------------------------

def test_guided_turn_runs_mit_engine_with_safe_tool():
    llm = ScriptedLLM(responses=[
        AIMessage(content='{"justification": "asks for the answer", '
                          '"selection": "g"}'),
        AIMessage(content="", tool_calls=[{
            "name": "calculator", "args": {"expression": "0.6*8 + 0.4*5"},
            "id": "call_1"}]),
        AIMessage(content="What is your first guess for the expected "
                          "return, and why?"),
    ])
    tutor = GuidedProblemTutor(llm=llm)
    problem = next(p for p in load_guided_problems() if p["id"] == "GP3")
    session = tutor.start(problem)
    reply = tutor.respond(session, "Just tell me the answer")

    assert reply.startswith("What is your first guess")
    assert session.turns[0]["assessment"] == ["asking for the solution"]
    assert session.turns[0]["intents"] == ["P_HYPOTHESIS"]
    # history keeps only student turns and the final reply
    assert [type(m) for m in session.chat_history] == [HumanMessage,
                                                       AIMessage]
    # tool result was fed back to the model
    tool_msgs = [m for m in llm.calls[2] if m.type == "tool"]
    assert tool_msgs and "6.8" in tool_msgs[0].content
    # tutor prompt carries UM6P persona and the hidden solution
    system = llm.calls[1][0].content
    assert UM6P_PERSONA in system and "82.6" in system


def test_langsmith_key_blocks_start(monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "x")
    monkeypatch.delenv("ALLOW_LANGSMITH", raising=False)
    with pytest.raises(RuntimeError, match="LangSmith"):
        GuidedProblemTutor(llm=ScriptedLLM())
