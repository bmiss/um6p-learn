"""Guided problem tutor powered by MIT open-learning-ai-tutor (V0.4–V0.6).

V0.6 adds adaptive practice: a new problem is generated for every session
(pedagogy/problem_generator.py, exact computed solutions) and its level
follows the learner's diagnostic results and guided outcomes
(pedagogy/adaptive.py).
"""
import pandas as pd
import streamlit as st
from langchain_core.messages import HumanMessage

from app.shared import friendly_error, get_retriever, mit_learn_panel
from core.config import llm_configured, llm_setup_hint
from database.progress import ProgressStore
from pedagogy import adaptive
from pedagogy import assessment as A
from pedagogy.problem_generator import LEVELS, check_answers, generate

st.title("Guided Problem Tutor")
st.caption("Pedagogical engine: MIT Open Learning *open-learning-ai-tutor* "
           "(MIT licence), adapted for UM6P. Works through one problem "
           "with you, step by step, without giving the answer away.")

try:
    from integrations.mit.guided_tutor import (GuidedProblemTutor,
                                               load_guided_problems,
                                               problem_from_question)
except ImportError as exc:
    st.error(f"MIT tutor library not installed ({exc}). Run "
             "`pip install -r requirements.txt` in a Python 3.12+ env.")
    st.stop()

ADAPTIVE = "Adaptive practice (new problem each time)"
SOURCES = [ADAPTIVE, "Course problems", "Diagnostic items", "My own problem"]


@st.cache_resource(show_spinner="Starting the MIT tutoring engine…")
def get_guided_tutor():
    try:
        retriever = get_retriever()
    except Exception:
        retriever = None
    return GuidedProblemTutor(retriever=retriever)


@st.cache_resource
def resources():
    return A.load_graph(), A.load_questions(), ProgressStore()


graph, question_list, store = resources()
guided = load_guided_problems()
questions = {q["id"]: q for q in question_list}
catalogue = {p["id"]: p for p in guided}
catalogue.update({f"Q-{qid}": problem_from_question(q)
                  for qid, q in questions.items()})

requested = st.session_state.pop("guided_request", None)


def record_outcome(solved: bool):
    """Store the active generated session's outcome once.

    Called with solved=True when the final answers pass the deterministic
    check, and with solved=False when the student stops or leaves a problem
    they have started.
    """
    meta = st.session_state.get("guided_meta") or {}
    session = st.session_state.get("guided")
    started = session and (session.turns or meta.get("wrong_submissions"))
    if (not session or meta.get("recorded")
            or not session.problem.get("generated") or not meta.get("learner")
            or (not solved and not started)):
        return None
    summary = adaptive.summarize_session(
        session.turns, solved=solved,
        wrong_submissions=meta.get("wrong_submissions", 0))
    store.record_guided(meta["learner"], session.problem, summary)
    meta["recorded"] = True
    meta["summary"] = summary
    return summary


def start_session(problem, learner):
    record_outcome(solved=False)  # leaving an unfinished problem
    st.session_state.guided = get_guided_tutor().start(problem)
    st.session_state.guided_meta = {"learner": learner, "recorded": False}


with st.sidebar:
    learner = st.text_input(
        "Learner ID (pseudonymous, synthetic)",
        st.session_state.get("learner_id", "demo-learner-01")).strip()
    st.session_state.learner_id = learner
    source = st.radio("Problem source", SOURCES,
                      index=2 if requested else 0)
    problem, start = None, False
    if source == ADAPTIVE:
        report = A.competency_report(store.attempts(learner), graph)
        history = store.guided_history(learner) if learner else []
        rec_topic, topic_reason = adaptive.recommend_topic(report, graph,
                                                           history)
        order = A.topological_order(graph)
        topic = st.selectbox("Topic", order, index=order.index(rec_topic),
                             format_func=lambda c: graph[c]["title"])
        if topic == rec_topic:
            st.caption(f"Suggested topic — {topic_reason}.")
        rec_level, level_reason = adaptive.recommend_level(topic, report,
                                                           history)
        level = st.select_slider("Difficulty", options=list(LEVELS),
                                 value=rec_level,
                                 format_func=lambda v: LEVELS[v],
                                 key=f"level_{topic}_{rec_level}")
        st.caption(f"Suggested: **{LEVELS[rec_level]}** — {level_reason}."
                   + ("" if level == rec_level else
                      " You chose a different level."))
        start = st.button("Generate a new problem", type="primary",
                          disabled=not learner)
        if start:
            problem = generate(topic, level)
    elif source == "Course problems":
        pid = st.selectbox("Problem", [p["id"] for p in guided],
                           format_func=lambda i: catalogue[i]["title"])
        problem = catalogue[pid]
    elif source == "Diagnostic items":
        ids = [f"Q-{q}" for q in questions]
        pid = st.selectbox("Item", ids,
                           index=ids.index(requested) if requested in ids
                           else 0,
                           format_func=lambda i: f"{i[2:]} — "
                           f"{catalogue[i]['statement'][:60]}…")
        problem = catalogue[pid]
    else:
        text = st.text_area("Paste a practice problem (not an assessed "
                            "exam question)", height=180)
        problem = {"id": "CUSTOM", "title": "Custom problem",
                   "competency": None, "statement": text.strip(),
                   "solution": None}
    if source != ADAPTIVE:
        start = st.button("Start / restart this problem", type="primary",
                          disabled=not problem["statement"])

if not llm_configured():
    st.info(f"The guided tutor needs a language model: {llm_setup_hint()}, "
            "then restart the app.")
    if problem:
        st.markdown(f"**Problem preview**\n\n{problem['statement']}")
    st.stop()

if start or requested:
    try:
        start_session(problem, learner)
    except Exception as exc:
        st.error(f"Could not start the guided tutor: {exc}")
        st.stop()

session = st.session_state.get("guided")
if session is None:
    st.markdown("Choose a problem source in the sidebar. **Adaptive "
                "practice** generates a new problem every time, at a level "
                "that follows your results.")
    st.stop()

meta = st.session_state.get("guided_meta", {})
with st.container(border=True):
    st.markdown(f"**{session.problem['title']}**\n\n"
                + session.problem["statement"].replace("\n", "  \n"))
    if session.problem.get("generated"):
        st.caption("Generated practice problem · solution computed by the "
                   "course statistics engine · seed "
                   f"{session.problem['seed']}")
if session.problem.get("competency"):
    mit_learn_panel(session.problem["competency"])

turn = 0
for msg in session.chat_history:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)
        if role == "assistant" and turn < len(session.turns):
            info = session.turns[turn]
            st.caption("MIT engine · assessed: "
                       + ", ".join(info["assessment"]) + " · intents: "
                       + ", ".join(info["intents"]))
            turn += 1

if meta.get("recorded"):
    s = meta["summary"]
    (st.success if s["solved"] else st.warning)(
        f"Outcome recorded: **{s['outcome']}** ({s['turns']} messages, "
        f"{s['errors']} with errors, {s['help_requests']} requests for the "
        f"answer or a calculation).")
    nxt = session.problem
    report = A.competency_report(store.attempts(meta["learner"]), graph)
    lv, why = adaptive.recommend_level(
        nxt["competency"], report, store.guided_history(meta["learner"]))
    st.markdown(f"Next problem on this topic: **{LEVELS[lv]}** — {why}.")
    if st.button("Next problem", type="primary"):
        try:
            start_session(generate(nxt["competency"], lv), meta["learner"])
        except Exception as exc:
            st.error(f"Could not start the guided tutor: {exc}")
            st.stop()
        st.rerun()
    st.stop()

prompt = st.chat_input("Your answer, attempt or question…")
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Assessing your message and planning a hint…"):
            try:
                get_guided_tutor().respond(session, prompt)
            except Exception as exc:
                st.error(friendly_error(exc))
                st.stop()
    st.rerun()

if session.problem.get("generated"):
    answers = session.problem["answers"]
    with st.expander("Submit my final answers", expanded=bool(session.turns)):
        st.caption("Work through the problem with the tutor, then enter your "
                   "final answers here. They are checked against the exact "
                   "solution (numbers: within 1% or 0.002; write "
                   "percentages with the % sign).")
        last = meta.get("last_check")
        with st.form(f"answers_{session.problem['id']}"):
            responses = []
            for i, a in enumerate(answers):
                mark = ("" if last is None else
                        " ✅" if last[i] else " ❌")
                if a["type"] == "choice":
                    pick = st.radio(a["label"] + mark, a["options"],
                                    index=None, key=f"ans_{session.problem['id']}_{i}")
                    responses.append(None if pick is None
                                     else a["options"].index(pick))
                else:
                    responses.append(st.text_input(a["label"] + mark,
                                                   key=f"ans_{session.problem['id']}_{i}"))
            submitted = st.form_submit_button("Check my answers",
                                              type="primary")
        if submitted:
            results = check_answers(answers, responses)
            meta["last_check"] = results
            if all(results):
                record_outcome(solved=True)
            else:
                meta["wrong_submissions"] = meta.get("wrong_submissions",
                                                     0) + 1
            st.rerun()
        if last is not None and not all(last):
            st.warning(f"{sum(last)}/{len(last)} correct. The ❌ answers are "
                       "not right yet: ask the tutor about them (the correct "
                       "values are not shown).")
    if session.turns or meta.get("wrong_submissions"):
        if st.button("Stop this problem (counts as not solved)"):
            record_outcome(solved=False)
            st.rerun()

with st.expander("How this tutor works"):
    st.markdown(
        "1. **Assessment:** the engine classifies your last message "
        "(e.g. numerical error, asking for the solution, partial answer).\n"
        "2. **Intent selection:** fixed pedagogical rules from MIT's "
        "research ([arXiv:2410.03781](https://arxiv.org/abs/2410.03781)) "
        "choose moves such as *ask for a hypothesis*, *self-correction* or "
        "*hint*.\n"
        "3. **Reply:** the model writes at most one hint, without revealing "
        "the solution. Calculations come from the course statistics engine, "
        "not from executing model-generated code.\n\n"
        "**Adaptive practice.** Each problem is generated with new numbers "
        "and a new business context; its solution is computed exactly, not "
        "written by the AI. You submit your final answers, which are checked "
        "exactly; MIT's per-message assessments measure how much support "
        "you needed. The outcome is recorded when your answers are correct "
        "or when you stop:\n"
        f"- *{adaptive.MASTERED}* (at most {adaptive.MAX_ERRORS_FOR_MASTERY} "
        f"error, counting wrong messages and wrong submissions, and "
        f"{adaptive.MAX_HELP_FOR_MASTERY} request "
        "for the answer): next problem one level up;\n"
        f"- *{adaptive.SUPPORTED}*: same level (up after two in a row);\n"
        f"- *{adaptive.NOT_SOLVED}* (you stopped or left the problem): one "
        "level down.\n\n"
        "Your first level on a topic comes from the diagnostic. Only these "
        "outcomes are stored, never the text of your messages.")

if source == ADAPTIVE and learner:
    hist = store.guided_history(learner)
    if hist:
        with st.expander("My practice history"):
            st.dataframe(pd.DataFrame([{
                "Topic": graph[h["competency"]]["title"],
                "Level": LEVELS[h["level"]], "Outcome": h["outcome"],
                "Messages": h["turns"], "With errors": h["errors"],
                "Date": h["created_at"][:10]} for h in hist]),
                hide_index=True, width="stretch")
