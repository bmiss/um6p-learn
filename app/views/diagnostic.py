"""Diagnostic assessment, competency report and learning path (V0.3)."""
import pandas as pd
import streamlit as st

from app.shared import mit_learn_panel
from database.progress import ProgressStore
from pedagogy import assessment as A
from pedagogy.problem_generator import LEVELS

st.title("Diagnostic & Progress")
st.warning("Prototype: diagnostic items are drafts awaiting professor "
           "approval. Use a synthetic learner ID only; thresholds are "
           "illustrative, not validated measures of mastery.")


@st.cache_resource
def resources():
    return A.load_graph(), A.load_questions(), ProgressStore()


graph, questions, store = resources()
by_id = {q["id"]: q for q in questions}

learner = st.text_input(
    "Learner ID (pseudonymous, synthetic)",
    st.session_state.get("learner_id", "demo-learner-01")).strip()
st.session_state.learner_id = learner  # shared with the guided tutor
if not learner:
    st.stop()

quiz_tab, report_tab = st.tabs(["Take an assessment", "My progress"])

with quiz_tab:
    kind = st.radio("Assessment", ["Full diagnostic (2 items per topic)",
                                   "Practice one topic (3 items)"],
                    horizontal=True)
    topic = None
    if kind.startswith("Practice"):
        topic = st.selectbox("Topic", A.topological_order(graph),
                             format_func=lambda c: graph[c]["title"])
    if st.button("Start new assessment", type="primary"):
        answered = [a["question_id"] for a in store.attempts(learner)]
        if topic:
            chosen = A.select_questions(questions, [topic], 3, answered)
        else:
            chosen = A.select_questions(questions, A.topological_order(graph),
                                        2, answered)
        st.session_state.quiz = {"ids": [q["id"] for q in chosen],
                                 "session": store.new_session_id(),
                                 "submitted": False, "learner": learner}

    quiz = st.session_state.get("quiz")
    if quiz and quiz["learner"] == learner:
        with st.form("quiz_form"):
            responses = {}
            for i, qid in enumerate(quiz["ids"], 1):
                q = by_id[qid]
                st.markdown(f"**{i}. {q['prompt']}**  \n"
                            f"<small>{graph[q['competency']]['title']}"
                            f"</small>", unsafe_allow_html=True)
                if q["type"] == "mcq":
                    choice = st.radio("Answer", q["options"], index=None,
                                      key=f"q_{quiz['session']}_{qid}",
                                      label_visibility="collapsed")
                    responses[qid] = (None if choice is None
                                      else q["options"].index(choice))
                else:
                    responses[qid] = st.text_input(
                        "Numeric answer", key=f"q_{quiz['session']}_{qid}",
                        label_visibility="collapsed")
            submitted = st.form_submit_button("Submit answers",
                                              disabled=quiz["submitted"])
        if submitted and not quiz["submitted"]:
            quiz["submitted"] = True
            quiz["results"] = {}
            for qid, resp in responses.items():
                ok = A.grade(by_id[qid], resp)
                quiz["results"][qid] = ok
                store.record(learner, quiz["session"], by_id[qid], resp, ok)
        if quiz["submitted"]:
            results = quiz["results"]
            st.subheader(f"Score: {sum(results.values())}/{len(results)}")
            for qid, ok in results.items():
                q = by_id[qid]
                answer = (q["options"][q["answer"]] if q["type"] == "mcq"
                          else q["answer"])
                with st.expander(("✅ " if ok else "❌ ") + q["prompt"][:90]):
                    st.markdown(f"**Answer:** {answer}  \n{q['explanation']}")
                    if not ok and st.button(
                            "Work through this item step by step with the "
                            "Guided Problem Tutor", key=f"guide_{qid}"):
                        st.session_state.guided_request = f"Q-{qid}"
                        st.switch_page("views/guided_tutor.py")
            st.info("See *My progress* for your updated learning path.")

with report_tab:
    attempts = store.attempts(learner)
    report = A.competency_report(attempts, graph)
    rows = [{"Competency": r["title"],
             "Score": "—" if r["score"] is None else f"{r['score']:.0%}",
             "Attempts": r["attempts"], "Sessions": r["sessions"],
             "Threshold": f"{r['threshold']:.0%}", "Status": r["status"]}
            for name, r in ((n, report[n]) for n in A.topological_order(graph))]
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 width="stretch")
    st.subheader("Recommended next steps")
    recs = A.recommendations(report, graph)
    if not recs:
        st.write("No recommendation yet: take the full diagnostic.")
    for r in recs:
        node = graph[r["competency"]]
        st.markdown(f"- **{r['action']}: {node['title']}** — {r['reason']}. "
                    f"Course material: {', '.join(node['sources'])}")
        mit_learn_panel(r["competency"])
    history = store.guided_history(learner)
    if history:
        st.subheader("Guided practice (adaptive problems)")
        st.dataframe(pd.DataFrame([{
            "Topic": graph[h["competency"]]["title"],
            "Level": LEVELS[h["level"]], "Outcome": h["outcome"],
            "Messages": h["turns"], "Date": h["created_at"][:10]}
            for h in history]), hide_index=True, width="stretch")
    st.caption(f"Status '{A.DEMONSTRATED}' requires meeting the threshold in "
               f"{A.REPEATED_SESSIONS} separate sessions. "
               f"Scores are simple proportions of correct answers.")
    with st.expander("Delete this learner's stored attempts"):
        if st.button("Delete all attempts and practice records for this ID"):
            st.success(f"Deleted {store.delete_learner(learner)} attempts.")
            st.session_state.pop("quiz", None)
