"""Course-grounded chat tutor (guide section 11)."""
import streamlit as st

from app.shared import (display_sources, friendly_error, get_retriever,
                        get_tutor, match_question_competency,
                        mit_learn_panel)
from core.config import llm_setup_hint

st.title("UM6P Learn 2030")
st.subheader("Business Statistics AI Tutor")
st.caption("AI-powered personalized learning environment")

# Minimum similarity between a question and a topic before suggesting MIT
# resources. On evaluation/eval_set.jsonl, off-topic questions score at most
# 0.17 and course questions mostly 0.25-0.75.
MIT_TOPIC_MIN_SCORE = 0.25

MODE_HELP = {
    "Explain": "Progressive explanation with a business example",
    "Socratic": "One hint and one guiding question",
    "Practice": "A new, ungraded practice exercise",
    "Python": "Illustrative Python code (never executed automatically)"}

with st.sidebar:
    mode = st.radio("Learning mode", list(MODE_HELP),
                    captions=list(MODE_HELP.values()))
    st.markdown("Probability · Inference · Regression · Logistic · "
                "Model selection")
    with st.expander("Retrieval settings"):
        top_k = st.slider("Passages per answer", 2, 10, 5)
        hybrid = st.toggle("Hybrid keyword + semantic search", value=False)
    if st.button("New conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

try:
    retriever = get_retriever()
    tutor = get_tutor()
except Exception as exc:
    st.error(f"Initialization failed: {exc}")
    st.stop()

if tutor.retrieval_only:
    st.info(f"Retrieval-only mode: no language model configured "
            f"({llm_setup_hint()}), so the tutor lists relevant course "
            "passages instead of generating answers.")

if not st.session_state.messages:
    st.markdown("**Try:** *What is a p-value?* · *Why can R-squared be high "
                "while an individual coefficient is insignificant?* · "
                "*Give me a hint for constructing a 95% confidence interval.*")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            display_sources(message["sources"])
        if message.get("mit_topic"):
            mit_learn_panel(message["mit_topic"])

question = st.chat_input("Ask a Business Statistics question...")
if question:
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching course materials..."):
            try:
                passages = retriever.search(question, top_k=top_k,
                                            hybrid=hybrid)
                answer = tutor.answer(question, passages, mode, history)
                st.markdown(answer)
                display_sources(passages)
                topic = None
                if passages:
                    topic, score = match_question_competency(question)
                    topic = topic if score >= MIT_TOPIC_MIN_SCORE else None
                if topic:
                    mit_learn_panel(topic)
                st.session_state.messages.append({
                    "role": "assistant", "content": answer,
                    "sources": passages, "mit_topic": topic})
            except Exception as exc:
                st.session_state.messages.pop()  # unanswered question
                st.error(friendly_error(exc))
