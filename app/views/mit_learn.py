"""MIT Open Learning resources per course topic (mit-learn integration)."""
import streamlit as st

from app.shared import mit_learn_panel
from integrations.mit.learn_catalog import TOPIC_QUERIES
from pedagogy.assessment import load_graph, topological_order

st.title("MIT Open Learning resources")
st.caption("Discovery layer: MIT Open Learning's *mit-learn* catalogue "
           "(learn.mit.edu, BSD-3 licence), queried through its public "
           "search API. Free MIT OpenCourseWare and MITx material matched "
           "to each topic of this course.")

graph = load_graph()
order = topological_order(graph)
topic = st.selectbox("Course topic", order,
                     format_func=lambda c: graph[c]["title"])
mit_learn_panel(topic, expanded=True, show_descriptions=True)

with st.expander("How this works"):
    q = TOPIC_QUERIES[topic]
    st.markdown(
        f"- **Courses** come from MIT Learn's keyword search "
        f"(`{q['courses']}`), **videos** from its semantic search "
        f"(`{q['videos']}`). Free resources only.\n"
        "- Only these fixed topic queries are sent to MIT. Student "
        "questions and answers never leave this application.\n"
        "- Results are cached for 24 hours. If MIT Learn cannot be reached, "
        "a saved snapshot is shown (refresh it with "
        "`python scripts/snapshot_mit_learn.py`).\n"
        "- The same panel appears under tutor answers, guided problems and "
        "diagnostic recommendations.")
