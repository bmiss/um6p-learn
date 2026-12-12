"""Cached resources and display helpers shared by the Streamlit views."""
import streamlit as st

from core.retriever import CourseRetriever
from core.tutor import BusinessStatisticsTutor


@st.cache_resource(show_spinner="Loading course index…")
def get_retriever():
    return CourseRetriever()


def friendly_error(exc) -> str:
    """Readable message for provider errors (free tiers are rate-limited)."""
    from openai import NotFoundError, RateLimitError
    if isinstance(exc, RateLimitError):
        return ("The language-model provider's free-tier rate limit was "
                "reached. Wait about a minute and send your message again.")
    if isinstance(exc, NotFoundError):
        return (f"The provider does not offer this model ({exc}). Set "
                "`LLM_MODEL` in `.env` to a model from its current list.")
    return f"Tutor error: {exc}"


@st.cache_resource
def get_tutor():
    return BusinessStatisticsTutor()


def display_sources(passages, key_prefix=""):
    with st.expander("Retrieved course sources"):
        for i, d in enumerate(passages, 1):
            st.markdown(f"**[S{i}] {d['source']}**")
            st.caption(f"Page {d['page']} | Similarity {d['score']:.2f}")
            st.text(d["text"])


def ask_tutor_to_interpret(results_text, retrieval_query, key):
    """Button that sends deterministic results to the tutor for explanation."""
    if not st.button("Ask the tutor to interpret these results", key=key):
        return
    try:
        retriever, tutor = get_retriever(), get_tutor()
    except Exception as exc:  # index missing, etc.
        st.error(f"Tutor unavailable: {exc}")
        return
    with st.spinner("Searching course materials…"):
        try:
            passages = retriever.search(retrieval_query, top_k=4)
            st.markdown(tutor.interpret(results_text, passages))
            display_sources(passages)
        except Exception as exc:
            st.error(f"Tutor error: {exc}")


def fmt(value, digits=4):
    if isinstance(value, float):
        return f"{value:.{digits}g}" if abs(value) < 1e-3 and value != 0 \
            else f"{value:.{digits}f}"
    return str(value)


# --- MIT Learn catalogue (mit-learn) ----------------------------------------

@st.cache_data(ttl=24 * 3600, show_spinner="Searching MIT Learn…")
def mit_learn_resources(competency: str) -> dict:
    from integrations.mit.learn_catalog import resources_for
    return resources_for(competency)


def match_question_competency(question: str):
    """Closest competency to a question, computed locally (no data sent)."""
    from integrations.mit.learn_catalog import match_competency
    from pedagogy.assessment import load_graph
    model = get_retriever().model
    return match_competency(
        question, load_graph(),
        lambda texts: model.encode(texts, normalize_embeddings=True))


def _resource_line(r: dict) -> str:
    origin = f" · from *{r['course']}*" if r.get("course") else ""
    who = r.get("offered_by") or "MIT"
    licence = " · CC licence" if r.get("license_cc") else ""
    return f"- [{r['title']}]({r['url']}) — {who}{origin}{licence}"


def mit_learn_panel(competency: str, title: str | None = None,
                    expanded: bool = False, show_descriptions: bool = False):
    """Free MIT Open Learning courses and videos for one competency."""
    from pedagogy.assessment import load_graph
    label = title or load_graph()[competency]["title"]
    with st.expander(f"MIT Open Learning resources: {label}",
                     expanded=expanded):
        data = mit_learn_resources(competency)
        if data["source"] == "snapshot":
            st.caption(f"MIT Learn is unreachable; showing the saved "
                       f"snapshot of {data['date'] or 'unknown date'}.")
        if not data["courses"] and not data["videos"]:
            st.write("No MIT resources found for this topic.")
            return
        for heading, key in (("Courses", "courses"), ("Videos", "videos")):
            if data[key]:
                st.markdown(f"**{heading}**")
                for r in data[key]:
                    st.markdown(_resource_line(r))
                    if show_descriptions and r.get("description"):
                        st.caption(r["description"])
        st.caption("Found through MIT Learn (learn.mit.edu, mit-learn). "
                   "Free external material, not reviewed by UM6P faculty: "
                   "use the course slides as the reference.")
