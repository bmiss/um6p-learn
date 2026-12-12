"""MIT Learn catalogue integration (mit-learn, BSD-3-Clause).

mit-learn is MIT Open Learning's discovery portal (learn.mit.edu). Rather
than running its stack (Django, OpenSearch, Qdrant, Keycloak), we call the
public, unauthenticated search endpoints it exposes:

* ``/api/v1/learning_resources_search/``: keyword search (OpenSearch),
  used for whole **courses**;
* ``/api/v0/vector_learning_resources_search/``: semantic search (Qdrant),
  used for **videos** (better precision on narrow topics; v0 = unstable).

Privacy: only the fixed topic queries below are sent, never student text.
Results are links to MIT material (mostly OCW, CC BY-NC-SA): nothing is
copied into the course, and none of it has been reviewed by UM6P faculty.

When the API is unreachable, results come from a snapshot written by
``scripts/snapshot_mit_learn.py``.
"""
import json
import re
from datetime import date
from pathlib import Path

import requests

API = "https://api.learn.mit.edu"
KEYWORD_PATH = "/api/v1/learning_resources_search/"
VECTOR_PATH = "/api/v0/vector_learning_resources_search/"
SNAPSHOT_PATH = Path(__file__).with_name("mit_learn_snapshot.json")
USER_AGENT = "um6p-learn-prototype"

# Fixed searches per competency (pedagogy/competencies.json), tuned by
# inspecting live results on 6 December 2026.
TOPIC_QUERIES = {
    "descriptive_statistics": {"courses": "statistics data analysis",
                               "videos": "descriptive statistics summary"},
    "probability": {"courses": "probability",
                    "videos": "conditional probability Bayes rule"},
    "random_variables": {"courses": "probability random variables",
                         "videos": "probability distributions random "
                                   "variables binomial normal"},
    "sampling_distributions": {"courses": "central limit theorem",
                               "videos": "central limit theorem sampling "
                                         "distribution"},
    "confidence_intervals": {"courses": "confidence intervals",
                             "videos": "confidence intervals"},
    "hypothesis_testing": {"courses": "hypothesis testing",
                           "videos": "null hypothesis significance level "
                                     "p-value type I error"},
    "categorical_data": {"courses": "chi-square test",
                         "videos": "chi-square test categorical data"},
    "simple_regression": {"courses": "linear regression",
                          "videos": "simple linear regression"},
    "multiple_regression": {"courses": "multiple regression",
                            "videos": "multiple linear regression"},
    "logistic_regression": {"courses": "logistic regression",
                            "videos": "logistic regression"},
    "model_selection": {"courses": "ridge regression",
                        "videos": "regularization lasso ridge model "
                                  "selection cross-validation"},
}

# Generic chapter-intro clips that carry little topical value.
_SKIP_TITLE = re.compile(r"lecture overview|^s\d+\.\d+ supplement", re.I)


def _course_from_url(url: str) -> str | None:
    """'.../courses/15-071-the-analytics-edge-spring-2017/...' -> readable."""
    m = re.search(r"ocw\.mit\.edu/courses/([^/]+)/", url or "")
    if not m:
        return None
    slug = m.group(1)
    num = re.match(r"(\d+)-(\d+[a-z]*)-(.*)", slug)
    res = re.match(r"res-([a-z\d]+)-(\d+[a-z]*)-(.*)", slug)
    if num:
        number, rest = f"{num.group(1)}.{num.group(2).upper()}", num.group(3)
    elif res:
        number = f"RES.{res.group(1).upper()}-{res.group(2).upper()}"
        rest = res.group(3)
    else:
        number, rest = None, slug
    term = re.search(r"-(fall|spring|summer|january-iap)-(\d{4})$", rest)
    if term:
        rest = rest[:term.start()]
    name = rest.replace("-", " ").title()
    label = f"{number} {name}" if number else name
    if term:
        label += f" ({term.group(1).replace('-', ' ').title()} {term.group(2)})"
    return label


def normalize(raw: dict) -> dict:
    offered = raw.get("offered_by") or {}
    description = re.sub(r"<[^>]+>", " ", raw.get("description") or "")
    description = " ".join(description.split())
    if len(description) > 240:
        description = description[:240].rsplit(" ", 1)[0] + "…"
    return {
        "title": (raw.get("title") or "").strip(),
        "url": raw.get("url") or raw.get("learn_url"),
        "type": raw.get("resource_type"),
        "offered_by": offered.get("name"),
        "free": bool(raw.get("free")),
        "license_cc": bool(raw.get("license_cc")),
        "course": (_course_from_url(raw.get("url"))
                   if raw.get("resource_type") != "course" else None),
        "description": description,
    }


class MITLearnClient:
    def __init__(self, base_url: str = API, timeout: float = 20,
                 session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", USER_AGENT)

    def _get(self, path: str, params: dict) -> list[dict]:
        r = self.session.get(self.base_url + path, params=params,
                             timeout=self.timeout)
        r.raise_for_status()
        return r.json().get("results", [])

    def search(self, query: str, resource_type: str = "course",
               semantic: bool = False, limit: int = 5) -> list[dict]:
        params = {"q": query, "free": "true", "resource_type": resource_type,
                  "limit": limit}
        raw = self._get(VECTOR_PATH if semantic else KEYWORD_PATH, params)
        out, seen = [], set()
        for item in map(normalize, raw):
            key = (item["title"].lower(), item["course"])
            if (not item["url"] or item["url"] in seen or key in seen
                    or _SKIP_TITLE.search(item["title"])):
                continue
            seen.update({item["url"], key})
            out.append(item)
            if len(out) == limit:  # vector endpoint ignores ``limit``
                break
        return out

    def topic_resources(self, competency: str, n_courses: int = 3,
                        n_videos: int = 5) -> dict:
        q = TOPIC_QUERIES[competency]
        return {"courses": self.search(q["courses"], "course",
                                       limit=n_courses),
                "videos": self.search(q["videos"], "video", semantic=True,
                                      limit=n_videos)}


def load_snapshot(path: Path = SNAPSHOT_PATH) -> dict:
    if not path.exists():
        return {"date": None, "topics": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def resources_for(competency: str, client: MITLearnClient | None = None,
                  snapshot: dict | None = None) -> dict:
    """Live results, or the snapshot if the API fails.

    Returns ``{"courses": [...], "videos": [...], "source": "live" |
    "snapshot", "date": iso-date, "error": str | None}``.
    """
    try:
        data = (client or MITLearnClient()).topic_resources(competency)
        return {**data, "source": "live", "date": date.today().isoformat(),
                "error": None}
    except (requests.RequestException, ValueError, KeyError) as exc:
        snap = snapshot if snapshot is not None else load_snapshot()
        topic = snap.get("topics", {}).get(competency,
                                           {"courses": [], "videos": []})
        return {**topic, "source": "snapshot", "date": snap.get("date"),
                "error": str(exc)}


def match_competency(question: str, graph: dict, embed) -> tuple[str, float]:
    """Pick the competency closest to ``question`` (computed locally).

    ``embed`` maps a list of strings to normalized vectors (the retriever's
    sentence-transformer). The question never leaves the machine.
    """
    ids = list(graph)
    texts = [f"{graph[c]['title']}. {TOPIC_QUERIES[c]['videos']}" for c in ids]
    vectors = embed([question] + texts)
    q, rest = vectors[0], vectors[1:]
    scores = [float(sum(a * b for a, b in zip(q, v))) for v in rest]
    best = max(range(len(ids)), key=scores.__getitem__)
    return ids[best], scores[best]
