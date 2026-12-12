import requests

from integrations.mit import learn_catalog as L
from pedagogy.assessment import load_graph
from tests.conftest import FakeEmbedder


class FakeResponse:
    def __init__(self, results, status=200):
        self.results, self.status_code = results, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self):
        return {"results": self.results}


class FakeSession:
    def __init__(self, results=None, fail=False):
        self.headers, self.calls = {}, []
        self.results, self.fail = results or [], fail

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        if self.fail:
            raise requests.ConnectionError("offline")
        return FakeResponse(self.results)


RAW = [
    {"title": "Video 3: Logistic Regression", "resource_type": "video",
     "url": "https://ocw.mit.edu/courses/15-071-the-analytics-edge-spring-"
            "2017/resources/video-3/", "free": True, "license_cc": True,
     "offered_by": {"name": "MIT OpenCourseWare"},
     "description": "<p>Logistic   regression</p>"},
    {"title": "05.1 Lecture Overview", "resource_type": "video",
     "url": "https://ocw.mit.edu/courses/res-6-012-introduction-to-"
            "probability-spring-2018/resources/x/", "offered_by": {}},
    {"title": "Video 3: Logistic Regression", "resource_type": "video",
     "url": "https://ocw.mit.edu/courses/15-071-the-analytics-edge-spring-"
            "2017/resources/video-3-dup/", "offered_by": {}},
]


def test_every_competency_has_queries():
    assert set(L.TOPIC_QUERIES) == set(load_graph())


def test_course_labels_from_ocw_urls():
    assert L._course_from_url(RAW[0]["url"]) == \
        "15.071 The Analytics Edge (Spring 2017)"
    assert L._course_from_url(RAW[1]["url"]) == \
        "RES.6-012 Introduction To Probability (Spring 2018)"
    assert L._course_from_url("https://www.edx.org/x") is None


def test_search_normalizes_filters_and_sends_only_topic_query():
    session = FakeSession(RAW)
    client = L.MITLearnClient(session=session)
    out = client.search("logistic regression", "video", semantic=True)
    assert [r["title"] for r in out] == ["Video 3: Logistic Regression"]
    assert out[0]["description"] == "Logistic regression"
    assert out[0]["course"].startswith("15.071")
    url, params = session.calls[0]
    assert url.endswith(L.VECTOR_PATH)
    assert params == {"q": "logistic regression", "free": "true",
                      "resource_type": "video", "limit": 5}


def test_offline_falls_back_to_snapshot():
    snap = {"date": "2026-12-06", "topics": {"probability": {
        "courses": [{"title": "Snap course"}], "videos": []}}}
    client = L.MITLearnClient(session=FakeSession(fail=True))
    out = L.resources_for("probability", client=client, snapshot=snap)
    assert out["source"] == "snapshot" and out["date"] == "2026-12-06"
    assert out["courses"][0]["title"] == "Snap course"


def test_shipped_snapshot_covers_all_topics():
    snap = L.load_snapshot()
    assert set(snap["topics"]) == set(L.TOPIC_QUERIES)
    for topic in snap["topics"].values():
        assert topic["courses"] or topic["videos"]
        for r in topic["courses"] + topic["videos"]:
            assert r["url"].startswith("https://") and r["free"]


def test_match_competency_is_local():
    graph = load_graph()
    emb = FakeEmbedder()
    embed = lambda texts: emb.encode(texts, normalize_embeddings=True)
    cid, score = L.match_competency(graph["logistic_regression"]["title"],
                                    graph, embed)
    assert cid in graph and -1.0 <= score <= 1.0
