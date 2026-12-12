import json

import numpy as np
import pymupdf
import pytest

import ingest
from core.retriever import CourseRetriever
from tests.conftest import DOCS


# --- ingestion -----------------------------------------------------------

def test_chunk_text_overlap_and_no_redundant_tail():
    words = [f"w{i}" for i in range(200)]
    chunks = ingest.chunk_text(" ".join(words), size=150, overlap=35)
    assert len(chunks) == 2
    assert chunks[0].split()[-35:] == chunks[1].split()[:35]
    assert chunks[1].split()[-1] == "w199"


def test_chunk_text_short_and_empty():
    assert ingest.chunk_text("a b c") == ["a b c"]
    assert ingest.chunk_text("") == []


def test_collapse_overlays_keeps_complete_slide():
    pages = [(1, "Title A"), (2, "Title A point one"),
             (3, "Title A point one point two"), (4, "Other slide")]
    assert ingest.collapse_overlays(pages) == [
        (3, "Title A point one point two"), (4, "Other slide")]


def _make_pdf(path, pages):
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    doc.save(path)


def test_load_documents_maps_source_and_page(tmp_path):
    _make_pdf(tmp_path / "Lecture_X.pdf", ["first page text",
                                           "second page about variance"])
    docs = ingest.load_documents(tmp_path)
    assert [(d["source"], d["page"]) for d in docs] == [
        ("Lecture_X.pdf", 1), ("Lecture_X.pdf", 2)]
    assert "variance" in docs[1]["text"]


def test_build_index_on_empty_folder_raises(tmp_path):
    with pytest.raises(RuntimeError, match="No readable PDF"):
        ingest.build_index(course_dir=tmp_path, index_dir=tmp_path / "idx")


# --- retrieval -----------------------------------------------------------

def test_index_metadata_alignment_is_checked(index_dir, embedder):
    np.save(index_dir / "embeddings.npy",
            np.zeros((len(DOCS) + 1, embedder.dim), dtype=np.float32))
    with pytest.raises(ValueError, match="do not match"):
        CourseRetriever(index_dir, model=embedder)


def test_missing_index_raises(tmp_path, embedder):
    with pytest.raises(FileNotFoundError):
        CourseRetriever(tmp_path, model=embedder)


def test_empty_index_raises(tmp_path, embedder):
    np.save(tmp_path / "embeddings.npy", np.zeros((0, 4)))
    (tmp_path / "documents.json").write_text(json.dumps(
        {"embedding_model": "fake", "documents": []}))
    with pytest.raises(ValueError, match="empty"):
        CourseRetriever(tmp_path, model=embedder)


@pytest.mark.parametrize("hybrid", [False, True])
def test_retrieves_known_concept_with_exact_source(index_dir, embedder,
                                                   hybrid):
    r = CourseRetriever(index_dir, model=embedder)
    top = r.search("what is a p-value under the null hypothesis",
                   top_k=2, hybrid=hybrid)[0]
    assert (top["source"], top["page"]) == ("Lecture_02.pdf", 7)
    assert -1.0 <= top["score"] <= 1.0001


def test_min_score_filters(index_dir, embedder):
    r = CourseRetriever(index_dir, model=embedder)
    assert r.search("couscous recipe", top_k=4, min_score=0.5) == []
    assert len(r.search("Poisson demand", top_k=4)) == 4
