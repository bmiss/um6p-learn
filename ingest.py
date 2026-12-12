"""Build the course knowledge base (guide section 8).

Extracts text page by page from every PDF in data/courses/business_statistics,
chunks it, embeds the chunks with normalized Sentence-Transformer vectors and
saves vectors + source metadata to data/indexes/.

Changes relative to the guide's baseline:
* Beamer overlay pages (a slide revealed step by step) produce pages whose
  text is a prefix of the next page; only the complete page is kept.
* Duplicate chunks are dropped.
* chunk_text does not emit a trailing chunk fully contained in the previous one.

Usage:  python ingest.py
"""
import hashlib
import json
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pymupdf

from core.config import COURSE_DIR, EMBEDDING_MODEL, INDEX_DIR

COURSE = COURSE_DIR
INDEX = INDEX_DIR
MODEL = EMBEDDING_MODEL


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text, size=150, overlap=35):
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    chunks = []
    step = size - overlap
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break
    return chunks


def collapse_overlays(pages):
    """Drop pages whose text is contained in the following page.

    `pages` is a list of (page_number, text). Beamer \\pause / overlays create
    consecutive PDF pages that progressively reveal one slide; indexing each
    of them would flood retrieval with near-duplicates.
    """
    kept = []
    for idx, (number, text) in enumerate(pages):
        current = normalize(text)
        if not current:
            continue
        if idx + 1 < len(pages):
            following = normalize(pages[idx + 1][1])
            if current != following and current in following:
                continue
            if current == following:
                continue
        kept.append((number, text))
    return kept


def load_documents(course_dir=None):
    course_dir = course_dir or COURSE
    documents = []
    seen = set()
    for path in sorted(course_dir.glob("*.pdf")):
        print(f"Processing: {path.name}")
        with pymupdf.open(path) as pdf:
            pages = [(n, page.get_text()) for n, page in enumerate(pdf, 1)]
        for number, text in collapse_overlays(pages):
            for chunk in chunk_text(text):
                digest = hashlib.sha1(normalize(chunk).encode()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                documents.append({
                    "id": f"chunk_{len(documents)}",
                    "source": path.name,
                    "page": number,
                    "text": chunk})
    return documents


def build_index(course_dir=None, index_dir=None, model_name=None):
    from sentence_transformers import SentenceTransformer

    index_dir = index_dir or INDEX
    model_name = model_name or MODEL
    index_dir.mkdir(parents=True, exist_ok=True)
    docs = load_documents(course_dir)
    if not docs:
        raise RuntimeError(
            f"No readable PDF content found in {course_dir or COURSE}. "
            "Run `python scripts/sync_course.py` first.")
    model = SentenceTransformer(model_name)
    vectors = model.encode([d["text"] for d in docs],
                           normalize_embeddings=True, show_progress_bar=True)
    np.save(index_dir / "embeddings.npy", vectors.astype(np.float32))
    (index_dir / "documents.json").write_text(json.dumps({
        "embedding_model": model_name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "documents": docs}, ensure_ascii=False, indent=2), encoding="utf-8")
    sources = sorted({d["source"] for d in docs})
    print(f"Indexed {len(docs)} passages from {len(sources)} documents.")
    return docs


if __name__ == "__main__":
    try:
        build_index()
    except RuntimeError as exc:
        sys.exit(str(exc))
