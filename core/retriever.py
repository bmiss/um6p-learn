"""Semantic course retrieval (guide section 9), with optional keyword fusion.

Dense retrieval uses normalized embeddings, so cosine similarity is a dot
product. `hybrid=True` adds a TF-IDF keyword ranking (helps with formula
symbols and exact terms such as "R-squared" or "VIF") merged by reciprocal
rank fusion. The reported `score` is always the dense cosine similarity;
it is not a probability of correctness.
"""
import json
from pathlib import Path

import numpy as np

from core.config import INDEX_DIR

INDEX = INDEX_DIR


class CourseRetriever:
    def __init__(self, index_dir: Path | None = None, model=None):
        index_dir = Path(index_dir or INDEX)
        docs_path = index_dir / "documents.json"
        vec_path = index_dir / "embeddings.npy"
        if not docs_path.exists() or not vec_path.exists():
            raise FileNotFoundError(
                f"No index in {index_dir}. Run `python ingest.py` first.")
        payload = json.loads(docs_path.read_text(encoding="utf-8"))
        self.documents = payload["documents"]
        self.embedding_model = payload["embedding_model"]
        self.created = payload.get("created")
        self.embeddings = np.load(vec_path)
        if len(self.documents) != len(self.embeddings):
            raise ValueError("Index and metadata do not match")
        if not self.documents:
            raise ValueError("The index is empty")
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(self.embedding_model)
        self.model = model
        self._tfidf = None

    def _keyword_scores(self, question):
        if self._tfidf is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vectorizer = TfidfVectorizer(
                lowercase=True, ngram_range=(1, 2), sublinear_tf=True,
                token_pattern=r"(?u)\b\w[\w\-\^]*\b")
            matrix = vectorizer.fit_transform(
                [d["text"] for d in self.documents])
            self._tfidf = (vectorizer, matrix)
        vectorizer, matrix = self._tfidf
        return (matrix @ vectorizer.transform([question]).T).toarray().ravel()

    def search(self, question, top_k=5, min_score=None, hybrid=False):
        query = self.model.encode([question], normalize_embeddings=True)[0]
        scores = self.embeddings @ query
        if hybrid:
            k = 60  # standard RRF constant
            dense_rank = np.argsort(np.argsort(-scores))
            kw = self._keyword_scores(question)
            kw_rank = np.argsort(np.argsort(-kw))
            fused = 1.0 / (k + dense_rank) + 1.0 / (k + kw_rank)
            indices = np.argsort(-fused)
        else:
            indices = np.argsort(-scores)
        results = []
        for i in indices:
            score = float(scores[i])
            if min_score is not None and score < min_score:
                continue
            results.append({**self.documents[i], "score": score})
            if len(results) == top_k:
                break
        return results
