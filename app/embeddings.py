from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class EmbeddingResult:
    resume_vec: np.ndarray
    jd_vec: np.ndarray


def tfidf_embed(resume_text: str, jd_text: str) -> EmbeddingResult:
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
    )
    mat = vectorizer.fit_transform([resume_text, jd_text])
    resume_vec = mat[0].toarray().astype("float32").ravel()
    jd_vec = mat[1].toarray().astype("float32").ravel()
    return EmbeddingResult(resume_vec=resume_vec, jd_vec=jd_vec)


@lru_cache(maxsize=1)
def _st_model():
    from sentence_transformers import SentenceTransformer

    # Small, good default. Downloads on first use.
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def sentence_embed(resume_text: str, jd_text: str) -> EmbeddingResult:
    model = _st_model()
    embs = model.encode([resume_text, jd_text], normalize_embeddings=True)
    resume_vec = np.asarray(embs[0], dtype="float32")
    jd_vec = np.asarray(embs[1], dtype="float32")
    return EmbeddingResult(resume_vec=resume_vec, jd_vec=jd_vec)
