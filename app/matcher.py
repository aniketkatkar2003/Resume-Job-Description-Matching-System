from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from app.embeddings import sentence_embed, tfidf_embed
from app.preprocess import basic_clean, compute_skill_gap
from app.text_extract import extract_text


@dataclass(frozen=True)
class MatchRequest:
    resume_filename: str
    resume_content: bytes
    jd_filename: str
    jd_content: bytes
    mode: str = "tfidf"  # tfidf | sentence


@dataclass(frozen=True)
class MatchResult:
    mode: str
    similarity: float
    resume_preview: str
    jd_preview: str
    missing_skills: list[str]
    weak_skills: list[str]
    error: str | None = None


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    return float(cosine_similarity([a], [b])[0][0])


def match_resume_to_jd(req: MatchRequest) -> MatchResult:
    try:
        resume_raw = extract_text(req.resume_filename, req.resume_content)
        jd_raw = extract_text(req.jd_filename, req.jd_content)

        resume_text = basic_clean(resume_raw)
        jd_text = basic_clean(jd_raw)

        if not resume_text or not jd_text:
            return MatchResult(
                mode=req.mode,
                similarity=0.0,
                resume_preview=resume_raw[:800],
                jd_preview=jd_raw[:800],
                missing_skills=[],
                weak_skills=[],
                error="Could not extract text from one of the uploads.",
            )

        mode = (req.mode or "tfidf").strip().lower()
        if mode not in {"tfidf", "sentence"}:
            mode = "tfidf"

        if mode == "sentence":
            emb = sentence_embed(resume_text, jd_text)
        else:
            emb = tfidf_embed(resume_text, jd_text)

        sim = _cosine(emb.resume_vec, emb.jd_vec)

        gap = compute_skill_gap(jd_text, resume_text)

        return MatchResult(
            mode=mode,
            similarity=sim,
            resume_preview=resume_raw[:1200],
            jd_preview=jd_raw[:1200],
            missing_skills=gap.missing,
            weak_skills=gap.weak,
            error=None,
        )
    except Exception as e:  # keep UI responsive
        return MatchResult(
            mode=req.mode,
            similarity=0.0,
            resume_preview="",
            jd_preview="",
            missing_skills=[],
            weak_skills=[],
            error=f"Error while matching: {e}",
        )
