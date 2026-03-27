from __future__ import annotations

import re
from dataclasses import dataclass


_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z+.#-]{1,}")


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def basic_clean(text: str) -> str:
    text = normalize_text(text)
    # Lowercasing helps for keyword based matching.
    return text.lower()


def tokens(text: str) -> list[str]:
    """Simple tokenization tuned for skill-ish tokens (c++, c#, node.js, etc)."""
    return _WORD_RE.findall(basic_clean(text))


@dataclass(frozen=True)
class SkillGap:
    missing: list[str]
    weak: list[str]


def compute_skill_gap(jd_text: str, resume_text: str) -> SkillGap:
    """Heuristic skills gap based on token + 2-gram presence.

    - missing: appears in JD but not at all in resume
    - weak: appears in resume but very few times

    This is intentionally simple (no NER). It's a good baseline.
    """

    jd_toks = tokens(jd_text)
    rs_toks = tokens(resume_text)

    def ngrams(ts: list[str], n: int) -> set[str]:
        if len(ts) < n:
            return set()
        return {" ".join(ts[i : i + n]) for i in range(0, len(ts) - n + 1)}

    jd_phrases = set(jd_toks)
    jd_phrases |= ngrams(jd_toks, 2)

    rs_phrases = set(rs_toks)
    rs_phrases |= ngrams(rs_toks, 2)

    # Focus on plausible skill tokens (drop very short words).
    candidates = sorted({p for p in jd_phrases if len(p) >= 3})

    rs_text = basic_clean(resume_text)

    missing: list[str] = []
    weak: list[str] = []
    for c in candidates:
        if c not in rs_phrases:
            missing.append(c)
        else:
            # Count occurrences roughly.
            count = rs_text.count(c)
            if count <= 1:
                weak.append(c)

    # Keep lists readable: cap, but keep most "important" longer phrases first.
    missing = sorted(missing, key=lambda s: (-len(s), s))[:25]
    weak = sorted(weak, key=lambda s: (-len(s), s))[:25]

    return SkillGap(missing=missing, weak=weak)
