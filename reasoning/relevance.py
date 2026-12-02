"""Hybrid semantic relevance for retrieved sources.

Relevance is deliberately split into distinct signals rather than one score:

* ``subject``   - does the content discuss the requested subject?
* ``question``  - does it address the requested information (semantic when an
  embedder is available, lexical otherwise)?
* ``evidence``  - does it contain enough non-boilerplate content to be useful?
* ``sufficiency`` - a coarse judgement of whether it can support a claim.

Semantic similarity uses the same local sentence-embedding model the vector store
already uses (``sentence_transformers``), loaded lazily and cached. If it cannot
be loaded (offline, missing package), the module degrades to lexical overlap and
reports ``semantic=False`` so callers never mistake lexical matching for semantic
verification.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_embedder = None
_embedder_failed = False


def _get_embedder():
    """Return a cached local embedder, or None if unavailable."""

    global _embedder, _embedder_failed
    if _embedder is not None or _embedder_failed:
        return _embedder
    try:
        from sentence_transformers import SentenceTransformer
        from config import EMBEDDING_MODEL_NAME

        _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception:  # noqa: BLE001 - semantic relevance is optional
        _embedder_failed = True
        logger.info("Semantic relevance unavailable; falling back to lexical overlap")
    return _embedder


def lazy_embed(text: str):
    """Embed one text with the cached local model (raises if unavailable).

    Passed as the ``embed`` callable so the model loads on first use rather than
    at engine construction.
    """

    model = _get_embedder()
    if model is None:
        raise RuntimeError("semantic embedder unavailable")
    return model.encode([text], normalize_embeddings=True)[0]


def cosine(a, b) -> float:
    import numpy as np

    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    denom = (float(va @ va) ** 0.5) * (float(vb @ vb) ** 0.5)
    return float(va @ vb / denom) if denom else 0.0


def semantic_similarity(text: str, reference: str, *, embed: Optional[Callable[[str], object]] = None) -> Optional[float]:
    """Cosine similarity in [0,1], or None when no embedder is available."""

    model = embed
    if model is None:
        return None
    try:
        if callable(model) and not hasattr(model, "encode"):
            a = model(text)
            b = model(reference)
        else:
            vectors = model.encode([text, reference], normalize_embeddings=True)
            a, b = vectors[0], vectors[1]
        return max(0.0, min(1.0, cosine(a, b)))
    except Exception:  # noqa: BLE001
        return None


def _terms(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").casefold()) if len(t) >= 3]


def _overlap(terms: list[str], content_terms: set[str]) -> float:
    if not terms:
        return 0.0
    return sum(1 for t in terms if t in content_terms) / len(terms)


@dataclass
class Relevance:
    """The distinct relevance signals for one source."""

    subject: bool = False
    question: float = 0.0
    evidence: float = 0.0
    sufficiency: float = 0.0
    semantic: bool = False
    admitted: bool = False
    reason: str = ""
    signals: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "subject": self.subject,
            "question": round(self.question, 4),
            "evidence": round(self.evidence, 4),
            "sufficiency": round(self.sufficiency, 4),
            "semantic": self.semantic,
            "admitted": self.admitted,
            "reason": self.reason,
        }


def evaluate(
    content: str,
    *,
    subject: str,
    requirement: str = "",
    embed: Optional[Callable[[str], object]] = None,
) -> Relevance:
    """Score ``content`` against the subject and the requested information."""

    content = content or ""
    content_terms = set(_terms(content))
    subject_terms = [t for t in _terms(subject) if len(t) >= 3]
    subject_ok = bool(subject_terms) and any(t in content_terms for t in subject_terms)

    requirement_terms = [t for t in _terms(requirement or subject) if len(t) >= 4]
    lexical = _overlap(requirement_terms, content_terms)

    sem = semantic_similarity(content[:4000], requirement or subject, embed=embed)
    semantic = sem is not None
    question = sem if sem is not None else lexical

    # Evidence usefulness: enough real content, not just a title or boilerplate.
    length = len(content.strip())
    evidence = 1.0 if length >= 200 else (0.5 if length >= 20 else 0.0)
    sufficiency = min(1.0, question * 0.6 + evidence * 0.4)

    result = Relevance(
        subject=subject_ok,
        question=question,
        evidence=evidence,
        sufficiency=sufficiency,
        semantic=semantic,
        signals={"lexical": round(lexical, 4), "length": length},
    )

    if not subject_ok:
        result.reason = "wrong subject"
        return result
    if evidence <= 0.0:
        result.reason = "insufficient useful content"
        return result
    threshold = 0.15 if semantic else 0.25
    if question < threshold and lexical < 0.5:
        result.reason = "does not address the requested information"
        return result
    result.admitted = True
    result.reason = "relevant"
    return result