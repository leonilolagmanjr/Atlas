"""Deterministic decomposition of a multi-part request into information requirements.

This is not a second intent engine and not a model call. It is a small,
deterministic pass that splits a request that asks several things into the
distinct pieces of information the user wants, so the research layer can cover
each one instead of answering only the first.

The representation is deliberately lightweight: a requirement is just text plus
its distinctive terms. It is stored on the Task IR (``entities``) so the existing
planner, executor, evidence, and answer layers can consume it without a new
schema.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

#: A clause that names a piece of requested information.
_INFO_MARKER_RE = re.compile(
    r"\b(who|what|when|where|why|how|which|name|list|compare|comparison|"
    r"explain|describe|best|top|price|cost|winner|won|scored|player|coach|"
    r"performance|fuel|economy|usability|definition|define|benefit|benefits|"
    r"recommend|should|available|release|date|founded|population|capital)\b",
    re.IGNORECASE,
)

#: Split on coordination and punctuation, but not inside a clause.
_SPLIT_RE = re.compile(r"\s*(?:[,;]|\band\b|&)\s*", re.IGNORECASE)

#: Terms too common to identify a requirement on their own.
_STOP = frozenset(
    {
        "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or",
        "who", "what", "when", "where", "why", "how", "which", "was", "were",
        "is", "are", "did", "does", "do", "most", "recent", "latest", "current",
        "currently",
    }
)


@dataclass
class Requirement:
    """One distinct piece of information the user asked for."""

    text: str
    terms: list[str] = field(default_factory=list)

    def query(self, subject: str) -> str:
        subject = (subject or "").strip()
        text = self.text
        if subject and subject.casefold() not in text.casefold():
            return f"{subject} {text}"
        return text

    def covered_by(self, evidence_text: str, *, subject: str = "") -> bool:
        """True when the evidence actually contains this requirement's terms.

        When ``subject`` is supplied the evidence must also mention that subject,
        so an unrelated page that happens to share a word cannot count as
        covering the requirement.
        """

        haystack = (evidence_text or "").casefold()
        if not self.terms:
            return False
        if subject:
            subject_terms = _terms(subject)
            if subject_terms and not any(term in haystack for term in subject_terms):
                return False
        # Any one distinctive term is enough to associate evidence with the
        # requirement; requiring all would reject valid sources that phrase the
        # answer differently.
        return any(term in haystack for term in self.terms)

    def to_dict(self) -> dict[str, object]:
        return {"text": self.text, "terms": list(self.terms)}


def _terms(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    return [t for t in tokens if len(t) >= 4 and t not in _STOP][:6]


def decompose_requirements(text: str, *, subject: str = "") -> list[Requirement]:
    """Return the distinct information requirements in ``text`` (0, 1, or many).

    A single-part request returns ``[]`` so callers keep their existing single
    search path. A multi-part request returns one :class:`Requirement` per asked
    piece of information, capped to keep research bounded.
    """

    if not text:
        return []
    clauses = [c.strip(" ?.!?") for c in _SPLIT_RE.split(text)]
    requirements: list[Requirement] = []
    seen: set[str] = set()
    for clause in clauses:
        if len(clause) < 8:
            continue
        if not _INFO_MARKER_RE.search(clause):
            continue
        key = clause.casefold()
        if key in seen:
            continue
        seen.add(key)
        requirements.append(Requirement(text=clause, terms=_terms(clause)))
        if len(requirements) >= 5:
            break
    return requirements if len(requirements) > 1 else []