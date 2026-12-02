"""Deterministic claim-level support checking for generated answers.

This is not a second answer generator and not a model call. It is a cheap,
deterministic pass over a finished answer that asks a narrow question: do the
*specific proper-noun claims* in the answer (names, places, products, titles)
actually appear in the retrieved evidence?

It deliberately does not try to verify every sentence. It targets the claims most
likely to be fabricated background knowledge - specific names and attributions -
and reports which of them the evidence does not contain, so the caller can
qualify the answer instead of presenting unsupported specifics as fact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

#: Capitalised words that begin sentences or are otherwise not proper-noun claims.
_NON_CLAIM_WORDS: frozenset[str] = frozenset(
    {
        "the", "this", "that", "these", "those", "there", "then", "than",
        "in", "on", "at", "as", "it", "its", "if", "when", "while", "for",
        "and", "but", "or", "nor", "so", "yet", "however", "moreover",
        "additionally", "note", "sources", "source", "answer", "atlas",
        "he", "she", "they", "we", "you", "i", "a", "an", "of", "to",
        "with", "without", "within", "about", "after", "before", "during",
        "is", "are", "was", "were", "be", "been", "being", "has", "have",
        "had", "do", "does", "did", "can", "could", "will", "would",
        "should", "may", "might", "must", "not", "no", "yes", "also",
    }
)

#: A proper-noun claim: one or more capitalised words (each 3+ letters).
_CLAIM_RE = re.compile(r"\b[A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{2,})*\b")


@dataclass
class ClaimSupport:
    """The outcome of checking an answer's proper-noun claims against evidence."""

    supported: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)

    @property
    def has_unsupported(self) -> bool:
        return bool(self.unsupported)

    def to_dict(self) -> dict[str, object]:
        return {"supported": list(self.supported), "unsupported": list(self.unsupported)}


def _claims(answer_text: str) -> list[str]:
    claims: list[str] = []
    for match in _CLAIM_RE.finditer(answer_text or ""):
        phrase = match.group(0).strip()
        first = phrase.split()[0].casefold()
        if first in _NON_CLAIM_WORDS:
            continue
        # Drop a leading sentence-initial stopword if the phrase is longer
        # ("The Simpsons" -> "Simpsons" is still a claim; keep the whole phrase).
        if phrase.casefold() in _NON_CLAIM_WORDS:
            continue
        claims.append(phrase)
    return claims


def assess_claim_support(answer_text: str, evidence_text: str) -> ClaimSupport:
    """Classify the answer's proper-noun claims as supported or unsupported.

    A claim is *supported* when its text (case-insensitively) appears in the
    evidence. This is a necessary, not sufficient, check: it catches fabricated
    specifics, not every possible inaccuracy.
    """

    evidence = (evidence_text or "").casefold()
    result = ClaimSupport()
    seen: set[str] = set()
    for claim in _claims(answer_text):
        key = claim.casefold()
        if key in seen:
            continue
        seen.add(key)
        if key in evidence:
            result.supported.append(claim)
        else:
            result.unsupported.append(claim)
    return result