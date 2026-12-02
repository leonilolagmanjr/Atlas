"""Deterministic claim-level verification for generated answers.

This is not a second answer generator and not a model call. It is a deterministic
pass over a finished answer that asks a narrow question: is each *factual claim*
actually supported by the retrieved evidence?

A claim is classified into one of five support states:

* ``supported``           - the claim (or its value/relation) appears in evidence
  that is about the same subject.
* ``partially_supported`` - only some of the claim's terms appear.
* ``contradicted``        - the evidence states a different value/relation for the
  same subject (a different year, number, winner, founder, or the opposite
  negation).
* ``unsupported``         - the subject is present but the claim is not, so an
  entity mention is not mistaken for proof.
* ``insufficient_evidence`` - the evidence does not even mention the subject, so
  the claim can be neither confirmed nor refuted.

Extraction goes beyond proper nouns: it splits compound sentences, checks
negation, and recognises founding/role/result relations and numeric/date values.
Lexical presence is a *necessary, not sufficient* check; semantic similarity is
deliberately not treated as factual proof. The caller uses the states to correct
or qualify the answer before it is delivered.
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

#: A numeric / date claim: a number, currency amount, or four-digit year.
_NUMERIC_RE = re.compile(
    r"(?<![\w.])(?:\$|€|£|₱)?\d[\d,]*(?:\.\d+)?(?:%|st|nd|rd|th)?(?!\w)"
)

#: A four-digit year, used for contradiction detection.
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

#: Tokens too common to make a claim partially supported on their own.
_WEAK_TOKENS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or",
        "is", "are", "was", "were", "be", "with", "as", "by", "from",
    }
)

#: Markers of subjective / creative / conversational content that is not verified.
_NON_FACTUAL_RE = re.compile(
    r"\b(i think|i believe|in my opinion|maybe|perhaps|probably|might be|"
    r"could be|should|recommend|best|amazing|beautiful|wonderful|terrible|"
    r"favou?rite|i like|i love|i hate|imagine|suppose|hypothetically|"
    r"what if|once upon|thanks|thank you|you're welcome|how are you)\b",
    re.IGNORECASE,
)

#: Relation frames: (subject, verb, object) for founding, roles, and results.
_ENTITY = r"[A-Z][\w'.-]*(?:\s+[A-Z][\w'.-]*)*"
_FOUNDED_RE = re.compile(rf"\b({_ENTITY})\s+(?:co-founded|founded|established|created)\s+({_ENTITY})")
_ROLE_RE = re.compile(
    rf"\b({_ENTITY})\s+(?:is|was|became)\s+(?:the\s+)?([A-Za-z][A-Za-z ]{{1,28}}?)\s+of\s+({_ENTITY})"
)
_RESULT_RE = re.compile(rf"\b({_ENTITY})\s+(?:won|defeated|beat)\s+({_ENTITY})")
_NEGATION_RE = re.compile(
    r"\b([A-Za-z][\w' ]{0,40}?)\s+(?:is|was|are|were)\s+(?:not|never)\b",
    re.IGNORECASE,
)

#: Cap on extracted claims, to bound verification work.
_MAX_CLAIMS = 40


@dataclass
class Passage:
    """One evidence passage with its source and reliability."""

    text: str
    source: str = ""
    reliability: float = 0.5
    published: str = ""


@dataclass
class Claim:
    """One extracted factual claim."""

    text: str
    kind: str  # proper_noun | numeric | date | relation | negation
    subject: str = ""
    value: str = ""
    object: str = ""
    negated: bool = False


@dataclass
class ClaimResult:
    """The verification outcome for one claim."""

    claim: Claim
    state: str
    supporting: list[str] = field(default_factory=list)
    passage: str = ""
    contradiction: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "claim": self.claim.text,
            "kind": self.claim.kind,
            "state": self.state,
            "supporting": list(self.supporting),
            "contradiction": self.contradiction,
        }


@dataclass
class ClaimAssessment:
    """All claim results for one answer."""

    results: list[ClaimResult] = field(default_factory=list)

    def _by_state(self, state: str) -> list[str]:
        return [r.claim.text for r in self.results if r.state == state]

    @property
    def supported(self) -> list[str]:
        return self._by_state("supported")

    @property
    def partially_supported(self) -> list[str]:
        return self._by_state("partially_supported")

    @property
    def contradicted(self) -> list[str]:
        return self._by_state("contradicted")

    @property
    def unsupported(self) -> list[str]:
        return self._by_state("unsupported")

    @property
    def insufficient_evidence(self) -> list[str]:
        return self._by_state("insufficient_evidence")

    @property
    def needs_qualification(self) -> bool:
        return any(
            r.state != "supported" for r in self.results
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "claims": [r.to_dict() for r in self.results],
            "supported": self.supported,
            "partially_supported": self.partially_supported,
            "contradicted": self.contradicted,
            "unsupported": self.unsupported,
            "insufficient_evidence": self.insufficient_evidence,
        }


@dataclass
class ClaimSupport:
    """Backward-compatible summary of claim support (Phase 15 shape)."""

    supported: list[str] = field(default_factory=list)
    partially_supported: list[str] = field(default_factory=list)
    contradicted: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    insufficient_evidence: list[str] = field(default_factory=list)
    states: dict[str, str] = field(default_factory=dict)

    @property
    def has_unsupported(self) -> bool:
        return bool(self.unsupported)

    @property
    def has_contradicted(self) -> bool:
        return bool(self.contradicted)

    @property
    def needs_qualification(self) -> bool:
        return bool(
            self.unsupported
            or self.contradicted
            or self.partially_supported
            or self.insufficient_evidence
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "supported": list(self.supported),
            "partially_supported": list(self.partially_supported),
            "contradicted": list(self.contradicted),
            "unsupported": list(self.unsupported),
            "insufficient_evidence": list(self.insufficient_evidence),
            "states": dict(self.states),
        }


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [part.strip() for part in parts if part and part.strip()]


def _split_compound(sentence: str) -> list[str]:
    """Split a compound sentence into independently verifiable clauses."""

    clauses = re.split(r";\s*|\s+and\s+|\s+but\s+", sentence)
    return [clause.strip() for clause in clauses if clause and clause.strip()]


def _subject_of(clause: str) -> str:
    match = _CLAIM_RE.search(clause)
    if not match:
        return ""
    phrase = match.group(0).strip()
    words = phrase.split()
    if words and words[0].casefold() in _NON_CLAIM_WORDS and len(words) > 1:
        phrase = " ".join(words[1:])
    return phrase


def _proper_noun_claims(clause: str) -> list[Claim]:
    claims: list[Claim] = []
    for match in _CLAIM_RE.finditer(clause):
        phrase = match.group(0).strip()
        words = phrase.split()
        if words and words[0].casefold() in _NON_CLAIM_WORDS and len(words) > 1:
            phrase = " ".join(words[1:])
        if not phrase or phrase.casefold() in _NON_CLAIM_WORDS:
            continue
        claims.append(Claim(text=phrase, kind="proper_noun", subject=phrase))
    return claims


def extract_claims(answer_text: str) -> list[Claim]:
    """Extract factual claims from an answer, splitting compound sentences."""

    claims: list[Claim] = []
    seen: set[tuple[str, str]] = set()

    def add(claim: Claim) -> None:
        key = (claim.kind, claim.text.casefold())
        if key in seen:
            return
        seen.add(key)
        claims.append(claim)

    for sentence in _split_sentences(answer_text):
        for clause in _split_compound(sentence):
            if _NON_FACTUAL_RE.search(clause):
                continue
            subject = _subject_of(clause)
            for claim in _proper_noun_claims(clause):
                add(claim)
            for match in _NUMERIC_RE.finditer(clause):
                value = match.group(0)
                kind = "date" if _YEAR_RE.fullmatch(value) else "numeric"
                add(Claim(text=value, kind=kind, subject=subject, value=value))
            for match in _FOUNDED_RE.finditer(clause):
                add(Claim(text=match.group(0).rstrip(".,;:!?"),
                          kind="relation", subject=match.group(1).rstrip(".,;:!?"),
                          object=match.group(2).rstrip(".,;:!?")))
            for match in _ROLE_RE.finditer(clause):
                add(Claim(text=match.group(0).rstrip(".,;:!?"), kind="relation",
                          subject=match.group(1).rstrip(".,;:!?"),
                          object=match.group(3).rstrip(".,;:!?")))
            for match in _RESULT_RE.finditer(clause):
                add(Claim(text=match.group(0).rstrip(".,;:!?"), kind="relation",
                          subject=match.group(1).rstrip(".,;:!?"),
                          object=match.group(2).rstrip(".,;:!?")))
            if _NEGATION_RE.search(clause):
                add(Claim(text=clause, kind="negation", subject=subject, negated=True))
            if len(claims) >= _MAX_CLAIMS:
                return claims
    return claims


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def _terms(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").casefold()) if len(t) >= 3 and t not in _WEAK_TOKENS]


def _subject_passages(claim: Claim, passages: list[Passage]) -> list[Passage]:
    terms = _terms(claim.subject)
    if not terms:
        return passages
    return [p for p in passages if any(term in p.text.casefold() for term in terms)]


def _classify(claim: Claim, passages: list[Passage]) -> ClaimResult:
    if claim.kind == "proper_noun":
        key = claim.text.casefold()
        for passage in passages:
            if key in passage.text.casefold():
                return ClaimResult(claim, "supported", [passage.source], passage.text)
        haystack = " ".join(p.text for p in passages).casefold()
        tokens = _terms(claim.text)
        if tokens:
            present = sum(1 for token in tokens if token in haystack)
            if present and present / len(tokens) > 0.5:
                return ClaimResult(claim, "partially_supported")
        # An absent proper-noun claim is unsupported (an entity mention elsewhere is
        # not proof of it); insufficient_evidence is reserved for value/relation
        # claims whose subject the evidence never mentions.
        return ClaimResult(claim, "unsupported")

    if claim.kind in {"numeric", "date"}:
        value = claim.value.casefold()
        subjects = _subject_passages(claim, passages)
        if not subjects:
            return ClaimResult(claim, "insufficient_evidence")
        for passage in subjects:
            if value in passage.text.casefold():
                return ClaimResult(claim, "supported", [passage.source], passage.text)
        # A different value of the same kind for the same subject is a conflict.
        for passage in subjects:
            for other in _NUMERIC_RE.finditer(passage.text):
                other_value = other.group(0).casefold()
                if other_value == value:
                    continue
                if claim.kind == "date" and not _YEAR_RE.fullmatch(other_value):
                    continue
                return ClaimResult(
                    claim, "contradicted", [passage.source], passage.text,
                    contradiction=f"evidence states {other.group(0)}",
                )
        if subjects:
            return ClaimResult(claim, "unsupported")
        return ClaimResult(claim, "insufficient_evidence")

    if claim.kind == "relation":
        subjects = _subject_passages(claim, passages)
        object_key = claim.object.casefold()
        for passage in subjects:
            text = passage.text.casefold()
            if object_key and object_key in text and _relation_verb_present(claim, passage.text):
                return ClaimResult(claim, "supported", [passage.source], passage.text)
        for passage in subjects:
            if object_key and object_key in passage.text.casefold():
                return ClaimResult(claim, "partially_supported", [passage.source], passage.text)
        if subjects:
            return ClaimResult(claim, "unsupported")
        # The subject is absent but the object is attributed to someone else.
        for passage in passages:
            if object_key and object_key in passage.text.casefold() \
                    and _relation_verb_present(claim, passage.text):
                return ClaimResult(
                    claim, "contradicted", [passage.source], passage.text,
                    contradiction="evidence attributes this to a different subject",
                )
        return ClaimResult(claim, "insufficient_evidence")

    if claim.kind == "negation":
        subjects = _subject_passages(claim, passages)
        if not subjects:
            return ClaimResult(claim, "insufficient_evidence")
        for passage in subjects:
            if re.search(r"\b(?:not|never)\b", passage.text.casefold()):
                return ClaimResult(claim, "supported", [passage.source], passage.text)
        if subjects:
            return ClaimResult(claim, "contradicted", contradiction="evidence does not negate the claim")
        return ClaimResult(claim, "insufficient_evidence")

    return ClaimResult(claim, "insufficient_evidence")


def _relation_verb_present(claim: Claim, passage_text: str) -> bool:
    lowered = passage_text.casefold()
    if claim.object:
        # The object must appear near a relation verb, not merely somewhere.
        idx = lowered.find(claim.object.casefold())
        if idx < 0:
            return False
        window = lowered[max(0, idx - 40): idx]
        return bool(re.search(r"\b(?:founded|established|created|is|was|became|won|defeated|beat)\b", window))
    return False


def assess_claims(answer_text: str, passages: list[Passage]) -> ClaimAssessment:
    """Verify every extracted claim against the given evidence passages."""

    return ClaimAssessment([_classify(claim, passages) for claim in extract_claims(answer_text)])


def assess_claim_support(answer_text: str, evidence_text: str) -> ClaimSupport:
    """Backward-compatible proper-noun/numeric support summary (Phase 15 shape)."""

    passages = [Passage(text=part) for part in _passages(evidence_text)]
    assessment = assess_claims(answer_text, passages)
    support = ClaimSupport(
        supported=assessment.supported,
        partially_supported=assessment.partially_supported,
        contradicted=assessment.contradicted,
        unsupported=assessment.unsupported,
        insufficient_evidence=assessment.insufficient_evidence,
    )
    for result in assessment.results:
        support.states[result.claim.text] = result.state
    return support


def _passages(evidence_text: str) -> list[str]:
    parts = re.split(r"\n\s*\n|(?<=[.!?])\s+", evidence_text or "")
    return [part.strip() for part in parts if part and part.strip()]


# ---------------------------------------------------------------------------
# Correction
# ---------------------------------------------------------------------------


def correct_answer(answer_text: str, assessment: ClaimAssessment) -> tuple[str, list[dict[str, str]]]:
    """Correct contradicted numeric/date claims the evidence resolves.

    Only a *contradicted* value with a supporting passage is replaced, and only
    the first occurrence, so correction is deterministic and bounded. Relations
    and negations are never rewritten automatically (that would risk inventing a
    fact); they are qualified by the caller instead.
    """

    corrected = answer_text
    corrections: list[dict[str, str]] = []
    for result in assessment.results:
        if result.state != "contradicted" or result.claim.kind not in {"numeric", "date"}:
            continue
        match = re.search(r"evidence states\s+(\S+)", result.contradiction)
        if not match:
            continue
        new_value = match.group(1)
        old_value = result.claim.value
        if old_value and old_value in corrected:
            corrected = corrected.replace(old_value, new_value, 1)
            corrections.append({"from": old_value, "to": new_value, "source": result.supporting[0] if result.supporting else ""})
    return corrected, corrections


def qualification_note(assessment: ClaimAssessment) -> str:
    """Return a calibrated note for the remaining unsupported/partial claims."""

    if assessment.contradicted:
        return ("\n\nNote: some details above conflict with the retrieved sources "
                "and could not be confirmed.")
    if assessment.unsupported:
        return ("\n\nNote: some specific details above could not be confirmed from "
                "the retrieved sources.")
    if assessment.partially_supported:
        return ("\n\nNote: some details above are only partially supported by the "
                "retrieved sources.")
    if assessment.insufficient_evidence:
        return ("\n\nNote: some details above could not be verified from the "
                "retrieved sources.")
    return ""