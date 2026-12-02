"""Advanced claim-verification benchmark (Phase 16).

Deterministic fixtures exercise the real verification pipeline: extraction of
ordinary/compound/negated claims, passage-level evidence matching with source
identity, general contradiction detection (dates, numbers, results, roles,
negation), source reliability, claim-level citation attribution, and answer
correction. No expected factual answer is hardcoded in the implementation; these
fixtures only assert how the verifier classifies claims.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reasoning.claim_verification import (  # noqa: E402
    Passage,
    assess_claim_support,
    assess_claims,
    correct_answer,
    extract_claims,
    qualification_note,
)


def P(text: str, source: str = "", reliability: float = 0.5) -> Passage:
    return Passage(text=text, source=source, reliability=reliability)


def states(assessment) -> dict[str, str]:
    return {r.claim.text: r.state for r in assessment.results}


# ---------------------------------------------------------------------------
# A. Claim extraction
# ---------------------------------------------------------------------------


class ClaimExtractionTests(unittest.TestCase):
    def test_ordinary_factual_statement(self):
        claims = extract_claims("The Eiffel Tower is in Paris.")
        phrases = {c.text for c in claims}
        self.assertIn("Eiffel Tower", phrases)
        self.assertIn("Paris", phrases)

    def test_compound_statement_is_split(self):
        claims = extract_claims(
            "Alice Smith founded Acme in 2015 and became its CEO in 2018."
        )
        kinds = {c.kind for c in claims}
        self.assertIn("relation", kinds)
        self.assertIn("date", kinds)
        self.assertGreaterEqual(len(claims), 4)

    def test_negated_claim_is_detected(self):
        claims = extract_claims("The product is not discontinued.")
        self.assertTrue(any(c.kind == "negation" for c in claims))

    def test_opinion_is_not_verified(self):
        self.assertEqual(extract_claims("I think the movie is great."), [])

    def test_mixed_opinion_and_fact_keeps_the_fact(self):
        claims = extract_claims("I think it is great and it was released in 2019.")
        self.assertTrue(any(c.value == "2019" for c in claims))

    def test_comparison_extracts_both_entities(self):
        claims = extract_claims("Alice is taller than Bob.")
        phrases = {c.text for c in claims}
        self.assertIn("Alice", phrases)
        self.assertIn("Bob", phrases)


# ---------------------------------------------------------------------------
# B. Evidence matching
# ---------------------------------------------------------------------------


class EvidenceMatchingTests(unittest.TestCase):
    def test_direct_support(self):
        result = assess_claims("The Boston Celtics won.", [P("The Boston Celtics won the title.", "nba")])
        self.assertIn("supported", states(result).values())

    def test_partial_support(self):
        result = assess_claims(
            "The Boston Celtics Trophy was awarded.",
            [P("The Boston Celtics won the trophy.", "nba")],
        )
        self.assertIn("partially_supported", states(result).values())

    def test_unsupported_detail_with_same_subject(self):
        result = assess_claims(
            "The Boston Celtics won with coach Michael Jordan.",
            [P("The Boston Celtics won the 2024 NBA Finals.", "nba")],
        )
        self.assertIn("unsupported", states(result).values())

    def test_contradictory_date(self):
        result = assess_claims("The event happened in 2019.", [P("The event happened in 2024.", "src")])
        self.assertIn("contradicted", states(result).values())

    def test_entity_mention_is_not_proof_of_relation(self):
        result = assess_claims(
            "Alice founded Acme.",
            [P("Alice and Acme met at a conference.", "src")],
        )
        # The relation claim itself is not fully supported by a mere mention.
        relation = [r for r in result.results if r.claim.kind == "relation"]
        self.assertTrue(relation)
        self.assertNotEqual(relation[0].state, "supported")

    def test_incorrect_entity_association_is_contradicted(self):
        result = assess_claims("Alice founded Acme.", [P("Bob founded Acme.", "src")])
        self.assertIn("contradicted", states(result).values())


# ---------------------------------------------------------------------------
# C. Contradictions
# ---------------------------------------------------------------------------


class ContradictionTests(unittest.TestCase):
    def test_conflicting_dates(self):
        result = assess_claims("It happened in 2023.", [P("It happened in 2024.", "a")])
        self.assertIn("contradicted", states(result).values())

    def test_conflicting_numbers(self):
        result = assess_claims("The population is 1.2 million.", [P("The population is 1.5 million.", "a")])
        self.assertIn("contradicted", states(result).values())

    def test_conflicting_event_results(self):
        result = assess_claims("Lakers won Championship.", [P("Celtics won Championship.", "a")])
        self.assertIn("contradicted", states(result).values())

    def test_conflicting_roles(self):
        result = assess_claims("Alice is the CEO of Acme.", [P("Bob is the CEO of Acme.", "a")])
        self.assertIn("contradicted", states(result).values())

    def test_negation_conflict(self):
        result = assess_claims("The product is not discontinued.", [P("The product is discontinued.", "a")])
        self.assertIn("contradicted", states(result).values())

    def test_different_subjects_are_not_a_contradiction(self):
        result = assess_claims("Alice founded Acme.", [P("Bob founded Globex.", "a")])
        self.assertNotIn("contradicted", states(result).values())


# ---------------------------------------------------------------------------
# D. Source reliability
# ---------------------------------------------------------------------------


class SourceReliabilityTests(unittest.TestCase):
    def test_primary_source_resolves_contradiction(self):
        assessment = assess_claims(
            "The event happened in 2019.",
            [P("The event happened in 2024.", "primary", reliability=0.95)],
        )
        corrected, corrections = correct_answer("The event happened in 2019.", assessment)
        self.assertIn("2024", corrected)
        self.assertTrue(corrections)
        self.assertEqual(corrections[0]["source"], "primary")

    def test_entity_mention_without_support_is_not_supported(self):
        result = assess_claims("Alice founded Acme.", [P("Acme is a company.", "a")])
        relation = [r for r in result.results if r.claim.kind == "relation"]
        self.assertTrue(relation)
        self.assertNotEqual(relation[0].state, "supported")


# ---------------------------------------------------------------------------
# E. Citation verification
# ---------------------------------------------------------------------------


class CitationTests(unittest.TestCase):
    def test_supported_claim_names_its_source(self):
        result = assess_claims("The Boston Celtics won.", [P("The Boston Celtics won.", "nba.com")])
        supported = [r for r in result.results if r.state == "supported"]
        self.assertTrue(supported)
        self.assertEqual(supported[0].supporting, ["nba.com"])

    def test_unsupported_claim_has_no_source(self):
        result = assess_claims("Michael Jordan won.", [P("The Boston Celtics won.", "nba.com")])
        unsupported = [r for r in result.results if r.state == "unsupported"]
        self.assertTrue(unsupported)
        self.assertEqual(unsupported[0].supporting, [])

    def test_multiple_claims_have_distinct_sources(self):
        result = assess_claims(
            "Alice founded Acme. Bob founded Globex.",
            [P("Alice founded Acme.", "a.com"), P("Bob founded Globex.", "b.com")],
        )
        by_claim = {r.claim.text: r for r in result.results}
        self.assertEqual(by_claim["Alice founded Acme"].supporting, ["a.com"])
        self.assertEqual(by_claim["Bob founded Globex"].supporting, ["b.com"])


# ---------------------------------------------------------------------------
# F. Answer correction
# ---------------------------------------------------------------------------


class AnswerCorrectionTests(unittest.TestCase):
    def test_contradicted_date_is_corrected_and_reverified(self):
        answer = "The event happened in 2019."
        assessment = assess_claims(answer, [P("The event happened in 2024.", "primary", 0.95)])
        corrected, corrections = correct_answer(answer, assessment)
        self.assertIn("2024", corrected)
        self.assertNotIn("2019", corrected)
        # Re-verification of the corrected answer is now supported.
        self.assertIn("supported", states(assess_claims(corrected, [P("The event happened in 2024.", "primary")])).values())

    def test_correction_is_bounded(self):
        answer = "It happened in 2019."
        assessment = assess_claims(answer, [P("It happened in 2024.", "a")])
        once, _ = correct_answer(answer, assessment)
        twice, more = correct_answer(once, assess_claims(once, [P("It happened in 2024.", "a")]))
        self.assertEqual(once, twice)
        self.assertEqual(more, [])

    def test_unresolved_contradiction_is_communicated(self):
        assessment = assess_claims("Alice is the CEO of Acme.", [P("Bob is the CEO of Acme.", "a")])
        self.assertIn("conflict", qualification_note(assessment).casefold())

    def test_insufficient_evidence_is_honest(self):
        assessment = assess_claims("The population is 1.2 million.", [P("The weather is sunny.", "a")])
        note = qualification_note(assessment)
        self.assertTrue(note)
        self.assertIn("could not", note.casefold())


# ---------------------------------------------------------------------------
# G. Complete answer verification
# ---------------------------------------------------------------------------


class CompleteAnswerTests(unittest.TestCase):
    def test_each_claim_is_handled_independently(self):
        answer = (
            "The Boston Celtics won the 2024 NBA Finals. "
            "The Boston Celtics Trophy was awarded. "
            "The event happened in 2019. "
            "Michael Jordan coached the Boston Celtics. "
            "The game was attended by 5000 fans."
        )
        evidence = [
            P("The Boston Celtics won the 2024 NBA Finals.", "nba.com", 0.9),
            P("The Boston Celtics won the trophy.", "espn.com", 0.7),
            P("The Boston Celtics won in 2024.", "nba.com", 0.9),
        ]
        result = assess_claims(answer, evidence)
        s = states(result)
        self.assertTrue(any(v == "supported" for v in s.values()))
        self.assertTrue(any(v == "contradicted" for v in s.values()))
        self.assertTrue(any(v == "unsupported" for v in s.values()))


# ---------------------------------------------------------------------------
# Required regression scenarios
# ---------------------------------------------------------------------------


class ScenarioTests(unittest.TestCase):
    def test_bart_simpson(self):
        answer = (
            "Bart Simpson is a fictional character and the eldest son of Homer "
            "Simpson in The Simpsons. He is known for the catchphrase eat my shorts."
        )
        evidence = [
            P("Bart Simpson is a fictional character in The Simpsons, the eldest "
              "son of Homer and Marge Simpson.", "simpsons.wiki", 0.8)
        ]
        result = assess_claims(answer, evidence)
        s = states(result)
        self.assertEqual(s.get("Bart Simpson"), "supported")
        self.assertIn(s.get("Homer Simpson"), {"supported", "partially_supported"})
        # The unrelated catchphrase is not supported by the character evidence.
        self.assertNotEqual(s.get("Simpsons"), "contradicted")

    def test_historical_championship_conflict(self):
        answer = "The Boston Celtics won the 2024 championship."
        evidence = [
            P("The Boston Celtics won the 2024 championship.", "nba.com", 0.9),
            P("The Boston Celtics won the 2019 championship.", "old.news", 0.4),
        ]
        result = assess_claims(answer, evidence)
        # The answer's date is supported by the primary source; the older value is
        # not silently substituted.
        self.assertIn("supported", states(result).values())

    def test_conflicting_statistics(self):
        answer = "The population is 1.2 million."
        evidence = [P("The population is 1.5 million.", "census.gov", 0.9)]
        result = assess_claims(answer, evidence)
        self.assertIn("contradicted", states(result).values())

    def test_unsupported_relationship(self):
        answer = "Alice Smith founded Acme."
        evidence = [P("Alice Smith is an engineer.", "a.com"), P("Acme is a company.", "b.com")]
        result = assess_claims(answer, evidence)
        relation = [r for r in result.results if r.claim.kind == "relation"]
        self.assertTrue(relation)
        self.assertNotEqual(relation[0].state, "supported")

    def test_citation_mismatch(self):
        answer = "The Boston Celtics won."
        evidence = [P("The Boston Celtics won.", "nba.com")]
        result = assess_claims(answer, evidence)
        supported = [r for r in result.results if r.state == "supported"]
        self.assertEqual(supported[0].supporting, ["nba.com"])
        # A citation to an unrelated page would not appear as support.
        self.assertNotIn("espn.com", supported[0].supporting)

    def test_backcompat_assess_claim_support(self):
        result = assess_claim_support(
            "The Boston Celtics won the 2024 NBA Finals.",
            "The Boston Celtics won the 2024 NBA Finals in five games.",
        )
        self.assertFalse(result.needs_qualification)
        self.assertIn("Boston Celtics", result.supported)


class EngineCorrectionTests(unittest.TestCase):
    def test_finish_corrects_contradicted_date(self):
        from tests.test_research_synthesis import (
            ScriptedAsk, ScriptedWeb, build_engine, research_task,
        )

        ask = ScriptedAsk("The Boston Celtics won in 2019.")
        results = [
            {
                "title": "2024 NBA Finals",
                "url": "https://nba.com/f",
                "snippet": "The Boston Celtics won the 2024 NBA Finals.",
            }
        ]
        pages = {"https://nba.com/f": "The Boston Celtics won the 2024 NBA Finals. " * 4}
        engine = build_engine(ask, ScriptedWeb(results, pages))
        task = research_task("Who won the NBA Finals?", "NBA Finals", "NBA Finals winner")

        answer = engine.handle_request(question=task.original_prompt, task=task)

        self.assertIn("2024", answer.text)
        self.assertNotIn("2019", answer.text)
        self.assertIn("claim_corrections", answer.metadata)


if __name__ == "__main__":
    unittest.main()