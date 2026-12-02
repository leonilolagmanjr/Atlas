"""Tests for hybrid semantic relevance and subject-gated requirement coverage."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reasoning.relevance import cosine, evaluate, semantic_similarity  # noqa: E402
from reasoning.requirements import Requirement  # noqa: E402


def fake_embed(text: str):
    """Deterministic offline embedder: python vs gpu vs neither."""

    t = (text or "").casefold()
    if "python" in t:
        return [1.0, 0.0]
    if "gpu" in t or "nvidia" in t:
        return [0.0, 1.0]
    return [0.0, 0.0]


class SemanticSimilarityTests(unittest.TestCase):
    def test_identical_vectors_are_similar(self):
        self.assertAlmostEqual(cosine([1.0, 0.0], [1.0, 0.0]), 1.0)

    def test_orthogonal_vectors_are_zero(self):
        self.assertEqual(cosine([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_semantic_similarity_uses_embed_callable(self):
        score = semantic_similarity("python release", "latest python", embed=fake_embed)
        self.assertIsNotNone(score)
        self.assertGreater(score, 0.9)

    def test_semantic_similarity_is_none_without_embedder(self):
        self.assertIsNone(semantic_similarity("python", "python", embed=None))


class EvaluateTests(unittest.TestCase):
    def test_relevant_semantic_source_is_admitted(self):
        result = evaluate(
            "Python 3.13.0 is the newest major release of Python.",
            subject="Python",
            requirement="latest Python version",
            embed=fake_embed,
        )
        self.assertTrue(result.admitted)
        self.assertTrue(result.semantic)
        self.assertTrue(result.subject)

    def test_wrong_subject_is_rejected(self):
        result = evaluate(
            "Cats are wonderful pets and great companions.",
            subject="Python",
            requirement="latest Python version",
            embed=fake_embed,
        )
        self.assertFalse(result.admitted)
        self.assertEqual(result.reason, "wrong subject")

    def test_unrelated_content_is_rejected_even_with_same_subject(self):
        result = evaluate(
            "Python is a widely used general purpose programming language.",
            subject="Python",
            requirement="latest GPU",
            embed=fake_embed,
        )
        self.assertFalse(result.admitted)
        self.assertEqual(result.reason, "does not address the requested information")

    def test_short_but_relevant_content_is_admitted(self):
        result = evaluate(
            "cars are road vehicles",
            subject="cars",
            requirement="cars",
            embed=fake_embed,
        )
        self.assertTrue(result.admitted)

    def test_lexical_fallback_when_no_embedder(self):
        result = evaluate(
            "Python 3.13.0 is the newest major release of Python.",
            subject="Python",
            requirement="latest Python version",
            embed=None,
        )
        self.assertFalse(result.semantic)
        self.assertTrue(result.admitted)

    def test_empty_content_is_rejected(self):
        result = evaluate("", subject="Python", requirement="Python", embed=fake_embed)
        self.assertFalse(result.admitted)


class RequirementCoverageTests(unittest.TestCase):
    def test_covered_by_requires_subject_when_given(self):
        req = Requirement(text="who won", terms=["won"])
        self.assertTrue(req.covered_by("the team won the game"))
        # Same term, but the evidence is about a different subject.
        self.assertFalse(req.covered_by("the team won the game", subject="Python"))

    def test_covered_by_subject_match_allows_coverage(self):
        req = Requirement(text="latest Python version", terms=["version"])
        self.assertTrue(
            req.covered_by("Python 3.13 is the latest version", subject="Python")
        )

    def test_covered_by_without_terms_is_false(self):
        req = Requirement(text="x", terms=[])
        self.assertFalse(req.covered_by("anything"))


if __name__ == "__main__":
    unittest.main()