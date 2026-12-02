"""Deterministic claim-level support checking (Phase 10)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reasoning.claim_verification import assess_claim_support


class ClaimSupportTests(unittest.TestCase):
    def test_supported_claim_is_recognised(self):
        result = assess_claim_support(
            "Bart Simpson is a character in The Simpsons.",
            "The Simpsons is an animated series about Bart Simpson.",
        )
        self.assertFalse(result.has_unsupported)
        self.assertIn("Bart Simpson", result.supported)

    def test_unsupported_proper_noun_is_flagged(self):
        result = assess_claim_support(
            "Bart Simpson is the son of Homer Simpson.",
            "The Simpsons is an animated series.",
        )
        self.assertTrue(result.has_unsupported)
        self.assertIn("Bart Simpson", result.unsupported)

    def test_sentence_initial_stopword_is_not_a_claim(self):
        result = assess_claim_support("The weather is nice.", "Sunny today.")
        self.assertFalse(result.has_unsupported)

    def test_mixed_claims_are_separated(self):
        result = assess_claim_support(
            "Homer Simpson works at a nuclear plant with Carl Carlson.",
            "Homer Simpson works at a nuclear plant.",
        )
        self.assertIn("Homer Simpson", result.supported)
        self.assertIn("Carl Carlson", result.unsupported)

    def test_empty_inputs_are_safe(self):
        result = assess_claim_support("", "")
        self.assertFalse(result.has_unsupported)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()