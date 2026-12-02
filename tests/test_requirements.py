"""Multi-part requirement decomposition and research coverage (Phase 13)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models_task import Task
from reasoning.reasoning_engine import ReasoningEngine
from reasoning.requirements import Requirement, decompose_requirements
from tools.capabilities import CapabilityRegistry
from tools.registry import ToolRegistry


class DecompositionTests(unittest.TestCase):
    def test_single_part_returns_no_requirements(self):
        self.assertEqual(decompose_requirements("Who won the World Cup?"), [])

    def test_three_part_question_yields_three_requirements(self):
        text = (
            "Who won the most recent FIFA World Cup, who scored the most goals, "
            "and who was named player of the tournament?"
        )
        reqs = decompose_requirements(text)
        self.assertEqual(len(reqs), 3)

    def test_requirement_query_includes_subject(self):
        req = Requirement(text="who scored the most goals", terms=["scored", "goals"])
        self.assertIn("FIFA World Cup", req.query("FIFA World Cup"))

    def test_covered_by_matches_distinctive_term(self):
        req = Requirement(text="who scored the most goals", terms=["scored", "goals"])
        self.assertTrue(req.covered_by("The top scorer scored 8 goals."))
        self.assertFalse(req.covered_by("The final was played in 2022."))


class _FakeEngine(ReasoningEngine):
    def __init__(self, search_results, page_text):
        super().__init__(
            self_introspection=None,
            answer_generator=None,
            tool_runner=lambda *a, **k: None,
            capabilities=CapabilityRegistry(ToolRegistry()),
        )
        self._search_results = search_results
        self._page_text = page_text
        self.search_calls = []

    def _execute(self, name, parameters):
        if name == "web.search":
            self.search_calls.append(parameters["query"])
            return {"results": self._search_results}
        if name == "web.fetch":
            return {"url": parameters["url"], "text": self._page_text}
        return None

    def _admit_source(self, page, search_item, *, target, task):
        return True


class CoverageIntegrationTests(unittest.TestCase):
    def test_multi_part_research_covers_each_requirement(self):
        engine = _FakeEngine(
            search_results=[{"url": "https://example.com", "title": "Final", "snippet": "Lionel Messi scored the most goals and was named player of the tournament."}],
            page_text="Argentina won the FIFA World Cup. Lionel Messi scored the most goals and was named player of the tournament.",
        )
        task = Task()
        from reasoning.evidence_manager import EvidenceManager

        evidence = EvidenceManager()
        question = "Who won the World Cup, who scored the most goals, and who was player of the tournament?"
        engine._gather_web(question, evidence, task=task)

        self.assertIn("information_requirements", task.entities)
        self.assertEqual(len(task.entities["information_requirements"]), 3)
        coverage = task.context.get("requirement_coverage")
        self.assertEqual(len(coverage), 3)
        # Every requirement's terms appear in the admitted page.
        self.assertTrue(all(status == "covered" for status in coverage.values()))
        # One base query plus one per requirement (bounded).
        self.assertGreaterEqual(len(engine.search_calls), 2)

    def test_single_part_uses_one_query(self):
        engine = _FakeEngine(
            search_results=[{"url": "https://example.com", "title": "T", "snippet": "s"}],
            page_text="Argentina won the World Cup.",
        )
        task = Task()
        from reasoning.evidence_manager import EvidenceManager

        engine._gather_web("Who won the World Cup?", EvidenceManager(), task=task)
        self.assertNotIn("information_requirements", task.entities)
        self.assertEqual(len(engine.search_calls), 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
