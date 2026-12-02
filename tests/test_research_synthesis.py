"""Research and answer-synthesis benchmark (Phase 15).

These tests exercise the *real* production research pipeline (ReasoningEngine ->
web.search -> web.fetch -> _admit_source -> EvidenceManager -> AnswerGenerator)
with deterministic, offline fakes. They assert actual behaviour - which sources
are admitted or rejected, how evidence is organized, how claims are classified,
and what the final answer looks like - not merely that a method was called.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from computer.runtime import register_read_only_tools  # noqa: E402
from config import COMPUTER_ROOT  # noqa: E402
from models_task import Task, TaskAction  # noqa: E402
from reasoning.answer_generator import AnswerGenerator  # noqa: E402
from reasoning.claim_verification import assess_claim_support  # noqa: E402
from reasoning.evidence_manager import EvidenceManager  # noqa: E402
from reasoning.reasoning_engine import ReasoningEngine  # noqa: E402
from reasoning.reasoning_models import ResponseMode, SourceType  # noqa: E402
from reasoning.requirements import Requirement, decompose_requirements  # noqa: E402
from reasoning.self_introspection import SelfIntrospection  # noqa: E402
from reasoning.semantic_query import build_query  # noqa: E402
from tools.base import ToolResult  # noqa: E402
from tools.capabilities import CapabilityRegistry  # noqa: E402
from tools.registry import ToolRegistry  # noqa: E402


class ScriptedAsk:
    """Canned model stub that returns a fixed answer and records calls."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls = 0

    def __call__(self, *, system_prompt: str = "", user_prompt: str = "", **_kw) -> str:
        self.calls += 1
        return self.answer


class ScriptedWeb:
    """Offline web.search / web.fetch fake returning scripted results and pages."""

    def __init__(self, results: list[dict], pages: dict[str, str]) -> None:
        self.results = results
        self.pages = pages
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, name, parameters):
        self.calls.append((name, dict(parameters)))
        if name == "web.search":
            return ToolResult(
                success=True,
                status="completed",
                output={"provider": "test", "results": self.results},
            )
        if name == "web.fetch":
            url = str(parameters.get("url", ""))
            text = self.pages.get(url, "")
            return ToolResult(
                success=True,
                status="completed",
                output={"url": url, "title": url, "text": text},
            )
        return ToolResult.failure(f"no fake output for {name}", recoverable=True)


def build_engine(ask, web) -> ReasoningEngine:
    registry = ToolRegistry()
    register_read_only_tools(registry, root=COMPUTER_ROOT, ask=ask)
    capabilities = CapabilityRegistry(registry)
    return ReasoningEngine(
        self_introspection=SelfIntrospection(capabilities, model_name="test-model"),
        answer_generator=AnswerGenerator(ask=ask),
        tool_runner=web,
        capabilities=capabilities,
    )


def research_task(question: str, subject: str, query: str) -> Task:
    """A Task the semantic layer would have produced for a current-fact question."""

    task = Task(goal=question, original_prompt=question)
    task.evidence_requirement = "required"
    task.current_information_required = True
    task.semantic_reading = {
        "subject": subject,
        "freshness_requirement": "current",
        "event_result": True,
    }
    task.actions = [
        TaskAction(action_id="s1", capability="web.search", parameters={"query": query})
    ]
    return task


# ---------------------------------------------------------------------------
# A. Subject preservation
# ---------------------------------------------------------------------------


class SubjectPreservationTests(unittest.TestCase):
    def _nba_world(self):
        results = [
            {
                "title": "2024 NBA Finals - Boston Celtics",
                "url": "https://www.nba.com/finals/2024",
                "snippet": "The Boston Celtics defeated the Dallas Mavericks to win the 2024 NBA Finals.",
            },
            {
                "title": "Celtics win NBA Finals",
                "url": "https://www.espn.com/nba/story",
                "snippet": "The Boston Celtics are the 2024 NBA Finals champions after beating Dallas.",
            },
            {
                "title": "won - definition",
                "url": "https://www.dictionary.com/won",
                "snippet": "won is the simple past of win.",
            },
            {
                "title": "South Korean won",
                "url": "https://en.wikipedia.org/wiki/South_Korean_won",
                "snippet": "The won is the currency of South Korea.",
            },
            {
                "title": "won to USD converter",
                "url": "https://www.xe.com/currencyconverter/won",
                "snippet": "Convert won to US dollars.",
            },
        ]
        pages = {
            "https://www.nba.com/finals/2024": (
                "The Boston Celtics defeated the Dallas Mavericks in the 2024 NBA Finals. "
                "The Celtics won the championship in five games. " * 4
            ),
            "https://www.espn.com/nba/story": (
                "The Boston Celtics are the 2024 NBA Finals champions. They beat the "
                "Dallas Mavericks to claim the NBA Finals title. " * 4
            ),
            "https://www.dictionary.com/won": "won: past tense of win, to achieve first place.",
            "https://en.wikipedia.org/wiki/South_Korean_won": (
                "The won is the currency of South Korea, subdivided into 100 jeon."
            ),
            "https://www.xe.com/currencyconverter/won": "Convert won to US dollars quickly.",
        }
        return results, pages

    def test_mixed_results_admit_only_relevant_sources(self):
        ask = ScriptedAsk("The Boston Celtics won the 2024 NBA Finals.")
        results, pages = self._nba_world()
        web = ScriptedWeb(results, pages)
        engine = build_engine(ask, web)
        task = research_task(
            "Who won the NBA Finals?", "NBA Finals", "2024 NBA Finals winner"
        )

        answer = engine.handle_request(question=task.original_prompt, task=task)

        self.assertIsNotNone(answer)
        self.assertEqual(answer.mode, ResponseMode.WEB_RESEARCH)
        self.assertIn(SourceType.WEB, answer.provenance)
        # Only the two NBA sources are admitted; dictionary/currency pages are not.
        relevance = task.context.get("source_relevance", [])
        admitted_urls = {entry["url"] for entry in relevance if entry["admitted"]}
        self.assertEqual(
            admitted_urls,
            {"https://www.nba.com/finals/2024", "https://www.espn.com/nba/story"},
        )
        # Rejections are recorded with a reason for diagnosis.
        rejected = task.context.get("rejected_sources", [])
        self.assertTrue(rejected)
        self.assertTrue(all(entry.get("reason") for entry in rejected))
        # The answer is the model's synthesis, not a raw dump of unrelated results.
        self.assertNotIn("currency", answer.text.casefold())

    def test_followup_preserves_subject(self):
        ask = ScriptedAsk("The Boston Celtics won the most recent NBA Finals.")
        results, pages = self._nba_world()
        web = ScriptedWeb(results, pages)
        engine = build_engine(ask, web)
        task = research_task(
            "How about who won the last NBA Finals?",
            "NBA Finals",
            "most recent NBA Finals winner",
        )

        answer = engine.handle_request(question=task.original_prompt, task=task)

        self.assertEqual(answer.mode, ResponseMode.WEB_RESEARCH)
        admitted = {
            entry["url"]
            for entry in task.context.get("source_relevance", [])
            if entry["admitted"]
        }
        self.assertTrue(admitted)  # subject preserved across the follow-up
        self.assertNotIn("dictionary", answer.text.casefold())

    def test_bart_simpson_character_description(self):
        ask = ScriptedAsk(
            "Bart Simpson is a fictional character and the eldest son of Homer "
            "Simpson in the animated series The Simpsons."
        )
        results = [
            {
                "title": "Bart Simpson",
                "url": "https://simpsons.fandom.com/wiki/Bart_Simpson",
                "snippet": "Bart Simpson is the eldest son of Homer and Marge Simpson.",
            }
        ]
        pages = {
            "https://simpsons.fandom.com/wiki/Bart_Simpson": (
                "Bart Simpson is a fictional character in The Simpsons, the eldest "
                "son of Homer and Marge Simpson. " * 4
            )
        }
        engine = build_engine(ask, ScriptedWeb(results, pages))
        task = research_task("Who is Bart Simpson?", "Bart Simpson", "Bart Simpson")

        answer = engine.handle_request(question=task.original_prompt, task=task)

        self.assertEqual(answer.mode, ResponseMode.WEB_RESEARCH)
        self.assertIn("Simpsons", answer.text)
        # No unrelated catchphrase is attributed to Bart.
        self.assertNotIn("eat my shorts", answer.text.casefold())


# ---------------------------------------------------------------------------
# B. Search relevance
# ---------------------------------------------------------------------------


class SearchRelevanceTests(unittest.TestCase):
    def test_wrong_subject_high_lexical_overlap_is_rejected(self):
        ask = ScriptedAsk("The currency is the won.")
        results = [
            {
                "title": "won currency",
                "url": "https://example.com/won",
                "snippet": "won won won currency won.",
            }
        ]
        pages = {"https://example.com/won": "won is a currency. won won won. " * 4}
        engine = build_engine(ask, ScriptedWeb(results, pages))
        task = research_task("Who won the NBA Finals?", "NBA Finals", "NBA Finals winner")

        engine.handle_request(question=task.original_prompt, task=task)

        admitted = [
            entry
            for entry in task.context.get("source_relevance", [])
            if entry["admitted"]
        ]
        self.assertEqual(admitted, [])
        self.assertTrue(task.context.get("rejected_sources"))


# ---------------------------------------------------------------------------
# C. Evidence synthesis / organization
# ---------------------------------------------------------------------------


class EvidenceSynthesisTests(unittest.TestCase):
    def test_snippet_and_page_for_same_url_render_once(self):
        manager = EvidenceManager()
        manager.add_web_results(
            {"results": [{"title": "T", "url": "https://x.test/a", "snippet": "short snippet"}]}
        )
        manager.add_web_page(
            {"url": "https://x.test/a", "title": "T", "text": "the full page body with detail"}
        )
        rendered = manager.render_for_prompt()
        self.assertEqual(rendered.count("https://x.test/a"), 1)
        self.assertIn("the full page body with detail", rendered)
        self.assertNotIn("short snippet", rendered)

    def test_syndicated_copy_is_collapsed(self):
        manager = EvidenceManager()
        body = "identical syndicated article body used by many sites. " * 3
        manager.add_web_page({"url": "https://a.test/x", "title": "A", "text": body})
        manager.add_web_page({"url": "https://b.test/x", "title": "B", "text": body})
        rendered = manager.render_for_prompt()
        self.assertEqual(rendered.count("identical syndicated article body"), 3)
        # Only one of the two syndicated URLs is rendered.
        self.assertEqual(
            rendered.count("https://a.test/x") + rendered.count("https://b.test/x"), 1
        )


# ---------------------------------------------------------------------------
# D. Claim verification
# ---------------------------------------------------------------------------


class ClaimVerificationTests(unittest.TestCase):
    def test_fully_supported(self):
        result = assess_claim_support(
            "The Boston Celtics won the 2024 NBA Finals.",
            "The Boston Celtics won the 2024 NBA Finals in five games.",
        )
        self.assertFalse(result.needs_qualification)
        self.assertIn("Boston Celtics", result.supported)

    def test_partially_supported(self):
        result = assess_claim_support(
            "The Boston Celtics Trophy was awarded.",
            "The Boston Celtics won the trophy.",
        )
        self.assertTrue(result.partially_supported)

    def test_unsupported_detail(self):
        result = assess_claim_support(
            "The Boston Celtics won in 2024 with coach Michael Jordan.",
            "The Boston Celtics won the 2024 NBA Finals.",
        )
        self.assertTrue(result.unsupported)
        self.assertTrue(result.needs_qualification)

    def test_contradicted_year(self):
        result = assess_claim_support(
            "The Boston Celtics won the 2019 NBA Finals.",
            "The Boston Celtics won the 2024 NBA Finals.",
        )
        self.assertTrue(result.has_contradicted)
        self.assertTrue(result.needs_qualification)


# ---------------------------------------------------------------------------
# E. Temporal understanding
# ---------------------------------------------------------------------------


class TemporalQueryTests(unittest.TestCase):
    def test_most_recent_event_query_keeps_subject_and_year(self):
        result = build_query(
            question="Who won the most recent NBA Finals?",
            subject="NBA Finals",
            event_result=True,
            temporal_period="2026",
            temporal_relation="most_recent",
        )
        self.assertIn("nba finals", result.query.casefold())
        self.assertIn("winner", result.query.casefold())
        self.assertIn("2026", result.query)

    def test_explicit_year_is_historical(self):
        result = build_query(
            question="Who won the 2024 NBA Finals?",
            subject="NBA Finals",
            event_result=True,
            temporal_period="2024",
            temporal_relation="explicit_year",
        )
        self.assertIn("2024", result.query)
        self.assertIn("nba finals", result.query.casefold())


# ---------------------------------------------------------------------------
# F. Multi-part research
# ---------------------------------------------------------------------------


class MultiPartResearchTests(unittest.TestCase):
    def test_requirements_decompose_and_cover(self):
        requirements = decompose_requirements(
            "Who won the NBA Finals and who was the Finals MVP?",
            subject="NBA Finals",
        )
        self.assertGreaterEqual(len(requirements), 2)
        evidence = (
            "The Boston Celtics won the 2024 NBA Finals. "
            "Jay Brown was named the Finals MVP."
        )
        covered = [req.covered_by(evidence, subject="NBA Finals") for req in requirements]
        self.assertTrue(all(covered))

    def test_subject_gating_rejects_unrelated_evidence(self):
        req = Requirement(text="who won the finals", terms=["finals"])
        self.assertFalse(req.covered_by("the currency won is used in Korea", subject="NBA Finals"))


# ---------------------------------------------------------------------------
# G. Answer synthesis
# ---------------------------------------------------------------------------


class AnswerSynthesisTests(unittest.TestCase):
    def test_grounded_answer_is_original_and_cited(self):
        ask = ScriptedAsk("The Boston Celtics won the 2024 NBA Finals.")
        results = [
            {
                "title": "2024 NBA Finals",
                "url": "https://www.nba.com/finals/2024",
                "snippet": "The Boston Celtics won the 2024 NBA Finals.",
            }
        ]
        pages = {
            "https://www.nba.com/finals/2024": (
                "The Boston Celtics won the 2024 NBA Finals. " * 4
            )
        }
        engine = build_engine(ask, ScriptedWeb(results, pages))
        task = research_task("Who won the NBA Finals?", "NBA Finals", "NBA Finals winner")

        answer = engine.handle_request(question=task.original_prompt, task=task)

        self.assertTrue(answer.used_model)
        self.assertTrue(answer.citations)
        self.assertNotIn("i found", answer.text.casefold())
        # The final answer appears once, not duplicated.
        self.assertEqual(answer.text.casefold().count("boston celtics"), 1)


if __name__ == "__main__":
    unittest.main()