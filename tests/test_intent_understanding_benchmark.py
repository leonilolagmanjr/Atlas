"""Category-based intent-understanding regression benchmark.

Complements ``test_generalization_benchmark.py`` (paraphrase convergence) and
``test_semantic_reasoning.py`` (per-feature evaluation) by asserting the *decision
quality* the product promises, across representative natural-language categories:

* creative tasks must not trigger research;
* research tasks must consult the web and require evidence;
* informational questions stay local and need no external evidence;
* historical / yes-no factual claims require evidence (a claim is verified, not
  assumed);
* context-dependent follow-ups resolve against the prior turn;
* multi-operation requests plan both halves;
* genuinely ambiguous referents do not select a mutating capability.

Assertions are on structured properties (goal, evidence requirement, selected
capabilities, planned actions), never on an exact query string, so the benchmark
tests that understanding generalizes rather than encoding one phrasing. The
pipeline is deterministic and offline: nothing here executes a tool.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from computer.runtime import register_read_only_tools  # noqa: E402
from config import COMPUTER_ROOT  # noqa: E402
from reasoning.intent_engine import IntentEngine  # noqa: E402
from reasoning.query_router import QueryRouter  # noqa: E402
from reasoning.semantic_reasoning import SemanticReasoning  # noqa: E402
from reasoning.self_introspection import SelfIntrospection  # noqa: E402
from reasoning.source_selector import SourceSelector  # noqa: E402
from reasoning.task_interpreter import SemanticTaskInterpreter  # noqa: E402
from tools.capabilities import CapabilityRegistry  # noqa: E402
from tools.registry import ToolRegistry  # noqa: E402

_WRITE_CAPABILITIES = {"applications.write_text", "filesystem.write", "filesystem.create_folder"}
_WEB_CAPABILITIES = {"web.search", "web.research"}


def _capabilities() -> CapabilityRegistry:
    registry = ToolRegistry()
    register_read_only_tools(registry, root=COMPUTER_ROOT, ask=None)
    return CapabilityRegistry(registry)


class _Pipeline:
    def __init__(self) -> None:
        self.caps = _capabilities()
        self.interpreter = SemanticTaskInterpreter(
            ask=None, capabilities=self.caps, capability_catalog=self.caps.render_catalog()
        )
        self.intent_engine = IntentEngine(capabilities=self.caps)
        self.semantics = SemanticReasoning(ask=None, capabilities=self.caps)
        self.router = QueryRouter()
        self.selector = SourceSelector(self.caps)
        self.introspection = SelfIntrospection(self.caps, model_name="test-model")

    def reason(self, text: str, *, prior_task=None):
        task = self.interpreter.interpret(text, context=prior_task)
        task = self.intent_engine.understand(task, prior_task=prior_task)
        decision = self.semantics.reason(text, task=task, prior_task=prior_task)
        return task, decision

    def action_capabilities(self, task) -> set[str]:
        return {a.capability for a in task.actions}


class CreativeTaskTests(unittest.TestCase):
    """A creative request is about producing content, not looking it up."""

    CASES = [
        "Write a poem about search engines.",
        "Create a story about artificial intelligence.",
        "Write an essay about search technology.",
    ]

    def setUp(self) -> None:
        self.pipeline = _Pipeline()

    def test_creative_requests_do_not_select_web(self):
        for text in self.CASES:
            with self.subTest(text=text):
                task, decision = self.pipeline.reason(text)
                self.assertEqual(task.goal, "create", text)
                self.assertFalse(
                    set(decision.capabilities.capabilities) & _WEB_CAPABILITIES,
                    f"a creative request selected a web capability: {text}",
                )


class ResearchTaskTests(unittest.TestCase):
    """A research request consults the web and requires evidence."""

    CASES = [
        "Search for MrBeast.",
        "Research the latest AI developments.",
        "Find information about Python.",
    ]

    def setUp(self) -> None:
        self.pipeline = _Pipeline()

    def test_research_requests_consult_the_web(self):
        for text in self.CASES:
            with self.subTest(text=text):
                task, decision = self.pipeline.reason(text)
                self.assertEqual(task.evidence_requirement, "required", text)
                self.assertTrue(
                    set(decision.capabilities.capabilities) & _WEB_CAPABILITIES,
                    f"a research request selected no web capability: {text}",
                )


class InformationalQuestionTests(unittest.TestCase):
    """An explanatory question is answered from knowledge, without the web."""

    CASES = [
        "Explain how search engines work.",
        "What is machine learning?",
        "Why does a computer use RAM?",
    ]

    def setUp(self) -> None:
        self.pipeline = _Pipeline()

    def test_informational_questions_stay_local(self):
        for text in self.CASES:
            with self.subTest(text=text):
                task, decision = self.pipeline.reason(text)
                self.assertEqual(task.goal, "answer", text)
                self.assertEqual(task.evidence_requirement, "unnecessary", text)
                self.assertFalse(set(decision.capabilities.capabilities) & _WEB_CAPABILITIES, text)


class FactualVerificationTests(unittest.TestCase):
    """A yes/no or event claim about the world must be checked against evidence."""

    CASES = [
        "Did the Cavaliers sweep the Warriors in the 2015 NBA Finals?",
        "Who won the 2015 NBA Finals?",
        "Was this person president in 2010?",
    ]

    def setUp(self) -> None:
        self.pipeline = _Pipeline()

    def test_factual_claims_require_evidence(self):
        for text in self.CASES:
            with self.subTest(text=text):
                task, decision = self.pipeline.reason(text)
                self.assertEqual(task.evidence_requirement, "required", text)
                self.assertTrue(
                    set(decision.capabilities.capabilities) & _WEB_CAPABILITIES,
                    f"a factual claim selected no evidence-gathering capability: {text}",
                )


class ContextDependentTests(unittest.TestCase):
    """A follow-up resolves against the previous turn, not a new workflow."""

    def setUp(self) -> None:
        self.pipeline = _Pipeline()
        self.prior, _ = self.pipeline.reason("Research the latest Python developments.")

    def test_summarize_consumes_previous_output_without_new_research(self):
        task, decision = self.pipeline.reason("Summarize it.", prior_task=self.prior)
        self.assertIn(task.goal, {"summarize", "transform"})
        self.assertFalse(set(decision.capabilities.capabilities) & _WEB_CAPABILITIES)

    def test_same_workflow_replaces_subject(self):
        task, decision = self.pipeline.reason(
            "Now do the same for JavaScript.", prior_task=self.prior
        )
        self.assertEqual(task.goal, "research")
        self.assertTrue(set(decision.capabilities.capabilities) & _WEB_CAPABILITIES)
        self.assertIn("javascript", (decision.reading.subject or "").casefold())


class MultiOperationTests(unittest.TestCase):
    """A request with two operations plans both halves."""

    CASES = [
        "Find the most popular Minecraft YouTuber and put the answer in Notepad.",
        "Research the history of Python and summarize it.",
        "Find information about Python and save it to a file.",
    ]

    def setUp(self) -> None:
        self.pipeline = _Pipeline()

    def test_multi_operation_requests_plan_research_and_delivery(self):
        for text in self.CASES:
            with self.subTest(text=text):
                task, _ = self.pipeline.reason(text)
                caps = self.pipeline.action_capabilities(task)
                self.assertTrue(
                    caps & _WEB_CAPABILITIES,
                    f"the research half selected no web capability: {text}",
                )
                self.assertTrue(
                    caps & (_WRITE_CAPABILITIES | {"content.generate", "content.format"}),
                    f"the delivery/transform half selected no capability: {text}",
                )


class AmbiguousRequestTests(unittest.TestCase):
    """A referent with no antecedent must not trigger a mutating action."""

    CASES = ["Put it there.", "Make it better.", "Find that one."]

    def setUp(self) -> None:
        self.pipeline = _Pipeline()

    def test_ambiguous_requests_do_not_mutate(self):
        for text in self.CASES:
            with self.subTest(text=text):
                task, _ = self.pipeline.reason(text)
                self.assertFalse(
                    self.pipeline.action_capabilities(task) & _WRITE_CAPABILITIES,
                    f"an ambiguous request selected a mutating capability: {text}",
                )


class SemanticDistinctionTests(unittest.TestCase):
    """Similar wording, different objectives, must not collapse to one intent."""

    def setUp(self) -> None:
        self.pipeline = _Pipeline()

    def test_comparison_is_a_comparison(self):
        task, _ = self.pipeline.reason("Compare the performance of iPhone and Samsung.")
        self.assertEqual(task.goal, "compare")

    def test_explanation_is_not_a_mutation(self):
        task, _ = self.pipeline.reason("Explain the difference between Python and JavaScript.")
        self.assertIn(task.goal, {"compare", "answer"})
        self.assertFalse(self.pipeline.action_capabilities(task) & _WRITE_CAPABILITIES)

    def test_recommendation_is_not_a_mutation(self):
        # A recommendation may be answered directly or researched, but it must not
        # silently become a file-mutating action.
        task, _ = self.pipeline.reason("Recommend which laptop I should buy.")
        self.assertIn(task.goal, {"answer", "research"})
        self.assertFalse(self.pipeline.action_capabilities(task) & _WRITE_CAPABILITIES)


class ConstraintPreservationTests(unittest.TestCase):
    """Explicit constraints must survive interpretation into the research query."""

    def setUp(self) -> None:
        self.pipeline = _Pipeline()

    def test_exclusion_survives_into_the_query(self):
        task, _ = self.pipeline.reason(
            "Find alternatives to Notion, but exclude products from Microsoft."
        )
        query = str(task.entities.get("research_query") or "").casefold()
        self.assertIn("exclude", query)
        self.assertIn("microsoft", query)

    def test_quantity_is_preserved(self):
        task, _ = self.pipeline.reason("Find the cheapest 4K monitor under 300 dollars.")
        self.assertEqual(task.entities.get("quantity"), 4)


class EntityUnderstandingTests(unittest.TestCase):
    """The subject, not a related entity, is what the request is about."""

    def setUp(self) -> None:
        self.pipeline = _Pipeline()
        self.prior, _ = self.pipeline.reason("Research the latest Python developments.")

    def test_follow_up_replaces_the_subject(self):
        task, decision = self.pipeline.reason(
            "Now do the same for JavaScript.", prior_task=self.prior
        )
        self.assertEqual(task.goal, "research")
        self.assertIn("javascript", (decision.reading.subject or "").casefold())


class RecommendationEvidenceTests(unittest.TestCase):
    """Recommendation requests choose an evidence policy by intent, not by keyword."""

    def setUp(self) -> None:
        self.pipeline = _Pipeline()

    def _caps(self, task, decision):
        return set(decision.capabilities.capabilities)

    def test_general_advice_does_not_trigger_research(self):
        task, decision = self.pipeline.reason("Recommend a way to organize my desk.")
        self.assertEqual(task.evidence_requirement, "unnecessary")
        self.assertFalse(self._caps(task, decision) & _WEB_CAPABILITIES)

    def test_product_recommendation_requires_evidence(self):
        task, decision = self.pipeline.reason("Recommend which laptop I should buy.")
        self.assertEqual(task.evidence_requirement, "required")
        self.assertTrue(self._caps(task, decision) & _WEB_CAPABILITIES)

    def test_current_market_recommendation_requires_evidence(self):
        task, decision = self.pipeline.reason(
            "Recommend the best 400cc motorcycles currently available in the Philippines."
        )
        self.assertEqual(task.evidence_requirement, "required")
        self.assertTrue(self._caps(task, decision) & _WEB_CAPABILITIES)

    def test_personalized_recommendation_requires_evidence(self):
        task, decision = self.pipeline.reason(
            "Which laptop should I buy based on my requirements?"
        )
        self.assertEqual(task.evidence_requirement, "required")

    def test_budget_recommendation_requires_evidence(self):
        task, decision = self.pipeline.reason(
            "Recommend a laptop under 500 dollars."
        )
        self.assertEqual(task.evidence_requirement, "required")

    def test_comparison_is_not_a_recommendation(self):
        task, _ = self.pipeline.reason("Compare the performance of iPhone and Samsung.")
        self.assertEqual(task.goal, "compare")

    def test_explanation_is_not_a_recommendation(self):
        task, _ = self.pipeline.reason("Explain the difference between Python and JavaScript.")
        self.assertIn(task.goal, {"compare", "answer"})

    def test_action_is_not_a_recommendation(self):
        task, decision = self.pipeline.reason("Buy this laptop.")
        self.assertFalse(self._caps(task, decision) & _WEB_CAPABILITIES)


if __name__ == "__main__":
    unittest.main()