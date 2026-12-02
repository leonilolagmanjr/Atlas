"""Command-understanding tests for the authoritative Task-IR pipeline.

These tests cover the NL -> Task -> plan requirements directly, using the
production path (SemanticTaskInterpreter + TaskPlanner):

* Notepad / YouTube natural-language variations
* Application control phrasings
* Parameter preservation across the pipeline (topic / tone / length)
* Follow-up context
* Ambiguity handling
* Capability catalog surface
* Malformed LLM output handling

Assertions are on structured Task/plan fields, not on a legacy intent object.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from computer.runtime import register_read_only_tools  # noqa: E402
from config import COMPUTER_ROOT  # noqa: E402
from models_task import Task  # noqa: E402
from reasoning.interpreter import classify_category  # noqa: E402
from reasoning.json_llm import extract_json_object  # noqa: E402
from reasoning.task_interpreter import SemanticTaskInterpreter  # noqa: E402
from reasoning.task_planner import TaskPlanner  # noqa: E402
from tools.capabilities import CapabilityRegistry, render_capability_catalog  # noqa: E402
from tools.registry import ToolRegistry  # noqa: E402


def _capabilities() -> CapabilityRegistry:
    registry = ToolRegistry()
    register_read_only_tools(registry, root=COMPUTER_ROOT, ask=None)
    return CapabilityRegistry(registry)


_CAPS = _capabilities()
_INTERPRETER = SemanticTaskInterpreter(
    ask=None, capabilities=_CAPS, capability_catalog=_CAPS.render_catalog()
)
_PLANNER = TaskPlanner(capabilities=_CAPS)


def interpret(text: str, *, context=None):
    """Deterministic Task-IR interpretation: no network, no model."""
    return _INTERPRETER.interpret(text, context=context)


def plan(text: str):
    task = interpret(text)
    return task, _PLANNER.create_plan(task, user_question=text)


def tools(decision) -> list[str]:
    return [step.metadata.get("tool") for step in decision.plan.steps]


def params(decision, tool: str) -> dict:
    for step in decision.plan.steps:
        if step.metadata.get("tool") == tool:
            return step.metadata.get("parameters") or {}
    return {}


class NotepadVariationTests(unittest.TestCase):
    """Every Notepad phrasing resolves to the same task family."""

    CASES = [
        "create a poem in notepad",
        "create a poem about cars in notepad",
        "write a poem about cars in notepad",
        "create a funny poem about cars in notepad",
        "write a short poem about racing in notepad",
        "open notepad and write a poem about cars",
    ]

    def test_all_notepad_requests_share_task_family(self):
        for text in self.CASES:
            with self.subTest(text=text):
                task = interpret(text)
                self.assertEqual(task.goal, "create_content", text)
                self.assertEqual(task.entities.get("content_type"), "poem", text)
                self.assertEqual(
                    (task.entities.get("destination") or "").casefold(), "notepad", text
                )

    def test_open_notepad_and_write_still_targets_notepad(self):
        task = interpret("open notepad and write a poem about cars")
        self.assertEqual((task.entities.get("destination") or "").casefold(), "notepad")
        self.assertEqual(task.entities.get("content_type"), "poem")
        self.assertEqual(task.entities.get("topic"), "cars")

    def test_parameters_are_preserved_per_request(self):
        expectations = {
            # With no "about" subject, Task-IR keeps the request phrase as the topic.
            "create a poem in notepad": ("create a poem", None, None),
            "create a poem about cars in notepad": ("cars", None, None),
            "create a funny poem about cars in notepad": ("cars", "funny", None),
            "write a short poem about racing cars in notepad": ("racing cars", None, "short"),
        }
        for text, (topic, tone, length) in expectations.items():
            with self.subTest(text=text):
                task = interpret(text)
                self.assertEqual(task.entities.get("topic"), topic)
                self.assertEqual(task.entities.get("tone"), tone)
                self.assertEqual(task.entities.get("length"), length)


class YouTubeVariationTests(unittest.TestCase):
    CASES = [
        "search youtube for mrbeast videos",
        "find mrbeast videos on youtube",
        "search youtube for mrbeast",
        "show me mrbeast's latest videos",
        "find popular mrbeast videos on youtube",
        "search youtube for videos about cars",
        "find recent videos about AI",
    ]

    def test_all_youtube_requests_are_web_searches_on_youtube(self):
        for text in self.CASES:
            with self.subTest(text=text):
                task = interpret(text)
                self.assertEqual(task.goal, "search_web", text)
                generate = params(plan(text)[1], "web.search")
                self.assertEqual((generate.get("site") or "").casefold(), "youtube", text)

    def test_query_is_cleaned_of_site_and_sort_words(self):
        query = params(plan("search youtube for mrbeast videos")[1], "web.search")["query"]
        self.assertNotIn("youtube", query.casefold())
        self.assertIn("mrbeast", query.casefold())

    def test_query_keeps_topic_without_boilerplate(self):
        query = params(plan("search youtube for videos about cars")[1], "web.search")["query"]
        self.assertNotIn("youtube", query.casefold())
        self.assertIn("cars", query.casefold())

    def test_sort_is_extracted(self):
        latest = params(plan("show me mrbeast's latest videos")[1], "web.search")
        popular = params(plan("find popular mrbeast videos on youtube")[1], "web.search")
        self.assertEqual(latest.get("sort"), "latest")
        self.assertEqual(popular.get("sort"), "popular")

    def test_search_plan_passes_cleaned_query_and_site(self):
        decision = plan("find mrbeast videos on youtube")[1]
        search = params(decision, "web.search")
        self.assertEqual(decision.plan.steps[0].metadata["tool"], "web.search")
        self.assertEqual((search.get("site") or "").casefold(), "youtube")
        self.assertNotIn("youtube", search["query"].casefold())


class ApplicationControlTests(unittest.TestCase):
    CASES = {
        "open notepad": "notepad",
        "launch notepad": "notepad",
        "start notepad": "notepad",
        "open calculator": "calculator",
        "launch chrome": "chrome",
        "open vscode": "vscode",
    }

    def test_each_application_phrase_targets_the_right_app(self):
        for text, expected in self.CASES.items():
            with self.subTest(text=text):
                task = interpret(text)
                self.assertEqual(task.goal, "open_application", text)
                self.assertEqual(
                    (task.entities.get("application") or "").casefold(), expected, text
                )

    def test_launch_plan_uses_named_application_capability(self):
        decision = plan("open notepad")[1]
        step = decision.plan.steps[0]
        self.assertEqual(step.metadata["tool"], "applications.launch_named")
        self.assertEqual(
            step.metadata["parameters"]["application"].casefold(), "notepad"
        )


class ParameterPreservationTests(unittest.TestCase):
    """Modifiers must survive interpreter -> planner -> executor arguments."""

    def test_topic_and_tone_reach_the_generation_step(self):
        decision = plan("create a short funny poem about racing cars in notepad")[1]
        generate = params(decision, "content.generate")
        self.assertEqual(generate["content_type"], "poem")
        self.assertEqual(generate["topic"], "racing cars")
        self.assertEqual(generate["tone"], "funny")
        self.assertEqual(generate["length"], "short")

    def test_destination_reaches_the_write_step(self):
        decision = plan("create a funny poem about cars in notepad")[1]
        write = params(decision, "applications.write_text")
        self.assertEqual(write["application"].casefold(), "notepad")
        # The write step consumes generated content by reference, not a literal.
        self.assertTrue(str(write["text"]).startswith("$"))


class FollowUpContextTests(unittest.TestCase):
    def test_followup_inherits_destination_and_content_type(self):
        first = interpret("open notepad")
        follow_up = interpret("make it funny about cars", context=first)
        self.assertEqual(
            (follow_up.entities.get("destination") or "").casefold(), "notepad"
        )
        self.assertEqual(follow_up.entities.get("tone"), "funny")
        self.assertEqual(follow_up.entities.get("topic"), "cars")


class AmbiguityTests(unittest.TestCase):
    def test_unresolved_pronoun_target_requests_clarification(self):
        task = interpret("open it and write something about cars")
        self.assertTrue(task.needs_clarification)
        self.assertTrue(task.clarification_question)

    def test_clear_request_does_not_request_clarification(self):
        self.assertFalse(interpret("create a poem about cars in notepad").needs_clarification)

    def test_clarification_is_not_triggered_for_plain_app_launch(self):
        self.assertFalse(interpret("open notepad").needs_clarification)


class ClassifyCategoryTests(unittest.TestCase):
    """The live coarse-category helper still maps a structured view correctly."""

    def test_search_category_for_a_youtube_search(self):
        task = Task(task_type="search", entities={"site": "youtube"})
        self.assertEqual(classify_category(task, "search youtube for mrbeast"), "WEB_SEARCH")


class CapabilityCatalogTests(unittest.TestCase):
    def test_catalog_only_exposes_plannable_capabilities(self):
        catalog = render_capability_catalog(_CAPS._registry)

        self.assertIn("content.generate", catalog)
        self.assertIn("applications.write_text", catalog)
        self.assertIn("web.search", catalog)
        self.assertIn("filesystem.create_folder", catalog)
        self.assertNotIn("powershell.execute", catalog)
        self.assertNotIn("processes.list", catalog)


class MalformedLLMOutputTests(unittest.TestCase):
    def test_json_is_recovered_from_fenced_output(self):
        parsed = extract_json_object('```json\n{"intent": "search"}\n```')
        self.assertEqual(parsed, {"intent": "search"})

    def test_json_with_trailing_comma_is_repaired(self):
        parsed = extract_json_object('{"intent": "search", "topic": "cars",}')
        self.assertEqual(parsed["topic"], "cars")

    def test_non_json_returns_none(self):
        self.assertIsNone(extract_json_object("I cannot do that."))

    def test_from_mapping_clamps_confidence_and_drops_bad_types(self):
        task = Task.from_mapping(
            {"goal": "search_web", "confidence": 5, "entities": "not-a-dict"},
            prompt="search for cars",
        )
        self.assertEqual(task.confidence, 1.0)
        self.assertEqual(task.entities, {})


if __name__ == "__main__":
    unittest.main()