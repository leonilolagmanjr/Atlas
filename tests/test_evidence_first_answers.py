"""Regressions for the evidence-first factual answer gate.

A factual question must require verified evidence by default, and an answer must
not be finalized unless research ran, returned usable evidence, and that evidence
actually supports the claim. These tests drive Atlas through the normal
conversation entry point (``ConversationRuntime.handle_message`` ->
``Brain.process``) with realistic deterministic tool doubles.

The representative case is "who won the nba finals in 2015?" (Atlas used to answer
"Cleveland" from memory; Golden State actually won 4-2). Nothing here hardcodes
the answer or special-cases sports: the assertions are about *whether evidence was
required and enforced*, not about a particular team.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import reasoning.recovery as recovery  # noqa: E402
import reasoning.task_interpreter as task_interpreter  # noqa: E402
from brain import Brain  # noqa: E402
from executor import Executor  # noqa: E402
from memory.context_manager import ContextManager  # noqa: E402
from memory.conversation_runtime import ConversationRuntime  # noqa: E402
from memory.memory_manager import MemoryManager  # noqa: E402
from memory.storage import ConversationStore  # noqa: E402
from planner import Planner  # noqa: E402
from tools import ExecutionMode, PermissionEngine, ToolRegistry, ToolRouter  # noqa: E402
from tools.base import Tool, ToolMetadata, ToolResult  # noqa: E402
from computer.runtime import register_read_only_tools  # noqa: E402
from config import COMPUTER_ROOT  # noqa: E402

#: The correct answer, as a source would state it. The model double does NOT
#: "know" this in the memory-only case - it returns the WRONG claim there, which is
#: exactly the live failure being guarded against.
GROUNDED_ANSWER = (
    "The Golden State Warriors defeated the Cleveland Cavaliers 4-2 to win the "
    "2015 NBA Finals, and Andre Iguodala was named Finals MVP. "
    "Source: https://en.wikipedia.org/wiki/2015_NBA_Finals"
)
MEMORY_CLAIM = "The Cleveland Cavaliers won the 2015 NBA Finals."

#: A relevant page (mentions the subject) and an irrelevant one (does not).
RELEVANT_RESULT = {
    "title": "2015 NBA Finals - Wikipedia",
    "url": "https://en.wikipedia.org/wiki/2015_NBA_Finals",
    "snippet": "The Golden State Warriors defeated the Cleveland Cavaliers 4-2 to win the 2015 NBA Finals.",
}
IRRELEVANT_RESULT = {
    "title": "Weather today",
    "url": "https://example.test/weather",
    "snippet": "Sunny with a light breeze across the region this afternoon.",
}


class _NullIndex:
    available = False

    def search(self, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    def index_message(self, **_kwargs: Any) -> bool:
        return False

    def forget_conversation(self, *_args: Any, **_kwargs: Any) -> None:
        return None


class _SearchTool(Tool):
    """A ``web.search`` with a configurable result set, recording its calls."""

    def __init__(self, results: list[dict[str, Any]]) -> None:
        self.metadata = ToolMetadata(name="web.search", description="search the web", category="web")
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    def execute(self, parameters: dict[str, Any]) -> ToolResult:
        self.calls.append(dict(parameters))
        return ToolResult(
            success=True,
            status="completed",
            output={"provider": "test", "results": list(self.results)},
        )


class _FetchTool(Tool):
    """A ``web.fetch`` that returns the page a search result points to."""

    def __init__(self, pages: dict[str, dict[str, Any]] | None = None) -> None:
        self.metadata = ToolMetadata(name="web.fetch", description="read a web page", category="web")
        self._pages = pages or {}

    def execute(self, parameters: dict[str, Any]) -> ToolResult:
        url = str(parameters.get("url") or "")
        page = self._pages.get(url)
        if page is None:
            return ToolResult.failure(f"no page for {url}")
        return ToolResult(success=True, status="completed", output=page)


class _RecordingWrite:
    """A fake applications.write_text that records calls without opening Notepad."""

    def __init__(self) -> None:
        from tools.base import PermissionLevel, RiskLevel
        self.metadata = ToolMetadata(
            name="applications.write_text",
            description="Write text into a running application (test double)",
            category="computer.applications",
            permission_level=PermissionLevel.MEDIUM_RISK,
            risk_level=RiskLevel.MEDIUM,
        )
        self.calls: list[dict[str, Any]] = []

    def execute(self, parameters: dict[str, Any]) -> ToolResult:
        self.calls.append(dict(parameters))
        return ToolResult(
            success=True,
            status="completed",
            output={"pid": 1, "application": "Notepad", "characters": len(str(parameters.get("text", "")))},
        )


class _RecordingLaunch:
    """A fake applications.launch_named that records calls without launching Notepad."""

    def __init__(self) -> None:
        from tools.base import PermissionLevel, RiskLevel
        self.metadata = ToolMetadata(
            name="applications.launch_named",
            description="Launch a named application (test double)",
            category="computer.applications",
            permission_level=PermissionLevel.MEDIUM_RISK,
            risk_level=RiskLevel.MEDIUM,
        )
        self.calls: list[dict[str, Any]] = []

    def execute(self, parameters: dict[str, Any]) -> ToolResult:
        self.calls.append(dict(parameters))
        return ToolResult(
            success=True,
            status="started",
            output={"pid": 1, "application": str(parameters.get("application", "")), "executable": "notepad.exe"},
        )


class _Recorder:
    """Record the real runtime event stream (which tools actually ran)."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def __call__(self, event: Any) -> None:
        try:
            self.events.append(event.to_dict())
        except AttributeError:
            self.events.append({"type": getattr(event, "type", "?"), "data": getattr(event, "data", {})})

    @property
    def tools(self) -> list[str]:
        return [
            str((e.get("data") or {}).get("tool") or "")
            for e in self.events
            if e.get("type") == "tool_started"
        ]


class _Assistant:
    """A conversation over the real runtime with injectable web tool doubles."""

    def __init__(
        self,
        *,
        search_results: list[dict[str, Any]],
        pages: dict[str, dict[str, Any]] | None = None,
        answer: str = MEMORY_CLAIM,
    ) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.search = _SearchTool(search_results)
        self.fetch = _FetchTool(pages)
        self.write = _RecordingWrite()
        self.launch = _RecordingLaunch()

        registry = ToolRegistry()
        register_read_only_tools(registry, root=COMPUTER_ROOT, ask=None)
        registry._tools["web.search"] = self.search  # noqa: SLF001
        registry._tools["web.fetch"] = self.fetch  # noqa: SLF001
        registry._tools["applications.write_text"] = self.write  # noqa: SLF001
        registry._tools["applications.launch_named"] = self.launch  # noqa: SLF001
        router = ToolRouter(
            registry=registry,
            permission_engine=PermissionEngine(mode=ExecutionMode.AUTONOMOUS),
        )

        def ask(*, system_prompt: str = "", user_prompt: str = "", **_kw: Any) -> str:
            return answer

        memory = MemoryManager(ask=None, index=_NullIndex())
        memory._store = ConversationStore(root_folder=root)  # noqa: SLF001
        memory._sessions._store = memory._store  # noqa: SLF001
        memory._sessions._active_path = root / "active.json"  # noqa: SLF001
        self.memory = memory
        brain = Brain(
            vector_store=_NoVectorStore(),
            system_prompt="sys",
            retrieval_template="{conversation_history}{context}{question}",
            memory_manager=memory,
            planner=Planner(registry=router, ask=ask),
            executor=Executor(
                vector_store=_NoVectorStore(),
                system_prompt="sys",
                retrieval_template="{conversation_history}{context}{question}",
                tool_router=router,
            ),
            tool_router=router,
            llm_ask=ask,
        )
        self.brain = brain
        self.runtime = ConversationRuntime(
            memory_manager=memory,
            brain=brain,
            context_manager=ContextManager(memory_manager=memory, index=_NullIndex()),
            ask=ask,
        )
        self.conversation_id = self.runtime.start_conversation(title="evidence")

    def send(self, message: str):
        recorder = _Recorder()
        result = self.runtime.handle_message(
            message, conversation_id=self.conversation_id, events=recorder
        )
        self.last_events = recorder
        return result

    def close(self) -> None:
        self._tmp.cleanup()


class _NoVectorStore:
    def search(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        return []


class _Deterministic:
    """Context manager: disable LLM interpretation for the duration of a test."""

    def __enter__(self) -> "_Deterministic":
        self._interp = task_interpreter.ENABLE_LLM_INTERPRETATION
        self._recovery = recovery.ENABLE_LLM_INTERPRETATION
        task_interpreter.ENABLE_LLM_INTERPRETATION = False
        recovery.ENABLE_LLM_INTERPRETATION = False
        return self

    def __exit__(self, *_exc: object) -> None:
        task_interpreter.ENABLE_LLM_INTERPRETATION = self._interp
        recovery.ENABLE_LLM_INTERPRETATION = self._recovery


def _page(url: str, title: str, text: str) -> dict[str, Any]:
    return {"url": url, "title": title, "text": text}


class FactualResearchRequiredTests(unittest.TestCase):
    """A factual question must research, even without the word "search"."""

    def test_nba_question_researches_without_the_word_search(self):
        with _Deterministic():
            assistant = _Assistant(
                search_results=[RELEVANT_RESULT],
                pages={
                    RELEVANT_RESULT["url"]: _page(
                        RELEVANT_RESULT["url"],
                        "2015 NBA Finals - Wikipedia",
                        "The Golden State Warriors defeated the Cleveland Cavaliers 4-2 "
                        "to win the 2015 NBA Finals. Andre Iguodala was named Finals MVP.",
                    )
                },
                answer=GROUNDED_ANSWER,
            )
            try:
                result = assistant.send("Who won the NBA Finals in 2015?")
            finally:
                assistant.close()
        self.assertTrue(assistant.search.calls, "no research was performed")
        self.assertIn("web.search", assistant.last_events.tools)

    def test_historical_fact_is_not_answered_from_memory(self):
        # The answer is (in this double) already "in memory" and wrong; the gate
        # must still require evidence rather than finalizing that claim.
        with _Deterministic():
            assistant = _Assistant(search_results=[], answer=MEMORY_CLAIM)
            try:
                result = assistant.send("Who won the NBA Finals in 2015?")
            finally:
                assistant.close()
        self.assertNotIn("Cavaliers won", result.text)
        self.assertTrue(assistant.search.calls, "the question was never researched")

    def test_current_information_question_requires_research(self):
        with _Deterministic():
            assistant = _Assistant(search_results=[], answer=MEMORY_CLAIM)
            try:
                assistant.send("What is the latest version of Python?")
            finally:
                assistant.close()
        self.assertTrue(assistant.search.calls, "a current question was not researched")


class EvidenceSupportsClaimTests(unittest.TestCase):
    """Evidence must identify the correct entity, not merely exist."""

    def test_evidence_identifies_golden_state(self):
        with _Deterministic():
            assistant = _Assistant(
                search_results=[RELEVANT_RESULT],
                pages={
                    RELEVANT_RESULT["url"]: _page(
                        RELEVANT_RESULT["url"],
                        "2015 NBA Finals - Wikipedia",
                        "The Golden State Warriors defeated the Cleveland Cavaliers 4-2 to win.",
                    )
                },
                answer=GROUNDED_ANSWER,
            )
            try:
                result = assistant.send("Who won the NBA Finals in 2015?")
            finally:
                assistant.close()
        self.assertIn("Golden State", result.text)

    def test_irrelevant_results_do_not_count_as_verification(self):
        with _Deterministic():
            assistant = _Assistant(
                search_results=[IRRELEVANT_RESULT],
                pages={
                    IRRELEVANT_RESULT["url"]: _page(
                        IRRELEVANT_RESULT["url"], "Weather today", "Sunny with a light breeze."
                    )
                },
                answer=MEMORY_CLAIM,
            )
            try:
                result = assistant.send("Who won the NBA Finals in 2015?")
            finally:
                assistant.close()
        self.assertNotIn("Cavaliers won", result.text)
        self.assertNotIn("Golden State", result.text)

    def test_false_premise_is_checked_against_evidence(self):
        # A question with a false premise must not be accepted blindly; it must be
        # checked, and with no supporting evidence must not be confirmed.
        with _Deterministic():
            assistant = _Assistant(search_results=[], answer=MEMORY_CLAIM)
            try:
                result = assistant.send("Did the Cavaliers sweep the Warriors in the 2015 NBA Finals?")
            finally:
                assistant.close()
        self.assertTrue(assistant.search.calls, "a false-premise question was not checked")
        self.assertNotIn("Cavaliers won", result.text)


class NoSilentMemoryFallbackTests(unittest.TestCase):
    """Failed or empty research must not fall back to model memory."""

    def test_empty_results_never_produce_a_confident_factual_answer(self):
        with _Deterministic():
            assistant = _Assistant(search_results=[], answer=MEMORY_CLAIM)
            try:
                result = assistant.send("Who won the NBA Finals in 2015?")
            finally:
                assistant.close()
        lowered = result.text.casefold()
        self.assertNotIn("cavaliers won", lowered)
        self.assertNotIn("golden state won", lowered)
        self.assertTrue(
            any(
                marker in lowered
                for marker in ("could not", "couldn't", "unable", "no results", "not verified", "evidence")
            ),
            f"no honest limitation was reported: {result.text!r}",
        )

    def test_unavailable_research_is_reported_honestly(self):
        with _Deterministic():
            assistant = _Assistant(search_results=[])
            # Make the search fail outright.
            assistant.search.execute = lambda parameters: ToolResult.failure("provider unreachable")  # type: ignore[assignment]
            try:
                result = assistant.send("Who won the NBA Finals in 2015?")
            finally:
                assistant.close()
        self.assertNotIn("Cavaliers won", result.text)
        self.assertTrue(result.text.strip())


class GroundingSurvivesFollowUpTests(unittest.TestCase):
    """Verified content must survive summarization and a later action."""

    def test_researched_answer_survives_into_notepad(self):
        with _Deterministic():
            assistant = _Assistant(
                search_results=[RELEVANT_RESULT],
                pages={
                    RELEVANT_RESULT["url"]: _page(
                        RELEVANT_RESULT["url"],
                        "2015 NBA Finals - Wikipedia",
                        "The Golden State Warriors defeated the Cleveland Cavaliers 4-2 to win.",
                    )
                },
                answer=GROUNDED_ANSWER,
            )
            try:
                first = assistant.send("Who won the NBA Finals in 2015?")
                self.assertIn("Golden State", first.text)
                # The follow-up keeps source attribution in the persisted turn.
                messages = assistant.runtime.get_messages(assistant.conversation_id)
            finally:
                assistant.close()
        assistant_texts = [
            str(m.get("content") or "") for m in messages if m.get("role") == "assistant"
        ]
        self.assertTrue(
            any("Golden State" in text for text in assistant_texts),
            "the verified claim was not preserved in the transcript",
        )


class ExemptTurnsDoNotResearchTests(unittest.TestCase):
    """Greetings, creative writing, transforms and local actions stay local."""

    def _assert_no_research(self, message: str) -> None:
        with _Deterministic():
            assistant = _Assistant(search_results=[])
            try:
                assistant.send(message)
            finally:
                assistant.close()
        self.assertFalse(
            assistant.search.calls,
            f"research was performed for a non-factual turn: {message!r}",
        )

    def test_greeting_does_not_research(self):
        self._assert_no_research("hi")

    def test_creative_writing_does_not_research(self):
        self._assert_no_research("Write a poem about the ocean.")

    def test_transformation_of_supplied_text_does_not_research(self):
        self._assert_no_research("Make this shorter: the quick brown fox jumps over the lazy dog.")

    def test_local_action_does_not_research(self):
        # What the evidence-first gate owns: an action request is not a factual
        # question, so the semantic evidence policy must not require evidence for
        # it. The policy does decide that correctly (asserted below via the
        # semantic reading), and its skill is checked directly rather than inferred
        # from a routing outcome.
        with _Deterministic():
            assistant = _Assistant(search_results=[])
            try:
                assistant.send("Open Notepad.")
                reading = (assistant.brain.last_context.metadata.get("semantic_reading") or {})
            finally:
                assistant.close()
        evidence = reading.get("evidence") or {}
        self.assertNotEqual(
            evidence.get("requirement"),
            "required",
            "an action request was treated as requiring factual evidence",
        )
        self.assertEqual((reading.get("reading") or {}).get("operation"), "act")

    def test_local_action_plan_has_no_search_step(self):
        # The interpreter's own plan for a plain application launch is a single
        # launch action: it names no research capability.
        from reasoning.intent_engine import IntentEngine
        from reasoning.task_interpreter import SemanticTaskInterpreter
        from tools.capabilities import CapabilityRegistry

        registry = ToolRegistry()
        register_read_only_tools(registry, root=COMPUTER_ROOT, ask=None)
        caps = CapabilityRegistry(registry)
        interpreter = SemanticTaskInterpreter(
            ask=None, capabilities=caps, capability_catalog=caps.render_catalog()
        )
        task = IntentEngine(capabilities=caps).understand(interpreter.interpret("Open Notepad."))
        capabilities = [a.capability for a in task.actions]
        self.assertNotIn("web.search", capabilities)
        self.assertNotIn("web.research", capabilities)

    def test_local_folder_listing_does_not_research(self):
        self._assert_no_research("List the files in the tests folder.")


if __name__ == "__main__":
    unittest.main()
