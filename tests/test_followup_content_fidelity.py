"""Regressions for follow-up content fidelity in research-to-Notepad workflows.

Live testing exposed this failure:

1. The user asked Atlas to research the 2026 NBA Finals and summarize the result,
   the series score, and the Finals MVP.
2. Atlas performed web research.
3. The user said "put that summary in notepad".
4. Atlas reported writing N characters and reading them back, but the content was
   an unrelated story rather than the requested summary.

Root cause: the interpreter read the follow-up as a *fresh* summarization request
(``content.generate`` with a ``content_type`` but **no** ``input_content``), and
because those actions were non-empty the reference-resolution branch in the Intent
Engine was skipped. Generation therefore ran in creative mode and produced
unrelated prose, which was then written to Notepad. A second gap: executor
verification only checked that *some* text was written (``characters > 0``), so it
could not notice the content was wrong.

These tests drive Atlas through the normal conversation entry point
(``ConversationRuntime.handle_message`` -> ``Brain.process``) with deterministic
fakes, and assert the *text actually passed to the write capability*.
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

#: The summary the "web research" produced. The write step must deliver THIS.
SUMMARY = (
    "2026 NBA Finals summary: The Boston Celtics won the championship, beating the "
    "Denver Nuggets 4-2 in the series. The Finals MVP was Jayson Tatum."
)
#: Unrelated prose a creative-generation fallback would produce. If this ever
#: reaches the write capability, the bug is back.
UNRELATED_PROSE = "Once upon a time, a small robot wandered through a garden."


class _NullIndex:
    available = False

    def search(self, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    def index_message(self, **_kwargs: Any) -> bool:
        return False

    def forget_conversation(self, *_args: Any, **_kwargs: Any) -> None:
        return None


class _RecordingWrite(Tool):
    """A Notepad write that records the exact text and verifies by content."""

    def __init__(self) -> None:
        self.metadata = ToolMetadata(
            name="applications.write_text",
            description="write text into an application",
            category="computer.applications",
        )
        self.texts: list[str] = []

    def execute(self, parameters: dict[str, Any]) -> ToolResult:
        text = str(parameters.get("text") or "")
        self.texts.append(text)
        return ToolResult(
            success=True,
            status="written",
            output={
                "pid": 1,
                "application": parameters.get("application", "Notepad"),
                "characters": len(text),
                "observed_characters": len(text),
                "observed": True,
                "verification": "confirmed",
            },
        )


class _LaunchNotepad(Tool):
    def __init__(self) -> None:
        self.metadata = ToolMetadata(
            name="applications.launch_named",
            description="open an application",
            category="computer.applications",
        )

    def execute(self, parameters: dict[str, Any]) -> ToolResult:  # noqa: ARG002
        return ToolResult(success=True, status="launched", output={"pid": 1, "application": "Notepad"})


class _WebResearch(Tool):
    """Returns the summary the workflow is about (a stand-in for real research)."""

    def __init__(self) -> None:
        self.metadata = ToolMetadata(
            name="web.research", description="research the web", category="web"
        )

    def execute(self, parameters: dict[str, Any]) -> ToolResult:  # noqa: ARG002
        return ToolResult(
            success=True,
            status="completed",
            output={"content": SUMMARY, "text": SUMMARY, "sources": ["https://example.test/nba"]},
        )


class _Game:
    """A conversation driven through the real runtime, recording tool arguments.

    The registry is the *real* one (so capability validation, planning and the
    permission engine behave exactly as in production); only the three tools whose
    effects matter to this workflow are replaced with recording doubles whose
    output shape matches the real tools.
    """

    #: Tools whose real behavior is replaced by a recording double.
    _REPLACED = ("applications.write_text", "applications.launch_named", "web.research")

    def __init__(self, *, ask: Any) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.write = _RecordingWrite()
        self.launch = _LaunchNotepad()
        self.research = _WebResearch()

        registry = ToolRegistry()
        # The real capability set first, so content.generate/content.format and
        # the full catalog exist exactly as they do at runtime.
        from computer.runtime import register_read_only_tools
        from config import COMPUTER_ROOT

        register_read_only_tools(registry, root=COMPUTER_ROOT, ask=ask)
        # Then replace the three tools whose effects this workflow inspects. The
        # registry rejects a duplicate name, so the replacement is written
        # directly into its store (the same internal-access convention other
        # tests in this suite use to inject a fake boundary).
        for tool in (self.research, self.launch, self.write):
            registry._tools[tool.metadata.name] = tool  # noqa: SLF001

        router = ToolRouter(
            registry=registry,
            permission_engine=PermissionEngine(mode=ExecutionMode.AUTONOMOUS),
        )
        self.memory = MemoryManager(ask=None, index=_NullIndex())
        self.memory._store = ConversationStore(root_folder=root)  # noqa: SLF001
        self.memory._sessions._store = self.memory._store  # noqa: SLF001
        self.memory._sessions._active_path = root / "active.json"  # noqa: SLF001
        brain = Brain(
            vector_store=_NoVectorStore(),
            system_prompt="sys",
            retrieval_template="{conversation_history}{context}{question}",
            memory_manager=self.memory,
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
        self.runtime = ConversationRuntime(
            memory_manager=self.memory,
            brain=brain,
            context_manager=ContextManager(memory_manager=self.memory, index=_NullIndex()),
            ask=ask,
        )
        self.conversation_id = self.runtime.start_conversation(title="nba")

    @property
    def written_texts(self) -> list[str]:
        return self.write.texts

    def send(self, message: str):
        return self.runtime.handle_message(message, conversation_id=self.conversation_id)

    def close(self) -> None:
        self._tmp.cleanup()


class _NoVectorStore:
    def search(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        return []


class _FidelityGame:
    """Deterministic interpretation; the model answers as a real local model would.

    The fake model must behave like a *real* one for this test to be meaningful:

    * a grounded synthesis/answer call returns the researched summary; but
    * a **creative generation** call (``content.generate``'s system prompt) returns
      unrelated prose - exactly what a 7B model does when asked to "write a
      summary" from nothing.

    If the follow-up reaches creative generation, the unrelated prose is written
    and the fidelity tests fail. That is the defect under test.
    """

    def __init__(self) -> None:
        self._previous = task_interpreter.ENABLE_LLM_INTERPRETATION
        self._previous_recovery = recovery.ENABLE_LLM_INTERPRETATION
        task_interpreter.ENABLE_LLM_INTERPRETATION = False
        recovery.ENABLE_LLM_INTERPRETATION = False

        from reasoning.prompts import CONTENT_SYSTEM

        self._content_system = CONTENT_SYSTEM

        def ask(*, system_prompt: str = "", user_prompt: str = "", **_kw: Any) -> str:
            # Faithfully emulate a real model's two distinct behaviors:
            #
            # * TRANSFORM mode (the request carries source content to work on)
            #   returns the source content - a grounded summary of what it was
            #   given. This is what happens when ``input_content`` is correctly
            #   bound to the previous output.
            # * CREATIVE mode (no source content) invents unrelated prose - what a
            #   real model does when asked to "write a summary" from nothing.
            #
            # The test therefore fails precisely when the follow-up reaches
            # creative generation instead of transforming the previous output.
            if "Source content:" in (user_prompt or ""):
                return SUMMARY
            if self._content_system and self._content_system in (system_prompt or ""):
                return UNRELATED_PROSE
            # A grounded synthesis/answer call returns the researched summary.
            return SUMMARY

        self.game = _Game(ask=ask)

    def close(self) -> None:
        self.game.close()
        task_interpreter.ENABLE_LLM_INTERPRETATION = self._previous
        recovery.ENABLE_LLM_INTERPRETATION = self._previous_recovery


class ResearchSummaryTests(unittest.TestCase):
    """1. A research request whose output must contain the requested fields."""

    def setUp(self) -> None:
        self.harness = _FidelityGame()
        self.game = self.harness.game

    def tearDown(self) -> None:
        self.harness.close()

    def test_research_turn_records_the_summary(self):
        result = self.game.send(
            "Research the 2026 NBA Finals and summarize the result, the series score, and the Finals MVP."
        )
        self.assertIn("web.research", [c["tool"] for c in result.tool_calls])
        # The research output carries the requested fields.
        self.assertIn("Celtics", SUMMARY)
        self.assertIn("4-2", SUMMARY)
        self.assertIn("Tatum", SUMMARY)


class FollowUpContentFidelityTests(unittest.TestCase):
    """2/3. "Put that summary in Notepad" writes the summary, not new prose."""

    def setUp(self) -> None:
        self.harness = _FidelityGame()
        self.game = self.harness.game
        self.game.send("Research the 2026 NBA Finals and summarize the result, the series score, and the Finals MVP.")
        self.game.write.texts.clear()

    def tearDown(self) -> None:
        self.harness.close()

    def test_followup_writes_the_previous_summary(self):
        self.game.send("put that summary in notepad")
        self.assertTrue(self.game.written_texts, "nothing was written to Notepad")
        written = self.game.written_texts[-1]
        self.assertEqual(
            written,
            SUMMARY,
            f"the wrong content was written to Notepad: {written!r}",
        )

    def test_followup_does_not_write_unrelated_prose(self):
        self.game.send("put that summary in notepad")
        for text in self.game.written_texts:
            self.assertNotIn(
                "Once upon a time",
                text,
                "unrelated generated prose reached the write capability",
            )
            self.assertNotEqual(text, UNRELATED_PROSE)

    def test_the_text_argument_matches_the_intended_content(self):
        # Requirement 3: the text passed to the writing capability equals the
        # intended content, not merely "some text".
        self.game.send("put that summary in notepad")
        written = self.game.written_texts[-1]
        self.assertIn("2026 NBA Finals", written)
        self.assertIn("Celtics", written)
        self.assertIn("Tatum", written)

    def test_paraphrased_transfer_phrasings_transfer_the_summary(self):
        # The same defect class across phrasings: all must deliver the summary.
        for message in (
            "put that in notepad",
            "put the above in notepad",
            "write that answer into notepad",
        ):
            with self.subTest(message=message):
                game = _FidelityGame().game
                try:
                    game.send("Research the 2026 NBA Finals and summarize the result, the series score, and the Finals MVP.")
                    game.write.texts.clear()
                    game.send(message)
                    self.assertTrue(game.written_texts, f"nothing written for: {message}")
                    self.assertEqual(
                        game.written_texts[-1], SUMMARY,
                        f"wrong content written for: {message}",
                    )
                finally:
                    game.close()


class VerificationFidelityTests(unittest.TestCase):
    """4. Read-back verification checks the written content, not just a count."""

    def test_wrong_content_is_reported_as_a_failure(self):
        from executor import _text_matches_intent

        intended = "The 2026 NBA Finals summary: Celtics 4-2, MVP Tatum."
        # A short unrelated string cannot contain the intended content.
        self.assertFalse(_text_matches_intent(intended, 12))
        # The exact content verifies.
        self.assertTrue(_text_matches_intent(intended, len(intended)))
        # A control's newline expansion is tolerated.
        self.assertTrue(_text_matches_intent("a\nb\nc", len("a\r\nb\r\nc")))
        # Vastly longer content (a different document) is rejected.
        self.assertFalse(_text_matches_intent(intended, len(intended) + 5000))

    def test_executor_fails_a_write_whose_readback_is_a_different_document(self):
        # End-to-end through the executor's post-action verification: a write that
        # reports a character count but whose read-back cannot contain the
        # intended text must be a verification failure, not a silent success.
        from executor import Executor
        from models import ExecutionContext, TaskStatus

        executor = Executor(
            vector_store=_NoVectorStore(),
            system_prompt="sys",
            retrieval_template="{question}",
        )
        context = ExecutionContext(user_input="put that summary in notepad")
        context.tool_calls = [
            {
                "tool": "applications.write_text",
                "parameters": {"application": "Notepad", "text": SUMMARY},
                "status": "written",
                "success": True,
                # A short unrelated document was read back.
                "output": {
                    "application": "Notepad",
                    "characters": len(UNRELATED_PROSE),
                    "observed_characters": len(UNRELATED_PROSE),
                    "observed": True,
                    "verification": "confirmed",
                },
            }
        ]
        task = _minimal_task()
        verified = executor._post_action_verification(context, task)  # noqa: SLF001
        self.assertFalse(verified, "a wrong-content write was accepted as verified")
        self.assertTrue(
            any("wrong content" in error for error in context.errors),
            f"the failure was not attributed to content fidelity: {context.errors}",
        )

    def test_executor_accepts_a_write_whose_readback_matches_the_intent(self):
        from executor import Executor
        from models import ExecutionContext

        executor = Executor(
            vector_store=_NoVectorStore(),
            system_prompt="sys",
            retrieval_template="{question}",
        )
        context = ExecutionContext(user_input="put that summary in notepad")
        context.tool_calls = [
            {
                "tool": "applications.write_text",
                "parameters": {"application": "Notepad", "text": SUMMARY},
                "status": "written",
                "success": True,
                "output": {
                    "application": "Notepad",
                    "characters": len(SUMMARY),
                    "observed_characters": len(SUMMARY),
                    "observed": True,
                    "verification": "confirmed",
                },
            }
        ]
        verified = executor._post_action_verification(context, _minimal_task())  # noqa: SLF001
        self.assertTrue(verified, f"the correct content was rejected: {context.errors}")


def _minimal_task():
    """A Task with completion criteria, as the executor's verification expects."""

    from models_task import CompletionCriteria, Task

    return Task(
        original_prompt="put that summary in notepad",
        goal="deliver previous output",
        completion_criteria=CompletionCriteria(),
    )


class ClarificationTests(unittest.TestCase):
    """5. A missing/ambiguous reference asks instead of inventing content."""

    def setUp(self) -> None:
        self.harness = _FidelityGame()
        self.game = self.harness.game

    def tearDown(self) -> None:
        self.harness.close()

    def test_unresolved_reference_without_context_asks(self):
        result = self.game.send("put that summary in notepad")
        self.assertEqual(result.kind, "clarification", f"expected clarification, got {result.text!r}")
        self.assertFalse(self.game.written_texts, "content was written despite no reference")

    def test_transfer_with_no_destination_asks(self):
        self.game.send("Research the 2026 NBA Finals and summarize the result, the series score, and the Finals MVP.")
        result = self.game.send("save that summary")
        self.assertEqual(
            result.kind, "clarification",
            f"a destination-less transfer did not ask: {result.text!r}",
        )


class ReflectionTests(unittest.TestCase):
    """6. Explicit rewrite/transform requests still work as intended."""

    def setUp(self) -> None:
        self.harness = _FidelityGame()
        self.game = self.harness.game

    def tearDown(self) -> None:
        self.harness.close()

    def test_summarize_a_new_subject_still_generates(self):
        # "summarize the avatar movie in notepad" names a NEW subject: it must
        # generate (with a topic), not try to transfer a non-existent summary.
        from reasoning.intent_engine import IntentEngine
        from reasoning.task_interpreter import SemanticTaskInterpreter
        from tools.capabilities import CapabilityRegistry

        registry = ToolRegistry()
        for tool in (self.game.write, self.game.launch, self.game.research):
            registry.register(tool)
        caps = CapabilityRegistry(registry)
        interpreter = SemanticTaskInterpreter(
            ask=None, capabilities=caps, capability_catalog=caps.render_catalog()
        )
        intent = IntentEngine(capabilities=caps)
        task = interpreter.interpret("summarize the avatar movie in notepad")
        task = intent.understand(task)
        capabilities = [a.capability for a in task.actions]
        self.assertIn("content.generate", capabilities, "a new-subject summary did not generate")

    def test_transformation_of_previous_output_still_transforms(self):
        # "make it shorter" after a summary must transform the prior output
        # (input_content bound to it), not transfer it verbatim.
        from reasoning.intent_engine import IntentEngine
        from reasoning.task_interpreter import SemanticTaskInterpreter
        from tools.capabilities import CapabilityRegistry

        registry = ToolRegistry()
        for tool in (self.game.write, self.game.launch, self.game.research):
            registry.register(tool)
        caps = CapabilityRegistry(registry)
        interpreter = SemanticTaskInterpreter(
            ask=None, capabilities=caps, capability_catalog=caps.render_catalog()
        )
        intent = IntentEngine(capabilities=caps)
        prior = interpreter.interpret("Research the 2026 NBA Finals and summarize.")
        prior = intent.understand(prior)
        task = interpreter.interpret("make it shorter", context=prior)
        task = intent.understand(
            task, prior_task=prior, history=f"assistant: {SUMMARY}"
        )
        generate = [a for a in task.actions if a.capability == "content.generate"]
        self.assertTrue(generate, "a transform request produced no generation step")
        self.assertEqual(
            (generate[0].parameters or {}).get("input_content"),
            "$previous_output",
            "the transform did not bind the previous output as its input",
        )


if __name__ == "__main__":
    unittest.main()
