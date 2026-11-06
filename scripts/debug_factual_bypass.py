"""Trace a factual question end-to-end through the real Brain.

Shows which evidence requirement the task carries, what tools ran, and what the
final answer was - so the bypass is established from data.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import reasoning.recovery as recovery  # noqa: E402
import reasoning.task_interpreter as task_interpreter  # noqa: E402

task_interpreter.ENABLE_LLM_INTERPRETATION = False
recovery.ENABLE_LLM_INTERPRETATION = False

from brain import Brain  # noqa: E402
from executor import Executor  # noqa: E402
from planner import Planner  # noqa: E402
from tools import ExecutionMode, PermissionEngine, ToolRegistry, ToolRouter  # noqa: E402
from tools.base import Tool, ToolMetadata, ToolResult  # noqa: E402
from computer.runtime import register_read_only_tools  # noqa: E402
from config import COMPUTER_ROOT  # noqa: E402


class _VS:
    def search(self, *a, **k):
        return []


class _EmptySearch(Tool):
    """A web search that succeeds but returns nothing (the dangerous case)."""

    def __init__(self):
        self.metadata = ToolMetadata(name="web.search", description="search", category="web")
        self.calls = []

    def execute(self, parameters):
        self.calls.append(dict(parameters))
        return ToolResult(success=True, status="completed", output={"provider": "t", "results": []})


def main() -> None:
    registry = ToolRegistry()
    register_read_only_tools(registry, root=COMPUTER_ROOT, ask=None)
    empty = _EmptySearch()
    registry._tools["web.search"] = empty
    router = ToolRouter(registry=registry, permission_engine=PermissionEngine(mode=ExecutionMode.AUTONOMOUS))

    def ask(*, system_prompt="", user_prompt="", **kw):
        # A model that confidently answers from memory.
        return "The Cleveland Cavaliers won the 2015 NBA Finals."

    brain = Brain(
        vector_store=_VS(),
        system_prompt="s",
        retrieval_template="{question}",
        planner=Planner(registry=router, ask=ask),
        executor=Executor(
            vector_store=_VS(),
            system_prompt="s",
            retrieval_template="{question}",
            tool_router=router,
        ),
        tool_router=router,
        llm_ask=ask,
    )
    for question in (
        "who won the nba finals in 2015?",
        "Why did the Roman Empire fall?",
        "who is the president of France?",
    ):
        empty.calls.clear()
        answer = brain.process(question)
        ctx = brain.last_context
        task = ctx.metadata.get("task", {})
        print("=" * 70)
        print("Q:", question)
        print("  task.evidence_requirement:", task.get("evidence_requirement"))
        print("  task.current_information_required:", task.get("current_information_required"))
        print("  task.sources:", task.get("sources"))
        print("  tools run:", ["web.search"] * len(empty.calls))
        reasoning = ctx.metadata.get("reasoning_answer", {})
        print("  answer mode:", reasoning.get("mode"))
        print("  answerability:", (reasoning.get("metadata") or {}).get("answerability"))
        print("  ANSWER:", repr((answer or "")[:160]))


if __name__ == "__main__":
    main()
