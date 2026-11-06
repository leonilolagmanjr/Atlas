"""Verify the positive evidence path and the required negative cases end-to-end."""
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


class _Search(Tool):
    """web.search with a configurable result set."""

    def __init__(self, results):
        self.metadata = ToolMetadata(name="web.search", description="search", category="web")
        self.results = results
        self.calls = 0

    def execute(self, parameters):
        self.calls += 1
        return ToolResult(success=True, status="completed", output={"provider": "t", "results": list(self.results)})


def build(results, *, ask_answer):
    registry = ToolRegistry()
    register_read_only_tools(registry, root=COMPUTER_ROOT, ask=None)
    search = _Search(results)
    registry._tools["web.search"] = search
    router = ToolRouter(registry=registry, permission_engine=PermissionEngine(mode=ExecutionMode.AUTONOMOUS))

    def ask(*, system_prompt="", user_prompt="", **kw):
        return ask_answer(user_prompt or "")

    brain = Brain(
        vector_store=_VS(),
        system_prompt="s",
        retrieval_template="{question}",
        planner=Planner(registry=router, ask=ask),
        executor=Executor(vector_store=_VS(), system_prompt="s", retrieval_template="{question}", tool_router=router),
        tool_router=router,
        llm_ask=ask,
    )
    return brain, search


def main() -> None:
    # A search that returns the correct answer (Golden State).
    good = [
        {
            "title": "2015 NBA Finals - Wikipedia",
            "url": "https://en.wikipedia.org/wiki/2015_NBA_Finals",
            "snippet": "The Golden State Warriors defeated the Cleveland Cavaliers 4-2 to win the 2015 NBA Finals. Andre Iguodala was named Finals MVP.",
        }
    ]
    # A search that returns irrelevant results.
    bad = [
        {"title": "Weather today", "url": "https://example.test/weather", "snippet": "Sunny with a light breeze."}
    ]

    print("=== 1. EVIDENCE PRESENT (grounded answer) ===")
    brain, search = build(good, ask_answer=lambda p: "The Golden State Warriors won the 2015 NBA Finals, beating Cleveland 4-2. Source: https://en.wikipedia.org/wiki/2015_NBA_Finals")
    answer = brain.process("who won the nba finals in 2015?")
    ctx = brain.last_context
    print("  searched:", search.calls, "| mode:", ctx.metadata.get("reasoning_answer", {}).get("mode"))
    print("  answer:", repr((answer or "")[:200]))

    print()
    print("=== 2. IRRELEVANT RESULTS (must not verify) ===")
    brain, search = build(bad, ask_answer=lambda p: "The Cleveland Cavaliers won the 2015 NBA Finals.")
    answer = brain.process("who won the nba finals in 2015?")
    print("  searched:", search.calls)
    print("  answer:", repr((answer or "")[:200]))
    print("  cavaliers-claim present:", "Cleveland" in (answer or ""))

    print()
    print("=== 3. MODEL MEMORY MUST NOT FALL BACK ===")
    brain, search = build([], ask_answer=lambda p: "The Cleveland Cavaliers won the 2015 NBA Finals.")
    answer = brain.process("Why did the Roman Empire fall?")
    print("  searched:", search.calls)
    print("  answer:", repr((answer or "")[:200]))


if __name__ == "__main__":
    main()
