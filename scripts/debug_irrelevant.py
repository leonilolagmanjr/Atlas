"""Debug the irrelevant-result case: show the evidence target and rejection reason."""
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

BAD = [{"title": "Weather today", "url": "https://example.test/weather", "snippet": "Sunny with a light breeze."}]


class _VS:
    def search(self, *a, **k):
        return []


class _Search(Tool):
    def __init__(self, results):
        self.metadata = ToolMetadata(name="web.search", description="s", category="web")
        self.results = results

    def execute(self, parameters):
        return ToolResult(success=True, status="completed", output={"provider": "t", "results": list(self.results)})


class _Fetch(Tool):
    def __init__(self):
        self.metadata = ToolMetadata(name="web.fetch", description="f", category="web")

    def execute(self, parameters):
        return ToolResult(
            success=True,
            status="completed",
            output={
                "url": parameters.get("url", ""),
                "title": "Weather today",
                "text": "Sunny with a light breeze. A pleasant afternoon is expected.",
            },
        )


def main() -> None:
    registry = ToolRegistry()
    register_read_only_tools(registry, root=COMPUTER_ROOT, ask=None)
    registry._tools["web.search"] = _Search(BAD)
    registry._tools["web.fetch"] = _Fetch()
    router = ToolRouter(registry=registry, permission_engine=PermissionEngine(mode=ExecutionMode.AUTONOMOUS))

    def ask(*, system_prompt="", user_prompt="", **kw):
        return "The Cleveland Cavaliers won the 2015 NBA Finals."

    brain = Brain(
        vector_store=_VS(), system_prompt="s", retrieval_template="{question}",
        planner=Planner(registry=router, ask=ask),
        executor=Executor(vector_store=_VS(), system_prompt="s", retrieval_template="{question}", tool_router=router),
        tool_router=router, llm_ask=ask,
    )
    answer = brain.process("who won the nba finals in 2015?")
    ctx = brain.last_context
    task = ctx.metadata.get("task_object")
    es = getattr(task, "evidence_state", None)
    ra = ctx.metadata.get("reasoning_answer", {}) or {}
    print("ANSWER:", repr((answer or "")[:160]))
    print("mode:", ra.get("mode"))
    print("evidence_state.target:", repr(getattr(es, "target", None)))
    print("last_rejection_reason:", repr(getattr(es, "last_rejection_reason", None)))
    print("reading subject:", (ctx.metadata.get("semantic_reading") or {}).get("reading", {}).get("subject"))
    md = ra.get("metadata") or {}
    print("evidence items:", [(i.get("source_identifier"), i.get("source_type")) for i in (md.get("evidence") or {}).get("items", [])])


if __name__ == "__main__":
    main()
