"""Read-back-before-retry guard for uncertain, non-idempotent writes (Phase 9)."""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from executor import Executor
from models import ExecutionContext, ExecutionPlan, ExecutionStep, TaskStatus
from reasoning.recovery import RecoveryManager
from tools import ExecutionMode, PermissionEngine, ToolRegistry, ToolRouter
from tools.base import PermissionLevel, RiskLevel, Tool, ToolMetadata, ToolResult


class _WriteTool(Tool):
    def __init__(self) -> None:
        self.metadata = ToolMetadata(
            name="applications.write_text",
            description="write",
            category="demo",
            permission_level=PermissionLevel.MEDIUM_RISK,
            risk_level=RiskLevel.MEDIUM,
            retry_safe=False,
        )
        self.calls = 0

    def execute(self, parameters):
        self.calls += 1
        import time

        time.sleep(0.3)
        return ToolResult(success=True, status="completed", output={"characters": 5})


class _Observer:
    def __init__(self, text=None, *, raises: bool = False) -> None:
        self._text = text
        self._raises = raises

    def observe_application(self, application, wait_seconds: float = 0.0):
        if self._raises:
            raise RuntimeError("no window")
        return {"status": "observed", "text": self._text}


def _executor(tool, observer, recovery) -> Executor:
    registry = ToolRegistry()
    registry.register(tool)
    router = ToolRouter(
        registry=registry, permission_engine=PermissionEngine(mode=ExecutionMode.AUTONOMOUS)
    )
    return Executor(
        vector_store=type("V", (), {"search": lambda *a, **k: []})(),
        system_prompt="s",
        retrieval_template="{context}{question}",
        tool_router=router,
        recovery=recovery,
        observer=observer,
    )


def _plan() -> ExecutionPlan:
    return ExecutionPlan(
        user_question="write",
        steps=[
            ExecutionStep(
                id="s1",
                name="write",
                action="invoke_tool",
                description="write",
                metadata={
                    "tool": "applications.write_text",
                    "parameters": {"application": "Notepad", "text": "hello world"},
                },
            )
        ],
    )


def _recovery() -> RecoveryManager:
    return RecoveryManager(
        ask=lambda **_: '{"recoverable": true, "corrected_arguments": {"delivery": "paste"}}'
    )


class WriteTextReadBackTests(unittest.TestCase):
    def test_present_readback_marks_success_without_retry(self):
        tool = _WriteTool()
        with patch("config.TOOL_TIMEOUT_SECONDS", 0.05):
            context = _executor(tool, _Observer(text="say hello world now"), _recovery()).execute(
                _plan(), ExecutionContext(user_input="write")
            )
        step = context.execution_plan.steps[0]
        self.assertEqual(step.status.value, "COMPLETED")
        self.assertTrue(step.metadata.get("verified_by_readback"))
        self.assertNotIn("recovery_attempts", step.metadata)

    def test_absent_readback_allows_safe_retry(self):
        tool = _WriteTool()
        with patch("config.TOOL_TIMEOUT_SECONDS", 0.05):
            context = _executor(tool, _Observer(text="unrelated"), _recovery()).execute(
                _plan(), ExecutionContext(user_input="write")
            )
        step = context.execution_plan.steps[0]
        self.assertEqual(step.metadata.get("recovery_attempts"), 1)
        self.assertEqual(step.metadata["parameters"].get("delivery"), "paste")

    def test_unknown_readback_refuses_retry(self):
        tool = _WriteTool()
        with patch("config.TOOL_TIMEOUT_SECONDS", 0.05):
            context = _executor(tool, None, _recovery()).execute(
                _plan(), ExecutionContext(user_input="write")
            )
        step = context.execution_plan.steps[0]
        self.assertNotIn("recovery_attempts", step.metadata)
        self.assertEqual(context.status, TaskStatus.FAILED)

    def test_readback_error_refuses_retry(self):
        tool = _WriteTool()
        with patch("config.TOOL_TIMEOUT_SECONDS", 0.05):
            context = _executor(tool, _Observer(raises=True), _recovery()).execute(
                _plan(), ExecutionContext(user_input="write")
            )
        step = context.execution_plan.steps[0]
        self.assertNotIn("recovery_attempts", step.metadata)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
