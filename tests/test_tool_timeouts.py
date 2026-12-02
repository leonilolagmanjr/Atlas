"""Bounded tool execution and idempotency-safe recovery (Phase 7)."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from executor import Executor
from models import ExecutionContext, ExecutionPlan, ExecutionStep, TaskStatus
from reasoning.recovery import RecoveryManager
from tools import ExecutionMode, PermissionEngine, ToolRegistry, ToolRouter
from tools.base import PermissionLevel, RiskLevel, Tool, ToolMetadata, ToolResult


class _SleeperTool(Tool):
    def __init__(self, *, name: str, sleep: float, retry_safe: bool = True) -> None:
        self.metadata = ToolMetadata(
            name=f"{name}-{id(self)}",
            description=name,
            category="demo",
            permission_level=PermissionLevel.READ_ONLY,
            risk_level=RiskLevel.READ_ONLY,
            retry_safe=retry_safe,
        )
        self._sleep = sleep
        self.calls = 0

    def execute(self, parameters):
        self.calls += 1
        time.sleep(self._sleep)
        return ToolResult(success=True, status="completed", output={"ok": True})


def _router(tool: Tool) -> ToolRouter:
    registry = ToolRegistry()
    registry.register(tool)
    return ToolRouter(registry=registry, permission_engine=PermissionEngine(mode=ExecutionMode.AUTONOMOUS))


class ToolTimeoutTests(unittest.TestCase):
    def test_fast_tool_completes_within_limit(self):
        tool = _SleeperTool(name="demo.fastX", sleep=0.0)
        result = _router(tool).execute(tool.metadata.name, {})
        self.assertTrue(result.success)
        self.assertEqual(result.status, "completed")

    def test_slow_tool_reports_timeout(self):
        tool = _SleeperTool(name="demo.slowX", sleep=0.3)
        with patch("config.TOOL_TIMEOUT_SECONDS", 0.05):
            result = _router(tool).execute(tool.metadata.name, {})
        self.assertFalse(result.success)
        self.assertEqual(result.status, "timeout")
        self.assertTrue(result.metadata.get("timeout"))
        self.assertIn("timed out", result.error)

    def test_per_capability_override_applies(self):
        tool = _SleeperTool(name="demo.slowX", sleep=0.3)
        with patch("config.TOOL_TIMEOUT_SECONDS", 5.0), patch(
            "config.TOOL_TIMEOUT_OVERRIDES", {tool.metadata.name: 0.05}
        ):
            result = _router(tool).execute(tool.metadata.name, {})
        self.assertEqual(result.status, "timeout")

    def test_zero_timeout_disables_the_bound(self):
        tool = _SleeperTool(name="demo.slowX", sleep=0.1)
        with patch("config.TOOL_TIMEOUT_SECONDS", 0.0):
            result = _router(tool).execute(tool.metadata.name, {})
        self.assertTrue(result.success)
        self.assertEqual(tool.calls, 1)

    def test_timeout_carries_retry_safe_contract(self):
        tool = _SleeperTool(name="demo.writeX", sleep=0.3, retry_safe=False)
        with patch("config.TOOL_TIMEOUT_SECONDS", 0.05):
            result = _router(tool).execute(tool.metadata.name, {})
        self.assertEqual(result.status, "timeout")
        self.assertFalse(result.metadata.get("retry_safe", True))


class _RecordingRecovery:
    def __init__(self) -> None:
        self.calls = 0

    def attempt_recovery(self, context, step) -> bool:
        self.calls += 1
        return False


def _executor(router: ToolRouter, recovery=None) -> Executor:
    return Executor(
        vector_store=type("V", (), {"search": lambda *a, **k: []})(),
        system_prompt="s",
        retrieval_template="{context}{question}",
        tool_router=router,
        recovery=recovery,
    )


def _plan(tool_name: str, parameters: dict) -> ExecutionPlan:
    return ExecutionPlan(
        user_question="run",
        steps=[
            ExecutionStep(
                id="s1",
                name="run",
                action="invoke_tool",
                description="run",
                metadata={"tool": tool_name, "parameters": parameters},
            )
        ],
    )


class ExecutorTimeoutTests(unittest.TestCase):
    def test_timeout_propagates_and_fails_the_step(self):
        tool = _SleeperTool(name="demo.slowX", sleep=0.3)
        with patch("config.TOOL_TIMEOUT_SECONDS", 0.05):
            context = _executor(_router(tool)).execute(_plan(tool.metadata.name, {}), ExecutionContext(user_input="run"))
        self.assertEqual(context.status, TaskStatus.FAILED)
        self.assertEqual(context.execution_plan.steps[0].status.value, "FAILED")
        self.assertTrue(context.execution_plan.steps[0].metadata.get("uncertain"))
        self.assertTrue(any("timed out" in error for error in context.errors))

    def test_timeout_then_cancellation_skips_recovery(self):
        tool = _SleeperTool(name="demo.slowX", sleep=0.3)
        recovery = _RecordingRecovery()
        with patch("config.TOOL_TIMEOUT_SECONDS", 0.05):
            context = _executor(_router(tool), recovery).execute(
                _plan(tool.metadata.name, {}), ExecutionContext(user_input="run"), cancel=lambda: True
            )
        self.assertEqual(context.status, TaskStatus.CANCELLED)
        self.assertEqual(recovery.calls, 0)

    def test_non_idempotent_timeout_is_not_retried(self):
        tool = _SleeperTool(name="demo.writeX", sleep=0.3, retry_safe=False)
        recovery = RecoveryManager(
            ask=lambda **_: '{"recoverable": true, "corrected_arguments": {"text": "again"}}'
        )
        with patch("config.TOOL_TIMEOUT_SECONDS", 0.05):
            context = _executor(_router(tool), recovery).execute(
                _plan(tool.metadata.name, {}), ExecutionContext(user_input="run")
            )
        self.assertEqual(context.status, TaskStatus.FAILED)
        # The uncertain, non-idempotent action was not blindly repeated.
        self.assertEqual(tool.calls, 1)
        self.assertEqual(context.execution_plan.steps[0].metadata.get("recovery_attempts", 0), 0)


class _GatedTool(Tool):
    """A tool that blocks until released, to simulate a still-running worker."""

    def __init__(self, *, name: str, release: "threading.Event") -> None:
        self.metadata = ToolMetadata(
            name=f"{name}-{id(self)}",
            description=name,
            category="demo",
            permission_level=PermissionLevel.READ_ONLY,
            risk_level=RiskLevel.READ_ONLY,
        )
        self._release = release
        self.calls = 0

    def execute(self, parameters):
        self.calls += 1
        self._release.wait(5.0)
        return ToolResult(success=True, status="completed", output={"ok": True})


class BackgroundWorkerTests(unittest.TestCase):
    def test_second_call_while_running_is_refused(self):
        import threading

        release = threading.Event()
        tool = _GatedTool(name="demo.gated", release=release)
        router = _router(tool)
        try:
            with patch("config.TOOL_TIMEOUT_SECONDS", 0.05):
                first = router.execute(tool.metadata.name, {})
                second = router.execute(tool.metadata.name, {})
            self.assertEqual(first.status, "timeout")
            self.assertEqual(second.status, "busy")
            self.assertTrue(second.metadata.get("busy"))
            # The still-running worker was not started a second time.
            self.assertEqual(tool.calls, 1)
        finally:
            release.set()

    def test_background_worker_cap_refuses_new_capability(self):
        import threading

        release = threading.Event()
        first = _GatedTool(name="demo.cap.a", release=release)
        second = _GatedTool(name="demo.cap.b", release=release)
        try:
            with patch("config.TOOL_TIMEOUT_SECONDS", 0.05), patch(
                "config.MAX_BACKGROUND_TOOL_WORKERS", 1
            ):
                router_a = _router(first)
                router_b = _router(second)
                self.assertEqual(router_a.execute(first.metadata.name, {}).status, "timeout")
                capped = router_b.execute(second.metadata.name, {})
            self.assertEqual(capped.status, "busy")
            self.assertEqual(second.calls, 0)
        finally:
            release.set()


class RecoverySafetyTests(unittest.TestCase):
    def _step(self, *, uncertain: bool, retry_safe: bool) -> ExecutionStep:
        return ExecutionStep(
            id="s1",
            name="write",
            action="invoke_tool",
            description="write",
            metadata={
                "tool": "applications.write_text",
                "parameters": {"application": "Notepad", "text": "hi"},
                "uncertain": uncertain,
                "retry_safe": retry_safe,
                "error": "applications.write_text timed out after 30s",
            },
        )

    def _context(self, category: str = "timeout") -> ExecutionContext:
        context = ExecutionContext(user_input="write")
        context.metadata["failure_classification"] = {
            "category": category,
            "recoverable": True,
            "message": category,
        }
        return context

    def test_uncertain_non_idempotent_write_is_not_retried(self):
        step = self._step(uncertain=True, retry_safe=False)
        recovered = RecoveryManager(ask=lambda **_: '{"recoverable": true, "corrected_arguments": {"delivery": "paste"}}').attempt_recovery(
            self._context(), step
        )
        self.assertFalse(recovered)
        # No retry was consumed and the arguments were left untouched.
        self.assertEqual(step.metadata.get("recovery_attempts", 0), 0)
        self.assertNotIn("delivery", step.metadata["parameters"])

    def test_retry_safe_operation_still_recovers(self):
        step = self._step(uncertain=True, retry_safe=True)
        recovered = RecoveryManager(ask=lambda **_: '{"recoverable": true, "corrected_arguments": {"delivery": "paste"}}').attempt_recovery(
            self._context(), step
        )
        self.assertTrue(recovered)
        self.assertEqual(step.metadata["parameters"]["delivery"], "paste")

    def test_confirmed_failure_is_not_treated_as_uncertain(self):
        # A confirmed-absent effect (no uncertain flag) may still recover.
        step = self._step(uncertain=False, retry_safe=False)
        recovered = RecoveryManager(ask=None).attempt_recovery(
            self._context(category="ui_verification_failed"), step
        )
        # Deterministic delivery fallback applies without the model.
        self.assertTrue(recovered)
        self.assertEqual(step.metadata["parameters"]["delivery"], "paste")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()

