"""Permission-aware dispatch for registered tools."""

from __future__ import annotations

import logging
import threading
from typing import Any

import config
from tools.base import ToolResult
from tools.permissions import PermissionEngine
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

#: Tracks capabilities whose timed-out call may still be running in the background.
#: The value is an Event the worker sets when it finishes. A second call to the same
#: capability while the first is still running is refused rather than run concurrently,
#: and the total number of in-flight background workers is capped.
_background_lock = threading.Lock()
_background: dict[str, threading.Event] = {}


def _max_background_workers() -> int:
    try:
        return max(1, int(getattr(config, "MAX_BACKGROUND_TOOL_WORKERS", 8)))
    except (TypeError, ValueError):
        return 8


def tool_timeout(name: str) -> float:
    """Return the bounded execution timeout for ``name`` (0 disables the bound)."""

    overrides = getattr(config, "TOOL_TIMEOUT_OVERRIDES", None) or {}
    if name in overrides:
        try:
            return max(0.0, float(overrides[name]))
        except (TypeError, ValueError):
            return 0.0
    try:
        return max(0.0, float(getattr(config, "TOOL_TIMEOUT_SECONDS", 0.0) or 0.0))
    except (TypeError, ValueError):
        return 0.0


class ToolRouter:
    """Validate, authorize, and dispatch tool calls."""

    def __init__(self, *, registry: ToolRegistry, permission_engine: PermissionEngine) -> None:
        self._registry = registry
        self._permission_engine = permission_engine

    def execute(self, name: str, parameters: dict[str, Any], *, approved: bool = False) -> ToolResult:
        try:
            tool = self._registry.get(name)
        except KeyError as exc:
            return ToolResult.failure(str(exc))

        try:
            tool.validate(parameters)
        except (TypeError, ValueError) as exc:
            return ToolResult.failure(str(exc))

        decision = self._permission_engine.evaluate(tool.metadata)
        if decision.requires_confirmation and not approved:
            return ToolResult(
                success=False,
                status="confirmation_required",
                error=decision.reason,
                metadata={
                    "tool": name,
                    "risk_level": decision.risk_level.value,
                    "requires_confirmation": True,
                },
            )
        if not decision.allowed and not (approved and decision.requires_confirmation):
            return ToolResult(
                success=False,
                status="denied",
                error=decision.reason,
                metadata={"tool": name, "risk_level": decision.risk_level.value},
            )

        timeout = tool_timeout(name)
        if timeout > 0:
            return self._execute_bounded(tool, parameters, timeout)
        return tool.execute(parameters)

    def _busy(self, tool: Any, reason: str) -> ToolResult:
        return ToolResult(
            success=False,
            status="busy",
            error=reason,
            recoverable=False,
            metadata={
                "tool": tool.metadata.name,
                "busy": True,
                "retry_safe": tool.metadata.retry_safe,
            },
        )

    def _execute_bounded(self, tool: Any, parameters: dict[str, Any], timeout: float) -> ToolResult:
        """Run ``tool.execute`` with a bounded wait.

        The tool call is synchronous, so a timeout cannot forcibly stop it: the
        worker thread keeps running to completion in the background and its result
        is discarded. To keep that safe:

        * a second call to the same capability while the first is still running is
          refused (``busy``), so two invocations never overlap and conflict;
        * the number of in-flight background workers is capped, so repeated
          timeouts cannot accumulate threads without bound.

        The caller receives a distinguishable ``timeout``/``busy`` result and must
        not assume the operation was cancelled.
        """

        name = tool.metadata.name
        with _background_lock:
            running = _background.get(name)
            if running is not None and not running.is_set():
                return self._busy(tool, f"{name} is still running from a previous invocation")
            in_flight = sum(1 for event in _background.values() if not event.is_set())
            if in_flight >= _max_background_workers():
                return self._busy(
                    tool, f"too many background tool calls are still running; {name} was not started"
                )
            done = threading.Event()
            _background[name] = done

        box: dict[str, Any] = {}

        def run() -> None:
            try:
                box["result"] = tool.execute(parameters)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread
                box["error"] = exc
            finally:
                done.set()
                with _background_lock:
                    if _background.get(name) is done:
                        _background.pop(name, None)

        worker = threading.Thread(
            target=run, name=f"tool-{name}", daemon=True
        )
        worker.start()
        worker.join(timeout)
        if worker.is_alive():
            logger.warning(
                "Tool %s exceeded its %.3fs timeout; it keeps running in the background",
                name,
                timeout,
            )
            return ToolResult(
                success=False,
                status="timeout",
                error=f"{name} timed out after {timeout:g}s",
                recoverable=False,
                metadata={
                    "tool": name,
                    "timeout": True,
                    "retry_safe": tool.metadata.retry_safe,
                },
            )
        if "error" in box:
            raise box["error"]
        return box["result"]