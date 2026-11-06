"""Global test configuration and safety fixtures for Atlas test suite.

This module provides:
- Automatic isolation of GUI application launches (Notepad, etc.) during tests
- Shared test utilities and fixtures
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any
from unittest.mock import patch

import pytest


# List of executables that should never be launched during tests
# These are GUI applications that would open windows unexpectedly
_FORBIDDEN_EXECUTABLES = frozenset({
    "notepad.exe",
    "notepad",
    "calc.exe",
    "calculator",
    "mspaint.exe",
    "paint",
    "write.exe",
    "wordpad.exe",
    "wordpad",
})


class _ForbiddenLaunchDetector:
    """Context manager that wraps subprocess.Popen to detect forbidden launches."""

    def __init__(self) -> None:
        self._original_popen = subprocess.Popen
        self._launches: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        self._raised_guard_error = False

    def __enter__(self) -> "_ForbiddenLaunchDetector":
        def guarded_popen(*args: Any, **kwargs: Any) -> subprocess.Popen:
            # args[0] is the command list or string
            if args and isinstance(args[0], (list, tuple)) and args[0]:
                executable = str(args[0][0]).lower()
                if any(forbidden in executable for forbidden in _FORBIDDEN_EXECUTABLES):
                    # Record the forbidden launch attempt
                    self._launches.append((args, kwargs))
                    self._raised_guard_error = True
                    # Raise a clear error instead of launching
                    raise RuntimeError(
                        f"TEST VIOLATION: Attempted to launch forbidden GUI application: {executable}\n"
                        f"  Command: {args[0]}\n"
                        f"  Tests must mock application launches using RecordingTool or ConfirmingTool.\n"
                        f"  See tests/conftest.py for the safety fixture."
                    )
            return self._original_popen(*args, **kwargs)

        subprocess.Popen = guarded_popen  # type: ignore[assignment]
        return self

    def __exit__(self, exc_type: type | None, exc_val: BaseException | None, exc_tb: Any) -> bool:
        subprocess.Popen = self._original_popen  # type: ignore[assignment]
        # Only complain about undetected launches if we didn't already raise our guard error.
        # If the test framework caught our RuntimeError (e.g., via pytest.raises),
        # exc_type will be None here because the framework swallowed it.
        if self._launches and not self._raised_guard_error:
            raise AssertionError(
                f"TEST VIOLATION: {len(self._launches)} forbidden GUI application launch(s) detected "
                f"but not blocked. This indicates the safety patch was bypassed."
            )
        return False


@pytest.fixture(autouse=True, scope="function")
def forbid_gui_launches() -> None:
    """Automatically prevent tests from launching GUI applications like Notepad.

    This fixture wraps subprocess.Popen to block forbidden executables.
    Tests that need to test application launching should use RecordingTool
    or ConfirmingTool doubles instead of real tools.
    """
    with _ForbiddenLaunchDetector():
        yield


# Also provide a session-scoped version for the whole test session
# This is a safety net in case a test runs outside the function fixture
@pytest.fixture(scope="session", autouse=True)
def _global_gui_guard() -> None:
    """Session-level guard to catch any test that bypasses the function fixture."""
    with _ForbiddenLaunchDetector():
        yield