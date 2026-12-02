"""Coarse execution-category classification for a Task.

The authoritative natural-language -> Task interpretation lives in
:mod:`reasoning.task_interpreter` (``SemanticTaskInterpreter``). This module keeps
only :func:`classify_category`, the live helper ``brain.py`` uses to tag a request
with a coarse execution category for diagnostics.
"""

from __future__ import annotations

import re

from models_task import Task

# Execution categories are intentionally coarse and extensible.
CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "WEB_SEARCH": ("search", "find", "google", "web", "online", "videos"),
    "APPLICATION_CONTROL": ("notepad", "calculator", "chrome", "vscode", "open", "launch", "write", "type"),
    "CREATIVE_GENERATION": ("poem", "story", "essay", "song", "joke", "write", "compose", "generate"),
    "FILE_OPERATION": ("file", "folder", "directory", "save", "read", "delete", "rename"),
    "KNOWLEDGE_QUERY": ("what", "who", "when", "where", "why", "how", "explain", "define"),
    "SYSTEM_OPERATION": ("ram", "cpu", "process", "service", "memory usage", "network"),
}

_YOUTUBE_RE = re.compile(r"\byoutube\b", re.IGNORECASE)
_WEB_TARGETS = {"youtube", "google", "the web", "the internet"}


def classify_category(task: Task, text: str) -> str:
    """Map a Task onto a coarse execution category (diagnostic only)."""

    lowered = text.casefold()
    entities = task.entities or {}
    goal = task.goal
    if goal == "search_web" or entities.get("site") in _WEB_TARGETS or _YOUTUBE_RE.search(lowered):
        return "WEB_SEARCH"
    if goal == "open_application":
        return "APPLICATION_CONTROL"
    if goal in {"create_content", "generate_content"}:
        if entities.get("application") or entities.get("destination"):
            return "APPLICATION_CONTROL"
        return "CREATIVE_GENERATION"
    scores = {
        category: sum(1 for keyword in keywords if keyword in lowered)
        for category, keywords in CATEGORY_KEYWORDS.items()
    }
    best = max(scores, key=lambda name: scores[name])
    return best if scores[best] > 0 else "KNOWLEDGE_QUERY"