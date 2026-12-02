"""Atlas request planner.

The planner turns a coarse intent into the *smallest valid* :class:`ExecutionPlan`.
It is deterministic: it selects only from the capability catalog and never emits
commands. The authoritative Task-IR planning path is
:mod:`reasoning.task_planner` (``TaskPlanner``); this planner is the informational
fallback.
"""

from __future__ import annotations

import logging
import re
from typing import Callable

from models import ExecutionPlan, ExecutionStep, PlannerDecision
from tools.powershell_planner import PowerShellTaskPlanner

logger = logging.getLogger(__name__)

EXECUTABLE_RE = re.compile(r"(?:[A-Za-z]:[\\/][^\n]*?\.exe|[^\s]+\.exe)", re.IGNORECASE)


class Planner:
    """Create execution plans from structured intents."""

    def __init__(
        self,
        *,
        registry: object | None = None,
        ask: Callable[..., str] | None = None,
    ) -> None:
        self._registry = registry
        self._ask = ask

    def create_plan(
        self,
        user_question: str,
        *,
        intent: str | None = None,
        experience_context: str = "",
    ) -> PlannerDecision:
        """Create an execution plan for a coarse intent.

        ``experience_context`` is optional supporting context from comparable
        past tasks; it is forwarded to the model-assisted path and is never
        allowed to override the current request.
        """

        self._experience_context = experience_context or ""
        return self._plan_legacy(user_question, intent or "UNKNOWN")

    #: Experience context for the current plan request. Kept on the instance
    #: because the legacy planner returns synchronously and its helpers do not
    #: take extra arguments; it is cleared on every ``create_plan`` call.
    _experience_context: str = ""

    # -- legacy deterministic planning (kept for compatibility) ------------------

    def _plan_legacy(self, user_question: str, intent: str) -> PlannerDecision:
        if intent == "COMPUTER":
            powershell_plan = PowerShellTaskPlanner().create(user_question)
            if powershell_plan is not None:
                steps = [
                    ExecutionStep(
                        id="discover_powershell_tool",
                        name="Discover PowerShell Tool",
                        action="invoke_tool",
                        description="Select a documented PowerShell capability for the requested inspection.",
                        metadata={
                            "tool": "powershell.execute",
                            "parameters": {"command": powershell_plan.command},
                            "capability": powershell_plan.capability,
                            "candidates": [candidate.tool for candidate in powershell_plan.candidates],
                        },
                    )
                ]
                plan = ExecutionPlan(user_question=user_question, steps=steps)
                return PlannerDecision(
                    plan=plan,
                    strategy="knowledge_backed_powershell_selection",
                    confidence=0.9,
                    metadata={"step_count": len(steps), "intent": intent},
                )

        if intent == "WEB_SEARCH":
            query = user_question
            if re.search(r"\b(latest|newest|recent)\s+video\b", user_question, re.IGNORECASE):
                query = user_question
            plan = ExecutionPlan(
                user_question=user_question,
                steps=[
                    ExecutionStep(
                        id="search_public_web",
                        name="Search Public Web",
                        action="invoke_tool",
                        description="Search current public web sources and return attributed links.",
                        metadata={
                            "tool": "web.search",
                            "parameters": {"query": query, "max_results": 8},
                            "capability": "current web research",
                        },
                    )
                ],
            )
            return PlannerDecision(
                plan=plan,
                strategy="read_only_web_search",
                confidence=0.86,
                metadata={"step_count": 1, "intent": intent},
            )

        # Plan templates are deterministic rule outputs.
        if intent == "APPLICATION":
            executable_match = EXECUTABLE_RE.search(user_question)
            executable = executable_match.group(0).strip('"\'') if executable_match else ""
            if not executable:
                application = _named_application(user_question)
                steps = [
                    ExecutionStep(
                        id="launch_named_application",
                        name="Launch Named Application",
                        action="invoke_tool",
                        description="Resolve the requested application to a trusted executable and launch it after approval.",
                        metadata={
                            "tool": "applications.launch_named",
                            "parameters": {"application": application},
                        },
                    )
                ]
                strategy = "deterministic_named_application_launch"
            else:
                steps = [
                    ExecutionStep(
                        id="launch_application",
                        name="Launch Application",
                        action="invoke_tool",
                        description="Launch the explicitly selected executable after permission approval.",
                        metadata={
                            "tool": "applications.launch",
                            "parameters": {"executable": executable},
                        },
                    )
                ]
                strategy = "deterministic_application_launch"

        elif intent == "WRITE_APPLICATION":
            application = _extract_write_application(user_question)
            text = _extract_requested_text(user_question)
            steps = [
                ExecutionStep(
                    id="write_application_text",
                    name="Write Text In Application",
                    action="invoke_tool",
                    description="Open the requested application and enter the planned text after approval.",
                    metadata={
                        "tool": "applications.write_text",
                        "parameters": {"application": application, "text": text},
                        "capability": "application text entry",
                    },
                )
            ]
            strategy = "deterministic_application_text_entry"

        elif intent == "COMPARE":
            steps = [
                ExecutionStep(
                    id="retrieve_compare_left",
                    name="Retrieve Compare (Left)",
                    action="retrieve_knowledge",
                    description="Retrieve supporting knowledge for the first part of a comparison.",
                    metadata={"compare_side": "left"},
                ),
                ExecutionStep(
                    id="retrieve_compare_right",
                    name="Retrieve Compare (Right)",
                    action="retrieve_knowledge",
                    description="Retrieve supporting knowledge for the second part of a comparison.",
                    metadata={"compare_side": "right"},
                ),
                ExecutionStep(
                    id="merge_evidence",
                    name="Merge Evidence",
                    action="merge_evidence",
                    description="Merge evidence from both retrievals into a unified context.",
                ),
                ExecutionStep(
                    id="generate_response",
                    name="Generate Response",
                    action="generate_response",
                    description="Generate a comparison answer from retrieved evidence.",
                ),
            ]
            strategy = "deterministic_compare"

        elif intent == "COUNT":
            steps = [
                ExecutionStep(
                    id="retrieve_count",
                    name="Retrieve Relevant Section",
                    action="retrieve_knowledge",
                    description="Retrieve relevant knowledge to count entities mentioned in documents.",
                    metadata={"retrieval_strategy": "expand_section_like"},
                ),
                ExecutionStep(
                    id="generate_response",
                    name="Generate Response",
                    action="generate_response",
                    description="Generate a count answer from retrieved evidence.",
                ),
            ]
            strategy = "deterministic_count"

        elif intent == "SUMMARIZE":
            steps = [
                ExecutionStep(
                    id="retrieve_summary",
                    name="Retrieve Chapter",
                    action="retrieve_knowledge",
                    description="Retrieve complete context for summarization.",
                    metadata={"retrieval_strategy": "collect_complete_context"},
                ),
                ExecutionStep(
                    id="generate_response",
                    name="Generate Response",
                    action="generate_response",
                    description="Generate a summary from retrieved evidence.",
                ),
            ]
            strategy = "deterministic_summarize"

        elif intent in {"LIST", "FACT", "PERSON", "EXPLAIN", "DEFINITION", "DATE", "LOCATION", "PROCEDURE"}:
            steps = [
                ExecutionStep(
                    id="retrieve_knowledge",
                    name="Retrieve Knowledge",
                    action="retrieve_knowledge",
                    description="Retrieve supporting knowledge from the local knowledge base.",
                    metadata={"retrieval_strategy": intent.lower()},
                ),
                ExecutionStep(
                    id="generate_response",
                    name="Generate Response",
                    action="generate_response",
                    description="Generate an answer from retrieved evidence.",
                ),
            ]
            strategy = f"deterministic_{intent.lower()}"

        else:
            steps = [
                ExecutionStep(
                    id="retrieve_knowledge",
                    name="Retrieve Knowledge",
                    action="retrieve_knowledge",
                    description="Retrieve supporting knowledge from the local knowledge base.",
                ),
                ExecutionStep(
                    id="generate_response",
                    name="Generate Response",
                    action="generate_response",
                    description="Generate an answer from retrieved evidence.",
                ),
            ]
            strategy = "deterministic_unknown"

        plan = ExecutionPlan(user_question=user_question, steps=steps)
        decision = PlannerDecision(
            plan=plan,
            strategy=strategy,
            metadata={"step_count": len(steps), "intent": intent},
        )

        logger.info(
            "Planner created plan: plan_id=%s steps=%d strategy=%s",
            plan.plan_id,
            len(plan.steps),
            decision.strategy,
        )
        return decision


def _named_application(request: str) -> str:
    match = re.search(r"\b(?:open|launch|start)\s+(.+)$", request, re.IGNORECASE)
    return match.group(1).strip().strip('"\'') if match else ""


def _extract_write_application(request: str) -> str:
    match = re.search(r"\b(?:in|into)\s+([A-Za-z0-9 ._-]+?)(?:\s+(?:app|application))?(?:\s*$|\s+with\s+|\s*:\s*)", request, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return "Notepad"


def _extract_requested_text(request: str) -> str:
    quoted = re.search(r"[\"'](.+?)[\"']", request, re.DOTALL)
    if quoted:
        return quoted.group(1)
    return request.strip()
