"""Probe the evidence-first policy: factual questions require evidence; exemptions do not."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import reasoning.task_interpreter as task_interpreter  # noqa: E402

task_interpreter.ENABLE_LLM_INTERPRETATION = False

from reasoning.intent_engine import IntentEngine  # noqa: E402
from reasoning.semantic_reasoning import SemanticReasoning  # noqa: E402
from reasoning.task_interpreter import SemanticTaskInterpreter  # noqa: E402
from tools.capabilities import CapabilityRegistry  # noqa: E402
from tools.registry import ToolRegistry  # noqa: E402
from computer.runtime import register_read_only_tools  # noqa: E402
from config import COMPUTER_ROOT  # noqa: E402

FACTUAL = [
    "who won the nba finals in 2015?",
    "Who won the NBA Finals in 2015?",
    "Why did the Roman Empire fall?",
    "who is the president of France?",
    "What is a linked list?",
    "When did World War II end?",
    "How many people live in Tokyo?",
    "What is the capital of Australia?",
]
EXEMPT = [
    "hi",
    "thanks",
    "write a poem about cars",
    "make it shorter",
    "list the files in the tests folder",
    "What is on my screen?",
    "open chrome",
]


def main() -> None:
    registry = ToolRegistry()
    register_read_only_tools(registry, root=COMPUTER_ROOT, ask=None)
    caps = CapabilityRegistry(registry)
    interpreter = SemanticTaskInterpreter(
        ask=None, capabilities=caps, capability_catalog=caps.render_catalog()
    )
    intent = IntentEngine(capabilities=caps)
    reasoning = SemanticReasoning(ask=None, capabilities=caps)

    print("--- FACTUAL (expect 'required' + a web capability) ---")
    for message in FACTUAL:
        task = intent.understand(interpreter.interpret(message))
        decision = reasoning.reason(message, task=task)
        print(f"  {decision.evidence.requirement:11s} caps={decision.capabilities.capabilities}  {message!r}")

    print("--- EXEMPT (expect NOT 'required') ---")
    for message in EXEMPT:
        task = intent.understand(interpreter.interpret(message))
        decision = reasoning.reason(message, task=task)
        print(f"  {decision.evidence.requirement:11s} caps={decision.capabilities.capabilities}  {message!r}")
        print(f"      reasons={decision.evidence.reasons}")
        print(f"      notes={decision.reading.notes}")


if __name__ == "__main__":
    main()
