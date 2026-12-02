# Atlas Architecture

This document is a drill-down companion to the root [README.md](../README.md), which
remains the **authority** for architecture, configuration, and status. Where this file
and the README disagree, the README wins; fix the drift rather than forking the story.

## One execution path

Atlas has exactly one request path. The Conversation Runtime is an additive layer that
routes a message, then delegates anything consequential to the existing agent.

```text
CLI / FastAPI + React
  -> Conversation Runtime            memory/conversation_runtime.py
       -> conversation | retrieval | research | task | computer | hybrid
       -> Context Manager            memory/context_manager.py
  -> Brain                           brain.py
  -> SemanticTaskInterpreter         reasoning/task_interpreter.py -> Task IR
  -> Intent Engine 2.0               reasoning/intent_engine.py
  -> TaskValidator -> TaskPlanner    reasoning/task_validator.py, task_planner.py
  -> ReasoningEngine                 reasoning/reasoning_engine.py
       -> QueryRouter -> SourceSelector -> EvidenceManager -> AnswerGenerator/synthesis
       OR delegate Task.actions to the action pipeline
  -> Executor -> ToolRouter -> PermissionEngine -> registered tool
       -> observations / verifier / bounded recovery
  -> response, memory, task state, API snapshot
```

There is one capability registry and one permission gate. The Conversation Runtime never
plans, executes, or selects tools itself; for anything that is not a plain answer it
calls `Brain.process`.

## Component boundaries

| Layer | Owns | Must not |
| --- | --- | --- |
| Conversation Runtime | conversation state, deterministic turn routing, turn persistence, event/cancellation plumbing | plan, execute, or select tools |
| Context Manager | relevance-ranked, budgeted context assembly | grow the message window without bound |
| Brain | request lifecycle, interpretation/validation, reasoning integration, action delegation | talk to the persistence layer with SQL |
| SemanticTaskInterpreter | natural language -> Task IR | execute shell commands |
| Intent Engine 2.0 | goal/outcome/capability understanding, reference resolution | call the model or plan |
| TaskValidator / TaskPlanner | capability/parameter/reference validation, dependency ordering | mutate state |
| ReasoningEngine | source orchestration, evidence gating, answer/delegation decision | bypass the permission gate |
| Executor / ToolRouter / PermissionEngine | sequential execution, output publication, permission checks | invent capabilities |
| Persistence | repository contracts + SQLite implementations | be imported as `sqlite3` above the persistence layer |

## Data flow and ownership

One authoritative structured store (`atlas.db`); ChromaDB holds only rebuildable vector
indexes; the filesystem holds documents, artifacts, logs, models, and config. See the
README "Memory and persistence" section for the full ownership table. Core code depends
on repository **contracts** (`persistence/interfaces.py`), never on SQL.

## Evidence vs instructions

Retrieved web pages, OCR, and VLM output are **untrusted evidence**, never instructions.
They cannot bypass task validation, the capability catalog, or the permission system. The
VLM proposes targets; Atlas validates coordinates against the current observation and
routes every consequential action through the permission gate. See
[evidence_reliability_diagnosis.md](evidence_reliability_diagnosis.md).

## Known architectural debt

Verified by audit (see [CHANGELOG.md](CHANGELOG.md)):

- `reasoning/interpreter.py` `SemanticInterpreter` is dead at runtime (only `classify_category`
  is imported by `brain.py`); the class is exercised only by tests.
- `intent_classifier.IntentClassifier` and `Planner.plan_with_llm` have no runtime callers.
- `Planner._plan_legacy` is reachable only for the no-action informational path; most of its
  intent branches are unreachable because the Task path always passes `intent="UNKNOWN"`.
- Two evidence-sufficiency authorities run in one request (`EvidenceManager.sufficient_for`
  and the `EvidenceGate`/`EvidencePolicy` path in `reasoning_engine.py`).
- Import cycle `topic_extraction` <-> `semantic_resolution` (broken by a lazy import).
- `task_interpreter.py` keeps a private `_KNOWN_APPLICATIONS` set that duplicates the shared
  `semantic_resolution.application_names()` source.

These are documented, not silently changed; removal/merge requires coordinated test updates.