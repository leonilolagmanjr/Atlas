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

## Execution reliability and verification

The Executor runs steps sequentially and records, per step, a real `Observation`
and a `VerificationOutcome` (`verified` / `unverified` / `failed`). A step is
`COMPLETED` only when the tool succeeded; a `failed` verification fails the step
(so bounded recovery may retry) while an `unverified` outcome is surfaced
honestly and never upgraded to success. Filesystem effects are confirmed by an
independent on-disk check (existence + read-back content match); application/UI
effects are `verified` only when the tool reads the effect back, otherwise
`unverified`. Each tool call is bounded by `TOOL_TIMEOUT_SECONDS`
(per-capability overrides in `TOOL_TIMEOUT_OVERRIDES`); a timed-out synchronous
tool keeps running in the background (it is not forcibly stopped) and its result
is discarded, so the step is `uncertain`, never `COMPLETED`. Recovery refuses to
repeat an action that is both `uncertain` and not `retry_safe` (a `ToolMetadata`
contract), so a write that may have landed is not duplicated. A capability whose
timed-out call is still running is tracked: a second call to it is refused
(`busy`) rather than overlapping, and background workers are capped by
`MAX_BACKGROUND_TOOL_WORKERS` so repeated timeouts cannot accumulate threads.
Cancellation is cooperative (checked before each step and each recovery attempt)
and does not interrupt a tool already inside a blocking call. See
[SYSTEM_FLOW.md](SYSTEM_FLOW.md) and [FEATURES.md](FEATURES.md) limitations.

## Evidence quality

Web-research answers pass a deterministic claim-support check
(`reasoning/claim_verification.py`): proper-noun claims in the answer that do not
appear in the retrieved evidence trigger a qualification note. This is not a second
model call and does not prove every claim; it targets fabricated specifics. Search
relevance is gated by `ReasoningEngine._admit_source`: the request's target term
must appear, content validation must pass, and `reasoning/relevance.py` scores the
page on distinct signals (subject, requested-information, evidence usefulness,
sufficiency) — semantic when a local sentence-embedding embedder is supplied
(`Brain` passes `lazy_embed`), lexical otherwise. Off-topic or subject-mismatched
pages are rejected with a reason recorded in `task.context`. The same relevance
gate is applied in the iterative (`web.research`) path. Before synthesis,
`EvidenceManager.render_for_prompt` keeps the richest item per source (the fetched
page over its snippet) and collapses near-duplicate syndicated copies, so the
answer generator receives organized evidence rather than a raw dump. Claim
verification (`reasoning/claim_verification.py`) extracts ordinary, compound,
negated, relation/role/result and numeric/date claims, matches each against
source-tagged passages (an entity mention is not proof), and classifies it as
supported / partially supported / contradicted / unsupported / insufficient_evidence.
`_finish` corrects contradicted numeric/date values from the supporting source,
re-verifies the corrected answer once (no model regeneration loop), records
claim-level citations, and adds a calibrated qualification note for what remains
unresolved.
`SemanticReasoning` escalates a market-dependent recommendation ("which laptop
should I buy") to required evidence, while general advice stays local. A multi-part
request is decomposed (`reasoning/requirements.py`) into information requirements;
`_gather_web` researches each and records `requirement_coverage` (each requirement
must be covered by evidence that also mentions the subject), and `_finish`
discloses any part it could not support.

## Known architectural debt

Verified by audit (see [CHANGELOG.md](CHANGELOG.md)):

- `reasoning/interpreter.py` `SemanticInterpreter` was removed on 2026-12-02; only the live
  `classify_category` remains, and it now consumes the Task-IR `Task` directly. `StructuredIntent`
  and `brain._structured_view` were removed entirely — the Task-IR `Task` is the sole intent and
  planning representation; `ExecutionContext.intent_category` is a plain diagnostic string.
- `intent_classifier.IntentClassifier`, `Planner.plan_with_llm`, and
  `Planner.create_plan(structured=...)` were removed on 2026-12-02 (test-only, no runtime
  callers); their tests were migrated to the Task-IR path.
- `Planner._plan_legacy` is reachable only for the no-action informational path; most of its
  intent branches are unreachable because the Task path always passes `intent="UNKNOWN"`.
- Two evidence-sufficiency authorities run in one request (`EvidenceManager.sufficient_for`
  and the `EvidenceGate`/`EvidencePolicy` path in `reasoning_engine.py`).
- Import cycle `topic_extraction` <-> `semantic_resolution` (broken by a lazy import).
- `task_interpreter.py` keeps a private `_KNOWN_APPLICATIONS` set that duplicates the shared
  `semantic_resolution.application_names()` source.

These are documented, not silently changed; removal/merge requires coordinated test updates.