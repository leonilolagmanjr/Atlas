# Atlas System Flow

Companion to [ARCHITECTURE.md](ARCHITECTURE.md) and the root [README.md](../README.md)
(the authority). This file traces one request end-to-end and the decision points that
matter for intelligence and reliability.

## Request lifecycle

The authoritative intent/planning representation is the Task-IR `Task` produced by
`SemanticTaskInterpreter`. The live `classify_category` diagnostic consumes that `Task` directly
to tag `ExecutionContext.intent_category`; there is no derived `StructuredIntent` and it is never
used to plan or to make execution decisions.

```text
User message
  -> Conversation Runtime            memory/conversation_runtime.py
       deterministic turn routing: conversation | retrieval | research | task | computer | hybrid
       (a plain answer is answered directly; anything consequential is delegated)
  -> Context Manager                 memory/context_manager.py
       recent turns + summary + topic + recalled older turns + user memory + task state + attachments
  -> Brain.process                   brain.py
       1.  SemanticTaskInterpreter    -> Task IR
       1b. Intent Engine 2.0          -> goal / desired outcome / references / capability requirements
       1c. SemanticReasoning          -> evidence requirement + candidate capabilities
       2.  TaskValidator              -> capability/parameter/reference/risk validation
       3.  ReasoningEngine (answer)   OR   Executor (act)
  -> Executor -> ToolRouter -> PermissionEngine -> registered tool
       -> observation -> verifier -> bounded recovery
  -> response + citations + execution state
  -> Conversation Runtime persists the turn; offers durable facts to user memory
```

## Decision points

| Point | Question it answers | Authority |
| --- | --- | --- |
| Turn routing | Is this a plain answer or something consequential? | Conversation Runtime (deterministic, conservative) |
| Evidence requirement | Does the answer depend on current/verifiable facts? | SemanticReasoning + EvidencePolicy |
| Source selection | Which sources, in what order? | QueryRouter + SourceSelector |
| Evidence gate | Is what was retrieved enough to answer without fabricating? | EvidenceGate + EvidencePolicy |
| Capability check | Do the proposed tools actually exist? | IntentEngine.validate_capabilities + CapabilityRegistry |
| Validation | Are capability/params/references/risk valid? | TaskValidator |
| Permission | May this consequential action run? | PermissionEngine |
| Verification | Did the action actually take effect? | Verifier (verified / unverified / failed) |

## Execution outcome and recovery

Each executed step records an `Observation` and a `VerificationOutcome`. A tool
success marks the step `COMPLETED`; a `failed` verification (the effect is
provably absent, e.g. a file that is not on disk) fails the step so bounded
recovery can retry, while `unverified` (the effect could not be observed, e.g. a
control that could not be read back) is reported honestly and never treated as
success. Filesystem writes are confirmed by an independent on-disk check
(existence + read-back content); application launches confirm a PID; UI writes
confirm only when read back. Recovery is argument-bounded (never identical
arguments, plan-wide cap) and stops on permanent failures (missing app, denied
permission). An uncertain non-idempotent action (`ToolMetadata.retry_safe=False`,
e.g. a timed-out or unread write) is never repeated: the step stays failed and the
outcome is reported as unknown. Before repeating an uncertain
`applications.write_text`, the Executor reads the target control back: present →
the step is confirmed complete and not retried; absent → a bounded retry is safe;
unknown → the retry is refused. Answer generation appends a language-preservation
directive so the reply mirrors the user's language. Market-dependent
recommendations ("which laptop should I buy") are escalated to required evidence;
general advice stays local. A multi-part request is decomposed into information
requirements and each is researched, with uncovered parts disclosed. Web-research
answers get a
deterministic claim-support note when they contain proper-noun specifics absent
from the retrieved evidence. Each tool call is bounded by
`TOOL_TIMEOUT_SECONDS` (per-capability overrides); a timed-out synchronous tool
keeps running in the background and its result is discarded, so it is never
silently turned into a success or a duplicate. A capability still running in the
background is tracked: a concurrent second call is refused (`busy`, also
`uncertain`), and background workers are capped
(`MAX_BACKGROUND_TOOL_WORKERS`) so they cannot accumulate. Cancellation is
cooperative and marks the remaining steps `SKIPPED` with a truthful "cancelled"
response; it does not interrupt a tool already inside a blocking call.

## Temporal frame

The engine resolves temporal expressions **once** against a single authoritative clock
(`TemporalResolver`, injected `reference_time` for tests) and stores the result on the task
as `temporal_resolution`. Downstream stages — search query building, evidence freshness, and
the answer's freshness directive — read that stored resolution instead of re-reading the clock,
so a completed current-year event is never mislabeled as a future event.

## Evidence discipline

A successful search is **not** evidence. A web result is admitted only after the page is
fetched and passes task-aware content validation (`_admit_source`). The deterministic evidence
gate then decides answerability before any answer is generated; when it cannot answer, Atlas
surfaces a limitation or asks for clarification rather than fabricating.

## Simple vs complex paths

Simple, stable requests stay on the fast deterministic path and are not forced through every
reasoning stage. Context-dependent requests add reference resolution over the prior task and a
bounded slice of recent output. Complex/multi-step requests receive deeper interpretation,
planning, validation, and execution verification. The number of reasoning iterations, sources,
and tool calls is bounded by configuration, not unbounded agent loops.