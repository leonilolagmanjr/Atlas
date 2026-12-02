# Atlas Feature Inventory

Companion to the root [README.md](../README.md) "Current capabilities" section (the authority).
Classifications used here:

- **Implemented and verified** — code exists and is covered by passing automated tests.
- **Implemented but partially verified** — code exists; coverage relies partly on fakes/mocks or
  manual smoke checks, not live end-to-end proof.
- **Partially implemented** — a working subset exists; documented gaps remain.
- **Planned** — roadmap only; not implemented.
- **Deprecated / Removed** — no longer part of the product.

> A passing unit suite does not prove live model quality, web freshness, OCR/VLM accuracy, or
> independently verified computer effects. See README "Testing".

## Conversational

| Feature | Status |
| --- | --- |
| Persistent conversations (create/list/rename/delete, transcript reconstruction, restart survival) | Implemented and verified |
| Deterministic turn routing (conversation / retrieval / research / task / computer / hybrid) | Implemented and verified |
| Context assembly (recent turns, summary, topic, recalled older turns, user memory, task state, attachments, budget bounding) | Implemented and verified |
| Real summarization with deterministic fallback | Implemented and verified |
| Semantic conversation search (separate collection, lexical fallback) | Implemented and verified |
| Long-term user memory (conservative extraction, CRUD, search, disable) | Implemented and verified |
| Streaming of real execution events over SSE with cooperative cancellation | Implemented but partially verified |
| Multi-turn reference resolution ("make it shorter", "put that in Notepad", "do the same for X") | Implemented and verified |

## Reasoning and evidence

| Feature | Status |
| --- | --- |
| Semantic Task interpretation (natural language -> Task IR) with deterministic fast paths | Implemented and verified |
| Intent Engine 2.0 (goal / outcome / capability understanding, two-pass critique) | Implemented and verified |
| Semantic topic decomposition and query normalization (never leaks instruction words into tools) | Implemented and verified |
| Intent operation vs. topic separation (a search word inside a topic — "a poem about **search** engines" — does not select a web capability; the leading verb governs) | Implemented and verified |
| Evidence routing by claim type (stable concept → none; indirect "find out" → preferred; current / event-result / ranking / yes-no factual claim → required) | Implemented and verified |
| Bounded query-normalization recovery on empty retrieval | Implemented and verified |
| Source selection and ordered source plans | Implemented and verified |
| Evidence gating / sufficiency policy | Implemented but partially verified |
| Task-aware web retrieval (source ranking, content-type detection, validation, reformulation) | Implemented and verified |
| Readable main-content extraction (boilerplate/media removal) | Implemented and verified |
| Content formatting pipeline (normalize -> detect -> reconstruct -> render -> verify -> repair) | Implemented and verified |
| Answer language preservation (reply mirrors the user's language; source text cannot flip it) | Implemented and verified |
| Claim-level support check (proper-noun claims absent from evidence trigger a qualification note; deterministic, no extra model call) | Implemented and verified |
| Interpretation benchmark (semantic distinctions, constraint/exclusion preservation, entity/follow-up understanding asserted on Task-IR) | Implemented and verified |
| Recommendation evidence policy (market-dependent recommendations require evidence; general advice stays local) | Implemented and verified |
| Multi-part research (decompose a request into information requirements, research each, track coverage, disclose unsupported parts) | Implemented and verified |
| Semantic source relevance & quality (local sentence-embedding scoring of subject / requested-information / evidence; off-topic or subject-mismatched pages rejected with a recorded reason; requirement coverage gated on the subject) | Implemented and verified |
| Evidence organization for synthesis (fetched page preferred over its snippet; syndicated/near-duplicate sources collapsed before the answer prompt) | Implemented and verified |
| Claim-level support states (supported / partially supported / contradicted / unsupported; proper-noun and numeric/date claims; calibrated qualification note) | Implemented and verified |
| Advanced claim verification (compound-sentence splitting; relation/role/result/negation claims; source-tagged passage matching; five support states incl. insufficient_evidence; contradiction detection beyond years; deterministic correction of contradicted values with one re-verification; claim-level citations) | Implemented and verified |

## Tools and execution

| Feature | Status |
| --- | --- |
| `ToolRegistry` / `CapabilityRegistry` (registry-derived descriptors) | Implemented and verified |
| Bounded filesystem list/read/metadata/search/search_content | Implemented and verified |
| Root-bounded filesystem write/create_folder/move/copy (permission-gated, verified on disk: existence + read-back content match) | Implemented and verified |
| Application list / launch / launch_named / write_text | Implemented but partially verified |
| Read-only Windows process/system/application inspection; validated PowerShell inspection | Implemented but partially verified |
| Dependency-ordered plans, named output references, approval pause/resume, bounded recovery | Implemented and verified |
| Bounded per-tool execution timeout (`TOOL_TIMEOUT_SECONDS`, per-capability overrides); timed-out synchronous tools keep running in the background (not stopped) | Implemented and verified |
| Idempotency-safe recovery (`ToolMetadata.retry_safe`): an uncertain non-idempotent action (timed-out/unobservable write, launch) is never blindly repeated | Implemented and verified |
| Read-back-before-retry for `applications.write_text`: confirm the text is already present (no retry) or absent (safe retry); refuse when read-back is unavailable | Implemented and verified |
| Verification (verified / unverified / failed) and bounded recovery; filesystem effects confirmed by an independent on-disk check, application/UI effects only when read back | Implemented but partially verified |
| `filesystem.delete` | Removed (deliberately absent; a delete request is reported as a limitation) |

## Local computer vision ("Eyes")

| Feature | Status |
| --- | --- |
| Layered perception (UIA -> OCR -> image processing -> optional local VLM) into typed `VisualState` | Implemented but partially verified |
| Permission-gated, observation-validated mouse/keyboard interaction | Implemented but partially verified |
| Coordinate safety (stale observation, presence/visibility, bounds, active-window match) | Implemented and verified |
| Closed-loop observe -> act -> observe -> verify with bounded visual recovery | Implemented but partially verified |
| Graceful degradation when layers are missing | Implemented and verified |

## Memory and persistence

| Feature | Status |
| --- | --- |
| Single authoritative SQLite store (`atlas.db`), WAL, FK, parameterized queries, schema version guard | Implemented and verified |
| ChromaDB vector indexes (knowledge / conversation / user memory / experience, separate collections) | Implemented and verified |
| Data-root resolution (`ATLAS_DATA_ROOT` / `%LOCALAPPDATA%\Atlas` / repo root) | Implemented and verified |
| Idempotent, atomic, honest legacy import from loose files | Implemented and verified |
| Experience memory (feedback loop, bounded retrieval, planning context, never auto-applied) | Implemented and verified |

## Platform / integration

| Feature | Status |
| --- | --- |
| CLI chat loop with session/approval commands | Implemented but partially verified |
| FastAPI task + conversation + memory + streaming endpoints | Implemented but partially verified |
| React/Vite control room (chat, activity, citations, memory view) | Implemented but partially verified |
| Behavioral evaluation package (`evaluation/`, pytest) | Implemented and verified |

## Not implemented (explicit)

Generic software installation / package management, controlled downloads, browser automation
APIs (Selenium/Playwright/cloud computer-use), voice, durable resumable execution, and a
`filesystem.delete` capability. Experience memory does not train the model or modify source.

## Live integration status (this revision)

Verified against real local services on this machine (not mocks):

- **Filesystem (live, in default suite):** create/write/read-back/overwrite/folder/
  copy/move/missing-source/root-escape — `tests/test_live_filesystem_integration.py`.
- **Ollama (live, gated):** configured `qwen2.5:7b` returns text —
  `tests/test_live_integration.py` (`ATLAS_LIVE_INTEGRATION=1`).
- **Web (live, gated):** `web.search` returns attributed results (a provider 429 was
  handled gracefully); `web.fetch` returns page text with provenance.
- **Windows GUI launch / text entry:** **not verified live here** (would interfere
  with the interactive desktop); executable resolution is unit-tested, and the
  read-back path is exercised only with fakes. Remains manual-only.

## Execution reliability limitations

- A per-tool timeout bounds the *wait*, not the operation: a synchronous tool that
  exceeds `TOOL_TIMEOUT_SECONDS` keeps running in the background (its result is
  discarded) and cannot be forcibly interrupted.
- Bounded recovery never repeats identical arguments and refuses to repeat an
  uncertain non-idempotent action (`retry_safe=False`), but it cannot prove
  exactly-once execution; an operation whose outcome is unknown is reported as
  uncertain.
- Tools that cannot read back their effect (some UI writes, visual clicks) are
  reported `unverified`, never `verified`; Atlas does not claim an effect it did
  not observe.
- `powershell.execute` is read-only/validated and has its own inner timeout; it is
  not independently interrupted by the router timeout.

## Planned

See [ROADMAP.md](ROADMAP.md). Planned items are not implemented and must not be described as
current capability.