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
| Bounded query-normalization recovery on empty retrieval | Implemented and verified |
| Source selection and ordered source plans | Implemented and verified |
| Evidence gating / sufficiency policy | Implemented but partially verified |
| Task-aware web retrieval (source ranking, content-type detection, validation, reformulation) | Implemented and verified |
| Readable main-content extraction (boilerplate/media removal) | Implemented and verified |
| Content formatting pipeline (normalize -> detect -> reconstruct -> render -> verify -> repair) | Implemented and verified |

## Tools and execution

| Feature | Status |
| --- | --- |
| `ToolRegistry` / `CapabilityRegistry` (registry-derived descriptors) | Implemented and verified |
| Bounded filesystem list/read/metadata/search/search_content | Implemented and verified |
| Root-bounded filesystem write/create_folder/move/copy (permission-gated) | Implemented and verified |
| Application list / launch / launch_named / write_text | Implemented but partially verified |
| Read-only Windows process/system/application inspection; validated PowerShell inspection | Implemented but partially verified |
| Dependency-ordered plans, named output references, approval pause/resume, bounded recovery | Implemented and verified |
| Verification (verified / unverified / failed) and bounded recovery | Implemented but partially verified |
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

## Planned

See [ROADMAP.md](ROADMAP.md). Planned items are not implemented and must not be described as
current capability.