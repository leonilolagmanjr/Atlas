# Atlas Module Reference

Companion to the root [README.md](../README.md) module map (the authority). This file adds
per-module responsibility notes for the modules most often touched. Paths are relative to the
repository root.

## Entry points and core

| Module | Responsibility |
| --- | --- |
| `atlas.py`, `cli.py` | Startup, indexing init, chat loop, session and approval commands |
| `brain.py` | Request lifecycle, interpretation/validation, reasoning integration, action delegation, cancellation + live-event hooks |
| `api.py` | Local FastAPI adapter: task, conversation, memory, streaming (SSE), cancellation endpoints |
| `executor.py` | Sequential execution, output publication, observations, per-step cancellation, bounded recovery, honest completion verification (filesystem effects confirmed on disk; timed-out steps marked uncertain), and read-back-before-retry for uncertain `applications.write_text` |
| `tools/router.py` | Permission-gated dispatch with a bounded per-tool timeout (`TOOL_TIMEOUT_SECONDS` / `TOOL_TIMEOUT_OVERRIDES`); a timed-out synchronous tool keeps running in the background and yields a distinguishable `timeout` result; a capability still running is tracked so a concurrent second call is refused (`busy`) and background workers are capped (`MAX_BACKGROUND_TOOL_WORKERS`) |
| `reasoning/recovery.py` | Bounded, argument-only recovery; refuses to repeat an action that is `uncertain` and not `retry_safe` |
| `planner.py`, `reasoning/interpreter.py` | `Planner.create_plan` informational fallback (`intent="UNKNOWN"`); `reasoning/interpreter.py` live `classify_category`, which now takes the Task-IR `Task` directly (legacy `SemanticInterpreter` and `StructuredIntent` removed) |

## Conversation and memory

| Module | Responsibility |
| --- | --- |
| `memory/conversation_runtime.py` | Conversation Runtime: routing, delegation to Brain, turn persistence, events/cancellation |
| `memory/context_manager.py`, `memory/context_builder.py` | Relevance-ranked, budgeted context assembly |
| `memory/conversation_index.py` | Semantic conversation recall (separate Chroma collection, lexical fallback) |
| `memory/user_memory.py` | Long-term user memory: conservative extraction, bounded retrieval, full CRUD/disable |
| `memory/summarizer.py`, `memory/memory_manager.py`, `memory/storage.py`, `memory/models.py`, `memory/session_manager.py` | Summarization, conversation storage, session lifecycle, conversation/message models |
| `memory/attachments.py` | Attachment input read through the existing permission-gated file tools |

## Reasoning

| Module | Responsibility |
| --- | --- |
| `reasoning/task_interpreter.py` | SemanticTaskInterpreter: natural language -> Task IR |
| `reasoning/semantic_analysis.py` | Deterministic structural reading (comparative/freshness/locality/event) |
| `reasoning/semantic_request.py` | `SemanticRequest` data model + enums |
| `reasoning/semantic_understanding.py` | Model-first understanding with structural fallback |
| `reasoning/semantic_reasoning.py` | Orchestrator the Brain calls; escalates market-dependent recommendations to required evidence |
| `reasoning/semantic_query.py` | Meaning -> search query |
| `reasoning/semantic_resolution.py` | Shared entity/destination/query resolver, app-name source, typo correction |
| `reasoning/topic_extraction.py` | Semantic topic decomposition + query normalization (`TopicReading`) |
| `reasoning/intent_engine.py`, `reasoning/reference_resolver.py`, `reasoning/correction_memory.py`, `reasoning/temporal_resolution.py` | Intent Engine 2.0, reference resolution, interpretation lessons, temporal/freshness |
| `reasoning/reasoning_engine.py`, `reasoning/capability_planner.py` | Source orchestration, answer/delegation, capability-aware planning |
| `reasoning/query_router.py`, `reasoning/source_selector.py` | Routing signals, ordered source plans |
| `reasoning/requirements.py` | Deterministic multi-part decomposition into information requirements + subject-gated coverage matching |
| `reasoning/relevance.py` | Hybrid source relevance: distinct subject / question / evidence / sufficiency signals; semantic (local sentence-embedding) when an embedder is supplied, lexical overlap otherwise; records per-source admission reasons |
| `reasoning/claim_verification.py` | Claim extraction (ordinary/compound/negated/relation/numeric) + source-tagged evidence matching, five support states, general contradiction detection, deterministic correction of contradicted values, and claim-level citations |
| `reasoning/evidence_manager.py`, `reasoning/evidence_gate.py`, `reasoning/evidence_policy.py`, `evidence_models.py` | Evidence collection, sufficiency, gating policy, evidence models; prompt rendering keeps the richest source and collapses syndicated duplicates |
| `reasoning/answer_generator.py`, `reasoning/synthesis.py`, `reasoning/self_introspection.py`, `reasoning/diagnostics.py` | Answer modes, synthesis, self-description, pipeline trace; appends a language-preservation directive to every answer prompt |
| `reasoning/task_validator.py`, `reasoning/task_planner.py` | Validation and dependency-ordered planning |
| `reasoning/verifier.py`, `reasoning/recovery.py` | Verification and bounded recovery |
| `reasoning/prompts.py`, `reasoning/json_llm.py` | Prompt templates and structured model-output handling |

## Tools, computer, web, experience, persistence

| Module | Responsibility |
| --- | --- |
| `tools/` | Tool contracts, registry, capability descriptors, router, permissions, knowledge, discovery |
| `computer/`, `web.py` | Windows/filesystem/PowerShell providers; read-only public search/fetch/research |
| `computer/vision/`, `computer/vision_tools.py`, `computer/interaction.py` | Local vision ("Eyes") perception and permission-gated interaction |
| `web_content.py`, `web_research.py`, `web_task.py` | Main-content extraction, task-aware retrieval, retrieval models |
| `knowledge_search.py`, `document_loader.py`, `chunker.py`, `indexer.py`, `vector_store.py` | Query expansion, staged retrieval, PDF loading, chunking, indexing, Chroma access |
| `experience/` | Feedback loop: records, store, retrieval/ranking, completion evaluation, planning context |
| `persistence/` | Data-root resolution, SQLite schema/connection lifecycle, repository contracts + implementations, legacy import |
| `content_formatting.py`, `tools/format.py` | Content normalization, type detection, paragraph reconstruction, rendering, verification, repair |
| `llm.py`, `providers/` | Injectable model-call boundary (Ollama provider) |
| `config.py`, `logger.py`, `prompts/` | Runtime constants, logging, prompt templates |
| `evaluation/` | Behavioral evaluation (pytest module, not run by `unittest discover`) |
| `frontend/` | React/Vite control room (no planning/execution) |