# Changelog

Record of meaningful completed changes. Newest first. Each entry: date, summary, affected
components, user-visible impact, and verification performed. Proposed work is not recorded here.

## 2026-12-02 — Phase 16: advanced claim verification & contradiction resolution

**Summary.** Made claim verification a real part of answer generation (no second
verification engine). Extraction now covers ordinary factual statements,
relationships/roles/results, negation and numeric/date claims, and splits compound
sentences. Each claim is matched to source-tagged passages and classified as
supported / partially_supported / contradicted / unsupported / insufficient_evidence.
Contradiction detection goes beyond years (numbers, event results, roles,
negation) while different subjects are not treated as conflicts. Contradicted
numeric/date values are corrected deterministically from the supporting source and
the corrected answer is re-verified once (no model regeneration loop); remaining
problems are qualified with a calibrated note. Claim-level citations record the
source that actually supports each claim.

**Root causes.**
- Extraction was proper-noun/numeric only and did not split compound sentences.
- Matching ignored source identity, so an entity mention could look like support.
- Contradiction detection only handled differing years.
- Verification ran after the answer was final and only appended a generic note.

**Implementation (existing components only).**
- `reasoning/claim_verification.py`: `Passage`, `Claim`, `ClaimResult`,
  `ClaimAssessment`; `extract_claims`, `assess_claims`, `correct_answer`,
  `qualification_note`; `assess_claim_support`/`ClaimSupport` kept for compatibility.
- `reasoning/reasoning_engine.py`: `_evidence_passages` builds source-tagged
  passages; `_finish` verifies, corrects contradicted numeric/date claims, re-verifies
  once, stores `claim_support`/`claim_corrections`, and adds a calibrated note.
- `tests/test_claim_verification_advanced.py`: 35 deterministic tests (extraction,
  matching, contradictions, reliability, citations, correction, scenarios).

**Verification.** `unittest discover -s tests`: 1176 run, 0 failures, 4 skipped
(35 new). `npm --prefix frontend run build`: success. Live Ollama/web: see report.

## 2026-12-02 — Phase 15: intelligent research, evidence synthesis & answer generation

**Summary.** Improved the existing research-to-answer pipeline (no second engine):
evidence is organized before synthesis, claim verification now classifies claims
into support states (supported / partially / contradicted / unsupported) and
checks numeric/date claims, the iterative web path applies the same hybrid
semantic relevance as the non-iterative path, and a deterministic research
benchmark was added. Production change.

**Root causes.**
- The answer generator received an unstructured dump: the same source appeared
  twice (search-result snippet + fetched page) and syndicated copies repeated.
- Claim verification only checked proper-noun presence, so ordinary factual and
  numeric claims, and contradictions, were never flagged.
- The iterative (`web.research`) path validated content but did not apply the
  Phase 14 semantic relevance, so off-topic pages could still be admitted there.

**Implementation (existing components only).**
- `reasoning/evidence_manager.py`: `render_for_prompt` keeps the richest item per
  source (fetched page over its snippet) and collapses near-duplicate syndicated
  content, so synthesis sees organized evidence.
- `reasoning/claim_verification.py`: `ClaimSupport` now carries
  `partially_supported`, `contradicted`, `states`, and `needs_qualification`;
  numeric/date claims are checked and a differing year is a contradiction.
- `reasoning/reasoning_engine.py`: `_perform_web_search_and_fetch` applies
  `evaluate_relevance` (semantic when an embedder is supplied) and records
  rejection reasons; `_finish` emits a calibrated note (contradiction vs.
  partial vs. unsupported) instead of a single generic caveat.
- `tests/test_research_synthesis.py`: deterministic benchmark (subject
  preservation incl. NBA/dictionary/currency, relevance, evidence organization,
  claim states, temporal queries, multi-part coverage, original synthesis).

**Verification.** `unittest discover -s tests`: 1141 run, 0 failures, 4 skipped
(15 new in `tests/test_research_synthesis.py`). `npm --prefix frontend run build`:
success. Live Ollama/web validation: see final report (external services).

## 2026-12-02 — Phase 14: semantic evidence relevance & source quality

**Summary.** Reused the existing local sentence-embedding model to score retrieved
sources on distinct relevance signals (subject, requested-information, evidence
usefulness, sufficiency) and to gate requirement coverage on the subject. Sources
that do not address the request are now rejected with a recorded reason instead of
being counted as evidence. Production change; no new execution or answer engine.

**Root cause.** `_admit_source` accepted any page that passed lexical
`validate_content`, so an off-topic result that shared a word could verify a
factual answer, and `Requirement.covered_by` matched on a single term without
confirming the subject.

**Implementation (existing pipeline only).**
- `reasoning/relevance.py`: `evaluate()` returns a `Relevance` with `subject`,
  `question`, `evidence`, `sufficiency`, `semantic`, `admitted`, `reason`.
  `semantic_similarity()` uses a supplied embedder (the same
  `sentence_transformers` model the vector store uses) and degrades to lexical
  overlap when none is available; `lazy_embed` loads the model on first use.
- `ReasoningEngine._admit_source`: runs relevance after `validate_content`,
  records `task.context["source_relevance"]` and `["rejected_sources"]` with the
  reason, and rejects wrong-subject / off-topic / contentless pages.
- `ReasoningEngine.__init__`: new `embed` parameter; `Brain` passes `lazy_embed`
  so production uses semantic relevance while tests stay lexical/fast.
- `reasoning/requirements.py`: `Requirement.covered_by(text, *, subject="")`
  requires the subject to appear when supplied; `_gather_web` passes the target.
- Config: `SEMANTIC_RELEVANCE_ENABLED` (default True).

**Coverage before/after.** Before: any validation-passing page counted; coverage
matched on one term. After: subject + requested-information + usefulness required;
coverage requires the subject; rejections are auditable in `task.context`.

**Verification.** `unittest discover -s tests`: 1113 run, 0 failures, 4 skipped
(13 new in `tests/test_relevance.py`). `npm --prefix frontend run build`: success.

## 2026-12-02 — Phase 13: multi-part research & coverage

**Summary.** Integrated multi-part question understanding into the existing
research pipeline: a request that asks several things is decomposed into
information requirements, each is researched, coverage is tracked, and the answer
discloses any part it could not support. Production change.

**Root cause.** `_gather_web` issued a single search for the whole request, so a
multi-part question ("who won, who scored, who was MVP") researched only the first
clause; later parts were never searched and could be silently omitted.

**Implementation (existing pipeline only).**
- `reasoning/requirements.py`: deterministic `decompose_requirements` +
  `Requirement` (text, terms, `covered_by`). A single-part request returns `[]`.
- `ReasoningEngine._gather_web`: builds one query per requirement (base query +
  up to `MAX_REQUIREMENT_QUERIES`), reuses the existing search/fetch/`_admit_source`
  path per query via `_search_fetch_admit`, stores
  `task.entities["information_requirements"]` and `task.context["requirement_coverage"]`.
- `ReasoningEngine._finish`: appends "I could not find reliable information for: …"
  when a requirement is uncovered (unless the answer already hedges).
- Config: `MULTI_PART_RESEARCH_ENABLED` (default True), `MAX_REQUIREMENT_QUERIES` (4).
  No new LLM call; search/fetch counts stay bounded by the requirement cap.

**Coverage before/after.** Single-part: one query (unchanged). Multi-part: 1 base +
one per requirement; each requirement marked covered only when admitted evidence
contains its terms.

**Verification.** `unittest discover -s tests`: 1113 ran, 0 failed, 4 skipped
(1 symlink privilege + 3 gated live). Frontend unchanged.

## 2026-12-02 — Phase 12: recommendation intent & evidence policy

**Summary.** Fixed the Phase 11 gap where a market-dependent recommendation was
classified as a no-evidence answer. Production change, narrowly scoped.

**Root cause.** `SemanticReasoning.reason` computed the evidence decision, but
`EvidencePolicy.decide` downgraded a recommendation to `unnecessary` via the
`stable_knowledge` branch, and `_apply` wrote that authoritative value back to
`task.evidence_requirement`. The earliest responsible point was the policy's
stable-knowledge exemption, not the interpreter.

**Change.**
- `reasoning/semantic_reasoning.py`: after the policy decision, if the request is
  a recommendation (`_RECOMMEND_RE`) that depends on current market facts
  (`_MARKET_RE`: buy/price/budget/best/available/current/currency/under…) and is
  not local, escalate `evidence.requirement` to `required` (freshness current) and
  clear `stable_knowledge`, so the router/planner consult evidence.
- `reasoning/semantic_understanding.py`: mirrored the same recommendation branch
  (defensive; the policy is authoritative).
- General advice with no market signal ("recommend a way to organize my desk")
  stays `unnecessary`; comparison/explanation/action requests are unchanged.

**Evidence policy before/after.**
- Product/market/personalized/budget recommendation: `unnecessary` → `required`
  (web capability selected).
- General/stable advice: `unnecessary` (unchanged).

**Verification.** `unittest discover -s tests`: 1107 ran, 0 failed, 4 skipped
(1 symlink privilege + 3 gated live). Benchmark now 22 tests, all pass. Frontend
unchanged.

## 2026-12-02 — Phase 11: intent-understanding benchmark

**Summary.** Audited the interpretation chain and added a deterministic
interpretation benchmark. No production behavior change (the audit found the
existing Task-IR preserves the tested distinctions; a code change would have been
speculative and regression-prone).

**Audit findings (earliest distortion points).**
- Constraints/exclusions **are** preserved into `research_query` (e.g.
  "exclude products from Microsoft" survives); quantity is preserved.
- Comparison vs. explanation vs. recommendation are **not** collapsed into a
  mutation; recommendation currently classifies as a direct answer
  (`evidence_requirement=unnecessary`) — a known gap for external product
  recommendations, left unchanged to avoid a keyword rule.
- Follow-up subject replacement works ("Now do the same for JavaScript").
- The "supplied failing conversation" was **not present** in the repo/prompt, so
  no exact reproduction was possible; this is reported as a limitation.

**Implemented.**
- `tests/test_intent_understanding_benchmark.py`: added
  `SemanticDistinctionTests`, `ConstraintPreservationTests`,
  `EntityUnderstandingTests` (assertions on Task-IR goal/entities/subject, never
  exact query strings).

**Verification.** `unittest discover -s tests`: 1099 ran, 0 failed, 4 skipped
(1 symlink privilege + 3 gated live). Frontend unchanged.

## 2026-12-02 — Phase 10: claim-level answer verification

**Summary.** Added a deterministic, no-extra-model-call claim-support pass over
finished web-research answers. No new pipeline.

**Root causes.**
- **Search relevance (A):** relevance gating already exists — `_admit_source`
  requires the request's target term in the title/snippet/content and runs the
  existing content validation, and `_calculate_relevance` scores title/URL/content
  term overlap. Residual weakness is the *target extraction* and purely lexical
  matching (no semantic relevance); left unchanged to avoid regressions.
- **Claim verification (B):** only event-result contradictions were checked
  deterministically (`_answer_contradicts_evidence`); general proper-noun claims
  (names, attributions) were not verified, so unsupported specifics could pass.

**Implemented.**
- `reasoning/claim_verification.py`: `assess_claim_support(answer, evidence)`
  extracts proper-noun claims and reports which do not appear in the evidence.
- `ReasoningEngine._finish`: for `WEB_RESEARCH` answers with web evidence, records
  `answer.metadata["claim_support"]` and appends a short qualification note when
  unsupported proper-noun claims exist and the answer does not already hedge.
  Gated by `config.CLAIM_VERIFICATION_ENABLED` (default True). Deterministic; no
  second model call, no circular self-validation.

**Not changed (documented).** Semantic relevance scoring, multi-part query
decomposition, and duplicate Conversation/Research output remain open.

**Verification.** `unittest discover -s tests`: 1093 ran, 0 failed, 4 skipped
(1 symlink privilege + 3 gated live). Frontend unchanged.

## 2026-12-02 — Phase 9: response reliability & Phase 8 follow-through

**Summary.** Two contained reliability corrections plus a root-cause audit of the
manual-testing failures. No new execution architecture.

**Fixed.**
- **Language preservation (issue D).** `AnswerGenerator` now appends a
  language-preservation directive to every answer prompt (blocking and streaming),
  so an English question is answered in English and quoted source text cannot flip
  the reply language.
- **`applications.write_text` read-back-before-retry (Phase 8 carryover A).** When
  an uncertain, non-idempotent write is about to be retried, the Executor first
  reads the target control back: if the intended text is already present the step
  is marked `COMPLETED` (`verified_by_readback`) and not retried; if it is
  confirmed absent the step becomes a confirmed failure and a bounded retry is
  allowed; if read-back is unavailable/unknown the retry is refused and the outcome
  stays honestly uncertain. No exactly-once claim.

**Root-caused, not changed (documented, would be speculative/broad).**
- **Factual accuracy (A):** answer generation can present model background
  knowledge as fact; the evidence gate validates *sufficiency*, not individual
  claims. Claim-level extraction/contradiction detection is a larger change.
- **Temporal (B):** the resolver already resolves "most recent" to the current year
  (2026) and the answer prompt already states the current date and that an event
  dated this year or earlier has occurred. The reported default to 2022 is
  downstream (query generation / stale evidence / model memory), not the resolver.
- **Research quality (C):** query generation loosely matches keywords and there is
  no relevance filter; irrelevant results (e.g. dictionary/GeoGuessr pages) can
  reach the answer. Improving query/entity understanding and result filtering is a
  separate, larger effort.
- **Duplicate output (E):** the same answer under Conversation and Research is an
  orchestration/frontend ownership issue; not conclusively isolated here.

**Phase 8 carryover B/C.** Background workers remain capped and overlapping
same-capability calls refused; no safe interruption exists (documented). Live GUI
launch/text-entry remains manual-only (not run, to avoid disturbing the desktop).

**Verification.** `unittest discover -s tests`: 1088 ran, 0 failed, 4 skipped
(1 symlink privilege + 3 gated live). Frontend unchanged.

## 2026-12-02 — Phase 8: live integration & background-operation safety

**Summary.** Validated the existing integrations against real local services and
closed the Phase 7 background-operation gap. No new execution architecture.

**Concurrency/timeout safety (fixed).**
- `ToolRouter` now tracks capabilities whose timed-out call may still be running.
  A second call to the same capability while the first is still active is refused
  with a distinguishable `busy` result (never run concurrently), and the total
  number of in-flight background workers is capped by
  `config.MAX_BACKGROUND_TOOL_WORKERS` (default 8) to prevent thread
  accumulation. The Executor marks a `busy`/`timeout` step `uncertain` and never
  `COMPLETED`; recovery still refuses to repeat an uncertain non-idempotent
  action. Timed-out synchronous tools are still not forcibly stopped (documented).

**Live integration results (real services, this machine).**
- Filesystem: 6 live tests against a real temp directory pass — write + read-back
  content match, overwrite, folder + nested write, copy, move, missing source,
  and root escape rejection (`tests/test_live_filesystem_integration.py`).
- Ollama: live inference with the configured `qwen2.5:7b` returns text
  (`tests/test_live_integration.py`, gated by `ATLAS_LIVE_INTEGRATION=1`).
- Web: live `web.search` returns attributed results (one provider returned HTTP
  429, handled gracefully) and `web.fetch` returns page text with provenance.
- Windows GUI launch / text entry: **not run** here (would interfere with the
  interactive desktop); remains manual-only. Executable resolution is unit-tested.

**User-visible impact.** Repeated timeouts no longer spawn overlapping or
unbounded background calls; uncertain outcomes stay uncertain.

**Verification.** `unittest discover -s tests`: 1082 ran, 0 failed, 4 skipped
(1 Windows symlink privilege + 3 live tests gated off by default). Live tests run
separately with `ATLAS_LIVE_INTEGRATION=1`: 3 ran, 0 failed. Frontend unchanged.

## 2026-12-02 — Phase 7: bounded tool timeouts & idempotency-safe recovery

**Summary.** Added a bounded per-tool execution timeout and stopped recovery from
blindly repeating a non-idempotent action after an uncertain outcome. No new
execution engine or recovery framework; changes are confined to the router,
executor, recovery, tool metadata, and config.

**Timeout implementation.**
- `config.TOOL_TIMEOUT_SECONDS` (default 30s, 0 disables) and
  `config.TOOL_TIMEOUT_OVERRIDES` (per-capability seconds).
- `ToolRouter.execute` runs a synchronous tool on a short-lived daemon thread and
  waits at most the timeout. On expiry it returns a distinguishable
  `status="timeout"` `ToolResult` (`metadata.timeout=True`). The underlying call
  is **not** forcibly stopped — it keeps running in the background and its result
  is discarded. In-flight threads are bounded by the plan's step count and the
  recovery cap, not unbounded.
- The Executor marks a timed-out step `uncertain`, fails the step (never
  `COMPLETED`), and surfaces the timeout through the normal failure path;
  `classify_failure` already maps "timed out" to the recoverable `timeout`
  category.

**Idempotency-safe recovery.**
- `ToolMetadata.retry_safe` (default True) expresses retry safety as a contract.
  Set `retry_safe=False` on the non-idempotent tools: `applications.write_text`,
  `applications.launch`, `applications.launch_named`.
- The Executor copies the tool's `retry_safe` onto the step and marks the step
  `uncertain` on a timeout or on an `unverified` write_text (no read-back).
- `RecoveryManager.attempt_recovery` refuses to retry when the step is both
  `uncertain` and not `retry_safe`, so a write that may have landed is not
  repeated. A **confirmed** failure (read-back says the text is absent) is not
  uncertain and still uses the bounded delivery fallback.

**Retry-safety audit (unchanged, documented).** `filesystem.write` (overwrite),
`create_folder`, `copy`, `web.search`/`web.fetch`, `content.generate` are
retry-safe; `filesystem.move` is conditionally safe (a retry after the move just
fails harmlessly); `powershell.execute` is read-only/validated with its own
timeout. No behavior changed for these.

**User-visible impact.** A slow tool no longer blocks indefinitely; a timed-out or
unobservable write is reported as uncertain and is not duplicated.

**Verification.** `unittest discover -s tests`: 1071 ran, 0 failed, 1 skipped (the
Windows symlink-privilege test, unrelated). Frontend unchanged.

## 2026-12-02 — Phase 6: execution verification & honest reporting

**Summary.** Tightened the existing execution pipeline so a tool call is not
reported as success without real evidence. No new execution engine, tools, or
dependencies; changes are confined to the filesystem tools and the verifier.

**Reliability problems found & fixed.**
- **Shallow filesystem verification (fixed).** `TaskVerifier` marked
  `filesystem.write` / `create_folder` / `move` / `copy` "verified" whenever the
  tool's own output contained a `path`/`destination` — it merely repeated the
  tool's success reply. The real tools now verify the effect on disk after the
  operation (file exists and read-back content matches; folder is a directory;
  destination exists) and return a recoverable failure when it does not. The
  verifier honours that explicit evidence (`exists` / `destination_exists` /
  `content_verified`) and reports `failed` when the tool says the artifact is
  absent, while staying backward-compatible for callers that supply only a path.
- **`applications.write_text` overclaiming (fixed).** When the control could not
  be read back, the verifier reported `verified` on the strength of a character
  count. It now reports `unverified` (delivery requested, effect not observed),
  matching the tool's own `verification="unconfirmed"` and the user-facing text.

**Documented, not changed (no safe in-scope fix).**
- No per-tool execution timeout: a blocking model/tool call is only preempted at
  the next cooperative cancellation check.
- Bounded recovery may retry `applications.write_text` with a different delivery
  mode; if the first attempt actually landed but read-back failed, a retry can
  duplicate the typed text. Recovery is argument-bounded and never identical, but
  it is not idempotency-safe for this external effect.
- `ExecutionContext.to_dict()` is not JSON-safe for `set` metadata
  (`approved_tools`/`approved_signatures`); the API persists only selected fields,
  so this is latent, not live. `metadata["task_object"]` is a `Task` dataclass and
  serializes cleanly with no circular reference.

**User-visible impact.** Filesystem writes and application writes are now reported
honestly: verified only with real evidence, otherwise unverified/failed.

**Verification.** `unittest discover -s tests`: 1060 ran, 0 failed, 1 skipped (the
Windows symlink-privilege test, unrelated). Frontend unchanged (no rebuild needed).

## 2026-12-02 — StructuredIntent fully removed (Task-IR is sole representation)

**Summary.** Completed the retirement started earlier today: the legacy `StructuredIntent` type
and its last consumers are gone. The Task-IR `Task` is now the only intent/planning
representation end-to-end.

**Affected components & changes.**
- `models.py`: removed the `StructuredIntent` dataclass, `INTENT_TEXT_FIELDS`, and
  `ExecutionContext.structured_intent`. `ExecutionContext.intent_category` remains as a plain
  diagnostic string.
- `brain.py`: removed `_active_intent` and `_structured_view`; `context.intent` is set from
  `task.task_type`, and `context.intent_category = classify_category(task, user_input)`;
  `trace.record_intent(task)` records the Task.
- `reasoning/interpreter.py`: `classify_category` now takes a `Task` and reads `goal`/`entities`.
- `reasoning/diagnostics.py`: `record_intent` records the Task's `goal`/`task_type`/`entities`.
- `reasoning/recovery.py`: reads the Task from `context.metadata["task_object"]`.
- `reasoning/task_interpreter.py` + `reasoning/__init__.py`: removed `task_to_intent_shim` and its
  exports.
- Tests: `test_command_understanding.py` and `test_recovery_and_validation.py` migrated off
  `StructuredIntent` (the `from_mapping` clamp test now targets `Task.from_mapping`).

**User-visible impact.** None. No production behavior changed; the removed code was a derived
diagnostic view with no planning role.

**Verification.** `unittest discover -s tests`: 1052 ran, 0 failed, 1 skipped (the Windows
symlink-privilege test, unrelated). `npm --prefix frontend run build`: success.

## 2026-12-02 — Task-IR migration & legacy StructuredIntent retirement

**Summary.** Retired the legacy `StructuredIntent` interpretation/planning path. Task-IR
(`SemanticTaskInterpreter` → `TaskValidator` → `TaskPlanner` → `Executor`) is now the sole
authoritative intent and planning representation.

**Affected components & changes.**
- Removed the `SemanticInterpreter` class from `reasoning/interpreter.py` (dead at runtime); the
  module now keeps only the live `classify_category`. Updated `reasoning/__init__.py` exports.
- Removed `Planner.create_plan(structured=...)` and the `_plan_structured`/`_plan_search`/
  `_plan_content`/`_plan_launch` methods, plus now-unused imports/constants. `Planner.create_plan`
  (coarse `intent=`) is retained as the production informational fallback.
- Migrated `tests/test_command_understanding.py` and `test_text_entry.py`'s structured test to
  the Task-IR path. Behavioral guarantees preserved and verified against Task-IR output: tone /
  length / topic reach `content.generate`; YouTube requests produce `web.search` with
  `site=youtube` and a cleaned query; application phrases produce `applications.launch_named`;
  follow-up turns inherit destination/content-type; unresolved pronouns set `needs_clarification`.
- Retained `StructuredIntent` and `brain._structured_view`: `StructuredIntent` is now only the
  input type of the live `classify_category` (a derived diagnostic view), not a planning path.

**User-visible impact.** None. No production behavior changed; the removed code was unreachable.

**Verification.** `unittest discover -s tests`: 1052 ran, 0 failed, 1 skipped (was 1054; net −2
from removed legacy tests, with equivalent Task-IR coverage added). The skip is the
Windows-symlink-privilege test, unrelated to planning.

## 2026-12-02 — Planning pipeline consolidation

**Summary.** Removed two of the three obsolete, test-only planning components; retained the
third with a documented reason. One authoritative planning path remains: Task-IR interpreter →
validator → `TaskPlanner` → executor, with `Planner.create_plan` as the informational fallback.

**Affected components & changes.**
- Removed `intent_classifier.py` (`IntentClassifier`) — a 338-line rule-based keyword router
  imported only by tests. The runtime never calls it; `TaskPlanner` always invokes the legacy
  planner with `intent="UNKNOWN"`, so its intent-specific branches were unreachable in
  production. Its shallow single-label tests were removed; the sibling `Planner`/tool tests in
  the same files still cover the planning behavior.
- Removed `Planner.plan_with_llm` — a dead LLM planning method with no runtime caller (the
  capability-catalog safety it enforced is applied by `TaskPlanner`/`TaskValidator`). Removed
  its two tests and the now-unused imports (`json`, `Optional`, `ENABLE_LLM_INTERPRETATION`,
  `safe_reasoning_call`, `PLANNABLE_CAPABILITIES`, `render_capability_catalog`).
- Retained `reasoning/interpreter.py` `SemanticInterpreter` class — dead at runtime (only
  `classify_category` is used by `brain.py`), but `tests/test_command_understanding.py` still
  validates the legacy `StructuredIntent` pipeline's detailed parameter-preservation behavior
  (tone/length/style, YouTube query cleaning, follow-up merge) that the Task-IR tests do not
  yet mirror one-to-one. Retiring it is a coordinated test migration (see ROADMAP).
- `Planner.create_plan` retained: it is the production informational fallback invoked by
  `TaskPlanner.create_plan(..., legacy_planner=...)`.

**User-visible impact.** None. No production behavior changed; the removed components were
unreachable at runtime.

**Verification.** Affected modules (`test_application_flow`, `test_named_applications`,
`test_powershell_planning`, `test_text_entry`, `test_web`, `test_command_understanding`): pass.
`unittest discover -s tests`: 1054 ran, 0 failed, 1 skipped (was 1061; −7 removed
dead-component tests). The skip is the Windows-symlink-privilege test, unrelated to planning.

## 2026-12-02 — Intent accuracy, evidence consistency, intent benchmark

**Summary.** Fixed the 3 remaining reasoning failures with generalizable semantic
improvements (no growing keyword lists, no weakened evidence policy) and added a
category-based intent regression benchmark. Full suite now green.

**Affected components & changes.**
- `reasoning/task_interpreter.py` (`_extract_entities`): a search verb that appears
  only inside the topic span ("write a poem about **search** engines", "compose an
  essay about **search** technology") was treated as the request's operation and
  cancelled the create path. The operation is now the leading verb: when an explicit
  create verb governs, a topic-internal search token no longer turns a creative task
  into a web search. A search verb before the topic connector still governs, so
  "Search for MrBeast." and "Find the latest …" are unchanged. Fixes
  `test_no_capability_is_selected_from_a_keyword_alone` and the creative category of
  the new benchmark.
- `reasoning/semantic_understanding.py`: (a) a yes/no "**did/do/does** <concrete
  subject> <verb> …?" question asserts that a specific event/action occurred, so it
  is a claim to verify, not stable knowledge — it is no longer short-circuited to
  `unnecessary` and now requires evidence (fixes
  `test_false_premise_is_checked_against_evidence`); (b) consolidated the duplicate
  `_plan_wants_research` helper to import the single authoritative definition from
  `reasoning/evidence_policy.py` (behaviorally identical; removes a drifting copy).
- `tests/test_semantic_reasoning.py`: replaced the outdated
  `test_preferred_entity_answer_discloses_missing_evidence` with
  `test_entity_question_requires_evidence_consistently`. Rationale: an entity question
  ("Who is MrBeast?") and its paraphrase "Search MrBeast." are the same request and
  must share one evidence strategy; the equivalence guarantee
  (`test_all_paraphrases_agree_on_the_evidence_strategy`) requires that strategy to be
  `required`, so the earlier `preferred` expectation was internally inconsistent. The
  replacement keeps the disclosure intent (`must_disclose_uncertainty`) and adds
  coverage that the same request is answerable when evidence is present.
- `tests/test_intent_understanding_benchmark.py` (new): category-based regression
  benchmark over creative / research / informational / factual-verification /
  context-dependent / multi-operation / ambiguous instructions, asserting structured
  properties (goal, evidence requirement, selected capabilities, planned actions)
  rather than exact strings.

**Evidence policy note.** The three-tier policy is unchanged and now consistent:
`unnecessary` (stable concepts/definitions), `preferred` (indirect "find out" requests),
`required` (current / event-result / ranking / dynamic / factual-claim questions).
No evidence requirement was weakened.

**User-visible impact.** Creative requests no longer trigger web searches for a
topic that merely contains a search word; yes/no historical claims are checked against
evidence; the suite is internally consistent.

**Verification.** `unittest discover -s tests`: 1061 ran, 0 failed, 1 skipped
(was 3 failed). `npm --prefix frontend run build`: not re-run (no frontend change).

## 2026-12-02 — Intelligence/reliability fixes: evidence fixtures + temporal clock

**Summary.** Fixed 6 of 9 pre-existing test failures at HEAD (correctness/reliability) with
small, targeted changes; no tests weakened, no production behavior loosened.

**Affected components & changes.**
- `reasoning/temporal_resolution.py`: the zero-confidence fallbacks
  (`TemporalResolution(confidence=0.0)` in `resolve`) dropped the injected
  `reference_time` and silently defaulted to the system clock. A request with no temporal
  expression of its own (e.g. "Who won the NBA Finals?") therefore got today's date instead
  of the resolved reference time, so the answer's freshness directive could mislabel a
  completed current-year event. The fallbacks now carry `reference_time=self.reference_time`,
  keeping a single temporal authority. Fixes
  `test_reasoning_behavior.test_completed_current_year_event_is_not_labeled_future`.
- `tests/test_task_pipeline_e2e.py`: the reasoning engine admits a web result only after
  fetching the page ("a successful search is not evidence"), but five fixtures faked only
  `web.search`. Added the required `web.fetch` doubles (and relaxed one `selected_tool`
  assertion to accept the fetch that produced the evidence). This completes the fixtures to
  the current contract; assertions on handoff/provenance are unchanged. Fixes the 5
  `MultiTurnOutputHandoffTests` / `test_read_only_web_search_is_served_by_the_reasoning_engine`
  failures.

**User-visible impact.** A time-sensitive answer now uses the resolved reference date in its
freshness directive (no false "future event" labeling). No other functional change.

**Verification.** `unittest discover -s tests`: 1053 ran, **3 failed, 1 skipped** (was 9
failed at HEAD; the 6 fixed are listed above). `npm --prefix frontend run build`: passes.
The 3 remaining failures are pre-existing and documented in [ROADMAP.md](ROADMAP.md).

## 2026-12-02 — Documentation system + low-risk cleanup

**Summary.** Established a living documentation system and removed verified dead/scratch files
and two code smells. No behavioral/architectural rewrite.

**Affected components.**
- Docs: added `docs/ARCHITECTURE.md`, `docs/MODULES.md`, `docs/FEATURES.md`, `docs/ROADMAP.md`,
  `docs/CHANGELOG.md`, `AGENTS.md`, `SECURITY.md`; linked them from `README.md`.
- `README.md`: corrected `WEB_RESEARCH_MAX_PAGES` default `2` -> `5`; added the Ollama
  connect/read timeout row; expanded the module map (semantic_* family, capability_planner,
  diagnostics, evidence_gate/policy, temporal_resolution, reasoning_models, session_manager,
  context_builder); noted category->file mapping and benchmark suites in Testing.
- `config.py`: removed the duplicate `REASONING_TIMEOUT_SECONDS` definition (kept the single
  definition in the Ollama/LLM section).
- `knowledge_search.py`: removed the hardcoded personal-name query-expansion entries
  (`leonilo`/`lagman`) from the general `EXPANSION_GROUPS` map.
- Removed 16 scratch/debug scripts from `scripts/` (`check_wiki*.py`, `check_search.py`,
  `debug_*.py`, `_probe*.py`) that hardcoded a single Wikipedia/NBA-Finals workflow, plus 10
  committed pytest output artifacts and one corrupted shell-capture file at the repo root. Kept
  `scripts/smoke_conversation.py` and `scripts/smoke_reasoning.py`.
- Removed the empty `project_documentation/` scaffold (untracked, no git effect).

**User-visible impact.** None functional. Documentation is now accurate and discoverable; the
repo root and `scripts/` are clean of scratch artifacts.

**Verification.** See the final report for the full `unittest` run on this revision. No live
Ollama/network/GUI tests were run.

## Earlier

See [CLEANUP_REPORT.md](../CLEANUP_REPORT.md) for the prior cleanup pass (dead-module removal,
import cleanup, deleted-document indexing fix, approval/verification notes).