# Atlas Testing

Companion to the root [README.md](../README.md) "Testing" section (the authority).

## Commands

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm --prefix frontend run build
```

Behavioral evaluation (pytest module, not run by `unittest discover`):

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation/test_evaluation.py -v
$env:ATLAS_EVAL_LIVE='1'   # add live local-model/network cases
```

## Current status (this revision)

- `unittest discover -s tests`: **1113 ran, 0 failed, 4 skipped.**
- Live integration (real services), excluded from the default run and enabled with
  `ATLAS_LIVE_INTEGRATION=1`: `tests/test_live_integration.py` (Ollama `qwen2.5:7b`
  inference, live `web.search`, live `web.fetch`) — **3 ran, 0 failed** on this
  machine. `tests/test_live_filesystem_integration.py` runs by default (safe temp
  directory) — **6 ran, 0 failed**.
- `npm --prefix frontend run build` (`tsc -b && vite build`): **passes** (no frontend change
  since the last build; re-run if the frontend is touched).
- The 3 reasoning failures present at `91eb42b` are fixed (see [CHANGELOG.md](CHANGELOG.md)).
- The 4 skips are: `test_computer_tools.test_root_checks_resolved_search_candidates_and_symlinks`
  (Windows symlink privilege, WinError 1314; unrelated to planning) and the 3
  `tests/test_live_integration.py` tests, which are gated off unless
  `ATLAS_LIVE_INTEGRATION=1` so the default run stays fast and reliable.
- `tests/test_intent_understanding_benchmark.py` is a category-based intent regression
  benchmark (creative / research / informational / factual-verification / context-dependent /
  multi-operation / ambiguous), asserting structured decisions rather than exact strings.

## What the suite covers

Component and contract coverage across: semantic Task/source fields; topic decomposition and
query normalization; Intent Engine 2.0 and reference resolution; registry-derived capability
availability; task validation/planning; reasoning source routing, evidence gating, budgets and
cancellation; general/current/local-file/system/memory routing; content formatting and
destination rendering; bounded filesystem/PDF tools; permissions/pause-resume/recovery; web
content extraction and task-aware retrieval; API contracts and sanitized telemetry; local
vision perception and interaction; conversation persistence/runtime/API; streaming provider
contract; attachments; cancellation and live events; experience memory; and application/folder
natural-language handling.

Most contract tests use fakes/mocks; a passing suite does not prove live model quality, web
freshness, OCR/VLM accuracy, or independently verified computer effects. Do not weaken or
delete tests to make the suite pass; fix the code or the fixture to match the real contract.

Execution verification is covered by `tests/test_verifier.py` (verified / unverified /
failed contracts, including real filesystem existence evidence and the write_text
no-read-back case) and `tests/test_computer_tools.py`
(`FilesystemVerificationTests`: a real write is verified on disk with content match).
Bounded execution and retry safety are covered by `tests/test_tool_timeouts.py`
(per-tool timeout, per-capability override, timeout propagation through the Executor,
timeout-then-cancellation, and refusal to repeat an uncertain non-idempotent write).
Phase 9 adds `tests/test_write_text_readback.py` (read-back-before-retry: present →
no retry, absent → safe retry, unknown/error → refuse) and
`tests/test_answer_language.py` (answer prompts preserve the user's language).
Phase 10 adds `tests/test_claim_verification.py` (deterministic proper-noun
claim-support: supported, unsupported, mixed, stopword-ignored, empty).
Phase 11 extends `tests/test_intent_understanding_benchmark.py` with
`SemanticDistinctionTests` (comparison/explanation/recommendation),
`ConstraintPreservationTests` (exclusion + quantity survive into the query), and
`EntityUnderstandingTests` (follow-up subject replacement). Phase 12 adds
`RecommendationEvidenceTests` (general advice stays local; product/current-market/
personalized/budget recommendations require evidence; comparison/explanation/action
are not recommendations). Phase 13 adds `tests/test_requirements.py`
(decomposition of single vs. multi-part requests; per-requirement query coverage;
`covered_by` term matching; integrated `_gather_web` coverage). Phase 14 adds
`tests/test_relevance.py` (semantic vs. lexical similarity, subject-mismatch and
off-topic rejection, short-but-relevant admission, and subject-gated
`covered_by`).

Phase 15 adds `tests/test_research_synthesis.py`, a deterministic research
benchmark: subject preservation (NBA Finals with dictionary/currency results,
follow-up, Bart Simpson), search relevance, evidence organization (snippet/page
dedupe, syndicated collapse), claim support states, temporal query building,
multi-part coverage, and original cited synthesis.

Phase 16 adds `tests/test_claim_verification_advanced.py` (35 tests): claim
extraction (ordinary/compound/negated/relation), source-tagged evidence matching,
five support states, general contradiction detection (dates/numbers/results/roles/
negation) with legitimate differences preserved, source reliability, claim-level
citation attribution, deterministic answer correction with one re-verification, and
the required regression scenarios (Bart Simpson, conflicting results/statistics,
unsupported relationships, mixed accuracy, citation mismatch).

## Manual smoke

`scripts/smoke_conversation.py` drives a live conversation through the real app (temporary
store; no machine mutation). `scripts/smoke_reasoning.py` is the offline reasoning smoke test.
Do not run live mutating app/file tests without explicit approval.