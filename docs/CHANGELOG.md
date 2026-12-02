# Changelog

Record of meaningful completed changes. Newest first. Each entry: date, summary, affected
components, user-visible impact, and verification performed. Proposed work is not recorded here.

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