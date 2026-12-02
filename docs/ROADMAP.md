# Atlas Roadmap

Derived from the root [README.md](../README.md) "Roadmap" section (the authority). Priority
order emphasizes reliability before broader autonomy. Items are future work, not release
promises or evidence of implemented capability.

1. **Serialize approval/resume atomically** through the execution queue. Approval grants are
   already bound to exact planned step arguments, so changed recovery arguments require
   reapproval.
2. **Complete planning correctness**: dependency-cycle validation, order-independent reference
   checks, generic output resolution, and recovery-state correctness. Add independent effect
   observations for file/application actions and stronger source/answer verification; test
   ambiguous targets and failed recovery honestly.
3. **Close the last cancellation gap**: cancellation already travels end-to-end; what remains is
   isolating potentially blocking model/PDF/tool work where hard deadlines are needed, and adding
   durable live checkpoints without silently replaying effects.
4. **Harden web connection resolution/proxy handling**, source trust and provenance, and expand
   regression coverage for hostile/unavailable sources and platform boundaries.
5. **Improve semantic source/action composition** within supported capabilities, retrieval
   evaluation against representative PDFs, and live model/provider compatibility checks.
6. **Add bounded Files/Knowledge APIs and validated Settings.** Conversation streaming is already
   implemented, so the event model is in place for further streaming work.
7. **Extend long-term memory**: retention/pruning APIs for experience memory and evaluation-driven
   reasoning-policy promotion with an explicit accept/reject gate.
8. **Extend the local vision layer**: broader element perception (UIA depth/patterns for browsers),
   multi-monitor and DPI handling, region-selective OCR tuning, stronger visual effect verification.
9. **Consider controlled downloads/package installation and dedicated browser automation** only
   behind explicit permissions, stronger validation/isolation, and effect verification. Later:
   voice, coding integrations, specialist agents, scheduling, long-running projects.

## Completed follow-ups (from prior cleanup)

- Dead scratch scripts and committed test-run artifacts removed from `scripts/` and the repo root
  (see [CHANGELOG.md](CHANGELOG.md)).
- Documentation system established under `docs/` with `AGENTS.md` and `SECURITY.md`; README
  configuration/module-map drift corrected.

## Resolved (2026-12-02)

The 3 pre-existing reasoning failures at `91eb42b` are fixed, and the legacy `StructuredIntent`
planning/interpretation path is retired; `unittest discover -s tests` is now 1113 ran / 0 failed /
4 skipped (1 symlink privilege + 3 live tests gated off). See [CHANGELOG.md](CHANGELOG.md):

1. `test_no_capability_is_selected_from_a_keyword_alone` — a topic-internal search verb
   ("…about **search** engines") no longer overrides an explicit create operation in
   `task_interpreter._extract_entities`.
2. `test_preferred_entity_answer_discloses_missing_evidence` — replaced by
   `test_entity_question_requires_evidence_consistently`; the entity question and its
   "Search …" paraphrase now share the required strategy, which is what the paraphrase
   equivalence guarantee demands (the old `preferred` expectation was inconsistent).
3. `test_false_premise_is_checked_against_evidence` — a yes/no "did/do/does …" claim with
   a concrete subject is no longer treated as stable knowledge, so it requires evidence.

## Recommended next engineering step

Phases 6–16 are complete: filesystem effects are verified on disk,
`applications.write_text` is `unverified` without a read-back and is read back
before any retry, tool calls are bounded by `TOOL_TIMEOUT_SECONDS`, an uncertain
non-idempotent action is never repeated, background workers are capped and
overlapping same-capability calls are refused, answers preserve the user's
language and get a deterministic claim-support note, an interpretation benchmark
guards semantic distinctions/constraints/entities, market-dependent
recommendations require evidence, multi-part requests are decomposed and each part
researched with coverage disclosure, retrieved sources are scored on distinct
semantic relevance signals (subject / requested-information / evidence) with
subject-gated requirement coverage, evidence is organized for synthesis (page over
snippet, syndicated copies collapsed) and claims are classified into support states
(supported / partial / contradicted / unsupported / insufficient) with general
contradiction detection and deterministic correction of contradicted values, and the filesystem/Ollama/web
integrations are verified live. Remaining reliability work is documented rather
than built:
the Conversation/Research duplicate-output
ownership fix, a per-tool *interruption* (a timed-out synchronous tool keeps running
in the background), and live GUI launch/text-entry verification (manual-only here
to avoid disturbing the desktop).
The legacy `StructuredIntent` path is fully retired
(2026-12-02): the `SemanticInterpreter` class, `Planner.create_plan(structured=...)`,
`brain._structured_view`, the `StructuredIntent` model, and
`ExecutionContext.structured_intent` are all removed. `classify_category`,
`diagnostics.record_intent`, and `recovery` now consume the Task-IR `Task`
directly, and `tests/test_command_understanding.py` exercises the Task-IR path. No
further cleanup is required for that migration.