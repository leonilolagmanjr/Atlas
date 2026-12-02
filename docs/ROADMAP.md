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

## Recommended next engineering step

Remove the remaining dead/test-only planning code (`reasoning/interpreter.py` `SemanticInterpreter`,
`intent_classifier.py` `IntentClassifier`, `Planner.plan_with_llm`) after confirming no external
callers and updating their tests, so the Task-IR interpreter/validator/planner is the single
planning path. This is a coordinated change (touches several test files) and is intentionally not
bundled with the low-risk cleanup above.