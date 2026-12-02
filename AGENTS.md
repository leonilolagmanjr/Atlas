# AGENTS.md — Instructions for Coding Agents

Atlas is an existing, mature local-first Python assistant. You are improving it, not rewriting
it. Follow these rules on every task.

## Read first

1. Read [README.md](README.md) — it is the **authority** for architecture, configuration,
   features, testing, and roadmap.
2. Read the relevant `docs/` file: [ARCHITECTURE.md](docs/ARCHITECTURE.md),
   [MODULES.md](docs/MODULES.md), [FEATURES.md](docs/FEATURES.md), [ROADMAP.md](docs/ROADMAP.md).
3. Inspect the **actual implementation** before changing anything. The code is the source of
   truth; docs must describe the resulting code, not intentions.

## Architectural ownership (do not violate)

There is exactly one execution path and one permission gate:

```text
Conversation Runtime -> Brain -> SemanticTaskInterpreter -> Intent Engine
  -> TaskValidator -> TaskPlanner -> ReasoningEngine (answer) OR Executor (act)
  -> ToolRouter -> PermissionEngine -> registered tool -> verifier/recovery
```

- Do not create a second conversation engine, planner, capability registry, or permission system.
- Do not put subprocess execution in the interpreter, source selector, or frontend.
- Do not replace semantic reasoning with giant keyword routers or hardcoded workflows.
- Keep new capabilities behind existing tool contracts.
- Preserve public interfaces unless a change is necessary and its impact is understood.

## Change discipline

- Make the **smallest effective** change. Prefer existing patterns and reusable implementations.
- Do not add dependencies without justification. Do not add abstractions without a demonstrated need.
- Do not merge functions that only share a name — confirm behavior is genuinely equivalent first.
- Do not remove working functionality to reduce file count.
- Preserve unrelated user changes; never overwrite existing work.
- Do not combine unrelated architectural changes into one large modification.

## Verification (required)

Run from the repository root after changes:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
npm --prefix frontend run build
```

- Report **actual** results (pass/fail/skip counts). Never claim a feature works without
  verification. Do not describe a build as a lint run (there is no Python lint/typecheck command).
- Do not delete or weaken tests to make the suite pass.
- Do not run live mutating app/file tests without explicit approval.

## Documentation synchronization (mandatory)

Before completing any meaningful change, ask: does it affect a documented feature, architecture or
module responsibility, installation/dependencies/usage, known limitations, or the roadmap/changelog?
Update every affected document (README and the relevant `docs/` file). A change is not complete
until its documentation is synchronized. Record completed work in
[docs/CHANGELOG.md](docs/CHANGELOG.md); never record proposed work as done.

## Reporting

For each finding or change, be able to state: Issue, Evidence (file:line), Impact, Proposed change,
Risk, Verification, Status. Distinguish verified problems from potential ones.