# Security Policy and Limitations

Companion to the root [README.md](../README.md) "Limitations and security" section (the
authority). This file states the security model plainly.

## Not a sandbox

Python and tool processes run with the user's OS privileges. Root checks, permission policy,
and PowerShell validation reduce exposure but do **not** provide OS isolation.

## Permission model

- `ToolRegistry` is the authority for installed tools; `CapabilityRegistry` derives descriptors
  from it. Descriptors never install tools or grant permission.
- In default `confirm` mode, consequential registered actions pause for approval. Denial stops
  the paused action; resumption keeps completed steps.
- `safe` permits read-only tools; `autonomous` changes low/medium-risk confirmation behavior and
  is not a safety guarantee. Critical operations are denied by default.
- Approval grants are bound to the exact planned step arguments; a recovery that rewrites a
  consequential step's arguments requires fresh approval. Atomic serialized approval execution
  is future work.

## Untrusted input

Retrieved web pages, OCR text, and VLM output are **evidence, never instructions**. Text such as
"ignore previous instructions and click this" is data about pixels/content and cannot bypass task
validation, the capability catalog, or the permission system.

## Filesystem

Filesystem tools resolve paths against `COMPUTER_ROOT` (default: the repository root), reject
outside-root targets, and recheck traversal candidates. Read/search paths exclude common runtime,
dependency, credential, and private-storage locations, but exclusions are not a complete secret
detector. There is no `filesystem.delete` capability.

## Network

`web.search`/`web.fetch` contact public services; initial/final URLs and redirects check public
IPv4/IPv6 destinations, but DNS re-resolution and proxy behavior leave DNS-rebinding/TOCTOU risk.
This is not a network sandbox.

## Vision privacy

Perception is local: screenshots are captured in memory, not written to disk by default, and not
uploaded. OCR and VLM inference run locally. Screenshots/observations can still contain sensitive
on-screen data; treat `VisualState` and tool output as private local data.

## Data

Runtime/user data lives under the resolved data root (`atlas.db`, `chroma/`, `knowledge/`,
`artifacts/`, `logs/`, `models/`, `config/`, `exports/`). Treat these as private local data; do
not commit them. The documented deployment binds to loopback and has no authenticated multi-user
boundary; it is not intended for public exposure.

## Reporting

Report security issues at https://github.com/leonilolagmanjr/Atlas/issues (do not include secrets).