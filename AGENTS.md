## General

- Add code comments only when explicitly requested.
- Do not modify README files, `docs/architecture.md`, `PRIVACY.md`, `CONTRIBUTING.md`, `docs/cli.md`, `docs/vrchat-osc.md`, or `.github/release-template.md` unless explicitly requested. Report resulting drift by file and mismatch.
- [Architecture](docs/architecture.md) maps symptoms to the components that own the result.

## Verification

- A product behavior change requires observing that behavior in the running app. Choose the smallest path that reaches the promised result. Prefer the [CLI](docs/cli.md) for control; observe presentation and exercise interactions on the affected surface. Missing access leaves that claim unverified.
- [Verification](docs/verification.md) maps inputs to observations and their limits. For isolated Windows GUI checks use its [child-process launch](docs/verification.md#isolated-windows-gui-from-an-agent); a named service waiting for readiness can hang.
- Use code tests for repeatable protection against meaningful failures, not as a substitute for product observation. For comparisons, expand only when the result could change a decision.

## Shared work context

- Read the current issue and governing decisions before work or GitHub updates. Preserve scope and exclusions.
- Issue Types and area labels narrow current work. The [Project queue](https://github.com/users/kapitalismho/projects/2/views/8) shows priority, severity, effort and stage; its [README](https://github.com/users/kapitalismho/projects/2/views/8?pane=info) defines them. Membership is not authorization.
- For prior decisions, search open and closed issues: lexical for names or errors, GitHub hybrid for symptoms. Older work may lack today's metadata. Confirm the decision in the original discussion or evidence.
- Publish GitHub updates in English without sensitive data. Keep decisions and results with their issue or PR. Correct the existing guide when its interface, prerequisites or evidence boundaries change; link the evidence rather than adding a case history.
