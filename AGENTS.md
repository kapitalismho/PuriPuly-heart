## General

- Add code comments only when explicitly requested.
- Give every piece of state one owner. Prefer a design in which a mistake cannot be written over code that checks for it.
- Check outside data once, where it enters, and trust it inside.
- Do not modify README files, `docs/architecture.md`, `PRIVACY.md`, `CONTRIBUTING.md`, `docs/cli.md`, `docs/verification.md`, `docs/vrchat-osc.md`, or `.github/release-template.md` unless explicitly requested. Report resulting drift by file and mismatch.
- [Architecture](docs/architecture.md) maps symptoms to the components that own the result.

## Verification

- A product behavior change requires observing that behavior in the running app. Choose the smallest path that reaches the promised result. Prefer the [CLI](docs/cli.md) for control; observe presentation and exercise interactions on the affected surface. Missing access leaves that claim unverified.
- [Verification](docs/verification.md) maps inputs to observations and their limits. For isolated Windows GUI checks use its [child-process launch](docs/verification.md#isolated-windows-gui-from-an-agent); a named service waiting for readiness can hang.
- Protect against meaningful failures with the cheapest evidence that can show them: types, then a model of event order, then a code test. None replaces product observation. For comparisons, expand only when the result could change a decision.

## Shared work context

- Use this GitHub repository (issues, PRs, Project) as the shared knowledge base; read the current issue and governing decisions before acting, and preserve scope and exclusions.
- Narrow current work with Issue Types, area labels, and the [Project queue](https://github.com/users/kapitalismho/projects/2/views/8) ([README](https://github.com/users/kapitalismho/projects/2/views/8?pane=info)); membership is not authorization.
- For prior decisions, search open and closed issues (lexical for names/errors, hybrid for symptoms) and confirm in the source thread; older work may lack current metadata.
- Publish GitHub updates in English without sensitive data, keeping decisions, verification scenarios, and results on their issue or PR. Fix inaccurate guidance in unprotected docs.
