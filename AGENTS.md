## General

- Code comments are added only when explicitly requested.
- Do not modify README files, architecture.md, PRIVACY.md, CONTRIBUTING.md, `docs/cli.md`, `docs/vrchat-osc.md`, or `.github/release-template.md` unless explicitly requested. Report resulting drift by file and mismatch.
- Use `docs/architecture.md` as the system map.
- When reporting to the user, explain the key points directly in language that is easy to understand. Include user-visible changes.

## Verification

- Product behavior: prioritize observed results in the running app. Compose the smallest relevant path from `docs/verification.md`; follow its setup and evidence boundaries.
- Prefer the [CLI](docs/cli.md) for operating the app, even while watching results in the GUI; operate the GUI when the CLI cannot establish the claim.
- For isolated Windows GUI checks, follow the [child-process launch procedure](docs/verification.md#isolated-windows-gui-from-an-agent): use `subprocess.Popen` in a persistent Python cell, not a named `bash` service with `ready`. Check readiness with a bounded `app status` against the same disposable profile and config.
- Code tests: reuse or add checks that cheaply and repeatedly catch meaningful failures or protect required invariants. Test observable contracts, not implementation details.
- This priority is not an execution order. Use proportionate checks; narrower evidence can establish narrow internal claims. Confirm execution, address failures, and briefly report results and meaningful gaps.
- Update `docs/verification.md` when reusable paths, entrypoints, inputs, prerequisites, expected observations, or evidence boundaries change. Restoring documented behavior alone does not require a new example.

## Shared work context

- Read the current issue and governing decisions before work or GitHub updates; preserve scope and exclusions.
- For current work, issue Types and area labels narrow the search. The [Project work queue](https://github.com/users/kapitalismho/projects/2/views/8) shows priority, severity, effort and stage; its [README](https://github.com/users/kapitalismho/projects/2/views/8?pane=info) defines them. Queue membership does not authorize implementation.
- For prior decisions, search open and closed issues: use lexical search for exact names or errors and GitHub hybrid search when only the symptom is known. Older issues may lack current labels or Types; confirm the decision in the original discussion or linked evidence.
- Keep shared knowledge useful without the original conversation: update the relevant explanation and link durable evidence. Publish GitHub updates in English, with results, limits and next steps; leave out sensitive information.

## Experimentation

- Use the smallest probe that informs the engineering decision. Expand only when a plausible result could change it; name the uncertainty and affected decision.
