## Working here

- Add code comments only when explicitly requested.
- Change README files, `docs/architecture.md`, `docs/cli.md`, `docs/verification.md`, `docs/vrchat-osc.md`, `PRIVACY.md`, `.github/CONTRIBUTING.md` or `.github/release-template.md` only on explicit request. Otherwise report drift by file and mismatch. Correct inaccurate guidance in unprotected docs.

## Verification

- Use the cheapest protection that catches a meaningful failure: the compiler, Quint for event order, or a code test. These are not required steps for every change.
- For product changes, the fourth layer is essential: operate the running app yourself and observe the promised result. Prefer the [CLI](docs/cli.md) for control. Check appearance and interactions on the affected surface. What you cannot observe remains unverified.
- [Architecture](docs/architecture.md) maps symptoms to responsibilities. [Verification](docs/verification.md) covers isolation, inputs and what each observation proves. Expand comparisons only when the result could change a decision.

## Shared knowledge

- GitHub is the shared knowledge base. Record decisions, reasons and results on the issue or PR; guides keep only what outlasts them.
- Read the current GitHub issue and governing decisions. Preserve scope and exclusions. Issue Types, area labels and the [Project queue](https://github.com/users/kapitalismho/projects/2/views/8) narrow current work; membership is not authorization.
- Search open and closed issues for prior decisions (lexical for names or errors, hybrid for symptoms). Confirm them in the original thread; older work may lack current metadata.
- When sources disagree, code shows what happens now and the owner's latest decision says what should. Report the conflict.
- Publish GitHub updates in English without sensitive data.
