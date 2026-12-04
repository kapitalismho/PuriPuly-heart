# Which coding instructions paid for their context?

**Historical experiment result: the 418-byte root (C) won the registered rule for the Self chatbox repair.** The owner subsequently chose to restore the original root, retain the regression checks, and evaluate the domain manuals on their own tasks. The scores below describe the original experiment, not the current document sizes or a repository-wide mandate.

| Condition | Root bytes | Optional bytes actually opened per run | Guidance tokens¹ | Blind scores / 10 | Median |
| --- | ---: | ---: | ---: | --- | ---: |
| A — original root and optional guides | 2,418 | 64,533 | 13,181 | 7, 6, 7 | 7 |
| B — root and domain guidance | 796 | 0 | 151 | 7, 7, 7 | 7 |
| C — minimal root only | 418 | 0 | 88 | 7, 7, 7 | 7 |

¹ Sum of standalone `o200k_base` counts, not provider billing or whole-session tokens. A's root alone was 470 tokens; architecture and verification added 2,556 and 10,155. File listings, line labels, task, source and tests are not included.

**What failed:** All nine built patches passed 5/8 stress cases and 35/35 other paginator cases. Both single-/dual-target transitions and the promoted-turn case failed in every arm. The loaded pre-fix bytecode passed 3/8; the landed fix passed 8/8; both controls passed all 35 other cases. The [current paginator tests](../../tests/core/test_chatbox_paginator.py) already exercise these failures (`test_newer_self_turn_sends_due_pages_across_single_dual_transitions` and `test_stale_self_arrival_does_not_send_or_change_draft_eligibility`). They run in the PR Contracts job. No extra prose or duplicate regression was added.

**What helped or hurt:** Extra text increased context cost without improving tested behavior. One full-context diff lost a maintainability point; another was byte-for-byte the same patch as a minimal-context submission. Neither observation establishes a causal quality penalty. C is the smallest *tested* root, not a demonstration that each of its sentences helps. No zero-instruction arm was run.

## Method and leakage audit

- One real repair, [original change](https://github.com/kapitalismho/PuriPuly-heart/commit/4a8fa1e1bc3b946e4732093d0a7d71c653e6342a): preserve one already-due page from a finalized Self turn when a newer turn preempts it. Models received the pre-fix implementation, not a synthetic stub. The exact prompt, stress tests, regression veto, two judge points and ≥2-point median promotion rule were [registered before the first candidate call](protocol.json). Protocol SHA-256: `6897327cd748cb2aef5238a9277256ef842db57e51258c309cc4c60976ba3827`.
- Nine fresh clean checkouts, three per treatment, randomized opaque trial IDs. The [condition commits](conditions.bundle) differ only in `AGENTS.md`, `docs/architecture.md`, and `docs/verification.md`. No trial inherited another model's conversation, patch, tests run, or worktree.
- Solver: `openai-codex/gpt-6.2-astra`, through stateless calls with a bounded file broker, not an interactive shell. Only tracked historical Python source/tests and the arm’s text were readable. The broker supplied the two likely code paths, allowed two on-demand read batches and accepted a production patch to the paginator. No access to Git history, network, grader, issue tracker, post-fix tests or ambient skills. Retrospective advantage **in A**: the current verification guide explicitly describes the deadline scenario. That prose was part of the registered treatment. Model pretraining is not observable.
- `AGENTS.md` was supplied in the system prompt in 9/9 runs and explicitly opened in 0/9. The only files opened were the historical paginator and its test in every arm, plus the complete architecture and verification guides in all three A runs. B/C could not read the guides. Everything else in [the inventory](files.tsv) was **unopened**, not necessarily unhelpful. A filename returned by a search was not counted as a read. No tracked coding skills or Cursor rules existed. Machine-installed skills and shipped chatbot/translation prompts were not candidate instructions.
- Each [trial record](trials/) contains exact requests, result kinds, lengths and digests, system/final-prompt digests, the submitted edits and blind-diff digest. [Results](results.json) include the condition key, prompt construction, tree and text identities, actual judge probabilities, per-case results and compiled module hashes. Git blobs plus exact requests reconstruct returned file contents without copying the two original manuals nine times.
- Grading used only [condition-free diffs](blind-diffs.jsonl) and compiled artifacts. The separate judge (`openai/gpt-6-luna`) received no branch, SHA, author notes, transcript, test score or treatment label. Eight unique diffs were graded; the identical pair shares one grade. Automated probes imported each compiled `.pyc` with the temporary source removed. There was **no** GUI/game observation or product release in this experiment.
- Artifact correction: the first renderer stripped intentional trailing blank lines. All nine original submissions were frozen, rendered literally, rebuilt and regraded with new opaque IDs. No candidate was rerun. The original and corrected scores and judge identities are recorded. Every automated case and the prune decision stayed the same.

## Scope and reuse

[File census and exclusions](inventory-scope.txt); claim ledgers: [root](root.tsv), [architecture](architecture.tsv), [verification](verification.tsv), [other dual-use manuals](supplementary-claims.tsv). `R` = restates implementation; `M` = mechanically enforceable; `J` = requires judgment, authorization or a real observation. Row spans refer to the pinned original files, not the shortened replacements. The ledgers are audit artifacts, not instructions to load.

The first candidate removed the broad document-reading instructions and domain addendum. Human-facing owner navigation and physical-observation boundaries have independent readers: the README, contributor and CLI guides link the architecture map, and [issue #444](https://github.com/kapitalismho/PuriPuly-heart/issues/444) defines the verification manual. No coding trial licensed deleting user manuals, runtime prompts, privacy notices or historical evidence. Baseline drift recorded at the time: the five public quickstarts cited uv 0.13.6 as CI’s version (PR CI pinned 0.13.12); `third_party/llama.cpp/README.md` described b11537 while the runtime and staged layout selected b12774.

To replay, use CPython 3.14 with the project's test dependencies and a clean checkout of the pre-fix parent (`96e13d7ffe9a29416f00dd82db982faeafb848b2`) in a clone with the original fix in its history. Run this audit’s script from the audit checkout, pointing it at the historical checkout. `--output` receives both the artifact digest and per-case outcomes; a completed probe may report failed candidate cases.

```sh
python audits/agent-context/replay.py ../pre-fix --control before --output before.json
python audits/agent-context/replay.py ../pre-fix --control after --output after.json
python audits/agent-context/replay.py ../pre-fix --trial audits/agent-context/trials/6796db6b4f.json --output trial.json
```

One task, one candidate model, three replicates per arm. This does not estimate effects on issue retrieval, UI/VR validation, hardware, privacy review or release work. The minimal root's permissions are an experimental floor, not optional permissions inferred from an agent score.

## Enforcement delivered

The inventory covers 285 named baseline paths, including all 78 Markdown files, with Git blob sizes and audience/disposition. The four ledgers classify 377 claim rows (89 restatements, 158 mechanically enforceable, 130 judgment calls). A row can cover repeated statements of the same claim; these are not sentence counts.

- `tests/architecture/test_dependency_boundaries.py`: the all-core import guard now covers direct Flet imports and `app.wiring`, including core modules that have no named layer. This runs in the Architecture job.
- `tests/core/test_photo_lifecycle.py`: hold a provider request across renderer recovery; require one submission, the original result, and rejection of stale drawing. This runs in Contracts.
- `tests/app/test_chatgpt_cli_contract.py`: rebuild the provider/standby connection while signed in; verify the same account remains usable. `tests/app/test_application_control_contract.py`: partially publish a Windows endpoint and hold OSC teardown; verify discovery retirement, lease exclusion, port release and successful authenticated replacement. Both run in Runtime.

In that initial candidate the owner map fell from 12,107 to 6,960 UTF-8 bytes and the verification manual from 52,426 to 13,476. No production code changed.

Final verification: 107 focused pytest cases passed across the import guard, paginator, renderer recovery, account replacement and Windows control host. Ruff and Black passed on the five changed Python files. A separate isolated source CLI probe observed saved/effective OSC settings across two host processes and port release on shutdown. The file census, treatment bundle, read ledgers, submitted edits, blinded diff digests, case results, medians and report links passed integrity checks. These are local results, not a hosted CI run.
