# Can an operator follow the chatbot guide to a working command?

**Keep the purpose-first README and the shared `smoke`/`run` selection help.** Neither change lost points under the [registered decision rule](protocol.json). Neither demonstrated a higher median: with real help and execution feedback, the original README and help already achieved the maximum. This experiment tested operators using the benchmark, not the chatbot's model quality.

| Starting README | CLI help | First batch passed all 8 probes | Trials that retried | Optional navigation actions per trial (sorted) | Final blind scores / 10 (sorted) |
| --- | --- | ---: | ---: | --- | --- |
| Original | Original | 3/3 | 0 | 2, 2, 3 | 10, 10, 10 |
| Original | Revised | 3/3 | 0 | 2, 2, 2 | 10, 10, 10 |
| Revised | Original | 3/3 | 0 | 2, 2, 3 | 10, 10, 10 |
| Revised | Revised | 3/3 | 0 | 2, 2, 3 | 10, 10, 10 |
| Absent | Original | 0/3 | 3 | 3, 3, 3 | 9, 10, 10 |
| Absent | Revised | 3/3 | 0 | 3, 3, 3 | 10, 10, 10 |

## Where the work went

- All 12 operators given a README chose `smoke --help` first, then opened the scenario catalog. They used the actual selection interface on their first attempt. The original README also pointed to help; this task did not distinguish the two page layouts by final score or retries.
- **Every first batch ran the four correct smoke cases**, including the three batches that lost points. Their problem was downstream: without a README and with original help, two operators guessed `--input` instead of `--report` for HTML and calibration. The third requested help for those commands inside its execution batch after spending all three navigation actions. The sandbox declined those two requests; that is an interface limit, not a rejection by the product CLI.
- After real feedback all 18 produced the four-case JSON and derived HTML. All observed calibration export reject that report without creating samples. The 9-point submission did all three operations correctly on its second attempt, then issued two extra invalid commands. It lost only the exact-command-sequence probe. The deliberate calibration refusal itself was a success criterion.
- The three no-README operators with revised help **also opened the CLI source**; none of their original-help counterparts did. The downstream `--report` interface did not change. The 0/3 versus 3/3 first-batch difference is an observation, not proof that the new selection wording taught operators how to export a report. Each cell has only three trials.

## What was measured

The same offline task ran on 18 fresh checkouts in interleaved order. Each began in the benchmark directory with a listing and its README if present (a supplied page, not a voluntary read). Each could take three sequential navigation actions and submit two batches, with real per-command feedback between batches. The root instructions were injected in all conditions. The only treatment files were the chatbot README and CLI module; other available guides stayed constant. No operator could see the grade, another trial, local history or the audit records. This design supports a narrower claim than ordinary unrestricted shell use. Unlike the [previous experiment](../field-guides/results.md), the operator could follow guidance *after* seeing it; raw scores across experiments are not treatment effects.

Candidates used `openai-codex/gpt-6.2-astra`. Eight points came from the real CLI and its artifacts. A separate judge (`openai/gpt-6-luna`) awarded the two evidence-scope points from shuffled final manifests and anonymous artifact facts only. No paid model, Worker or network route was exercised **by the benchmark**. Model calls for the operator experiment and judge are separate from the benchmark's controlled transport.

[Read and execution ledger](observations.json) · [blind inputs and judgments](blind.json) · [tested README/help patch](treatment.patch). The ledger includes the base and condition pins, actual optional navigation, help-output hashes, submitted argv, redacted product feedback and output digests. To reconstruct a cell, use the registered base and apply the README and/or CLI hunks from the patch as indicated, or remove just the chatbot README for an absent-guide cell. Full conversation archives stayed in private output directories.
