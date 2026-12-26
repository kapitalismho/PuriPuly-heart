# Puri conversation benchmark

From the repository root, `uv run --locked python -m benchmarks.chatbot --help` lists the modes. Build the [release core](../../docs/verification.md#running-from-source) first or pass `--core <path>` before the subcommand. Even a synthetic run can write a full conversation archive. Use a private output directory outside the checkout.

## Controlled smoke

`smoke` runs the core's conversation, context and tools against controlled responses. Without `--relay` it needs no Worker or live credentials. A completed smoke with `live_pass=false` can establish correct tool behavior, not the quality of a model or an effect on the [running app](../../docs/verification.md#choosing-an-observation).

## Live evaluation

- Use benchmark-only ChatGPT sign-in and `--subscription-only` for live `probe`, `run` and `calibration-rejudge`. If subscription access fails, stop. Do not substitute API-key billing or put credentials in arguments or reports.
- `--isolated-staging` means separate Broker and Relay endpoints, installation and token authority, databases, storage and support destination. Use synthetic state, never a user's profile.
- Match the [trusted context](relay_context.py) to the exact emitted [Relay](../../services/agent-relay/README.md) bundle. The [offline exporter](../../services/agent-relay/operations/export-context.mjs) observes requests from that bundle. A source revision or a local export alone does not identify the deployed code.

## Calibration

Freeze the first 20 eligible conversations once. Preserve their IDs and digests. Compare against actual owner judgments for the current criteria; never infer missing verdicts or change the sample to improve agreement. Rejudge into a separate file and compare those new verdicts against the same sample.

Keep blocked calibration, failed attempts and missing prerequisites in the result. A rendered report does not upgrade the evidence behind it.
