# Agent Relay

Relay turns authenticated requests into model calls. The [app](../../docs/architecture.md#actions-and-consent) controls what context it discloses, what the user approves and what actually changes. [Broker](../broker/README.md) authenticates the installation, including on loopback.

## Contracts

[Instructions](prompts/agent/) and [supported protocols](src/contracts.ts) ship with the Worker. Deploy support for a new protocol before distributing its client; retain contracts for supported older clients. The oldest supported app is 2.14.0, with Puri protocol 10 and photo protocol 2.

The [core exports](../../src/puripuly_heart/core/crates/app/src/contract.rs) the app's tools, context modules and photo contract. Run `PuriPulyHeartCore.exe write-relay-contract <existing-directory>` from a matching build. Compare against [src](src/) in a separate directory before replacing tracked artifacts. Regeneration alone doesn't update a running Worker.

## Local verification

Use [isolated Workers](../README.md#local-verification), local D1 with [Relay migrations](migrations/) and a shared test `PURI_TOKEN_SECRET`. Only a debug core accepts plain HTTP on loopback. `PURIPULY_AGENT_BROKER_URL` and `PURIPULY_AGENT_RELAY_URL` redirect Puri, not managed issuance; point the profile's Broker setting at the isolated Broker too. Local requests with real provider keys can cost money.

The [admission model](spec/admission.qnt) covers slots, fallbacks and usage records when requests overlap or are cancelled. With `quint` on `PATH`, the test suite [replays](tests/admission-model.spec.ts) it against the real handlers and SQL.

The [chatbot benchmark](../../benchmarks/chatbot/README.md) can compare model inputs from an emitted bundle, not the effects of tools on the user's screen.

## Deployment

The [guarded workflow](../../.github/workflows/deploy-agent-relay.yml) requires a reviewed commit and production confirmation on `dev`. Chat, photo and support admission are independent. Disabling admission does not cancel dispatched work. Chat and photo have separate provider credentials. A rejection smoke does not prove paid inference or support delivery.

Relay migrates its own usage database before Broker reads new aggregates. A code rollback does not revert data. Match `GEMINI_DECISION_TIER` to the Google project's billing; missing provider usage is not a zero-cost receipt.

## Support reports

Only an explicit user action authorizes a [report containing chat and logs](../../PRIVACY.md#6-puri-assistant-and-voluntary-support-reports). This is separate from usage accounting.

[Storage verification](operations/support-storage.mjs) reads the remote bucket's access and [retention policy](support-lifecycle.json). Authorized configuration writes the remote lifecycle **before** writing local configuration. A failed local write does not imply the bucket was unchanged.
