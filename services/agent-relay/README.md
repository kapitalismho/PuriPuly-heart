# Agent Relay

Relay turns an authenticated request into a model call. The Python app owns the conversation, user consent and tool effects. If an approved setting did not take effect, follow the [application operation](../../docs/architecture.md#agent-conversation); if the model got the wrong instructions or tool catalog, follow the Worker bundle.

## Protocol and Authentication

[Broker](../broker/README.md#puri-installation-tokens) authenticates the installation; model and support requests require its bearer even on loopback. [Protocol contracts](src/contracts.ts) and [model instructions](prompts/agent/) ship with the **Worker**, not with an already installed Python client. Roll out support for a new client protocol on Relay first. During the transition, old supported clients still speak the old protocol.

The current app requests protocol **v11**, which adds reading-guide, voice-route and custom photo server settings and removes Gemini Flash. Relay retains separate v6–v10 contracts for older clients. Deploy v11-capable Relay code before distributing the updated app; updating the Python client alone does not update the remote catalog.

## Local Development

After [workspace setup](../README.md#local-verification), a contract or tool-schema change can be checked with synthetic requests from the repository root:

```sh
pnpm --filter @puripuly-heart/agent-relay typecheck
pnpm --filter @puripuly-heart/agent-relay test
```

For an app-to-Worker run, use isolated local D1 with the [Relay migrations](migrations/) and run `pnpm --filter @puripuly-heart/agent-relay dev --var AGENT_SERVICE_ENABLED:true`. In a disposable source-app profile, save `intent.translation.openrouter_broker_base_url` for the isolated Broker. Match `PURIPULY_AGENT_BROKER_URL` to it and set `PURIPULY_AGENT_RELAY_URL` to `http://127.0.0.1:8788/v1/respond` before launch. The agent overrides alone do not redirect managed issuance or authorize installation-key rotation; see [cutover verification](../../docs/verification.md#chatbot). The Workers need the same test `PURI_TOKEN_SECRET`. Real provider credentials can still dispatch a billable request from a local listener.

## Generated Application Contracts

The application defines which tools it can execute and which context it can disclose. To change those contracts, update the Python owner, then compare its generated Relay artifact. From the repository root with `PRIVATE_RESULTS` set to a private directory and `settings-choices.json` taken from the same revision's [`settings choices`](../../docs/cli.md):

```sh
PYTHONPATH=src uv run --no-sync python services/agent-relay/generate-tools.py "$PRIVATE_RESULTS/settings-choices.json" --output "$PRIVATE_RESULTS/app-tools.ts"
PYTHONPATH=src uv run --no-sync python services/agent-relay/generate-context.py --output "$PRIVATE_RESULTS/context-modules.ts"
PYTHONPATH=src uv run --no-sync python services/agent-relay/generate-photo.py --output "$PRIVATE_RESULTS/photo-contract.json"
```

Without `--output`, each generator updates its tracked artifact beside the script under `src/`. Generation changes source; rebuilding/restarting the Worker changes what a running client sees.

## Deployment

The guarded [Relay workflow](../../.github/workflows/deploy-agent-relay.yml) takes the reviewed commit and production confirmation on `dev`. Its [preparer](operations/prepare-deployment.mjs) writes outside the checkout and verifies remote R2 settings when support is enabled. Use the [local dry run](../README.md#local-verification) when the question is only whether the Worker bundles.

Chatbot admission, photo translation and support reception have separate switches. Set `AGENT_SERVICE_ENABLED` and `SUPPORT_REPORTS_ENABLED` explicitly; photo defaults off unless `PHOTO_SERVICE_ENABLED=true`. Chatbot and photo use separate server-side keys (`OPENAI_API_KEY` and `PHOTO_OPENAI_API_KEY`); switching off admission does not cancel work already dispatched. The workflow preserves existing secrets and non-owned runtime variables. Its smoke checks authorization/rejection, not successful paid inference or a support upload.

## Daily Usage Reporting

Relay owns its dedicated D1 and [migrations](migrations/). Broker reads aggregates through its `AGENT_USAGE_DB` binding to the same `AGENT_USAGE_D1_DATABASE_ID_PRODUCTION`, not Broker's own DB. For the timestamp rollout, [migration 0008](migrations/0008_photo_request_timestamp.sql) and compatible Relay code precede the Broker reader. [Broker's report guide](../broker/README.md#daily-discord-report) explains what its counts mean. Code-only deployment leaves `apply_migrations` off; pending migrations need an explicit decision because database changes do not roll back with Worker code.

`GEMINI_DECISION_TIER` in [wrangler.jsonc](wrangler.jsonc) must match the Google project's billing (`free` or `paid`); the preparer refuses to deploy without it, because Relay cannot price Google classification otherwise. Attempts that end without a usage receipt are counted per model in `provider_missing_usage_daily` by `outcome`: `provider_error` (non-2xx or a failed stream event), `network_error`, `timeout` (Relay's deadline), `aborted` (client or Relay cancellation), `invalid_response`, `interrupted` (stream ended without a terminal event) or `no_usage` (completed without usage).

## Support Reports

A user click authorizes a support upload that can contain conversation and logs. This is a separate data path from normal usage accounting. The [privacy policy](../../PRIVACY.md#6-puri-assistant-and-voluntary-support-reports) describes the distinction.

From `services/agent-relay`, `node operations/support-storage.mjs verify <bucket>` reads the **remote** Cloudflare API to check private access and the [30-day lifecycle](support-lifecycle.json). The authorized `configure <bucket> --enabled-config ./wrangler.support-enabled.json` operation writes the **remote lifecycle first**, then creates a local Worker config; it does not deploy it. A local file-write failure is therefore not proof the bucket was unchanged.

## Scenario Simulator

The [chatbot benchmark](../../benchmarks/chatbot/README.md) uses synthetic application state and can capture model input from an emitted Worker. It is a development consumer, not a production dependency. Choose it for wiring, model comparison or judge calibration rather than GUI behavior.

## Source Map

Follow a request through [admission and dispatch](src/index.ts), [streaming](src/stream.ts), and [usage accounting](src/usage.ts). [Support reception](src/support.ts) and [storage configuration](operations/support-storage.mjs) are separate entrypoints.
