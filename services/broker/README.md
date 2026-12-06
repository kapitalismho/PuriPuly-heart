# Broker Service

Broker decides whether an installation or account may receive a credential. The app persists and activates it, and sends translation requests directly to OpenRouter. That distinction determines where to investigate: a successful issuance is not evidence that an app saved the key, and a Broker-side revocation alone cannot disable a key already accepted by OpenRouter. See [client authentication and recovery](../../docs/cli.md#authentication-and-recovery).

## Service Boundaries

An issuance can succeed upstream while its response is lost downstream. Recovery reconciles the [same durable operation](src/managed-operation.ts) across [issuance](src/managed-issuance.ts) and [delivery](src/managed-key-delivery.ts); issuing a second key would turn a lost acknowledgment into a second side effect. Installation, Discord and QQ proofs authorize different operations. Routine records and diagnostics use derived identities rather than raw identifiers, keys, tokens or request bodies.

## Puri Installation Tokens

The [token endpoint](src/puri-token.ts) verifies installation-key proof for Relay access, independently of managed entitlement. The app retains the bearer in memory; Relay receives a derived subject rather than the installation ID. Rotating `PURI_TOKEN_SECRET` affects both Workers' ability to authenticate requests; changing the Broker-only `PURI_IDENTITY_HMAC_SECRET` changes who usage is attributed to. These are different operations even though both involve secrets.

## Daily Discord Report

Broker's [scheduler](src/scheduled.ts) reads [UTC-day aggregates](src/relay-usage.ts) through `AGENT_USAGE_DB` for the existing daily Discord webhook. A chatbot count is a recorded classification or response call, not a user question. A photo count is a Relay admission; personal-key and ChatGPT routes outside Relay are not in that total. USD cost is based on recorded usage and configured rates, not an invoice.

Missing usage, pending photo requests and approximate dates for older rows are reported as such. A failed aggregate read leaves the report pending for retry: reporting zero would turn “unknown” into a consumption figure.

## Local Development

After [workspace setup](../README.md#local-verification), use synthetic identities and isolated local D1. From the repository root:

```sh
pnpm --filter @puripuly-heart/broker run verify:config
pnpm exec vitest run services/broker/tests/puri-token.spec.ts
pnpm --filter @puripuly-heart/broker dev --local --ip 127.0.0.1
```

`verify:config` generates types; it does not initialize a running database. Initialize Broker's local database with its [migrations](migrations/) and [fingerprint bootstrap helper](scripts/render-fingerprint-bootstrap-sql.mjs). To exercise the daily report, apply Relay's migrations to a **separate** local Relay database and point both Workers at that same Relay ID and explicit `--persist-to` directory. See [PR CI](../../.github/workflows/pr-ci.yml) for synthetic test selection; the [live issuance smoke](tests/deploy-smoke/canonical-production.spec.ts) instead creates real keys and requests.

## Deployment and Maintenance

The [direct deployment workflow](../../.github/workflows/deploy-broker-direct.yml) runs on `dev` with confirmation `deploy puripuly-heart-broker from dev`. Its [config renderer](scripts/render-production-wrangler-config.mjs) needs distinct production database IDs: `BROKER_D1_DATABASE_ID_PRODUCTION` for Broker and `AGENT_USAGE_D1_DATABASE_ID_PRODUCTION` for the reporting read binding. Local placeholders are not production identities.

For the photo reporting change, apply [Relay migration 0008](../agent-relay/migrations/0008_photo_request_timestamp.sql) and deploy its writer before deploying Broker: the reader's readiness check expects `photo_admissions.requested_at`. Ordinary Broker migrations are opt-in; a code-only release keeps `apply_migrations` off and pending migrations block deployment. Rolling back Worker code does not undo committed D1 changes.

Deployment preserves secrets. The [network identity versions](src/network-identity.ts) govern rotation; changing `QQ_AUTH_HMAC_PSK` also changes subject references. The fingerprint bootstrap is for initial state, not key rotation.

### Separately Authorized Maintenance

`0025` deletes legacy telemetry and needs data/consumer review. `0027` removes referrals after the privacy prerequisites and old-request drainage; run it separately and verify surviving credential relationships. Neither is an ordinary deployment migration and neither has a workflow-managed recovery copy. Authorization-cap changes use the [maintenance workflow](../../.github/workflows/maintenance-broker-abuse-controls.yml).

## Source Map

Start at the [HTTP routes](src/app.ts) for admission, the [installation handshake](src/trial-handshake.ts) or [QQ assertions](src/qq-auth.ts) for proof, and the [service tests](tests/) for recovery and rejection cases.
