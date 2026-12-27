# Broker

Broker can issue a credential without the app receiving, saving or activating it. Translation requests go directly to OpenRouter; revoking access at Broker alone cannot invalidate an already issued upstream key.

## Identity and recovery

A lost reply may follow successful issuance. Reconcile the [same durable operation](src/managed-operation.ts) through [delivery](src/managed-key-delivery.ts) rather than creating a second key. Installation, Discord and QQ proofs authorize different actions. Keep raw identifiers, credentials and request bodies out of diagnostics.

The [Puri token](src/puri-token.ts) proves installation identity independently of managed entitlement. Broker and Relay share `PURI_TOKEN_SECRET`. Rotating it affects authentication; changing Broker's `PURI_IDENTITY_HMAC_SECRET` changes usage attribution. Other rotations can change [network identities](src/network-identity.ts) or QQ subject references. Bootstrap is not rotation.

## Daily report

[Relay aggregates](src/relay-usage.ts) count model calls, not questions, and photo admissions, not every translation route. Costs are estimates, not invoices. Missing usage is unknown, not zero. A failed read leaves the report pending.

## Verification and deployment

Use [isolated local state](../README.md#local-verification), synthetic identities and the [Broker migrations](migrations/). `verify:config` generates types, not a database. For reporting, bind both Workers to the same separate local Relay database.

The [issuance model](spec/issuance.qnt) covers the order of requests, cleanup and lost replies. With `quint` on `PATH`, the test suite [replays](tests/issuance-model.spec.ts) it against the real handlers and SQL.

[Deployment](../../.github/workflows/deploy-broker-direct.yml) requires explicit production confirmation on `dev` and distinct Broker and Relay database identities. Pending migrations require a separate decision; a code-only deployment leaves `apply_migrations` off.

Every deployment then runs the [issuance check](scripts/check-issuance.ts) against production. It issues real Discord and QQ keys to synthetic accounts, loses a reply on purpose, uses the recovered key once and removes everything. A failed check does not roll the Worker back. It keeps clear of the daily report, so a deployment between 22:00 and 00:10 UTC stays unchecked until 00:10. Before rolling back to a Worker older than the check, which cannot finish the removal, wait until every row in `issuance_checks` has `removed_at`.

Legacy telemetry deletion (`0025`) and referral removal (`0027`) require separate authorization and have no workflow-managed recovery copy. Review data consumers before deletion; drain old requests and verify surviving credential relationships for referral removal. Authorization caps use the [maintenance workflow](../../.github/workflows/maintenance-broker-abuse-controls.yml).
