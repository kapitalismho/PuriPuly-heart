# Broker

Broker can issue a credential without the app receiving, saving or activating it. Translation requests go directly to OpenRouter; revoking access at Broker alone cannot invalidate an already issued upstream key.

## Identity and recovery

A lost reply may follow successful issuance. Reconcile the [same durable operation](src/managed-operation.ts) through [delivery](src/managed-key-delivery.ts) rather than creating a second key. Installation, Discord and QQ proofs authorize different actions. Keep raw identifiers, credentials and request bodies out of diagnostics.

The [Puri token](src/puri-token.ts) proves installation identity independently of managed entitlement. Broker and Relay share `PURI_TOKEN_SECRET`. Rotating it affects authentication; changing Broker's `PURI_IDENTITY_HMAC_SECRET` changes usage attribution. Other rotations can change [network identities](src/network-identity.ts) or QQ subject references. Bootstrap is not rotation.

## Daily report

[Relay aggregates](src/relay-usage.ts) count model calls, not questions, and photo admissions, not every translation route. Costs are estimates, not invoices. Missing usage is unknown, not zero. A failed read leaves the report pending.

## Verification and deployment

Use [isolated local state](../README.md#local-verification), synthetic identities and the [Broker migrations](migrations/). `verify:config` generates types, not a database. For reporting, bind both Workers to the same separate local Relay database. The [live smoke](tests/deploy-smoke/canonical-production.spec.ts) can issue real credentials.

[Deployment](../../.github/workflows/deploy-broker-direct.yml) requires explicit production confirmation on `dev` and distinct Broker and Relay database identities. Pending migrations require a separate decision; a code-only deployment leaves `apply_migrations` off.

Legacy telemetry deletion (`0025`) and referral removal (`0027`) require separate authorization and have no workflow-managed recovery copy. Review data consumers before deletion; drain old requests and verify surviving credential relationships for referral removal. Authorization caps use the [maintenance workflow](../../.github/workflows/maintenance-broker-abuse-controls.yml).
