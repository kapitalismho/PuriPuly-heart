import type { Context } from 'hono';

import { deliverManagedCleanupIncident } from './abuse-monitoring';
import type { BrokerEnv } from './contract';
import type { ManagedIssueTiming } from './issue-timing';
import { runOnEntitlements } from './managed-entitlements';
import type { ManagedIssueSource } from './managed-issuance';
import { createManagedKeyDelivery } from './managed-key-delivery';
import {
  bindOperationForIssue,
  buildManagedOperationStatusBodyWithDelivery,
  createManagedOperationChildKey,
  failManagedOperationTerminal,
  findConflictingOperationDelivery,
  getManagedOperationStatusSnapshot,
  listManagedOperationAttempts,
  markAttemptUnknown,
  operationBindingResponseBody,
  providerKeyNameForOperationAttempt,
  reconcileUnknownAttempt,
  recordAttemptCredential,
  restoreUnstartedOperationAttempt,
  startManagedOperationAttempt,
  transitionOperationToPostCreateState,
  type ManagedOperationRecord,
} from './managed-operation';
import {
  assignManagedGuardrail,
  isDefinitiveManagedChildKeyCreateRejection,
  OpenRouterManagementError,
  type CreateManagedChildKeyInput,
  type ManagedChildKeyMaterial,
} from './openrouter-management';
import { MANAGED_TRIAL_BUDGET_POLICY, MANAGED_TRIAL_POLICY } from './trial-policy';
import { usEgressFetch } from './us-egress';

const DELIVERY_ACK_TTL_MS = 15 * 60_000;

export interface StartedAttempt {
  operation: ManagedOperationRecord;
  attemptIndex: number;
  previousAttemptCount: number;
  previousCurrentAttemptIndex: number;
}

export interface IssueRefusal {
  terminal: boolean;
  respond(): Response | Promise<Response>;
}

export interface OfferedKey {
  key: ManagedChildKeyMaterial;
  expiresAt: string;
  deliveryId: string;
  deliveryAckToken: string;
  deliveryAckExpiresAt: string;
}

export interface IssueRules {
  source: ManagedIssueSource;
  issueRef: string | null;
  devicePublicKey: string | null;
  keyOwner:
    | { installationId: string; releaseSessionRef: string }
    | { issueSource: 'qq'; subjectRef: string; issueRef: string };
  admit?(): Promise<IssueRefusal | null>;
  reserve?(): Promise<IssueRefusal | null>;
  beginCreation(): Promise<boolean>;
  holdKey(keyHash: string): Promise<string | null>;
  keepUnknownCreation(): Promise<boolean>;
  release(withoutKey: boolean): Promise<void>;
  spendProof(): Promise<boolean>;
  rejectProof?(key: ManagedChildKeyMaterial | null): Promise<void>;
  offered(offer: OfferedKey): Promise<Record<string, unknown>>;
  failed(): Promise<Response>;
}

export interface IssueRequest {
  attempt: StartedAttempt;
  rules: IssueRules;
  resumed: boolean;
  timing: ManagedIssueTiming | null;
  now: Date;
}

export type AttemptStart =
  | { started: true; attempt: StartedAttempt }
  | { started: false; invalid: string }
  | { started: false; response: Response };

export async function startIssueAttempt(
  c: Context<BrokerEnv>,
  input: {
    source: ManagedIssueSource;
    subjectRef: string;
    operationId: string;
    resumeToken: string | null;
    installationId: string;
    devicePublicKey: string | null;
    now: Date;
  },
): Promise<AttemptStart> {
  const db = c.env.BROKER_DB;
  const binding = await bindOperationForIssue(db, {
    operationId: input.operationId,
    resumeToken: input.resumeToken,
    issueSource: input.source,
    subjectRef: input.subjectRef,
    installationId: input.installationId,
    devicePublicKey: input.devicePublicKey,
    now: input.now,
  });
  if (binding.status === 'invalid') {
    return { started: false, invalid: binding.reason };
  }
  if (binding.status !== 'proceed') {
    return { started: false, response: await operationResponse(c, binding.operation) };
  }
  const operation = binding.operation;
  const conflict = await findConflictingOperationDelivery(db, {
    issueSource: input.source,
    subjectRef: input.subjectRef,
    installationId: input.installationId,
    excludeOperationId: operation.operation_id,
  });
  const blocking = conflict ? await getManagedOperationStatusSnapshot(db, conflict.operationId) : null;
  if (blocking) {
    return { started: false, response: await operationResponse(c, blocking) };
  }
  const started = await startManagedOperationAttempt(
    db,
    operation,
    input.now,
    input.devicePublicKey
      ? { installationId: input.installationId, devicePublicKey: input.devicePublicKey }
      : undefined,
  );
  if (!started.ok) {
    const current = await getManagedOperationStatusSnapshot(db, operation.operation_id);
    return { started: false, response: await operationResponse(c, current ?? operation) };
  }
  const attemptIndex = started.attempt.attempt_index;
  return {
    started: true,
    attempt: {
      operation: { ...operation, current_attempt_index: attemptIndex, attempt_count: attemptIndex },
      attemptIndex,
      previousAttemptCount: operation.attempt_count,
      previousCurrentAttemptIndex: operation.current_attempt_index,
    },
  };
}

export async function issueManagedKey(c: Context<BrokerEnv>, request: IssueRequest): Promise<Response> {
  const { attempt, rules, resumed, timing, now } = request;
  const { operation, attemptIndex } = attempt;
  const operationId = operation.operation_id;
  const db = c.env.BROKER_DB;
  const managementApiKey = c.env.OPENROUTER_MANAGEMENT_API_KEY;
  let key: ManagedChildKeyMaterial | null = null;
  let creationStarted = false;
  try {
    let refusal = (await rules.admit?.()) ?? null;
    if (!refusal && rules.reserve) {
      refusal = await rules.reserve();
      timing?.mark('reserve');
    }
    if (refusal) {
      await restoreAttempt(db, attempt, now, refusal.terminal);
      return await refusal.respond();
    }

    const expiresAt = addMonthsUtc(now, MANAGED_TRIAL_POLICY.entitlement.issuance.expiry.durationMonths).toISOString();
    creationStarted = await rules.beginCreation();
    if (!creationStarted) {
      throw new Error('managed key creation is no longer owned by this attempt');
    }
    const keyInput: CreateManagedChildKeyInput = {
      managementApiKey,
      expiresAt,
      limitUsd: MANAGED_TRIAL_BUDGET_POLICY.hardLimit,
      keyName: providerKeyNameForOperationAttempt(operationId, rules.source, attemptIndex),
      fetchImpl: usEgressFetch(c.env),
      ...rules.keyOwner,
    };
    key = await createManagedOperationChildKey(db, operationId, attemptIndex, keyInput);
    timing?.mark('create_key');
    const heldKey = await rules.holdKey(key.hash);
    if (!(await recordAttemptCredential(db, operationId, attemptIndex, key.hash, now))) {
      throw new Error('managed attempt is no longer owned');
    }
    timing?.mark('record_key');
    await assignManagedGuardrail({
      managementApiKey,
      guardrailId: c.env.OPENROUTER_MANAGED_GUARDRAIL_ID,
      keyHash: key.hash,
      fetchImpl: usEgressFetch(c.env),
    });
    timing?.mark('assign_guardrail');

    if (!(await awaitDelivery(db, request, { keyHash: key.hash, heldKey, expiresAt }))) {
      throw new Error('managed entitlement delivery-pending transition failed');
    }
    if (!(await rules.spendProof())) {
      throw new Error('managed issuance proof is no longer usable');
    }
    const deliveryAckExpiresAt = new Date(now.getTime() + DELIVERY_ACK_TTL_MS);
    const delivery = await createManagedKeyDelivery(db, {
      issueSource: rules.source,
      subjectRef: operation.subject_ref,
      installationId: operation.installation_id,
      ...(rules.devicePublicKey ? { devicePublicKey: rules.devicePublicKey } : {}),
      managedCredentialRef: key.hash,
      createdAt: now,
      expiresAt: deliveryAckExpiresAt,
      operationId,
      attemptIndex,
    });
    const settled = await transitionOperationToPostCreateState(
      db,
      managementApiKey,
      operationId,
      attemptIndex,
      'DELIVERY_PENDING',
      now,
    );
    if (settled?.state !== 'DELIVERY_PENDING') {
      if (resumed) return await operationStatusResponse(c, operation);
      throw new Error('managed operation delivery-pending transition failed');
    }
    timing?.mark('delivery');
    return c.json(
      await rules.offered({
        key,
        expiresAt,
        deliveryId: delivery.deliveryId,
        deliveryAckToken: delivery.deliveryAckToken,
        deliveryAckExpiresAt: deliveryAckExpiresAt.toISOString(),
      }),
    );
  } catch (error) {
    const createdKey = key ?? (error instanceof OpenRouterManagementError ? error.createdChildKey : null);
    return settleFailedIssue(c, request, {
      key: createdKey ?? null,
      creationStarted,
      rejected: isDefinitiveManagedChildKeyCreateRejection(error),
    });
  }
}

async function settleFailedIssue(
  c: Context<BrokerEnv>,
  { attempt, rules, resumed, now }: IssueRequest,
  failure: { key: ManagedChildKeyMaterial | null; creationStarted: boolean; rejected: boolean },
): Promise<Response> {
  const db = c.env.BROKER_DB;
  const { operation, attemptIndex } = attempt;
  const operationId = operation.operation_id;
  await rules.rejectProof?.(failure.key);
  if (failure.key) {
    await recordAttemptCredential(db, operationId, attemptIndex, failure.key.hash, now);
  }
  const restored =
    !failure.key && !failure.creationStarted && !failure.rejected && (await restoreAttempt(db, attempt, now, false));
  if (!restored) {
    await markAttemptUnknown(db, operationId, attemptIndex, now);
  }
  if (failure.rejected) {
    await failManagedOperationTerminal(db, operation, now, 'terminal_provider_failure');
  }

  if (resumed) {
    if (failure.creationStarted && !failure.rejected) {
      await rules.keepUnknownCreation().catch((): boolean => false);
    }
    if (!failure.rejected) {
      await rules.release(!failure.creationStarted);
    }
    return operationStatusResponse(c, operation);
  }

  let cleaned = false;
  if (!failure.rejected && !restored) {
    const reconciled = await reconcileUnknownAttempt(db, c.env.OPENROUTER_MANAGEMENT_API_KEY, operation, now);
    cleaned = reconciled?.state === 'RETRY_READY' || reconciled?.state === 'CLEAN';
  }
  if (!failure.key) {
    if (failure.creationStarted && !failure.rejected && !cleaned) {
      await deliverManagedCleanupIncident(c.env, {
        issueSource: rules.source,
        managedCredentialRef: null,
        phase: 'managed_issue',
        cleanupRequiredRecorded: await rules.keepUnknownCreation().catch((): boolean => false),
        occurredAt: now.toISOString(),
      });
    }
    await rules.release(failure.rejected || !failure.creationStarted);
  }
  return rules.failed();
}

async function awaitDelivery(
  db: D1Database,
  { attempt, rules, now }: IssueRequest,
  input: { keyHash: string; heldKey: string | null; expiresAt: string },
): Promise<boolean> {
  const nowIso = now.toISOString();
  const [updated] = await runOnEntitlements(db, [
    db
      .prepare(
        `UPDATE managed_entitlements
            SET status = 'delivery_pending', managed_credential_ref = ?, budget_usd = ?, issued_at = ?,
                expires_at = ?, delivered_at = NULL, release_session_ref = NULL, release_token_hash = NULL,
                release_token_expires_at = NULL, updated_at = ?
          WHERE source = ? AND subject_ref = ? AND issue_ref IS ? AND revoked = 0 AND status = 'issuing'
            AND managed_credential_ref IS ?
            AND (? IS NULL OR EXISTS (
              SELECT 1 FROM installations
               WHERE installation_id = managed_entitlements.installation_id AND device_public_key = ?
            ))
          RETURNING entitlement_id`,
      )
      .bind(
        input.keyHash,
        MANAGED_TRIAL_BUDGET_POLICY.hardLimit,
        nowIso,
        input.expiresAt,
        nowIso,
        rules.source,
        attempt.operation.subject_ref,
        rules.issueRef,
        input.heldKey,
        rules.devicePublicKey,
        rules.devicePublicKey,
      ),
  ]);
  return updated?.results.length === 1;
}

export async function restoreAttempt(
  db: D1Database,
  attempt: StartedAttempt,
  now: Date,
  terminal: boolean,
): Promise<boolean> {
  return restoreUnstartedOperationAttempt(db, attempt.operation.operation_id, attempt.attemptIndex, {
    previousAttemptCount: attempt.previousAttemptCount,
    previousCurrentAttemptIndex: attempt.previousCurrentAttemptIndex,
    now,
    terminal,
  });
}

async function operationResponse(c: Context<BrokerEnv>, operation: ManagedOperationRecord): Promise<Response> {
  const attempts = await listManagedOperationAttempts(c.env.BROKER_DB, operation.operation_id);
  return c.json(operationBindingResponseBody(operation, attempts));
}

export async function operationStatusResponse(
  c: Context<BrokerEnv>,
  operation: ManagedOperationRecord,
): Promise<Response> {
  const db = c.env.BROKER_DB;
  const attempts = await listManagedOperationAttempts(db, operation.operation_id);
  const current = await getManagedOperationStatusSnapshot(db, operation.operation_id);
  return c.json(await buildManagedOperationStatusBodyWithDelivery(db, current ?? operation, attempts));
}

export function addMonthsUtc(value: Date, months: number): Date {
  const next = new Date(value.getTime());
  next.setUTCMonth(next.getUTCMonth() + months);
  return next;
}
