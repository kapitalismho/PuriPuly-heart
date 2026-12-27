import type { Context } from 'hono';

import {
  checkActiveIssuanceBrake,
  extractRequestNetworkMetadata,
  getManagedDailyIssuanceCapState,
  resolveRequestNetworkIdentitySecrets,
  type AbuseDecision,
} from './abuse-controls';
import {
  deliverImmediateMonitoringSideEffects,
  deliverManagedCleanupIncident,
  evaluateImmediateAbuseState,
  prepareIssueSuccessInsert,
} from './abuse-monitoring';
import { errorResponse as publicErrorResponse, internalErrorResponse } from './broker-error';
import type { BrokerEnv } from './contract';
import {
  getCredentialEntitlement,
  getSubjectEntitlement,
  runOnEntitlements,
  type ManagedEntitlement,
} from './managed-entitlements';
import {
  issueManagedKey,
  operationStatusResponse,
  startIssueAttempt,
  type IssueRefusal,
  type IssueRules,
  type StartedAttempt,
} from './managed-issue-flow';
import {
  getManagedOperationStatusSnapshot,
  hasOtherLiveOperation,
  listManagedOperationAttempts,
  markAttemptUnknown,
  markOperationActiveOnAck,
  reconcileUnknownAttempt,
  recordAttemptCredential,
  restoreUnstartedOperationAttempt,
} from './managed-operation';
import { deriveManagedOpenRouterUserId } from './openrouter-user-id';
import { QQ_MANAGED_ENTITLEMENT_STALE_ISSUING_POLICY } from './persistence';
import { nonEmptyString } from './public-input';
import { MANAGED_TRIAL_BUDGET_POLICY } from './trial-policy';

const QQ_ISSUE_REF_PREFIX = 'qq-issue-v1_';
const STALE_ISSUING_MS = QQ_MANAGED_ENTITLEMENT_STALE_ISSUING_POLICY.ttlMinutes * 60_000;

type QqReservation =
  | { ok: true }
  | { ok: false; reason: 'lifetime_used' | 'reservation_failed' }
  | { ok: false; reason: 'already_issuing'; retryAfterMs: number | null };

interface QqAttempt {
  subjectRef: string;
  issueRef: string;
  attempt: StartedAttempt;
  now: Date;
}

export async function issueQqManagedEntitlement(
  c: Context<BrokerEnv>,
  input: { qqSubjectRef: string; installationId: string; operationId: string; resumeToken: string; now: Date },
): Promise<Response> {
  const db = c.env.BROKER_DB;
  try {
    if (isLifetimeUsed(await getSubjectEntitlement(db, 'qq', input.qqSubjectRef))) {
      return qqLifetimeUsedResponse(c);
    }
    const brake = await checkActiveIssuanceBrake(db, null);
    if (brake) return abuseDecisionResponse(c, brake);

    const start = await startIssueAttempt(c, {
      source: 'qq',
      subjectRef: input.qqSubjectRef,
      operationId: input.operationId,
      resumeToken: input.resumeToken,
      installationId: input.installationId,
      devicePublicKey: null,
      now: input.now,
    });
    if (!start.started) {
      return 'response' in start ? start.response : qqBindingRefusedResponse(c, start.invalid);
    }
    const target = qqAttempt(input.qqSubjectRef, start.attempt, input.now);
    return await issueManagedKey(c, {
      attempt: start.attempt,
      rules: { ...qqRules(c, target), reserve: () => reserveWithinCap(c, target) },
      resumed: false,
      timing: null,
      now: input.now,
    });
  } catch {
    return internalErrorResponse(c);
  }
}

export async function resumeQqManagedEntitlement(
  c: Context<BrokerEnv>,
  input: { attempt: StartedAttempt; hasLiveDelivery: boolean; now: Date },
): Promise<Response> {
  const { attempt, now } = input;
  const { operation } = attempt;
  const existing = await getSubjectEntitlement(c.env.BROKER_DB, 'qq', operation.subject_ref);
  if (existing?.status === 'delivery_pending' && existing.managed_credential_ref && !input.hasLiveDelivery) {
    await settleStaleKey(c, attempt, existing.managed_credential_ref, now);
    return operationStatusResponse(c, operation);
  }
  const target = qqAttempt(operation.subject_ref, attempt, now);
  return issueManagedKey(c, {
    attempt,
    rules: { ...qqRules(c, target), reserve: () => reserveResumed(c, target) },
    resumed: true,
    timing: null,
    now,
  });
}

function qqAttempt(subjectRef: string, attempt: StartedAttempt, now: Date): QqAttempt {
  return { subjectRef, issueRef: `${QQ_ISSUE_REF_PREFIX}${crypto.randomUUID()}`, attempt, now };
}

function qqRules(c: Context<BrokerEnv>, target: QqAttempt): Omit<IssueRules, 'reserve'> {
  const db = c.env.BROKER_DB;
  const { subjectRef, issueRef } = target;
  return {
    source: 'qq',
    issueRef,
    devicePublicKey: null,
    keyOwner: { issueSource: 'qq', subjectRef, issueRef },
    beginCreation: () => markCreationStarted(db, target),
    holdKey: async (keyHash) => {
      if (!(await attachKey(db, target, keyHash))) {
        throw new Error('QQ managed child key reservation attachment failed');
      }
      return keyHash;
    },
    keepUnknownCreation: async () => false,
    release: (rejected) => releaseReservation(db, target, rejected).catch(() => undefined),
    spendProof: async () => true,
    offered: async ({ key, expiresAt, deliveryId, deliveryAckToken, deliveryAckExpiresAt }) => {
      const openRouterUserId = await deriveOptionalOpenRouterUserId(
        subjectRef,
        c.env.OPENROUTER_MANAGED_USER_HMAC_SECRET,
      );
      return {
        ok: true,
        status: 'delivery_pending',
        qq_subject_ref: subjectRef,
        openrouter_api_key: key.rawKey,
        managed_credential_ref: key.hash,
        expires_at: expiresAt,
        delivery_ack_required: true,
        delivery_id: deliveryId,
        delivery_ack_token: deliveryAckToken,
        delivery_ack_expires_at: deliveryAckExpiresAt,
        ...(openRouterUserId ? { openrouter_user_id: openRouterUserId } : {}),
      };
    },
    failed: async () => internalErrorResponse(c),
  };
}

async function reserveWithinCap(c: Context<BrokerEnv>, target: QqAttempt): Promise<IssueRefusal | null> {
  const db = c.env.BROKER_DB;
  const reservation = await reserve(c, target);
  if (!reservation.ok) {
    return {
      terminal: reservation.reason === 'lifetime_used',
      respond: () => reservationRefusedResponse(c, reservation),
    };
  }
  const cap = await getManagedDailyIssuanceCapState(db, target.now, {
    excludeCurrent: { issueSource: 'qq', subjectRef: target.subjectRef, issueRef: target.issueRef },
  });
  if (!cap.reached) return null;
  await releaseReservation(db, target, false);
  return {
    terminal: false,
    respond: () =>
      publicErrorResponse(c, 503, {
        code: 'issuance_suspended',
        class: 'retryable',
        subcode: 'global_cap_reached',
        retryAfterMs: cap.retryAfterMs,
        message: 'Daily managed issuance cap reached',
        entitlement: null,
      }),
  };
}

async function reserveResumed(c: Context<BrokerEnv>, target: QqAttempt): Promise<IssueRefusal | null> {
  const db = c.env.BROKER_DB;
  const used = {
    terminal: true,
    respond: () => operationStatusResponse(c, target.attempt.operation),
  };
  if (isLifetimeUsed(await getSubjectEntitlement(db, 'qq', target.subjectRef))) return used;
  const brake = await checkActiveIssuanceBrake(db, null);
  if (brake) return { terminal: false, respond: () => abuseDecisionResponse(c, brake) };
  const refusal = await reserveWithinCap(c, target);
  return refusal?.terminal ? used : refusal;
}

async function settleStaleKey(
  c: Context<BrokerEnv>,
  attempt: StartedAttempt,
  keyHash: string,
  now: Date,
): Promise<void> {
  const db = c.env.BROKER_DB;
  const { operation, attemptIndex } = attempt;
  const operationId = operation.operation_id;
  const attempts = await listManagedOperationAttempts(db, operationId);
  const ownsKey = attempts.some((entry) => entry.managed_credential_ref === keyHash);
  const blocked =
    !ownsKey &&
    (await hasOtherLiveOperation(db, {
      issueSource: 'qq',
      subjectRef: operation.subject_ref,
      installationId: operation.installation_id,
      excludeOperationId: operationId,
    }));
  if (blocked) {
    await restoreUnstartedOperationAttempt(db, operationId, attemptIndex, {
      previousAttemptCount: attempt.previousAttemptCount,
      previousCurrentAttemptIndex: attempt.previousCurrentAttemptIndex,
      now,
    });
    return;
  }
  await recordAttemptCredential(db, operationId, attemptIndex, keyHash, now);
  await markAttemptUnknown(db, operationId, attemptIndex, now);
  const current = await getManagedOperationStatusSnapshot(db, operationId);
  if (current) {
    await reconcileUnknownAttempt(
      db,
      c.env.OPENROUTER_MANAGEMENT_API_KEY,
      { ...current, current_attempt_index: attemptIndex },
      now,
    );
  }
}

async function reserve(c: Context<BrokerEnv>, target: QqAttempt): Promise<QqReservation> {
  const db = c.env.BROKER_DB;
  const nowIso = target.now.toISOString();
  const [inserted, found] = await runOnEntitlements<ManagedEntitlement>(db, [
    db
      .prepare(
        `INSERT INTO managed_entitlements (
            source, subject_ref, status, issue_ref, budget_usd, reserved_at, created_at, updated_at
          ) VALUES ('qq', ?, 'issuing', ?, ?, ?, ?, ?)
          ON CONFLICT(source, subject_ref) DO NOTHING
          RETURNING *`,
      )
      .bind(
        target.subjectRef,
        target.issueRef,
        MANAGED_TRIAL_BUDGET_POLICY.hardLimit,
        nowIso,
        nowIso,
        nowIso,
      ),
    db.prepare(`SELECT * FROM managed_entitlements WHERE source = 'qq' AND subject_ref = ?`).bind(target.subjectRef),
  ]);
  if (inserted?.results.length === 1) return { ok: true };

  const current = found?.results[0];
  if (!current) return { ok: false, reason: 'reservation_failed' };
  if (isLifetimeUsed(current)) return { ok: false, reason: 'lifetime_used' };
  if (current.status !== 'issuing') return { ok: false, reason: 'reservation_failed' };

  const reservedAt = Date.parse(current.reserved_at ?? '');
  const age = target.now.getTime() - reservedAt;
  if (Number.isFinite(reservedAt) && age < STALE_ISSUING_MS) {
    return { ok: false, reason: 'already_issuing', retryAfterMs: Math.max(STALE_ISSUING_MS - age, 0) };
  }
  if (current.managed_credential_ref) {
    await keepStaleKey(c, current, current.managed_credential_ref, nowIso);
    return { ok: false, reason: 'lifetime_used' };
  }
  if (current.creation_started_at) return { ok: false, reason: 'lifetime_used' };

  const [reclaimed] = await runOnEntitlements(db, [
    db
      .prepare(
        `UPDATE managed_entitlements
            SET issue_ref = ?, budget_usd = ?, reserved_at = ?, issued_at = NULL, expires_at = NULL,
                delivered_at = NULL, creation_started_at = NULL, updated_at = ?
          WHERE entitlement_id = ? AND issue_ref = ? AND status = 'issuing'
            AND managed_credential_ref IS NULL AND creation_started_at IS NULL
          RETURNING entitlement_id`,
      )
      .bind(
        target.issueRef,
        MANAGED_TRIAL_BUDGET_POLICY.hardLimit,
        nowIso,
        nowIso,
        current.entitlement_id,
        current.issue_ref,
      ),
  ]);
  return reclaimed?.results.length === 1 ? { ok: true } : { ok: false, reason: 'reservation_failed' };
}

async function keepStaleKey(
  c: Context<BrokerEnv>,
  stale: ManagedEntitlement,
  keyHash: string,
  nowIso: string,
): Promise<void> {
  const db = c.env.BROKER_DB;
  let recorded = false;
  let updateFailed = false;
  try {
    const [updated] = await runOnEntitlements(db, [
      db
        .prepare(
          `UPDATE managed_entitlements
              SET status = 'cleanup_required', issued_at = NULL, expires_at = NULL, delivered_at = NULL, updated_at = ?
            WHERE entitlement_id = ? AND issue_ref = ? AND status = 'issuing' AND managed_credential_ref = ?
            RETURNING entitlement_id`,
        )
        .bind(nowIso, stale.entitlement_id, stale.issue_ref, keyHash),
    ]);
    recorded = updated?.results.length === 1;
  } catch {
    updateFailed = true;
  }
  if (recorded || updateFailed) {
    await deliverManagedCleanupIncident(c.env, {
      issueSource: 'qq',
      managedCredentialRef: keyHash,
      phase: 'stale_reservation',
      cleanupRequiredRecorded: recorded,
      occurredAt: nowIso,
    });
  }
}

async function markCreationStarted(db: D1Database, target: QqAttempt): Promise<boolean> {
  const nowIso = target.now.toISOString();
  const [updated] = await runOnEntitlements(db, [
    db
      .prepare(
        `UPDATE managed_entitlements
            SET creation_started_at = ?, budget_usd = ?, updated_at = ?
          WHERE source = 'qq' AND subject_ref = ? AND issue_ref = ? AND status = 'issuing'
            AND managed_credential_ref IS NULL AND creation_started_at IS NULL
            AND NOT EXISTS (
              SELECT 1 FROM managed_operation_attempts
               WHERE operation_id = ? AND attempt_index = ? AND outcome = 'cleaned'
            )
          RETURNING entitlement_id`,
      )
      .bind(
        nowIso,
        MANAGED_TRIAL_BUDGET_POLICY.hardLimit,
        nowIso,
        target.subjectRef,
        target.issueRef,
        target.attempt.operation.operation_id,
        target.attempt.attemptIndex,
      ),
  ]);
  return updated?.results.length === 1;
}

async function attachKey(db: D1Database, target: QqAttempt, keyHash: string): Promise<boolean> {
  const [updated] = await runOnEntitlements(db, [
    db
      .prepare(
        `UPDATE managed_entitlements
            SET managed_credential_ref = ?, updated_at = ?
          WHERE source = 'qq' AND subject_ref = ? AND issue_ref = ? AND status = 'issuing'
            AND managed_credential_ref IS NULL AND creation_started_at IS NOT NULL
          RETURNING entitlement_id`,
      )
      .bind(keyHash, target.now.toISOString(), target.subjectRef, target.issueRef),
  ]);
  return updated?.results.length === 1;
}

async function releaseReservation(db: D1Database, target: QqAttempt, rejected: boolean): Promise<void> {
  await runOnEntitlements(db, [
    db
      .prepare(
        `DELETE FROM managed_entitlements
          WHERE source = 'qq' AND subject_ref = ? AND issue_ref = ? AND status = 'issuing'
            AND managed_credential_ref IS NULL AND (creation_started_at IS NULL OR ? = 1)`,
      )
      .bind(target.subjectRef, target.issueRef, rejected ? 1 : 0),
  ]);
}

function isLifetimeUsed(entitlement: ManagedEntitlement | null): boolean {
  return (
    entitlement !== null &&
    (entitlement.revoked === 1 ||
      entitlement.status === 'active' ||
      entitlement.status === 'delivery_pending' ||
      entitlement.status === 'cleanup_required')
  );
}

export async function finalizeQqManagedKeyDeliveryAck(
  c: Context<BrokerEnv>,
  input: { deliveryId: string; managedCredentialRef: string; acknowledgedAt: Date },
): Promise<{ acknowledgementStatus: 'acknowledged' | 'already_acknowledged' }> {
  const db = c.env.BROKER_DB;
  const entitlement = await getCredentialEntitlement(db, input.managedCredentialRef);
  if (entitlement?.source !== 'qq') {
    throw new Error('QQ delivery ACK target is missing');
  }
  if (entitlement.revoked === 1 || !['active', 'delivery_pending'].includes(entitlement.status)) {
    throw new Error('QQ delivery ACK target is not pending');
  }
  if (!entitlement.issued_at || !entitlement.expires_at) {
    throw new Error('QQ delivery ACK target is missing entitlement metadata');
  }

  const acknowledgedAtIso = input.acknowledgedAt.toISOString();
  const deliveredAt = entitlement.delivered_at ?? acknowledgedAtIso;
  const network = await extractRequestNetworkMetadata(c, {
    secrets: resolveRequestNetworkIdentitySecrets(c),
    now: new Date(),
  });
  const [, , acknowledged, finalized] = await runOnEntitlements(db, [
    db
      .prepare(
        `UPDATE managed_entitlements
            SET status = 'active', delivered_at = ?, updated_at = ?
          WHERE entitlement_id = ? AND issue_ref = ? AND status = 'delivery_pending' AND managed_credential_ref = ?
            AND EXISTS (
              SELECT 1 FROM managed_key_deliveries
               WHERE delivery_id = ? AND managed_credential_ref = ? AND status = 'pending'
            )`,
      )
      .bind(
        deliveredAt,
        deliveredAt,
        entitlement.entitlement_id,
        entitlement.issue_ref,
        input.managedCredentialRef,
        input.deliveryId,
        input.managedCredentialRef,
      ),
    prepareIssueSuccessInsert(db, {
      issueSource: 'qq',
      subjectRef: entitlement.subject_ref,
      managedCredentialRef: input.managedCredentialRef,
      observedAt: deliveredAt,
      network,
      deliveryId: input.deliveryId,
    }),
    db
      .prepare(
        `UPDATE managed_key_deliveries
            SET status = 'acknowledged', acknowledged_at = ?
          WHERE delivery_id = ? AND issue_source = 'qq' AND managed_credential_ref = ? AND status = 'pending'
            AND EXISTS (
              SELECT 1 FROM managed_entitlements
               WHERE entitlement_id = ? AND issue_ref = ? AND managed_credential_ref = ?
                 AND status = 'active' AND delivered_at IS NOT NULL
            )
            AND EXISTS (
              SELECT 1 FROM broker_issue_success_events WHERE issue_source = 'qq' AND managed_credential_ref = ?
            )`,
      )
      .bind(
        acknowledgedAtIso,
        input.deliveryId,
        input.managedCredentialRef,
        entitlement.entitlement_id,
        entitlement.issue_ref,
        input.managedCredentialRef,
        input.managedCredentialRef,
      ),
    db
      .prepare(
        `SELECT 1 AS finalized
           FROM managed_key_deliveries delivery
           JOIN managed_entitlements entitlement
             ON entitlement.managed_credential_ref = delivery.managed_credential_ref AND entitlement.source = 'qq'
          WHERE delivery.delivery_id = ? AND delivery.issue_source = 'qq' AND delivery.status = 'acknowledged'
            AND entitlement.status = 'active' AND entitlement.revoked = 0 AND entitlement.delivered_at IS NOT NULL
            AND EXISTS (
              SELECT 1 FROM broker_issue_success_events
               WHERE issue_source = 'qq' AND managed_credential_ref = delivery.managed_credential_ref
            )`,
      )
      .bind(input.deliveryId),
  ]);
  if (finalized?.results.length !== 1) {
    throw new Error('QQ delivery ACK finalization failed');
  }
  if (!(await markOperationActiveOnAck(db, input.deliveryId, input.acknowledgedAt))) {
    throw new Error('Managed operation ACK activation failed');
  }

  try {
    const result = await evaluateImmediateAbuseState(db, input.acknowledgedAt);
    await deliverImmediateMonitoringSideEffects(c.env, result);
  } catch (error) {
    console.error('qq_issue_success_monitoring_failed', {
      issue_source: 'qq',
      subject_ref: entitlement.subject_ref,
      managed_credential_ref: input.managedCredentialRef,
      stage: 'evaluate_or_deliver',
      error_name: safeErrorName(error),
      broker_timestamp: new Date().toISOString(),
    });
  }
  return {
    acknowledgementStatus: Number(acknowledged?.meta.changes ?? 0) === 1 ? 'acknowledged' : 'already_acknowledged',
  };
}

async function deriveOptionalOpenRouterUserId(subjectRef: string, configured: unknown): Promise<string | null> {
  const secret = nonEmptyString(configured);
  if (!secret) return null;
  try {
    return await deriveManagedOpenRouterUserId({ issueSource: 'qq', subjectRef, secret });
  } catch {
    return null;
  }
}

function qqBindingRefusedResponse(c: Context<BrokerEnv>, reason: string): Response {
  return publicErrorResponse(c, 400, {
    code: 'invalid_request',
    class: 'terminal',
    subcode: `operation_${reason}`,
    retryAfterMs: null,
    message: `managed operation binding ${reason}`,
    entitlement: null,
  });
}

function abuseDecisionResponse(c: Context<BrokerEnv>, decision: AbuseDecision): Response {
  return publicErrorResponse(c, decision.status, {
    code: decision.code,
    class: decision.class,
    subcode: decision.subcode,
    retryAfterMs: decision.retryAfterMs,
    message: decision.message,
    entitlement: null,
  });
}

function reservationRefusedResponse(
  c: Context<BrokerEnv>,
  reservation: Exclude<QqReservation, { ok: true }>,
): Response {
  switch (reservation.reason) {
    case 'lifetime_used':
      return qqLifetimeUsedResponse(c);
    case 'already_issuing':
      return publicErrorResponse(c, 409, {
        code: 'trial_not_eligible',
        class: 'retryable',
        subcode: 'qq_already_issuing',
        retryAfterMs: reservation.retryAfterMs,
        message: 'QQ managed issuance is already in progress',
        entitlement: null,
      });
    case 'reservation_failed':
      return publicErrorResponse(c, 500, {
        code: 'internal_error',
        class: 'retryable',
        subcode: 'entitlement_reservation_failed',
        message: 'Managed entitlement reservation failed',
        entitlement: null,
      });
  }
}

function qqLifetimeUsedResponse(c: Context<BrokerEnv>): Response {
  return publicErrorResponse(c, 409, {
    code: 'trial_not_eligible',
    class: 'terminal',
    subcode: 'qq_lifetime_used',
    message: 'QQ subject has already used a managed trial',
    entitlement: null,
  });
}

function safeErrorName(error: unknown): string {
  if (!(error instanceof Error)) return 'UnknownFailure';
  return ['Error', 'TypeError', 'OpenRouterManagementError'].includes(error.name) ? error.name : 'Error';
}
