import type { Context } from 'hono';

import {
  checkActiveIssuanceBrake,
  extractRequestNetworkMetadata,
  getManagedDailyIssuanceCapState,
  resolveRequestNetworkIdentitySecrets,
  type AbuseDecision,
} from './abuse-controls';

import {
  bindOperationForIssue,
  buildManagedOperationStatusBodyWithDelivery,
  createManagedOperationChildKey,
  failManagedOperationTerminal,
  markOperationActiveOnAck,
  type ManagedOperationRecord as StrictManagedOperationRecord,
  getManagedOperationStatusSnapshot,
  listManagedOperationAttempts,
  markAttemptUnknown,
  operationBindingResponseBody,
  reconcileUnknownAttempt,
  providerKeyNameForOperationAttempt,
  recordAttemptCredential,
  startManagedOperationAttempt,
  transitionOperationToPostCreateState,
  hasOtherLiveOperation,
  findConflictingOperationDelivery,
  releaseUnstartedOperationAttempt,
  restoreUnstartedOperationAttempt,
} from './managed-operation';
import {
  deliverManagedCleanupIncident,
  deliverImmediateMonitoringSideEffects,
  evaluateImmediateAbuseState,
  prepareIssueSuccessInsert,
  recordIssueSuccess,
} from './abuse-monitoring';
import {
  errorResponse as publicErrorResponse,
  internalErrorResponse,
} from './broker-error';
import type { BrokerBindings, BrokerEnv } from './contract';
import {
  buildManagedCleanupRequiredAuditPayload,
  getManagedIssuanceSourcePolicy,
} from './managed-issuance';

import { createManagedKeyDelivery } from './managed-key-delivery';
import {
  assignManagedGuardrail,
  cleanupManagedChildKey,
  isDefinitiveManagedChildKeyCreateRejection,
  OpenRouterManagementError,
  type ManagedChildKeyCleanupResult,
} from './openrouter-management';
import { deriveManagedOpenRouterUserId } from './openrouter-user-id';
import { usEgressFetch } from './us-egress';
import {
  QQ_MANAGED_ENTITLEMENT_STALE_ISSUING_POLICY,
  type QqManagedEntitlementRecord,
} from './persistence';

import { resolveNetworkIdentityWriteMode } from './network-identity';

import { nonEmptyString } from './public-input';
import { MANAGED_TRIAL_POLICY } from './trial-policy';

const QQ_ISSUE_REF_PREFIX = 'qq-issue-v1_';
const ISSUE_SOURCE = 'qq' as const;
const MANAGED_KEY_DELIVERY_ACK_TTL_MS = 15 * 60_000;

interface QqManagedIssueInput {
  qqSubjectRef: string;
  now: Date;
  deliveryAckSupported?: boolean;
  installationId: string | null;
  operationId: string | null;
  resumeToken: string | null;
}

type QqReservationResult =
  | { ok: true; issueRef: string }
  | { ok: false; reason: 'lifetime_used' }
  | { ok: false; reason: 'already_issuing'; retryAfterMs: number | null }
  | { ok: false; reason: 'reservation_failed' };

export async function issueQqManagedEntitlement(
  c: Context<BrokerEnv>,
  input: QqManagedIssueInput,
): Promise<Response> {
  const nowIso = input.now.toISOString();
  const sourcePolicy = getManagedIssuanceSourcePolicy(ISSUE_SOURCE);
  const issueMetadata = {
    issueSource: ISSUE_SOURCE,
    subjectRef: input.qqSubjectRef,
    issueRef: createIssueRef(),
  };
  let reservationCreated = false;
  let childKey: { rawKey: string; hash: string } | null = null;
  let childKeyAttached = false;
  let childKeyCreationStarted = false;
  const issueBudgetUsd = sourcePolicy.budget_usd;
  let boundOperation: StrictManagedOperationRecord | null = null;
  let boundAttemptIndex: number | null = null;
  let previousAttemptCount: number | null = null;
  let previousCurrentAttemptIndex: number | null = null;

  try {
    const currentEntitlement = await getQqManagedEntitlement(
      c.env.BROKER_DB,
      input.qqSubjectRef,
    );
    if (isLifetimeBlockingQqEntitlement(currentEntitlement)) {
      return qqLifetimeUsedResponse(c);
    }

    const brakeDecision = await checkActiveIssuanceBrake(
      c.env.BROKER_DB,
      currentEntitlement,
    );
    if (brakeDecision) {
      return abuseDecisionResponse(c, brakeDecision);
    }

    const operationBinding = input.operationId
      ? await bindOperationForIssue(c.env.BROKER_DB, {
          operationId: input.operationId,
          resumeToken: input.resumeToken,
          issueSource: ISSUE_SOURCE,
          subjectRef: input.qqSubjectRef,
          installationId: input.installationId,
          devicePublicKey: null,
          now: input.now,
        })
      : null;
    if (operationBinding && operationBinding.status !== 'proceed') {
      if (operationBinding.status === 'invalid') {
        return publicErrorResponse(c, 400, {
          code: 'invalid_request',
          class: 'terminal',
          subcode: `operation_${operationBinding.reason}`,
          retryAfterMs: null,
          message: `managed operation binding ${operationBinding.reason}`,
          entitlement: null,
        });
      }
      const attempts = await listManagedOperationAttempts(c.env.BROKER_DB, operationBinding.operation.operation_id);
      return c.json(operationBindingResponseBody(operationBinding.operation, attempts));
    }
    boundOperation = operationBinding && operationBinding.status === 'proceed' ? operationBinding.operation : null;
    if (boundOperation) {
      const deliveryConflict = await findConflictingOperationDelivery(c.env.BROKER_DB, {
        issueSource: 'qq',
        subjectRef: input.qqSubjectRef,
        installationId: input.installationId,
        excludeOperationId: boundOperation.operation_id,
      });
      if (deliveryConflict) {
        const blocking = await getManagedOperationStatusSnapshot(c.env.BROKER_DB, deliveryConflict.operationId);
        if (blocking) {
          const blockingAttempts = await listManagedOperationAttempts(c.env.BROKER_DB, deliveryConflict.operationId);
          return c.json(operationBindingResponseBody(blocking, blockingAttempts));
        }
      }
      previousAttemptCount = boundOperation.attempt_count;
      previousCurrentAttemptIndex = boundOperation.current_attempt_index;
      const started = await startManagedOperationAttempt(c.env.BROKER_DB, boundOperation, input.now);
      if (!started.ok) {
        const attempts = await listManagedOperationAttempts(c.env.BROKER_DB, boundOperation.operation_id);
        const current = await getManagedOperationStatusSnapshot(c.env.BROKER_DB, boundOperation.operation_id);
        return c.json(operationBindingResponseBody(current ?? boundOperation, attempts));
      }
      boundAttemptIndex = started.attempt.attempt_index;
      boundOperation = { ...boundOperation, current_attempt_index: boundAttemptIndex, attempt_count: boundAttemptIndex };
    }
    const reservation = await reserveQqManagedEntitlement(c.env, {
      qqSubjectRef: input.qqSubjectRef,
      issueRef: issueMetadata.issueRef,
      budgetUsd: sourcePolicy.budget_usd,
      now: input.now,
      nowIso,
    });
    if (!reservation.ok) {
      if (
        boundOperation &&
        boundAttemptIndex !== null &&
        previousAttemptCount !== null &&
        previousCurrentAttemptIndex !== null
      ) {
        await restoreUnstartedOperationAttempt(
          c.env.BROKER_DB,
          boundOperation.operation_id,
          boundAttemptIndex,
          {
            previousAttemptCount,
            previousCurrentAttemptIndex,
            now: input.now,
            terminal: reservation.reason === 'lifetime_used',
          },
        );
      }
      return qqReservationErrorResponse(c, reservation);
    }
    reservationCreated = true;

    const cap = await getManagedDailyIssuanceCapState(c.env.BROKER_DB, input.now, {
      excludeCurrent: issueMetadata,
    });
    if (cap.reached) {
      await releaseQqReservationBeforeChildKey(c.env.BROKER_DB, {
        qqSubjectRef: input.qqSubjectRef,
        issueRef: issueMetadata.issueRef,
      });
      reservationCreated = false;
      if (
        boundOperation &&
        boundAttemptIndex !== null &&
        previousAttemptCount !== null &&
        previousCurrentAttemptIndex !== null
      ) {
        await restoreUnstartedOperationAttempt(
          c.env.BROKER_DB,
          boundOperation.operation_id,
          boundAttemptIndex,
          {
            previousAttemptCount,
            previousCurrentAttemptIndex,
            now: input.now,
          },
        );
      }
      return publicErrorResponse(c, 503, {
        code: 'issuance_suspended',
        class: 'retryable',
        subcode: 'global_cap_reached',
        retryAfterMs: cap.retryAfterMs,
        message: 'Daily managed issuance cap reached',
        entitlement: null,
      });
    }

    const issuedAt = nowIso;
    const deliveredAt = nowIso;
    const expiresAt = addMonthsUtc(
      input.now,
      MANAGED_TRIAL_POLICY.entitlement.issuance.expiry.durationMonths,
    ).toISOString();

    childKeyCreationStarted = await markQqChildKeyCreationStarted(
      c.env.BROKER_DB,
      {
        qqSubjectRef: input.qqSubjectRef,
        issueRef: issueMetadata.issueRef,
        budgetUsd: issueBudgetUsd,
        nowIso,
      },
    );
    if (!childKeyCreationStarted) {
      throw new Error('QQ managed child key creation start persistence failed');
    }

    childKey = await createManagedOperationChildKey(c.env.BROKER_DB, boundOperation?.operation_id ?? null, boundAttemptIndex, {
      managementApiKey: c.env.OPENROUTER_MANAGEMENT_API_KEY,
      issueSource: ISSUE_SOURCE,
      subjectRef: input.qqSubjectRef,
      issueRef: issueMetadata.issueRef,
      expiresAt,
      limitUsd: issueBudgetUsd,
      fetchImpl: usEgressFetch(c.env),
      ...(boundOperation && boundAttemptIndex !== null
        ? {
            keyName: providerKeyNameForOperationAttempt(
              boundOperation.operation_id,
              'qq',
              boundAttemptIndex,
            ),
          }
        : {}),
    });

    const attached = await attachManagedCredentialToQqReservation(c.env.BROKER_DB, {
      qqSubjectRef: input.qqSubjectRef,
      issueRef: issueMetadata.issueRef,
      managedCredentialRef: childKey.hash,
      nowIso,
    });
    if (!attached) {
      throw new Error('QQ managed child key reservation attachment failed');
    }
    childKeyAttached = true;
    if (boundOperation && boundAttemptIndex !== null) {
      if (!(await recordAttemptCredential(c.env.BROKER_DB, boundOperation.operation_id, boundAttemptIndex, childKey.hash, input.now))) throw new Error('managed attempt is no longer owned');
    }

    await assignManagedGuardrail({
      managementApiKey: c.env.OPENROUTER_MANAGEMENT_API_KEY,
      guardrailId: c.env.OPENROUTER_MANAGED_GUARDRAIL_ID,
      keyHash: childKey.hash,
      fetchImpl: usEgressFetch(c.env),
    });

    if (input.deliveryAckSupported === true) {
      const pending = await markQqReservationDeliveryPending(c.env.BROKER_DB, {
        qqSubjectRef: input.qqSubjectRef,
        issueRef: issueMetadata.issueRef,
        managedCredentialRef: childKey.hash,
        budgetUsd: issueBudgetUsd,
        issuedAt,
        expiresAt,
        nowIso,
      });
      if (!pending) {
        throw new Error('QQ managed entitlement delivery-pending transition failed');
      }
      const deliveryAckExpiresAt = new Date(
        input.now.getTime() + MANAGED_KEY_DELIVERY_ACK_TTL_MS,
      );
      const delivery = await createManagedKeyDelivery(c.env.BROKER_DB, {
        issueSource: ISSUE_SOURCE,
        subjectRef: input.qqSubjectRef,
        installationId: input.installationId,
        managedCredentialRef: childKey.hash,
        createdAt: input.now,
        expiresAt: deliveryAckExpiresAt,
        operationId: boundOperation?.operation_id ?? null,
        attemptIndex: boundAttemptIndex,
      });
      if (boundOperation) {
        const settled = await transitionOperationToPostCreateState(c.env.BROKER_DB, c.env.OPENROUTER_MANAGEMENT_API_KEY, boundOperation.operation_id, boundOperation.current_attempt_index, 'DELIVERY_PENDING', input.now);
        if (!settled || settled.state !== 'DELIVERY_PENDING') {
          throw new Error('QQ managed operation delivery-pending transition failed');
        }
      }
      const openRouterUserId = await deriveOptionalOpenRouterUserId({
        subjectRef: input.qqSubjectRef,
        secret: c.env.OPENROUTER_MANAGED_USER_HMAC_SECRET,
      });
      return c.json({
        ok: true,
        status: 'delivery_pending',
        qq_subject_ref: input.qqSubjectRef,
        openrouter_api_key: childKey.rawKey,
        managed_credential_ref: childKey.hash,
        expires_at: expiresAt,
        delivery_ack_required: true,
        delivery_id: delivery.deliveryId,
        delivery_ack_token: delivery.deliveryAckToken,
        delivery_ack_expires_at: deliveryAckExpiresAt.toISOString(),
        ...(openRouterUserId ? { openrouter_user_id: openRouterUserId } : {}),
      });
    }

    const activated = await activateQqReservation(c.env.BROKER_DB, {
      qqSubjectRef: input.qqSubjectRef,
      issueRef: issueMetadata.issueRef,
      managedCredentialRef: childKey.hash,
      budgetUsd: issueBudgetUsd,
      issuedAt,
      expiresAt,
      deliveredAt,
    });
    if (!activated) {
      throw new Error('QQ managed entitlement activation failed');
    }
    if (boundOperation) {
      const settled = await transitionOperationToPostCreateState(c.env.BROKER_DB, c.env.OPENROUTER_MANAGEMENT_API_KEY, boundOperation.operation_id, boundOperation.current_attempt_index, 'ACTIVE', input.now);
      if (!settled || settled.state !== 'ACTIVE') {
        throw new Error('QQ managed operation activation transition failed');
      }
    }

    await runQqIssueSuccessMonitoring(c, {
      qqSubjectRef: input.qqSubjectRef,
      managedCredentialRef: childKey.hash,
      observedAt: issuedAt,
      now: input.now,
    });

    const openRouterUserId = await deriveOptionalOpenRouterUserId({
      subjectRef: input.qqSubjectRef,
      secret: c.env.OPENROUTER_MANAGED_USER_HMAC_SECRET,
    });

    return c.json({
      ok: true,
      status: 'issued',
      qq_subject_ref: input.qqSubjectRef,
      openrouter_api_key: childKey.rawKey,
      managed_credential_ref: childKey.hash,
      expires_at: expiresAt,
      ...(openRouterUserId ? { openrouter_user_id: openRouterUserId } : {}),
    });
  } catch (error) {
    if (
      !childKey &&
      error instanceof OpenRouterManagementError &&
      error.createdChildKey
    ) {
      childKey = error.createdChildKey;
    }
    const definitiveCreateRejection =
      isDefinitiveManagedChildKeyCreateRejection(error);
    const restoredUnstarted =
      boundOperation !== null &&
      boundAttemptIndex !== null &&
      childKey === null &&
      !childKeyCreationStarted &&
      !definitiveCreateRejection &&
      previousAttemptCount !== null &&
      previousCurrentAttemptIndex !== null
        ? await restoreUnstartedOperationAttempt(
            c.env.BROKER_DB,
            boundOperation.operation_id,
            boundAttemptIndex,
            {
              previousAttemptCount,
              previousCurrentAttemptIndex,
              now: input.now,
            },
          )
        : false;

    if (boundOperation && boundAttemptIndex !== null) {
      if (childKey) {
        await recordAttemptCredential(c.env.BROKER_DB, boundOperation.operation_id, boundAttemptIndex, childKey.hash, input.now);
      }
      if (!restoredUnstarted) {
        await markAttemptUnknown(c.env.BROKER_DB, boundOperation.operation_id, boundAttemptIndex, input.now);
      }
    }
    let boundProviderCleanupVerified = false;
    if (boundOperation && definitiveCreateRejection) {
      await failManagedOperationTerminal(c.env.BROKER_DB, boundOperation, input.now, 'terminal_provider_failure');
    } else if (boundOperation && boundAttemptIndex !== null && !restoredUnstarted) {
      const reconciled = await reconcileUnknownAttempt(c.env.BROKER_DB, c.env.OPENROUTER_MANAGEMENT_API_KEY, { ...boundOperation, current_attempt_index: boundAttemptIndex }, input.now);
      boundProviderCleanupVerified = reconciled?.state === 'RETRY_READY' || reconciled?.state === 'CLEAN';
    }

    if (reservationCreated) {
      if (!childKey) {
        if (
          !childKeyCreationStarted ||
          definitiveCreateRejection ||
          boundProviderCleanupVerified
        ) {
          const release = childKeyCreationStarted
            ? releaseStartedQqReservationWithoutChildKey
            : bestEffortReleaseQqReservationBeforeChildKey;
          await release(c.env.BROKER_DB, {
            qqSubjectRef: input.qqSubjectRef,
            issueRef: issueMetadata.issueRef,
          });
        } else {
          await deliverManagedCleanupIncident(c.env, {
            issueSource: ISSUE_SOURCE,
            managedCredentialRef: null,
            phase: 'managed_issue',
            cleanupRequiredRecorded: false,
            occurredAt: nowIso,
          });
        }
      } else {
        if (!boundOperation) await handleQqManagedChildKeyFailure(c, {
          qqSubjectRef: input.qqSubjectRef,
          issueRef: issueMetadata.issueRef,
          childKey,
          childKeyAttached,
          nowIso,
          error,
          providerCleanupHandled: boundProviderCleanupVerified,
        });
      }
    }

    return internalErrorResponse(c);
  }
}

export async function executeQqResumeIssuance(
  c: Context<BrokerEnv>,
  input: {
    operation: StrictManagedOperationRecord;
    attemptIndex: number;
    previousAttemptCount: number;
    previousCurrentAttemptIndex: number;
    hasLiveDelivery: boolean;
    now: Date;
    nowIso: string;
  },
): Promise<Response> {
  const db = c.env.BROKER_DB;
  const operation = input.operation;
  const restoreInput = {
    previousAttemptCount: input.previousAttemptCount,
    previousCurrentAttemptIndex: input.previousCurrentAttemptIndex,
    now: input.now,
  };
  const qqSubjectRef = operation.subject_ref;
  const installationId = operation.installation_id;
  const sourcePolicy = getManagedIssuanceSourcePolicy(ISSUE_SOURCE);
  const issueBudgetUsd = sourcePolicy.budget_usd;
  const issueRef = createIssueRef();
  let childKey: { rawKey: string; hash: string } | null = null;
  let childKeyCreationStarted = false;
  const staleEntitlement = await getQqManagedEntitlement(db, qqSubjectRef);
  if (
    staleEntitlement?.status === 'delivery_pending' &&
    staleEntitlement.managed_credential_ref &&
    !input.hasLiveDelivery
  ) {
    const issuedAttempts = await listManagedOperationAttempts(db, operation.operation_id);
    const ownsStaleCredential = issuedAttempts.some((attempt) => attempt.managed_credential_ref === staleEntitlement?.managed_credential_ref);
    if (!ownsStaleCredential) {
      const blocked = await hasOtherLiveOperation(db, {
        issueSource: 'qq',
        subjectRef: qqSubjectRef,
        installationId: installationId,
        excludeOperationId: operation.operation_id,
      });
      if (blocked) {
        await restoreUnstartedOperationAttempt(db, operation.operation_id, input.attemptIndex, restoreInput);
        const attempts = await listManagedOperationAttempts(db, operation.operation_id);
        const current = await getManagedOperationStatusSnapshot(db, operation.operation_id);
        return c.json(await buildManagedOperationStatusBodyWithDelivery(db, current ?? operation, attempts));
      }
    }
    await recordAttemptCredential(
      db,
      operation.operation_id,
      input.attemptIndex,
      staleEntitlement.managed_credential_ref,
      input.now,
    );
    await markAttemptUnknown(db, operation.operation_id, input.attemptIndex, input.now);
    const current = await getManagedOperationStatusSnapshot(db, operation.operation_id);
    if (current) {
      await reconcileUnknownAttempt(db, c.env.OPENROUTER_MANAGEMENT_API_KEY, { ...current, current_attempt_index: input.attemptIndex }, input.now);
    }
    const attempts = await listManagedOperationAttempts(db, operation.operation_id);
    const reconciled = await getManagedOperationStatusSnapshot(db, operation.operation_id);
    return c.json(await buildManagedOperationStatusBodyWithDelivery(db, reconciled ?? operation, attempts));
  }
  try {
    const currentEntitlement = await getQqManagedEntitlement(db, qqSubjectRef);
    if (currentEntitlement && isLifetimeBlockingQqEntitlement(currentEntitlement)) {
      await restoreUnstartedOperationAttempt(db, operation.operation_id, input.attemptIndex, {
        ...restoreInput,
        terminal: true,
      });
      const attempts = await listManagedOperationAttempts(db, operation.operation_id);
      const terminal = await getManagedOperationStatusSnapshot(db, operation.operation_id);
      return c.json(await buildManagedOperationStatusBodyWithDelivery(db, terminal ?? operation, attempts));
    }
    const brakeDecision = await checkActiveIssuanceBrake(db, currentEntitlement);
    if (brakeDecision) {
      await restoreUnstartedOperationAttempt(db, operation.operation_id, input.attemptIndex, restoreInput);
      return abuseDecisionResponse(c, brakeDecision);
    }
    const reservation = await reserveQqManagedEntitlement(c.env, {
      qqSubjectRef,
      issueRef,
      budgetUsd: sourcePolicy.budget_usd,
      now: input.now,
      nowIso: input.nowIso,
    });
    if (!reservation.ok) {
      if (reservation.reason === 'lifetime_used') {
        await restoreUnstartedOperationAttempt(db, operation.operation_id, input.attemptIndex, {
          ...restoreInput,
          terminal: true,
        });
        const attempts = await listManagedOperationAttempts(db, operation.operation_id);
        const terminal = await getManagedOperationStatusSnapshot(db, operation.operation_id);
        return c.json(await buildManagedOperationStatusBodyWithDelivery(db, terminal ?? operation, attempts));
      }
      await restoreUnstartedOperationAttempt(db, operation.operation_id, input.attemptIndex, restoreInput);
      return qqReservationErrorResponse(c, reservation);
    }
    const cap = await getManagedDailyIssuanceCapState(db, input.now, {
      excludeCurrent: { issueSource: ISSUE_SOURCE, subjectRef: qqSubjectRef, issueRef },
    });
    if (cap.reached) {
      await releaseQqReservationBeforeChildKey(db, { qqSubjectRef, issueRef });
      await restoreUnstartedOperationAttempt(db, operation.operation_id, input.attemptIndex, restoreInput);
      return publicErrorResponse(c, 503, {
        code: 'issuance_suspended',
        class: 'retryable',
        subcode: 'global_cap_reached',
        retryAfterMs: cap.retryAfterMs,
        message: 'Daily managed issuance cap reached',
        entitlement: null,
      });
    }
    const issuedAt = input.nowIso;
    const expiresAt = addMonthsUtc(
      input.now,
      MANAGED_TRIAL_POLICY.entitlement.issuance.expiry.durationMonths,
    ).toISOString();
    childKeyCreationStarted = await markQqChildKeyCreationStarted(db, {
      qqSubjectRef,
      issueRef,
      budgetUsd: issueBudgetUsd,
      nowIso: input.nowIso,
    });
    if (!childKeyCreationStarted) {
      throw new Error('QQ managed child key creation start persistence failed');
    }
    childKey = await createManagedOperationChildKey(db, operation.operation_id, input.attemptIndex, {
      managementApiKey: c.env.OPENROUTER_MANAGEMENT_API_KEY,
      issueSource: ISSUE_SOURCE,
      subjectRef: qqSubjectRef,
      issueRef,
      expiresAt,
      limitUsd: issueBudgetUsd,
      keyName: providerKeyNameForOperationAttempt(operation.operation_id, 'qq', input.attemptIndex),
      fetchImpl: usEgressFetch(c.env),
    });
    const attached = await attachManagedCredentialToQqReservation(db, {
      qqSubjectRef,
      issueRef,
      managedCredentialRef: childKey.hash,
      nowIso: input.nowIso,
    });
    if (!attached) {
      throw new Error('QQ managed child key reservation attachment failed');
    }
    if (!(await recordAttemptCredential(db, operation.operation_id, input.attemptIndex, childKey.hash, input.now))) throw new Error('managed attempt is no longer owned');
    await assignManagedGuardrail({
      managementApiKey: c.env.OPENROUTER_MANAGEMENT_API_KEY,
      guardrailId: c.env.OPENROUTER_MANAGED_GUARDRAIL_ID,
      keyHash: childKey.hash,
      fetchImpl: usEgressFetch(c.env),
    });
    const pending = await markQqReservationDeliveryPending(db, {
      qqSubjectRef,
      issueRef,
      managedCredentialRef: childKey.hash,
      budgetUsd: issueBudgetUsd,
      issuedAt,
      expiresAt,
      nowIso: input.nowIso,
    });
    if (!pending) {
      throw new Error('QQ managed entitlement delivery-pending transition failed');
    }
    const deliveryAckExpiresAt = new Date(input.now.getTime() + MANAGED_KEY_DELIVERY_ACK_TTL_MS);
    const delivery = await createManagedKeyDelivery(db, {
      issueSource: ISSUE_SOURCE,
      subjectRef: qqSubjectRef,
      installationId: installationId,
      managedCredentialRef: childKey.hash,
      createdAt: input.now,
      expiresAt: deliveryAckExpiresAt,
      operationId: operation.operation_id,
      attemptIndex: input.attemptIndex,
    });
    const settled = await transitionOperationToPostCreateState(db, c.env.OPENROUTER_MANAGEMENT_API_KEY, operation.operation_id, input.attemptIndex, 'DELIVERY_PENDING', input.now);
    if (!settled || settled.state !== 'DELIVERY_PENDING') {
      const attempts = await listManagedOperationAttempts(db, operation.operation_id);
      const current = await getManagedOperationStatusSnapshot(db, operation.operation_id);
      return c.json(await buildManagedOperationStatusBodyWithDelivery(db, current ?? operation, attempts));
    }
    const openRouterUserId = await deriveOptionalOpenRouterUserId({
      subjectRef: qqSubjectRef,
      secret: c.env.OPENROUTER_MANAGED_USER_HMAC_SECRET,
    });
    return c.json({
      ok: true,
      status: 'delivery_pending',
      qq_subject_ref: qqSubjectRef,
      openrouter_api_key: childKey.rawKey,
      managed_credential_ref: childKey.hash,
      expires_at: expiresAt,
      delivery_ack_required: true,
      delivery_id: delivery.deliveryId,
      delivery_ack_token: delivery.deliveryAckToken,
      delivery_ack_expires_at: deliveryAckExpiresAt.toISOString(),
      ...(openRouterUserId ? { openrouter_user_id: openRouterUserId } : {}),
    });
  } catch (error) {
    if (
      !childKey &&
      error instanceof OpenRouterManagementError &&
      error.createdChildKey
    ) {
      childKey = error.createdChildKey;
    }
    if (childKey) {
      await recordAttemptCredential(db, operation.operation_id, input.attemptIndex, childKey.hash, input.now);
    }
    const definitiveCreateRejection =
      isDefinitiveManagedChildKeyCreateRejection(error);
    const restoredUnstarted =
      childKey === null && !childKeyCreationStarted && !definitiveCreateRejection
        ? await restoreUnstartedOperationAttempt(
            db,
            operation.operation_id,
            input.attemptIndex,
            restoreInput,
          )
        : false;
    if (!restoredUnstarted) {
      await markAttemptUnknown(db, operation.operation_id, input.attemptIndex, input.now);
    }
    if (definitiveCreateRejection) {
      await failManagedOperationTerminal(db, operation, input.now, 'terminal_provider_failure');
      const attempts = await listManagedOperationAttempts(db, operation.operation_id);
      const terminal = await getManagedOperationStatusSnapshot(db, operation.operation_id);
      return c.json(await buildManagedOperationStatusBodyWithDelivery(db, terminal ?? operation, attempts));
    }
    if (!childKeyCreationStarted) {
      await bestEffortReleaseQqReservationBeforeChildKey(db, { qqSubjectRef, issueRef });
      if (!restoredUnstarted) {
        await releaseUnstartedOperationAttempt(db, operation.operation_id, input.attemptIndex, input.now);
      }
    }
    const attempts = await listManagedOperationAttempts(db, operation.operation_id);
    const current = await getManagedOperationStatusSnapshot(db, operation.operation_id);
    return c.json(await buildManagedOperationStatusBodyWithDelivery(db, current ?? operation, attempts));
  }
}


async function reserveQqManagedEntitlement(
  env: Pick<
    BrokerBindings,
    'BROKER_DB' | 'DISCORD_IMMEDIATE_ALERT_WEBHOOK_URL'
  >,
  input: {
    qqSubjectRef: string;
    issueRef: string;
    budgetUsd: number;
    now: Date;
    nowIso: string;
  },
): Promise<QqReservationResult> {
  const db = env.BROKER_DB;
  const insertResult = await db
    .prepare(
      `INSERT INTO qq_managed_entitlements (
          qq_subject_ref,
          status,
          issue_ref,
          managed_credential_ref,
          budget_usd,
          reserved_at,
          issued_at,
          expires_at,
          delivered_at,
          created_at,
          updated_at
        ) VALUES (?, 'issuing', ?, NULL, ?, ?, NULL, NULL, NULL, ?, ?)
        ON CONFLICT(qq_subject_ref) DO NOTHING`,
    )
    .bind(
      input.qqSubjectRef,
      input.issueRef,
      input.budgetUsd,
      input.nowIso,
      input.nowIso,
      input.nowIso,
    )
    .run();
  if (Number(insertResult.meta.changes ?? 0) === 1) {
    return { ok: true, issueRef: input.issueRef };
  }

  const current = await getQqManagedEntitlement(db, input.qqSubjectRef);
  if (!current) {
    return { ok: false, reason: 'reservation_failed' };
  }
  if (isLifetimeBlockingQqEntitlement(current)) {
    return { ok: false, reason: 'lifetime_used' };
  }
  if (current.status !== 'issuing') {
    return { ok: false, reason: 'reservation_failed' };
  }

  if (!isStaleQqIssuingReservation(current, input.now)) {
    return {
      ok: false,
      reason: 'already_issuing',
      retryAfterMs: retryAfterStaleIssuingTtl(current, input.now),
    };
  }

  if (current.managed_credential_ref) {
    let cleanupRequiredRecorded = false;
    let stateUpdateFailed = false;
    try {
      cleanupRequiredRecorded = await markStaleQqIssuingCleanupRequired(db, {
        qqSubjectRef: input.qqSubjectRef,
        issueRef: current.issue_ref,
        managedCredentialRef: current.managed_credential_ref,
        nowIso: input.nowIso,
      });
    } catch {
      stateUpdateFailed = true;
    }
    if (cleanupRequiredRecorded || stateUpdateFailed) {
      await deliverManagedCleanupIncident(env, {
        issueSource: 'qq',
        managedCredentialRef: current.managed_credential_ref,
        phase: 'stale_reservation',
        cleanupRequiredRecorded,
        occurredAt: input.nowIso,
      });
    }
    return { ok: false, reason: 'lifetime_used' };
  }

  if (current.child_key_creation_started_at) {
    return { ok: false, reason: 'lifetime_used' };
  }

  const reclaimResult = await db
    .prepare(
      `UPDATE qq_managed_entitlements
          SET issue_ref = ?,
              budget_usd = ?,
              reserved_at = ?,
              issued_at = NULL,
              expires_at = NULL,
              delivered_at = NULL,
              child_key_creation_started_at = NULL,
              updated_at = ?
        WHERE qq_subject_ref = ?
          AND issue_ref = ?
          AND status = 'issuing'
          AND managed_credential_ref IS NULL
          AND child_key_creation_started_at IS NULL`,
    )
    .bind(
      input.issueRef,
      input.budgetUsd,
      input.nowIso,
      input.nowIso,
      input.qqSubjectRef,
      current.issue_ref,
    )
    .run();

  return Number(reclaimResult.meta.changes ?? 0) === 1
    ? { ok: true, issueRef: input.issueRef }
    : { ok: false, reason: 'reservation_failed' };
}

async function getQqManagedEntitlement(
  db: D1Database,
  qqSubjectRef: string,
): Promise<QqManagedEntitlementRecord | null> {
  return db
    .prepare(
      `SELECT qq_subject_ref, status, issue_ref, managed_credential_ref,
              budget_usd, reserved_at, issued_at, expires_at, delivered_at,
              child_key_creation_started_at, created_at, updated_at
         FROM qq_managed_entitlements
        WHERE qq_subject_ref = ?`,
    )
    .bind(qqSubjectRef)
    .first<QqManagedEntitlementRecord>();
}

async function markQqChildKeyCreationStarted(
  db: D1Database,
  input: {
    qqSubjectRef: string;
    issueRef: string;
    budgetUsd: number;
    nowIso: string;
  },
): Promise<boolean> {
  const result = await db
    .prepare(
      `UPDATE qq_managed_entitlements
          SET child_key_creation_started_at = ?, budget_usd = ?, updated_at = ?
        WHERE qq_subject_ref = ?
          AND issue_ref = ?
          AND status = 'issuing'
          AND managed_credential_ref IS NULL
          AND child_key_creation_started_at IS NULL`,
    )
    .bind(
      input.nowIso,
      input.budgetUsd,
      input.nowIso,
      input.qqSubjectRef,
      input.issueRef,
    )
    .run();
  return Number(result.meta.changes ?? 0) === 1;
}

function isLifetimeBlockingQqEntitlement(
  entitlement: QqManagedEntitlementRecord | null,
): boolean {
  return (
    entitlement?.status === 'active' ||
    entitlement?.status === 'delivery_pending' ||
    entitlement?.status === 'cleanup_required' ||
    entitlement?.status === 'revoked'
  );
}

function isStaleQqIssuingReservation(
  entitlement: QqManagedEntitlementRecord,
  now: Date,
): boolean {
  const reservedAtMs = Date.parse(entitlement.reserved_at);
  if (!Number.isFinite(reservedAtMs)) {
    return true;
  }

  return now.getTime() - reservedAtMs >= staleIssuingTtlMs();
}

function retryAfterStaleIssuingTtl(
  entitlement: QqManagedEntitlementRecord,
  now: Date,
): number | null {
  const reservedAtMs = Date.parse(entitlement.reserved_at);
  if (!Number.isFinite(reservedAtMs)) {
    return null;
  }

  return Math.max(reservedAtMs + staleIssuingTtlMs() - now.getTime(), 0);
}

function staleIssuingTtlMs(): number {
  return QQ_MANAGED_ENTITLEMENT_STALE_ISSUING_POLICY.ttlMinutes * 60_000;
}

async function attachManagedCredentialToQqReservation(
  db: D1Database,
  input: {
    qqSubjectRef: string;
    issueRef: string;
    managedCredentialRef: string;
    nowIso: string;
  },
): Promise<boolean> {
  const result = await db
    .prepare(
      `UPDATE qq_managed_entitlements
          SET managed_credential_ref = ?,
              updated_at = ?
        WHERE qq_subject_ref = ?
          AND issue_ref = ?
          AND status = 'issuing'
          AND managed_credential_ref IS NULL
          AND child_key_creation_started_at IS NOT NULL`,
    )
    .bind(
      input.managedCredentialRef,
      input.nowIso,
      input.qqSubjectRef,
      input.issueRef,
    )
    .run();

  return Number(result.meta.changes ?? 0) === 1;
}

async function activateQqReservation(
  db: D1Database,
  input: {
    qqSubjectRef: string;
    issueRef: string;
    managedCredentialRef: string;
    budgetUsd: number;
    issuedAt: string;
    expiresAt: string;
    deliveredAt: string;
  },
): Promise<boolean> {
  const result = await db
    .prepare(
      `UPDATE qq_managed_entitlements
          SET status = 'active',
              managed_credential_ref = ?,
              budget_usd = ?,
              issued_at = ?,
              expires_at = ?,
              delivered_at = ?,
              updated_at = ?
        WHERE qq_subject_ref = ?
          AND issue_ref = ?
          AND status IN ('issuing', 'delivery_pending')
          AND managed_credential_ref = ?`,
    )
    .bind(
      input.managedCredentialRef,
      input.budgetUsd,
      input.issuedAt,
      input.expiresAt,
      input.deliveredAt,
      input.deliveredAt,
      input.qqSubjectRef,
      input.issueRef,
      input.managedCredentialRef,
    )
    .run();

  return Number(result.meta.changes ?? 0) === 1;
}

async function markQqReservationDeliveryPending(
  db: D1Database,
  input: {
    qqSubjectRef: string;
    issueRef: string;
    managedCredentialRef: string;
    budgetUsd: number;
    issuedAt: string;
    expiresAt: string;
    nowIso: string;
  },
): Promise<boolean> {
  const result = await db
    .prepare(
      `UPDATE qq_managed_entitlements
          SET status = 'delivery_pending',
              managed_credential_ref = ?,
              budget_usd = ?,
              issued_at = ?,
              expires_at = ?,
              delivered_at = NULL,
              updated_at = ?
        WHERE qq_subject_ref = ?
          AND issue_ref = ?
          AND status = 'issuing'
          AND managed_credential_ref = ?`,
    )
    .bind(
      input.managedCredentialRef,
      input.budgetUsd,
      input.issuedAt,
      input.expiresAt,
      input.nowIso,
      input.qqSubjectRef,
      input.issueRef,
      input.managedCredentialRef,
    )
    .run();

  return Number(result.meta.changes ?? 0) === 1;
}

export async function finalizeQqManagedKeyDeliveryAck(
  c: Context<BrokerEnv>,
  input: {
    deliveryId: string;
    managedCredentialRef: string;
    acknowledgedAt: Date;
  },
): Promise<{
  acknowledgementStatus: 'acknowledged' | 'already_acknowledged';
}> {
  const entitlement = await c.env.BROKER_DB.prepare(
    `SELECT qq_subject_ref, status, issue_ref, managed_credential_ref,
            budget_usd, reserved_at, issued_at, expires_at, delivered_at,
            child_key_creation_started_at, created_at, updated_at
       FROM qq_managed_entitlements
      WHERE managed_credential_ref = ?`,
  )
    .bind(input.managedCredentialRef)
    .first<QqManagedEntitlementRecord>();
  if (!entitlement) {
    throw new Error('QQ delivery ACK target is missing');
  }
  const delivery = await c.env.BROKER_DB.prepare(
    `SELECT installation_id
       FROM managed_key_deliveries
      WHERE delivery_id = ?
        AND issue_source = 'qq'
        AND managed_credential_ref = ?`,
  )
    .bind(input.deliveryId, input.managedCredentialRef)
    .first<{ installation_id: string | null }>();
  if (!delivery) {
    throw new Error('QQ delivery ACK metadata is missing');
  }
  const alreadyActive = entitlement.status === 'active';
  if (!alreadyActive && entitlement.status !== 'delivery_pending') {
    throw new Error('QQ delivery ACK target is not pending');
  }
  if (!entitlement.issued_at || !entitlement.expires_at) {
    throw new Error('QQ delivery ACK target is missing entitlement metadata');
  }

  const acknowledgedAtIso = input.acknowledgedAt.toISOString();
  const deliveredAt = entitlement.delivered_at ?? acknowledgedAtIso;
  const network = await extractRequestNetworkMetadata(c, { secrets: resolveRequestNetworkIdentitySecrets(c), now: new Date() });
  const netMode = await resolveNetworkIdentityWriteMode(c.env.BROKER_DB);
  const results = await c.env.BROKER_DB.batch([
    c.env.BROKER_DB.prepare(
      `UPDATE qq_managed_entitlements
          SET status = 'active',
              delivered_at = ?,
              updated_at = ?
        WHERE qq_subject_ref = ?
          AND issue_ref = ?
          AND status = 'delivery_pending'
          AND managed_credential_ref = ?
          AND EXISTS (
            SELECT 1 FROM managed_key_deliveries
             WHERE delivery_id = ?
               AND managed_credential_ref = ?
               AND status = 'pending'
          )`,
    ).bind(
      deliveredAt,
      deliveredAt,
      entitlement.qq_subject_ref,
      entitlement.issue_ref,
      input.managedCredentialRef,
      input.deliveryId,
      input.managedCredentialRef,
    ),
    prepareIssueSuccessInsert(c.env.BROKER_DB, {
      issueSource: ISSUE_SOURCE,
      subjectRef: entitlement.qq_subject_ref,
      managedCredentialRef: input.managedCredentialRef,
      observedAt: deliveredAt,
      network,
      deliveryId: input.deliveryId,
    }, netMode),
    c.env.BROKER_DB.prepare(
      `UPDATE managed_key_deliveries
          SET status = 'acknowledged', acknowledged_at = ?
        WHERE delivery_id = ?
          AND managed_credential_ref = ?
          AND status = 'pending'
          AND EXISTS (
            SELECT 1 FROM qq_managed_entitlements
             WHERE qq_subject_ref = ?
               AND issue_ref = ?
               AND managed_credential_ref = ?
               AND status = 'active'
               AND delivered_at IS NOT NULL
          )
          AND EXISTS (
            SELECT 1 FROM broker_issue_success_events
             WHERE issue_source = 'qq'
               AND managed_credential_ref = ?
          )`,
    ).bind(
      acknowledgedAtIso,
      input.deliveryId,
      input.managedCredentialRef,
      entitlement.qq_subject_ref,
      entitlement.issue_ref,
      input.managedCredentialRef,
      input.managedCredentialRef,
    ),
  ]);
  const finalized = await c.env.BROKER_DB.prepare(
    `SELECT 1 AS finalized
       FROM managed_key_deliveries AS delivery
       JOIN qq_managed_entitlements AS entitlement
         ON entitlement.managed_credential_ref = delivery.managed_credential_ref
      WHERE delivery.delivery_id = ?
        AND delivery.status = 'acknowledged'
        AND entitlement.status = 'active'
        AND entitlement.delivered_at IS NOT NULL
        AND EXISTS (
          SELECT 1 FROM broker_issue_success_events
           WHERE issue_source = 'qq'
             AND managed_credential_ref = delivery.managed_credential_ref
        )
        `,
  )
    .bind(input.deliveryId)
    .first<{ finalized: number }>();
  if (Number(finalized?.finalized ?? 0) !== 1) {
    throw new Error('QQ delivery ACK finalization failed');
  }
  const operationActivated = await markOperationActiveOnAck(c.env.BROKER_DB, input.deliveryId, input.acknowledgedAt);
  if (!operationActivated) {
    throw new Error('Managed operation ACK activation failed');
  }

  try {
    await runQqIssueSuccessMonitoring(c, {
      qqSubjectRef: entitlement.qq_subject_ref,
      managedCredentialRef: input.managedCredentialRef,
      observedAt: deliveredAt,
      now: input.acknowledgedAt,
    });
  } catch {
  }

  return {
    acknowledgementStatus:
      Number(results[2]?.meta.changes ?? 0) === 1
        ? 'acknowledged'
        : 'already_acknowledged',
  };
}



async function releaseQqReservationBeforeChildKey(
  db: D1Database,
  input: {
    qqSubjectRef: string;
    issueRef: string;
  },
): Promise<void> {
  await db
    .prepare(
      `DELETE FROM qq_managed_entitlements
        WHERE qq_subject_ref = ?
          AND issue_ref = ?
          AND status = 'issuing'
          AND managed_credential_ref IS NULL
          AND child_key_creation_started_at IS NULL`,
    )
    .bind(input.qqSubjectRef, input.issueRef)
    .run();
}

async function bestEffortReleaseQqReservationBeforeChildKey(
  db: D1Database,
  input: {
    qqSubjectRef: string;
    issueRef: string;
  },
): Promise<void> {
  try {
    await releaseQqReservationBeforeChildKey(db, input);
  } catch {
    // Keep public failure bounded; a later request sees the still-issuing row.
  }
}

async function releaseQqReservationAfterManagedCleanup(
  db: D1Database,
  input: {
    qqSubjectRef: string;
    issueRef: string;
    managedCredentialRef: string;
  },
): Promise<void> {
  await db
    .prepare(
      `DELETE FROM qq_managed_entitlements
        WHERE qq_subject_ref = ?
          AND issue_ref = ?
          AND status IN ('issuing', 'delivery_pending', 'active')
          AND managed_credential_ref = ?`,
    )
    .bind(input.qqSubjectRef, input.issueRef, input.managedCredentialRef)
    .run();
}

async function releaseStartedQqReservationWithoutChildKey(
  db: D1Database,
  input: { qqSubjectRef: string; issueRef: string },
): Promise<void> {
  await db
    .prepare(
      `DELETE FROM qq_managed_entitlements
        WHERE qq_subject_ref = ?
          AND issue_ref = ?
          AND status = 'issuing'
          AND managed_credential_ref IS NULL
          AND child_key_creation_started_at IS NOT NULL`,
    )
    .bind(input.qqSubjectRef, input.issueRef)
    .run();
}

async function markQqCleanupRequired(
  db: D1Database,
  input: {
    qqSubjectRef: string;
    issueRef: string;
    managedCredentialRef: string;
    nowIso: string;
  },
): Promise<boolean> {
  const result = await db
    .prepare(
      `UPDATE qq_managed_entitlements
          SET status = 'cleanup_required',
              managed_credential_ref = ?,
              issued_at = NULL,
              expires_at = NULL,
              delivered_at = NULL,
              updated_at = ?
        WHERE qq_subject_ref = ?
          AND issue_ref = ?
          AND status IN ('issuing', 'delivery_pending', 'active')
          AND managed_credential_ref = ?`,
    )
    .bind(
      input.managedCredentialRef,
      input.nowIso,
      input.qqSubjectRef,
      input.issueRef,
      input.managedCredentialRef,
    )
    .run();
  return Number(result.meta.changes ?? 0) === 1;
}

async function markUnattachedQqCleanupRequired(
  db: D1Database,
  input: {
    qqSubjectRef: string;
    issueRef: string;
    managedCredentialRef: string;
    nowIso: string;
  },
): Promise<boolean> {
  const result = await db
    .prepare(
      `UPDATE qq_managed_entitlements
          SET status = 'cleanup_required',
              managed_credential_ref = ?,
              issued_at = NULL,
              expires_at = NULL,
              delivered_at = NULL,
              updated_at = ?
        WHERE qq_subject_ref = ?
          AND issue_ref = ?
          AND status = 'issuing'
          AND managed_credential_ref IS NULL
          AND child_key_creation_started_at IS NOT NULL`,
    )
    .bind(
      input.managedCredentialRef,
      input.nowIso,
      input.qqSubjectRef,
      input.issueRef,
    )
    .run();
  return Number(result.meta.changes ?? 0) === 1;
}

async function markStaleQqIssuingCleanupRequired(
  db: D1Database,
  input: {
    qqSubjectRef: string;
    issueRef: string;
    managedCredentialRef: string;
    nowIso: string;
  },
): Promise<boolean> {
  const result = await db
    .prepare(
      `UPDATE qq_managed_entitlements
          SET status = 'cleanup_required',
              updated_at = ?
        WHERE qq_subject_ref = ?
          AND issue_ref = ?
          AND status = 'issuing'
          AND managed_credential_ref = ?`,
    )
    .bind(
      input.nowIso,
      input.qqSubjectRef,
      input.issueRef,
      input.managedCredentialRef,
    )
    .run();
  return Number(result.meta.changes ?? 0) === 1;
}
async function handleQqManagedChildKeyFailure(
  c: Context<BrokerEnv>,
  input: {
    qqSubjectRef: string;
    issueRef: string;
    childKey: { rawKey: string; hash: string };
    childKeyAttached: boolean;
    nowIso: string;
    error: unknown;
    providerCleanupHandled?: boolean;
  },
): Promise<void> {
  const cleanup = input.providerCleanupHandled
    ? { ok: true as const }
    : await cleanupManagedChildKey({
        managementApiKey: c.env.OPENROUTER_MANAGEMENT_API_KEY,
        keyHash: input.childKey.hash,
      });

  if (cleanup.ok) {
    try {
      if (input.childKeyAttached) {
        await releaseQqReservationAfterManagedCleanup(c.env.BROKER_DB, {
          qqSubjectRef: input.qqSubjectRef,
          issueRef: input.issueRef,
          managedCredentialRef: input.childKey.hash,
        });
      } else {
        await releaseStartedQqReservationWithoutChildKey(c.env.BROKER_DB, {
          qqSubjectRef: input.qqSubjectRef,
          issueRef: input.issueRef,
        });
      }
    } catch (error) {
      logQqCleanupReleaseFailure({
        qqSubjectRef: input.qqSubjectRef,
        issueRef: input.issueRef,
        managedCredentialRef: input.childKey.hash,
        childKeyAttached: input.childKeyAttached,
        error,
        nowIso: input.nowIso,
      });
      await deliverManagedCleanupIncident(c.env, {
        issueSource: 'qq',
        managedCredentialRef: input.childKey.hash,
        phase: 'managed_issue',
        cleanupRequiredRecorded: false,
        occurredAt: input.nowIso,
      });
    }
    return;
  }

  logQqCleanupRequired({
    qqSubjectRef: input.qqSubjectRef,
    issueRef: input.issueRef,
    managedCredentialRef: input.childKey.hash,
    error: input.error,
    cleanup,
    nowIso: input.nowIso,
  });
  let cleanupRequiredRecorded = false;
  let cleanupStateUpdateFailed = false;
  try {
    if (input.childKeyAttached) {
      cleanupRequiredRecorded = await markQqCleanupRequired(c.env.BROKER_DB, {
        qqSubjectRef: input.qqSubjectRef,
        issueRef: input.issueRef,
        managedCredentialRef: input.childKey.hash,
        nowIso: input.nowIso,
      });
    } else {
      cleanupRequiredRecorded = await markUnattachedQqCleanupRequired(c.env.BROKER_DB, {
        qqSubjectRef: input.qqSubjectRef,
        issueRef: input.issueRef,
        managedCredentialRef: input.childKey.hash,
        nowIso: input.nowIso,
      });
    }
  } catch (markError) {
    cleanupStateUpdateFailed = true;
    logQqCleanupStateUpdateFailure({
      qqSubjectRef: input.qqSubjectRef,
      issueRef: input.issueRef,
      managedCredentialRef: input.childKey.hash,
      childKeyAttached: input.childKeyAttached,
      error: markError,
      nowIso: input.nowIso,
    });
  }
  if (cleanupRequiredRecorded || cleanupStateUpdateFailed) {
    await deliverManagedCleanupIncident(c.env, {
      issueSource: 'qq',
      managedCredentialRef: input.childKey.hash,
      phase: 'managed_issue',
      cleanupRequiredRecorded,
      occurredAt: input.nowIso,
    });
  }
}

function logQqCleanupRequired(input: {
  qqSubjectRef: string;
  issueRef: string;
  managedCredentialRef: string;
  error: unknown;
  cleanup: Extract<ManagedChildKeyCleanupResult, { ok: false }>;
  nowIso: string;
}): void {
  console.error(
    'qq_managed_child_key_cleanup_required',
    buildManagedCleanupRequiredAuditPayload({
      issueSource: ISSUE_SOURCE,
      subjectRef: input.qqSubjectRef,
      issueRef: input.issueRef,
      managedCredentialRef: input.managedCredentialRef,
      failure: input.error,
      cleanupOutcome: cleanupOutcomeReason(input.cleanup),
      brokerTimestamp: input.nowIso,
    }),
  );
}

function cleanupOutcomeReason(
  cleanup: Extract<ManagedChildKeyCleanupResult, { ok: false }>,
): Extract<ManagedChildKeyCleanupResult, { ok: false }>['reason'] {
  return cleanup.reason;
}

function logQqCleanupStateUpdateFailure(input: {
  qqSubjectRef: string;
  issueRef: string;
  managedCredentialRef: string;
  childKeyAttached: boolean;
  error: unknown;
  nowIso: string;
}): void {
  console.error('qq_managed_child_key_cleanup_state_update_failed', {
    issue_source: ISSUE_SOURCE,
    subject_ref: input.qqSubjectRef,
    issue_ref: input.issueRef,
    managed_credential_ref: input.managedCredentialRef,
    child_key_attached: input.childKeyAttached,
    error_name: safeErrorName(input.error),
    broker_timestamp: input.nowIso,
  });
}

function logQqCleanupReleaseFailure(input: {
  qqSubjectRef: string;
  issueRef: string;
  managedCredentialRef: string;
  childKeyAttached: boolean;
  error: unknown;
  nowIso: string;
}): void {
  console.error('qq_managed_child_key_cleanup_release_failed', {
    issue_source: ISSUE_SOURCE,
    subject_ref: input.qqSubjectRef,
    issue_ref: input.issueRef,
    managed_credential_ref: input.managedCredentialRef,
    child_key_attached: input.childKeyAttached,
    error_name: safeErrorName(input.error),
    broker_timestamp: input.nowIso,
  });
}

async function runQqIssueSuccessMonitoring(
  c: Context<BrokerEnv>,
  input: {
    qqSubjectRef: string;
    managedCredentialRef: string;
    observedAt: string;
    now: Date;
  },
): Promise<void> {
  try {
    const network = await extractRequestNetworkMetadata(c, { secrets: resolveRequestNetworkIdentitySecrets(c), now: new Date() });
    await recordIssueSuccess(c.env.BROKER_DB, {
      issueSource: ISSUE_SOURCE,
      subjectRef: input.qqSubjectRef,
      managedCredentialRef: input.managedCredentialRef,
      observedAt: input.observedAt,
      network,
    });
  } catch (error) {
    logQqIssueSuccessMonitoringFailure(input, 'record', error);
    throw error;
  }

  try {
    const monitoringResult = await evaluateImmediateAbuseState(
      c.env.BROKER_DB,
      input.now,
    );
    await deliverImmediateMonitoringSideEffects(c.env, monitoringResult);
  } catch (error) {
    logQqIssueSuccessMonitoringFailure(input, 'evaluate_or_deliver', error);
  }
}

function logQqIssueSuccessMonitoringFailure(
  input: {
    qqSubjectRef: string;
    managedCredentialRef: string;
  },
  stage: 'record' | 'evaluate_or_deliver',
  error: unknown,
): void {
  console.error('qq_issue_success_monitoring_failed', {
    issue_source: ISSUE_SOURCE,
    subject_ref: input.qqSubjectRef,
    managed_credential_ref: input.managedCredentialRef,
    stage,
    error_name: safeErrorName(error),
    broker_timestamp: new Date().toISOString(),
  });
}

async function deriveOptionalOpenRouterUserId(input: {
  subjectRef: string;
  secret: unknown;
}): Promise<string | null> {
  const secret = nonEmptyString(input.secret);
  if (!secret) {
    return null;
  }

  try {
    return await deriveManagedOpenRouterUserId({
      issueSource: ISSUE_SOURCE,
      subjectRef: input.subjectRef,
      secret,
    });
  } catch {
    return null;
  }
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

function qqReservationErrorResponse(
  c: Context<BrokerEnv>,
  reservation: Exclude<QqReservationResult, { ok: true }>,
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

function addMonthsUtc(value: Date, months: number): Date {
  const next = new Date(value.getTime());
  next.setUTCMonth(next.getUTCMonth() + months);
  return next;
}

function createIssueRef(): string {
  return `${QQ_ISSUE_REF_PREFIX}${crypto.randomUUID()}`;
}

function safeErrorName(error: unknown): string {
  if (!(error instanceof Error)) {
    return 'UnknownFailure';
  }

  return ['Error', 'TypeError', 'OpenRouterManagementError'].includes(error.name)
    ? error.name
    : 'Error';
}
