import type { Context } from 'hono';

import {
  checkActiveIssuanceBrake,
  checkVelocityCapHook,
  extractRequestNetworkMetadata,
  getBrokerAbuseControlsConfig,
  getManagedDailyIssuanceCapState,
  getManagedDailyIssuanceCapWindow,
  matchSubjectHook,
  resolveClientIp,
  resolveRequestNetworkIdentitySecrets,
  type AbuseDecision,
} from './abuse-controls';
import {
  deliverImmediateMonitoringSideEffects,
  evaluateImmediateAbuseState,
  prepareIssueSuccessInsert,
} from './abuse-monitoring';
import { errorResponse as publicErrorResponse, installationUpgradeRequired } from './broker-error';
import type { BrokerEnv } from './contract';
import { installationProofAlgorithm } from './crypto';
import type { ManagedIssueTiming } from './issue-timing';
import {
  COUNTED_IN_WINDOW,
  DISCORD_HARDWARE_USED,
  discordHardwareValues,
  getCredentialEntitlement,
  getInstallationEntitlement,
  IN_PROGRESS,
  isDiscordHardwareUsed,
  runOnEntitlements,
} from './managed-entitlements';
import {
  issueManagedKey,
  operationStatusResponse,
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
  saveOperationIssuanceContext,
} from './managed-operation';
import { getInstallationEntitlementRecord, RELEASABLE } from './managed-state';
import type { InstallationRecord, OpenRouterEntitlementRecord } from './persistence';
import { MANAGED_TRIAL_BUDGET_POLICY } from './trial-policy';

export const DISCORD_USER_REF_VERSION = 1;
export const DISCORD_ISSUE_ENDPOINT = 'POST /v1/providers/openrouter/discord/issue';

type BindingConflict =
  | 'installation_binding_mismatch'
  | 'device_public_key_registered'
  | 'installation_upgrade_required';

interface DiscordRefusal {
  subcode:
    | BindingConflict
    | 'discord_lifetime_used'
    | 'hardware_duplicate'
    | 'global_cap_reached'
    | 'discord_installation_already_issuing'
    | 'entitlement_reservation_failed';
  retryAfterMs?: number | null;
}

export interface DiscordReservationInput {
  installationId: string;
  devicePublicKey: string;
  hardwareHash: string;
  hardwareHashSaltVersion: number;
  appVersion: string;
  discordUserRef: string;
  sessionHash: string | null;
  now: Date;
}

const TERMINAL_REFUSALS: Record<DiscordRefusal['subcode'], boolean> = {
  discord_lifetime_used: true,
  hardware_duplicate: true,
  installation_binding_mismatch: true,
  device_public_key_registered: true,
  installation_upgrade_required: true,
  global_cap_reached: false,
  discord_installation_already_issuing: false,
  entitlement_reservation_failed: false,
};

export function discordRules(
  c: Context<BrokerEnv>,
  input: DiscordReservationInput,
  attempt: StartedAttempt,
): Omit<IssueRules, 'reserve' | 'spendProof' | 'failed'> {
  const operationId = attempt.operation.operation_id;
  return {
    source: 'discord',
    issueRef: input.sessionHash,
    devicePublicKey: input.devicePublicKey,
    keyOwner: { installationId: input.installationId, releaseSessionRef: input.sessionHash ?? operationId },
    beginCreation: async () => true,
    holdKey: async () => null,
    keepUnknownCreation: () => keepUnknownCreation(c.env.BROKER_DB, input, operationId),
    release: async () => undefined,
    offered: async ({ key, expiresAt, deliveryId, deliveryAckToken, deliveryAckExpiresAt }) => ({
      openrouter_api_key: key.rawKey,
      managed_credential_ref: key.hash,
      expires_at: expiresAt,
      delivery_ack_required: true,
      delivery_id: deliveryId,
      delivery_ack_token: deliveryAckToken,
      delivery_ack_expires_at: deliveryAckExpiresAt,
    }),
  };
}

export async function reserveForDiscordIssue(
  c: Context<BrokerEnv>,
  input: DiscordReservationInput,
  attempt: StartedAttempt,
): Promise<IssueRefusal | null> {
  const refused = await reserve(c.env.BROKER_DB, input, attempt.operation.operation_id);
  return refused
    ? { terminal: TERMINAL_REFUSALS[refused.subcode], respond: () => refusalResponse(c, refused) }
    : null;
}

export async function resumeDiscordManagedEntitlement(
  c: Context<BrokerEnv>,
  request: {
    attempt: StartedAttempt;
    devicePublicKey: string;
    hasLiveDelivery: boolean;
    timing: ManagedIssueTiming;
    now: Date;
  },
): Promise<Response> {
  const { attempt, devicePublicKey, timing, now } = request;
  const { operation } = attempt;
  timing.operationId = operation.operation_id;
  timing.mark('preflight');
  const {
    installation_id: installationId,
    hardware_hash: hardwareHash,
    hardware_hash_salt_version: hardwareHashSaltVersion,
    app_version: appVersion,
  } = operation;
  if (!installationId || !hardwareHash || hardwareHashSaltVersion === null || !appVersion) {
    throw new Error('discord resume issuance context is missing after eligibility check');
  }
  const input: DiscordReservationInput = {
    installationId,
    devicePublicKey,
    hardwareHash,
    hardwareHashSaltVersion,
    appVersion,
    discordUserRef: operation.subject_ref,
    sessionHash: null,
    now,
  };
  return issueManagedKey(c, {
    attempt,
    rules: {
      ...discordRules(c, input, attempt),
      admit: () => admitResume(c, input),
      reserve: () => reserveResumed(c, input, attempt, request.hasLiveDelivery),
      spendProof: async () => true,
      failed: () => operationStatusResponse(c, operation),
    },
    resumed: true,
    timing,
    now,
  });
}

async function admitResume(c: Context<BrokerEnv>, input: DiscordReservationInput): Promise<IssueRefusal | null> {
  const db = c.env.BROKER_DB;
  const requestContext = {
    endpoint: DISCORD_ISSUE_ENDPOINT,
    now: input.now,
    ip: resolveClientIp(c),
    networkIdentitySecrets: resolveRequestNetworkIdentitySecrets(c),
    installationId: input.installationId,
    hardwareHash: input.hardwareHash,
  };
  const policy = (await matchSubjectHook(db, requestContext)) ?? (await checkVelocityCapHook(db, requestContext));
  const entitlement = await getInstallationEntitlementRecord(db, input.installationId);
  const decision = policy ?? (await checkActiveIssuanceBrake(db, entitlement));
  return decision ? { terminal: false, respond: () => decisionResponse(c, decision, entitlement) } : null;
}

async function reserveResumed(
  c: Context<BrokerEnv>,
  input: DiscordReservationInput,
  attempt: StartedAttempt,
  hasLiveDelivery: boolean,
): Promise<IssueRefusal | null> {
  const db = c.env.BROKER_DB;
  const refuse = (refusal: DiscordRefusal): IssueRefusal => ({
    terminal: TERMINAL_REFUSALS[refusal.subcode],
    respond: () =>
      refusal.subcode === 'discord_installation_already_issuing'
        ? operationStatusResponse(c, attempt.operation)
        : refusalResponse(c, refusal),
  });
  const conflict = { terminal: false, respond: () => operationStatusResponse(c, attempt.operation) };

  const existing = await getInstallationEntitlement(db, input.installationId);
  const installation = await getInstallation(db, input.installationId);
  if (installation?.device_public_key !== input.devicePublicKey) {
    return refuse({ subcode: 'installation_binding_mismatch' });
  }
  if (!existing || existing.source !== 'discord') {
    const refused = await reserve(db, input, null);
    return refused ? refuse(refused) : null;
  }
  if (existing.subject_ref !== input.discordUserRef) {
    return refuse({ subcode: 'installation_binding_mismatch' });
  }
  if (existing.revoked === 1 || existing.status === 'active' || existing.status === 'expired') {
    return refuse({ subcode: 'discord_lifetime_used' });
  }
  if (existing.managed_credential_ref) {
    if (existing.status !== 'delivery_pending' || !hasLiveDelivery) {
      await settleStaleKey(c, input, attempt, existing.managed_credential_ref);
    }
    return conflict;
  }

  const nowIso = input.now.toISOString();
  const { maxCount, windowDays } = (await getBrokerAbuseControlsConfig(db)).newActiveEntitlementsPerDay;
  const window = getManagedDailyIssuanceCapWindow(input.now, windowDays);
  const others = `(
    SELECT COUNT(*) FROM managed_entitlements
     WHERE counted_at >= ? AND counted_at < ? AND entitlement_id <> ?
  )`;
  const otherValues = [window.startIso, window.endIso, existing.entitlement_id];
  const [counted, reopened] = await runOnEntitlements<{ others?: number }>(db, [
    db.prepare(`SELECT ${others} AS others`).bind(...otherValues),
    db
      .prepare(
        `UPDATE managed_entitlements
            SET status = 'issuing', issue_ref = NULL, issued_at = NULL, expires_at = NULL, delivered_at = NULL,
                reserved_at = CASE WHEN ? IS NULL OR ${others} < ? THEN ? ELSE reserved_at END,
                updated_at = ?
          WHERE entitlement_id = ? AND source = 'discord' AND subject_ref = ? AND installation_id = ?
            AND revoked = 0 AND ${IN_PROGRESS}
            AND EXISTS (SELECT 1 FROM installations WHERE installation_id = ? AND device_public_key = ?)
          RETURNING entitlement_id`,
      )
      .bind(
        maxCount,
        ...otherValues,
        maxCount,
        nowIso,
        nowIso,
        existing.entitlement_id,
        input.discordUserRef,
        input.installationId,
        input.installationId,
        input.devicePublicKey,
      ),
  ]);
  if (reopened?.results.length !== 1) return conflict;

  const owner = { installationId: input.installationId, subjectRef: input.discordUserRef };
  if (await isDiscordHardwareUsed(db, hardware(input), owner)) {
    return refuse({ subcode: 'hardware_duplicate' });
  }
  if (maxCount !== null && Number(counted?.results[0]?.others) >= maxCount) {
    return refuse({ subcode: 'global_cap_reached', retryAfterMs: window.end.getTime() - input.now.getTime() });
  }
  const bound = await updateInstallation(db, input).run();
  return Number(bound.meta.changes ?? 0) === 1 ? null : refuse({ subcode: 'entitlement_reservation_failed' });
}

async function settleStaleKey(
  c: Context<BrokerEnv>,
  input: DiscordReservationInput,
  attempt: StartedAttempt,
  keyHash: string,
): Promise<void> {
  const db = c.env.BROKER_DB;
  const operationId = attempt.operation.operation_id;
  const attempts = await listManagedOperationAttempts(db, operationId);
  const ownsKey = attempts.some((entry) => entry.managed_credential_ref === keyHash);
  const blocked =
    !ownsKey &&
    (await hasOtherLiveOperation(db, {
      issueSource: 'discord',
      subjectRef: input.discordUserRef,
      installationId: input.installationId,
      excludeOperationId: operationId,
    }));
  if (!blocked) {
    await recordAttemptCredential(db, operationId, attempt.attemptIndex, keyHash, input.now);
  }
  await markAttemptUnknown(db, operationId, attempt.attemptIndex, input.now);
  if (blocked) return;
  const current = await getManagedOperationStatusSnapshot(db, operationId);
  if (current) {
    await reconcileUnknownAttempt(
      db,
      c.env.OPENROUTER_MANAGEMENT_API_KEY,
      { ...current, current_attempt_index: attempt.attemptIndex },
      input.now,
    );
  }
}

async function reserve(
  db: D1Database,
  input: DiscordReservationInput,
  contextOperationId: string | null,
): Promise<DiscordRefusal | null> {
  try {
    const conflict = await bindInstallation(db, input);
    if (conflict) return { subcode: conflict };
    if (contextOperationId) {
      await saveOperationIssuanceContext(db, contextOperationId, input, input.now);
    }

    const { known, reserved } = await insertReservation(db, input);
    if (reserved) return null;
    const lostBinding = await getInstallationBindingConflict(db, input);
    if (lostBinding) return { subcode: lostBinding };
    if (known) return { subcode: 'discord_lifetime_used' };

    const owner = { installationId: input.installationId, subjectRef: input.discordUserRef };
    if (await isDiscordHardwareUsed(db, hardware(input), owner)) return { subcode: 'hardware_duplicate' };
    const current = await getInstallationEntitlement(db, input.installationId);
    if (
      current?.source === 'discord' &&
      current.revoked === 0 &&
      ['issuing', 'delivery_pending', 'cleanup_required'].includes(current.status)
    ) {
      return { subcode: 'discord_installation_already_issuing' };
    }
    const cap = await getManagedDailyIssuanceCapState(db, input.now);
    if (cap.reached) return { subcode: 'global_cap_reached', retryAfterMs: cap.retryAfterMs };
    return { subcode: 'entitlement_reservation_failed' };
  } catch {
    await releaseReservation(db, input);
    return { subcode: 'entitlement_reservation_failed' };
  }
}

async function insertReservation(
  db: D1Database,
  input: DiscordReservationInput,
): Promise<{ known: boolean; reserved: boolean }> {
  const nowIso = input.now.toISOString();
  const owner = { installationId: input.installationId, subjectRef: input.discordUserRef };
  const { maxCount, windowDays } = (await getBrokerAbuseControlsConfig(db)).newActiveEntitlementsPerDay;
  const window = getManagedDailyIssuanceCapWindow(input.now, windowDays);
  const [known, reserved] = await runOnEntitlements(db, [
    db
      .prepare(`SELECT 1 AS known FROM managed_entitlements WHERE source = 'discord' AND subject_ref = ?`)
      .bind(input.discordUserRef),
    db
      .prepare(
        `INSERT INTO managed_entitlements (
            source, subject_ref, subject_version, installation_id, status, issue_ref, budget_usd, reserved_at,
            hardware_hash, hardware_hash_salt_version, created_at, updated_at
          )
          SELECT 'discord', ?, ?, ?, 'issuing', ?, ?, ?, ?, ?, ?, ?
           WHERE NOT EXISTS (SELECT 1 FROM managed_entitlements WHERE source = 'discord' AND subject_ref = ?)
             AND NOT ${DISCORD_HARDWARE_USED}
             AND ${maxCount === null ? '1 = 1' : `${COUNTED_IN_WINDOW} < ?`}
             AND EXISTS (SELECT 1 FROM installations WHERE installation_id = ? AND device_public_key = ?)
          ON CONFLICT(installation_id) WHERE installation_id IS NOT NULL AND budget_usd IS NOT NULL DO UPDATE SET
            source = excluded.source, subject_ref = excluded.subject_ref, subject_version = excluded.subject_version,
            status = excluded.status, issue_ref = excluded.issue_ref, managed_credential_ref = NULL,
            budget_usd = excluded.budget_usd, reserved_at = excluded.reserved_at, issued_at = NULL,
            expires_at = NULL, delivered_at = NULL, hardware_hash = excluded.hardware_hash,
            hardware_hash_salt_version = excluded.hardware_hash_salt_version, release_session_ref = NULL,
            release_token_hash = NULL, release_token_expires_at = NULL, created_at = excluded.created_at,
            updated_at = excluded.updated_at
          WHERE source = 'trial' AND ${RELEASABLE}
            AND (managed_credential_ref IS NULL OR managed_credential_ref NOT GLOB '__issue_lock__:*')
            AND NOT EXISTS (
              SELECT 1 FROM installation_issue_finalizations held
               WHERE held.installation_id = managed_entitlements.installation_id
                 AND held.managed_credential_ref IS NOT NULL
            )
          RETURNING entitlement_id`,
      )
      .bind(
        input.discordUserRef,
        DISCORD_USER_REF_VERSION,
        input.installationId,
        input.sessionHash,
        MANAGED_TRIAL_BUDGET_POLICY.hardLimit,
        nowIso,
        input.hardwareHash,
        input.hardwareHashSaltVersion,
        nowIso,
        nowIso,
        input.discordUserRef,
        ...discordHardwareValues(hardware(input), owner),
        ...(maxCount === null ? [] : [window.startIso, window.endIso, maxCount]),
        input.installationId,
        input.devicePublicKey,
      ),
    updateInstallation(
      db,
      input,
      `AND EXISTS (
        SELECT 1 FROM managed_entitlements
         WHERE source = 'discord' AND subject_ref = ? AND installation_id = ? AND issue_ref IS ?
           AND status = 'issuing' AND reserved_at = ?
      )`,
      [input.discordUserRef, input.installationId, input.sessionHash, nowIso],
    ),
  ]);
  return { known: known?.results.length === 1, reserved: reserved?.results.length === 1 };
}

function hardware(input: DiscordReservationInput): { hash: string; saltVersion: number } {
  return { hash: input.hardwareHash, saltVersion: input.hardwareHashSaltVersion };
}

async function releaseReservation(db: D1Database, input: DiscordReservationInput): Promise<void> {
  await runOnEntitlements(db, [
    db
      .prepare(
        `DELETE FROM managed_entitlements
          WHERE source = 'discord' AND subject_ref = ? AND installation_id = ? AND issue_ref IS ?
            AND revoked = 0 AND status = 'issuing' AND managed_credential_ref IS NULL AND reserved_at = ?`,
      )
      .bind(input.discordUserRef, input.installationId, input.sessionHash, input.now.toISOString()),
  ]);
}

async function keepUnknownCreation(
  db: D1Database,
  input: DiscordReservationInput,
  operationId: string,
): Promise<boolean> {
  const shared = await hasOtherLiveOperation(db, {
    issueSource: 'discord',
    subjectRef: input.discordUserRef,
    installationId: input.installationId,
    excludeOperationId: operationId,
  });
  if (shared) return false;
  const [updated] = await runOnEntitlements(db, [
    db
      .prepare(
        `UPDATE managed_entitlements
            SET status = 'cleanup_required', delivered_at = NULL, updated_at = ?
          WHERE source = 'discord' AND subject_ref = ? AND installation_id = ? AND issue_ref IS ?
            AND revoked = 0 AND status = 'issuing' AND managed_credential_ref IS NULL
          RETURNING entitlement_id`,
      )
      .bind(input.now.toISOString(), input.discordUserRef, input.installationId, input.sessionHash),
  ]);
  return updated?.results.length === 1;
}

async function bindInstallation(db: D1Database, input: DiscordReservationInput): Promise<BindingConflict | null> {
  const nowIso = input.now.toISOString();
  const insertIfAbsent = db
    .prepare(
      `INSERT OR IGNORE INTO installations (
          installation_id, device_public_key, hardware_hash, hardware_hash_salt_version, app_version,
          created_at, last_seen_at
        ) SELECT ?, ?, ?, ?, ?, ?, ? WHERE ? = 'ml-dsa-44'`,
    )
    .bind(
      input.installationId,
      input.devicePublicKey,
      input.hardwareHash,
      input.hardwareHashSaltVersion,
      input.appVersion,
      nowIso,
      nowIso,
      installationProofAlgorithm(input.devicePublicKey),
    );
  const [installation, registered] = await db.batch<InstallationRecord>([
    installationStatement(db, input.installationId),
    registeredKeyStatement(db, input.devicePublicKey),
    insertIfAbsent,
  ]);
  return bindingConflict(input, installation?.results[0], registered?.results[0]);
}

function updateInstallation(
  db: D1Database,
  input: DiscordReservationInput,
  condition = '',
  values: (string | null)[] = [],
): D1PreparedStatement {
  return db
    .prepare(
      `UPDATE installations
          SET hardware_hash = ?, hardware_hash_salt_version = ?, app_version = ?, challenge = NULL,
              challenge_expires_at = NULL, challenge_salt_version = NULL, last_seen_at = ?
        WHERE installation_id = ? AND device_public_key = ? ${condition}`,
    )
    .bind(
      input.hardwareHash,
      input.hardwareHashSaltVersion,
      input.appVersion,
      input.now.toISOString(),
      input.installationId,
      input.devicePublicKey,
      ...values,
    );
}

export async function getInstallationBindingConflict(
  db: D1Database,
  input: { installationId: string; devicePublicKey: string; existingInstallation?: InstallationRecord | null },
): Promise<BindingConflict | null> {
  const [registered, installation] = await db.batch<InstallationRecord>([
    registeredKeyStatement(db, input.devicePublicKey),
    ...(input.existingInstallation === undefined ? [installationStatement(db, input.installationId)] : []),
  ]);
  return bindingConflict(input, input.existingInstallation ?? installation?.results[0], registered?.results[0]);
}

function bindingConflict(
  input: { installationId: string; devicePublicKey: string },
  installation: InstallationRecord | undefined,
  registered: InstallationRecord | undefined,
): BindingConflict | null {
  if (installation && installation.device_public_key !== input.devicePublicKey) {
    return 'installation_binding_mismatch';
  }
  if (registered && registered.installation_id !== input.installationId) {
    return 'device_public_key_registered';
  }
  if (!installation && installationProofAlgorithm(input.devicePublicKey) === 'ed25519') {
    return 'installation_upgrade_required';
  }
  return null;
}

export async function getInstallation(db: D1Database, installationId: string): Promise<InstallationRecord | null> {
  return installationStatement(db, installationId).first<InstallationRecord>();
}

function installationStatement(db: D1Database, installationId: string): D1PreparedStatement {
  return db.prepare('SELECT * FROM installations WHERE installation_id = ?').bind(installationId);
}

function registeredKeyStatement(db: D1Database, devicePublicKey: string): D1PreparedStatement {
  return db.prepare('SELECT * FROM installations WHERE device_public_key = ?').bind(devicePublicKey);
}

export async function finalizeDiscordManagedKeyDeliveryAck(
  c: Context<BrokerEnv>,
  input: { deliveryId: string; managedCredentialRef: string; acknowledgedAt: Date },
): Promise<{ acknowledgementStatus: 'acknowledged' | 'already_acknowledged' }> {
  const db = c.env.BROKER_DB;
  const entitlement = await getCredentialEntitlement(db, input.managedCredentialRef);
  if (!entitlement || entitlement.source === 'qq') {
    throw new Error('Discord delivery ACK target is missing');
  }
  if (entitlement.revoked === 1 || !['active', 'delivery_pending'].includes(entitlement.status)) {
    throw new Error('Discord delivery ACK target is not pending');
  }
  const { installation_id: installationId, issued_at: issuedAt, expires_at: expiresAt } = entitlement;
  if (entitlement.source !== 'discord' || !installationId || !issuedAt || !expiresAt) {
    throw new Error('Discord delivery ACK target is missing entitlement metadata');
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
          WHERE entitlement_id = ? AND managed_credential_ref = ? AND revoked = 0 AND status = 'delivery_pending'
            AND EXISTS (
              SELECT 1 FROM managed_key_deliveries
               WHERE delivery_id = ? AND managed_credential_ref = ? AND status = 'pending'
            )`,
      )
      .bind(
        deliveredAt,
        deliveredAt,
        entitlement.entitlement_id,
        input.managedCredentialRef,
        input.deliveryId,
        input.managedCredentialRef,
      ),
    prepareIssueSuccessInsert(db, {
      installationId,
      managedCredentialRef: input.managedCredentialRef,
      observedAt: deliveredAt,
      network,
      deliveryId: input.deliveryId,
    }),
    db
      .prepare(
        `UPDATE managed_key_deliveries
            SET status = 'acknowledged', acknowledged_at = ?
          WHERE delivery_id = ? AND managed_credential_ref = ? AND status = 'pending'
            AND EXISTS (
              SELECT 1 FROM managed_entitlements
               WHERE entitlement_id = ? AND managed_credential_ref = ? AND revoked = 0 AND status = 'active'
                 AND delivered_at IS NOT NULL
            )
            AND EXISTS (
              SELECT 1 FROM broker_issue_success_events WHERE issue_source = 'discord' AND managed_credential_ref = ?
            )`,
      )
      .bind(
        acknowledgedAtIso,
        input.deliveryId,
        input.managedCredentialRef,
        entitlement.entitlement_id,
        input.managedCredentialRef,
        input.managedCredentialRef,
      ),
    db
      .prepare(
        `SELECT 1 AS finalized
           FROM managed_key_deliveries delivery
           JOIN managed_entitlements entitlement
             ON entitlement.managed_credential_ref = delivery.managed_credential_ref AND entitlement.source = 'discord'
          WHERE delivery.delivery_id = ? AND delivery.status = 'acknowledged'
            AND entitlement.revoked = 0 AND entitlement.status = 'active' AND entitlement.delivered_at IS NOT NULL
            AND EXISTS (
              SELECT 1 FROM broker_issue_success_events
               WHERE issue_source = 'discord' AND managed_credential_ref = delivery.managed_credential_ref
            )`,
      )
      .bind(input.deliveryId),
  ]);
  if (finalized?.results.length !== 1) {
    throw new Error('Discord delivery ACK finalization failed');
  }
  if (!(await markOperationActiveOnAck(db, input.deliveryId, input.acknowledgedAt))) {
    throw new Error('Managed operation ACK activation failed');
  }
  await runIssueSuccessMonitoring(c, {
    installationId,
    managedCredentialRef: input.managedCredentialRef,
    now: input.acknowledgedAt,
  });
  return {
    acknowledgementStatus: Number(acknowledged?.meta.changes ?? 0) === 1 ? 'acknowledged' : 'already_acknowledged',
  };
}

async function runIssueSuccessMonitoring(
  c: Context<BrokerEnv>,
  input: { installationId: string; managedCredentialRef: string; now: Date },
): Promise<void> {
  const logFailure = (stage: 'record_or_evaluate' | 'deliver_side_effects', error: unknown): void =>
    console.error('discord_issue_success_monitoring_failed', {
      installation_id: input.installationId,
      managed_credential_ref: input.managedCredentialRef,
      stage,
      error_message: error instanceof Error ? error.message : String(error),
      broker_timestamp: new Date().toISOString(),
    });
  const monitoring = await evaluateImmediateAbuseState(c.env.BROKER_DB, input.now).catch((error: unknown) => {
    logFailure('record_or_evaluate', error);
    throw error;
  });
  const sideEffects = deliverImmediateMonitoringSideEffects(c.env, monitoring).catch((error: unknown) =>
    logFailure('deliver_side_effects', error),
  );
  try {
    c.executionCtx.waitUntil(sideEffects);
  } catch {
    await sideEffects;
  }
}

function decisionResponse(
  c: Context<BrokerEnv>,
  decision: AbuseDecision,
  entitlement: OpenRouterEntitlementRecord | null,
): Response {
  return publicErrorResponse(c, decision.status, {
    code: decision.code,
    class: decision.class,
    subcode: decision.subcode,
    retryAfterMs: decision.retryAfterMs,
    message: decision.message,
    entitlement,
  });
}

function refusalResponse(c: Context<BrokerEnv>, refusal: DiscordRefusal): Response {
  const { subcode } = refusal;
  switch (subcode) {
    case 'discord_lifetime_used':
    case 'hardware_duplicate':
      return publicErrorResponse(c, 409, {
        code: 'trial_not_eligible',
        class: 'terminal',
        subcode,
        message:
          subcode === 'hardware_duplicate'
            ? 'This device has already used a managed trial'
            : 'Discord account has already used a managed trial',
        entitlement: null,
      });
    case 'global_cap_reached':
      return publicErrorResponse(c, 503, {
        code: 'issuance_suspended',
        class: 'retryable',
        subcode,
        retryAfterMs: refusal.retryAfterMs ?? null,
        message: 'Daily managed issuance cap reached',
        entitlement: null,
      });
    case 'discord_installation_already_issuing':
      return publicErrorResponse(c, 410, {
        code: 'challenge_expired',
        class: 'retryable',
        subcode,
        retryAfterMs: 0,
        message:
          'Discord managed entitlement is already issuing for this installation; restart Discord OAuth onboarding',
        entitlement: null,
      });
    case 'entitlement_reservation_failed':
      return publicErrorResponse(c, 500, {
        code: 'internal_error',
        class: 'retryable',
        subcode,
        message: 'Managed entitlement reservation failed',
        entitlement: null,
      });
    default:
      return bindingConflictResponse(c, subcode, null);
  }
}

export function bindingConflictResponse(
  c: Context<BrokerEnv>,
  conflict: BindingConflict,
  entitlement: OpenRouterEntitlementRecord | null,
): Response {
  if (conflict === 'installation_upgrade_required') {
    return installationUpgradeRequired(c);
  }
  return publicErrorResponse(c, 409, {
    code: 'trial_not_eligible',
    class: 'security_fail',
    subcode: conflict,
    message:
      conflict === 'installation_binding_mismatch'
        ? 'installation_id is already bound to a different device_public_key'
        : 'device_public_key is already registered to a different installation_id',
    entitlement,
  });
}
