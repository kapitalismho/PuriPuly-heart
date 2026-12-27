import {
  getBrokerAbuseControlsConfig,
  getBrokerAbuseRuntimeState,
  getManagedDailyIssuanceCapState,
} from './abuse-controls';
import { app } from './app';
import type { BrokerBindings } from './contract';
import { encodeBase64Url, randomBase64Url, sha256Base64Url } from './crypto';
import { DISCORD_TOKEN_URL, DISCORD_USER_URL, parseDiscordRedirectAllowlist } from './discord-oauth';
import { MANAGED_ISSUE_TIMING_EVENT_KIND } from './issue-timing';
import { runOnEntitlements } from './managed-entitlements';
import {
  getManagedOperation,
  listManagedOperationAttempts,
  reconcileUnknownAttempt,
  type ManagedOperationAttemptRecord,
  type ManagedOperationRecord,
} from './managed-operation';
import { findManagedChildKeyByName, type ManagedChildKeyLookupResult } from './openrouter-management';
import { MANAGED_TRIAL_BUDGET_POLICY, TRIAL_PROVIDER_POLICY } from './trial-policy';
import { usEgressFetch } from './us-egress';

export const ISSUANCE_CHECK_URL = 'https://issuance-check.invalid/';

const CLAIM_WINDOW_MS = 10 * 60_000;
const ISSUE_ABANDONED_MS = 5 * 60_000;
const RUNNER_ABANDONED_MS = 30 * 60_000;
const REMOVAL_RETRY_MS = 4 * 60_000;
const SECOND_SEARCH_MS = 60 * 60_000;
const ALERT_WINDOW_MS = 60 * 60_000;
const REQUIRED_CAP_ROOM = 10;
const ISSUED_PER_CHECK = 2;
const CLIENT_IP = '192.0.2.1';
const APP_VERSION = 'issuance-check';
const ISSUE_PATH = '/v1/providers/openrouter/discord/issue';

interface IssuanceCheck {
  version_id: string;
  source: 'discord' | 'qq';
  installation_id: string;
  operation_id: string;
  resume_token: string;
  subject_ref: string | null;
  requested_at: string;
  claimed_at: string | null;
  issued_at: string | null;
  removal_requested_at: string | null;
  removal_tried_at: string | null;
  key_absent_at: string | null;
}

export async function continueIssuanceChecks(
  env: Pick<BrokerBindings, 'BROKER_DB' | 'US_EGRESS'>,
): Promise<void> {
  const namespace = env.US_EGRESS;
  if (!namespace) return;
  const latest = await env.BROKER_DB.prepare(
    'SELECT version_id FROM issuance_checks WHERE removed_at IS NULL ORDER BY requested_at DESC LIMIT 1',
  ).first<{ version_id: string }>();
  if (!latest) return;
  const response = await namespace
    .get(namespace.idFromName(`issuance-check:${latest.version_id}`), { locationHint: 'apac-se' })
    .fetch(ISSUANCE_CHECK_URL, { method: 'POST' });
  if (!response.ok) throw new Error(`issuance check stopped with status ${response.status}`);
}

export async function runIssuanceChecks(env: BrokerBindings): Promise<void> {
  const unremoved = await env.BROKER_DB.prepare(
    'SELECT * FROM issuance_checks WHERE removed_at IS NULL',
  ).all<IssuanceCheck>();
  const settled = await Promise.allSettled(unremoved.results.map(async (check) => {
    const now = new Date();
    if (isRemovalDue(check, now)) return removeCheckedIssue(env, check, now);
    if (check.source === 'discord' && check.version_id === env.CF_VERSION_METADATA?.id) {
      return issueDiscordCheck(env, check, now);
    }
  }));
  const failure = settled.find((result) => result.status === 'rejected');
  if (failure) throw failure.reason;
}

function isRemovalDue(check: IssuanceCheck, now: Date): boolean {
  const issuing = check.claimed_at !== null && check.issued_at === null &&
    Date.parse(check.claimed_at) > now.getTime() - ISSUE_ABANDONED_MS;
  return !issuing && (
    check.removal_requested_at !== null ||
    Date.parse(check.requested_at) <= now.getTime() - RUNNER_ABANDONED_MS
  );
}

async function issueDiscordCheck(env: BrokerBindings, check: IssuanceCheck, now: Date): Promise<void> {
  const db = env.BROKER_DB;
  const claimed = await db.prepare(
    `UPDATE issuance_checks SET claimed_at = ?, resume_token = NULL
      WHERE version_id = ? AND source = 'discord' AND claimed_at IS NULL
        AND removal_requested_at IS NULL AND requested_at > ?
      RETURNING version_id`,
  ).bind(
    now.toISOString(),
    check.version_id,
    new Date(now.getTime() - CLAIM_WINDOW_MS).toISOString(),
  ).all();
  if (claimed.results.length === 0) return;

  let result = 'failed';
  let issueMs: number | null = null;
  try {
    const refusal = await findRefusal(db, now);
    if (refusal) {
      result = refusal;
    } else {
      ({ result, issueMs } = await issueWithSubstitutedDiscord(env, check));
    }
  } finally {
    await db.prepare(
      `UPDATE issuance_checks SET issued_at = ?, issue_result = ?, issue_ms = ?
        WHERE version_id = ? AND source = 'discord'`,
    ).bind(new Date().toISOString(), result, issueMs, check.version_id).run();
  }
}

async function findRefusal(db: D1Database, now: Date): Promise<string | null> {
  if ((await getBrokerAbuseRuntimeState(db)).brake.active) return 'brake_active';
  const { count, maxCount } = await getManagedDailyIssuanceCapState(db, now);
  if (maxCount !== null && maxCount - count < REQUIRED_CAP_ROOM) return 'daily_cap_nearly_reached';
  const { immediateAlerts } = await getBrokerAbuseControlsConfig(db);
  const recent = await db.prepare(
    'SELECT COUNT(*) AS total FROM broker_issue_success_events WHERE observed_at >= ?',
  ).bind(new Date(now.getTime() - ALERT_WINDOW_MS).toISOString()).first<{ total: number }>();
  if ((recent?.total ?? 0) + ISSUED_PER_CHECK > immediateAlerts.warning) return 'alert_nearly_reached';
  return null;
}

async function issueWithSubstitutedDiscord(
  env: BrokerBindings,
  check: IssuanceCheck,
): Promise<{ result: string; issueMs: number | null }> {
  const [first, ...rest] = crypto.getRandomValues(new Uint8Array(6));
  const discordUserId = rest.reduce((id, byte) => id * 256n + BigInt(byte), BigInt(first | 1)).toString();
  const issueEnv: BrokerBindings = {
    ...env,
    DISCORD_FETCH: async (input) => {
      switch (String(input)) {
        case DISCORD_TOKEN_URL:
          return Response.json({ access_token: 'issuance-check', token_type: 'Bearer', scope: 'identify email' });
        case DISCORD_USER_URL:
          return Response.json({ id: discordUserId, verified: true });
        default:
          throw new Error('unexpected Discord request');
      }
    },
  };
  const background: Promise<unknown>[] = [];
  const context = {
    waitUntil: (promise: Promise<unknown>) => { background.push(promise); },
    passThroughOnException() {},
    props: {},
  };
  const post = async (path: string, body: unknown): Promise<{ ok: boolean; body: Record<string, unknown>; ms: number }> => {
    const startedAt = Date.now();
    const response = await app.request(`https://puripuly-broker.salee.sarl${path}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'cf-connecting-ip': CLIENT_IP },
      body: JSON.stringify(body),
    }, issueEnv, context);
    return { ok: response.ok, body: await response.json(), ms: Date.now() - startedAt };
  };

  const keyPair = await crypto.subtle.generateKey('ML-DSA-44', true, ['sign', 'verify']) as CryptoKeyPair;
  const publicKey = await crypto.subtle.exportKey('raw-public' as 'raw', keyPair.publicKey) as ArrayBuffer;
  const devicePublicKey = `ml-dsa-44:${encodeBase64Url(new Uint8Array(publicKey))}`;
  const redirectUri = parseDiscordRedirectAllowlist(env.DISCORD_REDIRECT_URI_ALLOWLIST)[0];
  const started = await post('/v1/auth/discord/start', {
    installation_id: check.installation_id,
    device_public_key: devicePublicKey,
    redirect_uri: redirectUri,
    app_version: APP_VERSION,
  });
  if (!started.ok) return { result: `start:${errorCode(started.body)}`, issueMs: null };

  const code = randomBase64Url(24);
  const request = {
    installation_id: check.installation_id,
    device_public_key: devicePublicKey,
    state: new URL(String(started.body.authorization_url)).searchParams.get('state') ?? '',
    redirect_uri: redirectUri,
    hardware_hash: await sha256Base64Url(check.installation_id),
    hardware_hash_salt_version: Number(started.body.fingerprint_salt_version),
    app_version: APP_VERSION,
    reason: TRIAL_PROVIDER_POLICY.managedFreeTrial.startupReason,
    budget_usd: MANAGED_TRIAL_BUDGET_POLICY.hardLimit,
    model: TRIAL_PROVIDER_POLICY.managedFreeTrial.models[0],
    issue_nonce: String(started.body.issue_nonce),
    signed_at: new Date().toISOString(),
  };
  const signature = await crypto.subtle.sign('ML-DSA-44', keyPair.privateKey, new TextEncoder().encode([
    'puripuly-heart:installation-proof:v2', 'ml-dsa-44', 'POST', ISSUE_PATH,
    'POST', ISSUE_PATH, request.installation_id, request.device_public_key, request.state,
    await sha256Base64Url(code), request.redirect_uri, request.hardware_hash,
    String(request.hardware_hash_salt_version), request.app_version, request.reason,
    String(request.budget_usd), request.model, request.issue_nonce, request.signed_at,
  ].join('\n')));
  const issued = await post(ISSUE_PATH, {
    ...request,
    code,
    signature_alg: 'ml-dsa-44',
    signature: encodeBase64Url(new Uint8Array(signature)),
    operation_id: check.operation_id,
    resume_token: check.resume_token,
    delivery_ack_supported: true,
  });
  await Promise.all(background);
  const hasKey = issued.ok && typeof issued.body.openrouter_api_key === 'string';
  return { result: hasKey ? 'issued' : `issue:${errorCode(issued.body)}`, issueMs: issued.ms };
}

function errorCode(body: Record<string, unknown>): string {
  const error = body.error as { code?: string; subcode?: string } | undefined;
  return error?.subcode ?? error?.code ?? 'unknown';
}

async function removeCheckedIssue(env: BrokerBindings, check: IssuanceCheck, now: Date): Promise<void> {
  const db = env.BROKER_DB;
  const operation = await getManagedOperation(db, check.operation_id);
  if (operation) {
    if (operation.installation_id !== check.installation_id || operation.issue_source !== check.source) {
      throw new Error('issuance check does not own this operation');
    }
    if (!hasNoKey(await listManagedOperationAttempts(db, operation.operation_id))) {
      if (isWithin(check.removal_tried_at, REMOVAL_RETRY_MS, now)) return;
      await db.prepare('UPDATE issuance_checks SET removal_tried_at = ? WHERE version_id = ? AND source = ?')
        .bind(now.toISOString(), check.version_id, check.source).run();
      await handBackToCleanup(db, operation, now);
      if (!(await settleKey(env, check, operation, now))) return;
    }
  }
  await deleteCheckedRows(db, check, operation?.subject_ref ?? check.subject_ref, now);
}

function isWithin(time: string | null, ms: number, now: Date): boolean {
  return time !== null && Date.parse(time) > now.getTime() - ms;
}

async function settleKey(
  env: BrokerBindings,
  check: IssuanceCheck,
  operation: ManagedOperationRecord,
  now: Date,
): Promise<boolean> {
  const db = env.BROKER_DB;
  const operationId = operation.operation_id;
  const unanswered = (await listManagedOperationAttempts(db, operationId)).find((attempt) =>
    attempt.managed_credential_ref === null && attempt.create_in_flight === 1);
  if (unanswered) {
    if (unanswered.cleanup_token !== null || isWithin(check.key_absent_at, SECOND_SEARCH_MS, now)) return false;
    const search = await searchAllKeys(env, unanswered.provider_key_name);
    if (!search.found) {
      if (!search.complete) return false;
      if (check.key_absent_at !== null) return true;
      await db.prepare('UPDATE issuance_checks SET key_absent_at = ? WHERE version_id = ? AND source = ?')
        .bind(now.toISOString(), check.version_id, check.source).run();
      return false;
    }
  }
  await reconcileUnknownAttempt(db, env.OPENROUTER_MANAGEMENT_API_KEY, operation, now);
  return hasNoKey(await listManagedOperationAttempts(db, operationId));
}

async function searchAllKeys(env: BrokerBindings, keyName: string): Promise<ManagedChildKeyLookupResult> {
  for (let offset = 0; ;) {
    const search = await findManagedChildKeyByName({
      managementApiKey: env.OPENROUTER_MANAGEMENT_API_KEY, keyName, offset, fetchImpl: usEgressFetch(env),
    });
    if (search.found || search.complete || search.nextOffset === offset) return search;
    offset = search.nextOffset;
  }
}

function hasNoKey(attempts: ManagedOperationAttemptRecord[]): boolean {
  return attempts.every((attempt) =>
    attempt.cleanup_token === null && attempt.create_in_flight === 0 && (
      attempt.outcome === 'cleaned' ||
      (attempt.managed_credential_ref === null && attempt.legacy_cleanup_state === 'resolved')
    ));
}

async function handBackToCleanup(db: D1Database, operation: ManagedOperationRecord, now: Date): Promise<void> {
  const nowIso = now.toISOString();
  await runOnEntitlements(db, [
    db.prepare(
      `UPDATE managed_operations
          SET state = 'FAILED', client_action = 'action_required',
              failure_reason = 'terminal_provider_failure', cleanup_settled = 0, updated_at = ?
        WHERE operation_id = ? AND state <> 'FAILED'`,
    ).bind(nowIso, operation.operation_id),
    db.prepare(
      `UPDATE managed_key_deliveries
          SET status = 'cleanup_required', acknowledged_at = NULL, failed_at = ?, failure_reason = 'issuance_check_finished'
        WHERE operation_id = ? AND status IN ('pending', 'acknowledged')`,
    ).bind(nowIso, operation.operation_id),
    db.prepare(
      `UPDATE managed_entitlements SET status = 'cleanup_required', delivered_at = NULL, updated_at = ?
        WHERE source = ? AND subject_ref = ? AND status IN ('delivery_pending', 'active')`,
    ).bind(nowIso, operation.issue_source, operation.subject_ref),
    db.prepare(
      `DELETE FROM broker_issue_success_events WHERE managed_credential_ref IN (
         SELECT managed_credential_ref FROM managed_operation_attempts WHERE operation_id = ?)`,
    ).bind(operation.operation_id),
  ]);
}

async function deleteCheckedRows(
  db: D1Database,
  check: IssuanceCheck,
  subjectRef: string | null,
  now: Date,
): Promise<void> {
  const { installation_id: installationId, operation_id: operationId, source } = check;
  await runOnEntitlements(db, [
    db.prepare('DELETE FROM managed_entitlements WHERE source = ? AND subject_ref = ?').bind(source, subjectRef),
    db.prepare(
      `DELETE FROM broker_issue_success_events WHERE managed_credential_ref IN (
         SELECT managed_credential_ref FROM managed_operation_attempts WHERE operation_id = ?)`,
    ).bind(operationId),
    db.prepare('DELETE FROM managed_key_deliveries WHERE operation_id = ?').bind(operationId),
    db.prepare('DELETE FROM managed_operations WHERE operation_id = ?').bind(operationId),
    db.prepare('DELETE FROM discord_oauth_sessions WHERE installation_id = ?').bind(installationId),
    db.prepare('DELETE FROM installations WHERE installation_id = ?').bind(installationId),
    db.prepare('DELETE FROM qq_auth_assertions WHERE qq_subject_ref = ?').bind(subjectRef),
    db.prepare(
      `DELETE FROM broker_request_events
        WHERE installation_id IS NULL AND observed_at >= ?
          AND endpoint IN ('POST /v1/auth/qq/assert', 'POST /v1/providers/openrouter/managed-key-delivery/ack')
          AND ip_digest IN (
            SELECT ip_digest FROM broker_request_events
             WHERE installation_id = ? AND endpoint = 'POST /v1/providers/openrouter/managed-operation/resume'
               AND ip_digest IS NOT NULL)`,
    ).bind(check.requested_at, installationId),
    db.prepare('DELETE FROM broker_request_events WHERE installation_id = ?').bind(installationId),
    db.prepare(
      `DELETE FROM broker_abuse_runtime_audit
        WHERE event_kind = ? AND created_at >= ? AND json_extract(payload_json, '$.operation_id') = ?`,
    ).bind(MANAGED_ISSUE_TIMING_EVENT_KIND, check.requested_at, operationId),
    db.prepare(
      `UPDATE issuance_checks
          SET removed_at = ?, installation_id = NULL, operation_id = NULL, resume_token = NULL, subject_ref = NULL
        WHERE version_id = ? AND source = ?`,
    ).bind(now.toISOString(), check.version_id, source),
  ]);
}
