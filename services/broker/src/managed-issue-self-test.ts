import type { ExecutionContext } from 'hono';

import { appendRuntimeAuditBestEffort } from './abuse-monitoring';
import { app } from './app';
import type { BrokerBindings } from './contract';
import { encodeBase64Url, randomBase64Url, sha256Base64Url } from './crypto';
import { sendDiscordEmbed } from './discord-alerts';
import {
  DISCORD_EPOCH_MS,
  DISCORD_TOKEN_URL,
  parseDiscordRedirectAllowlist,
} from './discord-oauth';
import { cleanupManagedChildKey, verifyManagedChildKeyAbsent } from './openrouter-management';
import { MANAGED_TRIAL_BUDGET_POLICY, TRIAL_PROVIDER_POLICY } from './trial-policy';

export const MANAGED_ISSUE_SELF_TEST_EVENT_KIND = 'managed_issue_self_test';

const PASS_INTERVAL_MS = 6 * 60 * 60_000;
const RETRY_INTERVAL_MS = 10 * 60_000;
const ISSUE_TIME_LIMIT_MS = 8_000;
export const SELF_TEST_PATH = '/internal/managed-issue-self-test';
const SELF_TEST_TOKEN_HEADER = 'x-self-test-token';
const ACCOUNT_AGE_MS = 365 * 24 * 60 * 60_000;
const ISSUE_PATH = '/v1/providers/openrouter/discord/issue';
const APP_VERSION = 'managed-issue-self-test';
const OPENROUTER_CURRENT_KEY_URL = 'https://openrouter.ai/api/v1/key';

interface SelfTestResult {
  ok: boolean;
  step: 'start' | 'issue' | 'use_key' | 'acknowledge' | 'verify' | 'response_time' | 'cleanup' | 'done';
  status: number | null;
  subcode: string | null;
  issue_ms: number | null;
  cleaned: boolean;
  placement?: string | null;
}

export async function runManagedIssueSelfTestIfDue(
  env: BrokerBindings,
  ctx: ExecutionContext,
): Promise<SelfTestResult | null> {
  const previous = await env.BROKER_DB.prepare(
    `SELECT reason, created_at FROM broker_abuse_runtime_audit
      WHERE event_kind = ? ORDER BY created_at DESC LIMIT 1`,
  ).bind(MANAGED_ISSUE_SELF_TEST_EVENT_KIND).first<{ reason: string; created_at: string }>();
  const interval = previous?.reason === 'ok' ? PASS_INTERVAL_MS : RETRY_INTERVAL_MS;
  if (previous && Date.now() - Date.parse(previous.created_at) < interval) return null;

  const result = await runPlacedSelfTest(env, ctx);
  await appendRuntimeAuditBestEffort(env.BROKER_DB, {
    eventKind: MANAGED_ISSUE_SELF_TEST_EVENT_KIND,
    reason: result.ok ? 'ok' : 'failed',
    payload: { ...result },
    createdAt: new Date().toISOString(),
  });
  const wasFailing = previous?.reason === 'failed';
  if (result.ok === wasFailing) {
    await sendDiscordEmbed(env.DISCORD_IMMEDIATE_ALERT_WEBHOOK_URL, {
      title: result.ok ? 'Managed trial issuance recovered' : 'Managed trial issuance is failing',
      color: result.ok ? 0x57f287 : 0xed4245,
      fields: [
        { name: 'Step', value: result.step, inline: true },
        { name: 'Status', value: `${result.status ?? '-'} ${result.subcode ?? ''}`.trim(), inline: true },
        { name: 'Issue time', value: result.issue_ms === null ? '-' : `${result.issue_ms} ms`, inline: true },
      ],
    });
  }
  return result;
}

async function runPlacedSelfTest(env: BrokerBindings, ctx: ExecutionContext): Promise<SelfTestResult> {
  if (!env.SELF) return runManagedIssueSelfTest(env, ctx);
  const response = await env.SELF.fetch(`https://broker.internal${SELF_TEST_PATH}`, {
    method: 'POST',
    headers: { [SELF_TEST_TOKEN_HEADER]: await selfTestToken(env) },
  });
  if (!response.ok) {
    return { ok: false, step: 'start', status: response.status, subcode: null, issue_ms: null, cleaned: true };
  }
  return { ...await response.json<SelfTestResult>(), placement: response.headers.get('cf-placement') };
}

export async function handleManagedIssueSelfTest(
  request: Request,
  env: BrokerBindings,
  ctx: ExecutionContext,
): Promise<Response> {
  const token = request.headers.get(SELF_TEST_TOKEN_HEADER);
  if (!token || await sha256Base64Url(token) !== await sha256Base64Url(await selfTestToken(env))) {
    return new Response(null, { status: 404 });
  }
  return Response.json(await runManagedIssueSelfTest(env, ctx));
}

async function selfTestToken(env: BrokerBindings): Promise<string> {
  const key = await crypto.subtle.importKey(
    'raw', new TextEncoder().encode(env.DISCORD_USER_REF_SECRET), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign'],
  );
  const signature = await crypto.subtle.sign('HMAC', key, new TextEncoder().encode('puripuly-heart:managed-issue-self-test:v1'));
  return encodeBase64Url(new Uint8Array(signature));
}

async function runManagedIssueSelfTest(env: BrokerBindings, ctx: ExecutionContext): Promise<SelfTestResult> {
  const installationId = `self-test-${crypto.randomUUID()}`;
  const result: SelfTestResult = {
    ok: false, step: 'start', status: null, subcode: null, issue_ms: null, cleaned: false,
  };
  try {
    await issueAndAcknowledge(env, ctx, installationId, result);
  } catch (error) {
    result.subcode = error instanceof Error ? error.name : 'unknown';
  }
  try {
    result.cleaned = await removeSelfTestIssue(env, installationId);
  } catch {
    result.cleaned = false;
  }
  if (result.step === 'done' && !result.cleaned) result.step = 'cleanup';
  result.ok = result.step === 'done';
  return result;
}

async function issueAndAcknowledge(
  env: BrokerBindings,
  ctx: ExecutionContext,
  installationId: string,
  result: SelfTestResult,
): Promise<void> {
  const redirectUri = parseDiscordRedirectAllowlist(env.DISCORD_REDIRECT_URI_ALLOWLIST)[0];
  const discordUserId = String((BigInt(Date.now() - ACCOUNT_AGE_MS) - DISCORD_EPOCH_MS) << 22n);
  const issueEnv: BrokerBindings = {
    ...env,
    DISCORD_FETCH: async (input) => Response.json(
      String(input) === DISCORD_TOKEN_URL
        ? { access_token: 'self-test', token_type: 'Bearer', scope: 'identify email' }
        : { id: discordUserId, verified: true },
    ),
  };
  const post = async (path: string, body: unknown): Promise<Record<string, unknown> | null> => {
    const response = await app.request(`https://broker.internal${path}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    }, issueEnv, ctx);
    const payload = await response.json() as Record<string, unknown>;
    result.status = response.status;
    result.subcode = (payload.error as { subcode?: string } | undefined)?.subcode ?? null;
    return response.ok ? payload : null;
  };

  const keyPair = await crypto.subtle.generateKey('ML-DSA-44', true, ['sign', 'verify']) as CryptoKeyPair;
  const publicKey = await crypto.subtle.exportKey('raw-public' as 'raw', keyPair.publicKey) as ArrayBuffer;
  const devicePublicKey = `ml-dsa-44:${encodeBase64Url(new Uint8Array(publicKey))}`;
  const started = await post('/v1/auth/discord/start', {
    installation_id: installationId,
    device_public_key: devicePublicKey,
    redirect_uri: redirectUri,
    app_version: APP_VERSION,
  });
  if (!started) return;

  result.step = 'issue';
  const state = new URL(String(started.authorization_url)).searchParams.get('state') ?? '';
  const code = randomBase64Url(24);
  const request = {
    installation_id: installationId,
    device_public_key: devicePublicKey,
    state,
    redirect_uri: redirectUri,
    hardware_hash: await sha256Base64Url(installationId),
    hardware_hash_salt_version: Number(started.fingerprint_salt_version),
    app_version: APP_VERSION,
    reason: TRIAL_PROVIDER_POLICY.managedFreeTrial.startupReason,
    budget_usd: MANAGED_TRIAL_BUDGET_POLICY.hardLimit,
    model: TRIAL_PROVIDER_POLICY.managedFreeTrial.models[0],
    issue_nonce: String(started.issue_nonce),
    signed_at: new Date().toISOString(),
  };
  const signature = await crypto.subtle.sign('ML-DSA-44', keyPair.privateKey, new TextEncoder().encode([
    'puripuly-heart:installation-proof:v2', 'ml-dsa-44', 'POST', ISSUE_PATH,
    'POST', ISSUE_PATH, request.installation_id, request.device_public_key, request.state,
    await sha256Base64Url(code), request.redirect_uri, request.hardware_hash,
    String(request.hardware_hash_salt_version), request.app_version, request.reason,
    String(request.budget_usd), request.model, request.issue_nonce, request.signed_at,
  ].join('\n')));
  const issueStartedAt = Date.now();
  const issued = await post(ISSUE_PATH, {
    ...request,
    code,
    signature_alg: 'ml-dsa-44',
    signature: encodeBase64Url(new Uint8Array(signature)),
    operation_id: `ph-mop-v1_${randomBase64Url(24)}`,
    resume_token: randomBase64Url(32),
    delivery_ack_supported: true,
  });
  result.issue_ms = Date.now() - issueStartedAt;
  if (!issued || typeof issued.openrouter_api_key !== 'string') return;

  result.step = 'use_key';
  const key = await fetch(OPENROUTER_CURRENT_KEY_URL, {
    headers: { authorization: `Bearer ${issued.openrouter_api_key}` },
  });
  result.status = key.status;
  if (!key.ok) return;

  result.step = 'acknowledge';
  if (!await post('/v1/providers/openrouter/managed-key-delivery/ack', {
    delivery_id: issued.delivery_id,
    managed_credential_ref: issued.managed_credential_ref,
    delivery_ack_token: issued.delivery_ack_token,
  })) return;

  result.step = 'verify';
  const active = await env.BROKER_DB.prepare(
    `SELECT 1 FROM openrouter_entitlements e
       JOIN managed_operations o ON o.installation_id = e.installation_id
      WHERE e.installation_id = ? AND e.status = 'active' AND o.state = 'ACTIVE'`,
  ).bind(installationId).first();
  if (!active) return;
  result.step = result.issue_ms < ISSUE_TIME_LIMIT_MS ? 'done' : 'response_time';
}

async function removeSelfTestIssue(env: BrokerBindings, installationId: string): Promise<boolean> {
  const db = env.BROKER_DB;
  const attempts = await db.prepare(
    `SELECT a.managed_credential_ref FROM managed_operation_attempts a
       JOIN managed_operations o ON o.operation_id = a.operation_id
      WHERE o.installation_id = ?`,
  ).bind(installationId).all<{ managed_credential_ref: string | null }>();
  for (const { managed_credential_ref: keyHash } of attempts.results) {
    if (!keyHash) return false;
    const input = { managementApiKey: env.OPENROUTER_MANAGEMENT_API_KEY, keyHash };
    if (!(await cleanupManagedChildKey(input)).ok || !(await verifyManagedChildKeyAbsent(input))) return false;
  }
  await db.batch([
    `DELETE FROM managed_key_deliveries WHERE installation_id = ?`,
    `DELETE FROM managed_operations WHERE installation_id = ?`,
    `DELETE FROM discord_oauth_sessions WHERE installation_id = ?`,
    `DELETE FROM broker_issue_success_events WHERE installation_id = ?`,
    `DELETE FROM openrouter_entitlements WHERE installation_id = ?`,
    `DELETE FROM discord_identities WHERE entitlement_installation_id = ?`,
    `DELETE FROM installations WHERE installation_id = ?`,
  ].map((sql) => db.prepare(sql).bind(installationId)));
  return true;
}
