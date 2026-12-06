import { afterEach, describe, expect, it, vi } from 'vitest';

import app from '../src/index';
import { reconcileUndeliveredInstallationIssues } from '../src/installation-issue-finalization';
import { deleteExpiredInstallationRotationState } from '../src/installation-rotation';
import { createManagedCleanupBudget } from '../src/managed-cleanup';
import { createManagedOperation, hashManagedOperationResumeToken } from '../src/managed-operation';
import {
  createDeviceKeyPair,
  encodeBase64Url,
  signCanonicalIssueRequest,
  signCanonicalDiscordIssueRequest,
  signCanonicalStatusRequest,
  type DeviceKeyPair,
} from './test-support/installation-proof';
import { sha256Base64Url } from './test-support/hash';
import { createPendingReleaseSession, mockOpenRouterManagementApi } from './test-support/openrouter-issue';
import { buildManagedOperationId, buildManagedOperationResumeToken } from './test-support/managed-operation';
import { createTestBrokerEnv, insertEntitlement, type TestBrokerEnv } from './test-support/sqlite-d1';
import { getTrialStatus, issueChallenge, postIssue, seedBoundEd25519Installation } from './test-support/trial-api';

const NOW = '2026-04-08T06:00:00.000Z';
const INSTALLATION_ID = 'install-managed-rotation';
const MODEL = 'google/gemma-4-26b-a4b-it';
const ROTATION_PATH = '/v1/installation/rotate';

function post(env: TestBrokerEnv, path: string, body: object): Promise<Response> {
  return Promise.resolve(app.request(`http://broker.test${path}`, {
    method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body),
  }, env));
}

async function rotate(env: TestBrokerEnv, old: DeviceKeyPair, replacement: DeviceKeyPair, nonceByte: number) {
  const old_public_key = old.devicePublicKey;
  const new_public_key = replacement.devicePublicKey;
  const operation_id = await sha256Base64Url([
    'puripuly-heart:installation-rotation-id:v1', INSTALLATION_ID, old_public_key, new_public_key,
  ].join('\n'));
  const nonce = encodeBase64Url(new Uint8Array(32).fill(nonceByte));
  const signed_at = new Date().toISOString();
  const payload = new TextEncoder().encode([
    'puripuly-heart:installation-rotate:v1', 'POST', ROTATION_PATH, INSTALLATION_ID,
    'ed25519', old_public_key, 'ml-dsa-44', new_public_key, operation_id, nonce, signed_at,
  ].join('\n'));
  async function sign(key: CryptoKey) {
    return encodeBase64Url(new Uint8Array(await crypto.subtle.sign(key.algorithm.name, key, payload)));
  }
  const result = await post(env, ROTATION_PATH, {
    installation_id: INSTALLATION_ID, old_public_key, new_public_key, operation_id, nonce, signed_at,
    old_signature: await sign(old.privateKey), new_signature: await sign(replacement.privateKey),
  });
  expect(result.status).toBe(200);
  return result.json();
}

async function status(env: TestBrokerEnv, key: DeviceKeyPair) {
  const proof = await signCanonicalStatusRequest(key.privateKey, {
    installation_id: INSTALLATION_ID, timestamp: new Date().toISOString(),
  });
  return getTrialStatus({ env, installationId: INSTALLATION_ID, headers: {
    'X-Puripuly-Timestamp': proof.timestamp, 'X-Puripuly-Signature': proof.signature,
  } });
}

async function trialIssue(env: TestBrokerEnv, keyPair: DeviceKeyPair) {
  const release = await createPendingReleaseSession({
    env, installationId: INSTALLATION_ID, appVersion: '1.2.3', hardwareHash: 'hardware-rotation-test',
    keyPair, verifySignedAt: new Date().toISOString(),
  });
  return async () => postIssue(env, await signCanonicalIssueRequest(keyPair.privateKey, {
    installation_id: INSTALLATION_ID, device_public_key: keyPair.devicePublicKey,
    release_token: release.releaseToken, hardware_hash: release.hardwareHash,
    reason: 'llm_start', budget_usd: 0.07, model: MODEL, signed_at: new Date().toISOString(),
  }));
}

async function discordIssue(env: TestBrokerEnv, keyPair: DeviceKeyPair) {
  const redirectUri = 'http://127.0.0.1:62187/discord/callback';
  const started = await post(env, '/v1/auth/discord/start', {
    installation_id: INSTALLATION_ID, device_public_key: keyPair.devicePublicKey,
    app_version: '1.2.3', redirect_uri: redirectUri,
  });
  expect(started.status).toBe(200);
  const session = await started.json() as {
    authorization_url: string; issue_nonce: string; fingerprint_salt_version: number;
  };
  const signed = await signCanonicalDiscordIssueRequest(keyPair.privateKey, {
    installation_id: INSTALLATION_ID, device_public_key: keyPair.devicePublicKey,
    code: 'discord-test-code', state: new URL(session.authorization_url).searchParams.get('state')!,
    redirect_uri: redirectUri, hardware_hash: 'hardware-rotation-test',
    hardware_hash_salt_version: session.fingerprint_salt_version, app_version: '1.2.3',
    reason: 'llm_start', budget_usd: 0.07, model: MODEL,
    issue_nonce: session.issue_nonce, signed_at: new Date().toISOString(),
  });
  return (extra?: object) => post(env, '/v1/providers/openrouter/discord/issue', { ...signed, ...extra });
}

function discordProvider(onDelete?: () => Promise<Response | undefined>) {
  const provider = mockOpenRouterManagementApi();
  const upstream = provider.fetchMock.getMockImplementation()!;
  provider.fetchMock.mockImplementation(async (input, init) => {
    const url = String(input);
    if (url === 'https://discord.com/api/oauth2/token') return Response.json({ access_token: 'discord-test-token', token_type: 'Bearer' });
    if (url === 'https://discord.com/api/users/@me') return Response.json({ id: '1012095742771200000', verified: true });
    if (url === 'https://discord.test/immediate-alert') return new Response(null, { status: 204 });
    if (onDelete && init?.method === 'DELETE' && url.startsWith('https://openrouter.ai/api/v1/keys/')) {
      const replacement = await onDelete();
      if (replacement) return replacement;
    }
    return upstream(input, init);
  });
  return provider;
}

describe('managed installation continuity', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('does not enroll unbound Ed or let an old challenge admitted before rotation write afterward', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW));
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    const paused = Promise.withResolvers<void>();
    const release = Promise.withResolvers<void>();
    let shouldPause = false;
    const env = createTestBrokerEnv({
      beforeRun: async ({ sql }) => {
        if (shouldPause && sql.includes('UPDATE installations') && sql.includes('challenge = ?')) {
          shouldPause = false;
          paused.resolve();
          await release.promise;
        }
      },
    });
    const oldChallenge = () => post(env, '/v1/trial/challenge', {
      installation_id: INSTALLATION_ID, device_public_key: old.devicePublicKey, app_version: '1.2.3',
    });
    const unbound = await oldChallenge();
    expect(unbound.status).toBe(426);
    expect(env.__db.prepare('SELECT 1 FROM installations').get()).toBeUndefined();

    seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
    shouldPause = true;
    const pending = oldChallenge();
    await paused.promise;
    try {
      await expect(rotate(env, old, replacement, 1)).resolves.toMatchObject({ status: 'committed' });
    } finally {
      release.resolve();
    }
    expect((await pending).status).toBe(409);
    expect(env.__db.prepare('SELECT device_public_key, challenge FROM installations').get()).toEqual({
      device_public_key: replacement.devicePublicKey, challenge: null,
    });
    await expect(issueChallenge({
      env, installationId: INSTALLATION_ID, devicePublicKey: replacement.devicePublicKey, appVersion: '1.2.4',
    })).resolves.toMatchObject({ challenge: expect.any(String) });
    expect((await status(env, old)).status).toBe(401);
    expect((await status(env, replacement)).status).toBe(200);
    const retiredEnrollment = await post(env, '/v1/trial/challenge', {
      installation_id: 'install-with-retired-key', device_public_key: old.devicePublicKey, app_version: '1.2.3',
    });
    expect(retiredEnrollment.status).toBe(426);
    expect(env.__db.prepare('SELECT 1 FROM installations WHERE installation_id = ?').get('install-with-retired-key')).toBeUndefined();
  });

  it('preserves the delivered legacy credential and returns it only before rotation', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW));
    const env = createTestBrokerEnv();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
    const issue = await trialIssue(env, old);
    const provider = mockOpenRouterManagementApi();
    const delivered = await issue();
    expect(delivered.status).toBe(200);
    await expect(delivered.json()).resolves.toMatchObject({ openrouter_api_key: provider.childKey.rawKey });
    await expect(rotate(env, old, replacement, 2)).resolves.toMatchObject({ status: 'committed' });
    expect((await issue()).status).toBe(409);
    expect(provider.fetchMock).toHaveBeenCalledTimes(2);
    expect(env.__db.prepare('SELECT status, managed_credential_ref FROM openrouter_entitlements').get()).toEqual({
      status: 'active', managed_credential_ref: provider.childKey.hash,
    });
    expect((await status(env, replacement)).status).toBe(200);
  });

  it('drains exact Discord delivery before rotation and retains historical operation recovery afterward', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW));
    const env = createTestBrokerEnv();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
    const issue = await discordIssue(env, old);
    const provider = discordProvider();
    const operation = {
      operation_id: buildManagedOperationId(),
      resume_token: buildManagedOperationResumeToken(),
      installation_id: INSTALLATION_ID,
    };
    const issued = await issue({ ...operation, delivery_ack_supported: true });
    expect(issued.status).toBe(200);
    const delivery = await issued.json() as Record<string, unknown>;
    expect(delivery).toMatchObject({ openrouter_api_key: provider.childKey.rawKey, delivery_ack_required: true });
    await expect(rotate(env, old, replacement, 5)).resolves.toMatchObject({ status: 'legacy_busy' });

    const ack = () => post(env, '/v1/providers/openrouter/managed-key-delivery/ack', {
      delivery_id: delivery.delivery_id, delivery_ack_token: delivery.delivery_ack_token,
      managed_credential_ref: delivery.managed_credential_ref,
    });
    await expect((await ack()).json()).resolves.toEqual({ ok: true, status: 'acknowledged' });
    await expect(rotate(env, old, replacement, 6)).resolves.toMatchObject({ status: 'committed' });
    await expect((await ack()).json()).resolves.toEqual({ ok: true, status: 'already_acknowledged' });
    for (const action of ['status', 'resume']) {
      const recovery = await post(env, `/v1/providers/openrouter/managed-operation/${action}`, operation);
      expect(recovery.status).toBe(200);
      const body = await recovery.json();
      expect(body).toMatchObject({
        state: 'ACTIVE', operation_id: operation.operation_id,
        delivery: { delivery_id: delivery.delivery_id, status: 'acknowledged' },
      });
      expect(body).not.toHaveProperty('openrouter_api_key');
    }
    expect(provider.fetchMock.mock.calls.filter(([url, init]) =>
      url === 'https://openrouter.ai/api/v1/keys' && init?.method === 'POST',
    )).toHaveLength(1);
  });

  it('waits for a live issue after token expiry, rotates after abandoned work expires, and fences its late commit', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW));
    const env = createTestBrokerEnv();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
    const issue = await trialIssue(env, old);
    const provider = mockOpenRouterManagementApi();
    const upstream = provider.fetchMock.getMockImplementation()!;
    const entered = Promise.withResolvers<void>();
    const resume = Promise.withResolvers<void>();
    provider.fetchMock.mockImplementation(async (input, init) => {
      if (String(input) === 'https://openrouter.ai/api/v1/keys' && init?.method === 'POST') {
        entered.resolve();
        await resume.promise;
      }
      return upstream(input, init);
    });

    vi.setSystemTime(new Date('2026-04-08T06:14:59Z'));
    const retiredIssue = issue();
    await entered.promise;
    try {
      vi.setSystemTime(new Date('2026-04-08T06:15:01Z'));
      await expect(rotate(env, old, replacement, 3)).resolves.toMatchObject({ status: 'legacy_busy' });
      vi.setSystemTime(new Date('2026-04-08T06:20:01Z'));
      await expect(rotate(env, old, replacement, 4)).resolves.toMatchObject({ status: 'committed' });
    } finally {
      resume.resolve();
    }
    const refused = await retiredIssue;
    expect(refused.status).toBe(500);
    await expect(refused.json()).resolves.not.toHaveProperty('openrouter_api_key');
    expect(provider.fetchMock.mock.calls).toContainEqual([
      `https://openrouter.ai/api/v1/keys/${provider.childKey.hash}`,
      expect.objectContaining({ method: 'DELETE' }),
    ]);
    expect(provider.fetchMock.mock.calls.some(([url]) => String(url).includes('/guardrails/'))).toBe(false);
    expect(env.__db.prepare('SELECT status, issued_at FROM openrouter_entitlements').get()).toEqual({
      status: 'pending_release', issued_at: null,
    });
    expect((await status(env, replacement)).status).toBe(200);
  });

  it.each(['trial', 'discord', 'discord operation'] as const)('reaps an undelivered %s credential after lease expiry without exposing it', async (source) => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW));
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    const monitoring = Promise.withResolvers<void>();
    const releaseMonitoring = Promise.withResolvers<void>();
    const cleanup = Promise.withResolvers<void>();
    const releaseCleanup = Promise.withResolvers<void>();
    let holdMonitoring = true;
    let holdCleanup = true;
    const env = createTestBrokerEnv({
      beforeRun: async ({ sql }) => {
        if (holdMonitoring && sql.includes('INSERT INTO broker_issue_success_events')) {
          holdMonitoring = false;
          monitoring.resolve();
          await releaseMonitoring.promise;
        }
      },
    });
    seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
    const beginIssue = source === 'trial' ? trialIssue : discordIssue;
    const operation = source === 'discord operation'
      ? { operation_id: buildManagedOperationId(), resume_token: buildManagedOperationResumeToken(), installation_id: INSTALLATION_ID }
      : undefined;
    const provider = discordProvider(async () => {
      if (!holdCleanup) return;
      holdCleanup = false;
      cleanup.resolve();
      await releaseCleanup.promise;
      return new Response(null, { status: 503 });
    });
    const issued = operation
      ? (await discordIssue(env, old))(operation)
      : (await beginIssue(env, old))();
    let reap: Promise<void> | undefined;
    try {
      await Promise.race([monitoring.promise, issued.then(() => { throw new Error('issue completed before finalization hold'); })]);
      expect(env.__db.prepare('SELECT status, managed_credential_ref FROM openrouter_entitlements').get()).toEqual({
        status: 'active', managed_credential_ref: provider.childKey.hash,
      });
      vi.setSystemTime(new Date('2026-04-08T06:16:00Z'));
      await deleteExpiredInstallationRotationState(env.BROKER_DB, new Date());
      await expect(rotate(env, old, replacement, 7)).resolves.toMatchObject({ status: 'legacy_busy' });
      reap = reconcileUndeliveredInstallationIssues(env, new Date(), createManagedCleanupBudget());
      await Promise.race([cleanup.promise, reap.then(() => { throw new Error('reconciliation did not attempt provider cleanup'); })]);
      releaseMonitoring.resolve();
      const refused = await issued;
      expect(refused.status).toBe(409);
      await expect(refused.json()).resolves.not.toHaveProperty('openrouter_api_key');
      await expect(rotate(env, old, replacement, 8)).resolves.toMatchObject({ status: 'legacy_busy' });
    } finally {
      releaseCleanup.resolve();
      releaseMonitoring.resolve();
      await reap;
    }
    await expect(rotate(env, old, replacement, 9)).resolves.toMatchObject({ status: 'legacy_busy' });
    expect(env.__db.prepare('SELECT 1 FROM broker_issue_success_events').get()).toBeUndefined();
    vi.setSystemTime(new Date('2026-04-08T12:17:00Z'));
    await reconcileUndeliveredInstallationIssues(env, new Date(), createManagedCleanupBudget());
    expect(provider.fetchMock.mock.calls.filter(([url, init]) =>
      String(url) === `https://openrouter.ai/api/v1/keys/${provider.childKey.hash}` && init?.method === 'DELETE',
    )).toHaveLength(2);
    if (operation) {
      const historic = await post(env, '/v1/providers/openrouter/managed-operation/status', operation);
      expect(historic.status).toBe(200);
      await expect(historic.json()).resolves.toMatchObject({ state: 'FAILED', failure_reason: 'terminal_provider_failure' });
    }
    await expect(rotate(env, old, replacement, 10)).resolves.toMatchObject({ status: 'committed' });
    const freshProvider = discordProvider();
    const retry = await beginIssue(env, replacement);
    const delivered = await retry();
    expect(delivered.status).toBe(200);
    await expect(delivered.json()).resolves.toMatchObject({ openrouter_api_key: freshProvider.childKey.rawKey });
  });

  it.each(['no operation', 'settled history', 'expired authorization', 'relevant outstanding attempt'] as const)('handles abandoned Discord ambiguity with %s', async (history) => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW));
    const env = createTestBrokerEnv();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    const userRef = 'ph-discord-user-v1_abandoned-operation';
    seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
    env.__db.prepare(
      `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
       VALUES (?, ?, 'issuing', ?, ?)`,
    ).run(userRef, INSTALLATION_ID, NOW, NOW);
    insertEntitlement(env, {
      installation_id: INSTALLATION_ID, status: 'pending_release', budget_usd: 0.07, discord_user_ref: userRef,
      discord_issue_status: 'issuing', discord_issue_reserved_at: NOW,
      verified_hardware_hash: 'hardware-rotation-test', verified_hardware_hash_salt_version: 7,
    });
    const operationId = buildManagedOperationId();
    if (history !== 'no operation') {
      const historical = history === 'settled history';
      const createdAt = historical ? '2026-04-07T06:00:00.000Z' : NOW;
      await createManagedOperation(env.BROKER_DB, {
        operationId, resumeTokenHash: await hashManagedOperationResumeToken('synthetic-archived-authority'),
        issueSource: 'discord', subjectRef: userRef, installationId: INSTALLATION_ID,
        devicePublicKey: old.devicePublicKey, now: new Date(createdAt),
      });
      if (history !== 'expired authorization') {
        env.__db.prepare(
          `UPDATE managed_operations SET state = 'FAILED', failure_reason = 'terminal_provider_failure',
              attempt_count = 1, current_attempt_index = 1 WHERE operation_id = ?`,
        ).run(operationId);
        env.__db.prepare(
          `INSERT INTO managed_operation_attempts (operation_id, attempt_index, provider_key_name, outcome,
              created_at, updated_at, create_in_flight)
           VALUES (?, 1, 'synthetic-operation-history', ?, ?, ?, ?)`,
        ).run(operationId, historical ? 'cleaned' : 'unknown', createdAt, createdAt, Number(!historical));
      }
    }
    const fetch = vi.fn(async () => { throw new Error('unexpected upstream request'); });
    vi.stubGlobal('fetch', fetch);
    await expect(rotate(env, old, replacement, 11)).resolves.toMatchObject({ status: 'legacy_busy' });
    vi.setSystemTime(new Date('2026-07-08T06:00:00Z'));
    if (history === 'relevant outstanding attempt') {
      await expect(rotate(env, old, replacement, 12)).resolves.toMatchObject({ status: 'legacy_busy' });
      expect(env.__db.prepare('SELECT discord_issue_status, discord_legacy_quarantined_at FROM openrouter_entitlements').get())
        .toEqual({ discord_issue_status: 'issuing', discord_legacy_quarantined_at: null });
      env.__db.prepare(`UPDATE managed_operation_attempts SET outcome = 'cleaned', create_in_flight = 0 WHERE operation_id = ?`).run(operationId);
    }
    await expect(rotate(env, old, replacement, 13)).resolves.toMatchObject({ status: 'committed' });
    expect(env.__db.prepare('SELECT * FROM openrouter_entitlements').get()).toMatchObject({
      discord_user_ref: userRef, discord_issue_status: 'cleanup_required',
      discord_legacy_quarantined_at: new Date().toISOString(), discord_issue_reserved_at: NOW,
      verified_hardware_hash: 'hardware-rotation-test', managed_credential_ref: null,
    });
    expect(env.__db.prepare('SELECT discord_user_ref, status FROM discord_identities').get()).toEqual({
      discord_user_ref: userRef, status: 'cleanup_required',
    });
    expect((await status(env, replacement)).status).toBe(200);
    const blockedTrial = await post(env, '/v1/trial/challenge', {
      installation_id: INSTALLATION_ID, device_public_key: replacement.devicePublicKey, app_version: '1.2.3',
    });
    const retryDiscord = await discordIssue(env, replacement);
    const blockedDiscord = await retryDiscord();
    for (const blocked of [blockedTrial, blockedDiscord]) {
      expect(blocked.status).toBe(409);
      await expect(blocked.json()).resolves.toMatchObject({ error: { subcode: 'discord_legacy_cleanup_required' } });
    }
    expect(fetch).not.toHaveBeenCalled();
  });

  it.each([
    'clean', 'retry', 'successor', 'resume cleanup', 'retry resumed cleanup', 'definitive rejection', 'ambiguous response',
  ] as const)('handles the late no-operation Discord provider result (%s)', async (outcome) => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW));
    const env = createTestBrokerEnv();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
    const issue = await discordIssue(env, old);
    const entered = Promise.withResolvers<void>();
    const resume = Promise.withResolvers<void>();
    let refusedDelete = false;
    const holdCleanup = outcome === 'resume cleanup' || outcome === 'retry resumed cleanup';
    const needsRetry = outcome === 'retry' || outcome === 'retry resumed cleanup';
    const provider = discordProvider(async () => {
      if (holdCleanup && !refusedDelete) {
        entered.resolve();
        await resume.promise;
      }
      if (needsRetry && !refusedDelete) {
        refusedDelete = true;
        return new Response(null, { status: 503 });
      }
    });
    const upstream = provider.fetchMock.getMockImplementation()!;
    provider.fetchMock.mockImplementation(async (input, init) => {
      if (holdCleanup && String(input).includes('/assignments/keys')) return new Response(null, { status: 503 });
      if (!holdCleanup && String(input) === 'https://openrouter.ai/api/v1/keys' && init?.method === 'POST') {
        entered.resolve();
        await resume.promise;
        if (outcome === 'definitive rejection') return new Response(null, { status: 400 });
        if (outcome === 'ambiguous response') return new Response(null, { status: 503 });
      }
      return upstream(input, init);
    });
    const pending = issue();
    let successor: unknown;
    try {
      await Promise.race([entered.promise, pending.then(() => { throw new Error('issue did not reach held provider call'); })]);
      vi.setSystemTime(new Date('2026-04-08T08:00:00Z'));
      await expect(rotate(env, old, replacement, 13)).resolves.toMatchObject({ status: 'committed' });
      expect(env.__db.prepare('SELECT discord_issue_status FROM openrouter_entitlements').get())
        .toEqual({ discord_issue_status: 'cleanup_required' });
      if (outcome === 'successor') {
        env.__db.prepare(
          `UPDATE openrouter_entitlements SET status = 'active', discord_issue_status = 'active',
             discord_issue_session_hash = 'successor-oauth-session', discord_legacy_quarantined_at = NULL,
             managed_credential_ref = 'successor-provider-key' WHERE installation_id = ?`,
        ).run(INSTALLATION_ID);
        env.__db.prepare(`UPDATE discord_identities SET status = 'active' WHERE entitlement_installation_id = ?`).run(INSTALLATION_ID);
        successor = env.__db.prepare('SELECT * FROM openrouter_entitlements').get();
      }
    } finally {
      resume.resolve();
    }
    const retired = await pending;
    expect(retired.status).toBe(500);
    await expect(retired.json()).resolves.not.toHaveProperty('openrouter_api_key');
    if (needsRetry) {
      expect(env.__db.prepare(`SELECT discord_issue_status, managed_credential_ref FROM openrouter_entitlements`).get())
        .toEqual({ discord_issue_status: 'cleanup_required', managed_credential_ref: provider.childKey.hash });
      const probe = await discordIssue(env, replacement);
      await expect((await probe()).json()).resolves.toMatchObject({ error: { subcode: 'discord_legacy_cleanup_required' } });
      vi.setSystemTime(new Date('2026-04-08T14:01:00Z'));
      await reconcileUndeliveredInstallationIssues(env, new Date(), createManagedCleanupBudget());
    }
    const deletes = provider.fetchMock.mock.calls.filter(([, init]) => init?.method === 'DELETE');
    expect(deletes.map(([url]) => String(url))).toEqual(
      Array(outcome === 'definitive rejection' || outcome === 'ambiguous response' ? 0 : needsRetry ? 2 : 1)
        .fill(`https://openrouter.ai/api/v1/keys/${provider.childKey.hash}`),
    );
    if (outcome === 'successor') {
      expect(env.__db.prepare('SELECT * FROM openrouter_entitlements').get()).toEqual(successor);
      expect(env.__db.prepare('SELECT status FROM discord_identities').get()).toEqual({ status: 'active' });
      return;
    }
    if (outcome === 'ambiguous response') {
      expect(env.__db.prepare(`SELECT discord_issue_status, managed_credential_ref FROM openrouter_entitlements`).get())
        .toEqual({ discord_issue_status: 'cleanup_required', managed_credential_ref: null });
      expect(env.__db.prepare('SELECT 1 FROM installation_issue_finalizations').get()).toBeUndefined();
      return;
    }
    expect(env.__db.prepare('SELECT 1 FROM openrouter_entitlements').get()).toBeUndefined();
    expect(env.__db.prepare('SELECT 1 FROM discord_identities').get()).toBeUndefined();
    const freshProvider = discordProvider();
    const retry = await discordIssue(env, replacement);
    await expect((await retry()).json()).resolves.toMatchObject({ openrouter_api_key: freshProvider.childKey.rawKey });
  });

  describe.each(['trial', 'discord'] as const)('%s no-ACK D1 reply loss', (source) => {
    it.each(['activation', 'response commitment'] as const)('recovers the exact %s outcome', async (phase) => {
      vi.useFakeTimers();
      vi.setSystemTime(new Date(NOW));
      const env = createTestBrokerEnv();
      const old = await createDeviceKeyPair('ed25519');
      const replacement = await createDeviceKeyPair();
      seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
      const begin = source === 'trial' ? trialIssue : discordIssue;
      const issue = await begin(env, old);
      const provider = discordProvider();
      let dropped = false;
      const batch = env.BROKER_DB.batch.bind(env.BROKER_DB);
      vi.spyOn(env.BROKER_DB, 'batch').mockImplementation(async (queries) => {
        const result = await batch(queries);
        const committed = phase === 'activation'
          ? env.__db.prepare(`SELECT 1 FROM installation_issue_finalizations WHERE managed_credential_ref = ?`).get(provider.childKey.hash)
          : env.__db.prepare(`SELECT 1 FROM openrouter_entitlements WHERE managed_credential_ref = ? AND no_ack_response_claim_id IS NOT NULL`).get(provider.childKey.hash);
        if (committed && !dropped) {
          dropped = true;
          throw new Error('simulated lost D1 reply after commit');
        }
        return result;
      });
      const response = await issue();
      expect(dropped).toBe(true);
      const replay = await issue();
      expect(replay.ok).toBe(false);
      await expect(replay.json()).resolves.not.toHaveProperty('openrouter_api_key');
      expect(provider.fetchMock.mock.calls.filter(([url, init]) =>
        String(url) === 'https://openrouter.ai/api/v1/keys' && init?.method === 'POST',
      )).toHaveLength(1);
      const deleted = provider.fetchMock.mock.calls.filter(([, init]) => init?.method === 'DELETE');
      if (phase === 'activation') {
        expect(response.status).toBe(500);
        await expect(response.json()).resolves.not.toHaveProperty('openrouter_api_key');
        expect(deleted.map(([url]) => String(url))).toEqual([`https://openrouter.ai/api/v1/keys/${provider.childKey.hash}`]);
        expect(env.__db.prepare(`SELECT 1 FROM openrouter_entitlements WHERE status = 'active'`).get()).toBeUndefined();
      } else {
        expect(response.status).toBe(200);
        await expect(response.json()).resolves.toMatchObject({ openrouter_api_key: provider.childKey.rawKey });
        expect(deleted).toHaveLength(0);
      }
      await expect(rotate(env, old, replacement, 14)).resolves.toMatchObject({ status: 'committed' });
      if (phase === 'activation') {
        const freshProvider = discordProvider();
        const fresh = await begin(env, replacement);
        await expect((await fresh()).json()).resolves.toMatchObject({ openrouter_api_key: freshProvider.childKey.rawKey });
      } else {
        expect(env.__db.prepare(`SELECT status, managed_credential_ref FROM openrouter_entitlements`).get())
          .toEqual({ status: 'active', managed_credential_ref: provider.childKey.hash });
      }
    });
  });
});
