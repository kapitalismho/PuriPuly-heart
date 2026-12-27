import { afterEach, describe, expect, it, vi } from 'vitest';

import app from '../src/index';
import { reconcileUndeliveredInstallationIssues } from '../src/installation-issue-finalization';
import { deleteExpiredInstallationRotationState } from '../src/installation-rotation';
import { createManagedCleanupBudget } from '../src/managed-cleanup';
import { getSubjectEntitlement } from '../src/managed-entitlements';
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

function newOperation() {
  return {
    operation_id: buildManagedOperationId(), resume_token: buildManagedOperationResumeToken(), installation_id: INSTALLATION_ID,
  };
}

async function discordIssue(env: TestBrokerEnv, keyPair: DeviceKeyPair, operation = newOperation()) {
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
  return () => post(env, '/v1/providers/openrouter/discord/issue', {
    ...signed, ...operation, delivery_ack_supported: true,
  });
}

function seedDiscordReservation(env: TestBrokerEnv, userRef: string, status: 'issuing' | 'active' | 'cleanup_required'): void {
  env.__db.prepare(
    `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
     VALUES (?, ?, ?, ?, ?)`,
  ).run(userRef, INSTALLATION_ID, status, NOW, NOW);
  insertEntitlement(env, {
    installation_id: INSTALLATION_ID, status: status === 'active' ? 'active' : 'pending_release', budget_usd: 0.07,
    discord_user_ref: userRef, discord_issue_status: status, discord_issue_reserved_at: NOW,
    verified_hardware_hash: 'hardware-rotation-test', verified_hardware_hash_salt_version: 7,
  });
}

function seedUndeliveredDiscordKey(
  env: TestBrokerEnv, key: DeviceKeyPair,
  issue: { userRef: string; claimId: string; credentialRef: string; operationId?: string },
): void {
  env.__db.prepare(
    `INSERT INTO installation_issue_finalizations
       (installation_id, device_public_key, claim_id, expires_at, managed_credential_ref, discord_user_ref, operation_id, attempt_index)
     VALUES (?, ?, ?, '2026-04-08T06:05:00.000Z', ?, ?, ?, ?)`,
  ).run(
    INSTALLATION_ID, key.devicePublicKey, issue.claimId, issue.credentialRef, issue.userRef,
    issue.operationId ?? null, issue.operationId ? 1 : null,
  );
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
    const operation = newOperation();
    const issue = await discordIssue(env, old, operation);
    const provider = discordProvider();
    const issued = await issue();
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

  it('reaps an undelivered trial credential after lease expiry without exposing it', async () => {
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
    const provider = discordProvider(async () => {
      if (!holdCleanup) return;
      holdCleanup = false;
      cleanup.resolve();
      await releaseCleanup.promise;
      return new Response(null, { status: 503 });
    });
    const issued = (await trialIssue(env, old))();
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
    await expect(rotate(env, old, replacement, 10)).resolves.toMatchObject({ status: 'committed' });
    const freshProvider = discordProvider();
    const retry = await trialIssue(env, replacement);
    const delivered = await retry();
    expect(delivered.status).toBe(200);
    await expect(delivered.json()).resolves.toMatchObject({ openrouter_api_key: freshProvider.childKey.rawKey });
  });

  it.each(['delivered', 'delivered with an operation', 'quarantined'] as const)('reaps an undelivered Discord key left by the old Worker (%s)', async (left) => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW));
    const env = createTestBrokerEnv();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    const userRef = 'ph-discord-user-v1_undelivered';
    const claimId = 'undelivered-oauth-session';
    let refuseDelete = true;
    const provider = discordProvider(async () => refuseDelete ? new Response(null, { status: 503 }) : undefined);
    const credentialRef = provider.childKey.hash;
    const operation = left === 'delivered with an operation' ? newOperation() : undefined;
    const quarantined = left === 'quarantined';
    seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
    seedDiscordReservation(env, userRef, quarantined ? 'cleanup_required' : 'active');
    env.__db.prepare(
      `UPDATE openrouter_entitlements SET managed_credential_ref = ?, discord_issue_session_hash = ?, issued_at = ?,
          expires_at = ?, discord_issue_delivered_at = ?, discord_legacy_quarantined_at = ?`,
    ).run(credentialRef, claimId, ...(quarantined ? [null, null, null, NOW] : [NOW, '2026-07-08T06:00:00.000Z', NOW, null]));
    env.__db.prepare(
      `INSERT INTO discord_oauth_sessions
         (state_hash, installation_id, device_public_key, redirect_uri, issue_nonce_hash, fingerprint_salt_version, status, expires_at)
       VALUES (?, ?, ?, 'http://127.0.0.1:62187/discord/callback', 'nonce', 7, 'consumed', ?)`,
    ).run(claimId, INSTALLATION_ID, old.devicePublicKey, NOW);
    env.__db.prepare(
      `INSERT INTO broker_issue_success_events (issue_source, installation_id, subject_ref, managed_credential_ref, observed_at)
       VALUES ('discord', ?, ?, ?, ?)`,
    ).run(INSTALLATION_ID, INSTALLATION_ID, credentialRef, NOW);
    if (operation) {
      await createManagedOperation(env.BROKER_DB, {
        operationId: operation.operation_id, resumeTokenHash: await hashManagedOperationResumeToken(operation.resume_token),
        issueSource: 'discord', subjectRef: userRef, installationId: INSTALLATION_ID,
        devicePublicKey: old.devicePublicKey, now: new Date(NOW),
      });
      env.__db.prepare("UPDATE managed_operations SET state = 'ACTIVE', attempt_count = 1, current_attempt_index = 1").run();
      env.__db.prepare(
        `INSERT INTO managed_operation_attempts
           (operation_id, attempt_index, provider_key_name, managed_credential_ref, outcome, created_at, updated_at)
         VALUES (?, 1, 'undelivered', ?, 'created', ?, ?)`,
      ).run(operation.operation_id, credentialRef, NOW, NOW);
    }
    seedUndeliveredDiscordKey(env, old, { userRef, claimId, credentialRef, operationId: operation?.operation_id });

    vi.setSystemTime(new Date('2026-04-08T06:16:00Z'));
    await reconcileUndeliveredInstallationIssues(env, new Date(), createManagedCleanupBudget());
    expect(env.__db.prepare(
      `SELECT status, discord_issue_status, managed_credential_ref, issued_at, expires_at, discord_issue_delivered_at
         FROM openrouter_entitlements`,
    ).get()).toEqual({
      status: 'pending_release', discord_issue_status: 'cleanup_required', managed_credential_ref: credentialRef,
      issued_at: null, expires_at: null, discord_issue_delivered_at: null,
    });
    expect(env.__db.prepare('SELECT status FROM discord_identities').get()).toEqual({ status: 'cleanup_required' });
    expect(env.__db.prepare('SELECT status FROM discord_oauth_sessions').get()).toEqual({ status: 'failed' });
    expect(env.__db.prepare('SELECT 1 FROM broker_issue_success_events').get()).toBeUndefined();
    expect(provider.fetchMock.mock.calls.filter(([url]) => String(url) === 'https://discord.test/immediate-alert')).toHaveLength(1);
    await expect(rotate(env, old, replacement, 7)).resolves.toMatchObject({ status: 'legacy_busy' });

    refuseDelete = false;
    vi.setSystemTime(new Date('2026-04-08T12:17:00Z'));
    await reconcileUndeliveredInstallationIssues(env, new Date(), createManagedCleanupBudget());
    expect(provider.fetchMock.mock.calls.filter(([, init]) => init?.method === 'DELETE').map(([url]) => String(url)))
      .toEqual(Array(2).fill(`https://openrouter.ai/api/v1/keys/${credentialRef}`));
    for (const table of ['managed_entitlements', 'openrouter_entitlements', 'discord_identities', 'installation_issue_finalizations']) {
      expect(env.__db.prepare(`SELECT 1 FROM ${table}`).get(), table).toBeUndefined();
    }
    if (operation) {
      const historic = await post(env, '/v1/providers/openrouter/managed-operation/status', operation);
      await expect(historic.json()).resolves.toMatchObject({ state: 'FAILED', failure_reason: 'terminal_provider_failure' });
    }
    await expect(rotate(env, old, replacement, 8)).resolves.toMatchObject({ status: 'committed' });
    const freshProvider = discordProvider();
    const retry = await discordIssue(env, replacement);
    await expect((await retry()).json()).resolves.toMatchObject({ openrouter_api_key: freshProvider.childKey.rawKey });
  });

  it('leaves a later Discord entitlement alone while reaping an undelivered key left by the old Worker', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-04-08T06:16:00Z'));
    const env = createTestBrokerEnv();
    const key = await createDeviceKeyPair('ed25519');
    const userRef = 'ph-discord-user-v1_successor';
    const provider = discordProvider();
    seedBoundEd25519Installation(env.__db, INSTALLATION_ID, key.devicePublicKey);
    seedDiscordReservation(env, userRef, 'active');
    env.__db.prepare(
      `UPDATE openrouter_entitlements
          SET managed_credential_ref = 'successor-key', discord_issue_session_hash = 'successor-session', issued_at = ?`,
    ).run(NOW);
    seedUndeliveredDiscordKey(env, key, { userRef, claimId: 'earlier-session', credentialRef: provider.childKey.hash });
    const successor = await getSubjectEntitlement(env.BROKER_DB, 'discord', userRef);

    await reconcileUndeliveredInstallationIssues(env, new Date(), createManagedCleanupBudget());

    expect(await getSubjectEntitlement(env.BROKER_DB, 'discord', userRef)).toEqual(successor);
    expect(successor).toMatchObject({ status: 'active', managed_credential_ref: 'successor-key' });
    expect(env.__db.prepare('SELECT 1 FROM installation_issue_finalizations').get()).toBeUndefined();
    expect(provider.fetchMock.mock.calls.filter(([, init]) => init?.method === 'DELETE').map(([url]) => String(url)))
      .toEqual([`https://openrouter.ai/api/v1/keys/${provider.childKey.hash}`]);
  });

  it.each(['no operation', 'settled history', 'expired authorization', 'relevant outstanding attempt'] as const)('handles abandoned Discord ambiguity with %s', async (history) => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW));
    const env = createTestBrokerEnv();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    const userRef = 'ph-discord-user-v1_abandoned-operation';
    seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
    seedDiscordReservation(env, userRef, 'issuing');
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

  it.each(['activation', 'response commitment'] as const)('recovers the exact trial %s outcome after a lost D1 reply', async (phase) => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW));
    const env = createTestBrokerEnv();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
    const issue = await trialIssue(env, old);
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
      const fresh = await trialIssue(env, replacement);
      await expect((await fresh()).json()).resolves.toMatchObject({ openrouter_api_key: freshProvider.childKey.rawKey });
    } else {
      expect(env.__db.prepare(`SELECT status, managed_credential_ref FROM openrouter_entitlements`).get())
        .toEqual({ status: 'active', managed_credential_ref: provider.childKey.hash });
    }
  });
});
