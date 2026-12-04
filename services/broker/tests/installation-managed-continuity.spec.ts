import { afterEach, describe, expect, it, vi } from 'vitest';

import app from '../src/index';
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
import { createTestBrokerEnv, type TestBrokerEnv } from './test-support/sqlite-d1';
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

async function legacyIssue(env: TestBrokerEnv, old: DeviceKeyPair) {
  seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
  const release = await createPendingReleaseSession({
    env, installationId: INSTALLATION_ID, appVersion: '1.2.3', hardwareHash: 'hardware-rotation-test', keyPair: old,
  });
  return async () => postIssue(env, await signCanonicalIssueRequest(old.privateKey, {
    installation_id: INSTALLATION_ID, device_public_key: old.devicePublicKey,
    release_token: release.releaseToken, hardware_hash: release.hardwareHash,
    reason: 'llm_start', budget_usd: 0.07, model: MODEL, signed_at: new Date().toISOString(),
  }));
}

describe('managed installation continuity', () => {
  afterEach(() => {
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
    const issue = await legacyIssue(env, old);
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
    const redirectUri = 'http://127.0.0.1:62187/discord/callback';
    const started = await post(env, '/v1/auth/discord/start', {
      installation_id: INSTALLATION_ID, device_public_key: old.devicePublicKey,
      app_version: '1.2.3', redirect_uri: redirectUri,
    });
    expect(started.status).toBe(200);
    const session = await started.json() as {
      authorization_url: string; issue_nonce: string; fingerprint_salt_version: number;
    };
    const provider = mockOpenRouterManagementApi();
    const upstream = provider.fetchMock.getMockImplementation()!;
    provider.fetchMock.mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === 'https://discord.com/api/oauth2/token') return Response.json({ access_token: 'discord-test-token', token_type: 'Bearer' });
      if (url === 'https://discord.com/api/users/@me') return Response.json({ id: '1012095742771200000', verified: true });
      return upstream(input, init);
    });
    const operation = {
      operation_id: buildManagedOperationId(),
      resume_token: buildManagedOperationResumeToken(),
      installation_id: INSTALLATION_ID,
    };
    const signed = await signCanonicalDiscordIssueRequest(old.privateKey, {
      installation_id: INSTALLATION_ID, device_public_key: old.devicePublicKey,
      code: 'discord-test-code', state: new URL(session.authorization_url).searchParams.get('state')!,
      redirect_uri: redirectUri, hardware_hash: 'hardware-rotation-test',
      hardware_hash_salt_version: session.fingerprint_salt_version, app_version: '1.2.3',
      reason: 'llm_start', budget_usd: 0.07, model: MODEL,
      issue_nonce: session.issue_nonce, signed_at: NOW,
    });
    const issued = await post(env, '/v1/providers/openrouter/discord/issue', {
      ...signed, ...operation, delivery_ack_supported: true,
    });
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
    const issue = await legacyIssue(env, old);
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
});
