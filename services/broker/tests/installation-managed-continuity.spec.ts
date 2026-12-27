import { afterEach, describe, expect, it, vi } from 'vitest';

import app from '../src/index';
import { createManagedOperation, hashManagedOperationResumeToken } from '../src/managed-operation';
import {
  createDeviceKeyPair,
  encodeBase64Url,
  signCanonicalDiscordIssueRequest,
  type DeviceKeyPair,
} from './test-support/installation-proof';
import { sha256Base64Url } from './test-support/hash';
import { buildManagedOperationId, buildManagedOperationResumeToken } from './test-support/managed-operation';
import { createTestBrokerEnv, insertEntitlement, type TestBrokerEnv } from './test-support/sqlite-d1';
import { seedBoundEd25519Installation } from './test-support/trial-api';

const NOW = '2026-04-08T06:00:00.000Z';
const INSTALLATION_ID = 'install-managed-rotation';
const MODEL = 'google/gemma-4-26b-a4b-it';
const ROTATION_PATH = '/v1/installation/rotate';
const KEYS_URL = 'https://openrouter.ai/api/v1/keys';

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

function discordProvider() {
  const fetchMock = vi.fn(async (input: string | URL, _init?: RequestInit) => {
    switch (String(input)) {
      case 'https://discord.com/api/oauth2/token': return Response.json({ access_token: 'discord-test-token', token_type: 'Bearer' });
      case 'https://discord.com/api/users/@me': return Response.json({ id: '1012095742771200000', verified: true });
      case KEYS_URL: return Response.json({ key: 'or-managed-child-key', data: { hash: 'managed-child-hash' } }, { status: 201 });
      case 'https://openrouter.ai/api/v1/guardrails/test-managed-guardrail-id/assignments/keys': return Response.json({ assigned_count: 1 });
      default: throw new Error(`unexpected upstream request: ${String(input)}`);
    }
  });
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

describe('managed installation continuity', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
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
    expect(delivery).toMatchObject({ openrouter_api_key: 'or-managed-child-key', delivery_ack_required: true });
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
    expect(provider.mock.calls.filter(([url, init]) => url === KEYS_URL && init?.method === 'POST')).toHaveLength(1);
  });

  it.each(['no operation', 'settled history', 'expired authorization', 'relevant outstanding attempt'] as const)('handles abandoned Discord ambiguity with %s', async (history) => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW));
    const env = createTestBrokerEnv();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    const userRef = 'ph-discord-user-v1_abandoned-operation';
    seedBoundEd25519Installation(env.__db, INSTALLATION_ID, old.devicePublicKey);
    insertEntitlement(env, {
      source: 'discord', subject_ref: userRef, installation_id: INSTALLATION_ID, status: 'issuing', reserved_at: NOW,
      hardware_hash: 'hardware-rotation-test', hardware_hash_salt_version: 7,
    });
    const reservation = () => env.__db.prepare('SELECT * FROM managed_entitlements').all();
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
      expect(reservation()).toEqual([expect.objectContaining({ status: 'issuing', quarantined_at: null })]);
      env.__db.prepare(`UPDATE managed_operation_attempts SET outcome = 'cleaned', create_in_flight = 0 WHERE operation_id = ?`).run(operationId);
    }
    await expect(rotate(env, old, replacement, 13)).resolves.toMatchObject({ status: 'committed' });
    expect(reservation()).toEqual([expect.objectContaining({
      subject_ref: userRef, status: 'cleanup_required', quarantined_at: new Date().toISOString(), reserved_at: NOW,
      hardware_hash: 'hardware-rotation-test', managed_credential_ref: null,
    })]);
    const retry = await discordIssue(env, replacement);
    const blocked = await retry();
    expect(blocked.status).toBe(409);
    await expect(blocked.json()).resolves.toMatchObject({ error: { subcode: 'discord_legacy_cleanup_required' } });
    expect(fetch).not.toHaveBeenCalled();
  });
});
