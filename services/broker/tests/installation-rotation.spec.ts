import { createHash } from 'node:crypto';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import app from '../src/index';
import { encodeBase64Url, randomBase64Url } from '../src/crypto';
import { createDeviceKeyPair, type DeviceKeyPair } from './test-support/installation-proof';
import { createTestBrokerEnv, insertEntitlement, type TestBrokerEnv } from './test-support/sqlite-d1';

const installationId = '019a3544-3380-7000-8000-000000000567';
const otherId = '019a3544-3380-7000-8000-000000000568';
const path = '/v1/installation/rotate';
const tokenPath = '/v1/puri/token';
const now = '2026-10-30T12:00:00.000Z';
const encoder = new TextEncoder();
const databases: TestBrokerEnv[] = [];

function environment(options: Parameters<typeof createTestBrokerEnv>[0] = {}) {
  const env = Object.assign(createTestBrokerEnv(options), {
    PURI_TOKEN_SECRET: 'installation-rotation-test-token-secret',
    PURI_IDENTITY_HMAC_SECRET: 'installation-rotation-test-identity-secret',
  });
  databases.push(env);
  return env;
}

function seedBinding(env: TestBrokerEnv, key: DeviceKeyPair, id = installationId) {
  env.__db.prepare(`INSERT INTO installations (installation_id, device_public_key, app_version, puri_bound_at)
    VALUES (?, ?, '1.2.3', ?)`).run(id, key.devicePublicKey, now);
}

function post(env: TestBrokerEnv, request: unknown, endpoint = path, ip = '203.0.113.44') {
  return app.request(`https://broker.test${endpoint}`, {
    method: 'POST', headers: { 'content-type': 'application/json', 'cf-connecting-ip': ip },
    body: typeof request === 'string' ? request : JSON.stringify(request),
  }, env);
}

async function sign(key: DeviceKeyPair, bytes: Uint8Array<ArrayBuffer>) {
  const sig = await crypto.subtle.sign(key.privateKey.algorithm, key.privateKey, bytes);
  return encodeBase64Url(new Uint8Array(sig));
}

interface RotationProof {
  installation_id: string;
  old_public_key: string;
  new_public_key: string;
  operation_id: string;
  nonce: string;
  signed_at: string;
  old_signature: string;
  new_signature: string;
}

async function proof(old: DeviceKeyPair, replacement: DeviceKeyPair, id = installationId, signedAt = new Date().toISOString()): Promise<RotationProof> {
  const oldKey = old.devicePublicKey;
  const newKey = replacement.devicePublicKey;
  const operationId = createHash('sha256').update([
    'puripuly-heart:installation-rotation-id:v1', id, oldKey, newKey,
  ].join('\n')).digest('base64url');
  const nonce = randomBase64Url(32);
  const payload = encoder.encode([
    'puripuly-heart:installation-rotate:v1', 'POST', path, id, 'ed25519', oldKey,
    'ml-dsa-44', newKey, operationId, nonce, signedAt,
  ].join('\n'));
  return {
    installation_id: id, old_public_key: oldKey, new_public_key: newKey,
    operation_id: operationId, nonce, signed_at: signedAt,
    old_signature: await sign(old, payload), new_signature: await sign(replacement, payload),
  };
}

async function tokenRequest(key: DeviceKeyPair) {
  const request = {
    installation_id: installationId, device_public_key: key.devicePublicKey, app_version: '1.2.3',
    signed_at: new Date().toISOString(), nonce: randomBase64Url(32), signature_alg: key.algorithm,
  };
  const v1 = ['puripuly-heart:puri-token:v1', 'POST', tokenPath, 'puripuly-agent-relay',
    request.installation_id, request.device_public_key, request.app_version, request.signed_at, request.nonce].join('\n');
  const payload = key.algorithm === 'ed25519' ? v1
    : `puripuly-heart:installation-proof:v2\nml-dsa-44\nPOST\n${tokenPath}\n${v1}`;
  return { ...request, signature: await sign(key, encoder.encode(payload)) };
}

function currentKey(env: TestBrokerEnv) {
  return env.__db.prepare('SELECT device_public_key FROM installations WHERE installation_id = ?').get(installationId)?.device_public_key;
}

function receipts(env: TestBrokerEnv) {
  return env.__db.prepare('SELECT installation_id, old_public_key, new_public_key, operation_id, committed_at FROM installation_key_rotations').all();
}

function expectedOutcome(request: RotationProof, status: string) {
  return {
    installation_id: request.installation_id, device_public_key: request.new_public_key,
    operation_id: request.operation_id, status,
  };
}

function nextMinute(minutes: number) {
  return new Date(Date.parse(now) + minutes * 60_000).toISOString();
}

describe('installation rotation boundary', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(now));
  });
  afterEach(() => {
    databases.splice(0).forEach((env) => env.__db.close());
    vi.useRealTimers();
  });

  it('moves only the binding, preserves entitlement and token subject, and authenticates lost-response recovery', async () => {
    const env = environment();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    seedBinding(env, old);
    insertEntitlement(env, {
      installation_id: installationId, status: 'active', budget_usd: 3, managed_credential_ref: 'child-key-ref',
    });
    const before = env.__db.prepare('SELECT * FROM installations').get();
    const entitlement = env.__db.prepare('SELECT * FROM openrouter_entitlements').get();
    const token = await post(env, await tokenRequest(old), tokenPath);
    expect(token.status).toBe(200);
    const previous = await token.json() as { access_token: string };
    const previousClaims = JSON.parse(Buffer.from(previous.access_token.split('.')[1], 'base64url').toString());

    const request = await proof(old, replacement);
    const committed = await post(env, request);
    expect(committed.status).toBe(200);
    expect(committed.headers.get('cache-control')).toBe('no-store');
    expect(await committed.json()).toEqual(expectedOutcome(request, 'committed'));
    expect((await post(env, request)).status).toBe(401);
    expect((await post(env, await tokenRequest(old), tokenPath)).status).toBe(409);
    const nextToken = await post(env, await tokenRequest(replacement), tokenPath);
    expect(nextToken.status).toBe(200);
    const next = await nextToken.json() as { access_token: string };
    const nextClaims = JSON.parse(Buffer.from(next.access_token.split('.')[1], 'base64url').toString());
    expect(nextClaims.sub).toBe(previousClaims.sub);
    expect(env.__db.prepare('SELECT * FROM installations').get()).toEqual({ ...before, device_public_key: replacement.devicePublicKey });
    expect(env.__db.prepare('SELECT * FROM openrouter_entitlements').get()).toEqual(entitlement);
    expect(env.__db.prepare('SELECT admitted_at FROM puri_enrollment_admissions').all()).toEqual([]);

    vi.setSystemTime(new Date(nextMinute(24 * 60)));
    env.__db.exec(`UPDATE broker_config SET value = json_set(value, '$.dailyReport.enabled', json('false'))
      WHERE key = 'abuse_controls'`);
    await app.scheduled({ scheduledTime: Date.now() }, env, {});
    expect(env.__db.prepare('SELECT nonce FROM installation_rotation_nonces').all()).toEqual([]);
    expect(env.__db.prepare('SELECT subject_key FROM installation_rotation_rate_limits').all()).toEqual([]);
    expect((await post(env, request)).status).toBe(401);
    const retry = await post(env, await proof(old, replacement));
    expect(retry.status).toBe(200);
    expect(await retry.json()).toEqual(expectedOutcome(request, 'committed'));
    expect(receipts(env)).toEqual([{ installation_id: installationId, old_public_key: old.devicePublicKey,
      new_public_key: replacement.devicePublicKey, operation_id: request.operation_id, committed_at: now }]);
    expect((await post(env, await proof(old, await createDeviceKeyPair()))).status).toBe(409);
    expect((await post(env, await proof(old, await createDeviceKeyPair(), otherId))).status).toBe(409);
  });

  it('requires two proofs before reporting absence or exact replacement presence, without asserting continuity', async () => {
    const env = environment();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    const request = await proof(old, replacement);
    const differentOld = await createDeviceKeyPair('ed25519');
    const differentReplacement = await createDeviceKeyPair();
    const wrongEd = await proof(differentOld, replacement);
    const wrongMl = await proof(old, differentReplacement);
    expect((await post(env, { ...request, old_signature: wrongEd.old_signature })).status).toBe(401);
    expect((await post(env, { ...request, new_signature: wrongMl.new_signature })).status).toBe(401);
    expect((await post(env, { ...request, operation_id: randomBase64Url(32) })).status).toBe(401);
    expect((await post(env, { ...request, new_public_key: `${request.new_public_key}=` })).status).toBe(400);
    expect((await post(env, { ...request, junk: null })).status).toBe(400);
    const absent = await post(env, request);
    expect(absent.status).toBe(200);
    expect(await absent.json()).toEqual(expectedOutcome(request, 'unregistered'));
    expect(currentKey(env)).toBeUndefined();
    expect(receipts(env)).toEqual([]);

    const enroll = await post(env, await tokenRequest(replacement), tokenPath);
    expect(enroll.status).toBe(200);
    const recorded = await proof(old, replacement);
    const present = await post(env, recorded);
    expect(present.status).toBe(200);
    expect(await present.json()).toEqual(expectedOutcome(request, 'replacement_bound'));
    expect((await post(env, recorded)).status).toBe(401);
    expect(receipts(env)).toEqual([]);
    expect((await post(env, await proof(old, replacement, otherId))).status).toBe(409);
    expect((await post(env, await proof(old, differentReplacement))).status).toBe(409);
    seedBinding(env, old, otherId);
    expect((await post(env, await proof(old, replacement))).status).toBe(409);
    expect(currentKey(env)).toBe(replacement.devicePublicKey);
  });

  it('honors a noncanonical old spelling only for that exact historical binding, retaining its receipt after preflight expiry', async () => {
    const env = environment();
    const old = await createDeviceKeyPair('ed25519');
    const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';
    const last = alphabet.indexOf(old.devicePublicKey.slice(-1));
    const historicallyAccepted = { ...old, devicePublicKey: old.devicePublicKey.slice(0, -1) + alphabet[last + 1] };
    const replacement = await createDeviceKeyPair();
    const request = await proof(historicallyAccepted, replacement);
    expect((await post(env, request)).status).toBe(409);
    env.__db.prepare(`INSERT INTO installations (installation_id, device_public_key, app_version, last_seen_at,
      challenge, challenge_expires_at, challenge_salt_version)
      VALUES (?, ?, '1.2.3', ?, 'last-challenge', ?, 1)`)
      .run(installationId, historicallyAccepted.devicePublicKey, now, nextMinute(-1));
    expect((await post(env, await proof(old, replacement))).status).toBe(409);
    expect(await (await post(env, request)).json()).toEqual(expectedOutcome(request, 'committed'));
    vi.setSystemTime(new Date(nextMinute(24 * 60 + 1)));
    expect(await (await post(env, await proof(historicallyAccepted, replacement))).json())
      .toEqual(expectedOutcome(request, 'committed'));
    expect(currentKey(env)).toBe(replacement.devicePublicKey);
  });

  it('retains a rotated preflight during ordinary cleanup but removes its receipt and nonce on maintenance deletion', async () => {
    const env = environment();
    const old = await createDeviceKeyPair('ed25519');
    const abandoned = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    const seedPreflight = env.__db.prepare(`INSERT INTO installations (
      installation_id, device_public_key, app_version, last_seen_at, challenge, challenge_expires_at, challenge_salt_version
    ) VALUES (?, ?, '1.2.3', ?, 'last-challenge', ?, 1)`);
    seedPreflight.run(installationId, old.devicePublicKey, now, nextMinute(-1));
    seedPreflight.run(otherId, abandoned.devicePublicKey, now, nextMinute(-1));
    const request = await proof(old, replacement);
    expect(await (await post(env, request)).json()).toEqual(expectedOutcome(request, 'committed'));

    vi.setSystemTime(new Date(nextMinute(25 * 60)));
    env.__db.exec(`UPDATE broker_config SET value = json_set(value, '$.dailyReport.enabled', json('false'))
      WHERE key = 'abuse_controls'`);
    await app.scheduled({ scheduledTime: Date.now() }, env, {});
    expect(env.__db.prepare('SELECT installation_id, device_public_key FROM installations').all()).toEqual([
      { installation_id: installationId, device_public_key: replacement.devicePublicKey },
    ]);

    const retry = await proof(old, replacement);
    expect(await (await post(env, retry)).json()).toEqual(expectedOutcome(request, 'committed'));
    expect(receipts(env)).toMatchObject([{ operation_id: request.operation_id }]);
    expect(env.__db.prepare('SELECT nonce FROM installation_rotation_nonces').all()).toEqual([{ nonce: retry.nonce }]);

    const deleted = await env.BROKER_DB.prepare('DELETE FROM installations WHERE installation_id IN (?)')
      .bind(installationId).run();
    expect(deleted.meta.changes).toBe(1);
    expect(currentKey(env)).toBeUndefined();
    expect(receipts(env)).toEqual([]);
    expect(env.__db.prepare('SELECT nonce FROM installation_rotation_nonces').all()).toEqual([]);
    expect(await (await post(env, await proof(old, replacement))).json()).toEqual(expectedOutcome(request, 'unregistered'));
    expect((await post(env, await tokenRequest(old), tokenPath)).status).toBe(426);
  });

  it('drains live trial authority, rejects a busy nonce replay, then progresses past an orphaned expired release lock', async () => {
    const env = environment();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    seedBinding(env, old);
    env.__db.prepare(`UPDATE installations SET challenge = 'challenge',
      challenge_expires_at = ?, challenge_salt_version = 1 WHERE installation_id = ?`).run(nextMinute(1), installationId);
    const request = await proof(old, replacement);
    const busy = await post(env, request);
    expect(busy.status).toBe(200);
    expect(await busy.json()).toEqual(expectedOutcome(request, 'legacy_busy'));
    expect((await post(env, request)).status).toBe(401);
    expect(currentKey(env)).toBe(old.devicePublicKey);
    expect(receipts(env)).toEqual([]);

    vi.setSystemTime(new Date(nextMinute(2)));
    insertEntitlement(env, { installation_id: installationId, status: 'pending_release', budget_usd: 3,
      managed_credential_ref: '__issue_lock__:held', release_session_ref: 'held', release_token_hash: 'verified-release',
      release_token_expires_at: nextMinute(3) });
    const verified = await post(env, await proof(old, replacement));
    expect(verified.status).toBe(200);
    expect(await verified.json()).toEqual(expectedOutcome(request, 'legacy_busy'));

    vi.setSystemTime(new Date(nextMinute(4)));
    const settled = await post(env, await proof(old, replacement));
    expect(settled.status).toBe(200);
    expect(await settled.json()).toEqual(expectedOutcome(request, 'committed'));
  });

  it('drains live legacy-bound Discord work and issuer leases without blocking independent QQ work', async () => {
    const env = environment();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    seedBinding(env, old);
    env.__db.prepare(`INSERT INTO discord_oauth_sessions (state_hash, installation_id, device_public_key,
      redirect_uri, issue_nonce_hash, fingerprint_salt_version, status, expires_at)
      VALUES ('state', ?, ?, 'http://127.0.0.1/discord/callback', 'nonce', 1, 'pending', ?)`)
      .run(installationId, old.devicePublicKey, nextMinute(1));
    const request = await proof(old, replacement);
    expect(await (await post(env, request)).json()).toEqual(expectedOutcome(request, 'legacy_busy'));
    vi.setSystemTime(new Date(nextMinute(2)));
    const insertOperation = env.__db.prepare(`INSERT INTO managed_operations (operation_id,
      issue_source, subject_ref, installation_id, device_public_key, state, resume_token_hash, auth_expires_at, client_action)
      VALUES (?, ?, 'test-subject', ?, ?, ?, ?, ?, ?)`);
    insertOperation.run('ph-mop-v1_discord', 'discord', installationId, old.devicePublicKey,
      'DELIVERY_PENDING', `ph-mop-resume-v1_${'a'.repeat(64)}`, nextMinute(1), 'acknowledge_delivery');
    insertOperation.run('ph-mop-v1_qq', 'qq', installationId, null,
      'DELIVERY_PENDING', `ph-mop-resume-v1_${'b'.repeat(64)}`, nextMinute(10), 'acknowledge_delivery');
    expect(await (await post(env, await proof(old, replacement))).json()).toEqual(expectedOutcome(request, 'legacy_busy'));
    env.__db.prepare(`UPDATE managed_operations SET state = 'ACTIVE' WHERE operation_id = 'ph-mop-v1_discord'`).run();
    env.__db.prepare(`INSERT INTO installation_issue_finalizations (installation_id, device_public_key, claim_id, expires_at)
      VALUES (?, ?, 'held-finalization', ?)`).run(installationId, old.devicePublicKey, nextMinute(3));
    expect(await (await post(env, await proof(old, replacement))).json()).toEqual(expectedOutcome(request, 'legacy_busy'));
    vi.setSystemTime(new Date(nextMinute(4)));
    expect(await (await post(env, await proof(old, replacement))).json()).toEqual(expectedOutcome(request, 'committed'));
    expect(env.__db.prepare("SELECT state FROM managed_operations WHERE issue_source = 'qq'").get()).toEqual({ state: 'DELIVERY_PENDING' });
  });

  it('rolls the nonce and replacement back if persisting the receipt fails, then succeeds on retry', async () => {
    let failReceipt = true;
    const env = environment({ beforeRun: ({ sql }) => {
      if (failReceipt && sql.includes('INSERT INTO installation_key_rotations')) throw new Error('synthetic receipt failure');
    } });
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    seedBinding(env, old);
    const request = await proof(old, replacement);
    expect((await post(env, request)).status).toBe(500);
    expect(currentKey(env)).toBe(old.devicePublicKey);
    expect(receipts(env)).toEqual([]);
    expect(env.__db.prepare('SELECT nonce FROM installation_rotation_nonces').all()).toEqual([]);
    failReceipt = false;
    expect(await (await post(env, request)).json()).toEqual(expectedOutcome(request, 'committed'));
  });

  it('bounds request bytes and limits network attempts independently of token requests', async () => {
    const env = environment();
    const old = await createDeviceKeyPair('ed25519');
    const replacement = await createDeviceKeyPair();
    seedBinding(env, old);
    env.__db.exec(`UPDATE broker_config SET value = json_set(value, '$.puriTokenIp.maxRequests', 1)
      WHERE key = 'abuse_controls'`);
    const request = await proof(old, replacement);
    const json = JSON.stringify(request);
    const atLimit = json + ' '.repeat(8192 - Buffer.byteLength(json));
    expect((await post(env, atLimit + ' ')).status).toBe(413);
    expect((await post(env, await proof(old, replacement, installationId, nextMinute(2)))).status).toBe(401);
    expect((await post(env, { ...request, operation_id: randomBase64Url(32) })).status).toBe(401);
    expect((await post(env, atLimit)).status).toBe(429);
    expect((await post(env, await tokenRequest(old), tokenPath)).status).toBe(200);
    const otherNetwork = await post(env, atLimit, path, '198.51.100.44');
    expect(otherNetwork.status).toBe(200);
    expect(await otherNetwork.json()).toEqual(expectedOutcome(request, 'committed'));
  });
});
