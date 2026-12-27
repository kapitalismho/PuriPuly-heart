import { createHash, createHmac } from 'node:crypto';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import app from '../src/index';
import { getManagedOperation, listManagedOperationAttempts } from '../src/managed-operation';
import { resolveRequestNetworkIdentity } from '../src/network-identity';
import { updateAbuseControls, updateAbuseRuntimeState } from './test-support/abuse-controls';
import { normalizedErrorEnvelope } from './test-support/errors';
import { buildManagedOperationId, buildManagedOperationResumeToken } from './test-support/managed-operation';
import { createTestBrokerEnv, testNetworkIdentitySecrets, type TestBrokerEnv } from './test-support/sqlite-d1';

const ASSERT_PATH = '/v1/auth/qq/assert';
const ACK_PATH = '/v1/providers/openrouter/managed-key-delivery/ack';
const RESUME_PATH = '/v1/providers/openrouter/managed-operation/resume';
const KEYS_URL = 'https://openrouter.ai/api/v1/keys';
const GUARDRAIL_URL = 'https://openrouter.ai/api/v1/guardrails/test-managed-guardrail-id/assignments/keys';
const NOW = '2026-06-05T12:00:00.000Z';
const EXPIRES_AT = '2026-09-05T12:00:00.000Z';
const STALE = '2026-06-05T11:40:00.000Z';
const IDENTITY = 'qq-openid-private-user';
const RAW_KEY = 'sk-qq-raw-key';
const KEY_HASH = 'hash_qq_key';

const hmac = (secret: string, value: string) => createHmac('sha256', secret).update(value);
const { QQ_AUTH_HMAC_PSK } = createTestBrokerEnv();
const CREDENTIAL = hmac(QQ_AUTH_HMAC_PSK, IDENTITY).digest('hex');
const SUBJECT_REF = `ph-qq-subject-v1_${hmac(QQ_AUTH_HMAC_PSK, `puripuly-heart:qq-subject:v1\n${IDENTITY}`).digest('base64url')}`;
const PRIVATE = [IDENTITY, CREDENTIAL, RAW_KEY];

const INTERNAL_ERROR = normalizedErrorEnvelope({
  code: 'internal_error', class: 'retryable', message: 'broker encountered an unexpected internal error',
});
const LIFETIME_USED = normalizedErrorEnvelope({
  code: 'trial_not_eligible', class: 'terminal', subcode: 'qq_lifetime_used',
  message: 'QQ subject has already used a managed trial',
});

interface Entitlement {
  status: 'issuing' | 'delivery_pending' | 'active' | 'cleanup_required';
  revoked: 0 | 1;
  managed_credential_ref: string | null;
  budget_usd: number;
  reserved_at: string;
  creation_started_at: string | null;
  issued_at: string | null;
  expires_at: string | null;
  delivered_at: string | null;
}

describe('QQ auth assertion route', () => {
  let logs: unknown[][];

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date(NOW));
    logs = [];
    for (const level of ['error', 'warn', 'info', 'log'] as const) {
      vi.spyOn(console, level).mockImplementation((...line: unknown[]) => { logs.push(line); });
    }
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it.each([
    ['OPENROUTER_MANAGEMENT_API_KEY', '   '],
    ['OPENROUTER_MANAGED_GUARDRAIL_ID', undefined],
  ])('only verifies while %s is %j', async (name, value) => {
    const env = createTestBrokerEnv();
    Object.assign(env, { [name]: value });
    const provider = openRouter();
    const stored = {
      qq_subject_ref: SUBJECT_REF,
      credential_hash: `sha256-base64url-v1_${createHash('sha256').update(CREDENTIAL).digest('base64url')}`,
      asserted_at: '2026-06-05T12:03:00.000Z',
      received_at: expect.any(String),
      status: 'verified',
    };

    for (const [status, asserted_at] of [
      ['verified', '2026-06-05T20:03:00+08:00'],
      ['already_verified', '2026-06-06T15:45:00Z'],
    ]) {
      const response = await assertQq(env, { asserted_at });
      expect(response.status).toBe(200);
      expect(await response.json()).toEqual({ ok: true, status, qq_subject_ref: SUBJECT_REF });
      expect(assertions(env)).toEqual([stored]);
    }
    expect(entitlement(env)).toBeUndefined();
    expect(provider.calls).toEqual([]);
  });

  it('offers a 0.07 key for three months and records the delivery once it is acknowledged', async () => {
    const env = createTestBrokerEnv();
    const provider = openRouter();
    const operationId = buildManagedOperationId();

    const response = await assertQq(env, { operation_id: operationId });

    expect(response.status).toBe(200);
    const offer = await response.json() as Record<string, string>;
    expect(offer).toEqual({
      ok: true,
      status: 'delivery_pending',
      qq_subject_ref: SUBJECT_REF,
      openrouter_api_key: RAW_KEY,
      managed_credential_ref: KEY_HASH,
      expires_at: EXPIRES_AT,
      delivery_ack_required: true,
      delivery_id: expect.any(String),
      delivery_ack_token: expect.any(String),
      delivery_ack_expires_at: '2026-06-05T12:15:00.000Z',
      openrouter_user_id: expect.stringMatching(/^ph-or-user-v1_[A-Za-z0-9_-]+$/u),
    });
    expect(provider.calls).toEqual([
      ['POST', KEYS_URL, {
        name: `puripuly-heart:mop:qq:${operationId.slice('ph-mop-v1_'.length).slice(0, 16)}:a1`,
        limit: 0.07,
        limit_reset: null,
        include_byok_in_limit: false,
        expires_at: EXPIRES_AT,
      }],
      ['POST', GUARDRAIL_URL, { key_hashes: [KEY_HASH] }],
    ]);
    const pending = {
      status: 'delivery_pending', revoked: 0, managed_credential_ref: KEY_HASH, budget_usd: 0.07, reserved_at: NOW,
      creation_started_at: NOW, issued_at: NOW, expires_at: EXPIRES_AT, delivered_at: null,
    };
    expect(entitlement(env)).toEqual(pending);
    expect(successes(env)).toEqual([]);
    expectNothingPrivate(JSON.stringify([assertions(env), ...['managed_entitlements', 'managed_key_deliveries', 'managed_operations']
      .map((table) => env.__db.prepare(`SELECT * FROM ${table}`).all())]));

    const acknowledged = await acknowledge(env, offer, { 'cf-connecting-ip': '203.0.113.44', 'cf-ipcountry': 'JP' });
    const network = await resolveRequestNetworkIdentity('203.0.113.44', testNetworkIdentitySecrets(env), new Date());

    expect(await acknowledged.json()).toEqual({ ok: true, status: 'acknowledged' });
    expect(entitlement(env)).toEqual({ ...pending, status: 'active', delivered_at: NOW });
    expect(successes(env)).toEqual([{
      issue_source: 'qq', installation_id: null, subject_ref: SUBJECT_REF, managed_credential_ref: KEY_HASH,
      ip_digest: network?.digest, country: 'JP', observed_at: NOW,
    }]);
  });

  it.each([
    ['no installation_id', { installation_id: undefined }, 'invalid_operation_binding'],
    ['no operation_id', { operation_id: undefined }, 'invalid_operation_binding'],
    ['no resume_token', { resume_token: undefined }, 'invalid_operation_binding'],
    ['no delivery acknowledgement', { delivery_ack_supported: undefined }, 'invalid_operation_binding'],
    ['a foreign operation_id', { operation_id: 'operation-1' }, 'invalid_operation_id'],
  ])('refuses to issue with %s', async (_case, body, subcode) => {
    const env = createTestBrokerEnv();
    const provider = openRouter();

    const response = await assertQq(env, body);

    expect(response.status).toBe(400);
    expect(await response.json()).toMatchObject({ error: { code: 'invalid_request', class: 'terminal', subcode } });
    expect(entitlement(env)).toBeUndefined();
    expect(provider.calls).toEqual([]);
  });

  it('delivers the key without an OpenRouter user id when its secret is missing', async () => {
    const env = createTestBrokerEnv();
    Object.assign(env, { OPENROUTER_MANAGED_USER_HMAC_SECRET: undefined });
    openRouter();

    const response = await assertQq(env);

    expect(response.status).toBe(200);
    const offer = await response.json();
    expect(offer).toMatchObject({ status: 'delivery_pending', openrouter_api_key: RAW_KEY });
    expect(offer).not.toHaveProperty('openrouter_user_id');
  });

  it('accepts an acknowledgement until the fifteenth minute, and not a moment later', async () => {
    const until = Date.parse(NOW) + 15 * 60_000;
    for (const [at, status] of [[until, 200], [until + 1, 410]] as const) {
      vi.setSystemTime(new Date(NOW));
      const env = createTestBrokerEnv();
      openRouter();
      const offer = await (await assertQq(env)).json() as Record<string, string>;
      vi.setSystemTime(new Date(at));

      expect((await acknowledge(env, offer)).status).toBe(status);

      expect(entitlement(env)?.status).toBe(status === 200 ? 'active' : 'delivery_pending');
    }
  });

  it.each([
    ['too early', 7_999, 1, false],
    ['after eight seconds', 8_000, 1, true],
    ['on the fifth attempt', 8_000, 5, false],
  ])('takes back an unacknowledged key on resume: %s', async (_name, elapsed, attempts, reclaimed) => {
    const env = createTestBrokerEnv();
    const provider = openRouter();
    const binding = { operation_id: buildManagedOperationId(), resume_token: buildManagedOperationResumeToken() };
    expect((await assertQq(env, binding)).status).toBe(200);
    env.__db.prepare('UPDATE managed_operations SET attempt_count = ?').run(attempts);
    vi.setSystemTime(new Date(Date.parse(NOW) + elapsed));

    const answer = await (await resume(env, binding)).json();

    expect(answer).toMatchObject({ state: reclaimed ? 'RETRY_READY' : 'DELIVERY_PENDING' });
    expect([...provider.keys]).toEqual(reclaimed ? [] : [KEY_HASH]);
    expect(entitlement(env)?.status).toBe(reclaimed ? undefined : 'delivery_pending');
  });

  it('replaces a key whose reply was lost and keeps the replacement once it is acknowledged', async () => {
    const env = createTestBrokerEnv();
    const provider = openRouter();
    const binding = { operation_id: buildManagedOperationId(), resume_token: buildManagedOperationResumeToken() };
    const lost = await (await assertQq(env, binding)).json() as Record<string, string>;
    vi.setSystemTime(new Date(Date.parse(NOW) + 8_000));

    expect(await (await resume(env, binding)).json()).toMatchObject({ state: 'RETRY_READY', client_action: 'retry_authorized' });
    expect((await acknowledge(env, lost)).status).toBe(410);
    const replacement = await (await resume(env, binding)).json() as Record<string, string>;
    expect(replacement).toMatchObject({ openrouter_api_key: `${RAW_KEY}-2`, managed_credential_ref: `${KEY_HASH}_2` });
    expect((await acknowledge(env, replacement)).status).toBe(200);
    vi.setSystemTime(new Date(Date.parse(NOW) + 60_000));

    expect(await (await resume(env, binding)).json()).toMatchObject({ state: 'ACTIVE' });
    expect([...provider.keys]).toEqual([`${KEY_HASH}_2`]);
    expect(entitlement(env)).toMatchObject({ status: 'active', managed_credential_ref: `${KEY_HASH}_2` });
    expect(successes(env)).toEqual([expect.objectContaining({ managed_credential_ref: `${KEY_HASH}_2` })]);
    expect(env.__db.prepare(`SELECT 1 FROM broker_abuse_runtime_audit WHERE event_kind = 'managed_issue_timing'`).all()).toEqual([]);
  });

  it('acknowledges the key and logs no private values when delivery monitoring fails', async () => {
    const env = createTestBrokerEnv({
      beforeFirst: ({ sql }) => {
        if (/SELECT COUNT\(\*\) AS count\s+FROM broker_issue_success_events/.test(sql)) {
          throw new Error(`monitoring failed ${PRIVATE.join(' ')}`);
        }
      },
    });
    openRouter();
    const offer = await (await assertQq(env)).json() as Record<string, string>;

    const response = await acknowledge(env, offer);

    expect(await response.json()).toEqual({ ok: true, status: 'acknowledged' });
    expect(logs).toContainEqual(['qq_issue_success_monitoring_failed', expect.objectContaining({
      subject_ref: SUBJECT_REF, managed_credential_ref: KEY_HASH, stage: 'evaluate_or_deliver', error_name: 'Error',
    })]);
    expectNothingPrivate(JSON.stringify(logs));
  });

  it.each([
    ['active', { status: 'active', delivered_at: NOW }],
    ['waiting for cleanup', { status: 'cleanup_required' }],
    ['revoked', { status: 'active', revoked: 1 }],
  ] as const)('refuses a person whose entitlement is %s', async (_case, held) => {
    const env = createTestBrokerEnv();
    seed(env, { issued_at: NOW, managed_credential_ref: KEY_HASH, ...held });
    const provider = openRouter();

    const response = await assertQq(env);

    expect(response.status).toBe(409);
    expect(await response.json()).toEqual(LIFETIME_USED);
    expect(entitlement(env)).toMatchObject(held);
    expect(provider.calls).toEqual([]);
  });

  it('asks to retry while a recent reservation may still be issuing', async () => {
    const env = createTestBrokerEnv();
    seed(env, { reserved_at: '2026-06-05T11:55:00.000Z' });
    const provider = openRouter();
    const operationId = buildManagedOperationId();

    const response = await assertQq(env, { operation_id: operationId });

    expect(response.status).toBe(409);
    expect(await response.json()).toEqual(normalizedErrorEnvelope({
      code: 'trial_not_eligible', class: 'retryable', subcode: 'qq_already_issuing', retryAfterMs: 600_000,
      message: 'QQ managed issuance is already in progress',
    }));
    expect(provider.calls).toEqual([]);
    expect(await getManagedOperation(env.BROKER_DB, operationId)).toMatchObject({
      state: 'RETRY_READY', client_action: 'retry_authorized', attempt_count: 0,
    });
    expect(await listManagedOperationAttempts(env.BROKER_DB, operationId)).toEqual([]);
  });

  it('reuses a stale reservation that never asked for a key', async () => {
    const env = createTestBrokerEnv();
    seed(env, { reserved_at: STALE });
    openRouter();

    expect(await (await assertQq(env)).json()).toMatchObject({ status: 'delivery_pending', openrouter_api_key: RAW_KEY });
    expect(entitlement(env)).toMatchObject({ status: 'delivery_pending', reserved_at: NOW });
  });

  it.each([
    ['holds a key', { managed_credential_ref: KEY_HASH }, 'cleanup_required', ['the owner was marked cleanup_required']],
    ['may have created a key', {}, 'issuing', []],
  ] as const)('keeps a stale reservation that %s', async (_case, held, status, alerts) => {
    const env = createTestBrokerEnv();
    seed(env, { reserved_at: STALE, creation_started_at: STALE, ...held });
    const provider = openRouter();
    const operationId = buildManagedOperationId();

    const response = await assertQq(env, { operation_id: operationId });

    expect(response.status).toBe(409);
    expect(await response.json()).toEqual(LIFETIME_USED);
    expect(entitlement(env)).toMatchObject({ status, managed_credential_ref: null, ...held });
    expect(provider.calls).toEqual([]);
    expect(provider.alerts).toEqual(alerts.map((text) => expect.stringContaining(text)));
    expect(await getManagedOperation(env.BROKER_DB, operationId)).toMatchObject({
      state: 'FAILED', client_action: 'action_required', failure_reason: 'terminal_provider_failure',
    });
  });

  it('alerts when a stale key cannot be marked for cleanup', async () => {
    const env = createTestBrokerEnv({
      beforeRun: ({ sql }) => {
        if (/UPDATE managed_entitlements\s+SET status = 'cleanup_required'/u.test(sql)) {
          throw new Error(`mark failed ${PRIVATE.join(' ')}`);
        }
      },
    });
    seed(env, { reserved_at: STALE, managed_credential_ref: KEY_HASH });
    const provider = openRouter();

    const response = await assertQq(env);

    expect(response.status).toBe(409);
    expect(await response.json()).toEqual(LIFETIME_USED);
    expect(provider.alerts).toEqual([expect.stringContaining('cleanup_required state could not be confirmed')]);
    expect(provider.alerts[0]).toContain(KEY_HASH);
    expectNothingPrivate(JSON.stringify([provider.alerts, logs]));
    expect(entitlement(env)).toMatchObject({ status: 'issuing', managed_credential_ref: KEY_HASH });
  });

  it('suspends issuance while the brake is active', async () => {
    const env = createTestBrokerEnv();
    updateAbuseRuntimeState(env, (state) => {
      state.brake = { ...state.brake, active: true, reason: 'manual', changedAt: NOW, changedBy: 'operator' };
    });
    const provider = openRouter();

    const response = await assertQq(env);

    expect(response.status).toBe(503);
    expect(await response.json()).toEqual(normalizedErrorEnvelope({
      code: 'issuance_suspended', class: 'retryable', subcode: 'manual',
      message: 'new entitlement issuance is temporarily suspended',
    }));
    expect(entitlement(env)).toBeUndefined();
    expect(provider.calls).toEqual([]);
  });

  it('counts pending, later acknowledged and revoked keys toward the daily cap', async () => {
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => { controls.newActiveEntitlementsPerDay.maxCount = 3; });
    const issued = { reserved_at: '2026-06-05T10:00:00.000Z', issued_at: '2026-06-05T10:00:00.000Z' };
    for (const [name, held] of Object.entries<Partial<Entitlement>>({
      pending: { status: 'delivery_pending' },
      later: { status: 'active', delivered_at: '2026-06-06T00:01:00.000Z' },
      revoked: { status: 'active', revoked: 1, delivered_at: issued.issued_at },
    })) seed(env, { ...issued, managed_credential_ref: `hash_${name}`, ...held }, `ph-qq-subject-v1_${name}`);
    const provider = openRouter();

    const response = await assertQq(env);

    expect(response.status).toBe(503);
    expect(await response.json()).toEqual(normalizedErrorEnvelope({
      code: 'issuance_suspended', class: 'retryable', subcode: 'global_cap_reached', retryAfterMs: 43_200_000,
      message: 'Daily managed issuance cap reached',
    }));
    expect(entitlement(env)).toBeUndefined();
    expect(provider.calls).toEqual([]);
  });

  it.each(['lost', 'unavailable'] as const)('alerts and keeps the reservation when the reply to key creation is %s', async (creation) => {
    const env = createTestBrokerEnv();
    const provider = openRouter({ creation });

    const response = await assertQq(env);

    expect(response.status).toBe(500);
    expect(await response.json()).toEqual(INTERNAL_ERROR);
    expect(provider.calls.filter(([method]) => method === 'POST')).toHaveLength(1);
    expect(entitlement(env)).toMatchObject({ status: 'issuing', managed_credential_ref: null, creation_started_at: NOW });
    expect(provider.alerts).toEqual([expect.stringContaining('cleanup_required state could not be confirmed')]);
    expectNothingPrivate(JSON.stringify([provider.alerts, logs]));
  });

  it('lets the person sign in again when the reply that creation started is lost', async () => {
    const env = createTestBrokerEnv();
    const batch = env.BROKER_DB.batch.bind(env.BROKER_DB);
    const lost = vi.spyOn(env.BROKER_DB, 'batch').mockImplementation(async (statements) => {
      const results = await batch(statements);
      if (entitlement(env)?.creation_started_at) {
        lost.mockRestore();
        throw new Error('the reply was lost');
      }
      return results as never;
    });
    const provider = openRouter();

    expect((await assertQq(env)).status).toBe(500);

    expect(provider.calls).toEqual([]);
    expect(entitlement(env)).toBeUndefined();
    expect(await (await assertQq(env)).json()).toMatchObject({ status: 'delivery_pending', openrouter_api_key: RAW_KEY });
  });

  it('lets the person sign in again when cleanup settles a resumed attempt before a key is requested', async () => {
    let armed = false;
    const env = createTestBrokerEnv({
      beforeRun: ({ sql }) => {
        if (armed && /UPDATE managed_entitlements\s+SET creation_started_at = \?/u.test(sql)) {
          armed = false;
          env.__db.exec(`UPDATE managed_operations SET state = 'RETRY_READY', client_action = 'retry_authorized';
            UPDATE managed_operation_attempts SET outcome = 'cleaned'`);
        }
      },
    });
    const binding = { operation_id: buildManagedOperationId(), resume_token: buildManagedOperationResumeToken() };
    openRouter({ guardrail: 'unavailable' });
    await assertQq(env, binding);
    const provider = openRouter();
    armed = true;

    const resumed = await resume(env, binding);

    expect(await resumed.json()).toMatchObject({ ok: true, state: 'RETRY_READY' });
    expect(armed).toBe(false);
    expect(provider.calls).toEqual([]);
    expect(provider.alerts).toEqual([]);
    expect(entitlement(env)).toBeUndefined();
    expect(await (await assertQq(env)).json()).toMatchObject({ status: 'delivery_pending', openrouter_api_key: RAW_KEY });
  });

  it.each([
    ['OpenRouter refuses the key', { creation: 'refused' }, null, undefined],
    ['neither the guardrail nor the cleanup works', { guardrail: 'unavailable', cleanup: 'unavailable' }, null, 'issuing'],
    ['the key cannot be stored', {}, /UPDATE managed_entitlements\s+SET managed_credential_ref = \?/u, undefined],
    ['the delivery cannot be stored', {}, /INSERT INTO managed_key_deliveries/u, undefined],
    ['neither the delivery is stored nor the cleanup works', { cleanup: 'unavailable' }, /INSERT INTO managed_key_deliveries/u, 'delivery_pending'],
  ] as const)('reveals nothing private when %s', async (_case, answers, brokenSql, left) => {
    let broken = 0;
    const env = createTestBrokerEnv({
      beforeRun: ({ sql }) => {
        if (brokenSql?.test(sql)) {
          broken += 1;
          throw new Error(`write failed ${PRIVATE.join(' ')}`);
        }
      },
    });
    const provider = openRouter(answers);

    const response = await assertQq(env);

    expect(response.status).toBe(500);
    expect(await response.json()).toEqual(INTERNAL_ERROR);
    expect(broken).toBe(brokenSql ? 1 : 0);
    expect(entitlement(env)?.status).toBe(left);
    expect(provider.keys.size).toBe(left ? 1 : 0);
    expectNothingPrivate(JSON.stringify([provider.alerts, logs]));
  });

  it('rejects a credential that does not sign the identity', async () => {
    const env = createTestBrokerEnv();
    const credential = '0'.repeat(64);

    const response = await assertQq(env, { credential });

    expect(response.status).toBe(401);
    expect(await response.json()).toEqual(normalizedErrorEnvelope({
      code: 'invalid_request', class: 'security_fail', subcode: 'qq_credential_invalid',
      message: 'QQ assertion credential is invalid',
    }));
    expect(assertions(env)).toEqual([]);
    expect(entitlement(env)).toBeUndefined();
  });

  it.each([
    ['a malformed credential', { credential: 'A'.repeat(64) }, 'credential must be exactly 64 lowercase hexadecimal characters'],
    [
      'an oversized identity',
      { qq_identity: 'q'.repeat(2049), credential: hmac(QQ_AUTH_HMAC_PSK, 'q'.repeat(2049)).digest('hex') },
      'qq_identity must be between 1 and 2048 characters',
    ],
    ['text after asserted_at', { asserted_at: `${NOW}\nsmuggled` }, 'asserted_at must be a valid ISO-8601 timestamp'],
  ])('rejects %s', async (_case, body, message) => {
    const env = createTestBrokerEnv();

    const response = await assertQq(env, body);

    expect(response.status).toBe(400);
    expect(await response.json()).toEqual(normalizedErrorEnvelope({ code: 'invalid_request', class: 'terminal', message }));
    expect(assertions(env)).toEqual([]);
  });

  it('counts malformed JSON toward the rate limit', async () => {
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => { controls.qqAuthAssertIp.maxRequests = 1; });
    const headers = { 'cf-connecting-ip': '203.0.113.78' };

    const malformed = await post(env, ASSERT_PATH, `{"qq_identity":"${IDENTITY}","credential":`, headers);

    expect(malformed.status).toBe(400);
    expect(await malformed.json()).toEqual(normalizedErrorEnvelope({
      code: 'invalid_request', class: 'terminal', message: 'request body must be valid JSON',
    }));

    const limited = await assertQq(env, {}, headers);

    expect(limited.status).toBe(429);
    expect(await limited.json()).toEqual(normalizedErrorEnvelope({
      code: 'rate_limited', class: 'retryable', subcode: 'ip_rate_limited', retryAfterMs: 900_000,
      message: `request rate limit exceeded for POST ${ASSERT_PATH}`,
    }));
    expect(assertions(env)).toEqual([]);
  });

  it.each([undefined, '   '])('fails closed when QQ_AUTH_HMAC_PSK is %j', async (secret) => {
    const env = createTestBrokerEnv();
    Object.assign(env, { QQ_AUTH_HMAC_PSK: secret });

    const response = await assertQq(env, { credential: hmac(secret ?? '', IDENTITY).digest('hex') });

    expect(response.status).toBe(500);
    expect(await response.json()).toEqual(INTERNAL_ERROR);
    expect(assertions(env)).toEqual([]);
  });
});

function expectNothingPrivate(text: string): void {
  for (const value of PRIVATE) expect(text).not.toContain(value);
}

function post(env: TestBrokerEnv, path: string, body: string, headers: Record<string, string> = {}) {
  return app.request(`http://broker.test${path}`, {
    method: 'POST', headers: { 'content-type': 'application/json', ...headers }, body,
  }, env);
}

function assertQq(env: TestBrokerEnv, body: Record<string, unknown> = {}, headers?: Record<string, string>) {
  return post(env, ASSERT_PATH, JSON.stringify({
    qq_identity: IDENTITY,
    credential: CREDENTIAL,
    asserted_at: NOW,
    delivery_ack_supported: true,
    installation_id: 'install-qq',
    operation_id: buildManagedOperationId(),
    resume_token: buildManagedOperationResumeToken(),
    ...body,
  }), headers);
}

function resume(env: TestBrokerEnv, binding: { operation_id: string; resume_token: string }) {
  return post(env, RESUME_PATH, JSON.stringify({ ...binding, installation_id: 'install-qq' }));
}

function acknowledge(env: TestBrokerEnv, offer: Record<string, string>, headers?: Record<string, string>) {
  return post(env, ACK_PATH, JSON.stringify({
    delivery_id: offer.delivery_id,
    managed_credential_ref: offer.managed_credential_ref,
    delivery_ack_token: offer.delivery_ack_token,
  }), headers);
}

function seed(env: TestBrokerEnv, input: Partial<Entitlement>, subjectRef = SUBJECT_REF): void {
  const reservedAt = input.reserved_at ?? NOW;
  env.__db.prepare(
    `INSERT INTO managed_entitlements (
        source, subject_ref, status, revoked, issue_ref, managed_credential_ref, budget_usd, reserved_at,
        creation_started_at, issued_at, expires_at, delivered_at, created_at, updated_at
      ) VALUES ('qq', ?, ?, ?, ?, ?, 0.07, ?, ?, ?, ?, ?, ?, ?)`,
  ).run(
    subjectRef, input.status ?? 'issuing', input.revoked ?? 0, `issue-${subjectRef}`, input.managed_credential_ref ?? null,
    reservedAt, input.creation_started_at ?? null, input.issued_at ?? null, input.issued_at ? EXPIRES_AT : null,
    input.delivered_at ?? null, reservedAt, reservedAt,
  );
}

function entitlement(env: TestBrokerEnv): Entitlement | undefined {
  return env.__db.prepare(
    `SELECT status, revoked, managed_credential_ref, budget_usd, reserved_at, creation_started_at, issued_at, expires_at,
            delivered_at
       FROM managed_entitlements WHERE source = 'qq' AND subject_ref = ?`,
  ).get(SUBJECT_REF) as unknown as Entitlement | undefined;
}

function assertions(env: TestBrokerEnv) {
  return env.__db.prepare(
    'SELECT qq_subject_ref, credential_hash, asserted_at, received_at, status FROM qq_auth_assertions',
  ).all();
}

function successes(env: TestBrokerEnv) {
  return env.__db.prepare(
    `SELECT issue_source, installation_id, subject_ref, managed_credential_ref, ip_digest, country, observed_at
       FROM broker_issue_success_events`,
  ).all();
}

function openRouter(answers: {
  creation?: 'refused' | 'unavailable' | 'lost';
  guardrail?: 'unavailable';
  cleanup?: 'unavailable';
} = {}) {
  const calls: Array<[string, string, unknown]> = [];
  const alerts: string[] = [];
  const keys = new Set<string>();
  let made = 0;
  const message = `upstream repeats ${PRIVATE.join(' ')}`;
  const failure = (status: number) => Response.json({ error: { message } }, { status });
  vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? 'GET';
    if (url === 'https://discord.test/immediate-alert') {
      alerts.push(String(init?.body));
      return new Response(null, { status: 204 });
    }
    calls.push([method, url, init?.body ? JSON.parse(String(init.body)) : null]);
    if (url === KEYS_URL && method === 'POST') {
      if (answers.creation === 'lost') throw new TypeError(message);
      if (answers.creation) return failure(answers.creation === 'refused' ? 400 : 503);
      made += 1;
      const hash = made === 1 ? KEY_HASH : `${KEY_HASH}_${made}`;
      keys.add(hash);
      return Response.json({ key: made === 1 ? RAW_KEY : `${RAW_KEY}-${made}`, data: { hash } }, { status: 201 });
    }
    if (url === GUARDRAIL_URL) return answers.guardrail ? failure(503) : Response.json({ assigned_count: 1 });
    if (answers.cleanup) return failure(503);
    if (url.startsWith(`${KEYS_URL}?`)) return Response.json({ data: [] });
    const hash = url.slice(KEYS_URL.length + 1);
    if (!hash.startsWith(KEY_HASH)) throw new Error(`Nothing answers ${method} ${url}`);
    if (!keys.has(hash)) return failure(404);
    if (method === 'DELETE') return Response.json({ deleted: keys.delete(hash) });
    return Response.json({ data: { hash, disabled: true } });
  });
  return { calls, alerts, keys };
}
