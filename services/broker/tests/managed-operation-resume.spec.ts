import { afterEach, describe, expect, it, vi } from 'vitest';
import { buildManagedOperationId, buildManagedOperationResumeToken } from './test-support/managed-operation';

import app from '../src/index';
import {
  createManagedOperation,
  getManagedOperation,
  hashManagedOperationResumeToken,
  recordAttemptCredential,
  saveOperationIssuanceContext,
  startManagedOperationAttempt,
  transitionManagedOperation,
} from '../src/managed-operation';
import {
  createManagedKeyDelivery,
  markManagedKeyDeliveryAcknowledged,
} from '../src/managed-key-delivery';
import {
  createDeviceKeyPair,
  signCanonicalDiscordIssueRequest,
  type DeviceKeyPair,
} from './test-support/installation-proof';
import { postDiscordIssue, postDiscordStart } from './test-support/trial-api';
import {
  createTestBrokerEnv,
  insertEntitlement,
  type TestBrokerEnv,
} from './test-support/sqlite-d1';
import { insertSubjectHook, updateAbuseRuntimeState } from './test-support/abuse-controls';
import { normalizedErrorEnvelope } from './test-support/errors';
import { saveOperationIssuanceContext as saveIssuanceContext } from '../src/managed-operation';

const NOW_ISO = '2026-04-30T06:00:00.000Z';
const SIGNED_AT_ISO = '2026-04-30T06:00:30.000Z';
const REGISTERED_REDIRECT_URI = 'http://127.0.0.1:62187/discord/callback';
const APP_VERSION = '1.2.3';
const MODEL = 'google/gemma-4-26b-a4b-it';
const DISCORD_TOKEN_URL = 'https://discord.com/api/oauth2/token';
const DISCORD_USER_URL = 'https://discord.com/api/users/@me';
const OPENROUTER_KEYS_URL = 'https://openrouter.ai/api/v1/keys';
const OPENROUTER_GUARDRAIL_URL =
  'https://openrouter.ai/api/v1/guardrails/test-managed-guardrail-id/assignments/keys';
const IMMEDIATE_ALERT_URL = 'https://discord.test/immediate-alert';
const QQ_AUTH_ASSERT_URL = 'http://broker.test/v1/auth/qq/assert';
const RESUME_URL = 'http://broker.test/v1/providers/openrouter/managed-operation/resume';
const STATUS_URL = 'http://broker.test/v1/providers/openrouter/managed-operation/status';
const ACK_URL = 'http://broker.test/v1/providers/openrouter/managed-key-delivery/ack';

interface ProviderKeyRecord {
  hash: string;
  limit: number;
}

function jsonResponse(body: unknown, status = 200): Response {
  return Response.json(body, { status });
}

function mockProviderPlane(options: {
  createMode?: 'success' | 'throw-once' | 'fail-400-once';
} = {}) {
  const keys = new Map<string, ProviderKeyRecord>();
  const calls: string[] = [];
  let createCalls = 0;
  let threwOnce = false;
  const fetchMock = vi.fn(async (input: string | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? 'GET';
    calls.push(`${method} ${url}`);
    if (url === OPENROUTER_KEYS_URL && method === 'POST') {
      createCalls += 1;
      if (options.createMode === 'fail-400-once' && createCalls === 1) {
        return jsonResponse({ error: { message: 'bad request' } }, 400);
      }
      const body = JSON.parse(String(init?.body ?? '{}')) as {
        name?: unknown;
        limit?: unknown;
      };
      const name = typeof body.name === 'string' ? body.name : `unnamed-${createCalls}`;
      const limit = typeof body.limit === 'number' ? body.limit : 0.07;
      const hash = `hash_provider_key_${createCalls}`;
      keys.set(name, { hash, limit });
      if (options.createMode === 'throw-once' && !threwOnce) {
        threwOnce = true;
        throw new TypeError('OpenRouter create response was interrupted');
      }
      return jsonResponse({ key: `sk-or-resume-test-${createCalls}`, data: { hash, limit } }, 201);
    }
    if (url.startsWith(`${OPENROUTER_KEYS_URL}?limit=`) && method === 'GET') {
      const entries = [...keys.entries()].map(([name, record]) => ({
        name,
        hash: record.hash,
        limit: record.limit,
      }));
      return jsonResponse({ data: entries });
    }
    const keyMatch = url.match(/\/keys\/([^/?]+)$/u);
    if (keyMatch && method === 'GET') {
      const hash = keyMatch[1] ?? '';
      const found = [...keys.values()].find((record) => record.hash === hash);
      return found ? jsonResponse({ data: found }) : jsonResponse({ error: { message: 'not found' } }, 404);
    }
    if (keyMatch && method === 'PATCH') {
      const hash = keyMatch[1] ?? '';
      const found = [...keys.entries()].find(([, record]) => record.hash === hash);
      if (!found) {
        return jsonResponse({ error: { message: 'not found' } }, 404);
      }
      return jsonResponse({ data: { hash, disabled: true } });
    }
    if (keyMatch && method === 'DELETE') {
      const hash = keyMatch[1] ?? '';
      const found = [...keys.entries()].find(([, record]) => record.hash === hash);
      if (!found) {
        return jsonResponse({ error: { message: 'not found' } }, 404);
      }
      keys.delete(found[0]);
      return new Response(null, { status: 204 });
    }
    if (url === OPENROUTER_GUARDRAIL_URL && method === 'POST') {
      return jsonResponse({ assigned_count: 1 });
    }
    if (url === IMMEDIATE_ALERT_URL && method === 'POST') {
      return new Response(null, { status: 204 });
    }
    throw new Error(`unexpected provider request: ${method} ${url}`);
  });
  return { keys, calls, fetchMock, get createCalls() { return createCalls; } };
}

function mockDiscordPlane(user: Record<string, unknown>) {
  const calls: string[] = [];
  const fetchMock = vi.fn(async (input: string | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? 'GET';
    calls.push(`${method} ${url}`);
    if (url === DISCORD_TOKEN_URL && method === 'POST') {
      return jsonResponse({ access_token: 'discord-access-token', token_type: 'Bearer' });
    }
    if (url === DISCORD_USER_URL && method === 'GET') {
      return jsonResponse(user);
    }
    throw new Error(`unexpected discord request: ${method} ${url}`);
  });
  return { calls, fetchMock };
}

function stubFetch(handlers: Array<(input: string | URL, init?: RequestInit) => Promise<Response> | Response | null>) {
  const fetchMock = vi.fn(async (input: string | URL, init?: RequestInit) => {
    for (const handler of handlers) {
      const result = await handler(input, init);
      if (result) {
        return result;
      }
    }
    throw new Error(`unexpected request: ${String(init?.method ?? 'GET')} ${String(input)}`);
  });
  vi.stubGlobal('fetch', fetchMock as typeof fetch);
  return fetchMock;
}

function discordSnowflakeForAgeDays(days: number): string {
  const createdAtMs = Date.parse(NOW_ISO) - days * 24 * 60 * 60 * 1000;
  const discordEpochMs = 1420070400000;
  const snowflake = (BigInt(createdAtMs - discordEpochMs) << 22n).toString();
  return snowflake;
}

interface StartedSession {
  env: TestBrokerEnv;
  keyPair: DeviceKeyPair;
  installationId: string;
  state: string;
  issueNonce: string;
  redirectUri: string;
  appVersion: string;
  fingerprintSaltVersion: number;
}

async function startDiscordSession(installationId: string, env: TestBrokerEnv): Promise<StartedSession> {
  const keyPair = await createDeviceKeyPair();
  const response = await postDiscordStart(env, {
    installation_id: installationId,
    device_public_key: keyPair.devicePublicKey,
    redirect_uri: REGISTERED_REDIRECT_URI,
    app_version: APP_VERSION,
  });
  if (response.status !== 200) {
    throw new Error(`Discord start failed with status ${response.status}`);
  }
  const payload = (await response.json()) as {
    authorization_url: string;
    issue_nonce: string;
    redirect_uri: string;
    fingerprint_salt_version: number;
  };
  const state = new URL(payload.authorization_url).searchParams.get('state');
  if (!state) {
    throw new Error('Discord authorization URL did not include state');
  }
  return {
    env,
    keyPair,
    installationId,
    state,
    issueNonce: payload.issue_nonce,
    redirectUri: payload.redirect_uri,
    appVersion: APP_VERSION,
    fingerprintSaltVersion: payload.fingerprint_salt_version,
  };
}

async function postResume(
  env: TestBrokerEnv,
  body: Record<string, unknown>,
): Promise<Response> {
  return app.request(
    RESUME_URL,
    {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    },
    env,
  );
}

async function postStatus(
  env: TestBrokerEnv,
  body: Record<string, unknown>,
): Promise<Response> {
  return app.request(
    STATUS_URL,
    {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
    },
    env,
  );
}

function readOperation(env: TestBrokerEnv, operationId: string): Record<string, unknown> {
  const row = env.__db
    .prepare('SELECT * FROM managed_operations WHERE operation_id = ?')
    .get(operationId) as Record<string, unknown>;
  if (!row) {
    throw new Error('operation row missing');
  }
  return row;
}

function readAttempts(env: TestBrokerEnv, operationId: string): Array<Record<string, unknown>> {
  return env.__db
    .prepare('SELECT * FROM managed_operation_attempts WHERE operation_id = ? ORDER BY attempt_index ASC')
    .all(operationId) as Array<Record<string, unknown>>;
}

function readDeliveries(env: TestBrokerEnv, operationId: string): Array<Record<string, unknown>> {
  return env.__db
    .prepare('SELECT * FROM managed_key_deliveries WHERE operation_id = ? ORDER BY delivery_id ASC')
    .all(operationId) as Array<Record<string, unknown>>;
}

async function seedDiscordRetryOperation(
  env: TestBrokerEnv,
  options: {
    installationId: string;
    subjectRef: string;
    hardwareHash: string;
    entitlementStatus?: 'pending_release' | 'active';
  },
): Promise<{ operationId: string; resumeToken: string; devicePublicKey: string }> {
  const devicePublicKey = `device-${options.installationId}`;
  const entitlementStatus = options.entitlementStatus ?? 'pending_release';
  env.__db
    .prepare(
      `INSERT INTO installations (
        installation_id, device_public_key, hardware_hash, hardware_hash_salt_version,
        app_version, created_at, last_seen_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?)`,
    )
    .run(
      options.installationId,
      devicePublicKey,
      options.hardwareHash,
      1,
      APP_VERSION,
      NOW_ISO,
      NOW_ISO,
    );
  env.__db
    .prepare(
      `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
       VALUES (?, ?, 'issuing', ?, ?)`,
    )
    .run(options.subjectRef, options.installationId, NOW_ISO, NOW_ISO);
  insertEntitlement(env, {
    installation_id: options.installationId,
    status: entitlementStatus,
    budget_usd: 0.07,
    managed_credential_ref:
      entitlementStatus === 'active' ? 'hash-resume-lifetime-existing' : null,
    issued_at: entitlementStatus === 'active' ? NOW_ISO : null,
    expires_at: entitlementStatus === 'active' ? '2026-07-30T06:00:00.000Z' : null,
    verified_hardware_hash: options.hardwareHash,
    verified_hardware_hash_salt_version: 1,
    discord_user_ref: options.subjectRef,
    discord_issue_status: entitlementStatus === 'active' ? 'active' : 'issuing',
    discord_issue_reserved_at: NOW_ISO,
    discord_issue_delivered_at: entitlementStatus === 'active' ? NOW_ISO : null,
  });
  const operationId = buildManagedOperationId();
  const resumeToken = buildManagedOperationResumeToken();
  env.__db
    .prepare(
      `INSERT INTO managed_operations (
        operation_id, issue_source, subject_ref, installation_id, device_public_key,
        state, attempt_count, current_attempt_index, resume_token_hash, auth_expires_at,
        failure_reason, client_action,
        hardware_hash, hardware_hash_salt_version, app_version,
        created_at, updated_at, last_reconciled_at, cleanup_attempts
      ) VALUES (?, 'discord', ?, ?, ?, 'RETRY_READY', 0, 0, ?, ?, NULL, 'retry_authorized',
        ?, 1, ?, ?, ?, NULL, 0)`,
    )
    .run(
      operationId,
      options.subjectRef,
      options.installationId,
      devicePublicKey,
      await hashManagedOperationResumeToken(resumeToken),
      new Date(Date.parse(NOW_ISO) + 60 * 60_000).toISOString(),
      options.hardwareHash,
      APP_VERSION,
      NOW_ISO,
      NOW_ISO,
    );
  return { operationId, resumeToken, devicePublicKey };
}

describe('managed operation resume issuance', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('restarts a timed-out Discord issue via resume without repeating OAuth', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const started = await startDiscordSession('install-discord-resume-restart', env);
    const discordUserId = discordSnowflakeForAgeDays(31);
    const provider = mockProviderPlane({ createMode: 'throw-once' });
    const discord = mockDiscordPlane({ id: discordUserId, verified: true });
    stubFetch([
      (input, init) => {
        const url = String(input);
        return url.startsWith('https://discord.com/') ? discord.fetchMock(input, init) : null;
      },
      (input, init) => provider.fetchMock(input, init),
    ]);

    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    const signed = await signCanonicalDiscordIssueRequest(started.keyPair.privateKey, {
      installation_id: started.installationId,
      device_public_key: started.keyPair.devicePublicKey,
      state: started.state,
      code: 'discord-oauth-code-resume-restart',
      redirect_uri: started.redirectUri,
      hardware_hash: 'hardware-hash-resume-restart',
      hardware_hash_salt_version: started.fingerprintSaltVersion,
      app_version: started.appVersion,
      reason: 'llm_start',
      budget_usd: 0.07,
      model: MODEL,
      issue_nonce: started.issueNonce,
      signed_at: SIGNED_AT_ISO,
    });
    const issueResponse = await postDiscordIssue(env, {
      ...signed,
      delivery_ack_supported: true,
      operation_id: operationId,
      resume_token: resumeToken,
    });
    expect(issueResponse.status).toBe(500);

    const attemptsAfterFailure = readAttempts(env, operationId);
    expect(attemptsAfterFailure).toHaveLength(1);
    expect(attemptsAfterFailure[0]).toMatchObject({ attempt_index: 1, outcome: 'cleaned', create_in_flight: 0, managed_credential_ref: 'hash_provider_key_1' });
    expect(provider.keys.size).toBe(0);
    expect(provider.calls).toContain(`DELETE ${OPENROUTER_KEYS_URL}/hash_provider_key_1`);

    const statusResponse = await postStatus(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: started.installationId,
    });
    expect(statusResponse.status).toBe(200);
    await expect(statusResponse.json()).resolves.toMatchObject({
      ok: true,
      state: 'RETRY_READY',
      client_action: 'retry_authorized',
    });

    const discordCallsBeforeResume = discord.calls.length;
    const resumeResponse = await postResume(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: started.installationId,
    });
    expect(resumeResponse.status).toBe(200);
    const resumePayload = (await resumeResponse.json()) as Record<string, unknown>;
    expect(resumePayload).toMatchObject({
      delivery_ack_required: true,
      delivery_id: expect.any(String),
      delivery_ack_token: expect.any(String),
      managed_credential_ref: expect.any(String),
    });
    expect(typeof resumePayload.openrouter_api_key).toBe('string');
    expect(discord.calls.length).toBe(discordCallsBeforeResume);

    const attempts = readAttempts(env, operationId);
    expect(attempts).toHaveLength(2);
    expect(attempts[1]).toMatchObject({ attempt_index: 2, outcome: 'created' });
    expect(readOperation(env, operationId)).toMatchObject({ state: 'DELIVERY_PENDING' });
    const creates = provider.calls.filter((call) => call === `POST ${OPENROUTER_KEYS_URL}`);
    expect(creates).toHaveLength(2);

    const ackResponse = await app.request(
      ACK_URL,
      {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          delivery_id: resumePayload.delivery_id,
          managed_credential_ref: resumePayload.managed_credential_ref,
          delivery_ack_token: resumePayload.delivery_ack_token,
        }),
      },
      env,
    );
    expect(ackResponse.status).toBe(200);
    expect(readOperation(env, operationId)).toMatchObject({ state: 'ACTIVE' });
  });

  it('replaces an undelivered Discord key within minutes of a lost response, up to a limit', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const started = await startDiscordSession('install-discord-lost-response', env);
    const provider = mockProviderPlane();
    const discord = mockDiscordPlane({ id: discordSnowflakeForAgeDays(31), verified: true });
    stubFetch([
      (input, init) => (String(input).startsWith('https://discord.com/') ? discord.fetchMock(input, init) : null),
      (input, init) => provider.fetchMock(input, init),
    ]);
    const authority = {
      operation_id: buildManagedOperationId(),
      resume_token: buildManagedOperationResumeToken(),
    };
    const signed = await signCanonicalDiscordIssueRequest(started.keyPair.privateKey, {
      installation_id: started.installationId,
      device_public_key: started.keyPair.devicePublicKey,
      state: started.state,
      code: 'discord-oauth-code-lost-response',
      redirect_uri: started.redirectUri,
      hardware_hash: 'hardware-hash-lost-response',
      hardware_hash_salt_version: started.fingerprintSaltVersion,
      app_version: started.appVersion,
      reason: 'llm_start',
      budget_usd: 0.07,
      model: MODEL,
      issue_nonce: started.issueNonce,
      signed_at: SIGNED_AT_ISO,
    });
    const lost = await postDiscordIssue(env, { ...signed, ...authority, delivery_ack_supported: true });
    let lostPayload = (await lost.json()) as Record<string, unknown>;
    expect(typeof lostPayload.openrouter_api_key).toBe('string');

    const resume = async () => {
      const response = await postResume(env, { ...authority, installation_id: started.installationId });
      expect(response.status).toBe(200);
      return (await response.json()) as Record<string, unknown>;
    };
    const acknowledge = (delivery: Record<string, unknown>) => app.request(
      ACK_URL,
      {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          delivery_id: delivery.delivery_id,
          managed_credential_ref: delivery.managed_credential_ref,
          delivery_ack_token: delivery.delivery_ack_token,
        }),
      },
      env,
    );

    expect(await resume()).toMatchObject({ state: 'DELIVERY_PENDING' });
    for (let attempt = 1; attempt < 5; attempt += 1) {
      vi.advanceTimersByTime(240_000);
      expect(await resume()).toMatchObject({ state: 'RETRY_READY', client_action: 'retry_authorized' });
      expect(provider.keys.size).toBe(0);
      expect((await acknowledge(lostPayload)).ok).toBe(false);
      lostPayload = await resume();
      expect(typeof lostPayload.openrouter_api_key).toBe('string');
      expect(provider.keys.size).toBe(1);
    }

    vi.advanceTimersByTime(10_000);
    expect(await resume()).toMatchObject({ state: 'DELIVERY_PENDING', attempt_count: 5 });
    expect((await acknowledge(lostPayload)).status).toBe(200);
    expect(readOperation(env, authority.operation_id)).toMatchObject({ state: 'ACTIVE' });
    expect(discord.calls).toHaveLength(2);
    vi.advanceTimersByTime(10_000);
    expect(await resume()).toMatchObject({ state: 'ACTIVE' });
    expect(provider.keys.size).toBe(1);
  });

  it('records per-stage issuance timing without credentials', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const started = await startDiscordSession('install-discord-timing', env);
    const provider = mockProviderPlane();
    const discord = mockDiscordPlane({ id: discordSnowflakeForAgeDays(31), verified: true });
    stubFetch([
      (input, init) => {
        const url = String(input);
        if (!url.startsWith('https://discord.com/')) return null;
        vi.advanceTimersByTime(url === DISCORD_TOKEN_URL ? 1_000 : 200);
        return discord.fetchMock(input, init);
      },
      (input, init) => {
        vi.advanceTimersByTime(String(input) === OPENROUTER_GUARDRAIL_URL ? 5_000 : 3_000);
        return provider.fetchMock(input, init);
      },
    ]);
    const operationId = buildManagedOperationId();
    const signed = await signCanonicalDiscordIssueRequest(started.keyPair.privateKey, {
      installation_id: started.installationId,
      device_public_key: started.keyPair.devicePublicKey,
      state: started.state,
      code: 'discord-oauth-code-timing',
      redirect_uri: started.redirectUri,
      hardware_hash: 'hardware-hash-timing',
      hardware_hash_salt_version: started.fingerprintSaltVersion,
      app_version: started.appVersion,
      reason: 'llm_start',
      budget_usd: 0.07,
      model: MODEL,
      issue_nonce: started.issueNonce,
      signed_at: SIGNED_AT_ISO,
    });
    const background: Promise<unknown>[] = [];
    const response = await postDiscordIssue(
      env,
      {
        ...signed,
        delivery_ack_supported: true,
        operation_id: operationId,
        resume_token: buildManagedOperationResumeToken(),
      },
      {
        executionCtx: {
          props: {},
          passThroughOnException() {},
          waitUntil: (promise: Promise<unknown>) => { background.push(promise); },
        },
      },
    );
    expect(response.status).toBe(200);
    await Promise.all(background);

    const rows = env.__db
      .prepare("SELECT reason, payload_json FROM broker_abuse_runtime_audit WHERE event_kind = 'managed_issue_timing'")
      .all() as Array<{ reason: string; payload_json: string }>;
    expect(rows).toHaveLength(1);
    expect(rows[0]?.reason).toBe('discord_issue');
    expect(JSON.parse(rows[0]?.payload_json ?? '{}')).toEqual({
      operation_id: operationId,
      status: 200,
      total_ms: 9_200,
      stages: {
        preflight: 0,
        discord_token: 1_000,
        discord_user: 200,
        reserve: 0,
        create_key: 3_000,
        record_key: 0,
        assign_guardrail: 5_000,
        delivery: 0,
      },
    });
  });

  it('lets exactly one concurrent resume create the fresh key', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const installationId = 'install-discord-resume-race';
    const devicePublicKey = 'device-public-key-resume-race';
    env.__db
      .prepare(
        `INSERT INTO installations (
          installation_id, device_public_key, hardware_hash, hardware_hash_salt_version,
          app_version, created_at, last_seen_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(installationId, devicePublicKey, 'hardware-hash-resume-race', 1, APP_VERSION, NOW_ISO, NOW_ISO);
    const subjectRef = 'ph-discord-user-v1_resume_race_subject';
    env.__db
      .prepare(
        `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
         VALUES (?, ?, 'issuing', ?, ?)`,
      )
      .run(subjectRef, installationId, NOW_ISO, NOW_ISO);
    insertEntitlement(env, {
      installation_id: installationId,
      status: 'pending_release',
      budget_usd: 0.07,
      discord_user_ref: subjectRef,
      discord_issue_status: 'issuing',
      discord_issue_reserved_at: NOW_ISO,
    });
    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    env.__db
      .prepare(
        `INSERT INTO managed_operations (
          operation_id, issue_source, subject_ref, installation_id, device_public_key,
          state, attempt_count, current_attempt_index, resume_token_hash, auth_expires_at,
          failure_reason, client_action,
          hardware_hash, hardware_hash_salt_version, app_version,
          created_at, updated_at, last_reconciled_at, cleanup_attempts
        ) VALUES (?, 'discord', ?, ?, ?, 'RETRY_READY', 1, 1, ?, ?, NULL, 'retry_authorized',
          ?, 1, ?, ?, ?, NULL, 0)`,
      )
      .run(
        operationId,
        subjectRef,
        installationId,
        devicePublicKey,
        await hashManagedOperationResumeToken(resumeToken),
        new Date(Date.parse(NOW_ISO) + 60 * 60_000).toISOString(),
        'hardware-hash-resume-race',
        APP_VERSION,
        NOW_ISO,
        NOW_ISO,
      );
    env.__db
      .prepare(
        `INSERT INTO managed_operation_attempts (
          operation_id, attempt_index, provider_key_name, managed_credential_ref, outcome, created_at, updated_at, legacy_cleanup_state
        ) VALUES (?, 1, ?, NULL, 'cleaned', ?, ?, 'resolved')`,
      )
      .run(operationId, `puripuly-heart:mop:discord:resume_race:a1`, NOW_ISO, NOW_ISO);

    const provider = mockProviderPlane();
    stubFetch([(input, init) => provider.fetchMock(input, init)]);
    const body = {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: installationId,
    };
    const [first, second] = await Promise.all([postResume(env, body), postResume(env, body)]);
    expect(first.status).toBe(200);
    expect(second.status).toBe(200);
    const firstPayload = (await first.json()) as Record<string, unknown>;
    const secondPayload = (await second.json()) as Record<string, unknown>;
    const withKey = [firstPayload, secondPayload].filter((payload) => typeof payload.openrouter_api_key === 'string');
    const withoutKey = [firstPayload, secondPayload].filter((payload) => typeof payload.openrouter_api_key !== 'string');
    expect(withKey).toHaveLength(1);
    expect(withoutKey).toHaveLength(1);
    expect(provider.createCalls).toBe(1);
    expect(readDeliveries(env, operationId)).toHaveLength(1);
    expect(readOperation(env, operationId)).toMatchObject({ state: 'DELIVERY_PENDING', attempt_count: 2 });
  });

  it('reconciles an ambiguous orphan before creating the fresh key', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const installationId = 'install-discord-resume-orphan';
    const devicePublicKey = 'device-public-key-resume-orphan';
    env.__db
      .prepare(
        `INSERT INTO installations (
          installation_id, device_public_key, hardware_hash, hardware_hash_salt_version,
          app_version, created_at, last_seen_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(installationId, devicePublicKey, 'hardware-hash-resume-orphan', 1, APP_VERSION, NOW_ISO, NOW_ISO);
    const subjectRef = 'ph-discord-user-v1_resume_orphan_subject';
    env.__db
      .prepare(
        `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
         VALUES (?, ?, 'issuing', ?, ?)`,
      )
      .run(subjectRef, installationId, NOW_ISO, NOW_ISO);
    insertEntitlement(env, {
      installation_id: installationId,
      status: 'pending_release',
      budget_usd: 0.07,
      discord_user_ref: subjectRef,
      discord_issue_status: 'issuing',
      discord_issue_reserved_at: NOW_ISO,
    });
    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    env.__db
      .prepare(
        `INSERT INTO managed_operations (
          operation_id, issue_source, subject_ref, installation_id, device_public_key,
          state, attempt_count, current_attempt_index, resume_token_hash, auth_expires_at,
          failure_reason, client_action,
          hardware_hash, hardware_hash_salt_version, app_version,
          created_at, updated_at, last_reconciled_at, cleanup_attempts
        ) VALUES (?, 'discord', ?, ?, ?, 'CREATE_UNKNOWN', 1, 1, ?, ?, NULL, 'wait',
          ?, 1, ?, ?, ?, NULL, 0)`,
      )
      .run(
        operationId,
        subjectRef,
        installationId,
        devicePublicKey,
        await hashManagedOperationResumeToken(resumeToken),
        new Date(Date.parse(NOW_ISO) + 60 * 60_000).toISOString(),
        'hardware-hash-resume-orphan',
        APP_VERSION,
        NOW_ISO,
        NOW_ISO,
      );
    const orphanName = `puripuly-heart:mop:discord:${operationId.slice('ph-mop-v1_'.length).slice(0, 16)}:a1`;
    env.__db
      .prepare(
        `INSERT INTO managed_operation_attempts (
          operation_id, attempt_index, provider_key_name, managed_credential_ref, outcome, created_at, updated_at
        ) VALUES (?, 1, ?, NULL, 'unknown', ?, ?)`,
      )
      .run(operationId, orphanName, NOW_ISO, NOW_ISO);

    const provider = mockProviderPlane();
    provider.keys.set(orphanName, { hash: 'hash_orphan_attempt_1', limit: 0.07 });
    stubFetch([(input, init) => provider.fetchMock(input, init)]);

    const resumeResponse = await postResume(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: installationId,
    });
    expect(resumeResponse.status).toBe(200);
    const payload = (await resumeResponse.json()) as Record<string, unknown>;
    expect(typeof payload.openrouter_api_key).toBe('string');

    const deleteIndex = provider.calls.findIndex((call) => call.startsWith('DELETE '));
    const secondCreateIndex = provider.calls.reduce((found, call, index) => {
      if (call === `POST ${OPENROUTER_KEYS_URL}` && found === -1 && index !== 0) {
        return index;
      }
      return found;
    }, -1);
    expect(provider.calls.filter((call) => call === `POST ${OPENROUTER_KEYS_URL}`)).toHaveLength(1);
    expect(deleteIndex).toBeGreaterThanOrEqual(0);
    expect(deleteIndex).toBeLessThan(secondCreateIndex === -1 ? provider.calls.length : secondCreateIndex);
    expect(provider.keys.has(orphanName)).toBe(false);

    const attempts = readAttempts(env, operationId);
    expect(attempts).toHaveLength(2);
    expect(attempts[0]).toMatchObject({ attempt_index: 1, outcome: 'cleaned' });
    expect(attempts[1]).toMatchObject({ attempt_index: 2, outcome: 'created' });
  });


  it('resumes a timed-out QQ issue without the raw identity or credential', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const provider = mockProviderPlane({ createMode: 'throw-once' });
    stubFetch([(input, init) => provider.fetchMock(input, init)]);

    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    const qqIdentity = 'qq-openid-resume-restart';
    const key = await crypto.subtle.importKey(
      'raw',
      new TextEncoder().encode(env.QQ_AUTH_HMAC_PSK),
      { name: 'HMAC', hash: 'SHA-256' },
      false,
      ['sign'],
    );
    const signature = await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(qqIdentity));
    const credential = Array.from(new Uint8Array(signature), (value) =>
      value.toString(16).padStart(2, '0'),
    ).join('');
    const assertResponse = await app.request(
      QQ_AUTH_ASSERT_URL,
      {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          qq_identity: qqIdentity,
          credential,
          asserted_at: NOW_ISO,
          delivery_ack_supported: true,
          installation_id: 'install-qq-resume-restart',
          operation_id: operationId,
          resume_token: resumeToken,
        }),
      },
      env,
    );
    expect(assertResponse.status).toBe(500);
    expect(readAttempts(env, operationId)[0]).toMatchObject({ outcome: 'cleaned', create_in_flight: 0, managed_credential_ref: 'hash_provider_key_1' });
    expect(provider.keys.size).toBe(0);
    expect(provider.calls).toContain(`DELETE ${OPENROUTER_KEYS_URL}/hash_provider_key_1`);

    const statusResponse = await postStatus(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: 'install-qq-resume-restart',
    });
    await expect(statusResponse.json()).resolves.toMatchObject({
      ok: true,
      state: 'RETRY_READY',
      issue_source: 'qq',
    });

    const resumeResponse = await postResume(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: 'install-qq-resume-restart',
    });
    expect(resumeResponse.status).toBe(200);
    const payload = (await resumeResponse.json()) as Record<string, unknown>;
    expect(payload).toMatchObject({
      ok: true,
      status: 'delivery_pending',
      delivery_ack_required: true,
      delivery_id: expect.any(String),
      delivery_ack_token: expect.any(String),
      managed_credential_ref: expect.any(String),
    });
    expect(typeof payload.openrouter_api_key).toBe('string');
    expect(JSON.stringify(payload)).not.toContain(qqIdentity);
    expect(JSON.stringify(payload)).not.toContain(credential);

    const creates = provider.calls.filter((call) => call === `POST ${OPENROUTER_KEYS_URL}`);
    expect(creates).toHaveLength(2);
    const secondCreateBody = JSON.parse(
      String(
        (await provider.fetchMock.mock.calls.find(
          ([input, init]) =>
            String(input) === OPENROUTER_KEYS_URL &&
            (init?.method ?? 'GET') === 'POST' &&
            String(init?.body ?? '').includes(':a2'),
        )?.[1]?.body ?? '{}'),
      ),
    ) as Record<string, unknown>;
    expect(secondCreateBody.name).toContain(':a2');
    expect(readOperation(env, operationId)).toMatchObject({ state: 'DELIVERY_PENDING', attempt_count: 2 });
  });

  it('treats a repeated resume after delivery as a wait without a new key', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const installationId = 'install-discord-resume-repeat';
    const devicePublicKey = 'device-public-key-resume-repeat';
    env.__db
      .prepare(
        `INSERT INTO installations (
          installation_id, device_public_key, hardware_hash, hardware_hash_salt_version,
          app_version, created_at, last_seen_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(installationId, devicePublicKey, 'hardware-hash-resume-repeat', 1, APP_VERSION, NOW_ISO, NOW_ISO);
    const subjectRef = 'ph-discord-user-v1_resume_repeat_subject';
    env.__db
      .prepare(
        `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
         VALUES (?, ?, 'issuing', ?, ?)`,
      )
      .run(subjectRef, installationId, NOW_ISO, NOW_ISO);
    insertEntitlement(env, {
      installation_id: installationId,
      status: 'pending_release',
      budget_usd: 0.07,
      discord_user_ref: subjectRef,
      discord_issue_status: 'issuing',
      discord_issue_reserved_at: NOW_ISO,
    });
    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    env.__db
      .prepare(
        `INSERT INTO managed_operations (
          operation_id, issue_source, subject_ref, installation_id, device_public_key,
          state, attempt_count, current_attempt_index, resume_token_hash, auth_expires_at,
          failure_reason, client_action,
          hardware_hash, hardware_hash_salt_version, app_version,
          created_at, updated_at, last_reconciled_at, cleanup_attempts
        ) VALUES (?, 'discord', ?, ?, ?, 'RETRY_READY', 1, 1, ?, ?, NULL, 'retry_authorized',
          ?, 1, ?, ?, ?, NULL, 0)`,
      )
      .run(
        operationId,
        subjectRef,
        installationId,
        devicePublicKey,
        await hashManagedOperationResumeToken(resumeToken),
        new Date(Date.parse(NOW_ISO) + 60 * 60_000).toISOString(),
        'hardware-hash-resume-repeat',
        APP_VERSION,
        NOW_ISO,
        NOW_ISO,
      );
    env.__db
      .prepare(
        `INSERT INTO managed_operation_attempts (
          operation_id, attempt_index, provider_key_name, managed_credential_ref, outcome, created_at, updated_at, legacy_cleanup_state
        ) VALUES (?, 1, ?, NULL, 'cleaned', ?, ?, 'resolved')`,
      )
      .run(operationId, `puripuly-heart:mop:discord:resume_repeat:a1`, NOW_ISO, NOW_ISO);

    const provider = mockProviderPlane();
    stubFetch([(input, init) => provider.fetchMock(input, init)]);
    const body = {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: installationId,
    };
    const first = await postResume(env, body);
    expect(first.status).toBe(200);
    const firstPayload = (await first.json()) as Record<string, unknown>;
    expect(typeof firstPayload.openrouter_api_key).toBe('string');

    const second = await postResume(env, body);
    expect(second.status).toBe(200);
    const secondPayload = (await second.json()) as Record<string, unknown>;
    expect(secondPayload).not.toHaveProperty('openrouter_api_key');
    expect(secondPayload).toMatchObject({ state: 'DELIVERY_PENDING', client_action: 'acknowledge_delivery' });
    expect(provider.createCalls).toBe(1);
    expect(readAttempts(env, operationId)).toHaveLength(2);
  });

  it('marks a resume-time ambiguous create unknown instead of blind-retrying', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const installationId = 'install-discord-resume-ambiguous';
    const devicePublicKey = 'device-public-key-resume-ambiguous';
    env.__db
      .prepare(
        `INSERT INTO installations (
          installation_id, device_public_key, hardware_hash, hardware_hash_salt_version,
          app_version, created_at, last_seen_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(installationId, devicePublicKey, 'hardware-hash-resume-ambiguous', 1, APP_VERSION, NOW_ISO, NOW_ISO);
    const subjectRef = 'ph-discord-user-v1_resume_ambiguous_subject';
    env.__db
      .prepare(
        `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
         VALUES (?, ?, 'issuing', ?, ?)`,
      )
      .run(subjectRef, installationId, NOW_ISO, NOW_ISO);
    insertEntitlement(env, {
      installation_id: installationId,
      status: 'pending_release',
      budget_usd: 0.07,
      discord_user_ref: subjectRef,
      discord_issue_status: 'issuing',
      discord_issue_reserved_at: NOW_ISO,
    });
    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    env.__db
      .prepare(
        `INSERT INTO managed_operations (
          operation_id, issue_source, subject_ref, installation_id, device_public_key,
          state, attempt_count, current_attempt_index, resume_token_hash, auth_expires_at,
          failure_reason, client_action,
          hardware_hash, hardware_hash_salt_version, app_version,
          created_at, updated_at, last_reconciled_at, cleanup_attempts
        ) VALUES (?, 'discord', ?, ?, ?, 'RETRY_READY', 1, 1, ?, ?, NULL, 'retry_authorized',
          ?, 1, ?, ?, ?, NULL, 0)`,
      )
      .run(
        operationId,
        subjectRef,
        installationId,
        devicePublicKey,
        await hashManagedOperationResumeToken(resumeToken),
        new Date(Date.parse(NOW_ISO) + 60 * 60_000).toISOString(),
        'hardware-hash-resume-ambiguous',
        APP_VERSION,
        NOW_ISO,
        NOW_ISO,
      );
    env.__db
      .prepare(
        `INSERT INTO managed_operation_attempts (
          operation_id, attempt_index, provider_key_name, managed_credential_ref, outcome, created_at, updated_at, legacy_cleanup_state
        ) VALUES (?, 1, ?, NULL, 'cleaned', ?, ?, 'resolved')`,
      )
      .run(operationId, `puripuly-heart:mop:discord:resume_ambiguous:a1`, NOW_ISO, NOW_ISO);

    const provider = mockProviderPlane({ createMode: 'throw-once' });
    stubFetch([(input, init) => provider.fetchMock(input, init)]);
    const body = {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: installationId,
    };
    const ambiguous = await postResume(env, body);
    expect(ambiguous.status).toBe(200);
    const ambiguousPayload = (await ambiguous.json()) as Record<string, unknown>;
    expect(ambiguousPayload).not.toHaveProperty('openrouter_api_key');
    expect(ambiguousPayload).toMatchObject({ state: 'CREATE_UNKNOWN', client_action: 'wait' });
    expect(readAttempts(env, operationId)).toHaveLength(2);
    expect(readDeliveries(env, operationId)).toHaveLength(0);
    expect(readAttempts(env, operationId)[1]).toMatchObject({ outcome: 'unknown', create_in_flight: 1 });
    expect(provider.keys.size).toBe(1);

    const retry = await postResume(env, body);
    expect(retry.status).toBe(200);
    const retryPayload = (await retry.json()) as Record<string, unknown>;
    expect(typeof retryPayload.openrouter_api_key).toBe('string');
    expect(provider.createCalls).toBe(2);
    expect(readAttempts(env, operationId)).toHaveLength(3);
    expect(readAttempts(env, operationId)[1]).toMatchObject({ outcome: 'cleaned', create_in_flight: 0, managed_credential_ref: 'hash_provider_key_1' });
    expect(provider.keys.size).toBe(1);
    expect(provider.calls).toContain(`DELETE ${OPENROUTER_KEYS_URL}/hash_provider_key_1`);
  });

  it('keeps status read-only while resume progresses recovery', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    await createManagedOperation(env.BROKER_DB, {
      operationId,
      resumeTokenHash: await hashManagedOperationResumeToken(resumeToken),
      issueSource: 'discord',
      subjectRef: 'ph-discord-user-v1_status_readonly',
      installationId: 'install-status-readonly',
      devicePublicKey: 'device-status-readonly',
      now: new Date(NOW_ISO),
    });
    const before = readOperation(env, operationId);
    const first = await postStatus(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: 'install-status-readonly',
    });
    const second = await postStatus(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: 'install-status-readonly',
    });
    expect(first.status).toBe(200);
    expect(second.status).toBe(200);
    await expect(first.json()).resolves.toEqual(await second.json());
    expect(readOperation(env, operationId)).toEqual(before);
    expect(readAttempts(env, operationId)).toHaveLength(0);
  });

  it('converges an acknowledged delivery to ACTIVE on resume instead of expiring it', async () => {
    const env = createTestBrokerEnv();
    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    const installationId = 'install-resume-acked-converge';
    await createManagedOperation(env.BROKER_DB, {
      operationId,
      resumeTokenHash: await hashManagedOperationResumeToken(resumeToken),
      issueSource: 'discord',
      subjectRef: 'ph-discord-user-v1_resume_acked_converge',
      installationId,
      devicePublicKey: 'device-resume-acked-converge',
      now: new Date(),
    });
    await saveOperationIssuanceContext(
      env.BROKER_DB,
      operationId,
      { hardwareHash: 'hardware-resume-acked', hardwareHashSaltVersion: 7, appVersion: APP_VERSION },
      new Date(),
    );
    const operation = (await getManagedOperation(env.BROKER_DB, operationId))!;
    const started = await startManagedOperationAttempt(env.BROKER_DB, operation, new Date());
    expect(started.ok).toBe(true);
    if (!started.ok) {
      return;
    }
    await recordAttemptCredential(env.BROKER_DB, operationId, 1, 'hash_resume_acked_1', new Date());
    const delivery = await createManagedKeyDelivery(env.BROKER_DB, {
      issueSource: 'discord',
      subjectRef: 'ph-discord-user-v1_resume_acked_converge',
      installationId,
      managedCredentialRef: 'hash_resume_acked_1',
      createdAt: new Date(),
      expiresAt: new Date(Date.now() + 15 * 60_000),
      operationId,
      attemptIndex: 1,
    });
    await transitionManagedOperation(env.BROKER_DB, operationId, 'DELIVERY_PENDING', new Date());
    await markManagedKeyDeliveryAcknowledged(env.BROKER_DB, {
      deliveryId: delivery.deliveryId,
      acknowledgedAt: new Date(),
    });

    const response = await postResume(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: installationId,
    });
    expect(response.status).toBe(200);
    await expect(response.json()).resolves.toMatchObject({
      ok: true,
      state: 'ACTIVE',
      client_action: 'wait',
    });
    expect(readOperation(env, operationId)).toMatchObject({ state: 'ACTIVE', attempt_count: 1 });
    expect(readAttempts(env, operationId)).toHaveLength(1);
  });

  it('refuses resume side effects while another operation owns the live delivery', async () => {
    const env = createTestBrokerEnv();
    const subjectRef = 'ph-discord-user-v1_resume_conflict';
    const installationId = 'install-resume-conflict';
    const ownerId = buildManagedOperationId();
    const ownerToken = buildManagedOperationResumeToken();
    await createManagedOperation(env.BROKER_DB, {
      operationId: ownerId,
      resumeTokenHash: await hashManagedOperationResumeToken(ownerToken),
      issueSource: 'discord',
      subjectRef,
      installationId,
      devicePublicKey: 'device-resume-conflict',
      now: new Date(),
    });
    const owner = (await getManagedOperation(env.BROKER_DB, ownerId))!;
    const ownerStarted = await startManagedOperationAttempt(env.BROKER_DB, owner, new Date());
    expect(ownerStarted.ok).toBe(true);
    if (!ownerStarted.ok) {
      return;
    }
    await recordAttemptCredential(env.BROKER_DB, ownerId, 1, 'hash_resume_conflict_1', new Date());
    await createManagedKeyDelivery(env.BROKER_DB, {
      issueSource: 'discord',
      subjectRef,
      installationId,
      managedCredentialRef: 'hash_resume_conflict_1',
      createdAt: new Date(),
      expiresAt: new Date(Date.now() + 15 * 60_000),
      operationId: ownerId,
      attemptIndex: 1,
    });
    await transitionManagedOperation(env.BROKER_DB, ownerId, 'DELIVERY_PENDING', new Date());

    const waiterId = buildManagedOperationId();
    const waiterToken = buildManagedOperationResumeToken();
    await createManagedOperation(env.BROKER_DB, {
      operationId: waiterId,
      resumeTokenHash: await hashManagedOperationResumeToken(waiterToken),
      issueSource: 'discord',
      subjectRef,
      installationId,
      devicePublicKey: 'device-resume-conflict',
      now: new Date(),
    });

    const response = await postResume(env, {
      operation_id: waiterId,
      resume_token: waiterToken,
      installation_id: installationId,
    });
    expect(response.status).toBe(200);
    const body = (await response.json()) as Record<string, unknown>;
    expect(body).toMatchObject({ operation_id: waiterId });
    expect(readAttempts(env, waiterId)).toHaveLength(0);
    expect(readOperation(env, waiterId)).toMatchObject({ attempt_count: 0 });
    expect(readOperation(env, ownerId)).toMatchObject({ state: 'DELIVERY_PENDING' });
  });

  it('rejects status and resume queries after the recovery authorization expires', async () => {
    const env = createTestBrokerEnv();
    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    const installationId = 'install-resume-expired';
    await createManagedOperation(env.BROKER_DB, {
      operationId,
      resumeTokenHash: await hashManagedOperationResumeToken(resumeToken),
      issueSource: 'discord',
      subjectRef: 'ph-discord-user-v1_resume_expired',
      installationId,
      devicePublicKey: 'device-resume-expired',
      now: new Date(Date.now() - 61 * 60_000),
    });
    await transitionManagedOperation(env.BROKER_DB, operationId, 'ACTIVE', new Date());

    const statusResponse = await postStatus(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: installationId,
    });
    expect(statusResponse.status).toBe(410);
    const resumeResponse = await postResume(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: installationId,
    });
    expect(resumeResponse.status).toBe(410);
    expect(readOperation(env, operationId)).toMatchObject({ state: 'ACTIVE' });
  });

  it('releases a conflicted resume attempt instead of leaving it creating', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const installationId = 'install-discord-resume-release';
    const devicePublicKey = 'device-public-key-resume-release';
    env.__db
      .prepare(
        `INSERT INTO installations (
          installation_id, device_public_key, hardware_hash, hardware_hash_salt_version,
          app_version, created_at, last_seen_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(installationId, devicePublicKey, 'hardware-hash-resume-release', 1, APP_VERSION, NOW_ISO, NOW_ISO);
    const subjectRef = 'ph-discord-user-v1_resume_release_subject';
    env.__db
      .prepare(
        `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
         VALUES (?, ?, 'issuing', ?, ?)`,
      )
      .run(subjectRef, installationId, NOW_ISO, NOW_ISO);
    insertEntitlement(env, {
      installation_id: installationId,
      status: 'pending_release',
      budget_usd: 0.07,
      managed_credential_ref: 'hash_resume_release_1',
      discord_user_ref: subjectRef,
      discord_issue_status: 'delivery_pending',
      discord_issue_reserved_at: NOW_ISO,
    });
    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    env.__db
      .prepare(
        `INSERT INTO managed_operations (
          operation_id, issue_source, subject_ref, installation_id, device_public_key,
          state, attempt_count, current_attempt_index, resume_token_hash, auth_expires_at,
          failure_reason, client_action,
          hardware_hash, hardware_hash_salt_version, app_version,
          created_at, updated_at, last_reconciled_at, cleanup_attempts
        ) VALUES (?, 'discord', ?, ?, ?, 'RETRY_READY', 1, 1, ?, ?, NULL, 'retry_authorized',
          ?, 1, ?, ?, ?, NULL, 0)`,
      )
      .run(
        operationId,
        subjectRef,
        installationId,
        devicePublicKey,
        await hashManagedOperationResumeToken(resumeToken),
        new Date(Date.parse(NOW_ISO) + 60 * 60_000).toISOString(),
        'hardware-hash-resume-release',
        APP_VERSION,
        NOW_ISO,
        NOW_ISO,
      );
    env.__db
      .prepare(
        `INSERT INTO managed_operation_attempts (
          operation_id, attempt_index, provider_key_name, managed_credential_ref, outcome, created_at, updated_at
        ) VALUES (?, 1, ?, NULL, 'cleaned', ?, ?)`,
      )
      .run(operationId, `puripuly-heart:mop:discord:resume_release:a1`, NOW_ISO, NOW_ISO);
    env.__db.prepare(`INSERT INTO managed_key_deliveries (
      delivery_id, issue_source, subject_ref, installation_id, managed_credential_ref,
      ack_token_hash, status, created_at, expires_at, operation_id, attempt_index
    ) VALUES ('persisted-inconsistent-delivery', 'discord', ?, ?, 'hash_resume_release_1', ?, 'pending', ?, ?, ?, 1)`).run(
      subjectRef, installationId, `ph-delivery-ack-token-v1_${'a'.repeat(64)}`, NOW_ISO,
      new Date(Date.parse(NOW_ISO) + 15 * 60_000).toISOString(), operationId,
    );

    const provider = mockProviderPlane();
    stubFetch([(input, init) => provider.fetchMock(input, init)]);
    const response = await postResume(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: installationId,
    });
    expect(response.status).toBe(200);
    await expect(response.json()).resolves.toMatchObject({
      ok: true,
      state: 'RETRY_READY',
      client_action: 'retry_authorized',
    });
    expect(provider.createCalls).toBe(0);
    const attempts = readAttempts(env, operationId);
    expect(attempts).toHaveLength(1);
    expect(attempts[0]).toMatchObject({ attempt_index: 1, outcome: 'cleaned' });
    expect(readOperation(env, operationId)).toMatchObject({ state: 'RETRY_READY', attempt_count: 1 });

    const statusResponse = await postStatus(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: installationId,
    });
    expect(statusResponse.status).toBe(200);
    await expect(statusResponse.json()).resolves.toMatchObject({
      ok: true,
      state: 'RETRY_READY',
      client_action: 'retry_authorized',
    });
  });

  it('restores a Discord resume attempt when the active issuance brake rejects before child key creation', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const installationId = 'install-discord-resume-brake';
    const subjectRef = 'ph-discord-user-v1_resume_brake';
    const hardwareHash = 'hardware-hash-resume-brake';
    const seeded = await seedDiscordRetryOperation(env, {
      installationId,
      subjectRef,
      hardwareHash,
    });
    updateAbuseRuntimeState(env, (state) => {
      state.brake.active = true;
      state.brake.reason = 'manual';
      state.brake.changedAt = NOW_ISO;
      state.brake.changedBy = 'operator';
    });
    const provider = mockProviderPlane();
    stubFetch([(input, init) => provider.fetchMock(input, init)]);
    const body = {
      operation_id: seeded.operationId,
      resume_token: seeded.resumeToken,
      installation_id: installationId,
    };

    const rejected = await postResume(env, body);
    expect(rejected.status).toBe(503);
    await expect(rejected.json()).resolves.toEqual(
      normalizedErrorEnvelope({
        code: 'issuance_suspended',
        class: 'retryable',
        subcode: 'manual',
        message: 'new entitlement issuance is temporarily suspended',
        managedState: {
          lifecycle: 'pending_release',
          managed_availability: true,
        },
        currentEntitlement: {
          provider: 'OpenRouter',
          budget_usd: 0.07,
          issued_at: null,
          expires_at: null,
        },
      }),
    );
    expect(provider.createCalls).toBe(0);
    await expect(getManagedOperation(env.BROKER_DB, seeded.operationId)).resolves.toEqual(
      expect.objectContaining({
        state: 'RETRY_READY',
        client_action: 'retry_authorized',
        attempt_count: 0,
        current_attempt_index: 0,
      }),
    );
    expect(readAttempts(env, seeded.operationId)).toEqual([]);

    updateAbuseRuntimeState(env, (state) => {
      state.brake.active = false;
    });
    const retried = await postResume(env, body);
    expect(retried.status).toBe(200);
    await expect(retried.json()).resolves.toMatchObject({
      managed_credential_ref: expect.any(String),
    });
    expect(provider.createCalls).toBe(1);
    await expect(getManagedOperation(env.BROKER_DB, seeded.operationId)).resolves.toEqual(
      expect.objectContaining({
        state: 'DELIVERY_PENDING',
        attempt_count: 1,
        current_attempt_index: 1,
      }),
    );
    expect(readAttempts(env, seeded.operationId)).toEqual([
      expect.objectContaining({ attempt_index: 1, outcome: 'created' }),
    ]);
  });

  it('restores a Discord resume attempt when a policy hook rejects with trial_unavailable', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const installationId = 'install-discord-resume-policy-hook';
    const seeded = await seedDiscordRetryOperation(env, {
      installationId,
      subjectRef: 'ph-discord-user-v1_resume_policy_hook',
      hardwareHash: 'hardware-hash-resume-policy-hook',
    });
    insertSubjectHook(env, {
      hook_kind: 'denylist',
      subject_type: 'installation_id',
      subject_value: installationId,
      outcome_code: 'trial_unavailable',
      outcome_class: 'retryable',
      reason: 'controlled policy hook',
    });
    const provider = mockProviderPlane();
    stubFetch([(input, init) => provider.fetchMock(input, init)]);
    const body = {
      operation_id: seeded.operationId,
      resume_token: seeded.resumeToken,
      installation_id: installationId,
    };

    const rejected = await postResume(env, body);
    expect(rejected.status).toBe(503);
    const rejectedBody = await rejected.json() as {
      error: { code: string; class: string; message: string };
    };
    expect(rejectedBody.error).toMatchObject({
      code: 'trial_unavailable',
      class: 'retryable',
      message: 'controlled policy hook',
    });
    expect(provider.createCalls).toBe(0);
    await expect(getManagedOperation(env.BROKER_DB, seeded.operationId)).resolves.toEqual(
      expect.objectContaining({
        state: 'RETRY_READY',
        client_action: 'retry_authorized',
        attempt_count: 0,
        current_attempt_index: 0,
      }),
    );
    expect(readAttempts(env, seeded.operationId)).toEqual([]);

    env.__db
      .prepare(`DELETE FROM broker_abuse_subject_hooks WHERE subject_value = ?`)
      .run(installationId);
    const retried = await postResume(env, body);
    expect(retried.status).toBe(200);
    await expect(retried.json()).resolves.toMatchObject({
      managed_credential_ref: expect.any(String),
    });
    expect(provider.createCalls).toBe(1);
    await expect(getManagedOperation(env.BROKER_DB, seeded.operationId)).resolves.toEqual(
      expect.objectContaining({
        state: 'DELIVERY_PENDING',
        attempt_count: 1,
        current_attempt_index: 1,
      }),
    );
  });

  it('restores a Discord resume attempt when reservation storage throws before child key creation', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const installationId = 'install-discord-resume-storage-throw';
    const seeded = await seedDiscordRetryOperation(env, {
      installationId,
      subjectRef: 'ph-discord-user-v1_resume_storage_throw',
      hardwareHash: 'hardware-hash-resume-storage-throw',
    });
    const provider = mockProviderPlane();
    stubFetch([(input, init) => provider.fetchMock(input, init)]);
    env.__db.exec(
      `CREATE TRIGGER fail_resume_binding_storage
       BEFORE UPDATE ON installations
       WHEN OLD.installation_id = '${installationId}'
       BEGIN SELECT RAISE(ABORT, 'forced transient reservation failure'); END;`,
    );
    const body = {
      operation_id: seeded.operationId,
      resume_token: seeded.resumeToken,
      installation_id: installationId,
    };

    const rejected = await postResume(env, body);
    expect(rejected.status).toBe(200);
    await expect(rejected.json()).resolves.toMatchObject({
      ok: true,
      state: 'RETRY_READY',
      client_action: 'retry_authorized',
      attempt_count: 0,
      current_attempt_index: 0,
    });
    expect(provider.createCalls).toBe(0);
    await expect(getManagedOperation(env.BROKER_DB, seeded.operationId)).resolves.toEqual(
      expect.objectContaining({
        state: 'RETRY_READY',
        client_action: 'retry_authorized',
        attempt_count: 0,
        current_attempt_index: 0,
      }),
    );
    expect(readAttempts(env, seeded.operationId)).toEqual([]);

    env.__db.exec('DROP TRIGGER fail_resume_binding_storage');
    const retried = await postResume(env, body);
    expect(retried.status).toBe(200);
    await expect(retried.json()).resolves.toMatchObject({
      managed_credential_ref: expect.any(String),
    });
    expect(provider.createCalls).toBe(1);
    await expect(getManagedOperation(env.BROKER_DB, seeded.operationId)).resolves.toEqual(
      expect.objectContaining({
        state: 'DELIVERY_PENDING',
        attempt_count: 1,
        current_attempt_index: 1,
      }),
    );
    expect(readAttempts(env, seeded.operationId)).toEqual([
      expect.objectContaining({ attempt_index: 1, outcome: 'created' }),
    ]);
  });

  it('terminalizes a Discord resume attempt rejected for lifetime entitlement use', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const installationId = 'install-discord-resume-lifetime';
    const subjectRef = 'ph-discord-user-v1_resume_lifetime';
    const seeded = await seedDiscordRetryOperation(env, {
      installationId,
      subjectRef,
      hardwareHash: 'hardware-hash-resume-lifetime',
      entitlementStatus: 'active',
    });
    const provider = mockProviderPlane();
    stubFetch([(input, init) => provider.fetchMock(input, init)]);
    const body = {
      operation_id: seeded.operationId,
      resume_token: seeded.resumeToken,
      installation_id: installationId,
    };

    const response = await postResume(env, body);
    expect(response.status).toBe(409);
    await expect(response.json()).resolves.toEqual(
      normalizedErrorEnvelope({
        code: 'trial_not_eligible',
        class: 'terminal',
        subcode: 'discord_lifetime_used',
        message: 'Discord account has already used a managed trial',
      }),
    );
    expect(provider.createCalls).toBe(0);
    await expect(getManagedOperation(env.BROKER_DB, seeded.operationId)).resolves.toEqual(
      expect.objectContaining({
        state: 'FAILED',
        client_action: 'action_required',
        failure_reason: 'terminal_provider_failure',
      }),
    );
    expect(readAttempts(env, seeded.operationId)).toEqual([
      expect.objectContaining({ attempt_index: 1, outcome: 'cleaned' }),
    ]);

    const repeat = await postResume(env, body);
    expect(repeat.status).toBe(200);
    await expect(repeat.json()).resolves.toMatchObject({
      ok: true,
      state: 'FAILED',
      client_action: 'action_required',
    });
    expect(readAttempts(env, seeded.operationId)).toHaveLength(1);
  });

  it('terminalizes a Discord resume attempt rejected for delivered hardware duplicate', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const hardwareHash = 'hardware-hash-resume-hardware-duplicate';
    env.__db
      .prepare(
        `INSERT INTO installations (
          installation_id, device_public_key, hardware_hash, hardware_hash_salt_version,
          app_version, created_at, last_seen_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        'install-discord-resume-hardware-existing',
        'device-resume-hardware-existing',
        hardwareHash,
        1,
        APP_VERSION,
        NOW_ISO,
        NOW_ISO,
      );
    insertEntitlement(env, {
      installation_id: 'install-discord-resume-hardware-existing',
      status: 'active',
      budget_usd: 0.07,
      managed_credential_ref: 'hash-resume-hardware-existing',
      issued_at: NOW_ISO,
      expires_at: '2026-07-30T06:00:00.000Z',
      verified_hardware_hash: hardwareHash,
      verified_hardware_hash_salt_version: 1,
      discord_issue_status: 'active',
      discord_issue_reserved_at: NOW_ISO,
      discord_issue_delivered_at: NOW_ISO,
    });
    const seeded = await seedDiscordRetryOperation(env, {
      installationId: 'install-discord-resume-hardware-new',
      subjectRef: 'ph-discord-user-v1_resume_hardware_duplicate',
      hardwareHash,
    });
    const provider = mockProviderPlane();
    stubFetch([(input, init) => provider.fetchMock(input, init)]);

    const response = await postResume(env, {
      operation_id: seeded.operationId,
      resume_token: seeded.resumeToken,
      installation_id: 'install-discord-resume-hardware-new',
    });

    expect(response.status).toBe(409);
    await expect(response.json()).resolves.toEqual(
      normalizedErrorEnvelope({
        code: 'trial_not_eligible',
        class: 'terminal',
        subcode: 'hardware_duplicate',
        message: 'This device has already used a managed trial',
      }),
    );
    expect(provider.createCalls).toBe(0);
    await expect(getManagedOperation(env.BROKER_DB, seeded.operationId)).resolves.toEqual(
      expect.objectContaining({
        state: 'FAILED',
        client_action: 'action_required',
        failure_reason: 'terminal_provider_failure',
      }),
    );
    expect(readAttempts(env, seeded.operationId)).toEqual([
      expect.objectContaining({ attempt_index: 1, outcome: 'cleaned' }),
    ]);
  });

  it('restores a Discord resume attempt when entitlement reservation fails transiently', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const installationId = 'install-discord-resume-transient';
    const seeded = await seedDiscordRetryOperation(env, {
      installationId,
      subjectRef: 'ph-discord-user-v1_resume_transient',
      hardwareHash: 'hardware-hash-resume-transient',
    });
    const provider = mockProviderPlane();
    stubFetch([(input, init) => provider.fetchMock(input, init)]);
    env.__db.exec(
      `CREATE TRIGGER fail_transient_resume_binding
       BEFORE UPDATE ON installations
       WHEN OLD.installation_id = '${installationId}'
       BEGIN SELECT RAISE(IGNORE); END;`,
    );
    const body = {
      operation_id: seeded.operationId,
      resume_token: seeded.resumeToken,
      installation_id: installationId,
    };

    const rejected = await postResume(env, body);
    expect(rejected.status).toBe(500);
    await expect(rejected.json()).resolves.toEqual(
      normalizedErrorEnvelope({
        code: 'internal_error',
        class: 'retryable',
        subcode: 'entitlement_reservation_failed',
        message: 'Managed entitlement reservation failed',
      }),
    );
    expect(provider.createCalls).toBe(0);
    await expect(getManagedOperation(env.BROKER_DB, seeded.operationId)).resolves.toEqual(
      expect.objectContaining({
        state: 'RETRY_READY',
        client_action: 'retry_authorized',
        attempt_count: 0,
        current_attempt_index: 0,
      }),
    );
    expect(readAttempts(env, seeded.operationId)).toEqual([]);

    env.__db.exec('DROP TRIGGER fail_transient_resume_binding');
    const retried = await postResume(env, body);
    expect(retried.status).toBe(200);
    await expect(retried.json()).resolves.toMatchObject({
      managed_credential_ref: expect.any(String),
    });
    expect(provider.createCalls).toBe(1);
    await expect(getManagedOperation(env.BROKER_DB, seeded.operationId)).resolves.toEqual(
      expect.objectContaining({
        state: 'DELIVERY_PENDING',
        attempt_count: 1,
        current_attempt_index: 1,
      }),
    );
    expect(readAttempts(env, seeded.operationId)).toEqual([
      expect.objectContaining({ attempt_index: 1, outcome: 'created' }),
    ]);
  });

  it('rate-limits resume by installation and records request events', async () => {
    const env = createTestBrokerEnv();
    const { updateAbuseControls } = await import('./test-support/abuse-controls');
    updateAbuseControls(env, (controls) => {
      controls.managedOperationResumeInstallation.maxRequests = 1;
    });
    const body = {
      operation_id: buildManagedOperationId(),
      resume_token: buildManagedOperationResumeToken(),
      installation_id: 'install-resume-ratelimit',
    };
    const first = await postResume(env, body);
    expect(first.status).toBe(404);
    const second = await postResume(env, body);
    expect(second.status).toBe(429);
    await expect(second.json()).resolves.toMatchObject({
      ok: false,
      code: 'rate_limited',
      retry_after_ms: expect.any(Number),
    });
    const events = env.__db
      .prepare(
        `SELECT COUNT(*) AS count FROM broker_request_events
          WHERE endpoint = 'POST /v1/providers/openrouter/managed-operation/resume'
            AND installation_id = ?`,
      )
      .get('install-resume-ratelimit') as { count: number };
    expect(events.count).toBe(2);
  });

  it('rate-limits status by installation after recording the request', async () => {
    const env = createTestBrokerEnv();
    const { updateAbuseControls } = await import('./test-support/abuse-controls');
    updateAbuseControls(env, (controls) => {
      controls.managedOperationStatusInstallation.maxRequests = 1;
    });
    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    const installationId = 'install-status-ratelimit';
    await createManagedOperation(env.BROKER_DB, {
      operationId,
      resumeTokenHash: await hashManagedOperationResumeToken(resumeToken),
      issueSource: 'discord',
      subjectRef: 'ph-discord-user-v1_status_ratelimit',
      installationId,
      devicePublicKey: 'device-status-ratelimit',
      now: new Date(),
    });
    const body = {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: installationId,
    };
    const first = await postStatus(env, body);
    expect(first.status).toBe(200);
    const second = await postStatus(env, body);
    expect(second.status).toBe(429);
    await expect(second.json()).resolves.toMatchObject({
      ok: false,
      code: 'rate_limited',
      retry_after_ms: expect.any(Number),
    });
  });
  it('still rate-limits status by IP when identity secrets are unavailable', async () => {
    const env = createTestBrokerEnv();
    env.NETWORK_IDENTITY_HMAC_SECRET = '';
    const { updateAbuseControls } = await import('./test-support/abuse-controls');
    updateAbuseControls(env, (controls) => {
      controls.managedOperationStatusIp.maxRequests = 1;
      controls.managedOperationStatusInstallation.maxRequests = 100;
    });
    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    const installationId = 'install-status-nosecret';
    await createManagedOperation(env.BROKER_DB, {
      operationId,
      resumeTokenHash: await hashManagedOperationResumeToken(resumeToken),
      issueSource: 'discord',
      subjectRef: 'ph-discord-user-v1_status_nosecret',
      installationId,
      devicePublicKey: 'device-status-nosecret',
      now: new Date(),
    });
    const headers = { 'content-type': 'application/json' };
    const body = JSON.stringify({
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: installationId,
    });
    const first = await app.request(STATUS_URL, { method: 'POST', headers, body }, env);
    expect(first.status).toBe(200);
    const second = await app.request(STATUS_URL, { method: 'POST', headers, body }, env);
    expect(second.status).toBe(429);
    await expect(second.json()).resolves.toMatchObject({
      ok: false,
      code: 'rate_limited',
      retry_after_ms: expect.any(Number),
    });
  });
  it('leaves another operation credential untouched when refusing a conflicting resume', async () => {
    const env = createTestBrokerEnv();
    const provider = mockProviderPlane();
    stubFetch([(input, init) => provider.fetchMock(input, init)]);
    const subjectRef = 'ph-discord-user-v1_resume_foreign_key';
    const installationId = 'install-resume-foreign-key';

    const ownerId = buildManagedOperationId();
    const ownerToken = buildManagedOperationResumeToken();
    await createManagedOperation(env.BROKER_DB, {
      operationId: ownerId,
      resumeTokenHash: await hashManagedOperationResumeToken(ownerToken),
      issueSource: 'discord',
      subjectRef,
      installationId,
      devicePublicKey: 'device-resume-foreign-key',
      now: new Date(),
    });
    const owner = (await getManagedOperation(env.BROKER_DB, ownerId))!;
    const ownerStarted = await startManagedOperationAttempt(env.BROKER_DB, owner, new Date());
    expect(ownerStarted.ok).toBe(true);
    if (!ownerStarted.ok) {
      return;
    }
    await recordAttemptCredential(env.BROKER_DB, ownerId, 1, 'hash_foreign_live_1', new Date());
    await createManagedKeyDelivery(env.BROKER_DB, {
      issueSource: 'discord',
      subjectRef,
      installationId,
      managedCredentialRef: 'hash_foreign_live_1',
      createdAt: new Date(),
      expiresAt: new Date(Date.now() + 15 * 60_000),
      operationId: ownerId,
      attemptIndex: 1,
    });
    await transitionManagedOperation(env.BROKER_DB, ownerId, 'DELIVERY_PENDING', new Date());
    env.__db
      .prepare(
        `INSERT INTO installations (installation_id, device_public_key, app_version, created_at, last_seen_at)
         VALUES (?, ?, ?, ?, ?)`,
      )
      .run(installationId, 'device-resume-foreign-key', APP_VERSION, new Date().toISOString(), new Date().toISOString());
    env.__db
      .prepare(
        `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
         VALUES (?, ?, 'issuing', ?, ?)`,
      )
      .run(subjectRef, installationId, new Date().toISOString(), new Date().toISOString());
    insertEntitlement(env, {
      installation_id: installationId,
      status: 'pending_release',
      budget_usd: 0.07,
      managed_credential_ref: 'hash_foreign_live_1',
      discord_user_ref: subjectRef,
      discord_issue_status: 'delivery_pending',
    });

    const waiterId = buildManagedOperationId();
    const waiterToken = buildManagedOperationResumeToken();
    await createManagedOperation(env.BROKER_DB, {
      operationId: waiterId,
      resumeTokenHash: await hashManagedOperationResumeToken(waiterToken),
      issueSource: 'discord',
      subjectRef,
      installationId,
      devicePublicKey: 'device-resume-foreign-key',
      now: new Date(),
    });
    await saveIssuanceContext(
      env.BROKER_DB,
      waiterId,
      { hardwareHash: 'hardware-foreign-key', hardwareHashSaltVersion: 7, appVersion: APP_VERSION },
      new Date(),
    );

    const providerCallsBefore = provider.calls.length;
    const response = await postResume(env, {
      operation_id: waiterId,
      resume_token: waiterToken,
      installation_id: installationId,
    });
    expect(response.status).toBe(200);
    await expect(response.json()).resolves.toMatchObject({
      operation_id: waiterId,
      state: 'AUTHENTICATED',
      client_action: 'wait',
    });
    expect(provider.calls.length).toBe(providerCallsBefore);
    expect(
      provider.calls.some((call) => call.includes('hash_foreign_live_1')),
    ).toBe(false);
    const entitlement = env.__db
      .prepare(`SELECT managed_credential_ref, discord_issue_status FROM openrouter_entitlements WHERE installation_id = ?`)
      .get(installationId) as Record<string, string>;
    expect(entitlement).toMatchObject({
      managed_credential_ref: 'hash_foreign_live_1',
      discord_issue_status: 'delivery_pending',
    });
  });

  it('rejects operation-bearing QQ assertions without an installation', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(NOW_ISO));

    const env = createTestBrokerEnv();
    const qqIdentity = 'qq-openid-op-binding-required';
    const key = await crypto.subtle.importKey(
      'raw',
      new TextEncoder().encode(env.QQ_AUTH_HMAC_PSK),
      { name: 'HMAC', hash: 'SHA-256' },
      false,
      ['sign'],
    );
    const signature = await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(qqIdentity));
    const credential = Array.from(new Uint8Array(signature), (value) =>
      value.toString(16).padStart(2, '0'),
    ).join('');
    const response = await app.request(
      QQ_AUTH_ASSERT_URL,
      {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          qq_identity: qqIdentity,
          credential,
          asserted_at: NOW_ISO,
          delivery_ack_supported: true,
          operation_id: buildManagedOperationId(),
          resume_token: buildManagedOperationResumeToken(),
        }),
      },
      env,
    );
    expect(response.status).toBe(400);
  });

  it('rejects status queries bound to a different installation', async () => {
    const env = createTestBrokerEnv();
    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    await createManagedOperation(env.BROKER_DB, {
      operationId,
      resumeTokenHash: await hashManagedOperationResumeToken(resumeToken),
      issueSource: 'discord',
      subjectRef: 'ph-discord-user-v1_resume_binding',
      installationId: 'install-resume-binding',
      devicePublicKey: 'device-resume-binding',
      now: new Date(),
    });

    const response = await postStatus(env, {
      operation_id: operationId,
      resume_token: resumeToken,
      installation_id: 'install-resume-binding-other',
    });
    expect(response.status).toBe(404);
  });
});
