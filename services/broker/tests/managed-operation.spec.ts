import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  bindOperationForIssue, createManagedOperation, hashManagedOperationResumeToken, listManagedOperationAttempts,
  providerKeyNameForOperationAttempt, sweepStaleManagedOperations,
} from '../src/managed-operation';
import { insertSubjectHook, insertVelocityCapHook, updateAbuseControls, updateAbuseRuntimeState } from './test-support/abuse-controls';
import { createDeviceKeyPair, signCanonicalDiscordIssueRequest } from './test-support/installation-proof';
import { buildManagedOperationId, buildManagedOperationResumeToken } from './test-support/managed-operation';
import { ACK_PATH, RESUME_PATH, STATUS_PATH, controlledProvider, seedRecoverableOperation, workerPost } from './test-support/managed-recovery';
import { readBrokerMigrationSql } from './test-support/migrations';
import { createTestBrokerEnv, seedRequestEvent, type TestBrokerEnv } from './test-support/sqlite-d1';
import { postDiscordIssue, postDiscordStart } from './test-support/trial-api';

const NOW = new Date('2026-09-01T10:00:00.000Z');

beforeEach(() => { vi.useFakeTimers({ toFake: ['Date'] }); vi.setSystemTime(NOW); });
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

function provide() {
  const provider = controlledProvider();
  vi.stubGlobal('fetch', provider.fetchImpl);
  return provider;
}

const readsState = (env: TestBrokerEnv) =>
  env.__db.prepare('SELECT state, client_action, attempt_count FROM managed_operations').get();

describe('operation requests', () => {
  const owner = {
    issueSource: 'discord', subjectRef: 'ph-discord-user-v1_owner', installationId: 'installation', devicePublicKey: 'device',
  } as const;

  async function createOperation(env: TestBrokerEnv) {
    const operationId = buildManagedOperationId();
    const resumeToken = buildManagedOperationResumeToken();
    await createManagedOperation(env.BROKER_DB, {
      ...owner, operationId, resumeTokenHash: await hashManagedOperationResumeToken(resumeToken), now: NOW,
    });
    return { operation_id: operationId, resume_token: resumeToken, installation_id: owner.installationId };
  }

  it('answers only the holder of the token on the same installation, account and device', async () => {
    const env = createTestBrokerEnv();
    env.__db.exec(`INSERT INTO installations (installation_id, device_public_key, app_version) VALUES ('installation', 'device', '1.2.3')`);
    const authority = await createOperation(env);

    for (const path of [STATUS_PATH, RESUME_PATH]) {
      expect((await workerPost(env, path, { ...authority, resume_token: 'wrong-token' })).status).toBe(404);
      expect((await workerPost(env, path, { ...authority, installation_id: 'other' })).status).toBe(404);
    }
    const issue = { ...owner, operationId: authority.operation_id, resumeToken: authority.resume_token, now: NOW };
    for (const other of [
      { resumeToken: 'wrong-token' }, { issueSource: 'qq' }, { subjectRef: 'ph-discord-user-v1_other' }, { installationId: 'other' },
      { devicePublicKey: 'other' },
    ] as const) {
      expect(await bindOperationForIssue(env.BROKER_DB, { ...issue, ...other })).toMatchObject({ status: 'invalid' });
    }
    expect(await bindOperationForIssue(env.BROKER_DB, issue)).toMatchObject({ status: 'proceed' });
  });

  it('stores the resume token and a post-quantum device key as the hashes earlier Workers stored', async () => {
    const env = createTestBrokerEnv();

    const { operation } = await createManagedOperation(env.BROKER_DB, {
      ...owner, devicePublicKey: 'ml-dsa-44:device', operationId: buildManagedOperationId(),
      resumeTokenHash: await hashManagedOperationResumeToken('resume-token'), now: NOW,
    });

    expect(operation).toMatchObject({
      device_public_key: 'ph-mop-key-v1:18kSgL-2dlfrpO7qNK4Rc9rh057KPmeG3TgoM0Kirvo',
      resume_token_hash: 'ph-mop-resume-v1_32ce59eedd0e907fce82326a11e42a4d64ccafd7b9127c8abc5eda9217833cef',
    });
  });

  it('describes an operation and ends one that has nothing to resume', async () => {
    const env = createTestBrokerEnv();
    const authority = await createOperation(env);

    const status = await workerPost(env, STATUS_PATH, authority);
    expect(status.status).toBe(200);
    expect(await status.json()).toMatchObject({
      ok: true, operation_id: authority.operation_id, issue_source: 'discord', state: 'AUTHENTICATED', client_action: 'wait',
      failure_reason: null, attempt_count: 0, attempts: [], delivery: null,
    });
    const resume = await workerPost(env, RESUME_PATH, authority);
    expect(resume.status).toBe(200);
    expect(await resume.json()).toMatchObject({
      ok: true, code: 'resume_issuance_unavailable', state: 'FAILED', client_action: 'action_required',
      failure_reason: 'terminal_provider_failure',
    });
  });

  it.each([
    ['resume', RESUME_PATH, 'managedOperationResumeInstallation', 'secret'],
    ['status', STATUS_PATH, 'managedOperationStatusInstallation', 'secret'],
    ['status without a network secret', STATUS_PATH, 'managedOperationStatusIp', ''],
  ] as const)('limits %s requests', async (_name, path, limit, secret) => {
    const env = createTestBrokerEnv();
    env.NETWORK_IDENTITY_HMAC_SECRET = secret;
    updateAbuseControls(env, (controls) => { controls[limit].maxRequests = 1; });
    const authority = await createOperation(env);

    expect((await workerPost(env, path, authority)).status).toBe(200);
    const limited = await workerPost(env, path, authority);

    expect(limited.status).toBe(429);
    expect(await limited.json()).toMatchObject({ ok: false, code: 'rate_limited', retry_after_ms: expect.any(Number) });
  });
});

it('records how long each stage of an issue took', async () => {
  const env = createTestBrokerEnv();
  const provider = controlledProvider();
  vi.stubGlobal('fetch', async (input: string | URL, init?: RequestInit) => {
    const { hostname, pathname } = new URL(String(input));
    const elapse = (milliseconds: number) => vi.setSystemTime(Date.now() + milliseconds);
    if (hostname === 'discord.com' && pathname.endsWith('/token')) {
      elapse(1_000);
      return Response.json({ access_token: 'discord-token', token_type: 'Bearer' });
    }
    if (hostname === 'discord.com') {
      elapse(200);
      return Response.json({ id: '175928847299117063', verified: true });
    }
    elapse(pathname.includes('/guardrails/') ? 5_000 : 3_000);
    return provider.fetchImpl(input, init);
  });
  const { devicePublicKey, privateKey } = await createDeviceKeyPair();
  const installation = { installation_id: 'installation', device_public_key: devicePublicKey, app_version: '1.2.3' };
  const redirect_uri = 'http://127.0.0.1:62187/discord/callback';
  const started = await (await postDiscordStart(env, { ...installation, redirect_uri })).json() as
    { authorization_url: string; issue_nonce: string; fingerprint_salt_version: number };
  const signed = await signCanonicalDiscordIssueRequest(privateKey, {
    ...installation, redirect_uri, state: new URL(started.authorization_url).searchParams.get('state')!, code: 'discord-code',
    hardware_hash: 'hardware', hardware_hash_salt_version: started.fingerprint_salt_version, reason: 'llm_start', budget_usd: 0.07,
    model: 'google/gemma-4-26b-a4b-it', issue_nonce: started.issue_nonce, signed_at: NOW.toISOString(),
  });
  const operationId = buildManagedOperationId();
  const background: Promise<unknown>[] = [];

  const issued = await postDiscordIssue(
    env, { ...signed, delivery_ack_supported: true, operation_id: operationId, resume_token: buildManagedOperationResumeToken() },
    { executionCtx: { props: {}, passThroughOnException() {}, waitUntil: (promise) => { background.push(promise); } } },
  );
  await Promise.all(background);

  expect(issued.status).toBe(200);
  const records = env.__db.prepare(`SELECT payload_json FROM broker_abuse_runtime_audit
    WHERE event_kind = 'managed_issue_timing' AND reason = 'discord_issue'`).all();
  expect(records.map(({ payload_json }) => JSON.parse(String(payload_json)))).toEqual([{
    operation_id: operationId, status: 200, total_ms: 9_200,
    stages: {
      preflight: 0, discord_token: 1_000, discord_user: 200, reserve: 0, create_key: 3_000, record_key: 0, assign_guardrail: 5_000, delivery: 0,
    },
  }]);
});

describe('resume rules', () => {
  it.each(['discord', 'qq'] as const)('returns the attempt of a %s resume that the brake or a storage error stops', async (source) => {
    const env = createTestBrokerEnv();
    const provider = provide();
    const { authority } = await seedRecoverableOperation(env, source, NOW);
    const ready = { state: 'RETRY_READY', client_action: 'retry_authorized', attempt_count: 1 };
    updateAbuseRuntimeState(env, (state) => { state.brake.active = true; state.brake.reason = 'manual'; });

    const braked = await workerPost(env, RESUME_PATH, authority);
    expect(braked.status).toBe(503);
    expect(await braked.json()).toMatchObject({ error: { code: 'issuance_suspended', class: 'retryable' } });
    expect(readsState(env)).toEqual(ready);

    updateAbuseRuntimeState(env, (state) => { state.brake.active = false; });
    env.__db.exec(`CREATE TRIGGER fails BEFORE INSERT ON managed_entitlements BEGIN SELECT RAISE(ABORT, 'storage is unavailable'); END`);
    expect(await (await workerPost(env, RESUME_PATH, authority)).json()).not.toHaveProperty('openrouter_api_key');
    expect(readsState(env)).toEqual(ready);
    expect(provider.creates).toBe(0);

    env.__db.exec('DROP TRIGGER fails');
    expect(await (await workerPost(env, RESUME_PATH, authority)).json()).toHaveProperty('openrouter_api_key');
    expect(readsState(env)).toMatchObject({ state: 'DELIVERY_PENDING', attempt_count: 2 });
  });

  it('frees the QQ account when a resume loses the reply that its creation started', async () => {
    const env = createTestBrokerEnv();
    const provider = provide();
    const { authority } = await seedRecoverableOperation(env, 'qq', NOW);
    const batch = env.BROKER_DB.batch.bind(env.BROKER_DB);
    const lost = vi.spyOn(env.BROKER_DB, 'batch').mockImplementation(async (statements) => {
      const results = await batch(statements);
      if (!env.__db.prepare('SELECT 1 FROM managed_entitlements WHERE creation_started_at IS NOT NULL').get()) return results as never;
      lost.mockRestore();
      throw new Error('the reply was lost');
    });

    expect(await (await workerPost(env, RESUME_PATH, authority)).json()).toMatchObject({ state: 'RETRY_READY' });

    expect(provider.creates).toBe(0);
    expect(env.__db.prepare('SELECT 1 FROM managed_entitlements').get()).toBeUndefined();
    expect(await (await workerPost(env, RESUME_PATH, authority)).json()).toHaveProperty('openrouter_api_key');
  });

  it('applies current hooks to a Discord resume without counting recovery requests', async () => {
    const env = createTestBrokerEnv();
    const provider = provide();
    const { authority, installationId } = await seedRecoverableOperation(env, 'discord', NOW);
    const subject = { subject_type: 'installation_id', subject_value: installationId! } as const;
    insertSubjectHook(env, { ...subject, hook_kind: 'denylist', outcome_code: 'trial_not_eligible', outcome_class: 'terminal' });

    const denied = await workerPost(env, RESUME_PATH, authority);
    expect(denied.status).toBe(409);
    expect(await denied.json()).toMatchObject({ error: { code: 'trial_not_eligible' } });

    env.__db.exec('DELETE FROM broker_abuse_subject_hooks');
    insertVelocityCapHook(env, { ...subject, max_requests: 1, window_minutes: 60, outcome_code: 'rate_limited', outcome_class: 'retryable' });
    for (const minute of [1, 2]) {
      await seedRequestEvent(env, { endpoint: 'POST /v1/auth/discord/start', installationId, observedAt: new Date(NOW.getTime() - minute * 60_000).toISOString() });
    }
    const limited = await workerPost(env, RESUME_PATH, authority);
    expect(limited.status).toBe(429);
    expect(await limited.json()).toMatchObject({ error: { code: 'rate_limited' } });
    expect(provider.creates).toBe(0);
    expect(readsState(env)).toMatchObject({ state: 'RETRY_READY', attempt_count: 1 });

    env.__db.exec(`DELETE FROM broker_request_events WHERE endpoint = 'POST /v1/auth/discord/start'`);
    expect(await (await workerPost(env, RESUME_PATH, authority)).json()).toHaveProperty('openrouter_api_key');
  });

  it('resumes a Discord operation only while its installation keeps the same device key', async () => {
    const env = createTestBrokerEnv();
    const provider = provide();
    const { authority, operation } = await seedRecoverableOperation(env, 'discord', NOW);
    const bind = env.__db.prepare('UPDATE installations SET device_public_key = ?');
    bind.run((await createDeviceKeyPair('ed25519')).devicePublicKey);

    const blocked = await workerPost(env, RESUME_PATH, authority);
    expect(blocked.status).toBe(409);
    expect(await blocked.json()).toMatchObject({ ok: false, code: 'invalid_request', message: 'operation installation binding changed' });
    expect(provider.creates).toBe(0);

    bind.run(operation.device_public_key);
    expect(await (await workerPost(env, RESUME_PATH, authority)).json()).toHaveProperty('openrouter_api_key');
  });

  it('ends a Discord operation whose computer another account took', async () => {
    const env = createTestBrokerEnv();
    const provider = provide();
    const { authority, installationId } = await seedRecoverableOperation(env, 'discord', NOW);
    env.__db.prepare(`INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
      VALUES ('ph-discord-user-v1_other', ?, 'issuing', ?, ?)`).run(installationId, NOW.toISOString(), NOW.toISOString());
    env.__db.prepare(`INSERT INTO openrouter_entitlements
      (installation_id, status, budget_usd, discord_user_ref, discord_issue_status, discord_issue_reserved_at)
      VALUES (?, 'pending_release', 0.07, 'ph-discord-user-v1_other', 'issuing', ?)`).run(installationId, NOW.toISOString());

    const refused = await workerPost(env, RESUME_PATH, authority);

    expect(refused.status).toBe(409);
    expect(await refused.json()).toMatchObject({ error: { subcode: 'installation_binding_mismatch' } });
    expect(readsState(env)).toMatchObject({ state: 'FAILED', client_action: 'action_required' });
    expect(provider.creates).toBe(0);
  });

  it('activates a key acknowledged in time after its authorization expired', async () => {
    const env = createTestBrokerEnv();
    provide();
    const { authority } = await seedRecoverableOperation(env, 'qq', NOW);
    vi.setSystemTime(new Date(NOW.getTime() + 50 * 60_000));
    const { delivery_id, managed_credential_ref, delivery_ack_token } =
      await (await workerPost(env, RESUME_PATH, authority)).json() as Record<string, string>;
    vi.setSystemTime(new Date(NOW.getTime() + 61 * 60_000));
    await sweepStaleManagedOperations(env, new Date());
    expect(readsState(env)).toMatchObject({ state: 'FAILED' });

    expect((await workerPost(env, ACK_PATH, { delivery_id, managed_credential_ref, delivery_ack_token })).status).toBe(200);

    expect(readsState(env)).toMatchObject({ state: 'ACTIVE', client_action: 'wait' });
  });

  it('ends a QQ operation of a revoked account', async () => {
    const env = createTestBrokerEnv();
    const provider = provide();
    const { authority, subjectRef } = await seedRecoverableOperation(env, 'qq', NOW);
    env.__db.prepare(`INSERT INTO qq_managed_entitlements (qq_subject_ref, status, issue_ref, budget_usd, reserved_at)
      VALUES (?, 'revoked', 'revoked', 0.07, ?)`).run(subjectRef, NOW.toISOString());

    for (const _request of [1, 2]) {
      expect(await (await workerPost(env, RESUME_PATH, authority)).json())
        .toMatchObject({ state: 'FAILED', client_action: 'action_required', failure_reason: 'terminal_provider_failure' });
    }
    expect(provider.creates).toBe(0);
  });

  it('keeps a revoked Discord account locked while cleaning its key', async () => {
    const env = createTestBrokerEnv();
    const provider = provide();
    const { authority, subjectRef, installationId, hash, keyName } = await seedRecoverableOperation(env, 'discord', NOW);
    env.__db.prepare(`INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
      VALUES (?, ?, 'issuing', ?, ?)`).run(subjectRef, installationId, NOW.toISOString(), NOW.toISOString());
    env.__db.prepare(`INSERT INTO openrouter_entitlements
      (installation_id, status, budget_usd, managed_credential_ref, discord_user_ref, discord_issue_status, discord_issue_reserved_at)
      VALUES (?, 'revoked', 0.07, ?, ?, 'delivery_pending', ?)`).run(installationId, hash, subjectRef, NOW.toISOString());
    provider.keys.set(hash, { hash, name: keyName, limit: 0.07, disabled: false });

    const refused = await workerPost(env, RESUME_PATH, authority);

    expect(refused.status).toBe(409);
    expect(await refused.json()).toMatchObject({ error: { code: 'trial_not_eligible', class: 'terminal', subcode: 'discord_lifetime_used' } });
    expect(readsState(env)).toMatchObject({ state: 'FAILED', client_action: 'action_required' });
    expect(provider.keys.size).toBe(0);
    expect(provider.creates).toBe(0);
    expect(env.__db.prepare('SELECT revoked, managed_credential_ref FROM managed_entitlements').get()).toEqual({ revoked: 1, managed_credential_ref: hash });
  });
});

describe('sweep of stored operations', () => {
  it('reads neither settled operations nor settled attempts', async () => {
    const statements: Array<{ sql: string; params: (string | number | bigint | null)[] }> = [];
    const env = createTestBrokerEnv({
      beforeRun: ({ sql, params }) => { statements.push({ sql, params }); },
      afterAll: ({ sql, params }) => { statements.push({ sql, params }); },
    });
    await sweepStaleManagedOperations(env, NOW);

    const plan = (fragment: string) => {
      const { sql, params } = statements.find((statement) => statement.sql.includes(fragment))!;
      return (env.__db.prepare(`EXPLAIN QUERY PLAN ${sql}`).all(...params) as Array<{ detail: string }>).map(({ detail }) => detail);
    };
    expect(plan("legacy_cleanup_state = 'unclassified'")).toContain('SCAN managed_operation_attempts USING INDEX idx_managed_attempt_create_pending');
    expect(plan('SET cleanup_settled = 1')).toContainEqual(expect.stringContaining('idx_managed_operations_failed_unsettled'));
    const due = plan('AS cleanup_attempt_id');
    expect(due).toContainEqual(expect.stringContaining('idx_managed_operations_failed_unsettled'));
    expect(due.filter((detail) => detail.includes('idx_managed_attempt_legacy_cleanup'))).toHaveLength(1);
    expect(due.filter((detail) => detail.startsWith('SCAN'))).toEqual([]);
  });

  it.each(['migration', 'sweep'] as const)('settles only failed operations with nothing left to clean or activate during %s', async (via) => {
    const env = createTestBrokerEnv(via === 'migration' ? { throughMigration: '0032_installation_key_rotation.sql' } : {});
    const seed = (id: string, attempt: { outcome: string; inFlight?: number } | null, index = 1, acknowledged = false) => {
      const hash = Buffer.from(id).toString('hex').padEnd(64, '0');
      env.__db.prepare(
        `INSERT INTO managed_operations (operation_id, issue_source, subject_ref, installation_id, state, attempt_count, current_attempt_index,
           resume_token_hash, auth_expires_at, failure_reason, client_action)
         VALUES (?, 'qq', ?, 'installation', 'FAILED', ?, ?, ?, ?, 'authorization_expired', 'action_required')`,
      ).run(`ph-mop-v1_${id}`, id, index, index, `ph-mop-resume-v1_${hash}`, NOW.toISOString());
      if (attempt) {
        env.__db.prepare(
          `INSERT INTO managed_operation_attempts (operation_id, attempt_index, provider_key_name, outcome, create_in_flight, legacy_cleanup_state)
           VALUES (?, 1, ?, ?, ?, 'resolved')`,
        ).run(`ph-mop-v1_${id}`, id, attempt.outcome, attempt.inFlight ?? 0);
      }
      if (acknowledged) {
        env.__db.prepare(
          `INSERT INTO managed_key_deliveries (delivery_id, issue_source, managed_credential_ref, ack_token_hash, status, created_at, expires_at,
             acknowledged_at, operation_id, attempt_index) VALUES (?, 'qq', ?, ?, 'acknowledged', ?, ?, ?, ?, 1)`,
        ).run(id, id, `ph-delivery-ack-token-v1_${hash}`, ...Array(3).fill(NOW.toISOString()), `ph-mop-v1_${id}`);
      }
    };
    seed('cleaned', { outcome: 'cleaned' });
    seed('never-attempted', null, 0);
    seed('uncleaned', { outcome: 'unknown', inFlight: 1 });
    seed('late-create', { outcome: 'cleaned', inFlight: 1 });
    seed('missing-attempt', null);
    seed('superseded-only', { outcome: 'cleaned' }, 2);
    seed('acknowledged', { outcome: 'cleaned' }, 1, true);

    if (via === 'migration') env.__db.exec(readBrokerMigrationSql('0033_bound_scheduled_cleanup_scans.sql'));
    else {
      provide();
      await sweepStaleManagedOperations(env, NOW);
    }

    expect(env.__db.prepare('SELECT operation_id FROM managed_operations WHERE cleanup_settled = 1 ORDER BY operation_id').all())
      .toEqual([{ operation_id: 'ph-mop-v1_cleaned' }, { operation_id: 'ph-mop-v1_never-attempted' }]);
  });

  it('waits for the key of an attempt whose row is missing', async () => {
    const env = createTestBrokerEnv();
    const provider = provide();
    const { operationId, authority } = await seedRecoverableOperation(env, 'qq', NOW);
    env.__db.exec('DELETE FROM managed_operation_attempts');

    expect(await (await workerPost(env, RESUME_PATH, authority)).json()).toMatchObject({ state: 'CLEANUP_REQUIRED' });

    const name = providerKeyNameForOperationAttempt(operationId, 'qq', 1);
    provider.keys.set('found', { hash: 'found', name, limit: 0.07, disabled: false });
    expect(await (await workerPost(env, RESUME_PATH, authority)).json()).toHaveProperty('openrouter_api_key');
    expect(provider.keys.has('found')).toBe(false);
    expect(await listManagedOperationAttempts(env.BROKER_DB, operationId)).toMatchObject([
      { attempt_index: 1, provider_key_name: name, outcome: 'cleaned' }, { attempt_index: 2, outcome: 'created' },
    ]);
  });

  it('cleans the key of an unbound QQ operation without letting anyone resume it', async () => {
    const env = createTestBrokerEnv();
    const provider = provide();
    const { authority, hash, keyName } = await seedRecoverableOperation(env, 'qq', NOW, null);
    provider.keys.set(hash, { hash, name: keyName, limit: 0.07, disabled: false });

    for (const path of [STATUS_PATH, RESUME_PATH]) {
      expect(await (await workerPost(env, path, { ...authority, installation_id: 'other' })).json())
        .toMatchObject({ state: 'FAILED', client_action: 'action_required' });
    }
    expect(provider.creates).toBe(0);

    await sweepStaleManagedOperations(env, NOW);
    expect(provider.keys.size).toBe(0);
  });
});
