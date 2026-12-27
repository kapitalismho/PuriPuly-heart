import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { createManagedKeyDelivery, listStalePendingManagedKeyDeliveries } from '../src/managed-key-delivery';
import { handleScheduled, reconcileStaleManagedKeyDeliveries } from '../src/scheduled';
import { updateAbuseControls } from './test-support/abuse-controls';
import { normalizedErrorEnvelope } from './test-support/errors';
import { ACK_PATH, controlledProvider, workerPost } from './test-support/managed-recovery';
import { createTestBrokerEnv, seedRequestEvent, type TestBrokerEnv } from './test-support/sqlite-d1';

const ISSUED_AT = '2026-07-05T00:00:00.000Z';
const KEY = 'key-delivered';
const minutesLater = (minutes: number) => new Date(Date.parse(ISSUED_AT) + minutes * 60_000);

type Source = 'discord' | 'qq';

beforeEach(() => { vi.useFakeTimers({ toFake: ['Date'] }); vi.setSystemTime(minutesLater(1)); });
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

async function deliver(env: TestBrokerEnv, source: Source, status = 'delivery_pending') {
  const db = env.__db;
  const deliveredAt = status === 'active' ? ISSUED_AT : null;
  if (source === 'discord') {
    db.exec(`INSERT INTO installations (installation_id, device_public_key, app_version) VALUES ('installation', 'device', '1.0.0')`);
    db.prepare(`INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
      VALUES ('ph-discord-user-v1_owner', 'installation', 'issuing', ?, ?)`).run(ISSUED_AT, ISSUED_AT);
    db.prepare(`INSERT INTO openrouter_entitlements (installation_id, status, budget_usd, managed_credential_ref, issued_at, expires_at,
        discord_user_ref, discord_issue_status, discord_issue_reserved_at, discord_issue_delivered_at)
      VALUES ('installation', ?, 0.07, ?, ?, '2026-10-05T00:00:00.000Z', 'ph-discord-user-v1_owner', ?, ?, ?)`)
      .run(status === 'active' ? 'active' : 'pending_release', KEY, ISSUED_AT, status, ISSUED_AT, deliveredAt);
  } else {
    db.prepare(`INSERT INTO qq_managed_entitlements (qq_subject_ref, status, issue_ref, managed_credential_ref, budget_usd, reserved_at,
        issued_at, expires_at, delivered_at) VALUES ('ph-qq-subject-v1_owner', ?, 'issue', ?, 0.07, ?, ?, '2026-10-05T00:00:00.000Z', ?)`)
      .run(status, KEY, ISSUED_AT, ISSUED_AT, deliveredAt);
  }
  const delivery = await createManagedKeyDelivery(env.BROKER_DB, {
    issueSource: source, subjectRef: source === 'discord' ? 'ph-discord-user-v1_owner' : 'ph-qq-subject-v1_owner',
    installationId: source === 'discord' ? 'installation' : null, managedCredentialRef: KEY,
    createdAt: new Date(ISSUED_AT), expiresAt: minutesLater(15),
  });
  return { delivery_id: delivery.deliveryId, managed_credential_ref: KEY, delivery_ack_token: delivery.deliveryAckToken };
}

const states = (env: TestBrokerEnv) => ({
  owner: env.__db.prepare('SELECT status FROM managed_entitlements').get()?.status,
  delivery: env.__db.prepare('SELECT status FROM managed_key_deliveries').get()?.status,
  successes: env.__db.prepare('SELECT COUNT(*) AS n FROM broker_issue_success_events').get()?.n,
});

describe('managed key acknowledgement', () => {
  it('explains a wrong acknowledgement without repeating its token and leaves the delivery open', async () => {
    const env = createTestBrokerEnv();
    const ack = await deliver(env, 'qq');
    env.__db.exec('DELETE FROM qq_managed_entitlements');

    for (const [change, status, subcode] of [
      [{}, 409, 'delivery_ack_failed'],
      [{ managed_credential_ref: 'other-key' }, 409, 'delivery_ack_mismatched'],
      [{ delivery_ack_token: '' }, 400, 'delivery_ack_malformed'],
      [{ delivery_ack_token: '!!!not-base64!!!' }, 404, 'delivery_ack_invalid'],
    ] as const) {
      const refused = await workerPost(env, ACK_PATH, { ...ack, ...change });
      expect(refused.status).toBe(status);
      expect(await refused.json()).toMatchObject({ error: { subcode } });
    }
    const invalid = await workerPost(env, ACK_PATH, { ...ack, delivery_ack_token: 'wrong-token' });
    expect(await invalid.json()).toEqual(normalizedErrorEnvelope({
      code: 'invalid_request', class: 'terminal', subcode: 'delivery_ack_invalid', message: 'delivery acknowledgement is invalid',
    }));
    expect(states(env).delivery).toBe('pending');
  });

  it.each(['', 'secret'])('limits acknowledgements of one address, stored with network secret "%s"', async (secret) => {
    const env = createTestBrokerEnv();
    env.NETWORK_IDENTITY_HMAC_SECRET = secret;
    updateAbuseControls(env, (controls) => { controls.managedKeyDeliveryAckIp.maxRequests = 1; });
    const ack = { delivery_id: 'ph-delivery-v1_unknown', managed_credential_ref: KEY, delivery_ack_token: 'wrong-token' };

    expect((await workerPost(env, ACK_PATH, ack)).status).toBe(404);
    const limited = await workerPost(env, ACK_PATH, ack);

    expect(limited.status).toBe(429);
    expect(await limited.json()).toMatchObject({ error: { code: 'rate_limited', class: 'retryable', subcode: 'delivery_ack_rate_limited' } });
    expect(env.__db.prepare('SELECT COUNT(*) AS n FROM broker_request_events WHERE ip_digest IS NULL').get()?.n).toBe(secret ? 0 : 2);
  });

  it.each(['discord', 'qq'] as const)('activates a %s key with its record or not at all, and only once', async (source) => {
    let failing = true;
    const env = createTestBrokerEnv({
      beforeRun: ({ sql }) => {
        if (failing && sql.includes(`SET status = 'acknowledged'`)) throw new Error('storage is unavailable');
      },
    });
    const ack = await deliver(env, source);

    expect((await workerPost(env, ACK_PATH, ack)).status).toBe(409);
    expect(states(env)).toEqual({ owner: 'delivery_pending', delivery: 'pending', successes: 0 });

    failing = false;
    const answers = await Promise.all([workerPost(env, ACK_PATH, ack), workerPost(env, ACK_PATH, ack)]);
    const statuses = await Promise.all(answers.map(async (answer) => (await answer.json() as { status: string }).status));
    expect(statuses.sort()).toEqual(['acknowledged', 'already_acknowledged']);
    expect(states(env)).toEqual({ owner: 'active', delivery: 'acknowledged', successes: 1 });
  });
});

describe('deliveries left without an operation', () => {
  function provide() {
    const provider = controlledProvider();
    vi.stubGlobal('fetch', provider.fetchImpl);
    provider.keys.set(KEY, { hash: KEY, name: 'left', limit: 0.07, disabled: false });
    return { provider, alerts: () => provider.calls.filter(({ url }) => url.endsWith('/immediate-alert')).map(({ body }) => JSON.stringify(body)) };
  }

  it('lists due and unreconciled deliveries together without scanning settled history', async () => {
    let listing = { sql: '', params: [] as (string | number | bigint | null)[] };
    const env = createTestBrokerEnv({ afterAll: ({ sql, params }) => { listing = { sql, params }; } });
    const insert = (
      id: string,
      delivery: { status: string; expiresAt: string; failedAt?: string; reason?: string },
      operation?: { state: string; outcome: 'created' | 'cleaned' },
    ) => {
      const operationId = operation ? `ph-mop-v1_${id}` : null;
      const hash = Buffer.from(id).toString('hex').padEnd(64, '0');
      if (operation) {
        env.__db.prepare(
          `INSERT INTO managed_operations (operation_id, issue_source, subject_ref, state, attempt_count, current_attempt_index,
             resume_token_hash, auth_expires_at, failure_reason, client_action)
           VALUES (?, 'qq', 'subject', ?, 1, 1, ?, '2026-07-05T01:00:00.000Z', ?, 'wait')`,
        ).run(operationId, operation.state, `ph-mop-resume-v1_${hash}`, operation.state === 'FAILED' ? 'authorization_expired' : null);
        env.__db.prepare(
          `INSERT INTO managed_operation_attempts (operation_id, attempt_index, provider_key_name, outcome, legacy_cleanup_state)
           VALUES (?, 1, ?, ?, 'resolved')`,
        ).run(operationId, id, operation.outcome);
      }
      env.__db.prepare(
        `INSERT INTO managed_key_deliveries (delivery_id, issue_source, managed_credential_ref, ack_token_hash, status, created_at,
           expires_at, acknowledged_at, failed_at, failure_reason, operation_id, attempt_index)
         VALUES (?, 'qq', ?, ?, ?, '2026-07-04T00:00:00.000Z', ?, ?, ?, ?, ?, ?)`,
      ).run(
        id, `ref-${id}`, `ph-delivery-ack-token-v1_${hash}`, delivery.status, delivery.expiresAt,
        delivery.status === 'acknowledged' ? delivery.expiresAt : null, delivery.failedAt ?? null, delivery.reason ?? null,
        operationId, operation ? 1 : null,
      );
    };
    const claimed = 'stale_delivery_cleanup_claimed';
    insert('ack-active', { status: 'acknowledged', expiresAt: '2026-07-04T00:01:00.000Z' }, { state: 'ACTIVE', outcome: 'created' });
    insert('cleaned', { status: 'expired', expiresAt: '2026-07-04T00:01:00.000Z', failedAt: '2026-07-04T00:02:00.000Z', reason: 'photo_access_revoked' }, { state: 'FAILED', outcome: 'cleaned' });
    insert('fresh', { status: 'pending', expiresAt: '2026-07-05T00:30:00.000Z' });
    insert('claim-held', { status: 'expired', expiresAt: '2026-07-04T00:01:00.000Z', failedAt: '2026-07-05T00:09:00.000Z', reason: claimed });
    insert('retry-later', { status: 'cleanup_required', expiresAt: '2026-07-04T00:01:00.000Z', failedAt: '2026-07-05T00:00:00.000Z' });
    insert('ack-pending', { status: 'acknowledged', expiresAt: '2026-07-05T00:04:00.000Z' }, { state: 'DELIVERY_PENDING', outcome: 'created' });
    insert('ack-failed', { status: 'acknowledged', expiresAt: '2026-07-05T00:03:00.000Z' }, { state: 'FAILED', outcome: 'created' });
    insert('expired-pending', { status: 'pending', expiresAt: '2026-07-05T00:01:00.000Z' });
    insert('claim-abandoned', { status: 'expired', expiresAt: '2026-07-04T00:01:00.000Z', failedAt: '2026-07-04T23:40:00.000Z', reason: claimed });
    insert('retry-due', { status: 'cleanup_required', expiresAt: '2026-07-04T00:01:00.000Z', failedAt: '2026-07-04T18:00:00.000Z' });

    const now = new Date('2026-07-05T00:10:00.000Z');
    const due = ['retry-due', 'claim-abandoned', 'expired-pending', 'ack-failed', 'ack-pending'];
    const list = async (limit: number) =>
      (await listStalePendingManagedKeyDeliveries(env.BROKER_DB, { now, limit })).map((row) => row.delivery_id);
    expect(await list(10)).toEqual(due);
    expect(await list(4)).toEqual(due.slice(0, 4));

    const plan = (env.__db.prepare(`EXPLAIN QUERY PLAN ${listing.sql}`).all(...listing.params) as Array<{ detail: string }>)
      .map(({ detail }) => detail);
    expect(plan.filter((detail) => /^SCAN (?!candidate$)/u.test(detail))).toEqual([]);
    expect(plan).toContainEqual(expect.stringContaining('idx_managed_operations_failed_unsettled'));
    expect(plan).toContainEqual(expect.stringContaining('idx_managed_key_deliveries_cleanup_claimed'));
  });

  it.each(['discord', 'qq'] as const)('locks the %s account and alerts while its unused key remains, and frees it afterwards', async (source) => {
    const env = createTestBrokerEnv();
    const { provider, alerts } = provide();
    await deliver(env, source);

    provider.failCleanup = true;
    expect(await reconcileStaleManagedKeyDeliveries(env, minutesLater(16))).toEqual({ expired: 0, cleanupRequired: 1 });
    expect(states(env)).toMatchObject({ owner: 'cleanup_required', delivery: 'cleanup_required' });
    expect(alerts()).toEqual([expect.stringMatching(/Broker managed-key cleanup incident.*stale_delivery/)]);

    provider.failCleanup = false;
    expect(await reconcileStaleManagedKeyDeliveries(env, minutesLater(16 + 6 * 60))).toEqual({ expired: 1, cleanupRequired: 0 });
    expect(provider.keys.size).toBe(0);
    expect(states(env)).toMatchObject({ owner: undefined, delivery: 'expired' });
  });

  it('keeps a key whose account already uses it', async () => {
    const env = createTestBrokerEnv();
    const { provider } = provide();
    await deliver(env, 'qq', 'active');

    expect(await reconcileStaleManagedKeyDeliveries(env, minutesLater(16))).toEqual({ expired: 0, cleanupRequired: 0 });

    expect(provider.keys.has(KEY)).toBe(true);
  });

  it('cleans a key in one run at a time and ignores a run that was replaced', async () => {
    const env = createTestBrokerEnv();
    const { provider, alerts } = provide();
    await deliver(env, 'qq');
    const stalled = provider.gateCleanup();
    const first = reconcileStaleManagedKeyDeliveries(env, minutesLater(16));
    await stalled.entered;
    expect(await reconcileStaleManagedKeyDeliveries(env, minutesLater(31))).toEqual({ expired: 0, cleanupRequired: 0 });

    provider.failCleanup = true;
    const next = provider.gateCleanup();
    const second = reconcileStaleManagedKeyDeliveries(env, minutesLater(33));
    await next.entered;
    stalled.release();
    expect(await first).toEqual({ expired: 0, cleanupRequired: 0 });
    expect(states(env)).toMatchObject({ owner: 'delivery_pending', delivery: 'expired' });
    expect(alerts()).toEqual([]);

    next.release();
    expect(await second).toEqual({ expired: 0, cleanupRequired: 1 });
    expect(states(env)).toMatchObject({ owner: 'cleanup_required', delivery: 'cleanup_required' });
  });

  it('alerts when the lock cannot be stored, still finishes the hour, and retries after the claim ends', async () => {
    let failing = true;
    const env = createTestBrokerEnv({
      beforeRun: ({ sql }) => {
        if (failing && sql.includes('UPDATE managed_entitlements') && sql.includes(`SET status = 'cleanup_required'`)) throw new Error('storage is unavailable');
      },
    });
    const { provider, alerts } = provide();
    provider.failCleanup = true;
    await deliver(env, 'qq');
    await seedRequestEvent(env, { endpoint: 'POST /v1/auth/qq/assert', ip: '203.0.113.210', observedAt: '2025-01-01T00:00:00.000Z' });
    const hour = new Date('2026-07-06T01:00:00.000Z');

    await expect(handleScheduled({ scheduledTime: hour.getTime() }, env, {})).rejects.toThrow('storage is unavailable');

    expect(alerts()).toEqual([expect.stringContaining('cleanup_required state could not be confirmed')]);
    expect(env.__db.prepare('SELECT status FROM broker_daily_summary_deliveries').all()).toEqual([{ status: 'delivered' }]);
    expect(env.__db.prepare('SELECT COUNT(*) AS n FROM broker_request_events').get()?.n).toBe(0);
    expect(states(env)).toMatchObject({ owner: 'delivery_pending', delivery: 'expired' });

    failing = false;
    expect(await reconcileStaleManagedKeyDeliveries(env, new Date(hour.getTime() + 15 * 60_000))).toEqual({ expired: 0, cleanupRequired: 0 });
    expect(await reconcileStaleManagedKeyDeliveries(env, new Date(hour.getTime() + 16 * 60_000))).toEqual({ expired: 0, cleanupRequired: 1 });
    expect(states(env)).toMatchObject({ owner: 'cleanup_required', delivery: 'cleanup_required' });
  });
});
