import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { MANAGED_CLEANUP_RETRY_MS } from '../src/managed-cleanup';
import { getManagedOperation, listManagedOperationAttempts, reconcileUnknownAttempt, sweepStaleManagedOperations } from '../src/managed-operation';
import { ACK_PATH, RESUME_PATH, controlledProvider, deferred, seedRecoverableOperation, workerPost } from './test-support/managed-recovery';
import { createTestBrokerEnv, type TestBrokerEnv } from './test-support/sqlite-d1';

const now = new Date('2026-10-17T10:00:00.000Z');

beforeEach(() => { vi.useFakeTimers({ toFake: ['Date'] }); vi.setSystemTime(now); });
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

function addOthers(provider: ReturnType<typeof controlledProvider>, count: number) {
  for (let index = 0; index < count; index++) {
    provider.keys.set(`other-${index}`, { hash: `other-${index}`, name: `other-${index}`, limit: 0.07, disabled: false });
  }
}

async function seedLostReply(env: TestBrokerEnv, inFlight = 1) {
  const seeded = await seedRecoverableOperation(env, 'qq', now);
  env.__db.prepare('UPDATE managed_operation_attempts SET managed_credential_ref = NULL, create_in_flight = ?').run(inFlight);
  return seeded;
}

const readAttempt = async (env: TestBrokerEnv, operationId: string) => (await listManagedOperationAttempts(env.BROKER_DB, operationId))[0];

it.each([['discord', 'resume'], ['qq', 'cron']] as const)('keeps a %s key acknowledged after a slow %s read the operation', async (source, reader) => {
  const gate = deferred();
  const entered = deferred();
  let armed = false;
  const hold = async (isRead: boolean) => {
    if (!armed || !isRead) return;
    armed = false;
    entered.resolve();
    await gate.promise;
  };
  const env = createTestBrokerEnv({
    afterFirst: ({ sql }) => hold(reader === 'resume' && sql === 'SELECT * FROM managed_operations WHERE operation_id = ?'),
    afterAll: ({ sql }) => hold(reader === 'cron' && sql.includes('FROM managed_operation_attempts attempt')),
  });
  const provider = controlledProvider();
  vi.stubGlobal('fetch', provider.fetchImpl);
  const seeded = await seedRecoverableOperation(env, source, now);
  provider.keys.set(seeded.hash, { hash: seeded.hash, name: seeded.keyName, limit: 0.07, disabled: false });
  armed = true;
  const slow = reader === 'resume' ? workerPost(env, RESUME_PATH, seeded.authority) : sweepStaleManagedOperations(env, now);
  await entered.promise;
  const { delivery_id, managed_credential_ref, delivery_ack_token } =
    await (await workerPost(env, RESUME_PATH, seeded.authority)).json() as Record<string, string>;
  expect((await workerPost(env, ACK_PATH, { delivery_id, managed_credential_ref, delivery_ack_token })).status).toBe(200);
  const calls = provider.calls.length;

  gate.resolve();
  await slow;

  expect(provider.calls).toHaveLength(calls);
  expect([...provider.keys.keys()]).toEqual([managed_credential_ref]);
  expect(await getManagedOperation(env.BROKER_DB, seeded.operationId)).toMatchObject({ state: 'ACTIVE', current_attempt_index: 2 });
});

it.each(['discord', 'qq'] as const)('keeps a %s key acknowledged just before a resume takes it back', async (source) => {
  let acknowledge: (() => Promise<Response>) | null = null;
  const env = createTestBrokerEnv({
    beforeRun: async ({ sql }) => {
      if (!acknowledge || !/UPDATE managed_key_deliveries\s+SET status = 'expired'/u.test(sql)) return;
      const arrives = acknowledge;
      acknowledge = null;
      expect((await arrives()).status).toBe(200);
    },
  });
  const provider = controlledProvider();
  vi.stubGlobal('fetch', provider.fetchImpl);
  const seeded = await seedRecoverableOperation(env, source, now);
  provider.keys.set(seeded.hash, { hash: seeded.hash, name: seeded.keyName, limit: 0.07, disabled: false });
  const { delivery_id, managed_credential_ref, delivery_ack_token } =
    await (await workerPost(env, RESUME_PATH, seeded.authority)).json() as Record<string, string>;
  const send = () => workerPost(env, ACK_PATH, { delivery_id, managed_credential_ref, delivery_ack_token });
  vi.setSystemTime(now.getTime() + 8_000);
  acknowledge = send;

  expect(await (await workerPost(env, RESUME_PATH, seeded.authority)).json()).toMatchObject({ state: 'ACTIVE' });

  expect(acknowledge).toBeNull();
  expect([...provider.keys.keys()]).toEqual([managed_credential_ref]);
  expect(await (await send()).json()).toEqual({ ok: true, status: 'already_acknowledged' });
});

it('never cleans an acknowledged key, even when the acknowledgement stopped before the operation was updated', async () => {
  const env = createTestBrokerEnv();
  const provider = controlledProvider();
  vi.stubGlobal('fetch', provider.fetchImpl);
  const { authority, operationId } = await seedRecoverableOperation(env, 'qq', now);
  const { delivery_id, managed_credential_ref, delivery_ack_token } =
    await (await workerPost(env, RESUME_PATH, authority)).json() as Record<string, string>;
  await workerPost(env, ACK_PATH, { delivery_id, managed_credential_ref, delivery_ack_token });
  env.__db.exec("UPDATE managed_operations SET state = 'DELIVERY_PENDING'");

  await reconcileUnknownAttempt(env.BROKER_DB, 'management', (await getManagedOperation(env.BROKER_DB, operationId))!, now, provider.fetchImpl);

  expect([...provider.keys.keys()]).toEqual([managed_credential_ref]);
});

it('cleans the key of a delivery an older Worker marked for cleanup', async () => {
  const env = createTestBrokerEnv();
  const provider = controlledProvider();
  vi.stubGlobal('fetch', provider.fetchImpl);
  const seeded = await seedRecoverableOperation(env, 'qq', now);
  await workerPost(env, RESUME_PATH, seeded.authority);
  expect(provider.keys.size).toBe(1);
  env.__db.exec(`UPDATE managed_operations SET state = 'FAILED', failure_reason = 'cleanup_failed_terminal', cleanup_attempts = 8;
    UPDATE managed_key_deliveries SET status = 'cleanup_required', failure_reason = 'managed_child_key_cleanup_failed', failed_at = '${now.toISOString()}'`);

  await sweepStaleManagedOperations(env, new Date(now.getTime() + 16 * 60_000));

  expect(provider.keys.size).toBe(0);
  expect(await getManagedOperation(env.BROKER_DB, seeded.operationId)).toMatchObject({ state: 'FAILED', failure_reason: 'cleanup_failed_terminal' });
  expect(env.__db.prepare('SELECT status, failure_reason FROM managed_key_deliveries').get())
    .toEqual({ status: 'expired', failure_reason: 'ack_expired_child_key_cleaned' });
});

describe('search for a key by name', () => {
  it.each([
    { key: 'exists', request: 'was not answered', inFlight: 1, state: 'RETRY_READY' },
    { key: 'does not exist', request: 'was not answered', inFlight: 1, state: 'CLEANUP_REQUIRED' },
    { key: 'does not exist', request: 'was never sent', inFlight: 0, state: 'RETRY_READY' },
  ])('continues past 2,000 keys when the key $key and its request $request', async ({ key, inFlight, state }) => {
    const env = createTestBrokerEnv();
    const provider = controlledProvider();
    const { operation, operationId, hash, keyName } = await seedLostReply(env, inFlight);
    addOthers(provider, 2001);
    if (key === 'exists') provider.keys.set(hash, { hash, name: keyName, limit: 0.07, disabled: true, expiresAt: '2020-01-01T00:00:00.000Z' });
    const search = async () => (await reconcileUnknownAttempt(env.BROKER_DB, 'management', operation, now, provider.fetchImpl))?.state;

    expect(await search()).toBe('CLEANUP_REQUIRED');
    expect(provider.calls).toHaveLength(20);
    expect(await readAttempt(env, operationId)).toMatchObject({ scan_offset: 2000, outcome: 'unknown' });

    expect(await search()).toBe(state);
    expect(provider.keys.size).toBe(2001);
  });

  it.each([
    { moved: 'during a search', before: 150, deleted: 100 },
    { moved: 'between two searches', before: 2200, deleted: 300 },
  ])('starts over when deletions move the key $moved', async ({ before, deleted }) => {
    const env = createTestBrokerEnv();
    const provider = controlledProvider();
    const { operation, operationId, hash, keyName } = await seedLostReply(env);
    addOthers(provider, before);
    provider.keys.set(hash, { hash, name: keyName, limit: 0.07, disabled: false });
    const lastFullPage = String(Math.min(before - (before % 100) - 100, 1900));
    let moved = false;
    const search = async () => (await reconcileUnknownAttempt(env.BROKER_DB, 'management', operation, now, async (input, init) => {
      const answer = await provider.fetchImpl(input, init);
      if (!moved && new URL(String(input)).searchParams.get('offset') === lastFullPage) {
        moved = true;
        for (let index = 0; index < deleted; index++) provider.keys.delete(`other-${index}`);
      }
      return answer;
    }))?.state;

    while (!moved) expect(await search()).toBe('CLEANUP_REQUIRED');
    if (before > 2000) expect(await search()).toBe('CLEANUP_REQUIRED');
    expect(provider.keys.has(hash)).toBe(true);
    expect(await readAttempt(env, operationId)).toMatchObject({ scan_offset: 0, outcome: 'unknown' });

    expect(await search()).toBe('RETRY_READY');
    expect(provider.keys.has(hash)).toBe(false);
  });

  it('reads at most six pages a minute and gives the next minute to the next attempt', async () => {
    const env = createTestBrokerEnv();
    const provider = controlledProvider();
    const first = await seedRecoverableOperation(env, 'qq', now, 'first');
    const second = await seedRecoverableOperation(env, 'qq', now, 'second');
    env.__db.exec(`UPDATE managed_operation_attempts SET managed_credential_ref = NULL, create_in_flight = 1;
      UPDATE managed_operations SET state = 'FAILED', failure_reason = 'authorization_expired', client_action = 'action_required'`);
    addOthers(provider, 700);
    const sweep = (milliseconds: number) => sweepStaleManagedOperations(env, new Date(now.getTime() + milliseconds), provider.fetchImpl);

    await sweep(0);
    expect(provider.calls).toHaveLength(6);
    expect(await readAttempt(env, first.operationId)).toMatchObject({ scan_offset: 600 });
    await sweep(60_000);
    expect(provider.calls).toHaveLength(12);
    expect(await readAttempt(env, second.operationId)).toMatchObject({ scan_offset: 600 });

    provider.keys.set(first.hash, { hash: first.hash, name: first.keyName, limit: 0.07, disabled: false });
    await sweep(MANAGED_CLEANUP_RETRY_MS);
    expect(provider.keys.has(first.hash)).toBe(false);
    expect(await readAttempt(env, first.operationId)).toMatchObject({ outcome: 'cleaned' });
    expect(await readAttempt(env, second.operationId)).toMatchObject({ outcome: 'unknown', scan_offset: 600 });
  });
});
