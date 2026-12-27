import { afterEach, describe, expect, it, vi } from 'vitest';

import { getBrokerAbuseRuntimeState, getManagedDailyIssuanceCapState } from '../src/abuse-controls';
import { checkIssuance, type CheckPorts } from '../scripts/check-issuance';
import { dumpTables, OpenRouterWorld } from './test-support/openrouter-world';

const VERSION = 'version-under-test';
const START = '2026-12-28T06:00:20.000Z';
const REAL_KEY = { hash: 'real-key', name: 'puripuly-heart:real-installation:real', secret: 'sk-or-v1-real', usage: 0.01 };

class RunnerDied extends Error {}

async function setUp() {
  const world = new OpenRouterWorld(START);
  world.env.CF_VERSION_METADATA = { id: VERSION, tag: '', timestamp: START };
  world.addKey(REAL_KEY);
  world.db.prepare(
    `INSERT INTO installations (installation_id, device_public_key, app_version, created_at, last_seen_at)
     VALUES ('real-installation', 'real-device', '3.0.0', ?, ?)`,
  ).run(START, START);
  world.db.prepare(
    `INSERT INTO managed_entitlements (source, subject_ref, installation_id, status, managed_credential_ref, budget_usd,
       reserved_at, issued_at, delivered_at, expires_at, created_at, updated_at)
     VALUES ('discord', 'ph-discord-user-v1_real', 'real-installation', 'active', ?, 0.07, ?, ?, ?, '2027-03-28T06:00:20.000Z', ?, ?)`,
  ).run(REAL_KEY.hash, START, START, START, START, START);
  await world.cron();
  world.webhooks.length = 0;
  const lines: string[] = [];
  const ports: CheckPorts = {
    versionId: VERSION,
    origin: 'https://puripuly-broker.salee.sarl',
    qqSecret: world.env.QQ_AUTH_HMAC_PSK,
    fetch: (url, init) => world.public(url, init),
    query: async (sql) => world.db.prepare(sql).all() as never,
    now: Date.now,
    sleep: (ms) => world.sleep(ms),
    report: (line) => { lines.push(line); },
  };
  const records = (...except: string[]) => dumpTables(world.db, ['issuance_checks', 'broker_config', ...except]);
  return { world, ports, lines, records };
}

describe('production issuance check', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('checks both sources once per deployed version and leaves nothing behind', async () => {
    const { world, ports, lines, records } = await setUp();
    const before = {
      records: records(),
      cap: await getManagedDailyIssuanceCapState(world.env.BROKER_DB, new Date()),
      abuse: await getBrokerAbuseRuntimeState(world.env.BROKER_DB),
    };

    expect(await checkIssuance(ports), lines.join('\n')).toBe(true);

    expect(world.created).toBe(4);
    expect([...world.keys.keys()]).toEqual([REAL_KEY.hash]);
    expect(records()).toEqual(before.records);
    expect(await getManagedDailyIssuanceCapState(world.env.BROKER_DB, new Date())).toEqual(before.cap);
    const abuse = await getBrokerAbuseRuntimeState(world.env.BROKER_DB);
    expect(abuse.brake).toEqual(before.abuse.brake);
    expect(abuse.alertLatches.warning).toEqual(before.abuse.alertLatches.warning);
    expect(world.webhooks).toEqual([]);
    expect(world.objects).toContain(`issuance-check:${VERSION}`);
    expect(world.db.prepare(
      `SELECT DISTINCT installation_id, operation_id, resume_token, subject_ref, removed_at IS NOT NULL AS removed FROM issuance_checks`,
    ).all()).toEqual([{ installation_id: null, operation_id: null, resume_token: null, subject_ref: null, removed: 1 }]);
    expect(lines.join('\n')).not.toMatch(/ph-|sk-or|made-|[0-9a-f]{8}-/u);

    expect(await checkIssuance(ports)).toBe(false);
    expect(world.created).toBe(4);
  });

  it('fails when creating a key takes 10 seconds, and still removes the keys', async () => {
    const { world, ports, lines, records } = await setUp();
    const before = records();
    world.createMs = 10_000;

    expect(await checkIssuance(ports)).toBe(false);

    expect(lines).toContain('FAILED: Discord first key took 10 s or more');
    expect(lines).toContain('FAILED: QQ key after a lost reply took 10 s or more');
    expect([...world.keys.keys()]).toEqual([REAL_KEY.hash]);
    expect(records()).toEqual(before);
  });

  it('keeps the records of a key that cannot be deleted until a later cleanup deletes it', async () => {
    const { world, ports, lines, records } = await setUp();
    const before = records();
    world.answer = (method) => method === 'DELETE' && world.created >= 2
      ? Response.json({ error: { message: 'unavailable' } }, { status: 503 })
      : undefined;

    expect(await checkIssuance(ports)).toBe(false);

    expect(lines.filter((line) => line.includes('were not removed'))).toHaveLength(2);
    const kept = world.db.prepare('SELECT managed_credential_ref FROM managed_operation_attempts').all();
    const synthetic = [...world.keys.keys()].filter((hash) => hash !== REAL_KEY.hash);
    expect(synthetic).not.toEqual([]);
    expect(kept.map((row) => row.managed_credential_ref)).toEqual(expect.arrayContaining(synthetic));

    world.answer = undefined;
    vi.setSystemTime(Date.now() + 6 * 60 * 60_000);
    await world.sleep(2 * 60_000);
    expect([...world.keys.keys()]).toEqual([REAL_KEY.hash]);
    expect(records()).toEqual(before);
  });

  it.each([
    ['before the first Discord key is recovered', (path: string) => path.endsWith('/resume')],
    ['before acknowledging', (path: string) => path.endsWith('/ack')],
    ['after acknowledging', (path: string) => path.endsWith('/status')],
  ])('removes every key when the runner dies %s', async (moment, dies) => {
    const { world, ports, records } = await setUp();
    const before = records('broker_request_events');
    let dead = false;
    let acknowledged = false;
    ports.fetch = (url, init) => {
      const path = new URL(url).pathname;
      if (dead || (dies(path) && (moment !== 'after acknowledging' || acknowledged))) {
        dead = true;
        throw new RunnerDied();
      }
      acknowledged ||= path.endsWith('/ack');
      return world.public(url, init);
    };
    const query = ports.query;
    ports.query = (sql) => dead ? Promise.reject(new RunnerDied()) : query(sql);
    ports.sleep = (ms) => dead ? Promise.resolve() : world.sleep(ms);

    expect(await checkIssuance(ports)).toBe(false);
    expect(world.keys.size).toBeGreaterThan(1);
    if (moment === 'after acknowledging') {
      expect(world.db.prepare(`SELECT 1 FROM managed_operations WHERE state = 'ACTIVE'`).all()).toHaveLength(1);
    }

    await world.sleep(60 * 60_000);
    expect([...world.keys.keys()]).toEqual([REAL_KEY.hash]);
    expect(records('broker_request_events')).toEqual(before);
  });

  it('does nothing for a version that is not deployed', async () => {
    const { world, ports, lines, records } = await setUp();
    const before = records();
    ports.versionId = 'another-version';

    expect(await checkIssuance(ports)).toBe(false);

    expect(lines).toContain('FAILED: the deployed version did not pick up the check');
    expect(world.created).toBe(0);
    expect(records()).toEqual(before);
  });

  it('does not run while the issuance brake is on', async () => {
    const { world, ports, lines } = await setUp();
    world.db.exec(`UPDATE broker_config SET value = json_set(value, '$.brake.active', json('true')) WHERE key = 'abuse_runtime_state'`);

    expect(await checkIssuance(ports)).toBe(false);

    expect(lines).toContain('FAILED: not run: brake_active');
    expect(world.created).toBe(0);
  });

  it('deletes nothing that the check did not create', async () => {
    const { world } = await setUp();
    world.db.prepare(
      `INSERT INTO managed_operations (operation_id, issue_source, subject_ref, installation_id, state, resume_token_hash, auth_expires_at, client_action)
       VALUES ('ph-mop-v1_real', 'discord', 'ph-discord-user-v1_real', 'real-installation', 'ACTIVE', 'ph-mop-resume-v1_' || printf('%064d', 0), '2026-12-28T07:00:00.000Z', 'wait')`,
    ).run();
    world.db.prepare(
      `INSERT INTO issuance_checks (version_id, source, installation_id, operation_id, requested_at, removal_requested_at)
       VALUES (?, 'discord', 'issuance-check-other', 'ph-mop-v1_real', ?, ?)`,
    ).run(VERSION, START, START);

    await expect(world.cron()).rejects.toThrow('does not own');
    expect(world.keys.has(REAL_KEY.hash)).toBe(true);
    expect(world.db.prepare('SELECT 1 FROM managed_operations').all()).toHaveLength(1);
  });
});
