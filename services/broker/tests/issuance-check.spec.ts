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
  const records = (...except: string[]) => {
    const audit = world.db.prepare(
      `SELECT * FROM broker_abuse_runtime_audit WHERE event_kind <> 'cleanup_incident_notification_delivered'`,
    ).all();
    return [audit, dumpTables(world.db, ['issuance_checks', 'broker_config', 'broker_abuse_runtime_audit', ...except])];
  };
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

    for (const source of ['Discord', 'QQ']) {
      expect(lines.filter((line) => line.startsWith(`${source} lost key taken back: `))).toHaveLength(1);
      expect(lines.filter((line) => line.startsWith(`${source} key after a lost reply: `))).toHaveLength(1);
    }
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

  it.each([
    ['QQ first key', 2],
    ['Discord key after a lost reply', 3],
  ])('fails when only creating the %s takes 10 seconds', async (label, slow) => {
    const { world, ports, lines } = await setUp();
    world.answerCreate = (count) => {
      if (count === slow) vi.setSystemTime(Date.now() + 10_000);
      return undefined;
    };

    expect(await checkIssuance(ports)).toBe(false);

    expect(lines.filter((line) => line.startsWith('FAILED'))).toEqual([`FAILED: ${label} took 10 s or more`]);
  });

  it.each([['Discord', 'made-1'], ['QQ', 'made-2']])('fails when only taking back the lost %s key takes 10 seconds', async (source, key) => {
    const { world, ports, lines } = await setUp();
    world.answer = (method, path) => {
      if (method === 'DELETE' && path === `/keys/${key}`) vi.setSystemTime(Date.now() + 10_000);
      return undefined;
    };

    expect(await checkIssuance(ports)).toBe(false);

    expect(lines.filter((line) => line.startsWith('FAILED'))).toEqual([`FAILED: ${source} lost key taken back took 10 s or more`]);
  });

  it('fails when a deleted key still works', async () => {
    const { world, ports, lines } = await setUp();
    world.answer = (_method, path) => path === '/key' ? Response.json({ data: { usage: 0 } }) : undefined;

    expect(await checkIssuance(ports)).toBe(false);

    expect(lines.filter((line) => line.startsWith('FAILED'))).toEqual(
      ['Discord key', 'QQ first key', 'QQ key'].map((label) => `FAILED: ${label} still works`),
    );
  });

  const unanswered: Record<string, () => Response> = {
    'status 500': () => Response.json({ error: { message: 'failed' } }, { status: 500 }),
    'status 429': () => Response.json({ error: { message: 'slow down' } }, { status: 429 }),
    'no reply': () => { throw new TypeError('connection lost'); },
  };
  it.each([
    ['first Discord', 1], ['first QQ', 2], ['replacement Discord', 3], ['replacement QQ', 4],
  ].flatMap(([key, count]) => Object.keys(unanswered).map((reply) => [key, reply, count] as const)))(
    'removes its records when creating the %s key ends with %s and no key', async (_key, reply, failing) => {
      const { world, ports, lines, records } = await setUp();
      const before = records('broker_request_events');
      world.answerCreate = (count) => count === failing ? unanswered[reply]() : undefined;

      expect(await checkIssuance(ports)).toBe(false);
      expect(lines.filter((line) => line.includes('needs about an hour'))).toHaveLength(1);
      expect(records('broker_request_events')).not.toEqual(before);

      await world.sleep(65 * 60_000);
      expect([...world.keys.keys()]).toEqual([REAL_KEY.hash]);
      expect(records('broker_request_events')).toEqual(before);
    },
  );

  it.each(Object.keys(unanswered))('deletes a key that was created although the answer was %s', async (reply) => {
    const { world, ports, records } = await setUp();
    const before = records();
    world.answerCreate = (count, create) => {
      if (count !== 1) return undefined;
      create();
      return unanswered[reply]();
    };
    world.answer = (method, path) => method === 'GET' && path.startsWith('/keys?') && Date.now() < Date.parse(START) + 2 * 60_000
      ? Response.json({ error: {} }, { status: 500 }) : undefined;

    expect(await checkIssuance(ports)).toBe(false);

    expect([...world.keys.keys()]).toEqual([REAL_KEY.hash]);
    expect(records()).toEqual(before);
  });

  it('deletes a key that appears late, searches rarely and leaves the same case of a real account alone', async () => {
    const { world, ports, records } = await setUp();
    world.db.exec(`INSERT INTO managed_operations (operation_id, issue_source, subject_ref, installation_id, state, attempt_count,
        current_attempt_index, resume_token_hash, auth_expires_at, failure_reason, client_action)
      VALUES ('ph-mop-v1_real', 'discord', 'ph-discord-user-v1_other', 'real-installation', 'FAILED', 1, 1,
        'ph-mop-resume-v1_' || printf('%064d', 0), '${START}', 'authorization_expired', 'action_required');
      INSERT INTO managed_operation_attempts (operation_id, attempt_index, provider_key_name, outcome, create_in_flight, legacy_cleanup_state,
        legacy_cleanup_checked_at)
      VALUES ('ph-mop-v1_real', 1, 'puripuly-heart:mop:discord:real:a1', 'unknown', 1, 'resolved', '${START}')`);
    const before = records();
    let create = () => {};
    world.answerCreate = (count, createKey) => {
      if (count !== 1) return undefined;
      create = createKey;
      return unanswered['status 500']();
    };
    expect(await checkIssuance(ports)).toBe(false);

    const searches = () => world.requests.filter((request) => request.startsWith('GET /keys?')).length;
    const searched = searches();
    await world.sleep(30 * 60_000);
    expect(searches()).toBe(searched);
    expect(records()).not.toEqual(before);
    create();
    await world.sleep(35 * 60_000);

    expect([...world.keys.keys()]).toEqual([REAL_KEY.hash]);
    expect(records()).toEqual(before);
  });

  it('removes what a QQ request writes after the runner stopped waiting for it', async () => {
    const { world, ports, lines, records } = await setUp();
    const before = records('broker_request_events');
    let late: (() => Promise<unknown>) | null = null;
    let arrivesAt = 0;
    ports.fetch = (url, init) => {
      if (!url.endsWith('/v1/auth/qq/assert')) return world.public(url, init);
      vi.setSystemTime(Date.now() + 60_000);
      late = () => world.public(url, init);
      arrivesAt = Date.now() + 3 * 60_000;
      return Promise.reject(new Error('timed out'));
    };
    ports.sleep = async (ms) => {
      await world.sleep(ms);
      if (!late || Date.now() < arrivesAt) return;
      const arrive = late;
      late = null;
      await arrive();
    };

    expect(await checkIssuance(ports)).toBe(false);

    expect(lines).toContain('FAILED: QQ key request was not answered');
    expect(world.created).toBe(2);
    expect([...world.keys.keys()]).toEqual([REAL_KEY.hash]);
    expect(records('broker_request_events')).toEqual(before);
  });

  it('is gone before the daily report even when it dies after the latest start', async () => {
    const { world, ports, records } = await setUp();
    vi.setSystemTime(new Date('2026-12-28T21:59:50.000Z'));
    const before = records();
    world.answerCreate = unanswered['status 500'];
    const { query } = ports;
    ports.query = (sql) => sql.startsWith('UPDATE') ? Promise.reject(new RunnerDied()) : query(sql);
    expect(await checkIssuance(ports)).toBe(false);
    expect(records()).not.toEqual(before);

    await world.sleep(Date.parse('2026-12-29T00:00:00.000Z') - Date.now() - 1);
    expect(records()).toEqual(before);
  });

  it.each(['2026-12-28T22:00:00.000Z', '2026-12-29T00:09:00.000Z'])('waits for the daily report when started at %s', async (start) => {
    const { world, ports } = await setUp();
    vi.setSystemTime(new Date(start));

    expect(await checkIssuance(ports)).toBe(true);

    expect(world.db.prepare('SELECT MIN(requested_at) AS requested FROM issuance_checks').get()!.requested)
      .toMatch(/^2026-12-29T00:10:/u);
  });

  it('keeps the records of a key that cannot be deleted until a later try deletes it', async () => {
    const { world, ports, lines, records } = await setUp();
    const before = records();
    world.answer = (method) => method === 'DELETE' && world.created >= 2
      ? Response.json({ error: { message: 'unavailable' } }, { status: 503 })
      : undefined;

    expect(await checkIssuance(ports)).toBe(false);

    expect(lines.filter((line) => line.includes('are not removed yet'))).toHaveLength(2);
    const kept = world.db.prepare('SELECT managed_credential_ref FROM managed_operation_attempts').all();
    const synthetic = [...world.keys.keys()].filter((hash) => hash !== REAL_KEY.hash);
    expect(synthetic).not.toEqual([]);
    expect(kept.map((row) => row.managed_credential_ref)).toEqual(expect.arrayContaining(synthetic));

    world.answer = undefined;
    await world.sleep(5 * 60_000);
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

  it.each([
    ['brake_active', 'abuse_runtime_state', '$.brake.active', 'true'],
    ['daily_cap_nearly_reached', 'abuse_controls', '$.newActiveEntitlementsPerDay.maxCount', '10'],
    ['alert_nearly_reached', 'abuse_controls', '$.immediateAlerts.warning', '1'],
  ])('creates nothing when %s', async (refusal, key, path, value) => {
    const { world, ports, lines } = await setUp();
    world.db.prepare('UPDATE broker_config SET value = json_set(value, ?, json(?)) WHERE key = ?').run(path, value, key);

    expect(await checkIssuance(ports)).toBe(false);

    expect(lines).toContain(`FAILED: not run: ${refusal}`);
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
