import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vitest';
import { getPlatformProxy } from 'wrangler';

import { getManagedDailyIssuanceCapState, hasConflictingHardwareDuplicate } from '../src/abuse-controls';
import {
  COUNTED_IN_WINDOW,
  DISCORD_HARDWARE_USED,
  discordHardwareValues,
  isDiscordHardwareUsed,
  runOnEntitlements,
} from '../src/managed-entitlements';
import { deleteExpiredChallengePreflightInstallations } from '../src/preflight-retention';
import { updateAbuseControls } from './test-support/abuse-controls';
import { createTestBrokerEnv, insertEntitlement, type TestBrokerEnv } from './test-support/sqlite-d1';

const NOW = new Date('2026-04-08T06:00:00.000Z');
const TODAY = { startIso: '2026-04-08T00:00:00.000Z', endIso: '2026-04-09T00:00:00.000Z' };
const NOT_DEPLOYED = ['0025_drop_legacy_translation_telemetry.sql', '0027_remove_managed_referrals.sql'];
const HARDWARE = { hash: 'hardware-1', saltVersion: 7 };
const OWNER = { installationId: 'install-new', subjectRef: 'ph-discord-user-v1_new' };
const TRIAL_HARDWARE = {
  installationId: OWNER.installationId, hardwareHash: HARDWARE.hash,
  challengeSaltVersion: HARDWARE.saltVersion, currentSaltVersion: HARDWARE.saltVersion,
};

const CAP_READS: Array<[string, (db: D1Database) => Promise<unknown>]> = [
  ['daily cap', (db) => getManagedDailyIssuanceCapState(db, NOW)],
  ['daily cap without the current Discord installation', (db) => getManagedDailyIssuanceCapState(db, NOW, {
    excludeCurrent: { issueSource: 'discord', subjectRef: OWNER.installationId, issueRef: 'operation' },
  })],
  ['daily cap without the current QQ reservation', (db) => getManagedDailyIssuanceCapState(db, NOW, {
    excludeCurrent: { issueSource: 'qq', subjectRef: 'ph-qq-subject-v1_new', issueRef: 'issue-new' },
  })],
  ['daily cap inside a reservation', (db) => runOnEntitlements(db, [
    db.prepare(`SELECT 1 WHERE ${COUNTED_IN_WINDOW} < 500`).bind(TODAY.startIso, TODAY.endIso),
  ])],
];
const HARDWARE_READS: Array<[string, (db: D1Database) => Promise<unknown>]> = [
  ['trial hardware', (db) => hasConflictingHardwareDuplicate(db, TRIAL_HARDWARE)],
  ['Discord hardware', (db) => isDiscordHardwareUsed(db, HARDWARE, OWNER)],
  ['Discord hardware inside a reservation', (db) => runOnEntitlements(db, [
    db.prepare(`SELECT 1 WHERE NOT ${DISCORD_HARDWARE_USED}`).bind(...discordHardwareValues(HARDWARE, OWNER)),
  ])],
];

async function queryPlan(read: (db: D1Database) => Promise<unknown>, verb = 'SELECT'): Promise<string[]> {
  const statements: Array<{ sql: string; params: Array<string | number | bigint | null> }> = [];
  const env = createTestBrokerEnv({
    skipMigrations: NOT_DEPLOYED,
    beforeRun: (statement) => { if (statement.sql.trimStart().startsWith(verb)) statements.push(statement); },
  });
  await read(env.BROKER_DB);
  expect(env.__db.prepare("SELECT 1 FROM sqlite_schema WHERE name = 'sqlite_stat1'").get()).toBeUndefined();
  expect(statements).toHaveLength(1);
  const [{ sql, params }] = statements;
  return env.__db.prepare(`EXPLAIN QUERY PLAN ${sql}`).all(...params)
    .map(({ detail }) => String(detail))
    .filter((detail) => /managed_entitlements|installations/.test(detail));
}

function insertInstallation(env: TestBrokerEnv, installationId: string, hardwareHash: string): void {
  env.__db.prepare(
    `INSERT INTO installations (installation_id, device_public_key, hardware_hash, hardware_hash_salt_version, app_version)
     VALUES (?, ?, ?, 7, '2.14.0')`,
  ).run(installationId, `key-${installationId}`, hardwareHash);
}

async function withLocalD1(run: (db: D1Database) => Promise<void>): Promise<void> {
  const directory = mkdtempSync(join(tmpdir(), 'broker-bounded-reads-'));
  const configPath = join(directory, 'wrangler.json');
  writeFileSync(configPath, JSON.stringify({
    name: 'bounded-reads', compatibility_date: '2026-04-08',
    d1_databases: [{ binding: 'BROKER_DB', database_name: 'bounded-reads', database_id: 'bounded-reads' }],
  }));
  const proxy = await getPlatformProxy<{ BROKER_DB: D1Database }>({ configPath, persist: false });
  try {
    const db = proxy.env.BROKER_DB;
    const source = createTestBrokerEnv({ skipMigrations: NOT_DEPLOYED }).__db;
    const schema = source.prepare(
      `SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\'
        ORDER BY type <> 'table', rowid`,
    ).all().map(({ sql }) => db.prepare(String(sql)));
    const controls = source.prepare("SELECT value FROM broker_config WHERE key = 'abuse_controls'").get()!;
    await db.batch([
      ...schema,
      db.prepare("INSERT INTO broker_config (key, value) VALUES ('abuse_controls', ?)").bind(controls.value),
    ]);
    await run(db);
  } finally {
    await proxy.dispose();
    rmSync(directory, { recursive: true, force: true });
  }
}

async function growHistory(db: D1Database, from: number, to: number): Promise<void> {
  await db.batch([
    db.prepare(
      `WITH RECURSIVE old(n) AS (SELECT ${from + 1} UNION ALL SELECT n + 1 FROM old WHERE n < ${to})
       INSERT INTO installations (installation_id, device_public_key, hardware_hash, hardware_hash_salt_version, app_version)
       SELECT 'install-' || n, 'key-' || n, 'hardware-' || n, 7, '2.14.0' FROM old`,
    ),
    db.prepare(
      `INSERT INTO managed_entitlements
         (source, subject_ref, installation_id, status, managed_credential_ref, budget_usd, issued_at, expires_at,
          hardware_hash, hardware_hash_salt_version, created_at, updated_at)
       SELECT 'trial', installation_id, installation_id, 'active', 'credential-' || installation_id, 0.07,
              '2026-01-01T00:00:00.000Z', '2026-04-01T00:00:00.000Z',
              CASE WHEN rowid % 2 = 0 THEN hardware_hash END, CASE WHEN rowid % 2 = 0 THEN 7 END,
              '2026-01-01T00:00:00.000Z', '2026-01-01T00:00:00.000Z'
         FROM installations WHERE rowid > ${from}`,
    ),
  ]);
}

async function rowsRead(db: D1Database, read: (db: D1Database) => Promise<unknown>): Promise<number> {
  let rows = 0;
  await read({
    prepare: (sql: string) => db.prepare(sql),
    async batch<T>(statements: D1PreparedStatement[]) {
      const results = await db.batch<T>(statements);
      rows += results.reduce((total, { meta }) => total + meta.rows_read, 0);
      return results;
    },
  } as D1Database);
  return rows;
}

describe('bounded entitlement reads', () => {
  it.each(CAP_READS)('searches only the cap window for %s', async (_name, read) => {
    const plan = await queryPlan(read);
    expect(plan).toHaveLength(1);
    expect(plan[0]).toMatch(
      /^SEARCH managed_entitlements USING (COVERING )?INDEX idx_managed_entitlements_counted_at \(counted_at>\? AND counted_at<\?\)$/,
    );
  });

  it.each(HARDWARE_READS)('searches only the matching hash for %s', async (_name, read) => {
    const plan = await queryPlan(read);
    expect(plan).toHaveLength(3);
    expect(plan[0]).toMatch(
      /^SEARCH managed_entitlements USING INDEX idx_managed_entitlements_hardware \(hardware_hash=\? AND hardware_hash_salt_version=\?\)$/,
    );
    expect(plan[1]).toMatch(
      /^SEARCH installations USING (COVERING )?INDEX idx_installations_hardware \(hardware_hash=\? AND hardware_hash_salt_version=\?/,
    );
    expect(plan[2]).toMatch(
      /^SEARCH managed_entitlements USING INDEX idx_managed_entitlements_installation(_id)? \(installation_id=\?\)$/,
    );
  });

  it('removes an unused installation without scanning entitlements or its whole salt version', async () => {
    const plan = await queryPlan(
      (db) => deleteExpiredChallengePreflightInstallations(db, { now: NOW }),
      'DELETE FROM installations',
    );
    expect(plan[0]).toMatch(
      /^SEARCH installations USING INDEX idx_installations_hardware \(hardware_hash=\? AND hardware_hash_salt_version=\?\)$/,
    );
    const entitlements = plan.filter((detail) => detail.includes('managed_entitlements'));
    expect(entitlements).toHaveLength(2);
    for (const detail of entitlements) expect(detail).toMatch(/^SEARCH managed_entitlements .*\(installation_id=\?\)$/);
  });

  it('reads the same number of rows with 100 and 10,000 old entitlements', async () => {
    const counts: Array<Record<string, number>> = [];
    await withLocalD1(async (db) => {
      let old = 0;
      for (const history of [100, 10_000]) {
        await growHistory(db, old, history);
        old = history;
        const rows: Record<string, number> = {};
        for (const [name, read] of [...CAP_READS, ...HARDWARE_READS]) rows[name] = await rowsRead(db, read);
        counts.push(rows);
      }
    });
    expect(counts[1]).toEqual(counts[0]);
    expect(Math.max(...Object.values(counts[1]!))).toBeLessThan(30);
  }, 60_000);

  it('dates each entitlement by issue, then reservation, then delivery across a window of several days', async () => {
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => {
      controls.newActiveEntitlementsPerDay.maxCount = 5;
      controls.newActiveEntitlementsPerDay.windowDays = 3;
    });
    const start = '2026-04-06T00:00:00.000Z';
    const before = '2026-04-05T23:59:59.999Z';
    const end = '2026-04-09T00:00:00.000Z';
    const dates: Array<[string, string | null, string | null, string | null]> = [
      ['issued-at-start', start, before, null],
      ['reserved', null, start, before],
      ['delivered', null, null, '2026-04-08T23:59:59.999Z'],
      ['issued-before', before, start, start],
      ['reserved-before', null, before, start],
      ['reserved-at-end', null, end, start],
      ['undated', null, null, null],
    ];
    for (const [name, issuedAt, reservedAt, deliveredAt] of dates) {
      insertInstallation(env, name, `hardware-${name}`);
      env.__db.prepare(
        `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
         VALUES (?, ?, 'issuing', ?, ?)`,
      ).run(`person-${name}`, name, before, before);
      insertEntitlement(env, {
        installation_id: name, status: 'pending_release', budget_usd: 0.07, discord_user_ref: `person-${name}`,
        discord_issue_status: 'issuing', issued_at: issuedAt, discord_issue_reserved_at: reservedAt,
        discord_issue_delivered_at: deliveredAt,
      });
    }
    for (const [name, reservedAt] of [['in', start], ['out', before]] as const) {
      env.__db.prepare(
        `INSERT INTO qq_managed_entitlements
           (qq_subject_ref, status, issue_ref, budget_usd, reserved_at, created_at, updated_at)
         VALUES (?, 'issuing', ?, 0.07, ?, ?, ?)`,
      ).run(`ph-qq-subject-v1_${name}`, `issue-${name}`, reservedAt, reservedAt, reservedAt);
    }
    const count = async (excludeCurrent?: { issueSource: 'discord' | 'qq'; subjectRef: string; issueRef: string }) =>
      (await getManagedDailyIssuanceCapState(env.BROKER_DB, NOW, { excludeCurrent })).count;

    expect(await count()).toBe(4);
    expect(await count({ issueSource: 'discord', subjectRef: 'reserved', issueRef: 'operation' })).toBe(3);
    expect(await count({ issueSource: 'discord', subjectRef: 'issued-before', issueRef: 'operation' })).toBe(4);
    expect(await count({ issueSource: 'qq', subjectRef: 'ph-qq-subject-v1_in', issueRef: 'issue-in' })).toBe(3);
    expect(await count({ issueSource: 'qq', subjectRef: 'ph-qq-subject-v1_in', issueRef: 'issue-older' })).toBe(4);
  });

  it.each([
    { verified: null, status: 'pending_release', trial: true, discord: false },
    { verified: null, status: 'active', trial: true, discord: true },
    { verified: null, status: 'revoked', trial: true, discord: true },
    { verified: 'hardware-other', status: 'pending_release', trial: false, discord: false },
    { verified: 'hardware-other', status: 'active', trial: false, discord: true },
    { verified: HARDWARE.hash, status: 'pending_release', trial: true, discord: false },
    { verified: HARDWARE.hash, status: 'expired', trial: true, discord: true },
  ] as const)('finds an earlier $status entitlement with verified hash $verified', async ({ verified, status, trial, discord }) => {
    const env = createTestBrokerEnv();
    insertInstallation(env, 'install-1', HARDWARE.hash);
    insertEntitlement(env, {
      installation_id: 'install-1', status, budget_usd: 0.07,
      verified_hardware_hash: verified, verified_hardware_hash_salt_version: verified === null ? null : 7,
    });

    expect(await hasConflictingHardwareDuplicate(env.BROKER_DB, TRIAL_HARDWARE)).toBe(trial);
    expect(await hasConflictingHardwareDuplicate(env.BROKER_DB, { ...TRIAL_HARDWARE, installationId: 'install-1' })).toBe(false);
    expect(await isDiscordHardwareUsed(env.BROKER_DB, HARDWARE, OWNER)).toBe(discord);
  });
});
