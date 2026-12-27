import { spawnSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath } from 'node:url';

import { afterEach, describe, expect, it } from 'vitest';
import { parse } from 'yaml';

import { bash, shellPath } from './test-support/deploy-scenario';
import { createMigratedBrokerDatabase } from './test-support/migrations';

interface WranglerConfig {
  name: string;
  d1_databases: Array<{ binding: string; database_id: string }>;
  vars: Record<string, string>;
}
interface Workflow {
  jobs: Record<string, { steps: Array<{ name: string; if?: string; uses?: string; run?: string; 'working-directory'?: string }> }>;
}

const repository = fileURLToPath(new URL('../../../', import.meta.url));
const renderer = join(repository, 'services/broker/scripts/render-production-wrangler-config.mjs');
const checkedInConfig = join(repository, 'services/broker/wrangler.jsonc');
const brokerDatabaseId = '22222222-2222-4222-8222-222222222222';
const relayDatabaseId = '11111111-1111-4111-8111-111111111111';
const productionDatabases = [
  { binding: 'BROKER_DB', database_name: 'puripuly-heart-broker', database_id: brokerDatabaseId },
  {
    binding: 'AGENT_USAGE_DB', database_name: 'puripuly-heart-agent-usage', database_id: relayDatabaseId,
    migrations_dir: '../agent-relay/migrations',
  },
];
const tempDirs: string[] = [];

afterEach(() => {
  for (const dir of tempDirs.splice(0)) rmSync(dir, { force: true, recursive: true });
});

function tempDir() {
  const dir = mkdtempSync(join(tmpdir(), 'broker-deploy-automation-'));
  tempDirs.push(dir);
  return dir;
}

function render(options: Record<string, string | undefined> = {}, edit?: (config: WranglerConfig) => void) {
  const dir = tempDir();
  const out = join(dir, 'wrangler.production.jsonc');
  let source = checkedInConfig;
  if (edit) {
    const config = JSON.parse(readFileSync(checkedInConfig, 'utf8')) as WranglerConfig;
    edit(config);
    source = join(dir, 'wrangler.jsonc');
    writeFileSync(source, JSON.stringify(config));
  }
  const args = Object.entries({
    source, out, 'database-id': brokerDatabaseId, 'agent-usage-database-id': relayDatabaseId,
    'network-identity-hmac-key-version': '1', ...options,
  }).flatMap(([name, value]) => (value === undefined ? [] : [`--${name}`, value]));
  const { status, stderr } = spawnSync(process.execPath, [renderer, ...args], { encoding: 'utf8' });
  return { status, stderr, config: existsSync(out) ? JSON.parse(readFileSync(out, 'utf8')) as WranglerConfig : null };
}

const rejected = { status: 1, config: null };

describe('production Wrangler config', () => {
  it('fills in each database by its binding and keeps the settings the Worker depends on', () => {
    expect(render()).toMatchObject({
      status: 0,
      config: {
        name: 'puripuly-heart-broker', d1_databases: productionDatabases, placement: { region: 'aws:ap-southeast-1' },
        triggers: { crons: ['* * * * *'] }, compatibility_flags: expect.arrayContaining(['webcrypto_modern_algorithms']),
      },
    });
    expect(render({}, (config) => { config.d1_databases.reverse(); }).config?.d1_databases).toEqual([...productionDatabases].reverse());
  });

  it.each(['database-id', 'agent-usage-database-id'])('requires a real UUID for --%s', (name) => {
    for (const value of [undefined, ' ', 'REQUIRED_AT_DEPLOY_TIME', 'not-a-database-uuid', '00000000-0000-0000-0000-000000000000']) {
      expect(render({ [name]: value }), value).toMatchObject(rejected);
    }
  });

  it('rejects one database for both bindings', () => {
    expect(render({
      'database-id': 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa', 'agent-usage-database-id': 'AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA',
    })).toMatchObject(rejected);
  });

  it.each(['BROKER_DB', 'AGENT_USAGE_DB'])('rejects a missing, repeated or already filled %s binding', (binding) => {
    for (const edit of [
      (config: WranglerConfig) => { config.d1_databases = config.d1_databases.filter((database) => database.binding !== binding); },
      (config: WranglerConfig) => { config.d1_databases.push(config.d1_databases.find((database) => database.binding === binding)!); },
      (config: WranglerConfig) => { config.d1_databases.find((database) => database.binding === binding)!.database_id = brokerDatabaseId; },
    ]) {
      const result = render({}, edit);
      expect(result).toMatchObject(rejected);
      expect(result.stderr).toContain(binding);
    }
  });

  it('accepts a current key version with an optional different previous one', () => {
    const versions = (current?: string, previous?: string) => render({
      'network-identity-hmac-key-version': current, 'network-identity-hmac-key-version-previous': previous,
    });
    expect(versions('1').config?.vars).toMatchObject({ NETWORK_IDENTITY_HMAC_KEY_VERSION: '1' });
    expect(versions('1').config?.vars).not.toHaveProperty('NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS');
    expect(versions('2', '1').config?.vars).toMatchObject({
      NETWORK_IDENTITY_HMAC_KEY_VERSION: '2', NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS: '1',
    });
    for (const [current, previous] of [[], ['0'], ['v1'], ['9007199254740992'], [undefined, '1'], ['2', '2'], ['2', '0']]) {
      expect(versions(current, previous), `${current} ${previous}`).toMatchObject(rejected);
    }
  });
});

function runMaintenance(name: string, inputs: Record<string, string | undefined>, prepare: (db: DatabaseSync) => void = () => {}) {
  const root = tempDir();
  const broker = join(root, 'services/broker');
  mkdirSync(join(broker, 'scripts'), { recursive: true });
  copyFileSync(join(repository, 'services/worker-deployment.mjs'), join(root, 'services/worker-deployment.mjs'));
  copyFileSync(renderer, join(broker, 'scripts/render-production-wrangler-config.mjs'));
  copyFileSync(checkedInConfig, join(broker, 'wrangler.jsonc'));
  mkdirSync(join(broker, 'src'));
  for (const file of ['package.json', 'src/old-entitlements.ts']) {
    copyFileSync(join(repository, 'services/broker', file), join(broker, file));
  }
  const databasePath = join(root, 'd1.sqlite');
  const migrated = createMigratedBrokerDatabase();
  migrated.exec(`VACUUM INTO '${shellPath(databasePath)}'`);
  migrated.close();
  const db = new DatabaseSync(databasePath);
  prepare(db);
  writeFileSync(join(root, 'wrangler.mjs'), d1Port);
  writeFileSync(join(broker, 'scripts/locked-accounts.ts'), `import { appendFileSync } from 'node:fs';
appendFileSync(process.env.D1_ROOT + '/calls', process.argv[2] + ' ' + process.env.RELEASE_DIGEST + '\\n');
`);
  writeFileSync(join(root, 'bash-env.sh'), `node() { '${shellPath(process.execPath)}' "$@"; }
pnpm() { node "$D1_ROOT/wrangler.mjs" "$@"; }
${process.platform === 'win32' ? 'python3() { python "$@"; }' : ''}
`);
  const env: Record<string, string | undefined> = {
    PATH: process.env.PATH, SystemRoot: process.env.SystemRoot, TEMP: process.env.TEMP, BASH_ENV: shellPath(join(root, 'bash-env.sh')), D1_ROOT: shellPath(root),
    CLOUDFLARE_API_TOKEN: 'synthetic-token', CLOUDFLARE_ACCOUNT_ID: 'synthetic-account',
    BROKER_D1_DATABASE_ID_PRODUCTION: brokerDatabaseId, AGENT_USAGE_D1_DATABASE_ID_PRODUCTION: relayDatabaseId,
    NETWORK_IDENTITY_HMAC_KEY_VERSION_PRODUCTION: '9', NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS_PRODUCTION: '8',
    ...inputs,
  };
  const workflow = parse(readFileSync(join(repository, '.github/workflows', name), 'utf8')) as Workflow;
  let status: number | null = 0;
  let output = '';
  for (const step of Object.values(workflow.jobs)[0]!.steps) {
    if (step.uses || step.run!.startsWith('pnpm install')) continue;
    if (step.if) {
      expect(step.if).toBe("${{ github.event.inputs.mode == 'delete' }}");
      if (env.TARGET_MODE !== 'delete') continue;
    }
    const script = join(root, 'step.sh');
    writeFileSync(script, step.run!);
    const result = spawnSync(bash, ['--noprofile', '--norc', '-e', '-o', 'pipefail', shellPath(script)], {
      cwd: join(root, step['working-directory'] ?? ''), env, encoding: 'utf8',
    });
    output += result.stdout + result.stderr;
    status = result.status;
    if (status !== 0) break;
  }
  const configPath = join(broker, 'wrangler.production.jsonc');
  const callsPath = join(root, 'calls');
  return {
    status, output, db,
    config: existsSync(configPath) ? JSON.parse(readFileSync(configPath, 'utf8')) as WranglerConfig : null,
    calls: existsSync(callsPath) ? readFileSync(callsPath, 'utf8').trim().split('\n') : [],
  };
}

const d1Port = `import assert from 'node:assert/strict';
import { appendFileSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
const args = process.argv.slice(2);
assert.deepEqual(args.slice(0, 5), ['exec', 'wrangler', 'd1', 'execute', 'puripuly-heart-broker']);
assert(args.includes('--remote') && args.includes('--json'));
assert.equal(args[args.indexOf('--config') + 1], 'wrangler.production.jsonc');
const db = new DatabaseSync(join(process.env.D1_ROOT, 'd1.sqlite'));
let results = [];
let sql;
if (args.includes('--file')) {
  assert(args.includes('--yes'));
  sql = readFileSync(args[args.indexOf('--file') + 1], 'utf8').trim();
  db.exec(sql);
} else {
  sql = args[args.indexOf('--command') + 1].trim();
  if (/;\\s*\\S/.test(sql)) db.exec('BEGIN; ' + sql + ' COMMIT;');
  else results = db.prepare(sql).all();
}
db.close();
appendFileSync(join(process.env.D1_ROOT, 'calls'), sql.split(' ', 1)[0] + '\\n');
process.stdout.write(JSON.stringify([{ success: true, results }]));
`;

describe('daily cap maintenance', { timeout: 60000 }, () => {
  const updateCap = (inputs: Record<string, string | undefined>, prepare?: (db: DatabaseSync) => void) =>
    runMaintenance('maintenance-broker-abuse-controls.yml', {
      CONFIRM_UPDATE: 'update broker daily auth cap', TARGET_MAX_COUNT: '450', ...inputs,
    }, prepare);

  it.each(['1', '100000'])('changes only the cap to %s and reads it back', (cap) => {
    let before: Array<Record<string, unknown>> = [];
    const { status, output, db, config, calls } = updateCap(
      { TARGET_MAX_COUNT: cap, NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS_PRODUCTION: ' \t ' },
      (database) => {
        database.exec("UPDATE broker_config SET updated_at = '2000-01-01 00:00:00'");
        before = database.prepare('SELECT * FROM broker_config ORDER BY key').all();
      },
    );
    expect(status, output).toBe(0);
    expect(config?.d1_databases).toEqual(productionDatabases);
    expect(config?.vars).toMatchObject({ NETWORK_IDENTITY_HMAC_KEY_VERSION: '9' });
    expect(config?.vars).not.toHaveProperty('NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS');
    const after = db.prepare('SELECT * FROM broker_config ORDER BY key').all();
    db.close();
    expect(after).toEqual(before.map((row) => {
      if (row.key !== 'abuse_controls') return row;
      const controls = JSON.parse(String(row.value));
      controls.newActiveEntitlementsPerDay.maxCount = Number(cap);
      return { key: row.key, value: JSON.stringify(controls), updated_at: expect.not.stringMatching(/^2000/u) };
    }));
    expect(calls).toEqual(['SELECT', 'UPDATE', 'SELECT']);
  });

  it('rejects unconfirmed or invalid input before it renders or reads anything', () => {
    for (const inputs of [
      { CONFIRM_UPDATE: 'update broker daily auth cap ' },
      ...[undefined, '0', '-1', '100001', '18446744073709551617', '1.5', '01'].map((TARGET_MAX_COUNT) => ({ TARGET_MAX_COUNT })),
      ...['CLOUDFLARE_API_TOKEN', 'CLOUDFLARE_ACCOUNT_ID', 'BROKER_D1_DATABASE_ID_PRODUCTION', 'AGENT_USAGE_D1_DATABASE_ID_PRODUCTION']
        .map((name) => ({ [name]: ' \t ' })),
      { NETWORK_IDENTITY_HMAC_KEY_VERSION_PRODUCTION: undefined },
      { NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS_PRODUCTION: '9' },
    ]) {
      const { db, ...result } = updateCap(inputs);
      db.close();
      expect(result, JSON.stringify(inputs)).toMatchObject({ status: 1, config: null, calls: [] });
    }
  });

  it.each([
    "DELETE FROM broker_config WHERE key = 'abuse_controls'",
    "UPDATE broker_config SET value = json_remove(value, '$.newActiveEntitlementsPerDay') WHERE key = 'abuse_controls'",
    "UPDATE broker_config SET value = json_set(value, '$.newActiveEntitlementsPerDay.windowDays', 2) WHERE key = 'abuse_controls'",
  ])('fails when the stored cap is not the requested one after %s', (sql) => {
    const { status, db, calls } = updateCap({}, (database) => { database.exec(sql); });
    db.close();
    expect(status).toBe(1);
    expect(calls).toEqual(['SELECT', 'UPDATE', 'SELECT']);
  });
});

describe('locked account maintenance', { timeout: 60000 }, () => {
  const confirmed = {
    CLOUDFLARE_ACCOUNT_ID: 'a'.repeat(32), GITHUB_REF: 'refs/heads/dev', MODE: 'release', RELEASE_DIGEST: 'digest', CONFIRM_RELEASE: 'release inspected locked accounts',
  };
  it.each<[string, Record<string, string>, { status: number; calls: string[] }]>([
    ['runs a confirmed release', {}, { status: 0, calls: ['release digest'] }],
    ['refuses another branch', { GITHUB_REF: 'refs/heads/main' }, { status: 1, calls: [] }],
    ['refuses a release without its confirmation', { CONFIRM_RELEASE: 'yes' }, { status: 1, calls: [] }],
  ])('%s', (_case, inputs, expected) => {
    const { db, ...result } = runMaintenance('maintenance-broker-locked-accounts.yml', { ...confirmed, ...inputs });
    db.close();
    expect(result, result.output).toMatchObject(expected);
  });
});

describe('installation cleanup maintenance', { timeout: 60000 }, () => {
  const confirmed = { TARGET_MODE: 'delete', CONFIRM_DELETE: 'delete matching broker trial state' };
  const cleanup = (
    inputs: Record<string, string>, writeAsOldWorker: (db: DatabaseSync) => void = () => {},
  ) => runMaintenance('maintenance-broker-d1-cleanup.yml', inputs, (db) => {
    for (const id of ["target's", 'other']) {
      db.prepare(`INSERT INTO installations (installation_id, device_public_key, app_version, hardware_hash, hardware_hash_salt_version)
        VALUES (?, ?, '1.0.0', ?, 7)`).run(id, `key-${id}`, `hardware-${id}`);
      db.prepare('INSERT INTO broker_request_events (endpoint, installation_id, observed_at) VALUES (?, ?, ?)').run('endpoint', id, 'now');
      db.prepare(`INSERT INTO managed_entitlements
        (source, subject_ref, installation_id, status, budget_usd, created_at, updated_at) VALUES ('discord', ?, ?, 'active', 1, 'now', 'now')`)
        .run(id, id);
    }
    writeAsOldWorker(db);
  });
  const owners = (db: DatabaseSync) => {
    const rows = ['installations', 'broker_request_events', 'managed_entitlements'].map((table) =>
      db.prepare(`SELECT installation_id AS id FROM ${table} ORDER BY id`).all().map(({ id }) => id));
    db.close();
    return rows;
  };

  it.each<Record<string, string>>([
    { TARGET_INSTALLATION_ID: "target's" },
    { TARGET_HARDWARE_HASH: "hardware-target's", TARGET_HARDWARE_HASH_SALT_VERSION: '7' },
  ])('shows and then deletes only the installation matching %j', (target) => {
    const inspected = cleanup({ TARGET_MODE: 'inspect', ...target });
    expect(inspected.status, inspected.output).toBe(0);
    expect(inspected.output).toContain('"subject_ref":"target\'s"');
    expect(inspected.output).not.toContain('"other"');
    expect(owners(inspected.db)).toEqual(Array(3).fill(['other', "target's"]));

    const deleted = cleanup({ ...confirmed, ...target });
    expect(deleted.status, deleted.output).toBe(0);
    expect(owners(deleted.db)).toEqual(Array(3).fill(['other']));
  });

  it.each<Record<string, string>>([
    { TARGET_INSTALLATION_ID: 'late' },
    { TARGET_HARDWARE_HASH: 'hardware-late', TARGET_HARDWARE_HASH_SALT_VERSION: '7' },
  ])('finds and frees a person whom the old Worker recorded after the migration by %j', (target) => {
    const oldTables = ['openrouter_entitlements', 'discord_identities'];
    const people = (db: DatabaseSync, table: string) =>
      db.prepare(`SELECT discord_user_ref AS person FROM ${table} ORDER BY person`).all().map(({ person }) => person);
    const run = (inputs: Record<string, string>) => cleanup(inputs, (db) => {
      for (const id of ['late', 'late-other']) {
        db.prepare(`INSERT INTO installations (installation_id, device_public_key, app_version, hardware_hash, hardware_hash_salt_version)
          VALUES (?, ?, '1.0.0', ?, 7)`).run(id, `key-${id}`, `hardware-${id}`);
        db.prepare(`INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
          VALUES (?, ?, 'active', 'now', 'now')`).run(`person-${id}`, id);
        db.prepare(`INSERT INTO openrouter_entitlements
          (installation_id, status, budget_usd, managed_credential_ref, discord_user_ref, discord_issue_status, verified_hardware_hash,
           verified_hardware_hash_salt_version) VALUES (?, 'active', 0.07, ?, ?, 'active', ?, 7)`)
          .run(id, `credential-${id}`, `person-${id}`, `hardware-${id}`);
      }
    });

    const inspected = run({ TARGET_MODE: 'inspect', ...target });
    expect(inspected.status, inspected.output).toBe(0);
    expect(inspected.output).toContain('"subject_ref":"person-late"');
    expect(inspected.output).not.toContain('late-other');
    expect(inspected.calls).toEqual(['WITH']);
    expect(inspected.db.prepare('SELECT COUNT(*) AS waiting FROM changed_old_entitlements').get()).toEqual({ waiting: 2 });
    inspected.db.close();

    const deleted = run({ ...confirmed, ...target });
    expect(deleted.status, deleted.output).toBe(0);
    for (const table of oldTables) expect(people(deleted.db, table)).toEqual(['other', 'person-late-other', "target's"]);
    expect(owners(deleted.db)).toEqual([
      ['late-other', 'other', "target's"], ['other', "target's"], ['late-other', 'other', "target's"],
    ]);
  });

  it.each<Record<string, string>>([
    { TARGET_INSTALLATION_ID: 'other', CONFIRM_DELETE: 'delete' },
    { TARGET_INSTALLATION_ID: 'other', TARGET_HARDWARE_HASH: 'hardware-other' },
    { TARGET_HARDWARE_HASH: 'hardware-other' },
    { TARGET_HARDWARE_HASH: 'hardware-other', TARGET_HARDWARE_HASH_SALT_VERSION: '7 OR 1' },
  ])('refuses %j before it reads anything', (inputs) => {
    const { status, calls, db } = cleanup({ ...confirmed, ...inputs });
    db.close();
    expect(status).toBe(1);
    expect(calls).toEqual([]);
  });
});
