import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

import { parse } from 'yaml';

import { app } from '../../src/app';
import { BROKER_MIGRATION_FILENAMES } from './migrations';

const brokerRoot = fileURLToPath(new URL('../../', import.meta.url));
const relayRoot = fileURLToPath(new URL('../../../agent-relay/', import.meta.url));
const workflow = readFileSync(new URL('../../../../.github/workflows/deploy-broker-direct.yml', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const applyMigrationsDefault = String(parse(workflow).on.workflow_dispatch.inputs.apply_migrations.default ?? false);
export const shellPath = (path: string) => path.replaceAll('\\', '/');
export const bash = process.platform === 'win32'
  ? join(dirname(dirname(execFileSync('where.exe', ['git'], { encoding: 'utf8' }).trim().split(/\r?\n/u)[0]!)), 'bin', 'bash.exe')
  : 'bash';

type WorkflowStep = { name: string; condition?: string; script: string; directory: 'broker' | 'root' };
type DeployWorkflow = { jobs: Record<string, { steps: Array<{ name: string; env?: Record<string, string> }> }> };

function workflowSteps(source: string): WorkflowStep[] {
  const steps: WorkflowStep[] = [];
  for (const block of source.split(/(?=^      - name: )/mu).slice(1)) {
    const name = block.match(/^      - name: (.+)/u)![1];
    if (block.includes('\n        uses:') || name === 'Install workspace dependencies') continue;
    const condition = block.match(/^        if: (.+)$/mu)?.[1];
    if (condition && condition !== 'inputs.apply_migrations') throw new Error(`Unsupported workflow condition: ${condition}`);
    const match = block.match(/^        run: (.*)\n?/mu);
    if (!match) throw new Error(`Missing workflow script: ${name}`);
    let script = match[1];
    if (script === '|' || script === '>-') {
      const body = block.slice(match.index! + match[0].length).split('\n').map((line) => line.startsWith('          ') ? line.slice(10) : line);
      script = body.join(script === '>-' ? ' ' : '\n');
    }
    steps.push({ name, condition, script, directory: block.includes('working-directory: services/broker') ? 'broker' : 'root' });
  }
  return steps;
}

const steps = workflowSteps(workflow);
const { jobs } = parse(workflow) as DeployWorkflow;
const stepEnvironments = Object.fromEntries(Object.values(jobs)[0]!.steps.map(({ name, env }) => [name, env ?? {}]));
const stepVariables = Object.values(stepEnvironments).flatMap(Object.keys);
export const pendingMigrations = BROKER_MIGRATION_FILENAMES.filter((name) => name >= '0034_');
const brokerMigrationSql = new Map(
  BROKER_MIGRATION_FILENAMES.map((name) => [name, readFileSync(join(brokerRoot, 'migrations', name), 'utf8')] as const),
);
const relayMigrations = readdirSync(join(relayRoot, 'migrations'))
  .filter((name) => name.endsWith('.sql'))
  .sort()
  .map((name) => ({ name, sql: readFileSync(join(relayRoot, 'migrations', name), 'utf8') }));
const staticScenarioFiles = [
  { path: 'services/broker/src/trial-policy.ts', contents: readFileSync(join(brokerRoot, 'src/trial-policy.ts'), 'utf8') },
  { path: 'services/broker/scripts/render-production-wrangler-config.mjs', contents: readFileSync(join(brokerRoot, 'scripts/render-production-wrangler-config.mjs'), 'utf8') },
  { path: 'services/worker-deployment.mjs', contents: readFileSync(join(brokerRoot, '../worker-deployment.mjs'), 'utf8') },
  { path: 'services/broker/wrangler.jsonc', contents: readFileSync(join(brokerRoot, 'wrangler.jsonc'), 'utf8') },
  {
    path: 'services/broker/scripts/check-issuance.ts',
    contents: `import { appendFileSync, readFileSync } from 'node:fs';
const { QQ_AUTH_HMAC_PSK: secret, SCENARIO_ROOT: root, WRANGLER_OUTPUT_FILE_PATH: output } = process.env;
const { version_id: version } = JSON.parse(readFileSync(output, 'utf8'));
appendFileSync(root + '/events.jsonl', JSON.stringify({ event: 'check', version, secret }) + '\\n');
`,
  },
  ...BROKER_MIGRATION_FILENAMES.map((name) => ({
    path: `services/broker/migrations/${name}`,
    contents: brokerMigrationSql.get(name)!,
  })),
];
const initialWorkerJson = JSON.stringify({
  deployments: 0,
  secrets: { NETWORK_IDENTITY_HMAC_SECRET: 'deployed-only-current', NETWORK_IDENTITY_HMAC_SECRET_PREVIOUS: 'deployed-only-previous', OPENROUTER_MANAGEMENT_API_KEY: 'deployed-only-provider' },
  vars: { NETWORK_IDENTITY_HMAC_KEY_VERSION: '7', NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS: '6', NON_OWNED_RUNTIME_SETTING: 'preserve-me' },
  guardrail: { allowed_models: ['preserve-me'] },
  issuedKeys: [],
});
const scenarioBashEnv = `node() { '${shellPath(process.execPath)}' --import "$SCENARIO_PRELOAD" "$@"; }
${process.platform === 'win32' ? 'python3() { python "$@"; }\n' : ''}pnpm() { node "$SCENARIO_ROOT/ports.mjs" "$@"; }
curl() {
  local args=()
  for arg in "$@"; do
    if [[ "$arg" == https://puripuly-broker.salee.sarl/* || "$arg" == https://puripuly-heart-broker.kapitalismho.workers.dev/* ]]; then
      local rest="\${arg#https://}"
      args+=(--header "X-Deployment-Probe-Origin: https://\${rest%%/*}" "$LOCAL_HTTP_URL/\${rest#*/}")
    elif [[ "$arg" == http://* || "$arg" == https://* ]]; then
      return 97
    else
      args+=("$arg")
    fi
  done
  command curl "\${args[@]}"
}
sleep() { :; }
`;

export interface DeployScenario {
  root: string;
  broker: string;
  databasePath: string;
  usageDatabasePath: string;
  workerPath: string;
  env: NodeJS.ProcessEnv;
}

const databaseTemplates = new Map<boolean, { broker: Buffer; usage: Buffer }>();

function databaseTemplate(pendingMigration: boolean) {
  const cached = databaseTemplates.get(pendingMigration);
  if (cached) return cached;
  const root = mkdtempSync(join(tmpdir(), 'broker-minimal-deploy-template-'));
  try {
    const databasePath = join(root, 'synthetic.sqlite');
    const usageDatabasePath = join(root, 'synthetic-usage.sqlite');
    writeBrokerDatabase(databasePath, pendingMigration);
    writeUsageDatabase(usageDatabasePath);
    const template = { broker: readFileSync(databasePath), usage: readFileSync(usageDatabasePath) };
    databaseTemplates.set(pendingMigration, template);
    return template;
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

function writeBrokerDatabase(databasePath: string, pendingMigration: boolean) {
  const db = new DatabaseSync(databasePath);
  try {
    for (const name of BROKER_MIGRATION_FILENAMES) {
      if (name > '0024_allow_unattributed_request_events.sql') break;
      db.exec(brokerMigrationSql.get(name)!);
    }
    db.exec(`
      INSERT INTO managed_operations
        (operation_id, issue_source, subject_ref, state, attempt_count, current_attempt_index, resume_token_hash, auth_expires_at, client_action)
      VALUES
        ('ph-mop-v1_synthetic', 'qq', 'synthetic-subject', 'CREATE_UNKNOWN', 1, 1, 'ph-mop-resume-v1_${'a'.repeat(64)}', '2099-01-01', 'wait');
      INSERT INTO managed_operation_attempts (operation_id, attempt_index, provider_key_name, outcome)
      VALUES ('ph-mop-v1_synthetic', 1, 'synthetic-provider-key-name', 'unknown');
    `);
    for (const name of BROKER_MIGRATION_FILENAMES) {
      if (name <= '0024_allow_unattributed_request_events.sql' || name.startsWith('0025_')
        || name.startsWith('0027_') || (pendingMigration && pendingMigrations.includes(name))) continue;
      db.exec(brokerMigrationSql.get(name)!);
    }
    db.exec('CREATE TABLE d1_migrations (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, applied_at TEXT DEFAULT CURRENT_TIMESTAMP)');
    for (const name of BROKER_MIGRATION_FILENAMES) {
      if (name.startsWith('0025_') || name.startsWith('0027_') || (pendingMigration && pendingMigrations.includes(name))) continue;
      db.prepare('INSERT INTO d1_migrations (name) VALUES (?)').run(name);
    }
    db.prepare("UPDATE broker_config SET value = ? WHERE key = 'fingerprint_salt'").run(JSON.stringify({ current: { salt: 'synthetic-initialized-salt', version: 1 }, previous: null, rotated_at: null }));
    db.exec("INSERT INTO installations (installation_id, device_public_key, app_version) VALUES ('synthetic-installation', 'synthetic-public-key', 'synthetic'); CREATE TABLE deploy_sentinel (value TEXT); INSERT INTO deploy_sentinel VALUES ('preserve-me');");
  } finally {
    db.close();
  }
}

function writeUsageDatabase(usageDatabasePath: string) {
  const usageDb = new DatabaseSync(usageDatabasePath);
  try {
    usageDb.exec('CREATE TABLE d1_migrations (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE)');
    for (const { name, sql } of relayMigrations) {
      usageDb.exec(sql);
      usageDb.prepare('INSERT INTO d1_migrations (name) VALUES (?)').run(name);
    }
    usageDb.exec("CREATE TABLE relay_deploy_sentinel (value TEXT); INSERT INTO relay_deploy_sentinel VALUES ('preserve-relay');");
  } finally {
    usageDb.close();
  }
}

export function createDeployScenario(options: {
  pendingMigration?: boolean;
  env?: Record<string, string | undefined>;
  mode?: string;
} = {}): DeployScenario {
  const root = mkdtempSync(join(tmpdir(), 'broker-minimal-deploy-'));
  const broker = join(root, 'services', 'broker');
  for (const dir of [broker, join(broker, 'scripts'), join(broker, 'migrations'), join(broker, 'src')]) mkdirSync(dir, { recursive: true });
  for (const file of staticScenarioFiles) writeFileSync(join(root, file.path), file.contents);
  const template = databaseTemplate(options.pendingMigration ?? false);
  const databasePath = join(root, 'synthetic.sqlite');
  writeFileSync(databasePath, template.broker);
  const usageDatabasePath = join(root, 'synthetic-usage.sqlite');
  writeFileSync(usageDatabasePath, template.usage);
  const workerPath = join(root, 'worker.json');
  writeFileSync(workerPath, initialWorkerJson);
  writeFileSync(join(root, 'ports.mjs'), cloudflarePort);
  writeFileSync(join(root, 'bash-env.sh'), scenarioBashEnv);
  return {
    root,
    broker,
    databasePath,
    usageDatabasePath,
    workerPath,
    env: {
      PATH: process.env.PATH,
      SystemRoot: process.env.SystemRoot,
      TEMP: process.env.TEMP,
      HOME: shellPath(root),
      BASH_ENV: shellPath(join(root, 'bash-env.sh')),
      SCENARIO_ROOT: shellPath(root),
      SCENARIO_PRELOAD: new URL('./deploy-preload.mjs', import.meta.url).href,
      MODE: options.mode ?? '',
      GITHUB_REF: 'refs/heads/dev',
      CONFIRM_PRODUCTION_DEPLOY: 'deploy puripuly-heart-broker from dev',
      CLOUDFLARE_API_TOKEN: 'synthetic-cloudflare-token',
      CLOUDFLARE_ACCOUNT_ID: 'a'.repeat(32),
      QQ_AUTH_HMAC_PSK: 'synthetic-qq-secret',
      BROKER_D1_DATABASE_ID_PRODUCTION: '22222222-2222-4222-8222-222222222222',
      AGENT_USAGE_D1_DATABASE_ID_PRODUCTION: '11111111-1111-4111-8111-111111111111',
      BROKER_CANONICAL_WORKERS_DEV_URL: 'https://puripuly-heart-broker.kapitalismho.workers.dev',
      NETWORK_IDENTITY_HMAC_KEY_VERSION_PRODUCTION: '7',
      NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS_PRODUCTION: '',
      ...options.env,
    } as NodeJS.ProcessEnv,
  };
}

export type PublicResponse = { status?: number; body?: unknown; redirectToHealthyTarget?: boolean };

export async function runDeployWorkflow(scenario: DeployScenario, responses: Partial<Record<string, PublicResponse>> = {}) {
  const requests: string[] = [];
  const redirectRequests: string[] = [];
  const server = createServer(async (request, response) => {
    const url = request.url!;
    const redirectTarget = url.startsWith('/redirect-target/');
    const path = redirectTarget ? url.slice('/redirect-target'.length) : url;
    const target = `${request.headers['x-deployment-probe-origin']}${path}`;
    if (redirectTarget) redirectRequests.push(`${request.method} ${url}`);
    else requests.push(`${request.method} ${target}`);
    if (!['/healthz', '/v1/foundation'].includes(path) || request.method !== 'GET') {
      response.writeHead(500).end('Unexpected request');
      return;
    }
    const effective = JSON.parse(readFileSync(scenario.workerPath, 'utf8'));
    const actual = await app.request(`http://synthetic.local${path}`);
    const override = redirectTarget ? undefined : responses[target] ?? responses[path];
    response.writeHead(override?.status ?? (redirectTarget || effective.deployments ? actual.status : 503), {
      'Content-Type': 'application/json',
      ...(override?.redirectToHealthyTarget ? { Location: `/redirect-target${path}` } : {}),
    });
    response.end(override && 'body' in override ? (typeof override.body === 'string' ? override.body : JSON.stringify(override.body)) : await actual.text());
  });
  const listening = once(server, 'listening');
  server.listen(0, '127.0.0.1');
  await listening;
  const address = server.address() as { port: number };
  const env: NodeJS.ProcessEnv = {
    APPLY_MIGRATIONS: applyMigrationsDefault,
    ...scenario.env,
    LOCAL_HTTP_URL: `http://127.0.0.1:${address.port}`,
  };
  const executed: string[] = [];
  let stdout = '';
  let stderr = '';
  try {
    for (const [path, response] of Object.entries(responses)) {
      if (!response?.redirectToHealthyTarget) continue;
      const destination = new URL(path, 'http://synthetic.local').pathname;
      const healthy = await fetch(`${env.LOCAL_HTTP_URL}/redirect-target${destination}`, { redirect: 'error' });
      const payload = await healthy.json();
      if (healthy.status !== 200 || !payload || typeof payload !== 'object'
        || !('service' in payload) || payload.service !== 'puripuly-heart-broker') {
        throw new Error('Controlled redirect target is not healthy.');
      }
    }
    redirectRequests.length = 0;
    for (const step of steps) {
      if (step.condition && env.APPLY_MIGRATIONS !== 'true') continue;
      const scriptPath = join(scenario.root, 'step.sh');
      writeFileSync(scriptPath, step.script);
      executed.push(step.name);
      const stepEnv = { ...env };
      const declared = stepEnvironments[step.name]!;
      for (const name of stepVariables) if (!(name in declared)) delete stepEnv[name];
      for (const [name, value] of Object.entries(declared)) {
        if (value.includes('runner.temp')) stepEnv[name] = value.replace('${{ runner.temp }}', shellPath(scenario.root));
      }
      const child = spawn(bash, ['--noprofile', '--norc', '-e', '-o', 'pipefail', shellPath(scriptPath)], {
        cwd: step.directory === 'broker' ? scenario.broker : scenario.root,
        env: stepEnv,
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      child.stdout.on('data', (data) => { stdout += String(data); });
      child.stderr.on('data', (data) => { stderr += String(data); });
      const [status] = await once(child, 'close');
      if (status !== 0) return { status, stdout, stderr, executed, requests, redirectRequests };
    }
    return { status: 0, stdout, stderr, executed, requests, redirectRequests };
  } finally {
    await promisify(server.close.bind(server))();
  }
}

export function readWorker(scenario: DeployScenario) {
  return JSON.parse(readFileSync(scenario.workerPath, 'utf8'));
}

export function readEvents(scenario: DeployScenario): Array<{ event: string; [key: string]: unknown }> {
  try {
    return readFileSync(join(scenario.root, 'events.jsonl'), 'utf8').trim().split('\n').map((line) => JSON.parse(line));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return [];
    throw error;
  }
}

const cloudflarePort = `import assert from 'node:assert/strict';
import { appendFileSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
const root = process.env.SCENARIO_ROOT;
const args = process.argv.slice(2);
const event = (value) => appendFileSync(join(root, 'events.jsonl'), JSON.stringify(value) + '\\n');
const forbidden = () => { event({ event: 'forbidden', args }); throw new Error('Unexpected mutation or external command'); };
assert.deepEqual(args.slice(0, 2), ['exec', 'wrangler']);
const configPath = args[args.indexOf('--config') + 1];
const config = JSON.parse(readFileSync(configPath, 'utf8').replace(/^\\s*\\/\\/.*$/gm, ''));
assert.equal(config.name, 'puripuly-heart-broker');
assert.equal(config.account_id, process.env.CLOUDFLARE_ACCOUNT_ID);
assert.equal(config.workers_dev, true);
assert.deepEqual(config.routes, [{ pattern: 'puripuly-broker.salee.sarl', zone_name: 'salee.sarl', custom_domain: true }]);
const brokerBinding = config.d1_databases.find((database) => database.binding === 'BROKER_DB');
assert.equal(brokerBinding.database_name, 'puripuly-heart-broker');
assert.equal(brokerBinding.database_id, process.env.BROKER_D1_DATABASE_ID_PRODUCTION);
if (args[2] === 'd1' && args[3] === 'migrations') {
  assert.deepEqual(config.d1_databases, [brokerBinding]);
} else {
  assert.equal(config.d1_databases.length, 2);
  const usageBinding = config.d1_databases.find((database) => database.binding === 'AGENT_USAGE_DB');
  assert.equal(usageBinding.database_name, 'puripuly-heart-agent-usage');
  assert.equal(usageBinding.database_id, process.env.AGENT_USAGE_D1_DATABASE_ID_PRODUCTION);
  assert.notEqual(usageBinding.database_id, brokerBinding.database_id);
}
const databasePath = join(root, 'synthetic.sqlite');
if (args[2] === 'types') {
  event({ event: 'validate' });
} else if (args[2] === 'd1' && args[3] === 'execute') {
  const usageRead = args[4] === 'puripuly-heart-agent-usage';
  if (!usageRead && args[4] !== 'puripuly-heart-broker') forbidden();
  assert(args.includes('--remote') && args.includes('--json'));
  const sql = args[args.indexOf('--command') + 1];
  if (!args.includes('--command') || !sql.startsWith('SELECT ') || args.includes('--file')) forbidden();
  event({ event: usageRead ? 'relay-read' : 'read' });
  if (usageRead) {
    assert(sql.includes('pragma_table_info') && sql.includes('usage_daily') && sql.includes('photo_admissions'));
    if (process.env.MODE === 'relay-malformed-rows') { process.stdout.write(JSON.stringify([{ success: true, results: [null] }])); process.exit(0); }
  } else if (process.env.MODE === 'final-read-failure' && sql.includes("'migration' AS kind")) process.exit(32);
  const db = new DatabaseSync(usageRead ? join(root, 'synthetic-usage.sqlite') : databasePath, { readOnly: true });
  try { process.stdout.write(JSON.stringify([{ success: true, results: db.prepare(sql).all() }])); }
  finally { db.close(); }
} else if (args[2] === 'd1' && args[3] === 'migrations' && args[4] === 'apply') {
  assert.equal(process.env.APPLY_MIGRATIONS, 'true');
  assert.equal(args[5], 'puripuly-heart-broker');
  assert(args.includes('--remote'));
  const dir = resolve(dirname(configPath), brokerBinding.migrations_dir);
  const names = readdirSync(dir).sort();
  const db = new DatabaseSync(databasePath);
  try {
    assert(!names.some((name) => name.startsWith('0025_') || name.startsWith('0027_')));
    const applied = new Set(db.prepare('SELECT name FROM d1_migrations').all().map((row) => row.name));
    const pending = names.filter((name) => !applied.has(name));
    event({ event: 'migrate', pending });
    for (const name of pending) {
      db.exec('BEGIN');
      try {
        db.exec(readFileSync(join(dir, name), 'utf8'));
        if (process.env.MODE === 'migration-failure') db.exec('INSERT INTO nonexistent_failure_probe VALUES (1)');
        db.prepare('INSERT INTO d1_migrations (name) VALUES (?)').run(name);
        db.exec('COMMIT');
      } catch (error) {
        db.exec('ROLLBACK');
        event({ event: 'migration-failed' });
        process.exitCode = 37;
        break;
      }
    }
  } finally { db.close(); }
} else if (args[2] === 'deploy') {
  const db = new DatabaseSync(databasePath, { readOnly: true });
  try { assert(db.prepare(\"SELECT name FROM pragma_table_info('managed_operation_attempts') WHERE name = 'cleanup_token'\").get()); }
  finally { db.close(); }
  assert.deepEqual(config.version_metadata, { binding: 'CF_VERSION_METADATA' });
  event({ event: 'deploy' });
  if (process.env.MODE === 'deploy-failure') process.exit(41);
  const path = join(root, 'worker.json');
  const worker = JSON.parse(readFileSync(path, 'utf8'));
  worker.vars = { ...(args.includes('--keep-vars') ? worker.vars : {}), ...config.vars };
  worker.deployments++;
  writeFileSync(path, JSON.stringify(worker));
  writeFileSync(process.env.WRANGLER_OUTPUT_FILE_PATH, JSON.stringify({ type: 'deploy', version_id: 'deployed-version' }) + '\\n');
} else forbidden();
`;
