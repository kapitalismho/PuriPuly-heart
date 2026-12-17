import { readFileSync, readdirSync, rmSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';

import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';

import {
  createDeployScenario, readEvents, readWorker, runDeployWorkflow,
  type DeployScenario, type DeployScenarioOptions, type WorkerState,
} from './test-support/deploy-scenario';

const scenarios: DeployScenario[] = [];
const codeOnlyInputs = [
  { selection: 'workflow default', env: {} },
  { selection: 'explicit false', env: { APPLY_MIGRATIONS: 'false' } },
];

beforeAll(() => {
  vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('External networking is forbidden.'));
});
afterAll(() => {
  vi.restoreAllMocks();
  for (const value of scenarios.splice(0)) rmSync(value.root, { recursive: true, force: true });
});

function scenario(options: DeployScenarioOptions = {}) {
  const value = createDeployScenario(options);
  scenarios.push(value);
  return value;
}

async function deploy(value: DeployScenario) {
  const result = await runDeployWorkflow(value);
  expect(result.executed.at(-1)).toBe('Remove ephemeral deployment files');
  expect(readdirSync(value.runnerTemp)).toEqual([]);
  expect(result.forbiddenAccess).toEqual([]);
  expect(readEvents(value).filter(({ event }) => event === 'forbidden')).toEqual([]);
  return result;
}

function changeDatabase(value: DeployScenario, sql: string) {
  const database = new DatabaseSync(value.databasePath);
  try { database.exec(sql); }
  finally { database.close(); }
}

function records(value: DeployScenario) {
  const database = new DatabaseSync(value.databasePath, { readOnly: true });
  try {
    return {
      usage: database.prepare('SELECT * FROM usage_daily').all(),
      support: database.prepare('SELECT * FROM support_daily').all(),
      turns: database.prepare('SELECT installation_hash, turn_id, utc_date FROM prompt_turns').all(),
      slots: database.prepare('SELECT * FROM request_slots ORDER BY installation_hash, slot').all(),
      sentinel: database.prepare('SELECT * FROM deploy_sentinel').all(),
    };
  } finally { database.close(); }
}

function expectAdmissionMigration(value: DeployScenario) {
  const database = new DatabaseSync(value.databasePath, { readOnly: true });
  try {
    expect(database.prepare('SELECT name FROM d1_migrations ORDER BY name').all()).toEqual(
      readdirSync(new URL('../migrations/', import.meta.url)).filter((name) => name.endsWith('.sql')).sort().map((name) => ({ name })),
    );
    expect(database.prepare('SELECT expires_at, model_admissions, classifier_admitted FROM prompt_turns').all()).toEqual([
      { expires_at: 0, model_admissions: 15, classifier_admitted: 1 },
    ]);
    expect(database.prepare('SELECT * FROM protocol_daily').all()).toEqual([]);
  } finally { database.close(); }
}

function deployed(before: WorkerState) {
  return { ...before, deployments: before.deployments + 1,
    vars: { ...before.vars, AGENT_DECISION_MODE: 'chain', AGENT_MUSE_MODE: 'qualified', GEMINI_DECISION_TIER: 'free' } };
}

describe.concurrent('minimal production Relay deployment', { timeout: 60000 }, () => {
  it.each(codeOnlyInputs)('deploys code only with $selection while preserving database bytes and deployed secrets', async ({ env }) => {
    const value = scenario({ env });
    const databaseBefore = readFileSync(value.databasePath);
    const workerBefore = readWorker(value);
    const result = await deploy(value);

    expect(result.status, result.stderr).toBe(0);
    expect(readFileSync(value.databasePath)).toEqual(databaseBefore);
    expect(readWorker(value)).toEqual(deployed(workerBefore));
    expect(readEvents(value).filter(({ event }) => event === 'migrate')).toEqual([]);
    expect(readEvents(value).filter(({ event }) => event === 'deploy')).toHaveLength(1);
    expect(result.stdout).toContain('"status":"rejection_smoke_passed"');
    expect(result.requests).toHaveLength(26);
    expect(result.requests.filter((request) => request.includes('https://puripuly-relay.salee.sarl'))).toHaveLength(13);
    expect(result.requests.filter((request) => request.includes('https://puripuly-heart-agent-relay.kapitalismho.workers.dev'))).toHaveLength(13);
    expect(result.storageRequests.every((request) => request.startsWith('GET '))).toBe(true);
  });

  it('applies pending route cutover with chat stopped and retains accounting and support data', async () => {
    const value = scenario({ pendingFrom: '0009', env: { APPLY_MIGRATIONS: 'true' } });
    changeDatabase(value, `INSERT INTO request_slots VALUES
      ('installation', 0, 'old-chat', 'turn', 0, 1), ('installation', 2, 'support', NULL, 0, (unixepoch() + 60) * 1000)`);
    const before = records(value);
    const workerBefore = readWorker(value);
    const result = await deploy(value);
    expect(result.status, result.stderr).toBe(0);
    expect(records(value)).toEqual(before);
    expectAdmissionMigration(value);
    expect(readWorker(value)).toEqual(deployed(workerBefore));
  });

  it('blocks a pending route cutover before mutation while chat admissions remain live', async () => {
    const value = scenario({ pendingFrom: '0009', env: { APPLY_MIGRATIONS: 'true' } });
    changeDatabase(value, `INSERT INTO request_slots VALUES
      ('installation', 1, 'owner', 'turn', 0, (unixepoch() + 60) * 1000)`);
    const before = readFileSync(value.databasePath);
    const worker = readWorker(value);
    const result = await deploy(value);
    expect(result.status).not.toBe(0);
    expect(result.stderr).toContain('chat admissions have not drained');
    expect(readFileSync(value.databasePath)).toEqual(before);
    expect(readWorker(value)).toEqual(worker);
    expect(readEvents(value).some(({ event }) => event === 'migrate' || event === 'deploy')).toBe(false);
  });

  it('permits explicitly selected migration maintenance with no pending migration and no database write', async () => {
    const value = scenario({ env: { APPLY_MIGRATIONS: 'true' } });
    const before = readFileSync(value.databasePath);
    const result = await deploy(value);
    expect(result.status, result.stderr).toBe(0);
    expect(readFileSync(value.databasePath)).toEqual(before);
    expect(readEvents(value)).toContainEqual({ event: 'migrate', pending: [] });
    expect(readWorker(value).deployments).toBe(1);
  });

  it('rejects invalid preparation before remote access or mutation', async () => {
    const value = scenario({ env: { APPLY_MIGRATIONS: 'true', CLOUDFLARE_API_TOKEN: '' } });
    const before = readFileSync(value.databasePath);
    const workerBefore = readWorker(value);
    const result = await deploy(value);
    expect(result.status).not.toBe(0);
    expect(readFileSync(value.databasePath)).toEqual(before);
    expect(readWorker(value)).toEqual(workerBefore);
    expect(readEvents(value)).toEqual([]);
    expect(result.requests).toEqual([]);
    expect(result.storageRequests).toEqual([]);
  });

  it('fails domain ownership preflight before D1 and opted-in writes', async () => {
    const value = scenario({ mode: 'foreign-domain', pendingFrom: '0009', env: { APPLY_MIGRATIONS: 'true' } });
    const before = readFileSync(value.databasePath);
    const workerBefore = readWorker(value);
    const result = await deploy(value);
    expect(result.status).toBe(1);
    expect(result.failedStep).toBe('Verify production Cloudflare target and domain ownership');
    expect(readEvents(value)).toEqual([]);
    expect(readFileSync(value.databasePath)).toEqual(before);
    expect(readWorker(value)).toEqual(workerBefore);
  });

  it('allows the same Worker and managed DNS on redeploy but still requires the legacy origin to pass smoke', async () => {
    const redeploy = await deploy(scenario({ mode: 'managed-domain' }));
    expect(redeploy.status, redeploy.stderr).toBe(0);
    const brokenLegacy = await deploy(scenario({ mode: 'legacy-smoke-failure' }));
    expect(brokenLegacy.status).toBe(1);
    expect(brokenLegacy.requests).toHaveLength(14);
    expect(brokenLegacy.stderr).toContain('https://puripuly-heart-agent-relay.kapitalismho.workers.dev: Relay smoke rejection mismatch');
  });

  it.each(codeOnlyInputs)('blocks pending migrations with $selection before mutation or deployment', async ({ env }) => {
    const value = scenario({ pendingFrom: '0009', env });
    const before = readFileSync(value.databasePath);
    const workerBefore = readWorker(value);
    const result = await deploy(value);
    expect(result.status, 'Pending ordinary migrations require explicit opt-in.').not.toBe(0);
    expect(result.failedStep).toBe('Require deploy-ready relay schema');
    expect(readFileSync(value.databasePath)).toEqual(before);
    expect(readWorker(value)).toEqual(workerBefore);
    expect(readEvents(value).some(({ event }) => event === 'migrate' || event === 'deploy')).toBe(false);
    expect(result.requests).toEqual([]);
  });

  it('never bootstraps an empty database even with migration opt-in', async () => {
    const value = scenario({ env: { APPLY_MIGRATIONS: 'true' } });
    rmSync(value.databasePath);
    new DatabaseSync(value.databasePath).close();
    const result = await deploy(value);
    expect(result.status).not.toBe(0);
    expect(readFileSync(value.databasePath)).toHaveLength(0);
    expect(readWorker(value).deployments).toBe(0);
    expect(readEvents(value).some(({ event }) => event === 'migrate' || event === 'deploy')).toBe(false);
    expect(result.requests).toEqual([]);
  });

  it('stops migration-failure without deploying or retaining partial migration effects', async () => {
    const value = scenario({ pendingFrom: '0009', env: { APPLY_MIGRATIONS: 'true' }, mode: 'migration-failure' });
    const before = readFileSync(value.databasePath);
    const workerBefore = readWorker(value);
    const result = await deploy(value);
    expect(result.status).not.toBe(0);
    expect(result.failedStep).toBe('Apply explicitly selected relay migrations');
    expect(readFileSync(value.databasePath)).toEqual(before);
    expect(readWorker(value)).toEqual(workerBefore);
    expect(readEvents(value).some(({ event }) => event === 'deploy')).toBe(false);
    expect(result.requests).toEqual([]);
  });

  it.each(['final-read-failure', 'deploy-failure', 'smoke-failure'])(
    'leaves successfully committed migration data and journal intact after %s', async (mode) => {
      const value = scenario({ pendingFrom: '0009', env: { APPLY_MIGRATIONS: 'true' }, mode });
      const before = records(value);
      const workerBefore = readWorker(value);
      const result = await deploy(value);
      expect(result.status).not.toBe(0);
      expect(records(value)).toEqual(before);
      expectAdmissionMigration(value);
      expect(readWorker(value)).toEqual(mode === 'smoke-failure' ? deployed(workerBefore) : workerBefore);
      if (mode === 'final-read-failure') expect(readEvents(value).some(({ event }) => event === 'deploy')).toBe(false);
      if (mode === 'smoke-failure') {
        expect(result.failedStep).toBe('Smoke endpoint authentication and protocol rejection without model calls');
        expect(result.requests.filter((request) => request.includes('https://puripuly-relay.salee.sarl')))
          .toEqual(['GET https://puripuly-relay.salee.sarl/deployment-smoke-not-an-endpoint']);
        expect(result.requests.filter((request) => request.includes('https://puripuly-heart-agent-relay.kapitalismho.workers.dev'))).toHaveLength(13);
        expect(result.stdout).toContain('"origin":"https://puripuly-heart-agent-relay.kapitalismho.workers.dev","status":"rejection_smoke_passed"');
        expect(result.stdout).not.toContain('"origin":"https://puripuly-relay.salee.sarl","status":"rejection_smoke_passed"');
      } else {
        expect(result.requests).toEqual([]);
        expect(result.stdout).not.toContain('"status":"rejection_smoke_passed"');
      }
    },
  );
});
