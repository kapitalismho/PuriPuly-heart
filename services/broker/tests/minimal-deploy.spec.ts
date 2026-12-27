import { existsSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

import { afterAll, describe, expect, it } from 'vitest';

import { FOUNDATION_RESPONSE } from '../src/contract';
import {
  createDeployScenario, pendingMigrations, readEvents, readWorker, runDeployWorkflow, type DeployScenario,
} from './test-support/deploy-scenario';

const publicOrigins = ['https://puripuly-broker.salee.sarl', 'https://puripuly-heart-broker.kapitalismho.workers.dev'];
const publicProbes = publicOrigins.flatMap((origin) => [`GET ${origin}/healthz`, `GET ${origin}/v1/foundation`]);
const applyMigrations = { APPLY_MIGRATIONS: 'true' };
const scenarios: DeployScenario[] = [];

afterAll(() => {
  for (const { root } of scenarios) rmSync(root, { recursive: true, force: true });
});

function scenario(options: Parameters<typeof createDeployScenario>[0] = {}) {
  const value = createDeployScenario(options);
  scenarios.push(value);
  return value;
}

function execute(path: string, sql: string) {
  const db = new DatabaseSync(path);
  try {
    db.exec(sql);
  } finally {
    db.close();
  }
}

const stored = (value: DeployScenario) => ({
  broker: readFileSync(value.databasePath), relay: readFileSync(value.usageDatabasePath), worker: readWorker(value) as unknown,
});

const names = (value: DeployScenario) => readEvents(value).map(({ event }) => event);

describe.concurrent('production Broker deployment', { timeout: 60000 }, () => {
  const checked = { event: 'check', version: 'deployed-version', secret: 'synthetic-qq-secret' };

  it('deploys code alone without touching databases, secrets, policy or issued keys', async () => {
    const value = scenario({
      env: { NETWORK_IDENTITY_HMAC_KEY_VERSION_PRODUCTION: '9', NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS_PRODUCTION: '8' },
    });
    const before = stored(value);
    const worker = readWorker(value);
    const result = await runDeployWorkflow(value);

    expect(result.status, result.stderr).toBe(0);
    expect(stored(value)).toEqual({
      ...before,
      worker: {
        ...worker, deployments: 1,
        vars: { ...worker.vars, NETWORK_IDENTITY_HMAC_KEY_VERSION: '9', NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS: '8' },
      },
    });
    expect(names(value)).toEqual(['validate', 'relay-read', 'read', 'read', 'read', 'deploy', 'check']);
    expect(readEvents(value).at(-1)).toEqual(checked);
    expect(result.requests).toEqual(publicProbes);
    expect(result.stdout).toContain('Deployed Broker health and public foundation verified.');
    expect(existsSync(join(value.broker, '.deploy-direct'))).toBe(false);
  });

  it('applies the pending migrations on request, but never the held ones, and keeps existing records', async () => {
    const value = scenario({ pendingMigration: true, env: applyMigrations });
    const { relay } = stored(value);
    const result = await runDeployWorkflow(value);

    expect(result.status, result.stderr).toBe(0);
    expect(readEvents(value)).toEqual([
      { event: 'validate' }, { event: 'relay-read' }, { event: 'read' }, { event: 'read' },
      { event: 'migrate', pending: pendingMigrations }, { event: 'read' }, { event: 'deploy' }, checked,
    ]);
    expect(readFileSync(value.usageDatabasePath)).toEqual(relay);
    const db = new DatabaseSync(value.databasePath, { readOnly: true });
    try {
      expect(db.prepare(`SELECT name FROM sqlite_schema WHERE name IN
        ('managed_entitlements', 'telemetry_active_days', 'telemetry_subjects', 'referral_rewards', 'referral_codes') ORDER BY name`).all())
        .toEqual(['managed_entitlements', 'referral_codes', 'referral_rewards', 'telemetry_active_days', 'telemetry_subjects']
          .map((name) => ({ name })));
      expect(db.prepare('SELECT installation_id, device_public_key, value FROM installations, deploy_sentinel').all()).toEqual([
        { installation_id: 'synthetic-installation', device_public_key: 'synthetic-public-key', value: 'preserve-me' },
      ]);
      expect(db.prepare('SELECT provider_key_name, outcome, create_in_flight, legacy_cleanup_state FROM managed_operation_attempts').all())
        .toEqual([{
          provider_key_name: 'synthetic-provider-key-name', outcome: 'unknown', create_in_flight: 1, legacy_cleanup_state: 'resolved',
        }]);
    } finally {
      db.close();
    }
  });

  it.each<{
    name: string; options?: Parameters<typeof createDeployScenario>[0]; prepare?: (value: DeployScenario) => void;
    stderr?: string; events?: string[];
  }>([
    { name: 'an unclear migration choice', options: { env: { APPLY_MIGRATIONS: 'yes' } }, events: [] },
    { name: 'a missing QQ secret', options: { env: { ...applyMigrations, QQ_AUTH_HMAC_PSK: ' ' } }, stderr: 'QQ_AUTH_HMAC_PSK is required', events: [] },
    {
      name: 'another Worker name', events: [],
      prepare: ({ broker }) => {
        const path = join(broker, 'wrangler.jsonc');
        writeFileSync(path, readFileSync(path, 'utf8').replace('"name": "puripuly-heart-broker"', '"name": "other-worker"'));
      },
    },
    { name: 'a domain owned by someone else', options: { mode: 'foreign-domain' }, stderr: 'Custom Domains', events: ['validate'] },
    {
      name: 'an unfinished address-key migration', events: ['validate', 'relay-read', 'read', 'read'],
      prepare: ({ databasePath }) => execute(databasePath,
        "UPDATE broker_config SET value = json_set(value, '$.phase', 'dual_write') WHERE key = 'network_identity_migration'"),
    },
    {
      name: 'an empty database',
      prepare: ({ databasePath }) => {
        rmSync(databasePath);
        new DatabaseSync(databasePath).close();
      },
    },
    ...['DELETE FROM d1_migrations WHERE name = \'0009_chatbot_providers.sql\'', 'DROP TABLE provider_usage_daily'].map((sql) => ({
      name: `an outdated Relay (${sql})`, events: ['validate', 'relay-read'],
      stderr: 'deploy Relay and apply 0009_chatbot_providers.sql before Broker',
      prepare: ({ usageDatabasePath }: DeployScenario) => execute(usageDatabasePath, sql),
    })),
    {
      name: 'an unreadable Relay state', options: { mode: 'relay-malformed-rows' }, events: ['validate', 'relay-read'],
      stderr: 'deploy Relay and apply 0009_chatbot_providers.sql before Broker',
    },
    { name: 'pending migrations without a request to apply them', options: { env: {} } },
    {
      name: 'a gap in the applied migrations without a request to apply them', options: { pendingMigration: false, env: {} },
      prepare: ({ databasePath }) => execute(databasePath, "DELETE FROM d1_migrations WHERE name = '0020_network_identity_hmac.sql'"),
    },
    {
      name: 'a missing column that history says exists', options: { pendingMigration: false },
      stderr: 'cleanup schema is missing despite migration history',
      events: ['validate', 'relay-read', 'read', 'read', 'migrate', 'read'],
      prepare: ({ databasePath }) => execute(databasePath, 'ALTER TABLE managed_operation_attempts DROP COLUMN scan_offset'),
    },
  ])('changes nothing for $name', async ({ options, prepare, stderr = '', events }) => {
    const value = scenario({ pendingMigration: true, env: applyMigrations, ...options });
    prepare?.(value);
    const before = stored(value);
    const result = await runDeployWorkflow(value);

    expect(result.status).not.toBe(0);
    expect(result.stderr).toContain(stderr);
    expect(result.stderr).not.toContain('private-api-sentinel');
    expect(stored(value)).toEqual(before);
    if (events) expect(names(value)).toEqual(events);
    expect(names(value)).not.toContain('deploy');
    expect(result.requests).toEqual([]);
  });

  it.each([
    { mode: 'migration-failure', applied: [], events: ['migrate', 'migration-failed'] },
    { mode: 'final-read-failure', applied: pendingMigrations, events: ['migrate', 'read'] },
    { mode: 'deploy-failure', applied: pendingMigrations, events: ['migrate', 'read', 'deploy'] },
  ])('stops at a $mode', async ({ mode, applied, events }) => {
    const value = scenario({ pendingMigration: true, env: applyMigrations, mode });
    const { worker } = stored(value);
    const result = await runDeployWorkflow(value);

    expect(result.status).not.toBe(0);
    expect(names(value)).toEqual(['validate', 'relay-read', 'read', 'read', ...events]);
    expect(readWorker(value)).toEqual(worker);
    expect(result.requests).toEqual([]);
    const db = new DatabaseSync(value.databasePath, { readOnly: true });
    try {
      expect(db.prepare("SELECT name FROM d1_migrations WHERE name >= '0034_' ORDER BY name").all().map(({ name }) => name)).toEqual(applied);
    } finally {
      db.close();
    }
  });

  const { managedTrialPolicy: policy } = FOUNDATION_RESPONSE;
  const { voiceDecision } = policy.postReleaseRoutes;
  it.each([
    { name: 'is unhealthy', responses: { '/healthz': { status: 503 } }, failing: publicOrigins[0] },
    {
      name: 'allows another provider for voice decisions', failing: publicOrigins[0],
      responses: { '/v1/foundation': { body: {
        ...FOUNDATION_RESPONSE,
        managedTrialPolicy: { ...policy, postReleaseRoutes: {
          ...policy.postReleaseRoutes,
          voiceDecision: { ...voiceDecision, provider: { ...voiceDecision.provider, allow_fallbacks: true } },
        } },
      } } },
    },
    {
      name: 'only redirects from its old address', failing: publicOrigins[1],
      responses: { [`${publicOrigins[1]}/healthz`]: { status: 302, redirectToHealthyTarget: true } },
    },
  ])('fails when the deployed Broker $name', async ({ responses, failing }) => {
    const value = scenario();
    const result = await runDeployWorkflow(value, responses);
    expect(result.status).toBe(1);
    expect(result.stdout).not.toContain(`verified. Origin: ${failing}`);
    expect(result.stderr).toContain(`public foundation for ${failing}`);
    expect(result.redirectRequests).toEqual([]);
    expect(readWorker(value).deployments).toBe(1);
  });
});
