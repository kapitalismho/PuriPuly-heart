import { mkdtemp, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath } from 'node:url';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { confirmation, deploymentOrigin, guardDeployment, prepareDeployment, verifyChatCutover, verifyDeploymentSchema } from '../operations/prepare-deployment.mjs';
import relay from '../src/index';
import { decider, google, muse, terra } from '../src/providers';
import { terraDailyTokens } from '../src/usage';
import { accountingDatabase, authHeaders, decisionResult, relayEvents, responseEvents, testEnv } from './fixtures';

const commit = '1'.repeat(40);
const base = {
  GITHUB_EVENT_NAME: 'workflow_dispatch', GITHUB_REF: 'refs/heads/dev', GITHUB_SHA: commit,
  REVIEWED_COMMIT: commit, CONFIRM_PRODUCTION_DEPLOY: confirmation,
  AGENT_SERVICE_ENABLED: 'false', SUPPORT_REPORTS_ENABLED: 'false',
  AGENT_RELAY_CANONICAL_WORKERS_DEV_URL: 'https://puripuly-heart-agent-relay.kapitalismho.workers.dev',
  CLOUDFLARE_ACCOUNT_ID: 'a'.repeat(32), CLOUDFLARE_API_TOKEN: 'synthetic-cf-token-not-real',
  AGENT_USAGE_D1_DATABASE_ID_PRODUCTION: '11111111-1111-4111-8111-111111111111',
  BROKER_D1_DATABASE_ID_PRODUCTION: '22222222-2222-4222-8222-222222222222',
  PURI_TOKEN_SECRET_PRODUCTION: 'synthetic-deployment-token-at-least-32-bytes',
  GITHUB_SERVER_URL: 'https://github.com', GITHUB_REPOSITORY: 'synthetic/repo', GITHUB_RUN_ID: '123', GITHUB_RUN_ATTEMPT: '2',
};
const temporary: string[] = [];
async function directory() {
  const path = await mkdtemp(join(tmpdir(), 'relay-deployment-test-'));
  temporary.push(path);
  return path;
}
afterEach(async () => {
  await Promise.all(temporary.splice(0).map((path) => rm(path, { recursive: true, force: true })));
  vi.restoreAllMocks();
});

const desired = { id: 'support-report-retention-30d', enabled: true, conditions: { prefix: 'support/' },
  deleteObjectsTransition: { condition: { type: 'Age', maxAge: 2592000 } } };

async function storage<T>(run: (fetcher: typeof fetch, calls: string[]) => Promise<T>, options: {
  publicAccess?: boolean; customDomains?: unknown[]; rules?: unknown[];
} = {}) {
  const calls: string[] = [];
  const server = createServer((request, response) => {
    calls.push(`${request.method} ${request.url}`);
    const result = request.url?.endsWith('/domains/managed') ? { enabled: options.publicAccess ?? false }
      : request.url?.endsWith('/domains/custom') ? { domains: options.customDomains ?? [] } : { rules: options.rules ?? [desired] };
    response.writeHead(200, { 'content-type': 'application/json' });
    response.end(JSON.stringify({ success: true, result }));
  });
  const ready = Promise.withResolvers<void>();
  server.once('error', ready.reject);
  server.listen(0, '127.0.0.1', ready.resolve);
  await ready.promise;
  const port = (server.address() as AddressInfo).port;
  const fetcher: typeof fetch = (input, init) => {
    const url = new URL(String(input));
    expect(url.origin).toBe('https://api.cloudflare.com');
    expect(init?.method).toBe('GET');
    return fetch(`http://127.0.0.1:${port}${url.pathname}`, init);
  };
  try { return await run(fetcher, calls); }
  finally {
    const closed = Promise.withResolvers<void>();
    server.close((error) => error ? closed.reject(error) : closed.resolve());
    await closed.promise;
  }
}

const cutoverVersionId = '22222222-3333-4444-8888-999999999999';
const cutoverScriptUrl = `https://api.cloudflare.com/client/v4/accounts/${base.CLOUDFLARE_ACCOUNT_ID}/workers/scripts/puripuly-heart-agent-relay`;
const drainedCutoverPayload = [{ success: true, results: [{ drained: 1 }] }];

function cutoverDeployment(overrides: Record<string, unknown> = {}) {
  return {
    deployments: [{
      strategy: 'percentage',
      created_on: new Date(Date.now() - 7 * 60_000).toISOString(),
      versions: [{ version_id: cutoverVersionId, percentage: 100 }],
      ...overrides,
    }],
  };
}

function cutoverVersion(overrides: Record<string, unknown> = {}) {
  return {
    id: cutoverVersionId,
    resources: { bindings: [
      { name: 'AGENT_SERVICE_ENABLED', type: 'plain_text', text: 'false' },
      { name: 'AGENT_USAGE_DB', type: 'd1', id: base.AGENT_USAGE_D1_DATABASE_ID_PRODUCTION },
    ] },
    ...overrides,
  };
}

interface CutoverResponses {
  deployments?: unknown;
  deploymentsResponse?: Response;
  version?: unknown;
  versionResponse?: Response;
}

function cutoverFetcher(responses: CutoverResponses = {}) {
  const calls: string[] = [];
  const fetcher: typeof fetch = async (input, init) => {
    const url = input instanceof Request ? input.url : String(input);
    calls.push(`${init?.method} ${url}`);
    expect(init?.method).toBe('GET');
    expect(init?.redirect).toBe('error');
    expect(init?.signal).toBeInstanceOf(AbortSignal);
    expect(new Headers(init?.headers).get('authorization')).toBe(`Bearer ${base.CLOUDFLARE_API_TOKEN}`);
    if (url === `${cutoverScriptUrl}/deployments`) {
      return responses.deploymentsResponse ?? Response.json({ success: true, result: responses.deployments ?? cutoverDeployment() });
    }
    if (url === `${cutoverScriptUrl}/versions/${cutoverVersionId}`) {
      return responses.versionResponse ?? Response.json({ success: true, result: responses.version ?? cutoverVersion() });
    }
    throw new Error(`Unexpected cutover metadata request: ${url}`);
  };
  return { fetcher, calls };
}

describe('manual relay deployment preparation', () => {
  it('accepts only confirmed manual dev dispatch with identical reviewed, dispatch and checkout SHAs', () => {
    expect(() => guardDeployment(base, commit)).not.toThrow();
    for (const change of [{ GITHUB_EVENT_NAME: 'push' }, { GITHUB_REF: 'refs/heads/release' },
      { CONFIRM_PRODUCTION_DEPLOY: `${confirmation} ` }, { REVIEWED_COMMIT: 'dev' },
      { REVIEWED_COMMIT: 'A'.repeat(40) }, { REVIEWED_COMMIT: '2'.repeat(40) }, { GITHUB_SHA: '2'.repeat(40) },
      { AGENT_SERVICE_ENABLED: '' }, { SUPPORT_REPORTS_ENABLED: 'TRUE' }]) {
      expect(() => guardDeployment({ ...base, ...change }, commit)).toThrow();
    }
    expect(() => guardDeployment(base, '2'.repeat(40))).toThrow();
    for (const APPLY_MIGRATIONS of [undefined, '', 'false', 'true']) {
      expect(() => guardDeployment({ ...base, APPLY_MIGRATIONS }, commit)).not.toThrow();
    }
    for (const APPLY_MIGRATIONS of ['TRUE', 'yes', '0', ' true ']) {
      expect(() => guardDeployment({ ...base, APPLY_MIGRATIONS }, commit)).toThrow();
    }
  });

  it('accepts only the two exact Relay origins for smoke and the exact legacy variable for deployment', () => {
    const custom = 'https://puripuly-relay.salee.sarl';
    const legacy = base.AGENT_RELAY_CANONICAL_WORKERS_DEV_URL;
    expect(deploymentOrigin(`${legacy}/`)).toBe(legacy);
    expect(deploymentOrigin(custom)).toBe(custom);
    expect(() => guardDeployment({ ...base, AGENT_RELAY_CANONICAL_WORKERS_DEV_URL: custom }, commit)).toThrow();
    for (const origin of ['https://relay.salee.sarl', 'https://puripuly-broker.salee.sarl', 'http://puripuly-relay.salee.sarl',
      'https://puripuly-heart-agent-relay.other-account.workers.dev', 'https://puripuly-heart-agent-relay.preview.kapitalismho.workers.dev',
      'https://puripuly-relay.salee.sarl.evil.test', 'https://user:secret@puripuly-relay.salee.sarl',
      `${custom}:443`, `${custom}/v1/respond`, `${custom}/?`, `${custom}#fragment`, `${legacy}\n`]) {
      expect(() => deploymentOrigin(origin)).toThrow();
    }
  });

  it('writes only non-secret config for the dedicated database with explicit stopped flags and no R2', async () => {
    const path = await directory();
    const fetcher = vi.fn<typeof fetch>();
    await prepareDeployment({ env: { ...base, AGENT_RELAY_OPENAI_API_KEY_PRODUCTION: ' ', DISCORD_OPERATIONS_WEBHOOK_URL_PRODUCTION: '' }, directory: path, fetcher });
    const configText = await readFile(join(path, 'wrangler.json'), 'utf8');
    const config = JSON.parse(configText);
    expect(config).toMatchObject({ name: 'puripuly-heart-agent-relay', workers_dev: true, preview_urls: false,
      observability: { enabled: false }, vars: { AGENT_SERVICE_ENABLED: 'false', SUPPORT_REPORTS_ENABLED: 'false', GEMINI_DECISION_TIER: 'free' },
      secrets: { required: ['PURI_TOKEN_SECRET'] } });
    expect(config.routes).toEqual([{ pattern: 'puripuly-relay.salee.sarl', zone_name: 'salee.sarl', custom_domain: true }]);
    expect(config.r2_buckets).toBeUndefined();
    expect(config.d1_databases).toHaveLength(1);
    expect(config.d1_databases[0]).toMatchObject({ binding: 'AGENT_USAGE_DB', database_id: base.AGENT_USAGE_D1_DATABASE_ID_PRODUCTION });
    expect(await readdir(path)).toEqual(['wrangler.json']);
    expect(configText).not.toContain(base.PURI_TOKEN_SECRET_PRODUCTION);
    expect(configText).not.toContain(base.CLOUDFLARE_API_TOKEN);
    expect(fetcher).not.toHaveBeenCalled();
    if (process.platform !== 'win32') {
      expect((await stat(path)).mode & 0o777).toBe(0o700);
      expect((await stat(join(path, 'wrangler.json'))).mode & 0o777).toBe(0o600);
    }
  });

  it('verifies real read-only storage boundaries before writing enabled report config, independently of models', async () => {
    await storage(async (fetcher, calls) => {
      const path = await directory();
      await prepareDeployment({ env: { ...base, SUPPORT_REPORTS_ENABLED: 'true' }, directory: path, fetcher });
      const config = JSON.parse(await readFile(join(path, 'wrangler.json'), 'utf8'));
      expect(config.r2_buckets).toEqual([{ binding: 'SUPPORT_REPORTS', bucket_name: 'puripuly-heart-support-reports' }]);
      expect(calls.every((call) => call.startsWith('GET '))).toBe(true);
      expect(await readdir(path)).toEqual(['wrangler.json']);
    });
  });

  it.each([
    { publicAccess: true }, { customDomains: [{ domain: 'public.synthetic.test' }] },
    { rules: [] }, { rules: [{ ...desired, deleteObjectsTransition: { condition: { type: 'Age', maxAge: 86400 } } }] },
  ])('rejects public or incorrectly retained report storage without writing assets or mutating storage: %j', async (options) => {
    await storage(async (fetcher, calls) => {
      const path = await directory();
      await expect(prepareDeployment({ env: { ...base, SUPPORT_REPORTS_ENABLED: 'true' }, directory: path, fetcher })).rejects.toThrow();
      expect(await readdir(path)).toEqual([]);
      expect(calls.every((call) => call.startsWith('GET '))).toBe(true);
    }, options);
  });

  it.each<[string, string, string[]]>([
    ['false', 'false', []],
    ['true', 'false', ['OPENAI_API_KEY', 'GEMINI_DECISION_API_KEY', 'OPENROUTER_API_KEY']],
    ['false', 'true', ['PHOTO_OPENAI_API_KEY']],
    ['true', 'true', ['OPENAI_API_KEY', 'GEMINI_DECISION_API_KEY', 'OPENROUTER_API_KEY', 'PHOTO_OPENAI_API_KEY']],
  ])('requires only enabled service keys with chatbot=%s photo=%s without reading runtime secrets', async (agentEnabled, photoEnabled, keys) => {
    const path = await directory();
    const env = { ...base, AGENT_SERVICE_ENABLED: agentEnabled, PHOTO_SERVICE_ENABLED: photoEnabled };
    for (const name of ['OPENAI_API_KEY', 'GEMINI_DECISION_API_KEY', 'OPENROUTER_API_KEY', 'PHOTO_OPENAI_API_KEY',
      'AGENT_RELAY_OPENAI_API_KEY_PRODUCTION', 'DISCORD_OPERATIONS_WEBHOOK_URL_PRODUCTION']) {
      Object.defineProperty(env, name, { get() { throw new Error('Deployment must not read runtime secrets.'); } });
    }
    await prepareDeployment({ env, directory: path });
    const config = JSON.parse(await readFile(join(path, 'wrangler.json'), 'utf8'));
    expect(config.vars).toMatchObject({ AGENT_SERVICE_ENABLED: agentEnabled, PHOTO_SERVICE_ENABLED: photoEnabled, SUPPORT_REPORTS_ENABLED: 'false' });
    expect(config.secrets.required).toEqual(['PURI_TOKEN_SECRET', ...keys]);
    expect(await readdir(path)).toEqual(['wrangler.json']);
  });

  it('uses the prepared classifier chain, Terra first and Muse fallback, with a reversible Muse-only stop', async () => {
    vi.useFakeTimers({ toFake: ['Date'] }).setSystemTime(new Date('2026-11-11T12:00:00Z'));
    const { sqlite, db } = accountingDatabase();
    const bindings = async (AGENT_MUSE_MODE: string) => {
      const path = await directory();
      await prepareDeployment({ env: { ...base, AGENT_SERVICE_ENABLED: 'true', AGENT_MUSE_MODE }, directory: path });
      const config = JSON.parse(await readFile(join(path, 'wrangler.json'), 'utf8'));
      return { ...testEnv(), AGENT_DECISION_MODE: 'decider-only', AGENT_MUSE_MODE: 'benchmark-only', ...config.vars, AGENT_USAGE_DB: db };
    };
    const request = (kind: 'classify' | 'respond', id: number) => new Request(`https://relay.test/v1/${kind}`, {
      method: 'POST', headers: authHeaders(), body: JSON.stringify({ agent_protocol: 10, turn_id: id.toString(16).padStart(32, '0'),
        ...(kind === 'classify' ? { input: [{ role: 'user', content: 'Synthetic caption question' }] }
          : { route: 'social', effort: 'low', allow_tools: false, input: [{ role: 'user', content: 'Hello' }] }) }),
    });
    const unavailable = () => Response.json({ error: { message: 'Unavailable' } }, { status: 503 });
    const completed = (model: string, input_tokens = 2) => responseEvents({ model, object: 'response', status: 'completed',
      output: [], usage: { input_tokens, output_tokens: 1, cost: 0 } });
    const fetch = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected upstream request'))
      .mockResolvedValueOnce(completed(terra)).mockResolvedValueOnce(unavailable())
      .mockResolvedValueOnce(Response.json(decisionResult(google)))
      .mockResolvedValueOnce(completed(terra, terraDailyTokens)).mockResolvedValueOnce(completed(muse))
      .mockResolvedValueOnce(unavailable()).mockResolvedValueOnce(completed(muse));
    try {
      const rollback = await bindings('disabled');
      expect(await relayEvents(await relay.fetch(request('respond', 4), rollback)))
        .toMatchObject([{ type: 'completed', response: { model: terra } }]);
      const adopted = await bindings('');
      const decision = await relay.fetch(request('classify', 1), adopted);
      expect(await decision.json()).toMatchObject({ requested_model: google, answers: expect.arrayContaining([{ name: 'route', type: 'choice', choice: 'work' }]) });
      for (const [id, model] of [[1, terra], [2, muse], [1, muse]] as const) {
        const response = await relay.fetch(request('respond', id), adopted);
        expect(await relayEvents(response)).toMatchObject([{ type: 'completed', response: { model } }]);
      }
      const stopped = await relay.fetch(request('respond', 3), rollback);
      expect(stopped.status).toBe(503);
      expect(await stopped.json()).toMatchObject({ error: { code: 'service_shutdown' } });
      expect(fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model)).toEqual([terra, decider, google, terra, muse, terra, muse]);
    } finally { sqlite.close(); vi.useRealTimers(); }
  });

  it('measures the verification-only shared token in UTF-8 bytes', async () => {
    const path = await directory();
    const secret = 'é'.repeat(16);
    await prepareDeployment({ env: { ...base, PURI_TOKEN_SECRET_PRODUCTION: secret }, directory: path });
    expect(await readdir(path)).toEqual(['wrangler.json']);
    expect(await readFile(join(path, 'wrangler.json'), 'utf8')).not.toContain(secret);
  });

  it('fails missing credentials, placeholder/shared databases and malformed flags before writing or remote access', async () => {
    const fetcher = vi.fn<typeof fetch>();
    for (const change of [{ CLOUDFLARE_ACCOUNT_ID: '' }, { CLOUDFLARE_ACCOUNT_ID: 'not-an-account' }, { CLOUDFLARE_API_TOKEN: ' ' },
      { AGENT_USAGE_D1_DATABASE_ID_PRODUCTION: 'REQUIRED_AT_DEPLOY_TIME' }, { AGENT_USAGE_D1_DATABASE_ID_PRODUCTION: '00000000-0000-0000-0000-000000000000' },
      { AGENT_USAGE_D1_DATABASE_ID_PRODUCTION: base.BROKER_D1_DATABASE_ID_PRODUCTION }, { BROKER_D1_DATABASE_ID_PRODUCTION: '' },
      { PURI_TOKEN_SECRET_PRODUCTION: '' }, { PURI_TOKEN_SECRET_PRODUCTION: 'short' }, { PURI_TOKEN_SECRET_PRODUCTION: 'é'.repeat(15) },
      { AGENT_SERVICE_ENABLED: 'enabled' }, { SUPPORT_REPORTS_ENABLED: '' }, { AGENT_MUSE_MODE: 'benchmark-only' }, { AGENT_MUSE_MODE: 'unknown' },
      { AGENT_RELAY_CANONICAL_WORKERS_DEV_URL: 'https://other.synthetic.workers.dev' }]) {
      const path = await directory();
      await expect(prepareDeployment({ env: { ...base, ...change }, directory: path, fetcher })).rejects.toThrow();
      expect(await readdir(path)).toEqual([]);
    }
    expect(fetcher).not.toHaveBeenCalled();
  });

  it.each(['../../..', '../../../src', '../..', '..', '../../broker'])('refuses checkout output at %s before writing or remote access', async (relativePath) => {
    const fetcher = vi.fn<typeof fetch>();
    await expect(prepareDeployment({
      env: { ...base, SUPPORT_REPORTS_ENABLED: 'true' },
      directory: fileURLToPath(new URL(relativePath, import.meta.url)),
      fetcher,
    })).rejects.toThrow('Deployment output must be outside the checkout.');
    expect(fetcher).not.toHaveBeenCalled();
  });

  it('never overwrites an existing config', async () => {
    const path = await directory();
    const existing = '{"preserve":"existing configuration"}\n';
    await writeFile(join(path, 'wrangler.json'), existing);
    await expect(prepareDeployment({ env: base, directory: path })).rejects.toThrow();
    expect(await readFile(join(path, 'wrangler.json'), 'utf8')).toBe(existing);
    expect(await readdir(path)).toEqual(['wrangler.json']);
  });

  it.each([
    undefined, {}, [], [{ success: false, results: [] }], [{ success: true, results: {} }],
    [{ success: true, results: [] }, { success: true, results: [] }],
    [{ success: true, results: [{ kind: 'migration', name: '0001_usage_daily.sql' }] }],
    [{ success: true, results: [{ kind: 'column', name: 1, table_name: 'usage_daily' }] }],
    [{ success: true, results: [{ kind: 'unknown', name: 'installation_hash', table_name: 'usage_daily' }] }],
  ])('rejects malformed Wrangler schema payloads: %j', async (payload) => {
    await expect(verifyDeploymentSchema({ payload })).rejects.toThrow();
    await expect(verifyDeploymentSchema({ payload, initializedOnly: true })).rejects.toThrow();
  });

  it('adds a nullable indexed admission timestamp without rewriting legacy request dates or quota periods', async () => {
    const database = new DatabaseSync(':memory:');
    try {
      const migration = '0008_photo_request_timestamp.sql';
      for (const name of (await readdir(new URL('../migrations/', import.meta.url)))
        .filter((name) => name.endsWith('.sql') && name < migration).sort()) {
        database.exec(await readFile(new URL(`../migrations/${name}`, import.meta.url), 'utf8'));
      }
      const period = Date.UTC(2026, 10, 13, 12);
      database.prepare(`
        INSERT INTO photo_admissions (installation_hash, request_id, period_start, owner, expires_at, settled, missing_usage, cost_usd)
        VALUES ('installation', 'settled', ?, 'owner-a', ?, 1, 0, 0.25),
          ('installation', 'unsettled', ?, 'owner-b', ?, 0, 1, 0)
      `).run(period, period + 300_000, period, period + 300_000);
      database.exec(await readFile(new URL(`../migrations/${migration}`, import.meta.url), 'utf8'));
      expect(database.prepare(`
        SELECT request_id, period_start, requested_at, settled, missing_usage, cost_usd
        FROM photo_admissions ORDER BY request_id
      `).all()).toEqual([
        { request_id: 'settled', period_start: period, requested_at: null, settled: 1, missing_usage: 0, cost_usd: 0.25 },
        { request_id: 'unsettled', period_start: period, requested_at: null, settled: 0, missing_usage: 1, cost_usd: 0 },
      ]);
      expect(database.prepare('SELECT COUNT(*) AS used FROM photo_admissions WHERE installation_hash = ? AND period_start = ?')
        .get('installation', period)!.used).toBe(2);
    } finally {
      database.close();
    }
  });

  it('validates real checked-in schema and requires every current migration and runtime column', async () => {
    const database = new DatabaseSync(':memory:');
    const rows: Array<{ kind: string; name: string; table_name: string }> = [];
    try {
      for (const name of (await readdir(new URL('../migrations/', import.meta.url))).filter((name) => name.endsWith('.sql')).sort()) {
        database.exec(await readFile(new URL(`../migrations/${name}`, import.meta.url), 'utf8'));
        rows.push({ kind: 'migration', name, table_name: '' });
      }
      for (const table of ['usage_daily', 'support_daily', 'prompt_turns', 'request_slots', 'protocol_daily', 'photo_admissions',
        'terra_daily', 'provider_cooldowns', 'provider_usage_daily', 'provider_missing_usage_daily']) {
        for (const row of database.prepare('SELECT name FROM pragma_table_info(?)').all(table)) {
          rows.push({ kind: 'column', name: String(row.name), table_name: table });
        }
      }
    } finally { database.close(); }
    const payload = (results: typeof rows) => [{ success: true, results }];
    await verifyDeploymentSchema({ payload: payload(rows) });
    await expect(verifyDeploymentSchema({ payload: payload([...rows, {
      kind: 'column', name: 'response_model', table_name: 'prompt_turns',
    }]) })).rejects.toThrow('Legacy response_model must be absent');
    await expect(verifyDeploymentSchema({ payload: payload(rows.filter((row) =>
      row.table_name !== 'photo_admissions' || row.name !== 'requested_at')) })).rejects.toThrow('photo_admissions.requested_at');
    const initialized = rows.filter((row) => row.table_name === 'usage_daily' || row.name === '0001_usage_daily.sql');
    await verifyDeploymentSchema({ payload: payload(initialized), initializedOnly: true });
    await expect(verifyDeploymentSchema({ payload: payload(initialized) })).rejects.toThrow();
    for (const row of rows) {
      await expect(verifyDeploymentSchema({ payload: payload(rows.filter((entry) => entry !== row)) })).rejects.toThrow();
    }
    for (const row of initialized) {
      await expect(verifyDeploymentSchema({ payload: payload(initialized.filter((entry) => entry !== row)), initializedOnly: true })).rejects.toThrow();
    }
  });

  it('requires admission migration and slots before a pending chat route cutover', async () => {
    const migration = (name: string) => ({ kind: 'migration', name, table_name: '' });
    const column = (table: string, name: string) => ({ kind: 'column', name, table_name: table });
    const usageColumns = ['installation_hash', 'utc_date', 'uncached_input_tokens', 'cache_read_tokens', 'cache_write_tokens',
      'decisions_output_tokens', 'responses_output_tokens', 'decisions_calls', 'responses_calls', 'missing_usage_count', 'cost_usd']
      .map((name) => column('usage_daily', name));
    const payload = (results: Array<{ kind: string; name: string; table_name: string }>) => [{ success: true, results }];
    const ready = [migration('0001_usage_daily.sql'), migration('0004_request_admission.sql'),
      column('request_slots', 'slot'), column('request_slots', 'expires_at'), ...usageColumns];
    await expect(verifyDeploymentSchema({ payload: payload(ready), initializedOnly: true, applyingMigrations: true })).resolves.toBe(true);
    await expect(verifyDeploymentSchema({ payload: payload(ready), initializedOnly: true, applyingMigrations: false })).resolves.toBe(false);
    await expect(verifyDeploymentSchema({ payload: payload(ready), initializedOnly: true })).resolves.toBe(false);
    await expect(verifyDeploymentSchema({ payload: payload([...ready, migration('0009_chatbot_providers.sql')]),
      initializedOnly: true, applyingMigrations: true })).resolves.toBe(false);
    await expect(verifyDeploymentSchema({ payload: payload(ready.filter((row) => row.name !== '0004_request_admission.sql')),
      initializedOnly: true, applyingMigrations: true })).rejects.toThrow('Route cutover requires migration 0004');
    await expect(verifyDeploymentSchema({ payload: payload(ready.filter((row) =>
      !(row.table_name === 'request_slots' && row.name === 'expires_at'))), initializedOnly: true, applyingMigrations: true }))
      .rejects.toThrow('Route cutover requires migration 0004');
  });

  it('rejects a pending chat cutover with candidate chat enabled or undrained admissions before metadata access', async () => {
    const { fetcher, calls } = cutoverFetcher();
    await expect(verifyChatCutover({ ...base, AGENT_SERVICE_ENABLED: 'true' }, drainedCutoverPayload, fetcher))
      .rejects.toThrow('Keep candidate chat stopped during the route cutover.');
    for (const payload of [{}, [], [{ success: true, results: [] }], [{ success: true, results: [{ drained: 0 }] }],
      [{ success: true, results: [{ drained: 1 }, { drained: 1 }] }]]) {
      await expect(verifyChatCutover(base, payload, fetcher))
        .rejects.toThrow(/Relay chat admissions have not drained|Expected exactly one successful Wrangler query result/);
    }
    expect(calls).toEqual([]);
  });

  it('requires stopped serving Relay metadata at full traffic for six minutes on the cutover database', async () => {
    const run = (responses: CutoverResponses) => verifyChatCutover(base, drainedCutoverPayload, cutoverFetcher(responses).fetcher);
    await expect(run({ deploymentsResponse: Response.json({ success: false }, { status: 403 }) }))
      .rejects.toThrow('Cannot verify serving Relay deployment metadata.');
    await expect(run({ deployments: { deployments: [] } }))
      .rejects.toThrow('Cutover requires a single serving Relay version at 100% of traffic.');
    await expect(run({ deployments: cutoverDeployment({ strategy: 'gradual' }) }))
      .rejects.toThrow('Cutover requires a single serving Relay version at 100% of traffic.');
    await expect(run({ deployments: cutoverDeployment({ versions: [{ version_id: cutoverVersionId, percentage: 50 }] }) }))
      .rejects.toThrow('Cutover requires a single serving Relay version at 100% of traffic.');
    await expect(run({ deployments: cutoverDeployment({ versions: [
      { version_id: cutoverVersionId, percentage: 50 }, { version_id: '33333333-3333-4444-8888-999999999999', percentage: 50 }] }) }))
      .rejects.toThrow('Cutover requires a single serving Relay version at 100% of traffic.');
    await expect(run({ deployments: cutoverDeployment({ versions: [{ version_id: 'not-a-uuid', percentage: 100 }] }) }))
      .rejects.toThrow('Cutover requires a single serving Relay version at 100% of traffic.');
    await expect(run({ deployments: cutoverDeployment({ created_on: new Date(Date.now() - 5 * 60_000).toISOString() }) }))
      .rejects.toThrow('The stopped Relay deployment must serve for at least six minutes before cutover.');
    await expect(run({ deployments: cutoverDeployment({ created_on: 'recent' }) }))
      .rejects.toThrow('The stopped Relay deployment must serve for at least six minutes before cutover.');
    await expect(run({ versionResponse: Response.json({ success: false }, { status: 404 }) }))
      .rejects.toThrow('Cannot verify serving Relay deployment metadata.');
    await expect(run({ version: cutoverVersion({ id: '99999999-3333-4444-8888-999999999999' }) }))
      .rejects.toThrow('Cannot verify serving Relay version bindings.');
    await expect(run({ version: cutoverVersion({ resources: {} }) }))
      .rejects.toThrow('Cannot verify serving Relay version bindings.');
    await expect(run({ version: cutoverVersion({ resources: { bindings: [
      { name: 'AGENT_SERVICE_ENABLED', type: 'plain_text', text: 'true' },
      { name: 'AGENT_USAGE_DB', type: 'd1', id: base.AGENT_USAGE_D1_DATABASE_ID_PRODUCTION },
    ] } }) })).rejects.toThrow('The serving Relay version must explicitly stop chat and bind the cutover database.');
    await expect(run({ version: cutoverVersion({ resources: { bindings: [
      { name: 'AGENT_SERVICE_ENABLED', type: 'plain_text', text: 'false' },
      { name: 'AGENT_USAGE_DB', type: 'd1', id: '22222222-2222-4222-8222-222222222222' },
    ] } }) })).rejects.toThrow('The serving Relay version must explicitly stop chat and bind the cutover database.');
    await expect(run({ version: cutoverVersion({ resources: { bindings: [
      { name: 'AGENT_SERVICE_ENABLED', type: 'plain_text', text: 'false' },
    ] } }) })).rejects.toThrow('The serving Relay version must explicitly stop chat and bind the cutover database.');
  });

  it('accepts a drained stopped serving deployment bound to the cutover database', async () => {
    const { fetcher, calls } = cutoverFetcher();
    await expect(verifyChatCutover(base, drainedCutoverPayload, fetcher)).resolves.toBeUndefined();
    expect(calls).toEqual([
      `GET ${cutoverScriptUrl}/deployments`,
      `GET ${cutoverScriptUrl}/versions/${cutoverVersionId}`,
    ]);
  });
});
