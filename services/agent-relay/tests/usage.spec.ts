import { readFileSync } from 'node:fs';
import { afterEach, expect, it, vi } from 'vitest';

import relay from '../src/index';
import { google, museBase } from '../src/providers';
import { checkAllowance, terraDailyTokens, turnLifetimeMs, usageRecorder } from '../src/usage';
import { accountingDatabase, authHeaders, decisionResult, installationHash, relayEvents, relayMigrations, responseEvents, singleAttempt, testEnv, turnId } from './fixtures';

const start = new Date('2026-11-11T12:00:00Z');
const otherInstallation = 'b'.repeat(64);
const question = { role: 'user', content: 'private synthetic question' };

function request(path: '/v1/classify' | '/v1/respond') {
  return new Request(`https://relay.example${path}`, {
    method: 'POST', headers: authHeaders(),
    body: JSON.stringify({ agent_protocol: 10, turn_id: turnId, ...(path === '/v1/classify' ? { input: [question] } : {
      route: 'work', effort: 'high', allow_tools: true,
      input: [{ type: 'configuration_update', reasoning: { effort: 'high' } }, question],
    }) }),
  });
}

function reply(input_tokens: number) {
  return responseEvents({ object: 'response', status: 'completed', output: [], usage: {
    input_tokens, input_tokens_details: { cached_tokens: 20, cache_write_tokens: 10 },
    output_tokens: 20, output_tokens_details: { reasoning_tokens: 15 }, total_tokens: 120,
  } });
}

async function admit(db: D1Database, installation: string, AGENT_USAGE_RATES?: string) {
  const result = await checkAllowance({ AGENT_USAGE_DB: db, AGENT_USAGE_RATES }, installation, turnId, false, start);
  if (!('accounting' in result)) throw new Error(`Admission failed: ${result.error}`);
  return result.accounting;
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

it('adds classification and reply usage with exclusive cache categories, charging output once', async () => {
  vi.useFakeTimers({ toFake: ['Date'] }).setSystemTime(start);
  vi.spyOn(globalThis, 'fetch').mockImplementation(async (url) =>
    String(url).endsWith('/decisions') ? Response.json(decisionResult()) : reply(100));
  const { sqlite, db } = accountingDatabase();
  const env = { ...testEnv(), AGENT_USAGE_DB: db };
  try {
    expect((await relay.fetch(request('/v1/classify'), env)).status).toBe(200);
    expect((await relayEvents(await relay.fetch(request('/v1/respond'), env))).at(-1)?.type).toBe('completed');
    const [row, ...others] = sqlite.prepare('SELECT * FROM usage_daily').all();
    expect(others).toEqual([]);
    expect(row).toEqual({ installation_hash: installationHash, utc_date: '2026-11-11', decisions_calls: 1, responses_calls: 1,
      uncached_input_tokens: 170, cache_read_tokens: 20, cache_write_tokens: 10, decisions_output_tokens: 2,
      responses_output_tokens: 20, missing_usage_count: 0, cost_usd: expect.closeTo(0.000409, 12) });
    expect(sqlite.prepare('SELECT * FROM protocol_daily').all())
      .toEqual([{ installation_hash: installationHash, utc_date: '2026-11-11', agent_protocol: 10, requests: 2 }]);
  } finally { sqlite.close(); }
});

it('treats contradictory usage as missing and stores no request content', async () => {
  vi.spyOn(globalThis, 'fetch').mockImplementation(async () => reply(1));
  const { sqlite, db } = accountingDatabase();
  try {
    await relayEvents(await relay.fetch(request('/v1/respond'), { ...testEnv(), AGENT_USAGE_DB: db }));
    expect(sqlite.prepare('SELECT * FROM usage_daily').get()).toMatchObject({ uncached_input_tokens: 0, cache_read_tokens: 0,
      cache_write_tokens: 0, responses_output_tokens: 0, responses_calls: 1, missing_usage_count: 1, cost_usd: 0 });
    const tables = sqlite.prepare("SELECT name FROM sqlite_master WHERE type = 'table'").all();
    expect(JSON.stringify(tables.map(({ name }) => sqlite.prepare(`SELECT * FROM ${name}`).all()))).not.toContain('private');
  } finally { sqlite.close(); }
});

it.each([
  [undefined, 1, 0],
  ['free', 0, 0],
  ['paid', 0, 100 * 0.10 / 1_000_000],
])('prices Google classification by the declared tier %s', async (tier, unknown, cost) => {
  const { sqlite, db } = accountingDatabase();
  vi.spyOn(globalThis, 'fetch').mockImplementation(async () => Response.json(decisionResult(google)));
  try {
    const env = { ...testEnv(), AGENT_USAGE_DB: db, AGENT_MUSE_MODE: 'benchmark-only', GEMINI_DECISION_TIER: tier };
    expect((await relay.fetch(request('/v1/classify'), env)).status).toBe(200);
    expect(sqlite.prepare('SELECT model, input_tokens, cost_usd, unknown_cost_count FROM provider_usage_daily').all())
      .toEqual([{ model: google, input_tokens: 100, cost_usd: cost, unknown_cost_count: unknown }]);
    expect(sqlite.prepare('SELECT COUNT(*) AS count FROM provider_missing_usage_daily').get()).toEqual({ count: 0 });
  } finally { sqlite.close(); }
});

it('prices Terra separately from the photo rate override and counts 12-hour writes without doubling tokens', async () => {
  const { sqlite, db } = accountingDatabase();
  const rates = JSON.stringify({ as_of: '2026-11-11', input: 1, cache_read: 2, cache_write: 3, responses_output: 4, decisions_output: 5 });
  const result = { usage: { input_tokens: 100, input_tokens_details: { cached_tokens: 20, cache_write_tokens: 10,
    cache_write_tokens_details: { ttl_12h_tokens: 4, ttl_30m_tokens: 6 } }, output_tokens: 20,
    output_tokens_details: { reasoning_tokens: 15 } } };
  try {
    await singleAttempt(await admit(db, installationHash, rates), result)();
    expect(sqlite.prepare('SELECT cost_usd FROM usage_daily WHERE installation_hash = ?').get(installationHash)?.cost_usd)
      .toBeCloseTo(0.000419, 12);
    expect(sqlite.prepare('SELECT tokens FROM terra_daily').get()).toEqual({ tokens: 120 });
    sqlite.prepare('UPDATE terra_daily SET tokens = ?').run(terraDailyTokens);
    await singleAttempt(await admit(db, otherInstallation, rates), { usage: { ...result.usage, cost: 0 } })();
    expect(sqlite.prepare('SELECT cost_usd FROM usage_daily WHERE installation_hash = ?').get(otherInstallation)?.cost_usd).toBe(0);
    expect(sqlite.prepare('SELECT tokens FROM terra_daily').get()).toEqual({ tokens: terraDailyTokens });
  } finally { sqlite.close(); }
});

it('reports an unknown cost when Terra omits its usage or paid Muse omits its cost', async () => {
  const { sqlite, db } = accountingDatabase();
  try {
    const recorder = usageRecorder(await admit(db, installationHash));
    recorder.start('gpt-5.6-terra');
    recorder.start(museBase).usage = { input_tokens: 3, output_tokens: 2 };
    await recorder.settle();
    expect(sqlite.prepare('SELECT model, missing_usage_count, cost_usd, unknown_cost_count FROM provider_usage_daily ORDER BY model').all())
      .toEqual([{ model: 'gpt-5.6-terra', missing_usage_count: 1, cost_usd: 0, unknown_cost_count: 1 },
        { model: museBase, missing_usage_count: 0, cost_usd: 0, unknown_cost_count: 1 }]);
  } finally { sqlite.close(); }
});

it('retires the legacy Luna pin without renewing identity, expiry, or the remaining request budget', async () => {
  const terraMigrationIndex = relayMigrations.indexOf('0007_terra_routing.sql');
  const { sqlite, db } = accountingDatabase(relayMigrations.slice(0, terraMigrationIndex));
  try {
    sqlite.prepare(`INSERT INTO prompt_turns
      (installation_hash, turn_id, utc_date, expires_at, model_admissions, classifier_admitted) VALUES (?, ?, ?, ?, ?, 1)`)
      .run(installationHash, turnId, '2026-11-11', start.getTime() + turnLifetimeMs, 2);
    for (const migration of relayMigrations.slice(terraMigrationIndex)) {
      sqlite.exec(readFileSync(new URL(`../migrations/${migration}`, import.meta.url), 'utf8'));
    }
    expect(sqlite.prepare('SELECT * FROM prompt_turns').get()).toEqual({
      installation_hash: installationHash, turn_id: turnId, utc_date: '2026-11-11', expires_at: start.getTime() + turnLifetimeMs,
      model_admissions: 2, classifier_admitted: 1, response_route: null });
    expect((await admit(db, installationHash)).route).toBe('terra');
    expect(sqlite.prepare('SELECT model_admissions FROM prompt_turns').get()).toEqual({ model_admissions: 3 });
  } finally { sqlite.close(); }
});
