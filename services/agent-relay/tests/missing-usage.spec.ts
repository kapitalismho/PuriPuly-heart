import { afterEach, expect, it, vi } from 'vitest';
import relay from '../src/index';
import { google, terra } from '../src/providers';
import { accountingDatabase, authHeaders, decisionResult, relayEvents, testEnv } from './fixtures';

const config = { type: 'configuration_update', reasoning: { effort: 'high' } };
const user = { role: 'user', content: 'Synthetic caption size.' };
function request(id: number, classification: boolean, signal?: AbortSignal) {
  return new Request(`https://relay.test/v1/${classification ? 'classify' : 'respond'}`, { method: 'POST', headers: authHeaders(), signal,
    body: JSON.stringify({ agent_protocol: 6, turn_id: id.toString(16).padStart(32, '0'),
      ...(classification ? { input: [user] } : { input: [config, user], route: 'work', effort: 'high', allow_tools: false }) }) });
}
function sse(...events: object[]) {
  return new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''), { headers: { 'content-type': 'text/event-stream' } });
}
const hang = (init?: RequestInit) => new Promise<Response>((_resolve, reject) => {
  init?.signal?.addEventListener('abort', () => reject(init.signal!.reason), { once: true });
});
const googleOnly = { AGENT_MUSE_MODE: 'benchmark-only', GEMINI_DECISION_TIER: 'free' };
afterEach(() => { vi.restoreAllMocks(); vi.useRealTimers(); });

it.each([
  [undefined, 1, 0],
  ['free', 0, 0],
  ['paid', 0, 100 * 0.10 / 1_000_000],
])('prices Google classification by the declared tier %s', async (tier, unknown, cost) => {
  const { sqlite, db } = accountingDatabase();
  vi.spyOn(globalThis, 'fetch').mockImplementation(async () => Response.json(decisionResult(google)));
  try {
    const env = { ...testEnv(), AGENT_USAGE_DB: db, AGENT_MUSE_MODE: 'benchmark-only', GEMINI_DECISION_TIER: tier };
    expect((await relay.fetch(request(1, true), env)).status).toBe(200);
    expect(sqlite.prepare('SELECT model, input_tokens, cost_usd, unknown_cost_count FROM provider_usage_daily').all())
      .toEqual([{ model: google, input_tokens: 100, cost_usd: cost, unknown_cost_count: unknown }]);
    expect(sqlite.prepare('SELECT COUNT(*) AS count FROM provider_missing_usage_daily').get()).toEqual({ count: 0 });
  } finally { sqlite.close(); }
});

it.each([
  ['provider_error', async () => Response.json({ error: { code: 429, message: 'Rate limit' } }, { status: 429 })],
  ['network_error', async () => { throw new TypeError('fetch failed'); }],
  ['invalid_response', async () => new Response('not json', { headers: { 'content-type': 'application/json' } })],
  ['no_usage', async () => Response.json({ answers: decisionResult().answers })],
  ['timeout', async (_url: unknown, init?: RequestInit) => hang(init)],
] as const)('records why a classification attempt has no usage: %s', async (outcome, reply) => {
  const { sqlite, db } = accountingDatabase();
  vi.spyOn(globalThis, 'fetch').mockImplementation(reply as typeof fetch);
  try {
    await relay.fetch(request(1, true), { ...testEnv(), AGENT_USAGE_DB: db, ...googleOnly });
    expect(sqlite.prepare('SELECT model, outcome, attempts FROM provider_missing_usage_daily').all())
      .toEqual([{ model: google, outcome, attempts: 1 }]);
    expect(sqlite.prepare('SELECT missing_usage_count, unknown_cost_count FROM provider_usage_daily').get())
      .toEqual({ missing_usage_count: 1, unknown_cost_count: 0 });
  } finally { sqlite.close(); }
});

it('accumulates repeated missing usage outcomes across requests on one UTC day', async () => {
  const { sqlite, db } = accountingDatabase();
  const noUsage = () => Response.json({ answers: decisionResult().answers });
  vi.useFakeTimers({ toFake: ['Date'] }).setSystemTime(new Date('2026-11-11T12:00:00Z'));
  vi.spyOn(globalThis, 'fetch')
    .mockImplementationOnce(async () => noUsage())
    .mockImplementationOnce(async () => Response.json(decisionResult(google)))
    .mockImplementationOnce(async () => noUsage())
    .mockImplementationOnce(async () => new Response('not json', { headers: { 'content-type': 'application/json' } }));
  try {
    const env = { ...testEnv(), AGENT_USAGE_DB: db, ...googleOnly };
    for (const id of [1, 2, 3, 4]) await relay.fetch(request(id, true), env);
    expect(sqlite.prepare('SELECT utc_date, model, outcome, attempts FROM provider_missing_usage_daily ORDER BY outcome').all()).toEqual([
      { utc_date: '2026-11-11', model: google, outcome: 'invalid_response', attempts: 1 },
      { utc_date: '2026-11-11', model: google, outcome: 'no_usage', attempts: 2 },
    ]);
    expect(sqlite.prepare('SELECT utc_date, attempts, input_tokens, missing_usage_count FROM provider_usage_daily').all())
      .toEqual([{ utc_date: '2026-11-11', attempts: 4, input_tokens: 100, missing_usage_count: 3 }]);
  } finally { sqlite.close(); }
});

it('records a client cancellation separately from a deadline', async () => {
  const { sqlite, db } = accountingDatabase();
  const client = new AbortController();
  vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
    queueMicrotask(() => client.abort());
    return hang(init);
  });
  try {
    await relay.fetch(request(1, true, client.signal), { ...testEnv(), AGENT_USAGE_DB: db, ...googleOnly });
    expect(sqlite.prepare('SELECT outcome FROM provider_missing_usage_daily').all()).toEqual([{ outcome: 'aborted' }]);
  } finally { sqlite.close(); }
});

it.each([
  ['interrupted', () => sse({ type: 'response.created', response: { object: 'response', output: [], model: terra } })],
  ['provider_error', () => sse({ type: 'response.failed', response: { object: 'response', output: [], error: { code: 'server_error' } } })],
  ['no_usage', () => sse({ type: 'response.completed', response: { object: 'response', status: 'completed', output: [], model: terra } })],
  ['invalid_response', () => Response.json({ object: 'response' })],
] as const)('records why a Terra reply attempt has no usage: %s', async (outcome, reply) => {
  const { sqlite, db } = accountingDatabase();
  vi.spyOn(globalThis, 'fetch').mockImplementation(async () => reply());
  try {
    const res = await relay.fetch(request(1, false), { ...testEnv(), AGENT_USAGE_DB: db, AGENT_MUSE_MODE: 'disabled' });
    if (outcome === 'invalid_response') expect(await res.json()).toMatchObject({ error: { code: 'upstream_invalid_response' } });
    else expect((await relayEvents(res)).at(-1)?.type).toBe(outcome === 'no_usage' ? 'completed' : 'error');
    expect(sqlite.prepare('SELECT model, outcome, attempts FROM provider_missing_usage_daily').all())
      .toEqual([{ model: terra, outcome, attempts: 1 }]);
    expect(sqlite.prepare('SELECT unknown_cost_count FROM provider_usage_daily').get()).toEqual({ unknown_cost_count: 1 });
  } finally { sqlite.close(); }
});
