import { afterEach, expect, it, vi } from 'vitest';
import relay from '../src/index';
import { decider, muse, museBase } from '../src/providers';
import { terraDailyTokens } from '../src/usage';
import { accountingDatabase, authHeaders, decisionResult, relayEvents, responseEvents, testEnv } from './fixtures';

function request(decision: boolean, id = 1) {
  const user = { role: 'user', content: 'Synthetic app question' };
  return new Request(`https://relay.test/v1/${decision ? 'classify' : 'respond'}`, { method: 'POST', headers: authHeaders(),
    body: JSON.stringify({ agent_protocol: 6, turn_id: id.toString(16).padStart(32, '0'), ...(decision ? { input: [user] }
      : { route: 'work', effort: 'high', allow_tools: true, input: [{ type: 'configuration_update', reasoning: { effort: 'high' } }, user] }) }) });
}
function sse(...events: object[]) {
  return new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''), { headers: { 'content-type': 'text/event-stream' } });
}
const completed = { object: 'response', status: 'completed', output: [], usage: { input_tokens: 12, output_tokens: 3, cost: 0 } };
afterEach(() => { vi.restoreAllMocks(); vi.useRealTimers(); });

it.each(['invalid_prompt', 'data_residency_mismatch', 'unrecognized_explicit_rejection'])('never replays explicit Terra rejection %s', async (code) => {
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(sse({ type: 'response.failed', response: { error: { code } } }));
  const response = await relay.fetch(request(false), { ...testEnv(), AGENT_MUSE_MODE: 'qualified' });
  expect(await relayEvents(response)).toEqual([{ type: 'error', error: { code: 'service_shutdown' } }]);
  expect(fetch).toHaveBeenCalledTimes(1);
});

it.each([[401, 'disconnect'], [403, 'stall']] as const)('retains direct Google %s even on body %s', async (status, failure) => {
  vi.useFakeTimers();
  const reading = Promise.withResolvers<void>();
  const body = new ReadableStream<Uint8Array>({ pull(controller) {
    reading.resolve();
    if (failure === 'disconnect') controller.error(new Error('synthetic transport break'));
  } }, { highWaterMark: 0 });
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(new Response(body, { status }));
  const pending = relay.fetch(request(true), testEnv());
  await reading.promise;
  await vi.advanceTimersByTimeAsync(1000);
  const response = await pending;
  expect(response.status).toBe(503);
  expect(await response.json()).toMatchObject({ error: { code: 'service_shutdown' } });
  expect(fetch.mock.calls.map(([url]) => url)).toEqual(['https://generativelanguage.googleapis.com/v1beta/decisions']);
});

it.each(['returned', 'selected', 'charge'] as const)('emits only safe Decider %s contradiction evidence through the actual classifier', async (kind) => {
  const usage = { input_tokens: 17, output_tokens: 2, cost: 0.002, extra: 'REJECTED_DECIDER_USAGE_CANARY' };
  const model = kind === 'returned' ? muse : decider;
  const upstream = { model, usage, openrouter_metadata: { endpoints: { available: [
    { selected: true, provider: 'Perplexity', model: kind === 'selected' ? 'REJECTED_DECIDER_ID_CANARY' : decider },
  ] } }, answers: decisionResult().answers, output: 'REJECTED_DECIDER_OUTPUT_CANARY',
    ...(kind === 'charge' ? { error: { message: 'REJECTED_DECIDER_ERROR_CANARY', code: 503 } } : {}) };
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(Response.json(upstream, { status: kind === 'charge' ? 503 : 200 }));
  const response = await relay.fetch(request(true), { ...testEnv(), AGENT_DECISION_MODE: 'decider-only' });
  expect(response.status).toBe(503);
  expect(await response.json()).toEqual({ error: { code: 'service_shutdown', message: expect.stringContaining('model service'), provider_receipt: {
    reason: kind === 'charge' ? 'free_cost_conflict' : 'unexpected_model', requested_model: decider, model,
    ...(kind !== 'selected' ? { selected_model: decider } : {}), provider: 'Perplexity', usage: { input_tokens: 17, output_tokens: 2, cost: 0.002 },
  } } });
  expect(fetch).toHaveBeenCalledTimes(1);
});

it.each(['returned', 'early-selected', 'terminal-selected'] as const)('rejects Muse %s mismatch before accepting a completed tool and returns safe evidence', async (kind) => {
  const model = kind === 'returned' ? decider : muse;
  const selected_model = kind === 'returned' ? muse : decider;
  const snapshot = { ...completed, model, error: { message: 'REJECTED_MUSE_ERROR_CANARY' }, output: [
    { type: 'function_call', name: 'read_app', call_id: 'REJECTED_MUSE_CALL_CANARY', arguments: 'REJECTED_MUSE_ARGUMENTS_CANARY' },
  ], usage: { input_tokens: 30, output_tokens: 7, cost: 0.004, notes: 'REJECTED_MUSE_USAGE_CANARY' },
  openrouter_metadata: { endpoints: { available: [{ selected: true, provider: 'Meta', model: selected_model }] } } };
  const events = kind === 'early-selected' ? [{ type: 'response.created', response: snapshot },
    { type: 'response.output_text.delta', delta: 'REJECTED_MUSE_TEXT_CANARY' }] : [];
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(sse(...events, { type: 'response.completed', response: snapshot }));
  const { sqlite, db } = accountingDatabase();
  try {
    const response = await relay.fetch(request(false), { ...testEnv(), AGENT_USAGE_DB: db, AGENT_MUSE_MODE: 'benchmark-only' });
    expect(response.headers.get('content-type')).toContain('text/event-stream');
    expect(await relayEvents(response)).toEqual([{ type: 'error', error: { code: 'service_shutdown', provider_receipt: {
      reason: 'unexpected_model', requested_model: muse, model, selected_model, provider: 'Meta', usage: { input_tokens: 30, output_tokens: 7, cost: 0.004 },
    } } }]);
    expect(fetch).toHaveBeenCalledTimes(1);
  } finally { sqlite.close(); }
});

it('preserves the paid pin and cap while permitting new free turns when the independent free window resets', async () => {
  vi.useFakeTimers(); vi.setSystemTime(new Date('2026-11-11T23:59:59Z'));
  const { sqlite, db } = accountingDatabase();
  const env = { ...testEnv(), AGENT_USAGE_DB: db, AGENT_MUSE_MODE: 'qualified' };
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(responseEvents({ ...completed, model: museBase }))
    .mockResolvedValueOnce(Response.json({ error: { metadata: { limit_source: 'openrouter_workspace_budget', resets_at: '2026-12-01T00:00:00Z' } } }, { status: 403 }))
    .mockResolvedValueOnce(responseEvents({ ...completed, model: muse }));
  try {
    sqlite.prepare('INSERT INTO terra_daily VALUES (?,?)').run('2026-11-11', terraDailyTokens);
    sqlite.prepare('INSERT INTO provider_cooldowns VALUES (?,?)').run('openrouter-free', Date.now() + 1000);
    expect(await relayEvents(await relay.fetch(request(false), env))).toMatchObject([{ response: { model: museBase } }]);
    expect((await relay.fetch(request(false), env)).status).toBe(503);
    vi.advanceTimersByTime(1000);
    sqlite.prepare('INSERT INTO terra_daily VALUES (?,?)').run('2026-11-12', terraDailyTokens);
    expect((await relay.fetch(request(false), env)).status).toBe(503);
    expect(await relayEvents(await relay.fetch(request(false, 2), env))).toMatchObject([{ response: { model: muse } }]);
    expect(fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model)).toEqual([museBase, museBase, muse]);
  } finally { sqlite.close(); }
});

it('uses installed-client terminal envelopes for a malformed classifier body and a gated responder', async () => {
  const { sqlite, db } = accountingDatabase();
  const fetch = vi.spyOn(globalThis, 'fetch');
  try {
    const template = request(true);
    const bad = new Request(template.url, { method: 'POST', headers: template.headers, body: '{INVALID_CLASSIFIER_CANARY' });
    const env = { ...testEnv(), AGENT_USAGE_DB: db };
    const malformed = await relay.fetch(bad, env);
    expect(malformed.status).toBe(400);
    expect(await malformed.json()).toMatchObject({ error: { code: 'unsupported_agent_protocol' } });
    sqlite.prepare('INSERT INTO terra_daily VALUES (?,?)').run(new Date().toISOString().slice(0, 10), terraDailyTokens);
    const gated = await relay.fetch(request(false), env);
    expect(gated.status).toBe(503);
    expect(await gated.json()).toMatchObject({ error: { code: 'service_shutdown' } });
    expect(fetch).not.toHaveBeenCalled();
  } finally { sqlite.close(); }
});
