import { afterEach, expect, it, vi } from 'vitest';
import relay from '../src/index';
import { decider, deciderBase, google, muse, museBase, terra } from '../src/providers';
import { terraDailyTokens } from '../src/usage';
import { accountingDatabase, authHeaders, decisionResult, installationHash, relayEvents, responseEvents, testEnv } from './fixtures';

const config = { type: 'configuration_update', reasoning: { effort: 'high' } };
const user = { role: 'user', content: 'Synthetic caption size.' };
const call = { type: 'function_call', call_id: 'caption', name: 'read_app', arguments: '{"topic":"output"}' };
const receipt = { type: 'function_call_output', call_id: 'caption', output: '{"font_size":28}' };
const history = [config, user, { type: 'reasoning', summary: [], encrypted_content: 'private-envelope' }, call, receipt];
const completed = { object: 'response', status: 'completed', output: [], usage: { input_tokens: 10, output_tokens: 3, cost: 0 } };
function request(id: number, classification: boolean, input = history, allow_tools = true) {
  return new Request(`https://relay.test/v1/${classification ? 'classify' : 'respond'}`, { method: 'POST', headers: authHeaders(),
    body: JSON.stringify({ agent_protocol: 6, turn_id: id.toString(16).padStart(32, '0'),
      ...(classification ? { input: [user] } : { input, route: 'work', effort: 'high', allow_tools }) }) });
}
function providerError(status: number, message: string, code: string | number = status) {
  return Response.json({ error: { code, message } }, { status });
}
function sse(...events: object[]) {
  return new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''), { headers: { 'content-type': 'text/event-stream' } });
}
afterEach(() => { vi.restoreAllMocks(); vi.useRealTimers(); });

it('preserves committed tool history and charges every attempt, not every admission, when a 200 stream fails before output', async () => {
  const { sqlite, db } = accountingDatabase();
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(sse({ type: 'response.function_call_arguments.delta', delta: '{}' },
    { type: 'response.failed', response: { ...completed, model: terra, error: { code: 'server_error' } } }))
    .mockImplementation(async () => responseEvents({ ...completed, model: muse }));
  const env = { ...testEnv(), AGENT_USAGE_DB: db, AGENT_MUSE_MODE: 'qualified' };
  try {
    expect(await relayEvents(await relay.fetch(request(1, false), env))).toMatchObject([{ type: 'completed', response: { model: muse, relay_tools_enabled: true } }]);
    const sent = fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string));
    expect(sent.map((r) => r.model)).toEqual([terra, muse]);
    expect(sent[1]).toMatchObject({ input: [user, call, receipt], store: false, tool_choice: 'auto', reasoning: { effort: 'high' } });
    for (const key of ['prompt_cache_options', 'include', 'previous_response_id', 'safety_identifier']) expect(sent[1]).not.toHaveProperty(key);
    expect(sqlite.prepare('SELECT model_admissions,response_route FROM prompt_turns').get()).toEqual({ model_admissions: 1, response_route: 'muse' });
    expect(sqlite.prepare('SELECT requests FROM protocol_daily').get()).toEqual({ requests: 1 });
    expect(sqlite.prepare('SELECT tokens FROM terra_daily').get()).toEqual({ tokens: 13 });
    expect(sqlite.prepare('SELECT responses_calls, missing_usage_count FROM usage_daily').get()).toEqual({ responses_calls: 2, missing_usage_count: 0 });
    const continuation = await relayEvents(await relay.fetch(request(1, false, history, false), env));
    expect(continuation).toMatchObject([{ type: 'completed', response: { model: muse, relay_tools_enabled: false } }]);
    const follow = JSON.parse(fetch.mock.calls[2][1]?.body as string);
    expect(follow.input).toEqual([user, call, receipt]);
    expect(follow).not.toHaveProperty('tools');
    expect(follow).not.toHaveProperty('tool_choice');
  } finally { sqlite.close(); }
});

it('interrupts after visible text and never replays a provider or a tool call in the interrupted stream', async () => {
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(sse({ type: 'response.output_text.delta', delta: 'Visible.' },
    { type: 'response.failed', response: { ...completed, model: terra, output: [call], error: { code: 'server_error' } } }));
  expect(await relayEvents(await relay.fetch(request(1, false), { ...testEnv(), AGENT_MUSE_MODE: 'qualified' }))).toEqual([
    { type: 'text_delta', text: 'Visible.' }, { type: 'error', error: { code: 'upstream_unavailable' } },
  ]);
  expect(fetch).toHaveBeenCalledTimes(1);
});

it('promotes only the exhausted free pool, retains a paid pin, and recovers new free turns at UTC midnight', async () => {
  vi.useFakeTimers(); vi.setSystemTime(new Date('2026-11-11T23:59:58Z'));
  const { sqlite, db } = accountingDatabase();
  const env = { ...testEnv(), AGENT_USAGE_DB: db, AGENT_MUSE_MODE: 'qualified' };
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(providerError(503, 'Unavailable'))
    .mockResolvedValueOnce(providerError(429, 'Rate limit exceeded: free-models-per-day.'))
    .mockResolvedValueOnce(Response.json({ ...decisionResult(), model: 'perplexity/pplx-decider-v1.3-20261112', usage: { input_tokens: 7, output_tokens: 1, cost: 0.003 } }))
    .mockImplementation(async (_url, init) => {
      const model = JSON.parse(init?.body as string).model;
      return model === google ? Response.json(decisionResult()) : responseEvents({ ...completed, model,
        usage: { input_tokens: 3, output_tokens: 2, ...(model === muse ? { cost: 0 } : {}) } });
    });
  const models = () => fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model);
  try {
    expect((await relay.fetch(request(1, true), env)).status).toBe(200);
    expect(models()).toEqual([google, decider, deciderBase]);
    sqlite.prepare('INSERT INTO terra_daily VALUES (?,?)').run('2026-11-11', terraDailyTokens);
    expect(await relayEvents(await relay.fetch(request(1, false), env))).toMatchObject([{ type: 'completed', response: { model: museBase } }]);
    expect(sqlite.prepare('SELECT response_route FROM prompt_turns').get()).toEqual({ response_route: 'muse-paid' });
    vi.advanceTimersByTime(6000);
    sqlite.prepare('INSERT INTO terra_daily VALUES (?,?)').run('2026-11-12', terraDailyTokens);
    expect(await relayEvents(await relay.fetch(request(1, false), env))).toMatchObject([{ type: 'completed', response: { model: museBase } }]);
    expect(await relayEvents(await relay.fetch(request(2, false), env))).toMatchObject([{ type: 'completed', response: { model: muse } }]);
    expect((await relay.fetch(request(2, true), env)).status).toBe(200);
    expect(models()).toEqual([google, decider, deciderBase, museBase, museBase, muse, google]);
    expect(sqlite.prepare('SELECT unknown_cost_count FROM provider_usage_daily WHERE model=?').all(museBase))
      .toEqual([{ unknown_cost_count: 1 }, { unknown_cost_count: 1 }]);
  } finally { sqlite.close(); }
});

it.each([
  [429, 'model is busy', 'rate_limit_exceeded', false], [402, 'credit limit reached', 402, false],
  [404, 'No endpoints match your data policy', 404, false], [404, `No endpoints found for ${muse}`, 404, false],
  [404, `Model not found: ${muse}`, 'model_not_found', true],
] as const)('uses paid only for confirmed offering removal, not provider/account errors (%s %s)', async (status, message, code, promote) => {
  const { sqlite, db } = accountingDatabase();
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(providerError(status, message, code))
    .mockResolvedValueOnce(responseEvents({ ...completed, model: museBase }));
  try {
    sqlite.prepare('INSERT INTO terra_daily VALUES (?,?)').run(new Date().toISOString().slice(0, 10), terraDailyTokens);
    const env = { ...testEnv(), AGENT_USAGE_DB: db, AGENT_MUSE_MODE: 'qualified' };
    const response = await relay.fetch(request(1, false), env);
    if (promote) expect(await relayEvents(response)).toMatchObject([{ type: 'completed', response: { model: museBase } }]);
    else expect(await response.json()).toMatchObject({ error: { code: status === 404 ? 'provider_configuration_error' : 'upstream_unavailable' } });
    expect(fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model)).toEqual(promote ? [muse, museBase] : [muse]);
    fetch.mockReset().mockResolvedValueOnce(Response.json(decisionResult()));
    expect((await relay.fetch(request(2, true), env)).status).toBe(200);
    expect(fetch.mock.calls[0][0]).toBe('https://generativelanguage.googleapis.com/v1beta/decisions');
  } finally { sqlite.close(); }
});

it('resets Google project daily quota at Pacific midnight and never changes its key or tier', async () => {
  vi.useFakeTimers(); vi.setSystemTime(new Date('2026-07-01T06:59:58Z'));
  const { sqlite, db } = accountingDatabase();
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(providerError(429, 'RequestsPerDay quota exceeded'))
    .mockImplementation(async (url) => String(url).includes('openrouter') ? Response.json({ ...decisionResult(), model: decider }) : Response.json(decisionResult()));
  try {
    const env = { ...testEnv(), AGENT_USAGE_DB: db, GEMINI_DECISION_TIER: 'free' };
    for (let i = 1; i <= 3; i++) {
      if (i === 3) vi.advanceTimersByTime(2000);
      expect((await relay.fetch(request(i, true), env)).status).toBe(200);
    }
    expect(fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model)).toEqual([google, decider, decider, google]);
  } finally { sqlite.close(); }
});

it('does not substitute paid or Terra in benchmark-only mode; defaults to unavailability for unqualified Muse', async () => {
  const { sqlite, db } = accountingDatabase();
  const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => providerError(429, 'Rate limit exceeded: free-models-per-day.'));
  try {
    const env = { ...testEnv(), OPENROUTER_MUSE_MODEL: museBase, AGENT_USAGE_DB: db };
    expect((await relay.fetch(request(1, false), { ...env, AGENT_MUSE_MODE: 'benchmark-only' })).status).toBe(502);
    sqlite.prepare('INSERT INTO terra_daily VALUES (?,?)').run(new Date().toISOString().slice(0, 10), terraDailyTokens);
    expect((await relay.fetch(request(2, false), env)).status).toBe(502);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(JSON.parse(fetch.mock.calls[0][1]?.body as string).model).toBe(muse);
    expect(sqlite.prepare('SELECT SUM(attempts) AS count FROM provider_usage_daily').get()).toEqual({ count: 1 });
    expect(sqlite.prepare('SELECT * FROM request_slots WHERE installation_hash = ?').all(installationHash)).toEqual([]);
  } finally { sqlite.close(); }
});

it('rejects upstream redirects rather than sending credentials to the redirected location', async () => {
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(Response.redirect('https://untrusted.invalid/decisions', 307));
  expect(await (await relay.fetch(request(1, true), testEnv())).json()).toMatchObject({ error: { code: 'provider_configuration_error' } });
  expect(fetch.mock.calls).toMatchObject([['https://generativelanguage.googleapis.com/v1beta/decisions', { redirect: 'manual' }]]);
});

it('retains the paid Muse route chosen by server config after switching the configured preference back to free', async () => {
  const { sqlite, db } = accountingDatabase();
  const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) =>
    responseEvents({ ...completed, model: JSON.parse(init?.body as string).model }));
  try {
    sqlite.prepare('INSERT INTO terra_daily VALUES (?,?)').run(new Date().toISOString().slice(0, 10), terraDailyTokens);
    const normal = { ...testEnv(), AGENT_MUSE_MODE: 'qualified', AGENT_USAGE_DB: db };
    for (const [id, env, model] of [[1, { ...normal, OPENROUTER_MUSE_MODEL: museBase }, museBase], [1, normal, museBase],
      [2, normal, muse]] as const) {
      expect(await relayEvents(await relay.fetch(request(id, false), env))).toMatchObject([{ type: 'completed', response: { model } }]);
    }
    expect(fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model)).toEqual([museBase, museBase, muse]);
  } finally { sqlite.close(); }
});
