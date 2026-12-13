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

it('retains Google quota failure in the fixed arm, prefers configured Decider in production, and forces free Decider in replay', async () => {
  const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
    const { model } = JSON.parse(init?.body as string);
    return model === google ? providerError(429, 'RequestsPerDay quota exceeded')
      : Response.json(decisionResult(model));
  });
  for (const [mode, expected] of [
    [{ AGENT_MUSE_MODE: 'benchmark-only' }, [google]],
    [{ AGENT_MUSE_MODE: 'qualified' }, [decider]],
    [{ AGENT_MUSE_MODE: 'qualified', OPENROUTER_DECIDER_MODEL: deciderBase }, [deciderBase]],
    [{ AGENT_MUSE_MODE: 'benchmark-only', AGENT_DECISION_MODE: 'decider-only', OPENROUTER_DECIDER_MODEL: deciderBase }, [decider]],
  ] as const) {
    const { sqlite, db } = accountingDatabase();
    try {
      fetch.mockClear();
      const res = await relay.fetch(request(1, true), { ...testEnv(), AGENT_USAGE_DB: db, ...mode });
      const failed = expected[0] === google;
      expect(res.status).toBe(failed ? 502 : 200);
      expect(await res.json()).toMatchObject(failed ? { error: { code: 'upstream_unavailable' } } : { requested_model: expected[0] });
      expect(fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model)).toEqual(expected);
      expect(sqlite.prepare('SELECT model FROM provider_usage_daily ORDER BY model').all()).toEqual(expected.map((model) => ({ model })));
    } finally { sqlite.close(); }
  }
});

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
  const fetch = vi.spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(Response.json({ error: { code: 429, message: 'Rate limit exceeded', metadata: { error_type: 'rate_limit_exceeded' } } },
      { status: 429, headers: { 'X-RateLimit-Limit': '1000', 'X-RateLimit-Remaining': '0',
        'X-RateLimit-Reset': String(Date.parse('2026-11-12T00:00:00Z')) } }))
    .mockResolvedValueOnce(Response.json({ ...decisionResult(deciderBase), model: 'perplexity/pplx-decider-v1.3-20261112' }))
    .mockImplementation(async (_url, init) => {
      const model = JSON.parse(init?.body as string).model;
      return model === decider ? Response.json(decisionResult()) : responseEvents({ ...completed, model,
        usage: { input_tokens: 3, output_tokens: 2, ...(model === muse ? { cost: 0 } : {}) } });
    });
  const models = () => fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model);
  try {
    expect((await relay.fetch(request(1, true), env)).status).toBe(200);
    expect(models()).toEqual([decider, deciderBase]);
    sqlite.prepare('INSERT INTO terra_daily VALUES (?,?)').run('2026-11-11', terraDailyTokens);
    expect(await relayEvents(await relay.fetch(request(1, false), env))).toMatchObject([{ type: 'completed', response: { model: museBase } }]);
    expect(sqlite.prepare('SELECT response_route FROM prompt_turns').get()).toEqual({ response_route: 'muse-paid' });
    vi.advanceTimersByTime(6000);
    sqlite.prepare('INSERT INTO terra_daily VALUES (?,?)').run('2026-11-12', terraDailyTokens);
    expect(await relayEvents(await relay.fetch(request(1, false), env))).toMatchObject([{ type: 'completed', response: { model: museBase } }]);
    expect(await relayEvents(await relay.fetch(request(2, false), env))).toMatchObject([{ type: 'completed', response: { model: muse } }]);
    expect((await relay.fetch(request(2, true), env)).status).toBe(200);
    expect(models()).toEqual([decider, deciderBase, museBase, museBase, muse, decider]);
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
    else expect(await response.json()).toMatchObject({ error: { code: 'service_shutdown' } });
    expect(fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model)).toEqual(promote ? [muse, museBase] : [muse]);
    const classifier = status === 402 ? google : decider;
    fetch.mockReset().mockResolvedValueOnce(Response.json(decisionResult(classifier)));
    const decision = await relay.fetch(request(2, true), env);
    expect(decision.status).toBe(200);
    expect(await decision.json()).toMatchObject({ requested_model: classifier });
    expect(fetch.mock.calls.map(([url]) => url)).toEqual([classifier === google
      ? 'https://generativelanguage.googleapis.com/v1beta/decisions' : 'https://openrouter.ai/api/alpha/decisions']);
  } finally { sqlite.close(); }
});

it('resets Google project daily quota at Pacific midnight and never changes its key or tier', async () => {
  vi.useFakeTimers(); vi.setSystemTime(new Date('2026-07-01T06:59:58Z'));
  const { sqlite, db } = accountingDatabase();
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(providerError(503, 'Unavailable'))
    .mockResolvedValueOnce(providerError(429, 'RequestsPerDay quota exceeded'))
    .mockResolvedValueOnce(Response.json(decisionResult(google)));
  try {
    const env = { ...testEnv(), AGENT_USAGE_DB: db, GEMINI_DECISION_TIER: 'free' };
    for (let i = 1; i <= 3; i++) {
      if (i === 3) vi.advanceTimersByTime(2000);
      const response = await relay.fetch(request(i, true), env);
      expect(response.status).toBe(i === 3 ? 200 : 502);
      expect(await response.json()).toMatchObject(i === 3 ? { requested_model: google } : { error: { code: 'upstream_unavailable' } });
      expect(fetch).toHaveBeenCalledTimes(i === 3 ? 3 : 2);
    }
    expect(fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model)).toEqual([decider, google, google]);
    for (const [, init] of fetch.mock.calls.slice(1)) expect(init?.headers).toMatchObject({ 'x-goog-api-key': env.GEMINI_DECISION_API_KEY });
    expect(sqlite.prepare('SELECT attempts, cost_usd, unknown_cost_count FROM provider_usage_daily WHERE model=?').get(google))
      .toEqual({ attempts: 2, cost_usd: 0, unknown_cost_count: 0 });
  } finally { sqlite.close(); }
});

it('does not substitute paid or Terra in benchmark-only mode; defaults to unavailability for unqualified Muse', async () => {
  const { sqlite, db } = accountingDatabase();
  const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => providerError(429, 'Rate limit exceeded: free-models-per-day.'));
  try {
    const env = { ...testEnv(), OPENROUTER_MUSE_MODEL: museBase, AGENT_USAGE_DB: db };
    expect((await relay.fetch(request(1, false), { ...env, AGENT_MUSE_MODE: 'benchmark-only' })).status).toBe(503);
    sqlite.prepare('INSERT INTO terra_daily VALUES (?,?)').run(new Date().toISOString().slice(0, 10), terraDailyTokens);
    expect((await relay.fetch(request(2, false), env)).status).toBe(503);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(JSON.parse(fetch.mock.calls[0][1]?.body as string).model).toBe(muse);
    expect(sqlite.prepare('SELECT SUM(attempts) AS count FROM provider_usage_daily').get()).toEqual({ count: 1 });
    expect(sqlite.prepare('SELECT * FROM request_slots WHERE installation_hash = ?').all(installationHash)).toEqual([]);
  } finally { sqlite.close(); }
});

it('rejects upstream redirects rather than sending credentials to the redirected location', async () => {
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(Response.redirect('https://untrusted.invalid/decisions', 307));
  expect(await (await relay.fetch(request(1, true), testEnv())).json()).toMatchObject({ error: { code: 'service_shutdown' } });
  expect(fetch.mock.calls).toMatchObject([['https://openrouter.ai/api/alpha/decisions', { redirect: 'manual' }]]);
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

it.each([
  [429, `Daily provider limit reached for ${decider}`, { provider_code: 'LIMIT_EXCEEDED', provider_name: 'Perplexity' }],
  [429, `Daily provider limit reached for ${decider}`, undefined],
  [502, 'The requested model is down', undefined],
] as const)('keeps an ambiguous or upstream %s model failure out of shared health and paid routing (%s)', async (status, message, metadata) => {
  const { sqlite, db } = accountingDatabase();
  const headers = metadata ? { 'X-RateLimit-Limit': '100', 'X-RateLimit-Remaining': '0', 'X-RateLimit-Reset': String(Date.now() + 60_000) } : undefined;
  const fetch = vi.spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(Response.json({ error: { code: status, message, metadata } }, { status, headers }))
    .mockResolvedValueOnce(providerError(503, 'Unavailable'))
    .mockResolvedValueOnce(responseEvents({ ...completed, model: muse, openrouter_metadata: { endpoints: { available: [
      { selected: true, provider: 'Meta', model: 'meta/muse-ember-1.1-20261208:free' },
    ] } } }));
  try {
    const env = { ...testEnv(), AGENT_USAGE_DB: db, AGENT_MUSE_MODE: 'qualified' };
    expect((await relay.fetch(request(1, true), env)).status).toBe(502);
    sqlite.prepare('INSERT INTO terra_daily VALUES (?,?)').run(new Date().toISOString().slice(0, 10), terraDailyTokens);
    const output = await relayEvents(await relay.fetch(request(1, false), env));
    expect(output).toMatchObject([{ type: 'completed', response: { model: muse, requested_model: muse,
      provider: 'Meta', selected_model: 'meta/muse-ember-1.1-20261208:free' } }]);
    expect(fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model)).toEqual([decider, google, muse]);
  } finally { sqlite.close(); }
});

it.each([
  ['openrouter_guardrail_budget', 502, true], ['openrouter_workspace_budget', 502, true], ['openrouter_key_limit', 502, true],
  ['permission_denied', 502, false], ['privacy_policy', 503, false],
] as const)('distinguishes OpenRouter 403 %s without a paid retry or suppressing Terra', async (limit_source, status, cooldown) => {
  vi.spyOn(console, 'warn').mockImplementation(() => {});
  const { sqlite, db } = accountingDatabase();
  const reset = new Date(Date.now() + 60_000);
  const fetch = vi.spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(Response.json({ error: { code: 403, message: 'Not permitted', metadata: {
      limit_source, resets_at: reset.toISOString(),
    } } }, { status: 403 }))
    .mockResolvedValueOnce(providerError(503, 'Unavailable'))
    .mockResolvedValueOnce(responseEvents({ ...completed, model: terra }))
    .mockResolvedValueOnce(responseEvents({ ...completed, model: muse }));
  try {
    const env = { ...testEnv(), AGENT_USAGE_DB: db, AGENT_MUSE_MODE: 'qualified' };
    const response = await relay.fetch(request(1, true), env);
    expect(response.status).toBe(status);
    expect(await response.json()).toMatchObject({ error: { code: status === 502 ? 'upstream_unavailable' : 'service_shutdown' } });
    const health = sqlite.prepare('SELECT until_ms FROM provider_cooldowns WHERE scope=?').all(`budget:${decider}`);
    expect(health).toEqual(cooldown ? [{ until_ms: reset.getTime() }] : []);
    if (status === 502) {
      expect(await relayEvents(await relay.fetch(request(1, false), env))).toMatchObject([{ type: 'completed', response: { model: terra } }]);
      sqlite.prepare('UPDATE terra_daily SET tokens = ?').run(terraDailyTokens);
      expect(await relayEvents(await relay.fetch(request(2, false), env))).toMatchObject([{ type: 'completed', response: { model: muse } }]);
    }
    expect(fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model)).toEqual(status === 502 ? [decider, google, terra, muse] : [decider]);
  } finally { sqlite.close(); }
});

it.each([
  ['a data-policy routing denial', () => providerError(404, 'No endpoints match your data policy')],
  ['a refusal with no serving model', () => Response.json({ answers: { route: { type: 'refusal' } } })],
] as const)('does not try paid Decider or Google when free Decider returns %s', async (_kind, denied) => {
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(denied());
  const response = await relay.fetch(request(1, true), testEnv());
  expect(response.status).toBe(503);
  expect(await response.json()).toMatchObject({ error: { code: 'service_shutdown' } });
  expect(fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model)).toEqual([decider]);
});

it.each([
  { type: 'response.failed', response: { error: { code: 'misalignment_policy_violation' } } },
  { type: 'response.failed', response: { error: { code: 'bio_policy' } } },
  { type: 'response.refusal.delta', delta: 'I cannot do that.' },
])('does not replay a rejected Terra request after $type', async (event) => {
  const { sqlite, db } = accountingDatabase();
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(sse(event));
  try {
    const response = await relay.fetch(request(1, false), { ...testEnv(), AGENT_USAGE_DB: db, AGENT_MUSE_MODE: 'qualified' });
    expect(await relayEvents(response)).toEqual([{ type: 'error', error: { code: 'provider_refusal' } }]);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(sqlite.prepare('SELECT * FROM provider_cooldowns').all()).toEqual([]);
  } finally { sqlite.close(); }
});

it.each([['authentication', 'service_shutdown'], ['content_policy_violation', 'provider_refusal']] as const)(
  'honors canonical Responses %s over its lossy server_error wrapper', async (error_type, expected) => {
    const { sqlite, db } = accountingDatabase();
    const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(sse({
      type: 'response.failed', response: { error_type, error: { code: 'server_error' } },
    }));
    try {
      const response = await relay.fetch(request(1, false), { ...testEnv(), AGENT_USAGE_DB: db, AGENT_MUSE_MODE: 'benchmark-only' });
      expect(await relayEvents(response)).toEqual([{ type: 'error', error: { code: expected } }]);
      expect(fetch).toHaveBeenCalledTimes(1);
      expect(sqlite.prepare('SELECT * FROM provider_cooldowns').all()).toEqual([]);
    } finally { sqlite.close(); }
  });
