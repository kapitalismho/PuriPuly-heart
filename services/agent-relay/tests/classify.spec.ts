import { afterEach, describe, expect, it, vi } from 'vitest';

import relay from '../src/index';
import { accountingDatabase, authHeaders, decisionResult, responseEvents, testEnv, turnId } from './fixtures';
import { decider, google } from '../src/providers';

const env = testEnv();
const body = { agent_protocol: 6, turn_id: turnId, input: [{ role: 'user', content: '{"current_message":"synthetic request","recent_messages":[],"active_task":null,"previous_modules":[],"last_puri_action":null}' }] };

function request(value: unknown = body, path = '/v1/classify', host = 'http://127.0.0.1'): Request {
  return new Request(`${host}${path}`, { method: 'POST', headers: authHeaders(), body: JSON.stringify(value) });
}

afterEach(() => vi.restoreAllMocks());

describe('entry classification relay', () => {
  it('uses the direct Google key, unwrapped input and isolated instructions without either unrelated key', async () => {
    const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValue(Response.json(decisionResult()));
    const response = await relay.fetch(request(), { ...env, OPENROUTER_API_KEY: undefined, OPENAI_API_KEY: undefined });
    expect(response.status).toBe(200);
    expect(await response.json()).toMatchObject({ model: google, model_source: 'request', provider: 'Google',
      answers: expect.arrayContaining([{ name: 'route', type: 'choice', choice: 'work' }]), usage: { input_tokens: 100, output_tokens: 0 } });
    const [url, init] = fetch.mock.calls[0];
    expect(url).toBe('https://generativelanguage.googleapis.com/v1beta/decisions');
    expect(init?.headers).toEqual({ 'content-type': 'application/json', 'x-goog-api-key': env.GEMINI_DECISION_API_KEY });
    const sent = JSON.parse(init?.body as string);
    expect(Object.keys(sent).sort()).toEqual(['input', 'model', 'questions']);
    expect(sent.input).toBe(body.input[0].content);
    for (const [name, section, choices] of [
      ['route', 'Route', ['work', 'social', 'out_of_scope', 'unclear']],
      ['effort', 'Effort', ['medium', 'high']], ['context_relation', 'Task relation', ['new', 'continue', 'unclear']],
      ...['audio', 'recognition', 'translation', 'accounts', 'languages', 'output', 'general']
        .map((module) => [`context_${module}`, 'Context modules', ['include', 'omit', 'unclear']]),
    ] as [string, string, string[]][]) {
      const question = sent.questions[name];
      expect(question.type).toBe('choice');
      expect(question.instructions).toContain('## Input');
      expect(question.instructions).toContain(`## ${section}`);
      expect(question.instructions).not.toContain('{{');
      expect(Object.keys(question.criteria)).toEqual(choices);
    }
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('falls back to the independently authenticated Decider and bills both attempts within one logical admission', async () => {
    const served = 'perplexity/pplx-decider-v1.3-20261112';
    const fetch = vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(Response.json({ error: { status: 'RESOURCE_EXHAUSTED' },
        usage: { total_input_tokens: 12, total_output_tokens: 0 } }, { status: 429 }))
      .mockResolvedValueOnce(Response.json({ model: served, openrouter_metadata: { endpoints: { available: [
        { selected: false, provider: 'unused', model: 'unused' }, { selected: true, provider: 'Perplexity', model: decider },
      ] } }, answers: decisionResult().answers,
        usage: { input_tokens: 100, output_tokens: 2, cost: 0 } }));
    const { db, sqlite } = accountingDatabase();
    try {
      const res = await relay.fetch(request(), { ...env, OPENAI_API_KEY: undefined, AGENT_USAGE_DB: db });
      expect(await res.json()).toMatchObject({ model: served, selected_model: decider, model_source: 'response', requested_model: decider, provider: 'Perplexity' });
      const [url, init] = fetch.mock.calls[1];
      expect(url).toBe('https://openrouter.ai/api/alpha/decisions');
      expect(init?.headers).toEqual({ 'content-type': 'application/json', authorization: `Bearer ${env.OPENROUTER_API_KEY}`, 'x-openrouter-metadata': 'enabled' });
      const sent = JSON.parse(init?.body as string);
      expect(sent.state).toBe(body.input[0].content);
      expect(sent).not.toHaveProperty('input');
      expect(sent.questions).toEqual(JSON.parse(fetch.mock.calls[0][1]?.body as string).questions);
      expect(sqlite.prepare('SELECT model_admissions FROM prompt_turns').get()).toEqual({ model_admissions: 1 });
      expect(sqlite.prepare('SELECT decisions_calls FROM usage_daily').get()).toEqual({ decisions_calls: 2 });
      expect(sqlite.prepare('SELECT requests FROM protocol_daily').get()).toEqual({ requests: 1 });
      expect(sqlite.prepare('SELECT * FROM terra_daily').all()).toEqual([]);
      expect(sqlite.prepare('SELECT * FROM request_slots').all()).toEqual([]);
      expect(sqlite.prepare('SELECT model, served_model, input_tokens, unknown_cost_count FROM provider_usage_daily ORDER BY model').all())
        .toEqual([{ model: google, served_model: '', input_tokens: 12, unknown_cost_count: 1 },
          { model: decider, served_model: served, input_tokens: 100, unknown_cost_count: 0 }]);
    } finally { sqlite.close(); }
  });

  it.each(['social', 'out_of_scope'])('forces %s to one low-effort request with no available tools', async (route) => {
    const fetch = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => responseEvents({ object: 'response', status: 'completed', output: [] }));
    expect((await relay.fetch(request({ ...body, route, effort: 'high', allow_tools: true }, '/v1/respond'), env)).status).toBe(200);
    const sent = JSON.parse(fetch.mock.calls[0][1]?.body as string);
    expect(sent.reasoning.effort).toBe('low');
    expect(sent.tool_choice).toBe('none');
    expect(sent.parallel_tool_calls).toBe(false);
    expect(sent.tools).toEqual([]);
    expect(sent.input).toEqual(body.input);
    expect(sent).not.toHaveProperty('prompt_cache_options');
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it.each(['social', 'out_of_scope'])('rejects retired xhigh on %s rather than silently converting it to low', async (route) => {
    const fetch = vi.spyOn(globalThis, 'fetch');
    const response = await relay.fetch(request({ ...body, route, effort: 'xhigh', allow_tools: false }, '/v1/respond'), env);
    expect(response.status).toBe(400);
    expect(await response.json()).toMatchObject({ error: { code: 'invalid_request' } });
    expect(fetch).not.toHaveBeenCalled();
  });

  it.each([
    [401, { error: { message: 'PRIVATE_ERROR_CANARY' } }, { stage: 'http', http_status: 401 }],
    [400, { error: { status: 'INVALID_ARGUMENT', message: 'PRIVATE_ERROR_CANARY', details: [
      { reason: 'PRIVATE_REASON_CANARY' },
      { reason: 'API_KEY_INVALID', metadata: { consumer: 'PRIVATE_PROJECT_CANARY' } },
    ] } }, { stage: 'http', http_status: 400, reason: 'API_KEY_INVALID' }],
    [200, { answers: {} }, { stage: 'response' }],
    [200, { answers: { ...decisionResult().answers, route: { type: 'choice', choice: 'approve' } } }, { stage: 'response' }],
  ])('uses Decider after a Google configuration error (%s), without poisoning health', async (status, value, issue) => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(Response.json(value, { status }))
      .mockResolvedValueOnce(Response.json({ ...decisionResult(), model: decider }))
      .mockResolvedValueOnce(Response.json(decisionResult()));
    const { db, sqlite } = accountingDatabase();
    try {
      const configured = { ...env, AGENT_USAGE_DB: db };
      const recovered = await relay.fetch(request(), configured);
      expect(recovered.status).toBe(200);
      expect(await recovered.json()).toMatchObject({ requested_model: decider,
        answers: expect.arrayContaining([{ name: 'route', type: 'choice', choice: 'work' }]) });
      expect(warn.mock.calls).toEqual([['relay_classifier_configuration_error', { model: google, ...issue }]]);
      expect((await relay.fetch(request({ ...body, turn_id: 'a'.repeat(32) }), configured)).status).toBe(200);
      expect(fetch.mock.calls.map(([url]) => url)).toEqual([
        'https://generativelanguage.googleapis.com/v1beta/decisions', 'https://openrouter.ai/api/alpha/decisions',
        'https://generativelanguage.googleapis.com/v1beta/decisions',
      ]);
      expect(sqlite.prepare('SELECT * FROM provider_cooldowns').all()).toEqual([]);
    } finally { sqlite.close(); }
  });

  it('signals exhausted classifiers without a paid retry when their credentials are rejected', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    const fetch = vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(Response.json({ error: { status: 'INVALID_ARGUMENT', details: [{ reason: 'API_KEY_INVALID' }] } }, { status: 400 }))
      .mockResolvedValueOnce(Response.json({ error: { code: 401 } }, { status: 401 }));
    const { db, sqlite } = accountingDatabase();
    try {
      const response = await relay.fetch(request(), { ...env, AGENT_USAGE_DB: db });
      expect(response.status).toBe(502);
      expect(await response.json()).toMatchObject({ error: { code: 'upstream_unavailable' } });
      expect(fetch.mock.calls.map(([, init]) => JSON.parse(init?.body as string).model)).toEqual([google, decider]);
      expect(sqlite.prepare('SELECT model_admissions FROM prompt_turns').all()).toEqual([{ model_admissions: 1 }]);
      expect(sqlite.prepare('SELECT * FROM request_slots').all()).toEqual([]);
    } finally { sqlite.close(); }
  });

  it.each([[400, { error: { code: 'safety' } }], [200, { answers: { effort: { type: 'refusal' } } }]])(
    'maps policy refusal to a restrictive terminal answer without replay (%s)', async (status, value) => {
      const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(Response.json(value, { status }));
      expect(await (await relay.fetch(request(), env)).json()).toMatchObject({ answers: [{ type: 'refusal', name: 'route' }] });
      expect(fetch).toHaveBeenCalledTimes(1);
    });
});
