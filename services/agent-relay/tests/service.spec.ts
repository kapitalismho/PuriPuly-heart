import { afterEach, describe, expect, it, vi } from 'vitest';

import relay from '../src/index';
import { authHeaders, decisionResult, responseEvents, signToken, testEnv, tokenSecret, turnId, usageDatabase } from './fixtures';

const classify = { agent_protocol: 10, turn_id: turnId, input: [{ role: 'user', content: 'Synthetic request' }] };
const respond = { agent_protocol: 10, turn_id: turnId, input: [
  { type: 'configuration_update', reasoning: { effort: 'high' } }, ...classify.input,
], route: 'work', effort: 'high', allow_tools: true };

function request(path = '/v1/respond', body: unknown = respond, authorization = authHeaders().authorization): Request {
  return new Request(`https://relay.example${path}`, { method: 'POST', headers: { authorization }, body: JSON.stringify(body) });
}

async function settled(request: Request, env: Parameters<typeof relay.fetch>[1]): Promise<Response> {
  const response = await relay.fetch(request, env);
  await response.clone().arrayBuffer();
  return response;
}

function result() {
  return { object: 'response', status: 'completed', output: [], usage: {
    input_tokens: 100,
    input_tokens_details: { cached_tokens: 20, cache_write_tokens: 10 }, output_tokens: 20,
    output_tokens_details: { reasoning_tokens: 15 }, total_tokens: 120 } };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe('bounded relay service', () => {
  it('requires a signed short-lived broker identity on every content endpoint', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-11-01T00:00:00.900Z'));
    const upstream = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected upstream request'));
    const env = testEnv();
    const now = Math.floor(Date.now() / 1000);
    const invalid = [
      ['missing token', ''],
      ['raw installation identity', 'Bearer raw-installation-id'],
      ['unsigned algorithm', `Bearer ${signToken({}, { alg: 'none', typ: 'JWT' })}`],
      ['untrusted key header', `Bearer ${signToken({}, { alg: 'HS256', typ: 'JWT', kid: 'untrusted' })}`],
      ['wrong token type', `Bearer ${signToken({}, { alg: 'HS256', typ: 'not-JWT' })}`],
      ['wrong signature', `Bearer ${signToken({}, undefined, 'different-synthetic-secret-at-least32bytes')}`],
      ['wrong issuer', `Bearer ${signToken({ iss: 'other' })}`],
      ['array audience', `Bearer ${signToken({ aud: ['puripuly-agent-relay'] })}`],
      ['raw subject', `Bearer ${signToken({ sub: 'raw-installation-id' })}`],
      ['uppercase subject', `Bearer ${signToken({ sub: 'A'.repeat(64) })}`],
      ['future-issued token', `Bearer ${signToken({ iat: now + 1 })}`],
      ['expired token', `Bearer ${signToken({ exp: now })}`],
      ['overlong token lifetime', `Bearer ${signToken({ exp: now + 3601 })}`],
      ['fractional issued time', `Bearer ${signToken({ iat: now + 0.5 })}`],
      ['string expiry', `Bearer ${signToken({ exp: String(now + 3600) })}`],
    ] as const;
    for (const [path, body] of [['/v1/respond', respond], ['/v1/classify', classify],
      ['/v1/support', { private: 'must not be read' }]] as const) {
      for (const [name, authorization] of invalid) {
        const response = await relay.fetch(request(path, body, authorization), env);
        expect(response.status, `${path}: ${name}`).toBe(401);
        expect(await response.json(), `${path}: ${name}`).toMatchObject({ error: { code: 'service_authentication_failed' } });
      }
    }
    for (const [path, body] of [['/v1/respond', respond], ['/v1/classify', classify]] as const) {
      for (const secret of [undefined, '', 'short']) {
        const response = await relay.fetch(request(path, body), { ...env, PURI_TOKEN_SECRET: secret });
        expect(response.status, path).toBe(503);
        expect(await response.json()).toMatchObject({ error: { code: 'service_shutdown' } });
      }
    }
    expect(upstream).not.toHaveBeenCalled();
  });

  it('verifies each token and its expiry across verification-key reuse and secret changes', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-11-01T00:00:00Z'));
    const alternate = 'synthetic-rotated-relay-token-secret-32-bytes';
    const originalToken = signToken();
    const alternateToken = signToken({}, undefined, alternate);
    const upstream = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => Response.json(decisionResult()));
    for (const [secret, token, status] of [
      [tokenSecret, originalToken, 200],
      [alternate, originalToken, 401],
      [alternate, alternateToken, 200],
      [tokenSecret, alternateToken, 401],
      [tokenSecret, originalToken, 200],
    ] as const) {
      const response = await relay.fetch(request('/v1/classify', classify, `Bearer ${token}`), { ...testEnv(), PURI_TOKEN_SECRET: secret });
      expect(response.status).toBe(status);
      if (status === 401) {
        expect(await response.json()).toMatchObject({ error: { code: 'service_authentication_failed' } });
      }
    }
    vi.advanceTimersByTime(3599000);
    expect((await relay.fetch(request('/v1/classify', classify, `Bearer ${originalToken}`), testEnv())).status).toBe(200);
    vi.advanceTimersByTime(1000);
    const expired = await relay.fetch(request('/v1/classify', classify, `Bearer ${originalToken}`), testEnv());
    expect(expired.status).toBe(401);
    expect(await expired.json()).toMatchObject({ error: { code: 'service_authentication_failed' } });
    expect(upstream).toHaveBeenCalledTimes(4);
  });

  it('recovers after a verification-key preparation failure without retaining a failed key', async () => {
    const secret = 'synthetic-transient-import-failure-secret-32-bytes';
    const token = signToken({}, undefined, secret);
    const upstream = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => Response.json(decisionResult()));
    const env = { ...testEnv(), PURI_TOKEN_SECRET: secret };
    vi.spyOn(crypto.subtle, 'importKey').mockRejectedValueOnce(new Error('Synthetic key preparation failure'));
    const failed = await relay.fetch(request('/v1/classify', classify, `Bearer ${token}`), env);
    expect(failed.status).toBe(401);
    expect(await failed.json()).toMatchObject({ error: { code: 'service_authentication_failed' } });
    expect((await relay.fetch(request('/v1/classify', classify, `Bearer ${token}`), env)).status).toBe(200);
    expect(upstream).toHaveBeenCalledTimes(1);
  });

  it('keeps support disabled without reading or claiming receipt until configured', async () => {
    const upstream = vi.spyOn(globalThis, 'fetch');
    const upload = request('/v1/support', { private: 'synthetic report' });
    const read = vi.spyOn(upload, 'json');
    const response = await relay.fetch(upload, { PURI_TOKEN_SECRET: tokenSecret });
    expect(response.status).toBe(503);
    expect(await response.json()).toEqual({ error: { code: 'support_unavailable',
      message: 'Support reports are unavailable. No report was accepted or stored.' } });
    expect(upload.bodyUsed).toBe(false);
    expect(read).not.toHaveBeenCalled();
    expect(upstream).not.toHaveBeenCalled();
  });

  it.each([['/v1/classify', classify], ['/v1/respond', respond]] as const)(
    'requires a valid prompt turn ID through %s before admission', async (path, body) => {
      const upstream = vi.spyOn(globalThis, 'fetch');
      const database = usageDatabase();
      const env = { ...testEnv(), AGENT_USAGE_DB: database.db };
      const { turn_id, ...anonymous } = body;
      const missing = await relay.fetch(request(path, anonymous), env);
      expect(missing.status).toBe(400);
      expect(await missing.json()).toMatchObject({ error: { code: 'unsupported_agent_protocol' } });
      for (const invalid of [null, '', turn_id.slice(1), `${turn_id}0`, turn_id.toUpperCase(), 'g'.repeat(32), 32, [turn_id]]) {
        const response = await relay.fetch(request(path, { ...body, turn_id: invalid }), env);
        expect(response.status).toBe(400);
        expect(await response.json()).toMatchObject({ error: { code: path === '/v1/classify' ? 'unsupported_agent_protocol' : 'invalid_request' } });
      }
      expect(database.admission).not.toHaveBeenCalled();
      expect(database.writes).toEqual([]);
      expect(upstream).not.toHaveBeenCalled();
    });

  it('fails closed before calls and reports post-call accounting uncertainty with no raw logs', async () => {
    const upstream = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => responseEvents(result()));
    const log = vi.spyOn(console, 'log');
    const warn = vi.spyOn(console, 'warn');
    const error = vi.spyOn(console, 'error');
    const env = testEnv();
    expect((await relay.fetch(request(), { ...env, AGENT_USAGE_DB: undefined })).status).toBe(503);
    const database = usageDatabase();
    database.admission.mockRejectedValueOnce(new Error('private database details'));
    const configured = { ...env, AGENT_USAGE_DB: database.db };
    const before = await relay.fetch(request(), configured);
    expect(before.status).toBe(503);
    expect(await before.text()).toContain('No model request was started');
    expect(upstream).not.toHaveBeenCalled();
    for (const admitted of [undefined, false, 0, '0', {}, { turn_id: null }, { turn_id: 'f'.repeat(32) }]) {
      database.admission.mockResolvedValueOnce(admitted);
      expect((await relay.fetch(request(), configured)).status).toBe(503);
    }
    expect(upstream).not.toHaveBeenCalled();
    database.run.mockRejectedValueOnce(new Error('private database details'));
    const after = await settled(request(), configured);
    expect(after.status).toBe(200);
    expect(await after.text()).toContain('service_shutdown');
    expect(upstream).toHaveBeenCalledTimes(1);
    expect(log).not.toHaveBeenCalled();
    expect(warn).not.toHaveBeenCalled();
    expect(error).not.toHaveBeenCalled();
  });

  it('rejects unapproved model families rather than dispatching a different version', async () => {
    const upstream = vi.spyOn(globalThis, 'fetch');
    expect(await (await relay.fetch(request(), { ...testEnv(), OPENROUTER_MUSE_MODEL: 'meta/another-model:free' })).json())
      .toMatchObject({ error: { code: 'service_shutdown' } });
    expect(upstream).not.toHaveBeenCalled();
  });
});
