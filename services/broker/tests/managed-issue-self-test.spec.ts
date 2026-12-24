import type { ExecutionContext } from 'hono';
import { afterEach, describe, expect, it, vi } from 'vitest';

import worker from '../src/index';
import { runManagedIssueSelfTestIfDue, SELF_TEST_PATH } from '../src/managed-issue-self-test';
import { createTestBrokerEnv, type TestBrokerEnv } from './test-support/sqlite-d1';

const ctx = { waitUntil() {}, passThroughOnException() {} } as unknown as ExecutionContext;

function stubProvider(options: { createStatus?: number; deleteStatus?: number } = {}) {
  const provider = { keys: new Set<string>(), alerts: [] as string[], options };
  vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? 'GET';
    if (url.startsWith('https://discord.test/')) {
      const { title } = JSON.parse(String(init?.body)).embeds[0];
      if (title.startsWith('Managed trial issuance')) provider.alerts.push(title);
      return new Response(null, { status: 204 });
    }
    if (url === 'https://openrouter.ai/api/v1/key') return Response.json({ data: {} });
    if (url.endsWith('/assignments/keys')) return Response.json({ assigned_count: 1 });
    if (url === 'https://openrouter.ai/api/v1/keys' && method === 'POST') {
      if (provider.options.createStatus) return new Response('{}', { status: provider.options.createStatus });
      provider.keys.add('hash_self_test');
      return Response.json({ key: 'sk-or-v1-self-test', data: { hash: 'hash_self_test' } }, { status: 201 });
    }
    if (url === 'https://openrouter.ai/api/v1/keys/hash_self_test') {
      if (method === 'DELETE' && provider.options.deleteStatus) {
        return new Response('{}', { status: provider.options.deleteStatus });
      }
      if (!provider.keys.has('hash_self_test')) return new Response('{}', { status: 404 });
      if (method === 'DELETE') {
        provider.keys.delete('hash_self_test');
        return Response.json({ deleted: true });
      }
      return Response.json({ data: { hash: 'hash_self_test', disabled: true } });
    }
    throw new Error(`unexpected request ${method} ${url}`);
  });
  return provider;
}

const remainingRows = (env: TestBrokerEnv) => [
  'installations', 'openrouter_entitlements', 'discord_identities', 'discord_oauth_sessions',
  'managed_operations', 'managed_operation_attempts', 'managed_key_deliveries', 'broker_issue_success_events',
].filter((table) => Number(env.__db.prepare(`SELECT COUNT(*) AS n FROM ${table}`).get()?.n) > 0);

describe('managed issue self-test', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('issues, acknowledges and removes a key without leaving records, then waits six hours', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    const env = createTestBrokerEnv();
    const provider = stubProvider();

    expect(await runManagedIssueSelfTestIfDue(env, ctx)).toMatchObject({ ok: true, step: 'done', cleaned: true });
    expect(provider.keys.size).toBe(0);
    expect(remainingRows(env)).toEqual([]);
    expect(provider.alerts).toEqual([]);

    vi.setSystemTime(Date.now() + 5 * 60 * 60_000);
    expect(await runManagedIssueSelfTestIfDue(env, ctx)).toBeNull();
    vi.setSystemTime(Date.now() + 61 * 60_000);
    expect(await runManagedIssueSelfTestIfDue(env, ctx)).toMatchObject({ ok: true });
  });

  it('alerts once when issuance starts failing and once when it recovers', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    const env = createTestBrokerEnv();
    const provider = stubProvider({ createStatus: 500 });

    expect(await runManagedIssueSelfTestIfDue(env, ctx)).toMatchObject({ ok: false, step: 'issue' });
    expect(await runManagedIssueSelfTestIfDue(env, ctx)).toBeNull();
    vi.setSystemTime(Date.now() + 10 * 60_000);
    expect(await runManagedIssueSelfTestIfDue(env, ctx)).toMatchObject({ ok: false });
    expect(provider.alerts).toEqual(['Managed trial issuance is failing']);

    provider.options.createStatus = undefined;
    vi.setSystemTime(Date.now() + 10 * 60_000);
    expect(await runManagedIssueSelfTestIfDue(env, ctx)).toMatchObject({ ok: true });
    expect(provider.alerts).toEqual(['Managed trial issuance is failing', 'Managed trial issuance recovered']);
  });

  it('runs through the Worker request path and rejects callers without its token', async () => {
    const env = createTestBrokerEnv();
    const provider = stubProvider();
    const url = `https://puripuly-broker.salee.sarl${SELF_TEST_PATH}`;
    for (const headers of [{}, { 'x-self-test-token': 'guess' }] as HeadersInit[]) {
      expect((await worker.fetch(new Request(url, { method: 'POST', headers }), env, ctx)).status).toBe(404);
    }
    const SELF = {
      fetch: async (input: string, init: RequestInit) => {
        const response = await worker.fetch(new Request(input, init), env, ctx);
        response.headers.set('cf-placement', 'remote-SIN');
        return response;
      },
    } as unknown as Fetcher;
    expect(await runManagedIssueSelfTestIfDue({ ...env, SELF }, ctx))
      .toMatchObject({ ok: true, step: 'done', placement: 'remote-SIN' });
    expect(provider.keys.size).toBe(0);
  });

  it('creates and restricts the key from the United States', async () => {
    const env = createTestBrokerEnv();
    stubProvider();
    const sent: string[] = [];
    const US_EGRESS = {
      idFromName: (name: string) => name,
      get: (_id: string, options: { locationHint: string }) => ({
        fetch: (input: string, init: RequestInit) => {
          sent.push(`${options.locationHint} ${init.method} ${new URL(input).pathname}`);
          return fetch(input, init);
        },
      }),
    } as unknown as DurableObjectNamespace;
    expect(await runManagedIssueSelfTestIfDue({ ...env, US_EGRESS }, ctx)).toMatchObject({ ok: true });
    expect(sent).toEqual([
      'enam POST /api/v1/keys',
      'enam POST /api/v1/guardrails/test-managed-guardrail-id/assignments/keys',
    ]);
  });

  it('keeps its records for later cleanup when the key cannot be deleted', async () => {
    const env = createTestBrokerEnv();
    stubProvider({ deleteStatus: 500 });

    expect(await runManagedIssueSelfTestIfDue(env, ctx)).toMatchObject({ ok: false, step: 'cleanup', cleaned: false });
    expect(remainingRows(env)).toContain('managed_operation_attempts');
  });
});
