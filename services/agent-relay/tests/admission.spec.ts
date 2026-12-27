import { readFileSync } from 'node:fs';
import { afterEach, describe, expect, it, vi } from 'vitest';

import relay from '../src/index';
import { maxClassifyBytes, maxRespondBytes } from '../src/requests';
import { checkAllowance } from '../src/usage';
import { accountingDatabase, authHeaders, decisionResult, installationHash, relayMigrations, responseEvents, testEnv, turnId, usageDatabase } from './fixtures';

const classify = { agent_protocol: 10, turn_id: turnId, input: [{ role: 'user', content: 'Synthetic request' }] };
const respond = { agent_protocol: 10, turn_id: turnId, input: [
  { type: 'configuration_update', reasoning: { effort: 'high' } }, ...classify.input,
], route: 'work', effort: 'high', allow_tools: true };
const returned = { object: 'response', status: 'completed', output: [], answers: [], usage: { input_tokens: 10, output_tokens: 2 } };
const start = new Date('2026-11-01T12:00:00Z');

function request(classification = false, body: unknown = classification ? classify : respond): Request {
  return new Request(`https://relay.example/v1/${classification ? 'classify' : 'respond'}`, {
    method: 'POST', headers: authHeaders(), body: JSON.stringify(body),
  });
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe('durable model request admission', () => {
  it('migrates pre-existing prompt turns conservatively without resetting their IDs or daily allowance', async () => {
    const { sqlite, db } = accountingDatabase(relayMigrations.slice(0, 3));
    try {
      const seed = sqlite.prepare('INSERT INTO prompt_turns (installation_hash, turn_id, utc_date) VALUES (?, ?, ?)');
      for (let index = 0; index < 29; index++) seed.run(installationHash, index.toString(16).padStart(32, '0'), '2026-11-01');
      for (const migration of relayMigrations.slice(3)) {
        sqlite.exec(readFileSync(new URL(`../migrations/${migration}`, import.meta.url), 'utf8'));
      }
      const legacyId = '0'.repeat(32);
      for (const classification of [false, true]) {
        expect(await checkAllowance({ AGENT_USAGE_DB: db }, installationHash, legacyId, classification, start))
          .toEqual({ error: 'service_turn_exhausted' });
      }
      expect(await checkAllowance({ AGENT_USAGE_DB: db }, installationHash, turnId, false, start)).toHaveProperty('accounting');
      expect(await checkAllowance({ AGENT_USAGE_DB: db }, installationHash, 'f'.repeat(32), false, start))
        .toEqual({ error: 'service_allowance_exhausted' });
      expect(sqlite.prepare('SELECT utc_date, model_admissions, classifier_admitted, expires_at FROM prompt_turns WHERE turn_id = ?')
        .get(legacyId)).toEqual({ utc_date: '2026-11-01', model_admissions: 15, classifier_admitted: 1, expires_at: 0 });
      expect(sqlite.prepare('SELECT COUNT(*) AS count FROM prompt_turns').get()).toEqual({ count: 30 });
    } finally {
      sqlite.close();
    }
  });
});

describe('actual JSON request byte boundaries', () => {
  it.each([[true, maxClassifyBytes], [false, maxRespondBytes]] as const)(
    'bounds classify=%s before parsing or admission, including fragmented UTF-8 and dishonest lengths', async (classification, maximum) => {
      const upstream = vi.spyOn(globalThis, 'fetch').mockImplementation(async () =>
        classification ? Response.json(decisionResult()) : responseEvents(returned));
      const database = usageDatabase();
      const env = { ...testEnv(), AGENT_USAGE_DB: database.db };
      const base = classification ? { ...classify, input: [{ role: 'user', content: '가' }] }
        : { ...respond, input: [respond.input[0], { role: 'user', content: '가' }] };
      const overhead = new TextEncoder().encode(JSON.stringify(base)).byteLength;
      const content = `가${'x'.repeat(maximum - overhead)}`;
      const payload = classification ? { ...base, input: [{ role: 'user', content }] }
        : { ...base, input: [respond.input[0], { role: 'user', content }] };
      const bytes = new TextEncoder().encode(JSON.stringify(payload));
      expect(bytes.byteLength).toBe(maximum);
      const url = `https://relay.example/v1/${classification ? 'classify' : 'respond'}`;
      const inclusive = new ReadableStream<Uint8Array>({ start(controller) {
        const split = bytes.indexOf(0xea) + 1;
        controller.enqueue(bytes.subarray(0, split));
        for (let offset = split; offset < bytes.length; offset += 997) controller.enqueue(bytes.subarray(offset, offset + 997));
        controller.close();
      } });
      const accepted = await relay.fetch(new Request(url, { method: 'POST', headers: authHeaders(), body: inclusive,
        duplex: 'half' } as RequestInit), env);
      expect(accepted.status).toBe(200);
      await accepted.arrayBuffer();
      for (const declared of [undefined, '1']) {
        const cancel = vi.fn();
        const oversized = new ReadableStream<Uint8Array>({ start(controller) {
          controller.enqueue(bytes);
          controller.enqueue(new Uint8Array([32]));
        }, cancel });
        const response = await relay.fetch(new Request(url, { method: 'POST', headers: {
          ...authHeaders(), ...(declared === undefined ? {} : { 'content-length': declared }),
        }, body: oversized, duplex: 'half' } as RequestInit), env);
        expect(response.status).toBe(413);
        expect(await response.json()).toMatchObject({ error: { code: 'request_too_large' } });
        expect(cancel).toHaveBeenCalledTimes(1);
      }
      const early = new Request(url, { method: 'POST', headers: { ...authHeaders(), 'content-length': String(maximum + 1) }, body: '{' });
      expect((await relay.fetch(early, env)).status).toBe(413);
      expect(early.bodyUsed).toBe(false);
      expect(database.admission).toHaveBeenCalledTimes(1);
      expect(upstream).toHaveBeenCalledTimes(1);
    });
});

describe('absolute provider lifetime', () => {
  it('cancels a classifier JSON reader by its interactive deadline and settles once', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(start);
    const cancel = vi.fn();
    const body = new ReadableStream<Uint8Array>({ start(controller) {
      controller.enqueue(new TextEncoder().encode('{"answers":'));
    }, cancel });
    const reading = Promise.withResolvers<void>();
    const upstream = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      reading.resolve();
      return new Response(body, { headers: { 'content-type': 'application/json' } });
    });
    const { sqlite, db } = accountingDatabase();
    try {
      const pending = relay.fetch(request(true), { ...testEnv(), AGENT_MUSE_MODE: 'benchmark-only', AGENT_USAGE_DB: db });
      await reading.promise;
      await vi.advanceTimersByTimeAsync(1000);
      const response = await pending;
      expect(response.status).toBe(502);
      expect(cancel).toHaveBeenCalledTimes(1);
      expect((upstream.mock.calls[0][1]?.signal as AbortSignal).aborted).toBe(true);
      expect(sqlite.prepare('SELECT * FROM request_slots').all()).toEqual([]);
      expect(sqlite.prepare('SELECT decisions_calls, missing_usage_count FROM usage_daily').get())
        .toEqual({ decisions_calls: 1, missing_usage_count: 1 });
    } finally {
      sqlite.close();
    }
  });
});
