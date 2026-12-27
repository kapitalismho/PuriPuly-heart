import { createHmac } from 'node:crypto';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import app from '../src/index';
import { createTestBrokerEnv, type TestBrokerEnv } from './test-support/sqlite-d1';

const valid = { anonymous_id: 'telemetry_identifier_0123456789ABCDEF', active_date_utc: '2026-08-28' };

function post(env: TestBrokerEnv, body: string) {
  return app.request('http://broker.test/v1/telemetry/app-active-day', {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'cf-connecting-ip': '203.0.113.99' },
    body,
  }, env);
}

describe('app active-day ingest', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-08-28T12:34:56.000Z'));
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('stores one derived reference per UTC day and nothing about the sender', async () => {
    const env = createTestBrokerEnv();
    for (const active_date_utc of ['2026-08-28', '2026-08-28', '2026-08-27']) {
      const response = await post(env, JSON.stringify({ ...valid, active_date_utc }));
      expect(response.status).toBe(200);
      expect(await response.json()).toEqual({ ok: true });
    }
    const subject_ref = `ph-app-subject-v1_${createHmac('sha256', env.TELEMETRY_SUBJECT_HMAC_SECRET).update(valid.anonymous_id).digest('hex')}`;
    expect(env.__db.prepare('SELECT * FROM app_active_days ORDER BY active_date_utc').all()).toEqual([
      { subject_ref, active_date_utc: '2026-08-27' }, { subject_ref, active_date_utc: '2026-08-28' },
    ]);
    expect(env.__db.prepare('SELECT COUNT(*) AS count FROM broker_request_events').get()).toEqual({ count: 0 });
  });

  it.each([
    ['no identifier', JSON.stringify({ active_date_utc: '2026-08-28' })],
    ['a short identifier', JSON.stringify({ ...valid, anonymous_id: 'short' })],
    ['an impossible date', JSON.stringify({ ...valid, active_date_utc: '2026-02-30' })],
    ['a timestamp', JSON.stringify({ ...valid, active_date_utc: '2026-08-28T00:00:00Z' })],
    ['a future date', JSON.stringify({ ...valid, active_date_utc: '2026-08-29' })],
    ['an older date', JSON.stringify({ ...valid, active_date_utc: '2026-08-26' })],
    ['additional data', JSON.stringify({ ...valid, app_version: '2.5.1' })],
    ['malformed JSON', '{not json'],
  ])('rejects %s without storing it', async (_name, body) => {
    const env = createTestBrokerEnv();
    const response = await post(env, body);
    expect(response.status).toBe(400);
    expect(await response.json()).toMatchObject({ error: { code: 'invalid_request', class: 'terminal' } });
    expect(env.__db.prepare('SELECT COUNT(*) AS count FROM app_active_days').get()).toEqual({ count: 0 });
  });
});
