import { createHash } from 'node:crypto';

import { afterEach, describe, expect, it, vi } from 'vitest';

import { handleScheduled, runDailyReport } from '../src/scheduled';
import { recordAppActiveDay } from '../src/telemetry';
import { createTestBrokerEnv, type TestBrokerEnv } from './test-support/sqlite-d1';

interface WebhookBody {
  content: string;
  embeds: Array<{ title: string; description: string; fields: Array<{ name: string; value: string }> }>;
}

function webhook(...statuses: number[]) {
  const send = vi.fn(async (_url: string | URL, _init: RequestInit) => new Response(null, { status: statuses.shift() ?? 204 }));
  vi.stubGlobal('fetch', send);
  return {
    send,
    bodies: () => send.mock.calls.map(([, init]) => JSON.parse(String(init.body)) as WebhookBody),
  };
}

const packet = ({ content }: WebhookBody) => JSON.parse(content.slice('```json\n'.length, -'\n```'.length)) as {
  report_date_utc: string; window_start: string; window_end: string; summary: Record<string, unknown>;
};

const scheduled = (env: TestBrokerEnv, time: string) => handleScheduled({ scheduledTime: Date.parse(time) }, env, {});

const deliveries = (env: TestBrokerEnv) => env.__db.prepare(
  'SELECT report_date_utc, status, attempted_at FROM broker_daily_summary_deliveries ORDER BY report_date_utc',
).all();

function deliveredKey(env: TestBrokerEnv, source: 'discord' | 'qq', key: string, observedAt: string) {
  const installation = source === 'discord' ? `private-${key}-${observedAt}` : null;
  if (installation) {
    env.__db.prepare("INSERT INTO installations (installation_id, device_public_key, app_version) VALUES (?, ?, '1.2.3')")
      .run(installation, `key-${installation}`);
  }
  env.__db.prepare(`INSERT INTO broker_issue_success_events
    (issue_source, installation_id, subject_ref, managed_credential_ref, observed_at) VALUES (?, ?, ?, ?, ?)`)
    .run(source, installation, installation ?? `ph-qq-subject-v1_private-${key}`, `private-${key}`, observedAt);
}

function activeDay(env: TestBrokerEnv, person: string, activeDateUtc: string) {
  return recordAppActiveDay(env.BROKER_DB, {
    subjectRef: `ph-app-subject-v1_${createHash('sha256').update(person).digest('hex')}`, activeDateUtc,
  });
}

describe('daily report', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('counts each delivered key and active user of the completed UTC day without identifying anyone', async () => {
    const env = createTestBrokerEnv();
    const { bodies } = webhook();
    for (const [source, key, observedAt] of [
      ['discord', 'day-before', '2026-04-18T23:59:59.999Z'],
      ['discord', 'first', '2026-04-19T00:00:00.000Z'],
      ['discord', 'last', '2026-04-19T23:59:59.999Z'],
      ['qq', 'middle', '2026-04-19T12:00:00.000Z'],
      ['qq', 'middle', '2026-04-19T12:00:00.001Z'],
      ['qq', 'day-after', '2026-04-20T00:00:00.000Z'],
    ] as const) {
      deliveredKey(env, source, key, observedAt);
    }
    for (const [person, date] of [
      ['new', '2026-04-19'], ['new', '2026-04-19'],
      ['returning', '2026-04-01'], ['returning', '2026-04-19'],
      ['first-of-week', '2026-04-13'], ['last-week', '2026-04-12'], ['first-of-month', '2026-03-21'],
      ['too-early', '2026-03-20'], ['too-late', '2026-04-20'],
    ] as const) {
      await activeDay(env, person, date);
    }

    await runDailyReport(env, new Date('2026-04-20T00:05:00.000Z'));

    const [body] = bodies();
    expect(packet(body!)).toEqual({
      schema_version: 'puripuly_daily_summary.v2',
      report_date_utc: '2026-04-19',
      window_start: '2026-04-19T00:00:00.000Z',
      window_end: '2026-04-20T00:00:00.000Z',
      summary: {
        keys_delivered_total: 3, keys_delivered_discord: 2, keys_delivered_qq: 1,
        discord_issue: { started: 0, delivered: 0, slowest_ms: null, slowest_stage: null, slowest_stage_ms: null },
        app_dau: 2, app_wau: 3, app_mau: 5,
        model_usage: {
          chatbot: { classification_calls: 0, response_calls: 0, missing_usage_calls: 0, unknown_cost_calls: 0, cost_usd: 0 },
          photo: { requests: 0, unsettled_requests: 0, missing_usage_requests: 0, estimated_date_requests: 0, cost_usd: 0 },
          total_cost_usd: 0,
        },
      },
    });
    expect(body!.embeds[0]).toMatchObject({
      title: 'PuriPuly daily summary — 2026-04-19 UTC',
      fields: expect.arrayContaining([
        expect.objectContaining({ name: 'Managed key issuance', value: 'keys_delivered=3\ndiscord=2\nqq=1' }),
        expect.objectContaining({ name: 'App usage', value: 'dau=2\nwau=3\nmau=5' }),
      ]),
    });
    expect(JSON.stringify(body)).not.toMatch(/private|ph-app-subject|ph-qq-subject/u);
  });

  it('sends each completed day once, from 00:05 UTC', async () => {
    const env = createTestBrokerEnv();
    const { bodies } = webhook();
    await scheduled(env, '2026-04-20T00:04:00.000Z');
    expect(bodies()).toEqual([]);
    await scheduled(env, '2026-04-20T00:05:00.000Z');
    await scheduled(env, '2026-04-20T23:59:00.000Z');
    await scheduled(env, '2026-04-21T00:05:00.000Z');
    expect(bodies().map((body) => packet(body).report_date_utc)).toEqual(['2026-04-19', '2026-04-20']);
  });

  it('sends one report when two runs overlap', async () => {
    const env = createTestBrokerEnv();
    const { send } = webhook();
    const started = Promise.withResolvers<void>();
    const answer = Promise.withResolvers<Response>();
    send.mockImplementation(() => {
      started.resolve();
      return answer.promise;
    });
    const first = scheduled(env, '2026-04-20T00:05:00.000Z');
    await started.promise;
    await scheduled(env, '2026-04-20T00:06:00.000Z');
    answer.resolve(new Response(null, { status: 204 }));
    await first;
    expect(send).toHaveBeenCalledOnce();
    expect(deliveries(env)).toMatchObject([{ report_date_utc: '2026-04-19', status: 'delivered' }]);
  });

  it.each([
    { pending: ['2026-04-19'], delivered: [], next: '2026-04-19' },
    { pending: ['2026-04-19', '2026-04-18', '2026-04-21'], delivered: ['2026-04-17', '2026-04-22'], next: '2026-04-18' },
    { pending: ['2026-04-19', '2026-04-21'], delivered: ['2026-04-17', '2026-04-22'], next: '2026-04-18' },
  ])('continues with $next after interrupted runs', async ({ pending, delivered, next }) => {
    const env = createTestBrokerEnv();
    webhook();
    const insert = env.__db.prepare(`INSERT INTO broker_daily_summary_deliveries
      (report_date_utc, status, lease_token, lease_expires_at, attempted_at, delivered_at)
      VALUES (?, ?, '00000000-0000-0000-0000-000000000000', '2026-04-20T00:04:59.999Z', '2026-04-20T00:00:00.000Z', ?)`);
    for (const date of pending) insert.run(date, 'pending', null);
    for (const date of delivered) insert.run(date, 'delivered', '2026-04-20T00:00:00.000Z');

    const result = await runDailyReport(env, new Date('2026-04-20T00:05:00.000Z'));

    expect(result.payload?.report_date_utc).toBe(next);
    expect(deliveries(env)).toContainEqual({ report_date_utc: next, status: 'delivered', attempted_at: '2026-04-20T00:05:00.000Z' });
  });

  it('keeps a failed report and its records until it is sent, then catches up in order', async () => {
    const env = createTestBrokerEnv();
    const { bodies } = webhook(503, 503);
    env.__db.exec(`UPDATE broker_config SET value = json_set(value, '$.retention.issueSuccessDays', 1) WHERE key = 'abuse_controls'`);
    deliveredKey(env, 'discord', 'first', '2026-04-19T00:00:00.000Z');

    await expect(scheduled(env, '2026-04-20T23:59:00.000Z')).rejects.toThrow('discord webhook failed: 503');
    await expect(scheduled(env, '2026-04-23T01:00:00.000Z')).rejects.toThrow('discord webhook failed: 503');
    expect(deliveries(env)).toMatchObject([{ report_date_utc: '2026-04-19', status: 'pending' }]);

    for (const minute of ['01', '02', '03', '04', '05']) await scheduled(env, `2026-04-23T01:${minute}:00.000Z`);

    expect(bodies().map((body) => {
      const { report_date_utc, summary } = packet(body);
      return [report_date_utc, summary.keys_delivered_total];
    })).toEqual([
      ['2026-04-19', 1], ['2026-04-19', 1], ['2026-04-19', 1], ['2026-04-20', 0], ['2026-04-21', 0], ['2026-04-22', 0],
    ]);
  });
});
