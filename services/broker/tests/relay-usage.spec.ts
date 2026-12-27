import { describe, expect, it } from 'vitest';

import { accountingDatabase } from '../../agent-relay/tests/fixtures';
import { getRelayDailyUsage } from '../src/relay-usage';

const reportDate = '2026-11-13';
const start = Date.UTC(2026, 10, 13);
const end = start + 86_400_000;
const aggregateRow = {
  classification_calls: 0, response_calls: 0, missing_usage_calls: 0, unknown_cost_calls: 0, chatbot_cost_usd: 0,
  requests: 0, unsettled_requests: 0, missing_usage_requests: 0, estimated_date_requests: 0, photo_cost_usd: 0,
};

function resultDatabase(result: unknown): D1Database {
  return { prepare: () => ({ bind: () => ({ all: async () => result }) }) } as unknown as D1Database;
}

describe('Relay daily usage', () => {
  it('sums the exact day across installations and separates settled, missing and uncertain photo usage', async () => {
    const { db, sqlite } = accountingDatabase();
    try {
      const chatbot = sqlite.prepare(`INSERT INTO usage_daily
        (installation_hash, utc_date, decisions_calls, responses_calls, missing_usage_count, cost_usd) VALUES (?, ?, ?, ?, ?, ?)`);
      chatbot.run('installation-a', reportDate, 2, 4, 1, 1.25);
      chatbot.run('installation-b', reportDate, 3, 5, 2, 0.5);
      for (const date of ['2026-11-12', '2026-11-14', '2026-11-13T00:00:00Z']) {
        chatbot.run('installation-a', date, 99, 99, 99, 99);
      }
      const photo = sqlite.prepare(`INSERT INTO photo_admissions
        (installation_hash, request_id, period_start, requested_at, owner, expires_at, settled, missing_usage, cost_usd)
        VALUES (?, ?, ?, ?, 'owner', ?, ?, ?, ?)`);
      photo.run('installation-a', 'measured', start - 18 * 3_600_000, start + 1, end, 1, 0, 0.25);
      photo.run('installation-b', 'missing', start - 18 * 3_600_000, start + 12 * 3_600_000, end, 1, 7, 0.5);
      photo.run('installation-b', 'unsettled', start, end - 1, end, 0, 1, 99);
      photo.run('installation-a', 'legacy-settled', start + 1, null, end, 1, 0, 0.125);
      photo.run('installation-b', 'legacy-unsettled', end - 1, null, end, 0, 7, 88);

      expect(await getRelayDailyUsage(db, reportDate)).toEqual({
        chatbot: { classification_calls: 5, response_calls: 9, missing_usage_calls: 3, unknown_cost_calls: 0, cost_usd: 1.75 },
        photo: { requests: 5, unsettled_requests: 2, missing_usage_requests: 1, estimated_date_requests: 2, cost_usd: 0.875 },
        total_cost_usd: 2.625,
      });
    } finally {
      sqlite.close();
    }
  });

  it('counts each photo request on one UTC day, by its period only when its time is unknown', async () => {
    const { db, sqlite } = accountingDatabase();
    try {
      const insert = sqlite.prepare(`INSERT INTO photo_admissions
        (installation_hash, request_id, period_start, requested_at, owner, expires_at, settled, missing_usage, cost_usd)
        VALUES ('installation', ?, ?, ?, 'owner', ?, 1, 0, 1)`);
      for (const [index, timestamp] of [start - 1, start, end - 1, end].entries()) {
        insert.run(`exact-${index}`, start - 18 * 3_600_000, timestamp, end);
        insert.run(`legacy-${index}`, timestamp, null, end);
      }
      for (const [date, requests] of [['2026-11-12', 2], [reportDate, 4], ['2026-11-14', 2], ['2026-11-15', 0]] as const) {
        expect((await getRelayDailyUsage(db, date)).photo).toEqual({
          requests, unsettled_requests: 0, missing_usage_requests: 0, estimated_date_requests: requests / 2, cost_usd: requests,
        });
      }
    } finally {
      sqlite.close();
    }
  });

  it.each([
    undefined,
    { success: false, results: [aggregateRow] },
    { success: true, results: [] },
    { success: true, results: [aggregateRow, aggregateRow] },
    ...[-1, NaN, 1.5, null, '1', Number.MAX_SAFE_INTEGER + 1].map((requests) => ({ success: true, results: [{ ...aggregateRow, requests }] })),
    ...[-1, Infinity, null, '1'].map((chatbot_cost_usd) => ({ success: true, results: [{ ...aggregateRow, chatbot_cost_usd }] })),
    { success: true, results: [{ ...aggregateRow, chatbot_cost_usd: Number.MAX_VALUE, photo_cost_usd: Number.MAX_VALUE }] },
  ])('fails instead of reporting zero for %j', async (result) => {
    await expect(getRelayDailyUsage(resultDatabase(result), reportDate)).rejects.toThrow('relay_usage_unavailable');
  });
});
