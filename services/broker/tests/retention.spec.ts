import { describe, expect, it } from 'vitest';

import { applyAbuseMonitoringRetention } from '../src/abuse-monitoring';
import { deleteExpiredChallengePreflightInstallations } from '../src/preflight-retention';
import { handleScheduled } from '../src/scheduled';
import { insertVelocityCapHook, updateAbuseControls } from './test-support/abuse-controls';
import { createTestBrokerEnv, insertEntitlement, seedRequestEvent, type TestBrokerEnv } from './test-support/sqlite-d1';

const now = new Date('2026-04-20T01:00:00.000Z');
const daysAgo = (days: number, ms = 0) => new Date(now.getTime() - days * 86_400_000 + ms).toISOString();
const endpoint = 'POST /v1/auth/discord/start';

function seedRecords(env: TestBrokerEnv, issuedAt: string, auditedAt: string, activeDate: string) {
  env.__db.prepare(`INSERT INTO broker_issue_success_events (issue_source, subject_ref, managed_credential_ref, observed_at)
    VALUES ('qq', 'ph-qq-subject-v1_person', ?, ?)`).run(issuedAt, issuedAt);
  env.__db.prepare(`INSERT INTO broker_abuse_runtime_audit (event_kind, payload_json, created_at) VALUES ('observation', '{}', ?)`)
    .run(auditedAt);
  env.__db.prepare('INSERT INTO app_active_days (subject_ref, active_date_utc) VALUES (?, ?)')
    .run(`ph-app-subject-v1_${'a'.repeat(64)}`, activeDate);
}

function remaining(env: TestBrokerEnv) {
  return Object.fromEntries([
    ['broker_issue_success_events', 'observed_at'], ['broker_abuse_runtime_audit', 'created_at'], ['app_active_days', 'active_date_utc'],
  ].map(([table, column]) => [table, env.__db.prepare(`SELECT ${column} AS at FROM ${table} ORDER BY at`).all().map(({ at }) => at)]));
}

describe('retention', () => {
  it('deletes records after their configured days, on the hour', async () => {
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => {
      controls.dailyReport.enabled = false;
      controls.retention.issueSuccessDays = 3;
      controls.retention.runtimeAuditDays = 10;
    });
    seedRecords(env, daysAgo(3, -1), daysAgo(10, -1), '2026-03-15');
    seedRecords(env, daysAgo(3), daysAgo(10), '2026-03-16');
    await seedRequestEvent(env, { endpoint, installationId: 'installation', observedAt: daysAgo(30) });
    const stored = remaining(env);

    await handleScheduled({ scheduledTime: now.getTime() - 60_000 }, env, {});
    expect(remaining(env)).toEqual(stored);
    await handleScheduled({ scheduledTime: now.getTime() }, env, {});

    expect(remaining(env)).toEqual({
      broker_issue_success_events: [daysAgo(3)], broker_abuse_runtime_audit: [daysAgo(10)], app_active_days: ['2026-03-16'],
    });
    expect(env.__db.prepare('SELECT COUNT(*) AS count FROM broker_request_events').get()).toEqual({ count: 0 });
  });

  it.each(['a velocity cap', 'pending Discord sign-ins', 'a request limit'])('keeps requests for as long as %s counts them', async (longest) => {
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => {
      controls.retention.requestEventSafetyMarginDays = 1;
      if (longest === 'pending Discord sign-ins') controls.pendingDiscordOAuthSessions.windowMinutes = 4320;
      if (longest === 'a request limit') controls.discordAuthStartInstallation.windowMinutes = 4320;
    });
    if (longest === 'a velocity cap') {
      insertVelocityCapHook(env, {
        subject_type: 'installation_id', subject_value: 'installation', max_requests: 2, window_minutes: 4320,
        outcome_code: 'rate_limited', outcome_class: 'retryable',
      });
    }
    for (const observedAt of [daysAgo(4, -1), daysAgo(4)]) {
      await seedRequestEvent(env, { endpoint, installationId: 'installation', observedAt });
    }

    await applyAbuseMonitoringRetention(env.BROKER_DB, now);

    expect(env.__db.prepare('SELECT observed_at FROM broker_request_events').all()).toEqual([{ observed_at: daysAgo(4) }]);
  });

  it('removes only installations that never got further than a challenge for a day', async () => {
    const env = createTestBrokerEnv();
    const insert = env.__db.prepare(`INSERT INTO installations (installation_id, device_public_key, app_version, challenge,
      challenge_expires_at, challenge_salt_version, last_seen_at, hardware_hash, hardware_hash_salt_version, puri_bound_at)
      VALUES (?, ?, '1.2.3', 'challenge', ?, 7, ?, ?, ?, ?)`);
    const old = daysAgo(1, -1);
    insert.run('abandoned', 'key-abandoned', old, old, null, null, null);
    insert.run('seen-recently', 'key-recent', old, daysAgo(1), null, null, null);
    insert.run('verified', 'key-verified', old, old, 'hardware', 7, null);
    insert.run('puri', 'key-puri', old, old, null, null, old);
    insert.run('entitled', 'key-entitled', old, old, null, null, null);
    insertEntitlement(env, { subject_ref: 'person', installation_id: 'entitled', status: 'active' });
    const names = () => env.__db.prepare('SELECT installation_id AS id FROM installations ORDER BY id').all().map(({ id }) => id);

    await deleteExpiredChallengePreflightInstallations(env.BROKER_DB, { installationId: 'puri', devicePublicKey: 'key-puri', now });
    expect(names()).toHaveLength(5);
    await deleteExpiredChallengePreflightInstallations(env.BROKER_DB, { installationId: 'new', devicePublicKey: 'key-abandoned', now });
    expect(names()).toEqual(['entitled', 'puri', 'seen-recently', 'verified']);
    await deleteExpiredChallengePreflightInstallations(env.BROKER_DB, { now });
    expect(names()).toEqual(['entitled', 'puri', 'seen-recently', 'verified']);
  });
});
