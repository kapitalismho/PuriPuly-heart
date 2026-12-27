import { describe, expect, it, vi } from 'vitest';

import { releaseFailedDiscordReservations } from '../src/managed-operation';
import { runDailyReport } from '../src/scheduled';
import { createTestBrokerEnv, insertEntitlement } from './test-support/sqlite-d1';

const RESERVED_AT = '2026-04-29T06:00:00.000Z';
const NOW = new Date('2026-04-30T06:00:00.000Z');
const SUBJECT = 'ph-discord-user-v1_failed';

function seedFailedReservation() {
  const env = createTestBrokerEnv();
  env.__db.prepare(
    `INSERT INTO installations (installation_id, device_public_key, hardware_hash, hardware_hash_salt_version, app_version, created_at, last_seen_at)
     VALUES ('install-failed', 'device-failed', 'hardware-failed', 7, '2.14.0', ?, ?)`,
  ).run(RESERVED_AT, RESERVED_AT);
  env.__db.prepare(
    `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
     VALUES (?, 'install-failed', 'issuing', ?, ?)`,
  ).run(SUBJECT, RESERVED_AT, RESERVED_AT);
  insertEntitlement(env, {
    installation_id: 'install-failed',
    status: 'pending_release',
    budget_usd: 0.07,
    discord_user_ref: SUBJECT,
    discord_issue_status: 'issuing',
    discord_issue_reserved_at: RESERVED_AT,
  });
  env.__db.prepare(
    `INSERT INTO managed_operations (operation_id, issue_source, subject_ref, installation_id, device_public_key, state, attempt_count,
       current_attempt_index, resume_token_hash, auth_expires_at, failure_reason, client_action, created_at, updated_at, cleanup_attempts)
     VALUES ('ph-mop-v1_failed', 'discord', ?, 'install-failed', 'device-failed', 'FAILED', 1, 1, 'ph-mop-resume-v1_' || printf('%064d', 0), ?, 'authorization_expired',
       'action_required', ?, ?, 0)`,
  ).run(SUBJECT, '2026-04-29T07:00:00.000Z', RESERVED_AT, RESERVED_AT);
  env.__db.prepare(
    `INSERT INTO managed_operation_attempts (operation_id, attempt_index, provider_key_name, managed_credential_ref, outcome,
       created_at, updated_at, create_in_flight, legacy_cleanup_state)
     VALUES ('ph-mop-v1_failed', 1, 'failed:a1', NULL, 'cleaned', ?, ?, 0, 'resolved')`,
  ).run(RESERVED_AT, RESERVED_AT);
  return env;
}

describe('failed Discord reservations', () => {
  it('waits for a sign-in that is reserving right now and frees an unused account a day later', async () => {
    const env = seedFailedReservation();
    env.__db.exec('DELETE FROM openrouter_entitlements');
    env.__db.prepare('UPDATE discord_identities SET updated_at = ?').run(new Date(NOW.getTime() - 60_000).toISOString());
    const remaining = () => env.__db.prepare('SELECT COUNT(*) AS n FROM discord_identities').get()?.n;
    await releaseFailedDiscordReservations(env.BROKER_DB, NOW);
    expect(remaining()).toBe(1);
    await releaseFailedDiscordReservations(env.BROKER_DB, new Date(NOW.getTime() + 24 * 60 * 60_000));
    expect(remaining()).toBe(0);
  });

  it('keeps the account of a sign-in that can still be resumed', async () => {
    const env = seedFailedReservation();
    env.__db.prepare(
      `INSERT INTO managed_operations (operation_id, issue_source, subject_ref, installation_id, state, resume_token_hash, auth_expires_at, client_action)
       VALUES ('ph-mop-v1_resumable', 'discord', ?, 'install-failed', 'RETRY_READY', 'ph-mop-resume-v1_' || printf('%064d', 1), ?, 'retry_authorized')`,
    ).run(SUBJECT, NOW.toISOString());
    const reserved = () => env.__db.prepare('SELECT reserved_at FROM managed_entitlements').get()?.reserved_at;

    await releaseFailedDiscordReservations(env.BROKER_DB, NOW);
    expect(reserved()).toBe(RESERVED_AT);

    env.__db.exec("DELETE FROM managed_operations WHERE state = 'RETRY_READY'");
    await releaseFailedDiscordReservations(env.BROKER_DB, NOW);
    expect(reserved()).toBeUndefined();
  });

  it('reports sign-ins that started without a delivered key and the slowest stage', async () => {
    const env = seedFailedReservation();
    env.__db.prepare(
      `INSERT INTO broker_abuse_runtime_audit (event_kind, reason, payload_json, created_at) VALUES ('managed_issue_timing', 'discord_issue', ?, ?)`,
    ).run(JSON.stringify({ total_ms: 9100, stages: { reserve: 300, create_key: 6200 } }), RESERVED_AT);
    vi.stubGlobal('fetch', async () => new Response(null, { status: 204 }));
    try {
      const sent = await runDailyReport(env, new Date('2026-04-30T00:05:00.000Z'));
      expect(sent.payload?.summary.discord_issue).toEqual({
        started: 1, delivered: 0, slowest_ms: 9100, slowest_stage: 'create_key', slowest_stage_ms: 6200,
      });
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
