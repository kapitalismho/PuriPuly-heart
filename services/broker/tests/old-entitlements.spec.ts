import type { DatabaseSync } from 'node:sqlite';
import { describe, expect, it } from 'vitest';

import { adoptOldEntitlements } from '../src/old-entitlements';
import { createTestBrokerEnv, type TestBrokerEnv } from './test-support/sqlite-d1';

const INSTALLATIONS = ['install-a', 'install-b', 'install-c'];
const PEOPLE = ['ph-discord-user-v1_1', 'ph-discord-user-v1_2', 'ph-discord-user-v1_3'];
const QQ = ['ph-qq-subject-v1_1', 'ph-qq-subject-v1_2'];
const DISCORD_STATES = [
  ['pending_release', 'issuing', 'issuing'],
  ['pending_release', 'delivery_pending', 'issuing'],
  ['pending_release', 'cleanup_required', 'cleanup_required'],
  ['active', 'active', 'active'],
  ['revoked', 'active', 'active'],
  ['revoked', 'delivery_pending', 'issuing'],
];
const QQ_STATES = ['issuing', 'delivery_pending', 'active', 'cleanup_required', 'revoked'];
const COPIES = [
  ['openrouter_entitlements', 'openrouter_entitlement_copies'],
  ['discord_identities', 'discord_identity_copies'],
  ['qq_managed_entitlements', 'qq_managed_entitlement_copies'],
];

interface Choices {
  next(limit: number): number;
  pick<T>(values: readonly T[]): T;
}

function random(seed: number): Choices {
  let state = seed;
  const next = (limit: number) => {
    state = (Math.imul(state, 1103515245) + 12345) >>> 0;
    return (state >>> 8) % limit;
  };
  return { next, pick: <T>(values: readonly T[]) => values[next(values.length)] as T };
}

function addInstallations(db: DatabaseSync): void {
  for (const id of INSTALLATIONS) {
    db.prepare(
      `INSERT INTO installations (installation_id, device_public_key, hardware_hash, hardware_hash_salt_version, app_version)
       VALUES (?, ?, ?, 1, '2.14.0')`,
    ).run(id, `key-${id}`, `hardware-${id}`);
  }
}

function writeAsOldWorker(db: DatabaseSync, { next, pick }: Choices, step: number): void {
  const at = new Date(Date.UTC(2026, 11, 1) + step * 60_000).toISOString();
  const installation = pick(INSTALLATIONS);
  const person = pick(PEOPLE);
  const qq = pick(QQ);
  const action = next(8);
  if (action === 0) {
    db.prepare('DELETE FROM openrouter_entitlements WHERE installation_id = ?').run(installation);
  } else if (action === 1) {
    db.prepare(
      `DELETE FROM discord_identities WHERE discord_user_ref = ?
         AND NOT EXISTS (SELECT 1 FROM openrouter_entitlements e WHERE e.discord_user_ref = discord_identities.discord_user_ref)`,
    ).run(person);
  } else if (action === 2) {
    db.prepare('DELETE FROM qq_managed_entitlements WHERE qq_subject_ref = ?').run(qq);
  } else if (action === 3) {
    const token = next(2) === 0 ? null : `token-${step}`;
    db.prepare(
      `INSERT INTO openrouter_entitlements
         (installation_id, status, budget_usd, release_session_ref, release_token_hash, release_token_expires_at)
       VALUES (?, ?, 0.07, ?, ?, ?)
       ON CONFLICT(installation_id) DO UPDATE SET status = excluded.status, release_session_ref = excluded.release_session_ref,
         release_token_hash = excluded.release_token_hash, release_token_expires_at = excluded.release_token_expires_at
       WHERE discord_user_ref IS NULL`,
    ).run(installation, pick(['pending_release', 'active', 'revoked']), token, token, token);
  } else if (action === 4) {
    const status = pick(QQ_STATES);
    const settled = status === 'active' || status === 'delivery_pending';
    db.prepare(
      `INSERT INTO qq_managed_entitlements
         (qq_subject_ref, status, issue_ref, managed_credential_ref, budget_usd, reserved_at, issued_at, expires_at,
          delivered_at, created_at, updated_at)
       VALUES (?, ?, ?, ?, 0.07, ?, ?, ?, ?, ?, ?)
       ON CONFLICT(qq_subject_ref) DO UPDATE SET status = excluded.status, issue_ref = excluded.issue_ref,
         managed_credential_ref = excluded.managed_credential_ref, reserved_at = excluded.reserved_at,
         issued_at = excluded.issued_at, expires_at = excluded.expires_at, delivered_at = excluded.delivered_at,
         updated_at = excluded.updated_at`,
    ).run(qq, status, `issue-${step}`, status === 'issuing' ? null : `qq-key-${step}`, at,
      settled ? at : null, settled ? at : null, status === 'active' ? at : null, at, at);
  } else if (action === 5) {
    db.prepare(
      `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
       VALUES (?, ?, 'issuing', ?, ?) ON CONFLICT DO NOTHING`,
    ).run(person, installation, at, at);
  } else {
    const [status, issue, identity] = pick(DISCORD_STATES) as [string, string, string];
    const settled = issue === 'active' || issue === 'delivery_pending';
    db.prepare(
      `INSERT INTO openrouter_entitlements
         (installation_id, status, budget_usd, managed_credential_ref, issued_at, expires_at, discord_user_ref,
          discord_issue_status, discord_issue_reserved_at, discord_issue_delivered_at, discord_issue_session_hash,
          verified_hardware_hash, verified_hardware_hash_salt_version)
       SELECT i.entitlement_installation_id, ?, 0.07, ?, ?, ?, i.discord_user_ref, ?, ?, ?, ?, 'verified', 1
         FROM discord_identities i
        WHERE i.discord_user_ref = ? AND i.entitlement_installation_id IS NOT NULL
          AND NOT EXISTS (
            SELECT 1 FROM openrouter_entitlements e
             WHERE e.installation_id = i.entitlement_installation_id AND e.discord_user_ref <> i.discord_user_ref
          )
       ON CONFLICT(installation_id) DO UPDATE SET status = excluded.status,
         managed_credential_ref = excluded.managed_credential_ref, issued_at = excluded.issued_at,
         expires_at = excluded.expires_at, discord_user_ref = excluded.discord_user_ref,
         discord_issue_status = excluded.discord_issue_status,
         discord_issue_reserved_at = excluded.discord_issue_reserved_at,
         discord_issue_delivered_at = excluded.discord_issue_delivered_at,
         discord_issue_session_hash = excluded.discord_issue_session_hash,
         release_session_ref = NULL, release_token_hash = NULL, release_token_expires_at = NULL`,
    ).run(status, settled ? `key-${step}` : null, settled ? at : null, settled ? at : null, issue, at,
      issue === 'active' ? at : null, `session-${step}`, person);
    db.prepare(
      `UPDATE discord_identities SET status = ?, updated_at = ? WHERE discord_user_ref = ?
         AND EXISTS (SELECT 1 FROM openrouter_entitlements e WHERE e.discord_user_ref = discord_identities.discord_user_ref)`,
    ).run(identity, at, person);
  }
}

function writeAsNewWorker(db: DatabaseSync, { next, pick }: Choices, step: number): void {
  const target = db.prepare('SELECT entitlement_id AS id, source FROM managed_entitlements').all() as Array<{ id: number; source: string }>;
  if (target.length === 0) return;
  const { id, source } = pick(target);
  if (next(4) === 0) {
    db.prepare('DELETE FROM managed_entitlements WHERE entitlement_id = ?').run(id);
  } else {
    db.prepare(
      `UPDATE managed_entitlements SET revoked = max(revoked, ?), response_claim_id = ?, updated_at = ?
        WHERE entitlement_id = ?`,
    ).run(source === 'qq' ? 0 : next(2), source === 'qq' ? null : `claim-${step}`,
      `2026-12-02T00:00:${String(step % 60).padStart(2, '0')}.000Z`, id);
  }
}

function differences(db: DatabaseSync): unknown[] {
  return [
    ...db.prepare('SELECT * FROM changed_old_entitlements').all(),
    ...db.prepare('SELECT * FROM deleted_old_entitlements').all(),
    ...COPIES.flatMap(([table, view]) => [
      ...db.prepare(`SELECT '${table}' AS old, copied FROM ${table} EXCEPT SELECT '${table}', copied FROM ${view}`).all(),
      ...db.prepare(`SELECT '${view}' AS new, copied FROM ${view} EXCEPT SELECT '${view}', copied FROM ${table}`).all(),
    ]),
  ];
}

async function adopt(env: TestBrokerEnv): Promise<void> {
  await env.BROKER_DB.batch(adoptOldEntitlements(env.BROKER_DB));
}

describe('Handover between the old entitlement tables and the new one', () => {
  it('keeps both sides equal whichever Worker writes', async () => {
    for (let seed = 1; seed <= 10; seed += 1) {
      const env = createTestBrokerEnv();
      const choices = random(seed);
      addInstallations(env.__db);
      for (let step = 0; step < 60; step += 1) {
        for (let writes = choices.next(4); writes >= 0; writes -= 1) {
          writeAsOldWorker(env.__db, choices, step * 10 + writes);
        }
        await adopt(env);
        expect(differences(env.__db), `seed ${seed} step ${step} after the old Worker`).toEqual([]);
        writeAsNewWorker(env.__db, choices, step);
        expect(differences(env.__db), `seed ${seed} step ${step} after the new Worker`).toEqual([]);
      }
      env.__db.close();
    }
  });
});
