import { DatabaseSync } from 'node:sqlite';

import { describe, expect, it } from 'vitest';

import { validatePublicInput } from '../src/public-input';
import { applyBrokerMigrations, createMigratedBrokerDatabase } from './test-support/migrations';

describe('broker database', () => {
  it.each([
    ['installation_id', 'installation', true],
    ['installation_id', '😀'.repeat(128), true],
    ['installation_id', '😀'.repeat(129), false],
    ['installation_id', '', false],
    ['installation_id', ' \u00A0 ', false],
    ['installation_id', 'line\nbreak', false],
    ['installation_id', 'control\u0080character', false],
    ['app_version', 'v'.repeat(64), true],
    ['app_version', 'v'.repeat(65), false],
    ['app_version', '   ', false],
    ['app_version', '2.0.0\tbeta', false],
    ['hardware_hash', 'h'.repeat(128), true],
    ['hardware_hash', 'h'.repeat(129), false],
    ['hardware_hash', ' \u00A0 ', false],
    ['hardware_hash', 'line\u2028separator', false],
  ] as const)('stores %s %j only when requests may send it', (field, value, accepted) => {
    const db = createMigratedBrokerDatabase();
    const row = { installation_id: 'installation', app_version: '1.0.0', hardware_hash: 'hardware', [field]: value };
    const insert = () => db.prepare(`INSERT INTO installations
      (installation_id, device_public_key, app_version, hardware_hash, hardware_hash_salt_version) VALUES (?, 'key', ?, ?, 1)`)
      .run(row.installation_id, row.app_version, row.hardware_hash);

    expect(validatePublicInput(field, value) === null).toBe(accepted);
    if (accepted) expect(insert).not.toThrow();
    else expect(insert).toThrow(/constraint/iu);
  });

  it('refuses two owners for one key, two funded entitlements for one installation and half a release token', () => {
    const db = createMigratedBrokerDatabase();
    db.exec(`INSERT INTO installations (installation_id, device_public_key, app_version) VALUES ('installation', 'key', '1.0.0')`);
    const insert = (values: Record<string, string | number>) => {
      const row = { source: 'discord', subject_ref: 'subject', status: 'active', created_at: 'now', updated_at: 'now', ...values };
      db.prepare(`INSERT INTO managed_entitlements (${Object.keys(row)}) VALUES (${Object.keys(row).map(() => '?')})`)
        .run(...Object.values(row));
    };
    insert({ installation_id: 'installation', budget_usd: 1, managed_credential_ref: 'credential' });
    const refused: Array<Record<string, string | number>> = [
      {},
      { subject_ref: 'other', managed_credential_ref: 'credential' },
      { source: 'trial', subject_ref: 'other', installation_id: 'installation', budget_usd: 1 },
      { subject_ref: 'other', release_token_hash: 'hash' },
      { source: 'qq', subject_ref: 'other', issue_ref: 'issue' },
    ];
    for (const values of refused) {
      expect(() => insert(values), JSON.stringify(values)).toThrow(/constraint/iu);
    }
  });

  it('drops the old entitlement store and the locked-account records with 0037 and keeps every entitlement', () => {
    const db = new DatabaseSync(':memory:');
    const previous = '0036_locked_accounts.sql';
    applyBrokerMigrations(db, { through: previous });
    db.exec(`
      INSERT INTO installations (installation_id, device_public_key, app_version) VALUES ('installation', 'key', '1.0.0');
      INSERT INTO managed_entitlements (source, subject_ref, installation_id, status, issue_ref, budget_usd, reserved_at, created_at, updated_at) VALUES
        ('trial', 'installation', NULL, 'active', NULL, NULL, NULL, 'now', 'now'),
        ('discord', 'person', 'installation', 'issuing', NULL, 0.07, 'now', 'now', 'now'),
        ('qq', 'ph-qq-subject-v1_person', NULL, 'issuing', 'issue', 0.07, 'now', 'now', 'now');
      INSERT INTO locked_account_runs (kind, requested_at) VALUES ('inspect', 'now');
      INSERT INTO locked_accounts (subject_ref, tracked, verdict, fingerprint) VALUES ('person', 0, 'no_key', '[]');
    `);
    const kept = () => db.prepare('SELECT * FROM managed_entitlements').all();
    const before = kept();

    applyBrokerMigrations(db, { after: previous });

    expect(kept()).toEqual(before);
    expect(db.prepare(`SELECT name FROM sqlite_schema WHERE sql LIKE '%openrouter\\_entitlement%' ESCAPE '\\'
      OR sql LIKE '%discord\\_identit%' ESCAPE '\\' OR sql LIKE '%qq\\_managed\\_%' ESCAPE '\\'
      OR sql LIKE '%locked\\_account%' ESCAPE '\\'`).all()).toEqual([]);
    db.exec("UPDATE managed_entitlements SET updated_at = 'later'; DELETE FROM managed_entitlements; DELETE FROM installations;");
  });

  describe('entitlements of a key that cleanup owns', () => {
    const RESERVED = "'issuing', NULL";
    const [WAITING, ACTIVE, STUCK] = ['delivery_pending', 'active', 'cleanup_required'].map((status) => `'${status}', 'credential'`);
    const seed = (attempt: string, entitlement: string) => {
      const db = createMigratedBrokerDatabase();
      db.exec(`
        INSERT INTO managed_operations (operation_id, issue_source, subject_ref, installation_id, state, attempt_count,
          current_attempt_index, resume_token_hash, auth_expires_at, client_action) VALUES ('ph-mop-v1_operation', 'discord', 'person', 'installation',
          'DELIVERY_PENDING', 1, 1, 'ph-mop-resume-v1_${'0'.repeat(64)}', '2026-12-01T01:00:00.000Z', 'wait');
        INSERT INTO managed_operation_attempts (operation_id, attempt_index, provider_key_name, managed_credential_ref, outcome)
          VALUES ('ph-mop-v1_operation', 1, 'name', 'credential', 'created');
        ${attempt};
        INSERT INTO managed_entitlements (source, subject_ref, status, managed_credential_ref, budget_usd, created_at, updated_at)
          VALUES ('discord', 'person', ${entitlement}, 0.07, 'now', 'now');
      `);
      return (change: string) => db.exec(`UPDATE managed_entitlements SET ${change}`);
    };
    const attach = "status = 'delivery_pending', managed_credential_ref = 'credential'";
    const activate = "status = 'active'";

    it.each([
      ['a cleanup runs', "UPDATE managed_operation_attempts SET cleanup_token = 'token'"],
      ['the key is cleaned', "UPDATE managed_operation_attempts SET outcome = 'cleaned'"],
      ['another attempt is current', 'UPDATE managed_operations SET attempt_count = 2, current_attempt_index = 2'],
      ['the operation may be retried', "UPDATE managed_operations SET state = 'RETRY_READY'"],
    ])('cannot take or activate it once %s, but can be freed', (_name, attempt) => {
      const refusal = 'managed delivery cleanup owns attempt';
      expect(() => seed(attempt, RESERVED)(attach)).toThrow(refusal);
      expect(() => seed(attempt, WAITING)(activate)).toThrow(refusal);
      expect(() => seed(attempt, STUCK)(activate)).toThrow(refusal);
      expect(() => seed(attempt, WAITING)("status = 'cleanup_required'")).not.toThrow();
      expect(() => seed(attempt, WAITING)("status = 'issuing', managed_credential_ref = NULL")).not.toThrow();
      expect(() => seed(attempt, ACTIVE)('revoked = 1')).not.toThrow();
    });

    it.each([
      ['its own attempt holds it', 'SELECT 1'],
      ['no operation knows it', 'DELETE FROM managed_operation_attempts'],
    ])('can take and activate it while %s', (_name, attempt) => {
      expect(() => seed(attempt, RESERVED)(attach)).not.toThrow();
      expect(() => seed(attempt, WAITING)(activate)).not.toThrow();
    });
  });

  it('drops the translation telemetry with 0025 and keeps app usage and report deliveries', () => {
    const db = new DatabaseSync(':memory:');
    const previous = '0024_allow_unattributed_request_events.sql';
    applyBrokerMigrations(db, { through: previous });
    db.exec(`
      INSERT INTO telemetry_active_days (subject_ref, active_date_utc, first_received_at, last_received_at)
        VALUES ('ph-telemetry-subject-v1_${'a'.repeat(64)}', '2026-08-25', '2026-08-25T01:00:00.000Z', '2026-08-25T01:00:00.000Z');
      INSERT INTO app_active_days (subject_ref, active_date_utc)
        VALUES ('ph-app-subject-v1_${'1'.repeat(64)}', '2026-08-25'), ('ph-app-subject-v1_${'1'.repeat(64)}', '2026-08-26');
      INSERT INTO broker_daily_summary_deliveries
        (report_date_utc, status, lease_token, lease_expires_at, attempted_at, delivered_at) VALUES ('2026-08-25', 'delivered',
        '00000000-0000-0000-0000-000000000000', '2026-08-26T00:10:00.000Z', '2026-08-26T00:05:00.000Z', '2026-08-26T00:05:01.000Z');
    `);
    const kept = () => ['app_active_days', 'broker_daily_summary_deliveries'].map((table) => db.prepare(`SELECT * FROM ${table}`).all());
    const before = kept();

    applyBrokerMigrations(db, { after: previous, through: '0025_drop_legacy_translation_telemetry.sql' });

    expect(kept()).toEqual(before);
    expect(db.prepare("SELECT name FROM sqlite_schema WHERE name LIKE '%telemetry%'").all()).toEqual([]);
  });
});
