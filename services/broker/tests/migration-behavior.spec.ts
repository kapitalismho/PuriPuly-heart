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
