import { runOnEntitlements } from './managed-entitlements';

const CHALLENGE_PREFLIGHT_RETENTION_MS = 24 * 60 * 60 * 1000;

export async function deleteExpiredChallengePreflightInstallations(
  db: D1Database,
  input: {
    installationId?: string;
    now: Date;
    devicePublicKey?: string;
  },
): Promise<void> {
  const cutoffIso = new Date(
    input.now.getTime() - CHALLENGE_PREFLIGHT_RETENTION_MS,
  ).toISOString();

  const removal = db
    .prepare(
      `DELETE FROM installations
         WHERE (? IS NULL OR installation_id = ? OR (? IS NOT NULL AND device_public_key = ?))
           AND hardware_hash IS NULL
           AND hardware_hash_salt_version IS NULL
           AND puri_bound_at IS NULL
           AND challenge IS NOT NULL
           AND challenge_expires_at IS NOT NULL
           AND challenge_salt_version IS NOT NULL
           AND NOT EXISTS (
             SELECT 1 FROM installation_key_rotations
              WHERE installation_key_rotations.installation_id = installations.installation_id
           )
           AND NOT EXISTS (
             SELECT 1
               FROM managed_entitlements
              WHERE managed_entitlements.installation_id = installations.installation_id
                AND managed_entitlements.budget_usd IS NOT NULL
           )
           AND max(julianday(last_seen_at), julianday(challenge_expires_at)) < julianday(?)`,
    )
    .bind(
      input.installationId ?? null,
      input.installationId ?? null,
      input.devicePublicKey ?? null,
      input.devicePublicKey ?? null,
      cutoffIso,
    );
  await runOnEntitlements(db, [removal]);
}
