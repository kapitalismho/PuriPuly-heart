const FINALIZATION_TTL_MS = 5 * 60_000;

export interface InstallationIssueFinalization {
  installationId: string;
  devicePublicKey: string;
  claimId: string;
}

export function prepareInstallationIssueFinalizationClaim(
  db: D1Database,
  claim: InstallationIssueFinalization,
  requirePreviousWrite = false,
): D1PreparedStatement {
  const now = new Date();
  return db.prepare(
    `INSERT INTO installation_issue_finalizations (installation_id, device_public_key, claim_id, expires_at)
     SELECT installation_id, device_public_key, ?, ? FROM installations
      WHERE installation_id = ? AND device_public_key = ?
        ${requirePreviousWrite ? 'AND changes() = 1' : ''}
     ON CONFLICT(installation_id) DO UPDATE SET
       device_public_key = excluded.device_public_key, claim_id = excluded.claim_id, expires_at = excluded.expires_at
      WHERE installation_issue_finalizations.claim_id = excluded.claim_id
         OR julianday(installation_issue_finalizations.expires_at) < julianday(?)`,
  ).bind(
    claim.claimId, new Date(now.getTime() + FINALIZATION_TTL_MS).toISOString(),
    claim.installationId, claim.devicePublicKey, now.toISOString(),
  );
}

export async function claimInstallationIssueFinalization(
  db: D1Database,
  claim: InstallationIssueFinalization,
): Promise<boolean> {
  const result = await prepareInstallationIssueFinalizationClaim(db, claim).run();
  return result.meta.changes === 1;
}

export async function finishInstallationIssueFinalization(
  db: D1Database,
  claim: InstallationIssueFinalization,
): Promise<boolean> {
  const result = await db.prepare(
    `DELETE FROM installation_issue_finalizations
      WHERE installation_id = ? AND device_public_key = ? AND claim_id = ?
        AND EXISTS (
          SELECT 1 FROM installations
           WHERE installation_id = installation_issue_finalizations.installation_id
             AND device_public_key = installation_issue_finalizations.device_public_key
        )`,
  ).bind(claim.installationId, claim.devicePublicKey, claim.claimId).run();
  if (result.meta.changes === 1) return true;
  const binding = await db.prepare(
    `SELECT 1 FROM installations
      WHERE installation_id = ? AND device_public_key = ?
        AND NOT EXISTS (
          SELECT 1 FROM installation_issue_finalizations
           WHERE installation_id = installations.installation_id
        )`,
  ).bind(claim.installationId, claim.devicePublicKey).first();
  return binding !== null;
}
