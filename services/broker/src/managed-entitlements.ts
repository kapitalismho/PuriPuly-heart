export type EntitlementSource = 'trial' | 'discord' | 'qq';

export type EntitlementStatus =
  | 'available'
  | 'issuing'
  | 'delivery_pending'
  | 'active'
  | 'expired'
  | 'failed'
  | 'cleanup_required';

export interface ManagedEntitlement {
  entitlement_id: number;
  source: EntitlementSource;
  subject_ref: string;
  subject_version: number | null;
  installation_id: string | null;
  status: EntitlementStatus;
  revoked: 0 | 1;
  issue_ref: string | null;
  managed_credential_ref: string | null;
  budget_usd: number | null;
  reserved_at: string | null;
  creation_started_at: string | null;
  issued_at: string | null;
  expires_at: string | null;
  delivered_at: string | null;
  quarantined_at: string | null;
  hardware_hash: string | null;
  hardware_hash_salt_version: number | null;
  created_at: string;
  updated_at: string;
}

export interface HardwareIdentity {
  hash: string;
  saltVersion: number;
}

export interface CapExclusion {
  source: EntitlementSource;
  subjectRef: string;
  issueRef: string;
}

export const LIFETIME_USED = `(revoked = 1 OR status IN ('active', 'expired'))`;
export const IN_PROGRESS = `status IN ('issuing', 'delivery_pending', 'cleanup_required')`;

export async function getInstallationEntitlement(
  db: D1Database,
  installationId: string,
): Promise<ManagedEntitlement | null> {
  return db
    .prepare('SELECT * FROM managed_entitlements WHERE installation_id = ? AND budget_usd IS NOT NULL')
    .bind(installationId)
    .first<ManagedEntitlement>();
}

export async function getSubjectEntitlement(
  db: D1Database,
  source: EntitlementSource,
  subjectRef: string,
): Promise<ManagedEntitlement | null> {
  return db
    .prepare('SELECT * FROM managed_entitlements WHERE source = ? AND subject_ref = ?')
    .bind(source, subjectRef)
    .first<ManagedEntitlement>();
}

export async function getCredentialEntitlement(
  db: D1Database,
  managedCredentialRef: string,
): Promise<ManagedEntitlement | null> {
  return db
    .prepare('SELECT * FROM managed_entitlements WHERE managed_credential_ref = ?')
    .bind(managedCredentialRef)
    .first<ManagedEntitlement>();
}

export const COUNTED_IN_WINDOW =
  '(SELECT COUNT(*) FROM managed_entitlements WHERE counted_at >= ? AND counted_at < ?)';

export async function countIssuedInWindow(
  db: D1Database,
  window: { startIso: string; endIso: string },
  exclude?: CapExclusion,
): Promise<number> {
  const exclusion = exclude
    ? {
        sql: ' AND NOT (source = ? AND subject_ref = ? AND issue_ref IS ?)',
        values: [exclude.source, exclude.subjectRef, exclude.issueRef],
      }
    : { sql: '', values: [] };
  const counted = await db
    .prepare(
      `SELECT COUNT(*) AS total FROM managed_entitlements
        WHERE counted_at >= ? AND counted_at < ?${exclusion.sql}`,
    )
    .bind(window.startIso, window.endIso, ...exclusion.values)
    .first<{ total: number }>();
  return Number(counted?.total ?? 0);
}

export const DISCORD_HARDWARE_USED = `(
  EXISTS (
    SELECT 1 FROM managed_entitlements
     WHERE hardware_hash = ? AND hardware_hash_salt_version = ?
       AND (${LIFETIME_USED} OR (${IN_PROGRESS} AND NOT (installation_id IS ? AND subject_ref = ?)))
  )
  OR EXISTS (
    SELECT 1 FROM installations
      CROSS JOIN managed_entitlements ON managed_entitlements.installation_id = installations.installation_id
     WHERE installations.hardware_hash = ? AND installations.hardware_hash_salt_version = ?
       AND managed_entitlements.budget_usd IS NOT NULL AND ${LIFETIME_USED}
  )
)`;

export function discordHardwareValues(
  hardware: HardwareIdentity,
  owner: { installationId: string; subjectRef: string },
): [string, number, string, string, string, number] {
  return [
    hardware.hash,
    hardware.saltVersion,
    owner.installationId,
    owner.subjectRef,
    hardware.hash,
    hardware.saltVersion,
  ];
}

export async function isDiscordHardwareUsed(
  db: D1Database,
  hardware: HardwareIdentity,
  owner: { installationId: string; subjectRef: string },
): Promise<boolean> {
  const found = await db
    .prepare(`SELECT ${DISCORD_HARDWARE_USED} AS used`)
    .bind(...discordHardwareValues(hardware, owner))
    .first<{ used: number }>();
  return found?.used === 1;
}
