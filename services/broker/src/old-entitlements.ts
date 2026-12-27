const COLUMNS = [
  'source',
  'subject_ref',
  'subject_version',
  'installation_id',
  'status',
  'revoked',
  'issue_ref',
  'managed_credential_ref',
  'budget_usd',
  'reserved_at',
  'creation_started_at',
  'issued_at',
  'expires_at',
  'delivered_at',
  'quarantined_at',
  'hardware_hash',
  'hardware_hash_salt_version',
  'release_session_ref',
  'release_token_hash',
  'release_token_expires_at',
  'response_claim_id',
  'created_at',
  'updated_at',
];

const COLUMN_LIST = COLUMNS.join(', ');
const ASSIGNMENTS = COLUMNS.map((column) => `${column} = excluded.${column}`).join(', ');

const LEAVE_TAKEN_INSTALLATIONS = `
UPDATE managed_entitlements
   SET budget_usd = NULL, revoked = 0, issue_ref = NULL, managed_credential_ref = NULL, reserved_at = NULL,
       issued_at = NULL, expires_at = NULL, delivered_at = NULL, quarantined_at = NULL, hardware_hash = NULL,
       hardware_hash_salt_version = NULL, release_session_ref = NULL, release_token_hash = NULL,
       release_token_expires_at = NULL, response_claim_id = NULL
 WHERE entitlement_id IN (
   SELECT entitlement.entitlement_id
     FROM changed_old_entitlements changed
     CROSS JOIN managed_entitlements entitlement
       ON entitlement.installation_id = changed.installation_id AND entitlement.budget_usd IS NOT NULL
    WHERE changed.source = 'discord' AND changed.budget_usd IS NOT NULL
      AND entitlement.source = 'discord' AND entitlement.subject_ref <> changed.subject_ref
 )`;

const REMOVE_REPLACED = `
DELETE FROM managed_entitlements WHERE entitlement_id IN (
  SELECT entitlement.entitlement_id
    FROM changed_old_entitlements changed
    CROSS JOIN managed_entitlements entitlement
      ON entitlement.installation_id = changed.installation_id AND entitlement.budget_usd IS NOT NULL
   WHERE changed.source = 'discord' AND changed.budget_usd IS NOT NULL AND entitlement.source = 'trial'
  UNION ALL
  SELECT entitlement.entitlement_id
    FROM deleted_old_entitlements deleted
    CROSS JOIN managed_entitlements entitlement ON entitlement.entitlement_id = deleted.entitlement_id
   WHERE deleted.old_table = 'openrouter_entitlements' AND entitlement.source = 'trial'
     AND NOT EXISTS (SELECT 1 FROM openrouter_entitlements WHERE installation_id = entitlement.subject_ref)
  UNION ALL
  SELECT entitlement.entitlement_id
    FROM deleted_old_entitlements deleted
    CROSS JOIN managed_entitlements entitlement ON entitlement.entitlement_id = deleted.entitlement_id
   WHERE deleted.old_table = 'discord_identities'
     AND NOT EXISTS (
       SELECT 1 FROM discord_identities
        WHERE discord_user_ref = entitlement.subject_ref
          AND entitlement_installation_id IS entitlement.installation_id
     )
  UNION ALL
  SELECT entitlement.entitlement_id
    FROM deleted_old_entitlements deleted
    CROSS JOIN managed_entitlements entitlement ON entitlement.entitlement_id = deleted.entitlement_id
   WHERE deleted.old_table = 'qq_managed_entitlements'
     AND NOT EXISTS (SELECT 1 FROM qq_managed_entitlements WHERE qq_subject_ref = entitlement.subject_ref)
)`;

const COPY_CHANGED = `
INSERT INTO managed_entitlements (${COLUMN_LIST})
SELECT ${COLUMN_LIST} FROM changed_old_entitlements WHERE true ORDER BY budget_usd IS NOT NULL
ON CONFLICT(source, subject_ref) DO UPDATE SET ${ASSIGNMENTS}`;

export const ADOPTION = [
  REMOVE_REPLACED,
  LEAVE_TAKEN_INSTALLATIONS,
  COPY_CHANGED,
  'DELETE FROM deleted_old_entitlements',
];

export function adoptOldEntitlements(db: D1Database): D1PreparedStatement[] {
  return ADOPTION.map((sql) => db.prepare(sql));
}
