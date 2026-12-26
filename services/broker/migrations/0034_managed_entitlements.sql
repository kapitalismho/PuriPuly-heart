CREATE TABLE managed_entitlements (
  entitlement_id INTEGER PRIMARY KEY,
  source TEXT NOT NULL CHECK (source IN ('trial', 'discord', 'qq')),
  subject_ref TEXT NOT NULL CHECK (length(subject_ref) > 0),
  subject_version INTEGER,
  installation_id TEXT REFERENCES installations(installation_id) ON DELETE SET NULL,
  status TEXT NOT NULL CHECK (status IN (
    'available', 'issuing', 'delivery_pending', 'active', 'expired', 'failed', 'cleanup_required'
  )),
  revoked INTEGER NOT NULL DEFAULT 0 CHECK (revoked IN (0, 1)),
  issue_ref TEXT,
  managed_credential_ref TEXT UNIQUE,
  budget_usd REAL CHECK (budget_usd >= 0),
  reserved_at TEXT,
  creation_started_at TEXT,
  issued_at TEXT,
  expires_at TEXT,
  delivered_at TEXT,
  quarantined_at TEXT,
  hardware_hash TEXT CHECK (hardware_hash IS NULL OR length(hardware_hash) BETWEEN 1 AND 128),
  hardware_hash_salt_version INTEGER,
  release_session_ref TEXT,
  release_token_hash TEXT,
  release_token_expires_at TEXT,
  response_claim_id TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  counted_at TEXT GENERATED ALWAYS AS (COALESCE(issued_at, reserved_at, delivered_at)) VIRTUAL,
  UNIQUE (source, subject_ref),
  CHECK (source <> 'qq' OR (installation_id IS NULL AND issue_ref IS NOT NULL AND reserved_at IS NOT NULL)),
  CHECK ((hardware_hash IS NULL) = (hardware_hash_salt_version IS NULL)),
  CHECK (
    (release_session_ref IS NULL) = (release_token_hash IS NULL)
    AND (release_session_ref IS NULL) = (release_token_expires_at IS NULL)
  )
) STRICT;

CREATE UNIQUE INDEX idx_managed_entitlements_installation
  ON managed_entitlements(installation_id) WHERE installation_id IS NOT NULL AND budget_usd IS NOT NULL;
CREATE UNIQUE INDEX idx_managed_entitlements_release_token
  ON managed_entitlements(release_token_hash) WHERE release_token_hash IS NOT NULL;
CREATE INDEX idx_managed_entitlements_counted_at
  ON managed_entitlements(counted_at) WHERE counted_at IS NOT NULL;
CREATE INDEX idx_managed_entitlements_hardware
  ON managed_entitlements(hardware_hash, hardware_hash_salt_version) WHERE hardware_hash IS NOT NULL;
CREATE INDEX idx_installations_hardware
  ON installations(hardware_hash, hardware_hash_salt_version);

ALTER TABLE openrouter_entitlements ADD COLUMN copied TEXT;
ALTER TABLE discord_identities ADD COLUMN copied TEXT;
ALTER TABLE qq_managed_entitlements ADD COLUMN copied TEXT;

CREATE INDEX idx_openrouter_entitlements_changed ON openrouter_entitlements(installation_id)
  WHERE copied IS NOT json_array(
    status, budget_usd, managed_credential_ref, issued_at, expires_at, release_session_ref, release_token_hash,
    release_token_expires_at, verified_hardware_hash, verified_hardware_hash_salt_version, discord_user_ref,
    discord_issue_status, discord_issue_reserved_at, discord_issue_delivered_at, discord_legacy_quarantined_at,
    discord_issue_session_hash, no_ack_response_claim_id
  );
CREATE INDEX idx_discord_identities_changed ON discord_identities(discord_user_ref)
  WHERE copied IS NOT json_array(entitlement_installation_id, status, ref_secret_version, created_at, updated_at);
CREATE INDEX idx_qq_managed_entitlements_changed ON qq_managed_entitlements(qq_subject_ref)
  WHERE copied IS NOT json_array(
    status, issue_ref, managed_credential_ref, budget_usd, reserved_at, issued_at, expires_at, delivered_at,
    created_at, updated_at, child_key_creation_started_at
  );

CREATE TABLE deleted_old_entitlements (
  old_table TEXT NOT NULL CHECK (old_table IN ('openrouter_entitlements', 'discord_identities', 'qq_managed_entitlements')),
  old_key TEXT NOT NULL,
  PRIMARY KEY (old_table, old_key)
) STRICT, WITHOUT ROWID;

CREATE TRIGGER openrouter_entitlements_deleted AFTER DELETE ON openrouter_entitlements
WHEN EXISTS (
  SELECT 1 FROM managed_entitlements WHERE installation_id = OLD.installation_id AND budget_usd IS NOT NULL
)
BEGIN
  INSERT INTO deleted_old_entitlements VALUES ('openrouter_entitlements', OLD.installation_id) ON CONFLICT DO NOTHING;
END;
CREATE TRIGGER discord_identities_deleted AFTER DELETE ON discord_identities
WHEN EXISTS (SELECT 1 FROM managed_entitlements WHERE source = 'discord' AND subject_ref = OLD.discord_user_ref)
BEGIN
  INSERT INTO deleted_old_entitlements VALUES ('discord_identities', OLD.discord_user_ref) ON CONFLICT DO NOTHING;
END;
CREATE TRIGGER qq_managed_entitlements_deleted AFTER DELETE ON qq_managed_entitlements
WHEN EXISTS (SELECT 1 FROM managed_entitlements WHERE source = 'qq' AND subject_ref = OLD.qq_subject_ref)
BEGIN
  INSERT INTO deleted_old_entitlements VALUES ('qq_managed_entitlements', OLD.qq_subject_ref) ON CONFLICT DO NOTHING;
END;

CREATE VIEW changed_old_entitlements AS
WITH touched(installation_id, discord_user_ref) AS (
  SELECT installation_id, discord_user_ref
    FROM openrouter_entitlements INDEXED BY idx_openrouter_entitlements_changed
   WHERE copied IS NOT json_array(
    status, budget_usd, managed_credential_ref, issued_at, expires_at, release_session_ref, release_token_hash,
    release_token_expires_at, verified_hardware_hash, verified_hardware_hash_salt_version, discord_user_ref,
    discord_issue_status, discord_issue_reserved_at, discord_issue_delivered_at, discord_legacy_quarantined_at,
    discord_issue_session_hash, no_ack_response_claim_id
  )
  UNION
  SELECT entitlement.installation_id, identity.discord_user_ref
    FROM discord_identities identity INDEXED BY idx_discord_identities_changed
    LEFT JOIN openrouter_entitlements entitlement ON entitlement.discord_user_ref = identity.discord_user_ref
   WHERE identity.copied IS NOT json_array(
    identity.entitlement_installation_id, identity.status, identity.ref_secret_version, identity.created_at,
    identity.updated_at
  )
  UNION
  SELECT NULL, entitlement.subject_ref
    FROM deleted_old_entitlements deleted
    CROSS JOIN managed_entitlements entitlement
      ON entitlement.installation_id = deleted.old_key AND entitlement.budget_usd IS NOT NULL
    CROSS JOIN discord_identities identity ON identity.discord_user_ref = entitlement.subject_ref
   WHERE deleted.old_table = 'openrouter_entitlements' AND entitlement.source = 'discord'
     AND NOT EXISTS (
       SELECT 1 FROM openrouter_entitlements kept WHERE kept.discord_user_ref = entitlement.subject_ref
     )
)
SELECT
  CASE WHEN touched.discord_user_ref IS NULL THEN 'trial' ELSE 'discord' END AS source,
  COALESCE(touched.discord_user_ref, touched.installation_id) AS subject_ref,
  identity.ref_secret_version AS subject_version,
  COALESCE(entitlement.installation_id, identity.entitlement_installation_id) AS installation_id,
  CASE
    WHEN entitlement.installation_id IS NULL THEN identity.status
    WHEN entitlement.status = 'expired' THEN 'expired'
    WHEN entitlement.discord_issue_status IS NOT NULL THEN entitlement.discord_issue_status
    WHEN entitlement.status = 'active' THEN 'active'
    ELSE 'available'
  END AS status,
  COALESCE(entitlement.status = 'revoked', 0) AS revoked,
  entitlement.discord_issue_session_hash AS issue_ref,
  entitlement.managed_credential_ref AS managed_credential_ref,
  entitlement.budget_usd AS budget_usd,
  entitlement.discord_issue_reserved_at AS reserved_at,
  NULL AS creation_started_at,
  entitlement.issued_at AS issued_at,
  entitlement.expires_at AS expires_at,
  entitlement.discord_issue_delivered_at AS delivered_at,
  entitlement.discord_legacy_quarantined_at AS quarantined_at,
  entitlement.verified_hardware_hash AS hardware_hash,
  entitlement.verified_hardware_hash_salt_version AS hardware_hash_salt_version,
  entitlement.release_session_ref AS release_session_ref,
  entitlement.release_token_hash AS release_token_hash,
  entitlement.release_token_expires_at AS release_token_expires_at,
  entitlement.no_ack_response_claim_id AS response_claim_id,
  COALESCE(identity.created_at, entitlement.issued_at, CURRENT_TIMESTAMP) AS created_at,
  COALESCE(identity.updated_at, entitlement.issued_at, CURRENT_TIMESTAMP) AS updated_at
  FROM touched
  LEFT JOIN openrouter_entitlements entitlement ON entitlement.installation_id = touched.installation_id
  LEFT JOIN discord_identities identity ON identity.discord_user_ref = touched.discord_user_ref
UNION ALL
SELECT
  'qq', qq_subject_ref, NULL, NULL,
  CASE status WHEN 'revoked' THEN 'active' ELSE status END, status = 'revoked',
  issue_ref, managed_credential_ref, budget_usd, reserved_at, child_key_creation_started_at,
  issued_at, expires_at, delivered_at, NULL, NULL, NULL, NULL, NULL, NULL, NULL, created_at, updated_at
  FROM qq_managed_entitlements INDEXED BY idx_qq_managed_entitlements_changed
 WHERE copied IS NOT json_array(
    status, issue_ref, managed_credential_ref, budget_usd, reserved_at, issued_at, expires_at, delivered_at,
    created_at, updated_at, child_key_creation_started_at
  );

CREATE VIEW discord_identity_copies AS
SELECT entitlement_id, subject_ref, installation_id, status, version, created_at, updated_at,
       json_array(installation_id, status, version, created_at, updated_at) AS copied
  FROM (
    SELECT entitlement_id, subject_ref, installation_id, COALESCE(subject_version, 1) AS version, created_at, updated_at,
           CASE
             WHEN status IN ('available', 'delivery_pending') THEN 'issuing'
             WHEN status = 'expired' THEN 'active'
             ELSE status
           END AS status
      FROM managed_entitlements WHERE source = 'discord'
  );

CREATE VIEW openrouter_entitlement_copies AS
SELECT *, json_array(
    status, budget_usd, managed_credential_ref, issued_at, expires_at, release_session_ref, release_token_hash,
    release_token_expires_at, hardware_hash, hardware_hash_salt_version, discord_user_ref, discord_issue_status,
    reserved_at, delivered_at, quarantined_at, issue_ref, response_claim_id
  ) AS copied
  FROM (
    SELECT entitlement_id, installation_id, budget_usd, managed_credential_ref, issued_at, expires_at,
           release_session_ref, release_token_hash, release_token_expires_at, hardware_hash, hardware_hash_salt_version,
           reserved_at, delivered_at, quarantined_at, issue_ref, response_claim_id,
           CASE WHEN source = 'discord' THEN subject_ref END AS discord_user_ref,
           CASE
             WHEN revoked = 1 THEN 'revoked'
             WHEN status IN ('active', 'expired') THEN status
             ELSE 'pending_release'
           END AS status,
           CASE
             WHEN status IN ('available', 'expired') OR (source = 'trial' AND status = 'active') THEN NULL
             ELSE status
           END AS discord_issue_status
      FROM managed_entitlements
     WHERE source IN ('trial', 'discord') AND installation_id IS NOT NULL AND budget_usd IS NOT NULL
  );

CREATE VIEW qq_managed_entitlement_copies AS
SELECT *, json_array(
    status, issue_ref, managed_credential_ref, budget_usd, reserved_at, issued_at, expires_at, delivered_at,
    created_at, updated_at, creation_started_at
  ) AS copied
  FROM (
    SELECT entitlement_id, subject_ref, issue_ref, managed_credential_ref, budget_usd, reserved_at, issued_at,
           expires_at, delivered_at, created_at, updated_at, creation_started_at,
           CASE WHEN revoked = 1 THEN 'revoked' ELSE status END AS status
      FROM managed_entitlements WHERE source = 'qq'
  );

CREATE TRIGGER managed_entitlements_cleanup_guard
BEFORE UPDATE OF status, managed_credential_ref ON managed_entitlements
WHEN NEW.managed_credential_ref IS NOT NULL
  AND NEW.status IN ('active', 'delivery_pending')
  AND (NEW.status IS NOT OLD.status OR NEW.managed_credential_ref IS NOT OLD.managed_credential_ref)
  AND EXISTS (SELECT 1 FROM managed_operation_attempts WHERE managed_credential_ref = NEW.managed_credential_ref)
  AND NOT EXISTS (
    SELECT 1 FROM managed_operation_attempts attempt
      JOIN managed_operations operation ON operation.operation_id = attempt.operation_id
     WHERE attempt.managed_credential_ref = NEW.managed_credential_ref
       AND operation.current_attempt_index = attempt.attempt_index
       AND operation.state IN ('CREATING', 'DELIVERY_PENDING', 'ACTIVE', 'FAILED')
       AND attempt.outcome = 'created' AND attempt.cleanup_token IS NULL
  )
BEGIN
  SELECT RAISE(ABORT, 'managed delivery cleanup owns attempt');
END;

CREATE TRIGGER managed_entitlements_inserted AFTER INSERT ON managed_entitlements
BEGIN
  INSERT INTO discord_identities (
    discord_user_ref, entitlement_installation_id, status, ref_secret_version, created_at, updated_at, copied
  )
  SELECT subject_ref, installation_id, status, version, created_at, updated_at, copied
    FROM discord_identity_copies WHERE entitlement_id = NEW.entitlement_id
  ON CONFLICT(discord_user_ref) DO UPDATE SET
    entitlement_installation_id = excluded.entitlement_installation_id, status = excluded.status,
    ref_secret_version = excluded.ref_secret_version, created_at = excluded.created_at, updated_at = excluded.updated_at
    WHERE json_array(entitlement_installation_id, status, ref_secret_version, created_at, updated_at)
      IS NOT excluded.copied;
  INSERT INTO openrouter_entitlements (
    installation_id, status, budget_usd, managed_credential_ref, issued_at, expires_at, release_session_ref,
    release_token_hash, release_token_expires_at, verified_hardware_hash, verified_hardware_hash_salt_version,
    discord_user_ref, discord_issue_status, discord_issue_reserved_at, discord_issue_delivered_at,
    discord_legacy_quarantined_at, discord_issue_session_hash, no_ack_response_claim_id, copied
  )
  SELECT installation_id, status, budget_usd, managed_credential_ref, issued_at, expires_at, release_session_ref,
         release_token_hash, release_token_expires_at, hardware_hash, hardware_hash_salt_version,
         discord_user_ref, discord_issue_status, reserved_at, delivered_at,
         quarantined_at, issue_ref, response_claim_id, copied
    FROM openrouter_entitlement_copies WHERE entitlement_id = NEW.entitlement_id
  ON CONFLICT(installation_id) DO UPDATE SET
    status = excluded.status, budget_usd = excluded.budget_usd,
    managed_credential_ref = excluded.managed_credential_ref, issued_at = excluded.issued_at,
    expires_at = excluded.expires_at, release_session_ref = excluded.release_session_ref,
    release_token_hash = excluded.release_token_hash, release_token_expires_at = excluded.release_token_expires_at,
    verified_hardware_hash = excluded.verified_hardware_hash,
    verified_hardware_hash_salt_version = excluded.verified_hardware_hash_salt_version,
    discord_user_ref = excluded.discord_user_ref, discord_issue_status = excluded.discord_issue_status,
    discord_issue_reserved_at = excluded.discord_issue_reserved_at,
    discord_issue_delivered_at = excluded.discord_issue_delivered_at,
    discord_legacy_quarantined_at = excluded.discord_legacy_quarantined_at,
    discord_issue_session_hash = excluded.discord_issue_session_hash,
    no_ack_response_claim_id = excluded.no_ack_response_claim_id
    WHERE json_array(
      status, budget_usd, managed_credential_ref, issued_at, expires_at, release_session_ref, release_token_hash,
      release_token_expires_at, verified_hardware_hash, verified_hardware_hash_salt_version, discord_user_ref,
      discord_issue_status, discord_issue_reserved_at, discord_issue_delivered_at, discord_legacy_quarantined_at,
      discord_issue_session_hash, no_ack_response_claim_id
    ) IS NOT excluded.copied;
  INSERT INTO qq_managed_entitlements (
    qq_subject_ref, status, issue_ref, managed_credential_ref, budget_usd, reserved_at, issued_at, expires_at,
    delivered_at, created_at, updated_at, child_key_creation_started_at, copied
  )
  SELECT subject_ref, status, issue_ref, managed_credential_ref, budget_usd, reserved_at, issued_at, expires_at,
         delivered_at, created_at, updated_at, creation_started_at, copied
    FROM qq_managed_entitlement_copies WHERE entitlement_id = NEW.entitlement_id
  ON CONFLICT(qq_subject_ref) DO UPDATE SET
    status = excluded.status, issue_ref = excluded.issue_ref,
    managed_credential_ref = excluded.managed_credential_ref, budget_usd = excluded.budget_usd,
    reserved_at = excluded.reserved_at, issued_at = excluded.issued_at, expires_at = excluded.expires_at,
    delivered_at = excluded.delivered_at, created_at = excluded.created_at, updated_at = excluded.updated_at,
    child_key_creation_started_at = excluded.child_key_creation_started_at
    WHERE json_array(
      status, issue_ref, managed_credential_ref, budget_usd, reserved_at, issued_at, expires_at, delivered_at,
      created_at, updated_at, child_key_creation_started_at
    ) IS NOT excluded.copied;
  UPDATE discord_identities
     SET copied = (SELECT copied FROM discord_identity_copies WHERE entitlement_id = NEW.entitlement_id)
   WHERE NEW.source = 'discord' AND discord_user_ref = NEW.subject_ref
     AND copied IS NOT (SELECT copied FROM discord_identity_copies WHERE entitlement_id = NEW.entitlement_id);
  UPDATE openrouter_entitlements
     SET copied = (SELECT copied FROM openrouter_entitlement_copies WHERE entitlement_id = NEW.entitlement_id)
   WHERE NEW.budget_usd IS NOT NULL AND NEW.source <> 'qq' AND installation_id = NEW.installation_id
     AND copied IS NOT (SELECT copied FROM openrouter_entitlement_copies WHERE entitlement_id = NEW.entitlement_id);
  UPDATE qq_managed_entitlements
     SET copied = (SELECT copied FROM qq_managed_entitlement_copies WHERE entitlement_id = NEW.entitlement_id)
   WHERE NEW.source = 'qq' AND qq_subject_ref = NEW.subject_ref
     AND copied IS NOT (SELECT copied FROM qq_managed_entitlement_copies WHERE entitlement_id = NEW.entitlement_id);
END;

CREATE TRIGGER managed_entitlements_updated AFTER UPDATE ON managed_entitlements
BEGIN
  INSERT INTO discord_identities (
    discord_user_ref, entitlement_installation_id, status, ref_secret_version, created_at, updated_at, copied
  )
  SELECT subject_ref, installation_id, status, version, created_at, updated_at, copied
    FROM discord_identity_copies WHERE entitlement_id = NEW.entitlement_id
  ON CONFLICT(discord_user_ref) DO UPDATE SET
    entitlement_installation_id = excluded.entitlement_installation_id, status = excluded.status,
    ref_secret_version = excluded.ref_secret_version, created_at = excluded.created_at, updated_at = excluded.updated_at
    WHERE json_array(entitlement_installation_id, status, ref_secret_version, created_at, updated_at)
      IS NOT excluded.copied;
  DELETE FROM openrouter_entitlements
   WHERE OLD.source <> 'qq' AND installation_id = OLD.installation_id
     AND NOT EXISTS (SELECT 1 FROM openrouter_entitlement_copies WHERE installation_id = OLD.installation_id);
  INSERT INTO openrouter_entitlements (
    installation_id, status, budget_usd, managed_credential_ref, issued_at, expires_at, release_session_ref,
    release_token_hash, release_token_expires_at, verified_hardware_hash, verified_hardware_hash_salt_version,
    discord_user_ref, discord_issue_status, discord_issue_reserved_at, discord_issue_delivered_at,
    discord_legacy_quarantined_at, discord_issue_session_hash, no_ack_response_claim_id, copied
  )
  SELECT installation_id, status, budget_usd, managed_credential_ref, issued_at, expires_at, release_session_ref,
         release_token_hash, release_token_expires_at, hardware_hash, hardware_hash_salt_version,
         discord_user_ref, discord_issue_status, reserved_at, delivered_at,
         quarantined_at, issue_ref, response_claim_id, copied
    FROM openrouter_entitlement_copies WHERE entitlement_id = NEW.entitlement_id
  ON CONFLICT(installation_id) DO UPDATE SET
    status = excluded.status, budget_usd = excluded.budget_usd,
    managed_credential_ref = excluded.managed_credential_ref, issued_at = excluded.issued_at,
    expires_at = excluded.expires_at, release_session_ref = excluded.release_session_ref,
    release_token_hash = excluded.release_token_hash, release_token_expires_at = excluded.release_token_expires_at,
    verified_hardware_hash = excluded.verified_hardware_hash,
    verified_hardware_hash_salt_version = excluded.verified_hardware_hash_salt_version,
    discord_user_ref = excluded.discord_user_ref, discord_issue_status = excluded.discord_issue_status,
    discord_issue_reserved_at = excluded.discord_issue_reserved_at,
    discord_issue_delivered_at = excluded.discord_issue_delivered_at,
    discord_legacy_quarantined_at = excluded.discord_legacy_quarantined_at,
    discord_issue_session_hash = excluded.discord_issue_session_hash,
    no_ack_response_claim_id = excluded.no_ack_response_claim_id
    WHERE json_array(
      status, budget_usd, managed_credential_ref, issued_at, expires_at, release_session_ref, release_token_hash,
      release_token_expires_at, verified_hardware_hash, verified_hardware_hash_salt_version, discord_user_ref,
      discord_issue_status, discord_issue_reserved_at, discord_issue_delivered_at, discord_legacy_quarantined_at,
      discord_issue_session_hash, no_ack_response_claim_id
    ) IS NOT excluded.copied;
  INSERT INTO qq_managed_entitlements (
    qq_subject_ref, status, issue_ref, managed_credential_ref, budget_usd, reserved_at, issued_at, expires_at,
    delivered_at, created_at, updated_at, child_key_creation_started_at, copied
  )
  SELECT subject_ref, status, issue_ref, managed_credential_ref, budget_usd, reserved_at, issued_at, expires_at,
         delivered_at, created_at, updated_at, creation_started_at, copied
    FROM qq_managed_entitlement_copies WHERE entitlement_id = NEW.entitlement_id
  ON CONFLICT(qq_subject_ref) DO UPDATE SET
    status = excluded.status, issue_ref = excluded.issue_ref,
    managed_credential_ref = excluded.managed_credential_ref, budget_usd = excluded.budget_usd,
    reserved_at = excluded.reserved_at, issued_at = excluded.issued_at, expires_at = excluded.expires_at,
    delivered_at = excluded.delivered_at, created_at = excluded.created_at, updated_at = excluded.updated_at,
    child_key_creation_started_at = excluded.child_key_creation_started_at
    WHERE json_array(
      status, issue_ref, managed_credential_ref, budget_usd, reserved_at, issued_at, expires_at, delivered_at,
      created_at, updated_at, child_key_creation_started_at
    ) IS NOT excluded.copied;
  UPDATE discord_identities
     SET copied = (SELECT copied FROM discord_identity_copies WHERE entitlement_id = NEW.entitlement_id)
   WHERE NEW.source = 'discord' AND discord_user_ref = NEW.subject_ref
     AND copied IS NOT (SELECT copied FROM discord_identity_copies WHERE entitlement_id = NEW.entitlement_id);
  UPDATE openrouter_entitlements
     SET copied = (SELECT copied FROM openrouter_entitlement_copies WHERE entitlement_id = NEW.entitlement_id)
   WHERE NEW.budget_usd IS NOT NULL AND NEW.source <> 'qq' AND installation_id = NEW.installation_id
     AND copied IS NOT (SELECT copied FROM openrouter_entitlement_copies WHERE entitlement_id = NEW.entitlement_id);
  UPDATE qq_managed_entitlements
     SET copied = (SELECT copied FROM qq_managed_entitlement_copies WHERE entitlement_id = NEW.entitlement_id)
   WHERE NEW.source = 'qq' AND qq_subject_ref = NEW.subject_ref
     AND copied IS NOT (SELECT copied FROM qq_managed_entitlement_copies WHERE entitlement_id = NEW.entitlement_id);
  DELETE FROM discord_identities
   WHERE OLD.source = 'discord' AND discord_user_ref = OLD.subject_ref
     AND NOT EXISTS (SELECT 1 FROM discord_identity_copies WHERE subject_ref = OLD.subject_ref);
  DELETE FROM qq_managed_entitlements
   WHERE OLD.source = 'qq' AND qq_subject_ref = OLD.subject_ref
     AND NOT EXISTS (SELECT 1 FROM qq_managed_entitlement_copies WHERE subject_ref = OLD.subject_ref);
END;

CREATE TRIGGER managed_entitlements_removed AFTER DELETE ON managed_entitlements
BEGIN
  DELETE FROM openrouter_entitlements
   WHERE OLD.source <> 'qq' AND installation_id = OLD.installation_id
     AND discord_user_ref IS CASE WHEN OLD.source = 'discord' THEN OLD.subject_ref END;
  DELETE FROM discord_identities
   WHERE OLD.source = 'discord' AND discord_user_ref = OLD.subject_ref
     AND entitlement_installation_id IS OLD.installation_id;
  DELETE FROM qq_managed_entitlements WHERE OLD.source = 'qq' AND qq_subject_ref = OLD.subject_ref;
END;

INSERT INTO managed_entitlements (
  source, subject_ref, subject_version, installation_id, status, revoked, issue_ref, managed_credential_ref,
  budget_usd, reserved_at, creation_started_at, issued_at, expires_at, delivered_at, quarantined_at, hardware_hash,
  hardware_hash_salt_version, release_session_ref, release_token_hash, release_token_expires_at, response_claim_id,
  created_at, updated_at
)
SELECT source, subject_ref, subject_version, installation_id, status, revoked, issue_ref, managed_credential_ref,
       budget_usd, reserved_at, creation_started_at, issued_at, expires_at, delivered_at, quarantined_at, hardware_hash,
       hardware_hash_salt_version, release_session_ref, release_token_hash, release_token_expires_at, response_claim_id,
       created_at, updated_at
  FROM changed_old_entitlements;
