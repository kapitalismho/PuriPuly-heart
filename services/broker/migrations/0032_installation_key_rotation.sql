CREATE TABLE installation_key_rotations (
  installation_id TEXT PRIMARY KEY NOT NULL REFERENCES installations(installation_id) ON DELETE CASCADE,
  old_public_key TEXT NOT NULL UNIQUE CHECK (length(old_public_key) = 43),
  new_public_key TEXT NOT NULL UNIQUE CHECK (length(new_public_key) = 1760 AND substr(new_public_key, 1, 10) = 'ml-dsa-44:'),
  operation_id TEXT NOT NULL UNIQUE CHECK (length(operation_id) = 43),
  committed_at TEXT NOT NULL
) STRICT;

CREATE TABLE installation_rotation_nonces (
  installation_id TEXT NOT NULL REFERENCES installations(installation_id) ON DELETE CASCADE,
  nonce TEXT NOT NULL CHECK (length(nonce) = 43),
  expires_at TEXT NOT NULL,
  PRIMARY KEY (installation_id, nonce)
) STRICT;

CREATE INDEX idx_installation_rotation_nonces_expiry ON installation_rotation_nonces(expires_at);

CREATE TABLE installation_rotation_rate_limits (
  subject_key TEXT NOT NULL,
  window_started_at TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  request_count INTEGER NOT NULL CHECK (request_count > 0),
  ip_key_version INTEGER,
  ip_epoch TEXT,
  PRIMARY KEY (subject_key, window_started_at)
) STRICT;

CREATE INDEX idx_installation_rotation_rate_limits_expiry ON installation_rotation_rate_limits(expires_at);

CREATE INDEX idx_managed_operations_discord_unsettled_installation
  ON managed_operations(installation_id) WHERE issue_source = 'discord' AND state NOT IN ('ACTIVE', 'FAILED');

CREATE INDEX idx_managed_deliveries_discord_unsettled_installation
  ON managed_key_deliveries(installation_id) WHERE issue_source = 'discord' AND status IN ('pending', 'cleanup_required');

CREATE TABLE installation_issue_finalizations (
  installation_id TEXT PRIMARY KEY NOT NULL REFERENCES installations(installation_id) ON DELETE CASCADE,
  device_public_key TEXT NOT NULL,
  claim_id TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  managed_credential_ref TEXT UNIQUE,
  discord_user_ref TEXT,
  operation_id TEXT,
  attempt_index INTEGER,
  cleanup_token TEXT
) STRICT;

CREATE INDEX idx_installation_issue_finalizations_expiry ON installation_issue_finalizations(expires_at);

ALTER TABLE openrouter_entitlements ADD COLUMN discord_legacy_quarantined_at TEXT;
ALTER TABLE openrouter_entitlements ADD COLUMN discord_issue_session_hash TEXT;
ALTER TABLE openrouter_entitlements ADD COLUMN no_ack_response_claim_id TEXT;
