CREATE TABLE issuance_checks (
  version_id TEXT NOT NULL CHECK (length(version_id) > 0),
  source TEXT NOT NULL CHECK (source IN ('discord', 'qq')),
  installation_id TEXT,
  operation_id TEXT,
  resume_token TEXT,
  subject_ref TEXT,
  requested_at TEXT NOT NULL,
  claimed_at TEXT,
  issued_at TEXT,
  issue_result TEXT,
  issue_ms INTEGER,
  removal_requested_at TEXT,
  removal_tried_at TEXT,
  key_absent_at TEXT,
  removed_at TEXT,
  PRIMARY KEY (version_id, source)
) STRICT;

CREATE INDEX idx_issuance_checks_unremoved
  ON issuance_checks(requested_at)
  WHERE removed_at IS NULL;
