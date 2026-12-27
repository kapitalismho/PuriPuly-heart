CREATE TABLE locked_account_runs (
  run_id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind IN ('inspect', 'release')),
  digest TEXT,
  requested_at TEXT NOT NULL,
  claimed_at TEXT,
  finished_at TEXT,
  result TEXT CHECK (result IS NULL OR json_valid(result)),
  CHECK (kind = 'inspect' OR digest IS NOT NULL)
) STRICT;

CREATE INDEX idx_locked_account_runs_unfinished
  ON locked_account_runs(run_id)
  WHERE finished_at IS NULL;

CREATE TABLE locked_accounts (
  subject_ref TEXT PRIMARY KEY,
  installation_id TEXT,
  tracked INTEGER NOT NULL CHECK (tracked IN (0, 1)),
  verdict TEXT NOT NULL CHECK (verdict IN ('no_key', 'unused', 'used', 'undetermined')),
  reason TEXT,
  key_hash TEXT,
  key_usage_usd REAL,
  key_last_used_at TEXT,
  fingerprint TEXT NOT NULL,
  outcome TEXT,
  settled_at TEXT
) STRICT;
