CREATE TABLE provider_missing_usage_daily (
  utc_date TEXT NOT NULL,
  model TEXT NOT NULL,
  outcome TEXT NOT NULL CHECK (outcome IN ('provider_error', 'network_error', 'timeout', 'aborted',
    'invalid_response', 'interrupted', 'no_usage')),
  attempts INTEGER NOT NULL,
  PRIMARY KEY (utc_date, model, outcome)
);
