ALTER TABLE prompt_turns ADD COLUMN response_route TEXT CHECK (response_route IN ('terra', 'muse', 'muse-paid'));
UPDATE prompt_turns SET response_route = 'terra' WHERE response_model = 'gpt-5.6-terra';
ALTER TABLE prompt_turns DROP COLUMN response_model;

CREATE TABLE provider_cooldowns (
  scope TEXT PRIMARY KEY,
  until_ms INTEGER NOT NULL
);

CREATE TABLE provider_usage_daily (
  utc_date TEXT NOT NULL,
  model TEXT NOT NULL,
  served_model TEXT NOT NULL,
  attempts INTEGER NOT NULL,
  input_tokens INTEGER NOT NULL,
  output_tokens INTEGER NOT NULL,
  missing_usage_count INTEGER NOT NULL,
  cost_usd REAL NOT NULL,
  unknown_cost_count INTEGER NOT NULL,
  PRIMARY KEY (utc_date, model, served_model)
);
