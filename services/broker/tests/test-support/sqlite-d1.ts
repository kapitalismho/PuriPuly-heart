import { DatabaseSync, type StatementSync } from 'node:sqlite';
import { accountingDatabase } from '../../../agent-relay/tests/fixtures';

import { applyBrokerMigrations, createMigratedBrokerDatabase } from './migrations';
import {
  resolveNetworkIdentitySecrets,
  resolveRequestNetworkIdentity,
} from '../../src/network-identity';

type BindValue = string | number | bigint | null;

interface SqliteD1Hooks {
  beforeFirst?: (input: { sql: string; params: BindValue[] }) => Promise<void> | void;
  beforeRun?: (input: { sql: string; params: BindValue[] }) => Promise<void> | void;
  afterFirst?: (input: { sql: string; params: BindValue[]; row: unknown }) => Promise<void> | void;
  afterAll?: (input: { sql: string; params: BindValue[]; rows: unknown[] }) => Promise<void> | void;
}

class SqliteD1PreparedStatement {
  constructor(
    private readonly db: DatabaseSync,
    private readonly sql: string,
    private readonly params: BindValue[] = [],
    private readonly hooks: SqliteD1Hooks = {},
  ) {}

  bind(...params: BindValue[]): SqliteD1PreparedStatement {
    return new SqliteD1PreparedStatement(this.db, this.sql, params, this.hooks);
  }

  async first<T = Record<string, unknown>>(
    columnName?: string,
  ): Promise<T | null> {
    await this.hooks.beforeFirst?.({
      sql: this.sql,
      params: this.params,
    });

    const row = this.db.prepare(this.sql).get(...this.params) as
      | Record<string, unknown>
      | undefined;
    await this.hooks.afterFirst?.({ sql: this.sql, params: this.params, row });

    if (!row) {
      return null;
    }

    if (columnName) {
      return ((row[columnName] as T | undefined) ?? null) as T | null;
    }

    return row as T;
  }

  async run(): Promise<D1Result> {
    await this.hooks.beforeRun?.({
      sql: this.sql,
      params: this.params,
    });

    const statement = this.db.prepare(this.sql);
    const before = this.totalChanges();
    if (statement.columns().length > 0) {
      const read = await this.readAll(statement);
      const changes = this.totalChanges() - before;
      return { ...read, meta: { ...read.meta, changes, rows_written: changes } };
    }
    const result = statement.run(...this.params);
    const changes = this.totalChanges() - before;

    return {
      results: [],
      success: true,
      meta: {
        changed_db: false,
        changes,
        duration: 0,
        last_row_id: Number(result.lastInsertRowid),
        rows_read: 0,
        rows_written: changes,
        served_by: 'sqlite-test-double',
        size_after: 0,
      },
    };
  }

  private totalChanges(): number {
    return Number(this.db.prepare('SELECT total_changes() AS total').get()?.total);
  }

  async all<T = Record<string, unknown>>(): Promise<D1Result<T>> {
    return this.readAll(this.db.prepare(this.sql));
  }

  private async readAll<T>(statement: StatementSync): Promise<D1Result<T>> {
    const results = statement.all(...this.params) as T[];
    await this.hooks.afterAll?.({ sql: this.sql, params: this.params, rows: results });

    return {
      success: true,
      results,
      meta: {
        changed_db: false,
        changes: 0,
        duration: 0,
        last_row_id: 0,
        rows_read: results.length,
        rows_written: 0,
        served_by: 'sqlite-test-double',
        size_after: 0,
      },
    };
  }
}

class SqliteD1Database {
  private last: Promise<unknown> = Promise.resolve();

  constructor(
    private readonly db: DatabaseSync,
    private readonly hooks: SqliteD1Hooks = {},
  ) {}

  prepare(sql: string): SqliteD1PreparedStatement {
    return new SqliteD1PreparedStatement(this.db, sql, [], this.hooks);
  }

  batch(statements: SqliteD1PreparedStatement[]): Promise<D1Result[]> {
    const run = this.last.then(() => this.runBatch(statements));
    this.last = run.catch((): void => undefined);
    return run;
  }

  private async runBatch(statements: SqliteD1PreparedStatement[]): Promise<D1Result[]> {
    const results: D1Result[] = [];

    this.db.exec('BEGIN');
    try {
      for (const statement of statements) {
        results.push(await statement.run());
      }
      this.db.exec('COMMIT');
      return results;
    } catch (error) {
      this.db.exec('ROLLBACK');
      throw error;
    }
  }
}

export interface TestBrokerEnv extends Record<string, unknown> {
  BROKER_DB: D1Database;
  AGENT_USAGE_DB: D1Database;
  OPENROUTER_MANAGEMENT_API_KEY: string;
  OPENROUTER_MANAGED_GUARDRAIL_ID: string;
  OPENROUTER_MANAGED_USER_HMAC_SECRET: string;
  DISCORD_CLIENT_ID: string;
  DISCORD_CLIENT_SECRET: string;
  DISCORD_REDIRECT_URI_ALLOWLIST: string;
  DISCORD_USER_REF_SECRET: string;
  DISCORD_IMMEDIATE_ALERT_WEBHOOK_URL: string;
  DISCORD_DAILY_REPORT_WEBHOOK_URL: string;
  QQ_AUTH_HMAC_PSK: string;
  TELEMETRY_SUBJECT_HMAC_SECRET: string;
  NETWORK_IDENTITY_HMAC_SECRET: string;
  NETWORK_IDENTITY_HMAC_SECRET_PREVIOUS: string;
  NETWORK_IDENTITY_HMAC_KEY_VERSION: string;
  NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS?: string;
  __db: DatabaseSync;
  __usageDb: DatabaseSync;
}

export function createTestBrokerEnv(options: SqliteD1Hooks & { throughMigration?: string; skipMigrations?: readonly string[] } = {}): TestBrokerEnv {
  let db: DatabaseSync;
  if (options.throughMigration || options.skipMigrations) {
    db = new DatabaseSync(':memory:');
    applyBrokerMigrations(db, { through: options.throughMigration, skip: options.skipMigrations });
  } else {
    db = createMigratedBrokerDatabase();
  }
  db.prepare('UPDATE broker_config SET value = ? WHERE key = ?').run(
    JSON.stringify({
      current: {
        version: 7,
        salt: 'shared-server-fingerprint-salt',
      },
      previous: null,
      rotated_at: null,
    }),
    'fingerprint_salt',
  );

  const usage = accountingDatabase();
  return {
    BROKER_DB: new SqliteD1Database(db, options) as unknown as D1Database,
    AGENT_USAGE_DB: usage.db,
    OPENROUTER_MANAGEMENT_API_KEY: 'test-management-api-key',
    OPENROUTER_MANAGED_GUARDRAIL_ID: 'test-managed-guardrail-id',
    OPENROUTER_MANAGED_USER_HMAC_SECRET: 'test-managed-user-hmac-secret',
    DISCORD_CLIENT_ID: 'test-discord-client-id',
    DISCORD_CLIENT_SECRET: 'test-discord-client-secret',
    DISCORD_REDIRECT_URI_ALLOWLIST:
      'http://127.0.0.1:62187/discord/callback,http://127.0.0.1:62188/discord/callback,http://127.0.0.1:62189/discord/callback',
    DISCORD_USER_REF_SECRET: 'test-discord-user-ref-secret',
    DISCORD_IMMEDIATE_ALERT_WEBHOOK_URL: 'https://discord.test/immediate-alert',
    DISCORD_DAILY_REPORT_WEBHOOK_URL: 'https://discord.test/daily-report',
    QQ_AUTH_HMAC_PSK: 'test-qq-auth-hmac-psk',
    TELEMETRY_SUBJECT_HMAC_SECRET: 'test-telemetry-subject-hmac-secret',
    NETWORK_IDENTITY_HMAC_SECRET: 'test-network-identity-hmac-secret',
    NETWORK_IDENTITY_HMAC_SECRET_PREVIOUS: '',
    NETWORK_IDENTITY_HMAC_KEY_VERSION: '1',
    __db: db,
    __usageDb: usage.sqlite,
  };
}

export function insertEntitlement(
  env: TestBrokerEnv,
  input: {
    installation_id: string;
    status: 'pending_release' | 'active' | 'expired' | 'revoked';
    budget_usd: number;
    managed_credential_ref?: string | null;
    issued_at?: string | null;
    expires_at?: string | null;
    release_session_ref?: string | null;
    release_token_hash?: string | null;
    release_token_expires_at?: string | null;
    verified_hardware_hash?: string | null;
    verified_hardware_hash_salt_version?: number | null;
    discord_user_ref?: string | null;
    discord_issue_status?: 'issuing' | 'delivery_pending' | 'active' | 'failed' | 'cleanup_required' | null;
    discord_issue_reserved_at?: string | null;
    discord_issue_delivered_at?: string | null;
  },
): void {
  env.__db
    .prepare(
      `INSERT INTO openrouter_entitlements (
          installation_id,
          status,
          budget_usd,
          managed_credential_ref,
          issued_at,
          expires_at,
          release_session_ref,
          release_token_hash,
          release_token_expires_at,
          verified_hardware_hash,
          verified_hardware_hash_salt_version,
          discord_user_ref,
          discord_issue_status,
          discord_issue_reserved_at,
          discord_issue_delivered_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    )
    .run(
      input.installation_id,
      input.status,
      input.budget_usd,
      input.managed_credential_ref ?? null,
      input.issued_at ?? null,
      input.expires_at ?? null,
      input.release_session_ref ?? null,
      input.release_token_hash ?? null,
      input.release_token_expires_at ?? null,
      input.verified_hardware_hash ?? null,
      input.verified_hardware_hash_salt_version ?? null,
      input.discord_user_ref ?? null,
      input.discord_issue_status ?? null,
      input.discord_issue_reserved_at ?? null,
      input.discord_issue_delivered_at ?? null,
    );
}

export async function seedRequestEvent(
  env: TestBrokerEnv,
  input: { endpoint: string; ip?: string | null; installationId?: string | null; observedAt: string },
): Promise<void> {
  const identity = input.ip
    ? await resolveRequestNetworkIdentity(
        input.ip,
        {
          current: env.NETWORK_IDENTITY_HMAC_SECRET,
          previous: null,
          previousVersion: null,
          currentVersion: 1,
        },
        new Date(input.observedAt),
      )
    : null;
  env.__db
    .prepare(
      `INSERT INTO broker_request_events (
          endpoint, ip_digest, ip_key_version, ip_epoch, installation_id, observed_at
        ) VALUES (?, ?, ?, ?, ?, ?)`,
    )
    .run(
      input.endpoint,
      identity?.digest ?? null,
      identity?.keyVersion ?? null,
      identity?.epoch ?? null,
      input.installationId ?? null,
      input.observedAt,
    );
}

export function testNetworkIdentitySecrets(env: TestBrokerEnv): {
  current: string;
  previous: string | null;
  previousVersion: number | null;
  currentVersion: number;
} {
  return (
    resolveNetworkIdentitySecrets(env as unknown as Record<string, unknown>) ?? {
      current: '',
      previous: null,
      previousVersion: null,
      currentVersion: 1,
    }
  );
}
