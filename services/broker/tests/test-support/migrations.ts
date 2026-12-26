import { readdirSync, readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';

const MIGRATIONS_DIR = new URL('../../migrations/', import.meta.url);

export const BROKER_MIGRATION_FILENAMES = readdirSync(MIGRATIONS_DIR)
  .filter((name: string) => name.endsWith('.sql'))
  .sort();

export function readBrokerMigrationSql(fileName: string): string {
  return readFileSync(new URL(fileName, MIGRATIONS_DIR), 'utf8');
}

export function applyBrokerMigrations(
  db: DatabaseSync,
  options: {
    through?: string;
    after?: string;
    skip?: readonly string[];
  } = {},
): void {
  const startIndex = options.after
    ? BROKER_MIGRATION_FILENAMES.indexOf(options.after) + 1
    : 0;
  const endIndex = options.through
    ? BROKER_MIGRATION_FILENAMES.indexOf(options.through) + 1
    : BROKER_MIGRATION_FILENAMES.length;

  if (options.after && startIndex === 0) {
    throw new Error(`unknown migration: ${options.after}`);
  }

  if (options.through && endIndex === 0) {
    throw new Error(`unknown migration: ${options.through}`);
  }

  for (const fileName of BROKER_MIGRATION_FILENAMES.slice(startIndex, endIndex)) {
    if (options.skip?.includes(fileName)) continue;
    db.exec(readBrokerMigrationSql(fileName));
  }
}

let migratedDatabaseSql: string | undefined;

export function createMigratedBrokerDatabase(): DatabaseSync {
  migratedDatabaseSql ??= dumpMigratedDatabase();
  const db = new DatabaseSync(':memory:');
  db.exec(migratedDatabaseSql);
  return db;
}

function dumpMigratedDatabase(): string {
  const db = new DatabaseSync(':memory:');
  try {
    applyBrokerMigrations(db);
    const schema = db
      .prepare("SELECT type, name, sql FROM sqlite_schema WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' ORDER BY rowid")
      .all() as Array<{ type: string; name: string; sql: string }>;
    const tables = schema.filter(({ type }) => type === 'table');
    const rows = [...tables.map(({ name }) => name), 'sqlite_sequence'].flatMap((table) => {
      const values = db.prepare('SELECT name FROM pragma_table_info(?)').all(table)
        .map(({ name }) => `quote("${name}")`)
        .join(" || ', ' || ");
      return db.prepare(`SELECT 'INSERT INTO "${table}" VALUES (' || ${values} || ')' AS sql FROM "${table}"`)
        .all() as Array<{ sql: string }>;
    });
    const statements = [...tables, ...rows, ...schema.filter(({ type }) => type !== 'table')];
    return ['BEGIN', ...statements.map(({ sql }) => sql), 'COMMIT'].join(';\n');
  } finally {
    db.close();
  }
}
