import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

export type Row = Record<string, string | number | null>;

const run = promisify(execFile);

export async function queryProductionBroker(sql: string): Promise<Row[]> {
  const { stdout } = await run('pnpm', [
    'exec', 'wrangler', 'd1', 'execute', 'puripuly-heart-broker',
    '--remote', '--config', 'wrangler.production.jsonc', '--command', sql, '--json',
  ]).catch(() => {
    throw new Error('A production Broker database query failed.');
  });
  return JSON.parse(stdout)[0].results;
}

export function sqlText(value: string): string {
  return `'${value.replaceAll("'", "''")}'`;
}
