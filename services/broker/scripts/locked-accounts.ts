import { resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';

import { queryProductionBroker, sqlText } from './production-d1.ts';

const POLL_MS = 10_000;
const MAX_POLLS = 120;

async function runLockedAccounts(kind: string | undefined, digest: string | undefined): Promise<void> {
  if (kind !== 'inspect' && kind !== 'release') throw new Error('Use inspect or release.');
  if (kind === 'release' && !/^[A-Za-z0-9_-]{43}$/u.test(digest ?? '')) {
    throw new Error('release needs the digest printed by the inspection.');
  }
  const [{ run_id: runId }] = await queryProductionBroker(
    `INSERT INTO locked_account_runs (kind, digest, requested_at) VALUES ('${kind}', ${kind === 'release' ? sqlText(digest!) : 'NULL'}, ${sqlText(new Date().toISOString())}) RETURNING run_id`,
  );
  for (let poll = 0; poll < MAX_POLLS; poll += 1) {
    await sleep(POLL_MS);
    const [run] = await queryProductionBroker(
      `SELECT digest, finished_at, result FROM locked_account_runs WHERE run_id = ${runId}`,
    );
    if (run.finished_at === null) continue;
    console.log(JSON.stringify(JSON.parse(String(run.result)), null, 2));
    if (kind === 'inspect') console.log(`Digest for release: ${run.digest}`);
    if (JSON.parse(String(run.result)).refused) process.exitCode = 1;
    return;
  }
  throw new Error('The deployed Broker has not finished this run yet.');
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  await runLockedAccounts(process.argv[2], process.env.RELEASE_DIGEST);
}
