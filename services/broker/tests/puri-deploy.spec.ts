import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { afterEach, describe, expect, it } from 'vitest';

const script = fileURLToPath(new URL('../scripts/manage-puri-secrets.mjs', import.meta.url));
const tempDirs: string[] = [];
const token = 'puri-deploy-token-000000000000000000';
const identity = 'puri-deploy-identity-000000000000000';

afterEach(() => {
  for (const dir of tempDirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function run(args: string[], tokenSecret: string, identitySecret: string) {
  const dir = mkdtempSync(join(tmpdir(), 'puri-broker-deploy-'));
  tempDirs.push(dir);
  const log = join(dir, 'calls.jsonl');
  const boundary = join(dir, 'pnpm-boundary.mjs');
  writeFileSync(boundary, `
import childProcess from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import { appendFileSync } from 'node:fs';
childProcess.spawnSync = (command, args, options) => {
  if (command !== 'pnpm') throw new Error('Unexpected subprocess');
  appendFileSync(process.env.PURI_TEST_LOG, JSON.stringify({ args, input: options.input }) + '\\n');
  return { status: 0, stdout: '', stderr: '' };
};
syncBuiltinESMExports();
`);
  const { status, stdout, stderr } = spawnSync(process.execPath, ['--import', pathToFileURL(boundary).href, script, ...args], {
    encoding: 'utf8',
    env: {
      ...process.env, PURI_TOKEN_SECRET_PRODUCTION: tokenSecret, PURI_IDENTITY_HMAC_SECRET_PRODUCTION: identitySecret, PURI_TEST_LOG: log,
    },
  });
  return { status, output: stdout + stderr, calls: existsSync(log) ? readFileSync(log, 'utf8').trim().split('\n').map((line) => JSON.parse(line)) : [] };
}

const upload = ['--config', 'synthetic.jsonc'];

describe('Puri secrets upload', () => {
  it('sends a valid pair through stdin only, and nothing when no secret is given', () => {
    expect(run(upload, token, identity)).toEqual({
      status: 0, output: '',
      calls: [{
        args: ['exec', 'wrangler', 'secret', 'bulk', '--config', 'synthetic.jsonc'],
        input: JSON.stringify({ PURI_TOKEN_SECRET: token, PURI_IDENTITY_HMAC_SECRET: identity }),
      }],
    });
    expect(run(upload, '', '')).toEqual({ status: 0, output: '', calls: [] });
    expect(run(['--validate'], '한'.repeat(11), identity)).toMatchObject({ status: 0, calls: [] });
  });

  it.each([[token, ''], ['', identity], [token, 'short'], ['short', identity], [token, token]])(
    'rejects the pair %s, %s without showing it',
    (tokenSecret, identitySecret) => {
      for (const args of [upload, ['--validate']]) {
        const { status, output, calls } = run(args, tokenSecret, identitySecret);
        expect(status).not.toBe(0);
        expect(calls).toEqual([]);
        expect(output).not.toContain(token);
        expect(output).not.toContain(identity);
      }
    },
  );
});
