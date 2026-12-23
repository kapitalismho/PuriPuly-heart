import { readdirSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const services = new URL('../../services/', import.meta.url);
const broker = createRequire(new URL('broker/package.json', services));
const wrangler = createRequire(broker.resolve('wrangler/package.json'));
const { build } = wrangler('esbuild');
const { Miniflare, Response: WorkerResponse, convertV4MiniflareOptions } = wrangler('miniflare');

const [vendors] = process.argv.slice(2);
const wranglerSettings = JSON.parse(
  readFileSync(new URL('broker/wrangler.jsonc', services), 'utf8'),
);
const bundle = await build({
  entryPoints: [fileURLToPath(new URL('broker/src/index.ts', services))],
  bundle: true,
  format: 'esm',
  target: 'es2022',
  conditions: ['workerd', 'worker', 'browser'],
  write: false,
});

const options = convertV4MiniflareOptions({
  modules: true,
  script: bundle.outputFiles[0].text,
  compatibilityDate: wranglerSettings.compatibility_date,
  compatibilityFlags: wranglerSettings.compatibility_flags,
  host: '127.0.0.1',
  port: 0,
  d1Databases: ['BROKER_DB', 'AGENT_USAGE_DB'],
  bindings: {
    OPENROUTER_MANAGEMENT_API_KEY: 'stand-in-management-key',
    OPENROUTER_MANAGED_GUARDRAIL_ID: 'stand-in-guardrail',
    OPENROUTER_MANAGED_USER_HMAC_SECRET: 'stand-in-user-secret',
    DISCORD_CLIENT_ID: 'stand-in-discord-client',
    DISCORD_CLIENT_SECRET: 'stand-in-discord-secret',
    DISCORD_REDIRECT_URI_ALLOWLIST: [62187, 62188, 62189]
      .map((port) => `http://127.0.0.1:${port}/discord/callback`)
      .join(','),
    DISCORD_USER_REF_SECRET: 'stand-in-discord-reference',
    DISCORD_IMMEDIATE_ALERT_WEBHOOK_URL: 'https://discord.com/api/webhooks/stand-in',
    DISCORD_DAILY_REPORT_WEBHOOK_URL: 'https://discord.com/api/webhooks/stand-in',
    QQ_AUTH_HMAC_PSK: 'stand-in-qq-secret',
    TELEMETRY_SUBJECT_HMAC_SECRET: 'stand-in-telemetry-secret',
    NETWORK_IDENTITY_HMAC_SECRET: 'stand-in-network-secret',
    NETWORK_IDENTITY_HMAC_KEY_VERSION: '1',
  },
  async outboundService(request) {
    const asked = new URL(request.url);
    const headers = new Headers(request.headers);
    headers.set('x-stand-in-host', asked.host);
    headers.delete('host');
    headers.delete('content-length');
    const body = ['GET', 'HEAD'].includes(request.method) ? undefined : await request.text();
    const answer = await fetch(`${vendors}${asked.pathname}${asked.search}`, {
      method: request.method,
      headers,
      body,
    });
    return new WorkerResponse(await answer.text(), {
      status: answer.status,
      headers: { 'content-type': answer.headers.get('content-type') ?? 'application/json' },
    });
  },
});
const worker = new Miniflare(options);

const database = await worker.getD1Database('BROKER_DB');
const migrations = new URL('broker/migrations/', services);
for (const name of readdirSync(migrations).sort()) {
  const statements = readFileSync(new URL(name, migrations), 'utf8')
    .replace(/^\s*--.*$/gmu, '')
    .split(/;\s*$/mu)
    .reduce((parts, part) => {
      const open = parts.at(-1);
      if (open && /\bCREATE\s+TRIGGER\b/iu.test(open) && !/\bEND\s*$/iu.test(open)) {
        parts[parts.length - 1] = `${open};\n${part}`;
      } else {
        parts.push(part);
      }
      return parts;
    }, [])
    .filter((statement) => statement.trim());
  await database.batch(statements.map((statement) => database.prepare(statement)));
}
await database
  .prepare("UPDATE broker_config SET value = ? WHERE key = 'fingerprint_salt'")
  .bind(
    JSON.stringify({
      current: { version: 1, salt: 'stand-in-salt' },
      previous: null,
      rotated_at: null,
    }),
  )
  .run();

const { triggers } = wranglerSettings;
const jobs = await worker.getWorker();
const everyMinute = setInterval(() => {
  for (const cron of triggers.crons) {
    jobs.scheduled({ cron }).catch((error) => console.error(error));
  }
}, 60_000);

console.log(JSON.stringify({ port: Number((await worker.ready).port) }));
process.stdin.on('close', async () => {
  clearInterval(everyMinute);
  await worker.dispose();
  process.exit(0);
});
process.stdin.resume();
