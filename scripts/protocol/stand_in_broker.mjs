import { readdirSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const services = new URL('../../services/', import.meta.url);
const broker = createRequire(new URL('broker/package.json', services));
const wrangler = createRequire(broker.resolve('wrangler/package.json'));
const { build } = wrangler('esbuild');
const { Miniflare, Response: WorkerResponse, convertV4MiniflareOptions } = wrangler('miniflare');

const [vendors, relayToo] = process.argv.slice(2);
const TOKEN_SECRET = 'stand-in-token-secret-of-at-least-32-bytes';

const rawText = {
  name: 'raw-text',
  setup(building) {
    building.onResolve({ filter: /\?raw$/ }, ({ path, importer }) => ({
      path: resolve(dirname(importer), path.slice(0, -'?raw'.length)),
      namespace: 'raw-text',
    }));
    building.onLoad({ filter: /./, namespace: 'raw-text' }, ({ path }) => ({
      contents: readFileSync(path, 'utf8'),
      loader: 'text',
    }));
  },
};

async function outboundService(request) {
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
}

async function start(name, databases, bindings) {
  const settings = JSON.parse(readFileSync(new URL(`${name}/wrangler.jsonc`, services), 'utf8'));
  const bundle = await build({
    entryPoints: [fileURLToPath(new URL(`${name}/src/index.ts`, services))],
    bundle: true,
    format: 'esm',
    target: 'es2022',
    conditions: ['workerd', 'worker', 'browser'],
    plugins: [rawText],
    write: false,
  });
  const worker = new Miniflare(convertV4MiniflareOptions({
    modules: true,
    script: bundle.outputFiles[0].text,
    compatibilityDate: settings.compatibility_date,
    compatibilityFlags: settings.compatibility_flags,
    host: '127.0.0.1',
    port: 0,
    d1Databases: databases,
    bindings,
    outboundService,
  }));
  const database = await worker.getD1Database(databases[0]);
  const migrations = new URL(`${name}/migrations/`, services);
  for (const file of readdirSync(migrations).sort()) {
    const statements = readFileSync(new URL(file, migrations), 'utf8')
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
  return { worker, database, settings, port: Number((await worker.ready).port) };
}

const [keys, relay] = await Promise.all([
  start('broker', ['BROKER_DB', 'AGENT_USAGE_DB'], {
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
    PURI_TOKEN_SECRET: TOKEN_SECRET,
    PURI_IDENTITY_HMAC_SECRET: 'stand-in-identity-secret-of-32-bytes-or-more',
  }),
  relayToo === 'relay' && start('agent-relay', ['AGENT_USAGE_DB'], {
    AGENT_SERVICE_ENABLED: 'true',
    PHOTO_SERVICE_ENABLED: 'true',
    AGENT_MUSE_MODE: 'disabled',
    AGENT_DECISION_MODE: 'decider-only',
    OPENAI_API_KEY: 'stand-in-openai-key',
    PHOTO_OPENAI_API_KEY: 'stand-in-photo-key',
    OPENROUTER_API_KEY: 'stand-in-openrouter-key',
    PURI_TOKEN_SECRET: TOKEN_SECRET,
  }),
]);

await keys.database
  .prepare("UPDATE broker_config SET value = ? WHERE key = 'fingerprint_salt'")
  .bind(
    JSON.stringify({
      current: { version: 1, salt: 'stand-in-salt' },
      previous: null,
      rotated_at: null,
    }),
  )
  .run();

const jobs = await keys.worker.getWorker();
const everyMinute = setInterval(() => {
  for (const cron of keys.settings.triggers.crons) {
    jobs.scheduled({ cron }).catch((error) => console.error(error));
  }
}, 60_000);

console.log(JSON.stringify({ port: keys.port, ...(relay ? { relay: relay.port } : {}) }));
createInterface({ input: process.stdin }).on('line', async () => {
  await keys.database
    .prepare("UPDATE managed_key_deliveries SET expires_at = ? WHERE status = 'pending'")
    .bind(new Date(Date.now() - 1000).toISOString())
    .run();
  console.log('lapsed');
});
process.stdin.on('close', async () => {
  clearInterval(everyMinute);
  await Promise.all([keys, relay].filter(Boolean).map(({ worker }) => worker.dispose()));
  process.exit(0);
});
