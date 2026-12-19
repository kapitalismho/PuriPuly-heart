import { execFileSync } from 'node:child_process';
import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { isAbsolute, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { isExactOrigin, relayDeployment, requireAccountId, requireLegacyOrigin } from '../../worker-deployment.mjs';
import { configureSupportStorage } from './support-storage.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const checkout = fileURLToPath(new URL('../../../', import.meta.url));
export const workerName = relayDeployment.workerName;
export const confirmation = `deploy ${workerName} from dev`;
const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const chatRouteMigration = '0009_chatbot_providers.sql';
const preCutoverChatLeaseMs = 6 * 60_000;
const requiredColumns = {
  usage_daily: ['installation_hash', 'utc_date', 'uncached_input_tokens', 'cache_read_tokens', 'cache_write_tokens',
    'decisions_output_tokens', 'responses_output_tokens', 'decisions_calls', 'responses_calls', 'missing_usage_count', 'cost_usd'],
  support_daily: ['installation_hash', 'utc_date', 'reports'],
  prompt_turns: ['installation_hash', 'turn_id', 'utc_date', 'expires_at', 'model_admissions', 'classifier_admitted', 'response_route'],
  terra_daily: ['utc_date', 'tokens'],
  provider_cooldowns: ['scope', 'until_ms'],
  provider_usage_daily: ['utc_date', 'model', 'served_model', 'attempts', 'input_tokens', 'output_tokens',
    'missing_usage_count', 'cost_usd', 'unknown_cost_count'],
  provider_missing_usage_daily: ['utc_date', 'model', 'outcome', 'attempts'],
  request_slots: ['installation_hash', 'slot', 'owner', 'turn_id', 'classification', 'expires_at'],
  protocol_daily: ['installation_hash', 'utc_date', 'agent_protocol', 'requests'],
  photo_admissions: ['installation_hash', 'request_id', 'period_start', 'requested_at', 'owner', 'expires_at', 'settled',
    'uncached_input_tokens', 'cache_read_tokens', 'cache_write_tokens', 'output_tokens', 'missing_usage', 'cost_usd'],
};

function required(env, name) {
  if (typeof env[name] !== 'string' || !env[name].trim()) throw new Error(`${name} is required.`);
  return env[name];
}

export function deploymentOrigin(value) {
  for (const origin of [relayDeployment.origin, relayDeployment.legacyOrigin]) {
    if (isExactOrigin(value, origin)) return origin;
  }
  throw new Error(`Relay deployment smoke requires ${relayDeployment.origin} or ${relayDeployment.legacyOrigin}.`);
}

export function guardDeployment(env, head) {
  if (env.GITHUB_EVENT_NAME !== 'workflow_dispatch' || env.GITHUB_REF !== 'refs/heads/dev') {
    throw new Error('Deploy only by workflow_dispatch from refs/heads/dev.');
  }
  if (env.CONFIRM_PRODUCTION_DEPLOY !== confirmation) throw new Error('Production deployment confirmation does not match.');
  const reviewed = env.REVIEWED_COMMIT;
  if (!/^[0-9a-f]{40}$/.test(reviewed ?? '') || reviewed !== env.GITHUB_SHA || reviewed !== head) {
    throw new Error('Reviewed commit, dispatch commit and checked-out HEAD must be the same full lowercase SHA.');
  }
  for (const name of ['AGENT_SERVICE_ENABLED', 'SUPPORT_REPORTS_ENABLED']) {
    if (!['true', 'false'].includes(env[name])) throw new Error(`${name} must explicitly be true or false.`);
  }
  if (!['', undefined, 'true', 'false'].includes(env.PHOTO_SERVICE_ENABLED)) throw new Error('PHOTO_SERVICE_ENABLED must be true or false when set.');
  if (![undefined, '', 'false', 'true'].includes(env.APPLY_MIGRATIONS)) throw new Error('APPLY_MIGRATIONS must be empty, false or true.');
  requireLegacyOrigin(env, relayDeployment);
}

export async function prepareDeployment({ env, directory, fetcher = fetch }) {
  const account = requireAccountId(env.CLOUDFLARE_ACCOUNT_ID);
  required(env, 'CLOUDFLARE_API_TOKEN');
  const database = required(env, 'AGENT_USAGE_D1_DATABASE_ID_PRODUCTION');
  const brokerDatabase = required(env, 'BROKER_D1_DATABASE_ID_PRODUCTION');
  if (!uuid.test(database) || !uuid.test(brokerDatabase) || database.toLowerCase() === brokerDatabase.toLowerCase()
    || /^0{8}-0{4}-0{4}-0{4}-0{12}$/.test(database)) {
    throw new Error('A real dedicated relay D1 UUID, distinct from broker D1, is required.');
  }
  for (const name of ['AGENT_SERVICE_ENABLED', 'SUPPORT_REPORTS_ENABLED']) {
    if (!['true', 'false'].includes(env[name])) throw new Error(`${name} must explicitly be true or false.`);
  }
  if (!['', undefined, 'true', 'false'].includes(env.PHOTO_SERVICE_ENABLED)) throw new Error('PHOTO_SERVICE_ENABLED must be true or false when set.');
  requireLegacyOrigin(env, relayDeployment);
  const token = required(env, 'PURI_TOKEN_SECRET_PRODUCTION');
  if (Buffer.byteLength(token, 'utf8') < 32) throw new Error('PURI_TOKEN_SECRET_PRODUCTION must contain at least 32 UTF-8 bytes and match broker.');
  const config = JSON.parse(await readFile(resolve(root, 'wrangler.jsonc'), 'utf8'));
  const museMode = env.AGENT_MUSE_MODE || config.vars.AGENT_MUSE_MODE;
  if (!['qualified', 'disabled'].includes(museMode)) throw new Error('Canonical AGENT_MUSE_MODE must be qualified or disabled.');
  // Without a declared tier every Google classification is counted as unknown cost.
  if (!['free', 'paid'].includes(config.vars.GEMINI_DECISION_TIER)) {
    throw new Error('Checked-in GEMINI_DECISION_TIER must be free or paid to match the Google project billing.');
  }
  if (config.name !== workerName || config.d1_databases?.length !== 1
    || config.d1_databases[0].binding !== 'AGENT_USAGE_DB'
    || config.d1_databases[0].database_id !== 'REQUIRED_AT_DEPLOY_TIME'
    || config.r2_buckets?.length !== 1 || config.r2_buckets[0].binding !== 'SUPPORT_REPORTS') {
    throw new Error('Checked-in relay configuration must keep the canonical Worker and dedicated storage bindings.');
  }
  const destination = resolve(directory);
  const within = relative(checkout, destination);
  if (within !== '..' && !within.startsWith(`..${sep}`) && !isAbsolute(within)) throw new Error('Deployment output must be outside the checkout.');
  if (env.SUPPORT_REPORTS_ENABLED === 'true') {
    await configureSupportStorage({ mode: 'verify', bucket: config.r2_buckets[0].bucket_name,
      account, token: env.CLOUDFLARE_API_TOKEN, fetcher });
  } else {
    delete config.r2_buckets;
  }
  config.account_id = account;
  config.workers_dev = true;
  config.preview_urls = false;
  config.routes = [relayDeployment.route];
  config.observability = { enabled: false };
  config.main = resolve(root, config.main);
  config.d1_databases[0].database_id = database;
  config.d1_databases[0].migrations_dir = resolve(root, 'migrations');
  config.vars.AGENT_SERVICE_ENABLED = env.AGENT_SERVICE_ENABLED;
  config.vars.AGENT_MUSE_MODE = museMode;
  config.vars.SUPPORT_REPORTS_ENABLED = env.SUPPORT_REPORTS_ENABLED;
  config.vars.PHOTO_SERVICE_ENABLED = env.PHOTO_SERVICE_ENABLED || 'false';
  if (env.PHOTO_POLICY) config.vars.PHOTO_POLICY = env.PHOTO_POLICY;
  config.secrets.required = [
    'PURI_TOKEN_SECRET',
    ...(env.AGENT_SERVICE_ENABLED === 'true' ? ['OPENAI_API_KEY', 'GEMINI_DECISION_API_KEY', 'OPENROUTER_API_KEY'] : []),
    ...(env.PHOTO_SERVICE_ENABLED === 'true' ? ['PHOTO_OPENAI_API_KEY'] : []),
  ];
  await mkdir(destination, { recursive: true, mode: 0o700 });
  await writeFile(resolve(destination, 'wrangler.json'), `${JSON.stringify(config, null, 2)}\n`, { flag: 'wx', mode: 0o600 });
}

function resultRows(payload) {
  if (!Array.isArray(payload) || payload.length !== 1 || payload[0]?.success !== true || !Array.isArray(payload[0].results)) {
    throw new Error('Expected exactly one successful Wrangler query result.');
  }
  return payload[0].results;
}

export async function verifyChatCutover(env, payload, fetcher = fetch) {
  if (env.AGENT_SERVICE_ENABLED !== 'false') throw new Error('Keep candidate chat stopped during the route cutover.');
  const rows = resultRows(payload);
  if (rows.length !== 1 || rows[0]?.drained !== 1) throw new Error('Relay chat admissions have not drained.');
  const base = `https://api.cloudflare.com/client/v4/accounts/${requireAccountId(env.CLOUDFLARE_ACCOUNT_ID)}/workers/scripts/${workerName}`;
  const headers = { authorization: `Bearer ${required(env, 'CLOUDFLARE_API_TOKEN')}` };
  async function metadata(path) {
    const response = await fetcher(`${base}/${path}`, {
      method: 'GET', headers, redirect: 'error', signal: AbortSignal.timeout(10_000),
    });
    const body = response.ok ? await response.json() : null;
    if (body?.success !== true || !body.result) throw new Error('Cannot verify serving Relay deployment metadata.');
    return body.result;
  }
  const { deployments } = await metadata('deployments');
  const active = Array.isArray(deployments) && deployments[0];
  const traffic = active?.versions;
  if (active?.strategy !== 'percentage' || !Array.isArray(traffic) || traffic.length !== 1
    || traffic[0]?.percentage !== 100 || !uuid.test(traffic[0]?.version_id)) {
    throw new Error('Cutover requires a single serving Relay version at 100% of traffic.');
  }
  if (typeof active.created_on !== 'string' || !/^\d{4}-\d\d-\d\dT/.test(active.created_on)
    || !(Date.parse(active.created_on) <= Date.now() - preCutoverChatLeaseMs)) {
    throw new Error('The stopped Relay deployment must serve for at least six minutes before cutover.');
  }
  const version = await metadata(`versions/${traffic[0].version_id}`);
  const bindings = version.resources?.bindings;
  if (version.id !== traffic[0].version_id || !Array.isArray(bindings)) throw new Error('Cannot verify serving Relay version bindings.');
  const chat = bindings.filter((binding) => binding?.name === 'AGENT_SERVICE_ENABLED');
  const database = bindings.filter((binding) => binding?.name === 'AGENT_USAGE_DB');
  if (chat.length !== 1 || chat[0].type !== 'plain_text' || chat[0].text !== 'false'
    || database.length !== 1 || database[0].type !== 'd1'
    || database[0].id !== required(env, 'AGENT_USAGE_D1_DATABASE_ID_PRODUCTION')) {
    throw new Error('The serving Relay version must explicitly stop chat and bind the cutover database.');
  }
}

export async function verifyDeploymentSchema({ payload, initializedOnly = false, applyingMigrations = false }) {
  const applied = new Set();
  const columns = new Map();
  for (const row of resultRows(payload)) {
    if (!row || !['migration', 'column'].includes(row.kind) || typeof row.name !== 'string' || !row.name
      || typeof row.table_name !== 'string' || (row.kind === 'migration' ? row.table_name !== '' : !row.table_name)) {
      throw new Error('Malformed Wrangler schema row.');
    }
    if (row.kind === 'migration') {
      applied.add(row.name);
    } else {
      if (!columns.has(row.table_name)) columns.set(row.table_name, new Set());
      columns.get(row.table_name).add(row.name);
    }
  }
  const migrations = initializedOnly ? ['0001_usage_daily.sql']
    : (await readdir(resolve(root, 'migrations'))).filter((name) => name.endsWith('.sql')).sort();
  for (const name of migrations) {
    if (!applied.has(name)) throw new Error(`Relay database is missing migration ${name}.`);
  }
  for (const [table, names] of Object.entries(requiredColumns)) {
    if (initializedOnly && table !== 'usage_daily') continue;
    for (const name of names) {
      if (!columns.get(table)?.has(name)) throw new Error(`Relay database is missing required column ${table}.${name}.`);
    }
  }
  if (!initializedOnly && columns.get('prompt_turns')?.has('response_model')) {
    throw new Error('Legacy response_model must be absent from the cutover schema.');
  }
  const cutover = initializedOnly && applyingMigrations && !applied.has(chatRouteMigration);
  if (cutover && (!applied.has('0004_request_admission.sql')
    || !['slot', 'expires_at'].every((name) => columns.get('request_slots')?.has(name)))) {
    throw new Error('Route cutover requires migration 0004 and its request slots; stage earlier migrations separately.');
  }
  return cutover;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try {
    const [mode, target, ...extra] = process.argv.slice(2);
    if (extra.length || !['guard', 'prepare', 'initialized', 'schema', 'cutover'].includes(mode)
      || (mode === 'guard' ? target !== undefined : !target)) {
      throw new Error('Use guard | prepare <external directory> | initialized <schema-json-file> | schema <schema-json-file> | cutover <drain-json-file>.');
    }
    if (mode === 'guard') guardDeployment(process.env, execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim());
    if (mode === 'prepare') await prepareDeployment({ env: process.env, directory: target });
    let message = `Relay deployment ${mode} completed.`;
    if (mode === 'cutover') await verifyChatCutover(process.env, JSON.parse(await readFile(target, 'utf8')));
    if (mode === 'initialized' || mode === 'schema') {
      const cutover = await verifyDeploymentSchema({ payload: JSON.parse(await readFile(target, 'utf8')),
        initializedOnly: mode === 'initialized', applyingMigrations: process.env.APPLY_MIGRATIONS === 'true' });
      if (mode === 'initialized') message = `RELAY_CHAT_CUTOVER=${cutover}`;
    }
    console.log(message);
  } catch (error) {
    console.error(error instanceof Error ? error.message : 'Relay deployment preparation failed.');
    process.exitCode = 1;
  }
}
