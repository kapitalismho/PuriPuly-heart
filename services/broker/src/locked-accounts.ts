import type { BrokerBindings } from './contract';
import { sha256Base64Url } from './crypto';
import { runOnEntitlements } from './managed-entitlements';
import { providerKeyNameForOperationAttempt } from './managed-operation';
import {
  cleanupManagedChildKey,
  setManagedChildKeyDisabled,
  verifyManagedChildKeyAbsent,
} from './openrouter-management';
import { usEgressFetch } from './us-egress';

export const LOCKED_ACCOUNTS_URL = 'https://locked-accounts.invalid/';

const KEYS_URL = 'https://openrouter.ai/api/v1/keys';
const PAGE_SIZE = 100;
const MAX_PAGES = 200;
const RECENT_MS = 24 * 60 * 60_000;
const RUN_ABANDONED_MS = 15 * 60_000;
const CONTROLS_PER_SIDE = 5;

const FINGERPRINT = `json_array(
  e.status, e.revoked, e.installation_id, e.issue_ref, e.managed_credential_ref, e.budget_usd,
  e.reserved_at, e.issued_at, e.delivered_at, e.quarantined_at,
  (SELECT json_group_array(json_array(
      operation_id, state, installation_id, attempt_index, provider_key_name, managed_credential_ref,
      outcome, create_in_flight, legacy_cleanup_state, busy))
     FROM (SELECT o.operation_id, o.state, o.installation_id, a.attempt_index, a.provider_key_name,
                  a.managed_credential_ref, a.outcome, a.create_in_flight, a.legacy_cleanup_state,
                  a.cleanup_token IS NOT NULL AS busy
             FROM managed_operations o
             LEFT JOIN managed_operation_attempts a ON a.operation_id = o.operation_id
            WHERE o.issue_source = 'discord' AND o.subject_ref = e.subject_ref
            ORDER BY o.operation_id, a.attempt_index)))`;

const RESERVATION_KNOWN = `(
  EXISTS (
    SELECT 1 FROM managed_operations o
     WHERE o.issue_source = 'discord' AND o.subject_ref = e.subject_ref AND o.installation_id = e.installation_id
       AND julianday(e.created_at) BETWEEN julianday(o.created_at) AND julianday(o.auth_expires_at))
  OR EXISTS (
    SELECT 1 FROM discord_oauth_sessions s
     WHERE s.discord_user_ref = e.subject_ref AND s.installation_id = e.installation_id
       AND julianday(e.created_at) BETWEEN julianday(s.created_at) AND julianday(s.expires_at)))`;

const SELECT_CANDIDATES = `
  SELECT e.subject_ref, e.installation_id, e.issue_ref, e.managed_credential_ref,
         ${RESERVATION_KNOWN} AS reservation_known,
         COALESCE(e.reserved_at, e.created_at) AS reserved_at, ${FINGERPRINT} AS fingerprint,
         MAX(strftime('%Y-%m-%dT%H:%M:%SZ', COALESCE(e.reserved_at, e.created_at)), COALESCE((
           SELECT strftime('%Y-%m-%dT%H:%M:%SZ', MAX(julianday(o.created_at))) FROM managed_operations o
            WHERE o.issue_source = 'discord' AND o.subject_ref = e.subject_ref
              AND (o.state <> 'FAILED' OR EXISTS (
                SELECT 1 FROM managed_operation_attempts a
                 WHERE a.operation_id = o.operation_id
                   AND (a.outcome <> 'cleaned' OR a.create_in_flight = 1 OR a.cleanup_token IS NOT NULL)))), '')) AS last_started_at
    FROM managed_entitlements e`;

type Verdict = 'no_key' | 'unused' | 'used' | 'undetermined';

interface Run {
  run_id: number;
  kind: 'inspect' | 'release';
  digest: string | null;
}

interface Candidate {
  subject_ref: string;
  installation_id: string | null;
  issue_ref: string | null;
  managed_credential_ref: string | null;
  reservation_known: number;
  reserved_at: string;
  fingerprint: string;
  last_started_at: string;
}

interface AttemptRow {
  subject_ref: string;
  installation_id: string | null;
  operation_id: string;
  managed_credential_ref: string | null;
  outcome: string | null;
}

interface SessionRow {
  installation_id: string;
  state_hash: string;
  discord_user_ref: string | null;
}

interface ProviderKey {
  hash: string;
  name: string;
  usage: number;
  byokUsage: number;
  lastUsedAt: string | null;
}

interface KeyNames {
  hashes: string[];
  operations: string[];
  owners: string[];
  sessions: string[];
}

interface Account {
  subject_ref: string;
  installation_id: string | null;
  tracked: number;
  verdict: Verdict;
  reason: string | null;
  key_hash: string | null;
  key_usage_usd: number | null;
  key_last_used_at: string | null;
  fingerprint: string;
}

export async function continueLockedAccounts(
  env: Pick<BrokerBindings, 'BROKER_DB' | 'US_EGRESS'>,
): Promise<void> {
  const namespace = env.US_EGRESS;
  if (!namespace) return;
  const run = await env.BROKER_DB.prepare(
    'SELECT run_id FROM locked_account_runs WHERE finished_at IS NULL ORDER BY run_id LIMIT 1',
  ).first<{ run_id: number }>();
  if (!run) return;
  const response = await namespace
    .get(namespace.idFromName('locked-accounts'), { locationHint: 'apac-se' })
    .fetch(LOCKED_ACCOUNTS_URL, { method: 'POST' });
  if (!response.ok) throw new Error(`locked account run stopped with status ${response.status}`);
}

export async function runLockedAccounts(env: BrokerBindings): Promise<void> {
  const now = new Date();
  const claimed = await env.BROKER_DB.prepare(
    `UPDATE locked_account_runs SET claimed_at = ?
      WHERE run_id = (SELECT MIN(run_id) FROM locked_account_runs WHERE finished_at IS NULL)
        AND (claimed_at IS NULL OR claimed_at <= ?)
      RETURNING run_id, kind, digest`,
  ).bind(now.toISOString(), new Date(now.getTime() - RUN_ABANDONED_MS).toISOString()).all<Run>();
  const run = claimed.results[0];
  if (!run) return;
  if (run.kind === 'inspect') await inspect(env, run, now);
  else await release(env, run);
}

async function inspect(env: BrokerBindings, run: Run, now: Date): Promise<void> {
  const db = env.BROKER_DB;
  const [found] = await runOnEntitlements<Candidate>(db, [
    db.prepare(
      `${SELECT_CANDIDATES}
        WHERE e.source = 'discord' AND e.revoked = 0 AND e.delivered_at IS NULL
          AND e.status NOT IN ('active', 'expired')
        ORDER BY e.subject_ref`,
    ),
  ]);
  const recentAfter = new Date(now.getTime() - RECENT_MS).toISOString();
  const candidates = found.results.filter((row) => row.last_started_at <= recentAfter);
  const { attempts, sessions } = await loadKeyOwners(db, candidates);
  const deliveries = await db.prepare(
    `SELECT DISTINCT subject_ref FROM managed_key_deliveries
      WHERE issue_source = 'discord' AND status IN ('pending', 'acknowledged')
        AND subject_ref IN (SELECT value FROM json_each(?))`,
  ).bind(subjectList(candidates)).all<{ subject_ref: string }>();
  const delivered = new Set(deliveries.results.map((row) => row.subject_ref));

  const first = await listProviderKeys(env);
  const second = first && await listProviderKeys(env);
  const unproven = first && second
    ? await findUnprovenCandidates(env, candidates, first, second)
    : new Set<string>();

  const accounts: Account[] = [];
  for (const candidate of candidates) {
    const own = attempts.filter((row) => row.subject_ref === candidate.subject_ref);
    const judged = first && second
      ? await judge(env, candidate, own, sessions, first, second)
      : undetermined('listing_incomplete');
    const blocked =
      delivered.has(candidate.subject_ref) ? 'delivery_recorded'
      : judged.verdict !== 'used' && unproven.has(candidate.subject_ref) ? 'control_key_missing'
      : null;
    accounts.push({
      subject_ref: candidate.subject_ref,
      installation_id: candidate.installation_id,
      tracked: own.some((row) => row.outcome !== null && row.outcome !== 'cleaned') ? 1 : 0,
      fingerprint: candidate.fingerprint,
      ...judged,
      ...(blocked === null ? {} : { verdict: 'undetermined', reason: blocked }),
    });
  }

  const digest = await planDigest(run.run_id, accounts);
  await db.batch([
    db.prepare('DELETE FROM locked_accounts'),
    db.prepare(
      `INSERT INTO locked_accounts (
         subject_ref, installation_id, tracked, verdict, reason, key_hash, key_usage_usd, key_last_used_at, fingerprint)
       SELECT value ->> 'subject_ref', value ->> 'installation_id', value ->> 'tracked', value ->> 'verdict',
              value ->> 'reason', value ->> 'key_hash', value ->> 'key_usage_usd', value ->> 'key_last_used_at',
              value ->> 'fingerprint'
         FROM json_each(?)`,
    ).bind(JSON.stringify(accounts)),
    db.prepare('UPDATE locked_account_runs SET digest = ?, finished_at = ?, result = ? WHERE run_id = ?').bind(
      digest,
      new Date().toISOString(),
      JSON.stringify({
        accounts: accounts.length,
        skipped_recent: found.results.length - candidates.length,
        tracked: accounts.filter((account) => account.tracked === 1).length,
        listed_keys: second?.length ?? null,
        ...countBy(accounts.map((account) => account.verdict)),
        reasons: countBy(accounts.flatMap((account) => account.reason ?? [])),
      }),
      run.run_id,
    ),
  ]);
}

function subjectList(rows: { subject_ref: string }[]): string {
  return JSON.stringify(rows.map((row) => row.subject_ref));
}

async function loadKeyOwners(
  db: D1Database,
  candidates: Candidate[],
): Promise<{ attempts: AttemptRow[]; sessions: SessionRow[] }> {
  const subjects = subjectList(candidates);
  const attempts = (await db.prepare(
    `SELECT o.subject_ref, o.installation_id, o.operation_id, a.managed_credential_ref, a.outcome
       FROM managed_operations o
       LEFT JOIN managed_operation_attempts a ON a.operation_id = o.operation_id
      WHERE o.issue_source = 'discord' AND o.subject_ref IN (SELECT value FROM json_each(?))`,
  ).bind(subjects).all<AttemptRow>()).results;
  const installations = [...candidates, ...attempts].map((row) => row.installation_id).filter((id) => id !== null);
  const sessions = (await db.prepare(
    `SELECT installation_id, state_hash, discord_user_ref FROM discord_oauth_sessions
      WHERE discord_user_ref IN (SELECT value FROM json_each(?))
         OR installation_id IN (SELECT value FROM json_each(?))`,
  ).bind(subjects, JSON.stringify(installations)).all<SessionRow>()).results;
  return { attempts, sessions };
}

async function judge(
  env: BrokerBindings,
  candidate: Candidate,
  attempts: AttemptRow[],
  sessions: SessionRow[],
  first: ProviderKey[],
  second: ProviderKey[],
): Promise<Pick<Account, 'verdict' | 'reason' | 'key_hash' | 'key_usage_usd' | 'key_last_used_at'>> {
  if (candidate.reservation_known !== 1) return undetermined('key_name_unknown');
  const names = collectKeyNames(candidate, attempts, sessions);
  const matched = await findOwnKeys(env.BROKER_DB, candidate, attempts, sessions, second);
  const matchedBefore = await findOwnKeys(env.BROKER_DB, candidate, attempts, sessions, first);
  if (matched.map((key) => key.hash).sort().join() !== matchedBefore.map((key) => key.hash).sort().join()) {
    return undetermined('listings_disagree');
  }
  if (matched.length > 1) return undetermined('several_keys');
  const key = matched[0];
  for (const hash of names.hashes) {
    if (hash !== key?.hash && await readProviderKey(env, hash) !== 'absent') return undetermined('listing_misses_key');
  }
  if (!key) return { verdict: 'no_key', reason: null, key_hash: null, key_usage_usd: null, key_last_used_at: null };
  const known = names.hashes.includes(key.hash) ||
    names.operations.some((prefix) => key.name.startsWith(prefix)) ||
    names.sessions.some((session) => key.name.endsWith(`:${session}`));
  return {
    verdict: isUsed(key) ? 'used' : known ? 'unused' : 'undetermined',
    reason: isUsed(key) || known ? null : 'key_name_unverified',
    key_hash: key.hash,
    key_usage_usd: key.usage,
    key_last_used_at: key.lastUsedAt,
  };
}

function undetermined(reason: string) {
  return {
    verdict: 'undetermined' as const, reason, key_hash: null, key_usage_usd: null, key_last_used_at: null,
  };
}

function collectKeyNames(candidate: Candidate, attempts: AttemptRow[], sessions: SessionRow[]): KeyNames {
  const isPresent = (value: string | null): value is string => value !== null;
  const installations = new Set([
    candidate.installation_id,
    ...attempts.map((row) => row.installation_id),
    ...sessions.filter((row) => row.discord_user_ref === candidate.subject_ref).map((row) => row.installation_id),
  ].filter(isPresent));
  const ownSessions = sessions.filter((row) =>
    installations.has(row.installation_id) &&
    (row.discord_user_ref === null || row.discord_user_ref === candidate.subject_ref));
  return {
    hashes: [...new Set([candidate, ...attempts].map((row) => row.managed_credential_ref).filter(isPresent))],
    operations: attempts.map((row) => providerKeyNameForOperationAttempt(row.operation_id, 'discord', 1).slice(0, -1)),
    owners: [candidate.subject_ref, ...installations].map((owner) => `puripuly-heart:${owner}:`),
    sessions: [candidate.issue_ref, ...ownSessions.map((row) => row.state_hash)].filter(isPresent),
  };
}

function isUsed(key: ProviderKey): boolean {
  return key.usage > 0 || key.byokUsage > 0 || key.lastUsedAt !== null;
}

async function findOwnKeys(
  db: D1Database,
  candidate: Candidate,
  attempts: AttemptRow[],
  sessions: SessionRow[],
  keys: ProviderKey[],
): Promise<ProviderKey[]> {
  const names = collectKeyNames(
    candidate, attempts.filter((row) => row.subject_ref === candidate.subject_ref), sessions,
  );
  const matched = keys.filter((key) =>
    names.hashes.includes(key.hash) ||
    [...names.operations, ...names.owners].some((prefix) => key.name.startsWith(prefix)));
  if (matched.length === 0) return [];
  const [others] = await runOnEntitlements<{ managed_credential_ref: string }>(db, [
    db.prepare(
      `SELECT managed_credential_ref FROM managed_entitlements
        WHERE managed_credential_ref IN (SELECT value FROM json_each(?))
          AND NOT (source = 'discord' AND subject_ref = ?)`,
    ).bind(JSON.stringify(matched.map((key) => key.hash)), candidate.subject_ref),
  ]);
  const othersKeys = new Set(others.results.map((row) => row.managed_credential_ref));
  return matched.filter((key) => !othersKeys.has(key.hash));
}

async function findUnprovenCandidates(
  env: BrokerBindings,
  candidates: Candidate[],
  first: ProviderKey[],
  second: ProviderKey[],
): Promise<Set<string>> {
  const sides = await runOnEntitlements<{ managed_credential_ref: string }>(env.BROKER_DB, candidates.flatMap((candidate) =>
    ['counted_at < ? ORDER BY counted_at DESC', 'counted_at >= ? ORDER BY counted_at'].map((nearest) =>
      env.BROKER_DB.prepare(
        `SELECT managed_credential_ref FROM managed_entitlements
          WHERE source <> 'trial' AND revoked = 0 AND status IN ('active', 'expired')
            AND delivered_at IS NOT NULL AND managed_credential_ref IS NOT NULL AND ${nearest} LIMIT ?`,
      ).bind(candidate.reserved_at, CONTROLS_PER_SIDE))));
  const listedBefore = new Set(first.map((key) => key.hash));
  const listed = new Set(second.map((key) => key.hash).filter((hash) => listedBefore.has(hash)));
  const reads = new Map<string, ProviderKey | 'absent' | null>();
  const isProven = async (hashes: string[]): Promise<boolean> => {
    if (!hashes.some((hash) => listed.has(hash))) return false;
    for (const hash of hashes) {
      if (listed.has(hash)) continue;
      if (!reads.has(hash)) reads.set(hash, await readProviderKey(env, hash));
      if (reads.get(hash) !== 'absent') return false;
    }
    return true;
  };
  const unproven = new Set<string>();
  for (const [index, side] of sides.entries()) {
    const proven = await isProven(side.results.map((row) => row.managed_credential_ref));
    if (!proven) unproven.add(candidates[Math.floor(index / 2)].subject_ref);
  }
  return unproven;
}

async function listProviderKeys(env: BrokerBindings): Promise<ProviderKey[] | null> {
  const keys: ProviderKey[] = [];
  for (let page = 0; page < MAX_PAGES; page += 1) {
    const data = await readProvider(
      env, `?limit=${PAGE_SIZE}&offset=${page * PAGE_SIZE}&include_disabled=true&include_expired=true`,
    );
    if (data === 'absent' || !Array.isArray(data) || data.length > PAGE_SIZE) return null;
    for (const value of data) {
      const key = parseProviderKey(value);
      if (!key) return null;
      keys.push(key);
    }
    if (data.length < PAGE_SIZE) return keys;
  }
  return null;
}

async function readProviderKey(env: BrokerBindings, hash: string): Promise<ProviderKey | 'absent' | null> {
  const data = await readProvider(env, `/${encodeURIComponent(hash)}`);
  return data === 'absent' ? data : parseProviderKey(data);
}

async function readProvider(env: BrokerBindings, path: string): Promise<unknown> {
  try {
    const response = await (usEgressFetch(env) ?? fetch)(`${KEYS_URL}${path}`, {
      headers: { authorization: `Bearer ${env.OPENROUTER_MANAGEMENT_API_KEY}` },
      signal: AbortSignal.timeout(30_000),
    });
    if (response.status === 404) return 'absent';
    if (!response.ok) return null;
    const body: { data?: unknown } = await response.json();
    return body.data;
  } catch {
    return null;
  }
}

function parseProviderKey(value: unknown): ProviderKey | null {
  const key = value as Record<string, unknown> | null;
  if (
    typeof key?.hash !== 'string' || typeof key.name !== 'string' ||
    typeof key.usage !== 'number' || typeof key.byok_usage !== 'number' ||
    !(key.last_used_at === null || typeof key.last_used_at === 'string')
  ) return null;
  return {
    hash: key.hash, name: key.name, usage: key.usage, byokUsage: key.byok_usage, lastUsedAt: key.last_used_at,
  };
}

async function release(env: BrokerBindings, run: Run): Promise<void> {
  const db = env.BROKER_DB;
  const inspected = await db.prepare(
    `SELECT run_id, digest FROM locked_account_runs
      WHERE kind = 'inspect' AND finished_at IS NOT NULL ORDER BY run_id DESC LIMIT 1`,
  ).first<{ run_id: number; digest: string }>();
  const plan = (await db.prepare('SELECT * FROM locked_accounts ORDER BY subject_ref')
    .all<Account & { outcome: string | null }>()).results;
  if (!inspected || inspected.digest !== run.digest || await planDigest(inspected.run_id, plan) !== run.digest) {
    await finishRelease(db, run.run_id, { refused: 'digest_mismatch' });
    return;
  }

  const planned = plan.filter((account) =>
    (account.verdict === 'no_key' || account.verdict === 'unused') && account.outcome !== 'released');
  const [current] = await runOnEntitlements<Candidate>(db, [
    db.prepare(
      `${SELECT_CANDIDATES} WHERE e.source = 'discord' AND e.subject_ref IN (SELECT value FROM json_each(?))`,
    ).bind(subjectList(planned)),
  ]);
  const outcomes = new Map<string, string>();
  const ready: Candidate[] = [];
  for (const account of planned) {
    const unchanged = current.results.find((row) =>
      row.subject_ref === account.subject_ref && row.fingerprint === account.fingerprint);
    if (!unchanged) {
      outcomes.set(account.subject_ref, 'changed');
      continue;
    }
    const failure = account.key_hash === null ? null : await deleteUnusedKey(env, account.key_hash);
    if (failure === null) ready.push(unchanged);
    else outcomes.set(account.subject_ref, failure);
  }

  const remaining = ready.length === 0 ? [] : await listProviderKeys(env);
  const { attempts, sessions } = await loadKeyOwners(db, ready);
  for (const account of ready) {
    outcomes.set(account.subject_ref, remaining === null ? 'listing_incomplete'
      : (await findOwnKeys(db, account, attempts, sessions, remaining)).length > 0 ? 'key_still_listed'
      : await releaseAccount(db, account) ? 'released' : 'changed');
  }
  const settledAt = new Date().toISOString();
  await db.prepare(
    `UPDATE locked_accounts SET outcome = plan.value, settled_at = ?
       FROM json_each(?) plan WHERE plan.key = locked_accounts.subject_ref`,
  ).bind(settledAt, JSON.stringify(Object.fromEntries(outcomes))).run();
  await finishRelease(db, run.run_id, {
    ...countBy([...outcomes.values()]),
    left_locked: plan.length - plan.filter((account) => account.outcome === 'released').length -
      [...outcomes.values()].filter((outcome) => outcome === 'released').length,
  });
}

async function finishRelease(db: D1Database, runId: number, result: Record<string, unknown>): Promise<void> {
  await db.prepare('UPDATE locked_account_runs SET finished_at = ?, result = ? WHERE run_id = ?')
    .bind(new Date().toISOString(), JSON.stringify(result), runId).run();
}

async function deleteUnusedKey(env: BrokerBindings, keyHash: string): Promise<string | null> {
  const provider = {
    managementApiKey: env.OPENROUTER_MANAGEMENT_API_KEY, keyHash, fetchImpl: usEgressFetch(env),
  };
  try {
    const before = await readProviderKey(env, keyHash);
    if (before === 'absent') return null;
    if (before === null) return 'key_unreadable';
    if (isUsed(before)) return 'used_since_inspection';
    await setManagedChildKeyDisabled({ ...provider, disabled: true });
    const disabled = await readProviderKey(env, keyHash);
    if (disabled !== 'absent' && (disabled === null || isUsed(disabled))) {
      return await setManagedChildKeyDisabled({ ...provider, disabled: false }).then(
        () => disabled === null ? 'key_unreadable' : 'used_since_inspection',
        () => 'key_left_disabled',
      );
    }
    if (!(await cleanupManagedChildKey(provider)).ok) return 'delete_failed';
    return await verifyManagedChildKeyAbsent(provider) ? null : 'delete_unconfirmed';
  } catch {
    return 'provider_failed';
  }
}

async function releaseAccount(db: D1Database, account: Candidate): Promise<boolean> {
  const nowIso = new Date().toISOString();
  const claimed = 'EXISTS (SELECT 1 FROM locked_accounts WHERE subject_ref = ? AND settled_at = ?)';
  const [released] = await runOnEntitlements(db, [
    db.prepare(
      `UPDATE locked_accounts SET outcome = 'released', settled_at = ?
        WHERE subject_ref = ? AND EXISTS (
          SELECT 1 FROM managed_entitlements e
           WHERE e.source = 'discord' AND e.subject_ref = locked_accounts.subject_ref
             AND ${FINGERPRINT} = locked_accounts.fingerprint)
        RETURNING subject_ref`,
    ).bind(nowIso, account.subject_ref),
    db.prepare(
      `DELETE FROM managed_entitlements WHERE source = 'discord' AND subject_ref = ? AND ${claimed}`,
    ).bind(account.subject_ref, account.subject_ref, nowIso),
    db.prepare(
      `UPDATE managed_operation_attempts
          SET outcome = 'cleaned', create_in_flight = 0, legacy_cleanup_state = 'resolved', scan_offset = 0, updated_at = ?
        WHERE operation_id IN (
            SELECT operation_id FROM managed_operations WHERE issue_source = 'discord' AND subject_ref = ?)
          AND ${claimed}`,
    ).bind(nowIso, account.subject_ref, account.subject_ref, nowIso),
    db.prepare(
      `UPDATE managed_key_deliveries SET status = 'expired'
        WHERE status = 'cleanup_required' AND operation_id IN (
            SELECT operation_id FROM managed_operations WHERE issue_source = 'discord' AND subject_ref = ?)
          AND ${claimed}`,
    ).bind(account.subject_ref, account.subject_ref, nowIso),
  ]);
  return released.results.length === 1;
}

async function planDigest(inspectionId: number, accounts: Account[]): Promise<string> {
  return sha256Base64Url(JSON.stringify([inspectionId, accounts.map((account) => [
    account.subject_ref, account.installation_id, account.tracked, account.verdict, account.reason,
    account.key_hash, account.key_usage_usd, account.key_last_used_at, account.fingerprint,
  ])]));
}

function countBy(values: string[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const value of values) counts[value] = (counts[value] ?? 0) + 1;
  return counts;
}
