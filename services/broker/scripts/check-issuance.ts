import { createHmac, randomBytes, randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';

import { brokerDeployment } from '../../worker-deployment.mjs';
import { queryProductionBroker, sqlText, type Row } from './production-d1.ts';

const CLIENT_LIMIT_MS = 10_000;
const REQUEST_TIMEOUT_MS = 60_000;
const POLL_MS = 10_000;
const CLAIM_WAIT_MS = 12 * 60_000;
const REMOVAL_WAIT_MS = 8 * 60_000;
const LOST_REPLY_WAIT_MS = 8_000;
const EXPIRY_MARGIN_MS = 5_000;
const REPORT_WINDOW_START_MINUTE = 22 * 60;
const REPORT_WINDOW_END_MINUTE = 10;
const MINUTES_PER_DAY = 24 * 60;
const OPENROUTER = 'https://openrouter.ai/api/v1';
const OPERATION_PATH = '/v1/providers/openrouter/managed-operation';
const ACK_PATH = '/v1/providers/openrouter/managed-key-delivery/ack';

type Source = 'discord' | 'qq';
type Body = Record<string, unknown>;

interface Foundation {
  trialProviderPolicy: { managedFreeTrial: { models: string[] } };
}

export interface CheckPorts {
  versionId: string;
  origin: string;
  qqSecret: string;
  fetch(url: string, init: RequestInit): Promise<Response>;
  query(sql: string): Promise<Row[]>;
  now(): number;
  sleep(ms: number): Promise<unknown>;
  report(line: string): void;
}

interface CheckedOperation {
  source: Source;
  label: string;
  installationId: string;
  operationId: string;
  resumeToken: string;
}

class CheckFailure extends Error {}

export async function checkIssuance(ports: CheckPorts): Promise<boolean> {
  const { fetch, now, origin, query, report, versionId } = ports;
  const problems: string[] = [];
  const fail = (problem: string): void => {
    problems.push(problem);
    report(`FAILED: ${problem}`);
  };

  const send = async (url: string, init: RequestInit): Promise<{ status: number; body: Body; ms: number }> => {
    const startedAt = now();
    const response = await fetch(url, { ...init, signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) });
    const body = await response.json().catch(() => ({})) as Body;
    return { status: response.status, body, ms: now() - startedAt };
  };
  const post = (path: string, body: Body) => send(`${origin}${path}`, {
    method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body),
  });
  const reportTime = (label: string, ms: number): void => {
    report(`${label}: ${ms} ms, ${CLIENT_LIMIT_MS - ms} ms under the ${CLIENT_LIMIT_MS / 1000} s limit`);
    if (ms >= CLIENT_LIMIT_MS) fail(`${label} took ${CLIENT_LIMIT_MS / 1000} s or more`);
  };
  const retry = async <T>(attempts: number, waitMs: number, run: () => Promise<T | null>): Promise<T | null> => {
    for (let attempt = 1; ; attempt += 1) {
      const result = await run().catch(() => null);
      if (result !== null || attempt === attempts) return result;
      await ports.sleep(waitMs);
    }
  };
  const readCheck = async (source: Source): Promise<Row | null> => (await query(
    `SELECT issued_at, issue_result, issue_ms, removed_at FROM issuance_checks WHERE version_id = ${sqlText(versionId)} AND source = '${source}'`,
  ))[0] ?? null;

  const newOperation = (source: Source, label: string): CheckedOperation => ({
    source,
    label,
    installationId: `issuance-check-${randomUUID()}`,
    operationId: `ph-mop-v1_${randomBytes(24).toString('base64url')}`,
    resumeToken: randomBytes(32).toString('base64url'),
  });
  const credentials = (operation: CheckedOperation) => ({
    operation_id: operation.operationId,
    resume_token: operation.resumeToken,
    installation_id: operation.installationId,
  });

  const askForKey = (operation: CheckedOperation, path: string, body: Body) =>
    post(path, body).catch(async () => {
      await retry(5, POLL_MS, () => query(
        `UPDATE issuance_checks SET claimed_at = ${sqlText(new Date(now()).toISOString())}, issued_at = NULL WHERE version_id = ${sqlText(versionId)} AND source = '${operation.source}'`,
      ));
      throw new CheckFailure(`${operation.label} key request was not answered`);
    });

  const useKey = async (operation: CheckedOperation, key: string, model: string): Promise<void> => {
    const headers = { authorization: `Bearer ${key}`, 'content-type': 'application/json' };
    const used = await retry(3, 5_000, async () => {
      const current = await send(`${OPENROUTER}/key`, { method: 'GET', headers });
      if (current.status !== 200) return null;
      const completion = await send(`${OPENROUTER}/chat/completions`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ model, max_tokens: 8, messages: [{ role: 'user', content: 'Reply with OK.' }] }),
      });
      const { choices } = completion.body;
      return completion.status === 200 && Array.isArray(choices) && choices.length > 0 ? true : null;
    });
    if (!used) throw new CheckFailure(`${operation.label} key could not be used`);
    report(`${operation.label} key: used`);
  };
  const expectRejectedKey = async (label: string, key: string): Promise<void> => {
    const rejected = await retry(6, POLL_MS, async () => {
      const current = await send(`${OPENROUTER}/key`, {
        method: 'GET', headers: { authorization: `Bearer ${key}` },
      });
      return current.status === 401 ? true : null;
    });
    if (rejected) report(`${label}: no longer accepted`);
    else fail(`${label} still works`);
  };

  const recoverLostReply = async (operation: CheckedOperation): Promise<Body> => {
    const recovered = await retry(6, 5_000, async () => {
      const { body, ms } = await askForKey(operation, `${OPERATION_PATH}/resume`, credentials(operation));
      if (typeof body.openrouter_api_key !== 'string') {
        if (ms >= CLIENT_LIMIT_MS) reportTime(`${operation.label} recovery`, ms);
        return null;
      }
      reportTime(`${operation.label} key after a lost reply`, ms);
      return body;
    });
    if (!recovered) throw new CheckFailure(`${operation.label} lost reply was not recovered`);
    const status = await post(`${OPERATION_PATH}/status`, credentials(operation));
    const attempts = status.body.attempts as { outcome: string }[] | undefined;
    if (attempts?.length !== 2 || attempts[0].outcome !== 'cleaned') {
      throw new CheckFailure(`${operation.label} first key was not replaced`);
    }
    return recovered;
  };
  const acknowledge = async (operation: CheckedOperation, delivery: Body): Promise<void> => {
    const acknowledged = await post(ACK_PATH, {
      delivery_id: delivery.delivery_id,
      managed_credential_ref: delivery.managed_credential_ref,
      delivery_ack_token: delivery.delivery_ack_token,
    });
    const status = await post(`${OPERATION_PATH}/status`, credentials(operation));
    if (acknowledged.status !== 200 || status.body.state !== 'ACTIVE') {
      throw new CheckFailure(`${operation.label} key was not acknowledged`);
    }
    report(`${operation.label} key: acknowledged`);
  };
  const remove = async (operation: CheckedOperation): Promise<boolean> => {
    const requestedAt = sqlText(new Date(now()).toISOString());
    await retry(5, POLL_MS, () => query(
      `UPDATE issuance_checks SET removal_requested_at = COALESCE(removal_requested_at, ${requestedAt}) WHERE version_id = ${sqlText(versionId)} AND source = '${operation.source}' AND removed_at IS NULL`,
    ));
    const removed = await retry(REMOVAL_WAIT_MS / POLL_MS, POLL_MS, async () =>
      (await readCheck(operation.source))?.removed_at ?? null);
    if (removed === null) {
      fail(`${operation.label} key or records are not removed yet; the Broker keeps trying and needs about an hour when a key creation was never answered`);
      return false;
    }
    report(`${operation.label} key and records: removed`);
    return true;
  };

  await waitOutsideReportWindow(ports);
  const discord = newOperation('discord', 'Discord');
  const qq = newOperation('qq', 'QQ');
  const qqIdentity = `issuance-check-${randomUUID()}`;
  const signIdentity = (value: string) => createHmac('sha256', ports.qqSecret).update(value);
  const qqSubjectRef = `ph-qq-subject-v1_${signIdentity(`puripuly-heart:qq-subject:v1\n${qqIdentity}`).digest('base64url')}`;
  const rows = [
    [discord, sqlText(discord.resumeToken), 'NULL'] as const,
    [qq, 'NULL', sqlText(qqSubjectRef)] as const,
  ].map(([operation, resumeToken, subjectRef]) => `(${[
    sqlText(versionId), sqlText(operation.source), sqlText(operation.installationId), sqlText(operation.operationId),
    resumeToken, subjectRef, sqlText(new Date(now()).toISOString()),
  ].join(', ')})`);
  const requested = await query(
    `INSERT INTO issuance_checks (version_id, source, installation_id, operation_id, resume_token, subject_ref, requested_at) VALUES ${rows.join(', ')} ON CONFLICT DO NOTHING RETURNING source`,
  );
  if (requested.length !== 2) {
    fail('this deployed version was already checked');
    return false;
  }

  const finished = new Set<CheckedOperation>();
  try {
    const foundation = await send(`${origin}/v1/foundation`, { method: 'GET' });
    const { trialProviderPolicy } = foundation.body as unknown as Foundation;
    const { models } = trialProviderPolicy.managedFreeTrial;

    const first = await retry(CLAIM_WAIT_MS / POLL_MS, POLL_MS, async () => {
      const check = await readCheck('discord');
      return check?.issued_at ? check : null;
    });
    if (!first) throw new CheckFailure('the deployed version did not pick up the check');
    if (first.issue_ms === null) throw new CheckFailure(`not run: ${first.issue_result}`);
    reportTime('Discord first key', Number(first.issue_ms));
    if (first.issue_result !== 'issued') throw new CheckFailure(`Discord first key: ${first.issue_result}`);

    const qqFirst = await askForKey(qq, '/v1/auth/qq/assert', {
      ...credentials(qq),
      qq_identity: qqIdentity,
      credential: signIdentity(qqIdentity).digest('hex'),
      asserted_at: new Date(now()).toISOString(),
      delivery_ack_supported: true,
    });
    reportTime('QQ first key', qqFirst.ms);
    const qqFirstKey = qqFirst.body.openrouter_api_key;
    if (typeof qqFirstKey !== 'string') throw new CheckFailure(`QQ first key: status ${qqFirst.status}`);

    await ports.sleep(LOST_REPLY_WAIT_MS);
    const discordDelivery = await recoverLostReply(discord);
    const discordKey = String(discordDelivery.openrouter_api_key);
    await useKey(discord, discordKey, models[0]);
    await acknowledge(discord, discordDelivery);
    finished.add(discord);
    if (await remove(discord)) await expectRejectedKey('Discord key', discordKey);

    const expiresAt = Date.parse(String(qqFirst.body.delivery_ack_expires_at));
    await ports.sleep(Math.max(0, expiresAt + EXPIRY_MARGIN_MS - now()));
    const qqDelivery = await recoverLostReply(qq);
    await expectRejectedKey('QQ first key', qqFirstKey);
    const qqKey = String(qqDelivery.openrouter_api_key);
    await useKey(qq, qqKey, models[0]);
    await acknowledge(qq, qqDelivery);
    finished.add(qq);
    if (await remove(qq)) await expectRejectedKey('QQ key', qqKey);
  } catch (error) {
    fail(error instanceof CheckFailure ? error.message : 'the check stopped unexpectedly');
  } finally {
    for (const operation of [discord, qq]) {
      if (!finished.has(operation)) await remove(operation);
    }
  }
  report(problems.length === 0 ? 'Production issuance check passed.' : 'Production issuance check failed.');
  return problems.length === 0;
}

async function waitOutsideReportWindow(ports: CheckPorts): Promise<void> {
  const time = new Date(ports.now());
  const minute = time.getUTCHours() * 60 + time.getUTCMinutes();
  if (minute >= REPORT_WINDOW_END_MINUTE && minute < REPORT_WINDOW_START_MINUTE) return;
  const minutes = (REPORT_WINDOW_END_MINUTE - minute + MINUTES_PER_DAY) % MINUTES_PER_DAY;
  ports.report(`Waiting ${minutes} minutes for the daily report to finish.`);
  await ports.sleep(minutes * 60_000);
}

function deployedVersionId(path: string): string {
  const deployed = readFileSync(path, 'utf8').trim().split('\n')
    .map((line) => JSON.parse(line) as { type: string; version_id?: string })
    .find((entry) => entry.type === 'deploy');
  if (!deployed?.version_id) throw new Error('Wrangler did not record the deployed version.');
  return deployed.version_id;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const { QQ_AUTH_HMAC_PSK: qqSecret, WRANGLER_OUTPUT_FILE_PATH: output } = process.env;
  if (!qqSecret || !output) throw new Error('QQ_AUTH_HMAC_PSK and WRANGLER_OUTPUT_FILE_PATH are required.');
  const passed = await checkIssuance({
    versionId: deployedVersionId(output),
    origin: brokerDeployment.origin,
    qqSecret,
    fetch,
    query: queryProductionBroker,
    now: Date.now,
    sleep,
    report: console.log,
  });
  process.exitCode = passed ? 0 : 1;
}
