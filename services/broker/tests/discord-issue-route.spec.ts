import { createHmac } from 'node:crypto';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import app from '../src/index';
import { getManagedOperation, listManagedOperationAttempts, providerKeyNameForOperationAttempt } from '../src/managed-operation';
import {
  insertSubjectHook,
  insertVelocityCapHook,
  updateAbuseControls,
  updateAbuseRuntimeState,
} from './test-support/abuse-controls';
import { normalizedErrorEnvelope } from './test-support/errors';
import { sha256Base64Url } from './test-support/hash';
import {
  createDeviceKeyPair,
  encodeBase64Url,
  signCanonicalDiscordIssueRequest,
  type DeviceKeyPair,
  type SignedDiscordIssueRequestInput,
} from './test-support/installation-proof';
import { buildManagedOperationId, buildManagedOperationResumeToken } from './test-support/managed-operation';
import { createTestBrokerEnv, insertEntitlement, seedRequestEvent, type TestBrokerEnv } from './test-support/sqlite-d1';
import { postDiscordIssue, postDiscordStart, seedBoundEd25519Installation } from './test-support/trial-api';

const NOW = '2026-04-30T06:00:00.000Z';
const THREE_MONTHS_LATER = '2026-07-30T06:00:00.000Z';
const DAY = 24 * 60 * 60 * 1000;
const REDIRECT = 'http://127.0.0.1:62187/discord/callback';
const ISSUE = 'POST /v1/providers/openrouter/discord/issue';
const TOKEN_URL = 'https://discord.com/api/oauth2/token';
const USER_URL = 'https://discord.com/api/users/@me';
const KEYS_URL = 'https://openrouter.ai/api/v1/keys';
const GUARDRAIL_URL = 'https://openrouter.ai/api/v1/guardrails/test-managed-guardrail-id/assignments/keys';
const ALERT_URL = 'https://discord.test/immediate-alert';
const HOME = 'install-home';
const ELSEWHERE = 'install-elsewhere';
const HARDWARE = 'hardware-home';

type Body = Record<string, unknown>;
type Envelope = Parameters<typeof normalizedErrorEnvelope>[0];

interface SignIn {
  env: TestBrokerEnv;
  keyPair: DeviceKeyPair;
  installationId: string;
  state: string;
  issueNonce: string;
}

const accountMadeAt = (at: number) => ((BigInt(at) - 1420070400000n) << 22n).toString();
const accountAged = (days: number) => accountMadeAt(Date.parse(NOW) - days * DAY);
const subjectOf = (discordId: string) =>
  `ph-discord-user-v1_${createHmac('sha256', 'test-discord-user-ref-secret')
    .update(`puripuly-heart:discord-user:v1\n${discordId}`)
    .digest('base64url')}`;
const ME = accountAged(31);
const SOMEONE_ELSE = accountAged(45);

describe('Discord key issuance', () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date(NOW));
  });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it.each(['ml-dsa-44', 'ed25519'] as const)('offers one key to an eligible account signing with %s', async (algorithm) => {
    const env = createTestBrokerEnv();
    const keyPair = await createDeviceKeyPair(algorithm);
    if (algorithm === 'ed25519') seedBoundEd25519Installation(env.__db, HOME, keyPair.devicePublicKey);
    const signIn = await start(env, keyPair);
    const verifier = (await readSession(signIn)).pkce_code_verifier;
    const outside = upstream({ user: { id: ME, verified: true, email: 'person@example.test' } });

    const response = await postDiscordIssue(env, await issueRequest(signIn, { code: 'the-code' }));

    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      openrouter_api_key: 'sk-child-1',
      managed_credential_ref: 'hash-child-1',
      expires_at: THREE_MONTHS_LATER,
      delivery_ack_required: true,
      delivery_id: expect.stringMatching(/^ph-delivery-v1_/),
      delivery_ack_token: expect.any(String),
      delivery_ack_expires_at: '2026-04-30T06:15:00.000Z',
    });
    expect(outside.calls()).toEqual([`POST ${TOKEN_URL}`, `GET ${USER_URL}`, `POST ${KEYS_URL}`, `POST ${GUARDRAIL_URL}`]);
    expect(Object.fromEntries(new URLSearchParams(outside.sent(TOKEN_URL)))).toEqual({
      grant_type: 'authorization_code',
      code: 'the-code',
      redirect_uri: REDIRECT,
      client_id: 'test-discord-client-id',
      client_secret: 'test-discord-client-secret',
      code_verifier: verifier,
    });
    expect(JSON.parse(outside.sent(KEYS_URL))).toMatchObject({
      limit: 0.07, limit_reset: null, include_byok_in_limit: false, expires_at: THREE_MONTHS_LATER,
    });
    expect(JSON.parse(outside.sent(GUARDRAIL_URL))).toEqual({ key_hashes: ['hash-child-1'] });
    expect(await readSession(signIn)).toMatchObject({
      status: 'consumed', pkce_code_verifier: null, processing_started_at: NOW, eligibility_checked_at: NOW, consumed_at: NOW,
    });
    expect(entitlements(env)).toEqual([expect.objectContaining({
      source: 'discord', subject_ref: subjectOf(ME), installation_id: HOME, status: 'delivery_pending', revoked: 0,
      managed_credential_ref: 'hash-child-1', budget_usd: 0.07, reserved_at: NOW, issued_at: NOW,
      expires_at: THREE_MONTHS_LATER, delivered_at: null, hardware_hash: HARDWARE,
    })]);
    const kept = JSON.stringify(['managed_entitlements', 'managed_operations', 'managed_key_deliveries', 'discord_oauth_sessions']
      .map((table) => env.__db.prepare(`SELECT * FROM ${table}`).all()));
    for (const secret of [ME, 'person@example.test', 'the-code', 'sk-child-1', 'discord-access-token']) {
      expect(kept).not.toContain(secret);
    }
  });

  it('turns a released trial into the Discord entitlement of the same installation', async () => {
    const env = createTestBrokerEnv();
    const keyPair = await createDeviceKeyPair();
    insertInstallation(env, HOME, keyPair.devicePublicKey, 'hardware-before');
    insertEntitlement(env, {
      source: 'trial', subject_ref: HOME, installation_id: HOME, status: 'available', hardware_hash: 'hardware-before',
    });
    const signIn = await start(env, keyPair);
    upstream();

    expect((await postDiscordIssue(env, await issueRequest(signIn))).status).toBe(200);
    expect(entitlements(env)).toEqual([expect.objectContaining({
      source: 'discord', subject_ref: subjectOf(ME), installation_id: HOME, status: 'delivery_pending',
      managed_credential_ref: 'hash-child-1', hardware_hash: HARDWARE,
    })]);
  });

  it.each<[string, (signed: Body) => Body | string]>([
    ['is not JSON', () => '{'],
    ['has no fields', () => ({})],
    ['has no operation or resume token', ({ operation_id: _, resume_token: __, ...rest }) => rest],
    ['has no operation', ({ operation_id: _, ...rest }) => rest],
    ['has no resume token', ({ resume_token: _, ...rest }) => rest],
    ['does not support acknowledgement', (signed) => ({ ...signed, delivery_ack_supported: false })],
    ['has a malformed operation', (signed) => ({ ...signed, operation_id: 'operation' })],
    ['asks for a voice decision', (signed) => ({ ...signed, reason: 'decision_start' })],
    ['asks for a voice decision model', (signed) => ({ ...signed, model: 'perplexity/pplx-decider-v1.3:free' })],
    ['asks for another budget', (signed) => ({ ...signed, budget_usd: 0.08 })],
    ['names another signature algorithm', (signed) => ({ ...signed, signature_alg: 'ed25519' })],
  ])('refuses a request that %s and leaves the sign-in usable', async (_name, change) => {
    const signIn = await start();
    const outside = upstream();
    const signed = await issueRequest(signIn);

    const refused = await postDiscordIssue(signIn.env, change(signed));

    expect(refused.status).toBe(400);
    expect(await refused.json()).toMatchObject({ error: { code: 'invalid_request', class: 'terminal' } });
    expect(outside.calls()).toEqual([]);
    expect(await readSession(signIn)).toMatchObject({ status: 'pending', pkce_code_verifier: expect.any(String) });
    expect((await postDiscordIssue(signIn.env, signed)).status).toBe(200);
  });

  it.each<[string, Partial<SignedDiscordIssueRequestInput>, Body, number, string, string]>([
    ['state', { state: 'unknown' }, {}, 410, 'challenge_expired', 'discord_oauth_state_unknown'],
    ['installation', { installation_id: ELSEWHERE }, {}, 409, 'trial_not_eligible', 'discord_session_binding_mismatch'],
    ['redirect', { redirect_uri: 'http://127.0.0.1:62188/discord/callback' }, {}, 409, 'trial_not_eligible', 'discord_session_binding_mismatch'],
    ['nonce', { issue_nonce: 'another-nonce' }, {}, 409, 'trial_not_eligible', 'discord_session_binding_mismatch'],
    ['hardware salt', { hardware_hash_salt_version: 8 }, {}, 409, 'trial_not_eligible', 'hardware_salt_mismatch'],
    ['late clock', { signed_at: '2026-04-30T06:01:00.001Z' }, {}, 401, 'challenge_invalid', 'timestamp_skew'],
    ['early clock', { signed_at: '2026-04-30T05:58:59.999Z' }, {}, 401, 'challenge_invalid', 'timestamp_skew'],
    ['signature', {}, { signature: encodeBase64Url(new Uint8Array(2420).fill(7)) }, 401, 'challenge_invalid', 'signature_mismatch'],
    ['signed content', {}, { hardware_hash: 'hardware-unsigned' }, 401, 'challenge_invalid', 'signature_mismatch'],
  ])('refuses a wrong %s before asking Discord and leaves the sign-in usable', async (_name, signed, unsigned, status, code, subcode) => {
    const signIn = await start();
    const outside = upstream();

    const refused = await postDiscordIssue(signIn.env, { ...(await issueRequest(signIn, signed)), ...unsigned });

    expect(refused.status).toBe(status);
    expect(await refused.json()).toMatchObject({ error: { code, subcode } });
    expect(outside.calls()).toEqual([]);
    expect(await readSession(signIn)).toMatchObject({ status: 'pending', pkce_code_verifier: expect.any(String) });
    const right = await postDiscordIssue(signIn.env, await issueRequest(signIn, { signed_at: '2026-04-30T06:01:00.000Z' }));
    expect(right.status).toBe(200);
  });

  it.each([
    ['expired', 410, 'challenge_expired', null],
    ['canceled', 409, 'challenge_invalid', null],
    ['failed', 409, 'challenge_invalid', null],
    ['consumed', 409, 'challenge_invalid', null],
    ['processing', 409, 'trial_unavailable', expect.any(String)],
  ])('does not use a sign-in that is already %s', async (status, answer, code, verifier) => {
    const signIn = await start();
    signIn.env.__db.prepare('UPDATE discord_oauth_sessions SET status = ?').run(status);
    const outside = upstream();

    const refused = await postDiscordIssue(signIn.env, await issueRequest(signIn));

    expect(refused.status).toBe(answer);
    expect(await refused.json()).toMatchObject({ error: { code, subcode: `discord_oauth_session_${status}` } });
    expect(outside.calls()).toEqual([]);
    expect(await readSession(signIn)).toMatchObject({ status, pkce_code_verifier: verifier });
    expect(entitlements(signIn.env)).toEqual([]);
  });

  it('expires a sign-in after five minutes', async () => {
    const signIn = await start();
    const outside = upstream();
    vi.setSystemTime(new Date('2026-04-30T06:05:00.001Z'));

    const refused = await postDiscordIssue(signIn.env, await issueRequest(signIn, { signed_at: '2026-04-30T06:05:00.000Z' }));

    expect(refused.status).toBe(410);
    expect(await refused.json()).toMatchObject({ error: { subcode: 'discord_oauth_session_expired' } });
    expect(outside.calls()).toEqual([]);
    expect(await readSession(signIn)).toMatchObject({ status: 'expired', pkce_code_verifier: null });
  });

  it.each<[string, (signIn: SignIn) => void, string]>([
    [
      'the installation has another key',
      ({ env }) => insertInstallation(env, HOME, 'another-key', HARDWARE),
      'installation_binding_mismatch',
    ],
    [
      'the key belongs to another installation',
      ({ env, keyPair }) => insertInstallation(env, ELSEWHERE, keyPair.devicePublicKey, HARDWARE),
      'device_public_key_registered',
    ],
  ])('refuses when %s since the sign-in began', async (_name, change, subcode) => {
    const signIn = await start();
    change(signIn);
    const outside = upstream();

    const refused = await postDiscordIssue(signIn.env, await issueRequest(signIn));

    expect(refused.status).toBe(409);
    expect(await refused.json()).toMatchObject({ error: { code: 'trial_not_eligible', class: 'security_fail', subcode } });
    expect(outside.calls()).toEqual([]);
    expect(await readSession(signIn)).toMatchObject({ status: 'pending' });
  });

  it('requires an existing Ed25519 installation when the sign-in starts and when the key is asked for', async () => {
    const env = createTestBrokerEnv();
    const keyPair = await createDeviceKeyPair('ed25519');
    const unbound = await postDiscordStart(env, {
      installation_id: HOME, device_public_key: keyPair.devicePublicKey, redirect_uri: REDIRECT, app_version: '3.0.0',
    });
    expect(unbound.status).toBe(426);
    expect(env.__db.prepare('SELECT COUNT(*) AS count FROM discord_oauth_sessions').get()).toEqual({ count: 0 });

    seedBoundEd25519Installation(env.__db, HOME, keyPair.devicePublicKey);
    const signIn = await start(env, keyPair);
    env.__db.exec('DELETE FROM installations');
    const outside = upstream();
    expect((await postDiscordIssue(env, await issueRequest(signIn))).status).toBe(426);
    expect(outside.calls()).toEqual([]);
    expect(await readSession(signIn)).toMatchObject({ status: 'pending' });
    expect(env.__db.prepare('SELECT COUNT(*) AS count FROM installations').get()).toEqual({ count: 0 });
  });

  it.each<[string, (env: TestBrokerEnv) => unknown, number, Envelope]>([
    [
      'the installation asks too often',
      async (env) => {
        updateAbuseControls(env, (controls) => { controls.discordOpenrouterIssueInstallation.maxRequests = 1; });
        await seedRequestEvent(env, { endpoint: ISSUE, installationId: HOME, observedAt: '2026-04-30T05:59:00.000Z' });
      },
      429,
      { code: 'rate_limited', class: 'retryable', subcode: 'installation_rate_limited', retryAfterMs: 840_000, message: `request rate limit exceeded for ${ISSUE}` },
    ],
    [
      'the address asks too often',
      async (env) => {
        updateAbuseControls(env, (controls) => { controls.discordOpenrouterIssueIp.maxRequests = 1; });
        await seedRequestEvent(env, { endpoint: ISSUE, ip: '198.51.100.44', observedAt: '2026-04-30T05:59:00.000Z' });
      },
      429,
      { code: 'rate_limited', class: 'retryable', subcode: 'ip_rate_limited', retryAfterMs: 840_000, message: `request rate limit exceeded for ${ISSUE}` },
    ],
    [
      'the installation is denied',
      (env) => insertSubjectHook(env, {
        hook_kind: 'denylist', subject_type: 'installation_id', subject_value: HOME,
        outcome_code: 'trial_not_eligible', outcome_class: 'terminal', reason: 'denied by hand',
      }),
      409,
      { code: 'trial_not_eligible', class: 'terminal', message: 'denied by hand' },
    ],
    [
      'the installation reaches its velocity cap',
      (env) => insertVelocityCapHook(env, {
        subject_type: 'installation_id', subject_value: HOME, max_requests: 1, window_minutes: 15,
        outcome_code: 'trial_unavailable', outcome_class: 'retryable', reason: 'capped by hand',
      }),
      503,
      { code: 'trial_unavailable', class: 'retryable', retryAfterMs: 900_000, message: 'capped by hand' },
    ],
    [
      'issuance is suspended',
      (env) => updateAbuseRuntimeState(env, (state) => {
        state.brake = { active: true, reason: 'manual', changedAt: NOW, changedBy: 'operator' };
      }),
      503,
      { code: 'issuance_suspended', class: 'retryable', subcode: 'manual', message: 'new entitlement issuance is temporarily suspended' },
    ],
  ])('does not ask Discord when %s', async (_name, configure, status, envelope) => {
    const signIn = await start();
    await configure(signIn.env);
    const outside = upstream();

    const refused = await postDiscordIssue(signIn.env, await issueRequest(signIn), {
      headers: { 'cf-connecting-ip': '198.51.100.44' },
    });

    expect(refused.status).toBe(status);
    expect(await refused.json()).toEqual(normalizedErrorEnvelope(envelope));
    expect(outside.calls()).toEqual([]);
    expect(await readSession(signIn)).toMatchObject({ status: 'pending' });
    expect(entitlements(signIn.env)).toEqual([]);
  });

  it('revokes the entitlement of a revoked installation that asks again', async () => {
    const env = createTestBrokerEnv();
    const keyPair = await createDeviceKeyPair();
    insertInstallation(env, HOME, keyPair.devicePublicKey, HARDWARE);
    insertEntitlement(env, { ...ISSUED, subject_ref: subjectOf(ME), installation_id: HOME });
    const signIn = await start(env, keyPair);
    insertSubjectHook(env, {
      hook_kind: 'revocation', subject_type: 'installation_id', subject_value: HOME,
      outcome_code: 'trial_not_eligible', outcome_class: 'terminal', reason: 'revoked by hand',
    });
    const outside = upstream();

    const refused = await postDiscordIssue(env, await issueRequest(signIn));

    expect(refused.status).toBe(409);
    expect(await refused.json()).toMatchObject({
      error: { code: 'trial_not_eligible', message: 'revoked by hand' }, managed_state: { lifecycle: 'revoked' },
    });
    expect(outside.calls()).toEqual([]);
    expect(entitlements(env)).toEqual([expect.objectContaining({ revoked: 1, managed_credential_ref: 'key-before' })]);
  });

  it.each<[string, Upstream, number, Envelope]>([
    [
      'Discord refuses the code', { tokenStatus: 500 }, 410,
      { code: 'challenge_expired', class: 'retryable', subcode: 'discord_oauth_failed', retryAfterMs: 0, message: 'Discord OAuth verification failed; restart Discord OAuth onboarding' },
    ],
    [
      'Discord does not show the account', { userStatus: 500 }, 410,
      { code: 'challenge_expired', class: 'retryable', subcode: 'discord_oauth_failed', retryAfterMs: 0, message: 'Discord OAuth verification failed; restart Discord OAuth onboarding' },
    ],
    [
      'the email is not verified', { user: { id: ME, verified: false } }, 409,
      { code: 'trial_not_eligible', class: 'terminal', subcode: 'discord_email_unverified', message: 'Discord email verification is required' },
    ],
    [
      'the account is one millisecond too new', { user: { id: accountMadeAt(Date.parse(NOW) - 30 * DAY + 1), verified: true } }, 409,
      { code: 'trial_not_eligible', class: 'terminal', subcode: 'discord_account_too_new', message: 'Discord account must be at least 30 days old' },
    ],
    [
      'the account has no valid identity', { user: { id: 'not-a-snowflake', verified: true } }, 409,
      { code: 'trial_not_eligible', class: 'terminal', subcode: 'discord_invalid_snowflake', message: 'Discord account identity is invalid' },
    ],
  ])('ends the sign-in without a key when %s', async (_name, options, status, envelope) => {
    const signIn = await start();
    const secrets = [signIn.state, String((await readSession(signIn)).pkce_code_verifier), 'the-code', 'discord-access-token'];
    const logged = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const outside = upstream(options);

    const refused = await postDiscordIssue(signIn.env, await issueRequest(signIn, { code: 'the-code' }));

    expect(refused.status).toBe(status);
    const answer = await refused.text();
    expect(JSON.parse(answer)).toEqual(normalizedErrorEnvelope(envelope));
    expectWithout(answer + shown(logged), secrets);
    expect(outside.calls()).not.toContain(`POST ${KEYS_URL}`);
    expect(await readSession(signIn)).toMatchObject({ status: 'failed', pkce_code_verifier: null });
    expect(entitlements(signIn.env)).toEqual([]);
  });

  it('accepts an account that is exactly 30 days old', async () => {
    const signIn = await start();
    upstream({ user: { id: accountAged(30), verified: true } });
    expect((await postDiscordIssue(signIn.env, await issueRequest(signIn))).status).toBe(200);
  });

  const lifetimeUsed: Envelope = {
    code: 'trial_not_eligible', class: 'terminal', subcode: 'discord_lifetime_used', message: 'Discord account has already used a managed trial',
  };
  const hardwareUsed: Envelope = {
    code: 'trial_not_eligible', class: 'terminal', subcode: 'hardware_duplicate', message: 'This device has already used a managed trial',
  };
  const alreadyIssuing: Envelope = {
    code: 'challenge_expired', class: 'retryable', subcode: 'discord_installation_already_issuing', retryAfterMs: 0,
    message: 'Discord managed entitlement is already issuing for this installation; restart Discord OAuth onboarding',
  };
  const notReserved: Envelope = {
    code: 'internal_error', class: 'retryable', subcode: 'entitlement_reservation_failed', message: 'Managed entitlement reservation failed',
  };
  const elsewhere = (env: TestBrokerEnv, hardware: string | null) => insertInstallation(env, ELSEWHERE, 'another-key', hardware);
  const usedStates = [
    ['active', { status: 'active' }],
    ['expired', { status: 'expired' }],
    ['revoked', { status: 'active', revoked: 1 }],
  ] as const;

  it.each<[string, (env: TestBrokerEnv) => unknown, number, Envelope]>([
    ['the account has a key on another installation', (env) => {
      elsewhere(env, 'hardware-elsewhere');
      insertEntitlement(env, { ...ISSUED, subject_ref: subjectOf(ME), installation_id: ELSEWHERE });
    }, 409, lifetimeUsed],
    ['the account is reserved without an entitlement', (env) => {
      elsewhere(env, 'hardware-elsewhere');
      insertEntitlement(env, { subject_ref: subjectOf(ME), installation_id: ELSEWHERE, status: 'issuing', budget_usd: null });
    }, 409, lifetimeUsed],
    ...usedStates.map(([name, state]): [string, (env: TestBrokerEnv) => unknown, number, Envelope] => [
      `the installation of an ${name} trial had this hardware`, (env) => {
        elsewhere(env, HARDWARE);
        insertEntitlement(env, { ...ISSUED, ...state, source: 'trial', subject_ref: ELSEWHERE, installation_id: ELSEWHERE });
      }, 409, hardwareUsed]),
    ...usedStates.map(([name, state]): [string, (env: TestBrokerEnv) => unknown, number, Envelope] => [
      `an ${name} Discord entitlement was given to this hardware`, (env) => {
        elsewhere(env, null);
        insertEntitlement(env, { ...ISSUED, ...state, subject_ref: subjectOf(SOMEONE_ELSE), installation_id: ELSEWHERE, hardware_hash: HARDWARE });
      }, 409, hardwareUsed]),
    ['another account used this installation and hardware', (env) => insertEntitlement(env, {
      ...ISSUED, subject_ref: subjectOf(SOMEONE_ELSE), installation_id: HOME, hardware_hash: HARDWARE,
    }), 409, hardwareUsed],
    ['a key made for this hardware is still being cleaned up', (env) => {
      elsewhere(env, HARDWARE);
      insertEntitlement(env, {
        subject_ref: subjectOf(SOMEONE_ELSE), installation_id: ELSEWHERE, status: 'cleanup_required', managed_credential_ref: 'orphan', hardware_hash: HARDWARE,
      });
    }, 409, hardwareUsed],
    ['another account is reserved on this installation', (env) => insertEntitlement(env, {
      subject_ref: subjectOf(SOMEONE_ELSE), installation_id: HOME, status: 'issuing', hardware_hash: 'hardware-before',
    }), 410, alreadyIssuing],
    ['the key of another account on this installation is still being cleaned up', (env) => insertEntitlement(env, {
      subject_ref: subjectOf(SOMEONE_ELSE), installation_id: HOME, status: 'cleanup_required', managed_credential_ref: 'orphan', hardware_hash: 'hardware-before',
    }), 410, alreadyIssuing],
    ['the reservation cannot be written', (env) => env.__db.exec(
      `CREATE TRIGGER fault BEFORE UPDATE ON installations BEGIN SELECT RAISE(ABORT, 'fault'); END`,
    ), 500, notReserved],
    ['today has used its keys', (env) => {
      updateAbuseControls(env, (controls) => { controls.newActiveEntitlementsPerDay.maxCount = 3; });
      insertEntitlement(env, { ...ISSUED, source: 'qq', subject_ref: 'ph-qq-subject-v1_today', status: 'delivery_pending', issue_ref: 'qq-issue', managed_credential_ref: 'qq-key', delivered_at: null });
      elsewhere(env, null);
      insertEntitlement(env, { ...ISSUED, subject_ref: subjectOf(SOMEONE_ELSE), installation_id: ELSEWHERE, revoked: 1 });
      insertInstallation(env, 'install-third', 'third-key', null);
      insertEntitlement(env, { subject_ref: subjectOf(accountAged(50)), installation_id: 'install-third', status: 'cleanup_required' });
    }, 503, {
      code: 'issuance_suspended', class: 'retryable', subcode: 'global_cap_reached', retryAfterMs: 18 * 60 * 60 * 1000, message: 'Daily managed issuance cap reached',
    }],
  ])('makes no key when %s', async (_name, seed, status, envelope) => {
    const env = createTestBrokerEnv();
    const keyPair = await createDeviceKeyPair();
    insertInstallation(env, HOME, keyPair.devicePublicKey, 'hardware-before');
    await seed(env);
    const before = { entitlements: entitlements(env), installations: env.__db.prepare('SELECT * FROM installations').all() };
    const signIn = await start(env, keyPair);
    const outside = upstream();
    const request = await issueRequest(signIn);

    const refused = await postDiscordIssue(env, request);

    expect(refused.status).toBe(status);
    expect(await refused.json()).toEqual(normalizedErrorEnvelope(envelope));
    expect(outside.calls()).toEqual([`POST ${TOKEN_URL}`, `GET ${USER_URL}`]);
    expect({ entitlements: entitlements(env), installations: env.__db.prepare('SELECT * FROM installations').all() }).toEqual(before);
    expect(await readSession(signIn)).toMatchObject({ status: 'failed', pkce_code_verifier: null });
    expect(await getManagedOperation(env.BROKER_DB, request.operation_id)).toMatchObject(
      envelope.class === 'terminal'
        ? { state: 'FAILED', client_action: 'action_required', failure_reason: 'terminal_provider_failure' }
        : { state: 'RETRY_READY', client_action: 'retry_authorized', attempt_count: 0, current_attempt_index: 0 },
    );
    expect((await listManagedOperationAttempts(env.BROKER_DB, request.operation_id)).map(({ outcome }) => outcome))
      .toEqual(envelope.class === 'terminal' ? ['cleaned'] : []);
  });

  it.each<[string, Upstream, string, string[]]>([
    ['the creation reply is lost', { create: 'lost' }, 'cleanup_required', ['was marked cleanup_required']],
    ['the creation is unavailable', { create: 503 }, 'cleanup_required', ['was marked cleanup_required']],
    ['the creation is rejected', { create: 400 }, 'issuing', []],
    ['the guardrail fails and the key is deleted', { guardrailFails: true }, 'issuing', []],
    ['the guardrail fails and the key stays', { guardrailFails: true, cleanupFails: true }, 'issuing', []],
  ])('reports only an unlocated key and reveals nothing when %s', async (_name, options, left, alerts) => {
    const signIn = await start();
    const secrets = secretsOf(signIn, await readSession(signIn));
    const logged = [vi.spyOn(console, 'error'), vi.spyOn(console, 'warn'), vi.spyOn(console, 'info')];
    for (const log of logged) log.mockImplementation(() => undefined);
    const outside = upstream({ ...options, user: { id: ME, verified: true, email: 'person@example.test' }, failure: secrets.join(' ') });

    const failed = await postDiscordIssue(signIn.env, await issueRequest(signIn, { code: 'the-code' }));

    expect(failed.status).toBe(500);
    const answer = await failed.text();
    expect(JSON.parse(answer)).toMatchObject({ error: { code: 'internal_error', class: 'retryable' } });
    expect(outside.alerts()).toEqual(alerts.map((text) => expect.stringContaining(text)));
    expectWithout([answer, ...logged.map(shown), ...outside.alerts()].join(), secrets);
    expect(entitlements(signIn.env).map(({ status }) => status)).toEqual([left]);
    expect(await readSession(signIn)).toMatchObject({ status: 'failed', pkce_code_verifier: null });
  });

  it('says so in the alert when an unlocated key cannot be recorded', async () => {
    const env = createTestBrokerEnv({
      beforeRun: ({ sql }) => {
        if (/UPDATE managed_entitlements\s+SET status = 'cleanup_required'/.test(sql)) throw new Error('fault');
      },
    });
    const signIn = await start(env);
    const outside = upstream({ create: 'lost' });

    expect((await postDiscordIssue(env, await issueRequest(signIn))).status).toBe(500);
    expect(outside.alerts()).toEqual([expect.stringContaining('cleanup_required state could not be confirmed')]);
  });

  it('still deletes the key and hides its secrets when the failed sign-in cannot be saved', async () => {
    let secrets: string[] = [];
    const env = createTestBrokerEnv({
      beforeRun: ({ sql }) => {
        if (sql.includes('UPDATE discord_oauth_sessions') && sql.includes("status = 'failed'")) {
          throw new Error(`not saved ${secrets.join(' ')}`);
        }
      },
    });
    const signIn = await start(env);
    secrets = secretsOf(signIn, await readSession(signIn));
    const logged = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const outside = upstream({ guardrailFails: true, user: { id: ME, verified: true, email: 'person@example.test' } });

    const failed = await postDiscordIssue(env, await issueRequest(signIn, { code: 'the-code' }));

    expect(failed.status).toBe(500);
    expect(shown(logged)).toContain('discord_oauth_session_fail_cleanup_failed');
    expectWithout((await failed.text()) + shown(logged), secrets);
    expect(outside.calls()).toContain(`DELETE ${KEYS_URL}/hash-child-1`);
  });

  it.each([
    ['while its key is being deleted', false],
    ['after deleting its key could not be saved', true],
  ])('answers a repeated request as finished %s', async (_name, faulty) => {
    let faults = 0;
    const env = createTestBrokerEnv({
      beforeRun: ({ sql, params }) => {
        if (faulty && sql.includes('DELETE FROM managed_entitlements') && params.includes('hash-child-1')) {
          faults += 1;
          throw new Error('fault');
        }
      },
    });
    const signIn = await start(env);
    const request = await issueRequest(signIn);
    let repeated: Response | undefined;
    upstream({ guardrailFails: true, onDelete: async () => { if (!faulty) repeated = await postDiscordIssue(env, request); } });

    expect((await postDiscordIssue(env, request)).status).toBe(500);
    repeated ??= await postDiscordIssue(env, request);

    expect(faults).toBe(faulty ? 1 : 0);
    expect(repeated.status).toBe(409);
    expect(await repeated.json()).toMatchObject({
      error: { code: 'challenge_invalid', class: 'security_fail', subcode: 'discord_oauth_session_failed' },
    });
  });

  it.each([
    ['the last key of the day', 1, ['hardware-a', 'hardware-b'], 503, 'global_cap_reached'],
    ['one device', 5, [HARDWARE, HARDWARE], 409, 'hardware_duplicate'],
  ])('gives %s to one of two accounts asking at once', async (_name, maxCount, hardware, status, subcode) => {
    let waiting = 0;
    const both = Promise.withResolvers<void>();
    const env = createTestBrokerEnv({
      beforeRun: ({ sql }) => {
        if (!/UPDATE managed_operations\s+SET hardware_hash = \?/.test(sql)) return;
        waiting += 1;
        if (waiting === 2) both.resolve();
        return both.promise;
      },
    });
    updateAbuseControls(env, (controls) => { controls.newActiveEntitlementsPerDay.maxCount = maxCount; });
    const signIns = [await start(env), await start(env, undefined, ELSEWHERE)];
    const outside = upstream({ users: { 'code-0': ME, 'code-1': SOMEONE_ELSE } });
    const requests = await Promise.all(signIns.map((signIn, at) =>
      issueRequest(signIn, { code: `code-${at}`, hardware_hash: hardware[at] })));

    const answers = await Promise.all(requests.map((request) => postDiscordIssue(env, request)));

    expect(waiting).toBe(2);
    expect(answers.map((answer) => answer.status).sort()).toEqual([200, status]);
    expect(await answers.find((answer) => answer.status === status)?.json()).toMatchObject({ error: { subcode } });
    expect(outside.calls().filter((call) => call === `POST ${KEYS_URL}`)).toHaveLength(1);
    expect(entitlements(env).map((entitlement) => entitlement.status)).toEqual(['delivery_pending']);
  });

  it('gives the last key of the new day to one of two attempts resumed at once', async () => {
    const env = createTestBrokerEnv();
    vi.setSystemTime(new Date('2026-04-30T23:40:00.000Z'));
    const signIns = [await start(env), await start(env, undefined, ELSEWHERE)];
    upstream({ users: { 'code-0': ME, 'code-1': SOMEONE_ELSE }, guardrailFails: true });
    const requests = await Promise.all(signIns.map((signIn, at) =>
      issueRequest(signIn, { code: `code-${at}`, hardware_hash: `hardware-${at}`, signed_at: '2026-04-30T23:40:00.000Z' })));
    for (const request of requests) expect((await postDiscordIssue(env, request)).status).toBe(500);
    updateAbuseControls(env, (controls) => { controls.newActiveEntitlementsPerDay.maxCount = 1; });
    vi.setSystemTime(new Date('2026-05-01T00:05:00.000Z'));
    let creating = 0;
    const bothDecided = Promise.withResolvers<void>();
    const outside = upstream({
      onCreate: () => {
        creating += 1;
        if (creating === 2) bothDecided.resolve();
        return bothDecided.promise;
      },
    });

    const answers = await Promise.all(requests.map(async ({ operation_id, resume_token, installation_id }) => {
      const answer = await resume(env, { operation_id, resume_token, installation_id });
      bothDecided.resolve();
      return answer;
    }));

    expect(answers.map(({ status }) => status).sort()).toEqual([200, 503]);
    expect(await answers.find(({ status }) => status === 503)?.json()).toMatchObject({
      error: { subcode: 'global_cap_reached', retry_after_ms: DAY - 5 * 60 * 1000 },
    });
    expect(outside.calls().filter((call) => call === `POST ${KEYS_URL}`)).toHaveLength(1);
  });

  it.each([
    ['too early', 7_999, 1, false],
    ['after eight seconds', 8_000, 1, true],
    ['on the fifth attempt', 8_000, 5, false],
  ])('takes back an unacknowledged key on resume: %s', async (_name, elapsed, attempts, reclaimed) => {
    const signIn = await start();
    const outside = upstream();
    const request = await issueRequest(signIn);
    expect((await postDiscordIssue(signIn.env, request)).status).toBe(200);
    signIn.env.__db.prepare('UPDATE managed_operations SET attempt_count = ?').run(attempts);
    vi.setSystemTime(new Date(Date.parse(NOW) + elapsed));

    const answer = await (await resume(signIn.env, request)).json();

    expect(answer).toMatchObject({ state: reclaimed ? 'RETRY_READY' : 'DELIVERY_PENDING' });
    expect(outside.calls().filter((call) => call === `DELETE ${KEYS_URL}/hash-child-1`)).toHaveLength(reclaimed ? 1 : 0);
  });

  it('does not offer a key to an account revoked while the key was being made', async () => {
    const signIn = await start();
    const outside = upstream({ onAssign: () => signIn.env.__db.exec('UPDATE managed_entitlements SET revoked = 1') });

    const response = await postDiscordIssue(signIn.env, await issueRequest(signIn));

    expect(response.status).toBe(500);
    expect(await response.text()).not.toContain('sk-child-1');
    expect(outside.calls()).toContain(`DELETE ${KEYS_URL}/hash-child-1`);
    expect(entitlements(signIn.env)).toEqual([expect.objectContaining({ revoked: 1, status: 'issuing', issued_at: null })]);
  });

  it('gives a key to a person whose old attempt has no key anywhere, once cron has read the whole listing', async () => {
    const env = createTestBrokerEnv();
    const operationId = buildManagedOperationId();
    const then = '2026-02-10T06:00:00.000Z';
    env.__db.prepare(
      `INSERT INTO managed_operations (operation_id, issue_source, subject_ref, installation_id, state, attempt_count, current_attempt_index,
         resume_token_hash, auth_expires_at, failure_reason, client_action, created_at, updated_at, cleanup_settled)
       VALUES (?, 'discord', ?, ?, 'FAILED', 1, 1, 'ph-mop-resume-v1_' || printf('%064d', 0), ?, 'authorization_expired', 'action_required', ?, ?, 1)`,
    ).run(operationId, subjectOf(ME), HOME, then, then, then);
    env.__db.prepare(
      `INSERT INTO managed_operation_attempts (operation_id, attempt_index, provider_key_name, outcome, created_at, updated_at,
         create_in_flight, legacy_cleanup_state, legacy_cleanup_checked_at, scan_offset)
       VALUES (?, 1, ?, 'cleaned', ?, ?, 0, 'pending', ?, 600)`,
    ).run(operationId, providerKeyNameForOperationAttempt(operationId, 'discord', 1), then, then, then);
    upstream({ otherKeys: 605 });

    await app.scheduled({ scheduledTime: Date.now() } as never, env as never, {} as never);
    const answer = await postDiscordIssue(env, await issueRequest(await start(env)));

    expect(answer.status).toBe(200);
    expect(await answer.json()).toMatchObject({ openrouter_api_key: 'sk-child-1' });
  });

  it('gives one key to a sign-in used twice at once', async () => {
    const signIn = await start();
    const outside = upstream();
    const request = await issueRequest(signIn);

    const answers = await Promise.all([postDiscordIssue(signIn.env, request), postDiscordIssue(signIn.env, request)]);

    expect(answers.map(({ status }) => status).sort()).toEqual([200, 409]);
    expect(outside.calls().filter((call) => call === `POST ${KEYS_URL}`)).toHaveLength(1);
    expect(entitlements(signIn.env)).toHaveLength(1);
  });
});

const ISSUED = {
  source: 'discord', status: 'active', managed_credential_ref: 'key-before', issued_at: NOW, expires_at: THREE_MONTHS_LATER, delivered_at: NOW,
} as const;

function entitlements(env: TestBrokerEnv): Body[] {
  return env.__db.prepare('SELECT * FROM managed_entitlements ORDER BY source, subject_ref').all();
}

function insertInstallation(env: TestBrokerEnv, id: string, devicePublicKey: string, hardware: string | null): void {
  env.__db.prepare(
    `INSERT INTO installations (
       installation_id, device_public_key, hardware_hash, hardware_hash_salt_version, app_version, created_at, last_seen_at
     ) VALUES (?, ?, ?, ?, '2.14.0', ?, ?)`,
  ).run(id, devicePublicKey, hardware, hardware ? 7 : null, NOW, NOW);
}

async function start(env = createTestBrokerEnv(), keyPair?: DeviceKeyPair, installationId = HOME): Promise<SignIn> {
  const pair = keyPair ?? (await createDeviceKeyPair());
  const response = await postDiscordStart(env, {
    installation_id: installationId, device_public_key: pair.devicePublicKey, redirect_uri: REDIRECT, app_version: '3.0.0',
  });
  expect(response.status).toBe(200);
  const body = (await response.json()) as { authorization_url: string; issue_nonce: string };
  const state = new URL(body.authorization_url).searchParams.get('state') ?? '';
  return { env, keyPair: pair, installationId, state, issueNonce: body.issue_nonce };
}

async function issueRequest(signIn: SignIn, overrides: Partial<SignedDiscordIssueRequestInput> = {}) {
  const signed = await signCanonicalDiscordIssueRequest(signIn.keyPair.privateKey, {
    installation_id: signIn.installationId,
    device_public_key: signIn.keyPair.devicePublicKey,
    state: signIn.state,
    code: 'discord-oauth-code',
    redirect_uri: REDIRECT,
    hardware_hash: HARDWARE,
    hardware_hash_salt_version: 7,
    app_version: '3.0.0',
    reason: 'llm_start',
    budget_usd: 0.07,
    model: 'google/gemma-4-26b-a4b-it',
    issue_nonce: signIn.issueNonce,
    signed_at: NOW,
    ...overrides,
  });
  return {
    ...signed,
    delivery_ack_supported: true,
    operation_id: buildManagedOperationId(),
    resume_token: buildManagedOperationResumeToken(),
  };
}

function resume(
  env: TestBrokerEnv,
  { operation_id, resume_token, installation_id }: { operation_id: string; resume_token: string; installation_id: string },
) {
  return app.request('http://broker.test/v1/providers/openrouter/managed-operation/resume', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ operation_id, resume_token, installation_id }),
  }, env);
}

async function readSession({ env, state }: SignIn): Promise<Body> {
  return env.__db.prepare('SELECT * FROM discord_oauth_sessions WHERE state_hash = ?').get(await sha256Base64Url(state)) as Body;
}

interface Upstream {
  user?: { id: string; verified: boolean; email?: string };
  users?: Record<string, string>;
  tokenStatus?: number;
  userStatus?: number;
  create?: 'lost' | 400 | 503;
  otherKeys?: number;
  guardrailFails?: boolean;
  cleanupFails?: boolean;
  failure?: string;
  onCreate?: () => Promise<void>;
  onAssign?: () => void;
  onDelete?: () => Promise<void>;
}

function upstream(options: Upstream = {}) {
  const requests: { call: string; body: string }[] = [];
  const keys = new Map<string, string>();
  const others = Array.from({ length: options.otherKeys ?? 0 }, (_, index) => [`other-${index}`, `other-${index}`]);
  const fails = (status: number) => Response.json({ error: { message: options.failure ?? 'failed' } }, { status });
  vi.stubGlobal('fetch', async (input: string | URL, init: RequestInit = {}) => {
    const url = String(input);
    const method = init.method ?? 'GET';
    const body = String(init.body ?? '');
    const call = `${method} ${url}`;
    requests.push({ call, body });
    if (call === `POST ${TOKEN_URL}`) {
      const code = new URLSearchParams(body).get('code') ?? '';
      return options.tokenStatus ? fails(options.tokenStatus) : Response.json({
        access_token: options.users ? code : 'discord-access-token', refresh_token: 'discord-refresh-token', token_type: 'Bearer',
      });
    }
    if (call === `GET ${USER_URL}`) {
      if (options.userStatus) return fails(options.userStatus);
      const token = (new Headers(init.headers).get('authorization') ?? '').replace('Bearer ', '');
      if (options.users) return Response.json({ id: options.users[token], verified: true });
      return token === 'discord-access-token' ? Response.json(options.user ?? { id: ME, verified: true }) : fails(401);
    }
    if (call.startsWith('POST https://discord.test/')) return new Response(null, { status: 204 });
    if (call === `POST ${KEYS_URL}`) {
      await options.onCreate?.();
      if (options.create === 'lost') throw new TypeError(options.failure ?? 'lost');
      if (options.create) return fails(options.create);
      const hash = `hash-child-${keys.size + 1}`;
      keys.set(hash, String(JSON.parse(body).name));
      return Response.json({ key: `sk-child-${keys.size}`, data: { hash } }, { status: 201 });
    }
    if (call === `POST ${GUARDRAIL_URL}`) {
      options.onAssign?.();
      return options.guardrailFails ? fails(500) : Response.json({ assigned_count: 1 });
    }
    if (url.startsWith(`${KEYS_URL}?`)) {
      const offset = Number(new URL(url).searchParams.get('offset'));
      return Response.json({ data: [...others, ...keys].slice(offset, offset + 100).map(([hash, name]) => ({ hash, name, limit: 0.07 })) });
    }
    if (options.cleanupFails) return fails(500);
    const hash = url.slice(KEYS_URL.length + 1);
    if (method === 'DELETE') {
      await options.onDelete?.();
      keys.delete(hash);
      return new Response(null, { status: 204 });
    }
    return keys.has(hash) ? Response.json({ data: { hash, disabled: true } }) : fails(404);
  });
  return {
    calls: () => requests.map(({ call }) => call),
    sent: (url: string) => requests.find(({ call }) => call === `POST ${url}`)?.body ?? '',
    alerts: () => requests.filter(({ call }) => call === `POST ${ALERT_URL}`).map(({ body }) => body),
  };
}

function secretsOf(signIn: SignIn, session: Body): string[] {
  return [
    signIn.state, String(session.pkce_code_verifier), 'the-code', 'discord-access-token', 'discord-refresh-token', ME,
    'person@example.test', 'sk-child-1',
  ];
}

function expectWithout(text: string, secrets: string[]): void {
  for (const secret of secrets) expect(text).not.toContain(secret);
}

function shown(log: { mock: { calls: unknown[][] } }): string {
  return JSON.stringify(log.mock.calls, (_key, value: unknown) =>
    value instanceof Error ? { name: value.name, message: value.message } : value);
}
