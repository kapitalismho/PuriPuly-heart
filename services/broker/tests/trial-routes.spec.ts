import { afterEach, beforeEach, describe, expect, it, vi, type Mock } from 'vitest';

import app from '../src/index';
import { deriveManagedOpenRouterUserId } from '../src/openrouter-user-id';
import { MANAGED_TRANSLATION_START_MODELS } from '../src/trial-policy';
import { insertSubjectHook, updateAbuseControls } from './test-support/abuse-controls';
import { sha256Base64Url } from './test-support/hash';
import {
  createDeviceKeyPair,
  signCanonicalIssueRequest,
  signCanonicalStatusRequest,
  signCanonicalVerifyRequest,
  type DeviceKeyPair,
  type SignedIssueRequestInput,
  type SignedVerifyRequestInput,
} from './test-support/installation-proof';
import { createPendingReleaseSession, mockOpenRouterManagementApi } from './test-support/openrouter-issue';
import { createTestBrokerEnv, insertEntitlement, seedRequestEvent, type TestBrokerEnv } from './test-support/sqlite-d1';
import {
  getTrialStatus,
  issueChallenge,
  postIssue,
  postVerify,
  seedBoundEd25519Installation,
  type ChallengeResponse,
} from './test-support/trial-api';

const id = 'install-trial';
const hardwareHash = 'hardware-trial';
const appVersion = '1.2.3';
const start = Date.parse('2026-04-08T06:00:00.000Z');
const at = (seconds: number) => new Date(start + seconds * 1000).toISOString();

interface Release {
  keyPair: DeviceKeyPair;
  releaseToken: string;
}

type Upstream = Mock<(input: string | URL, init?: RequestInit) => Promise<Response>>;

function release(env: TestBrokerEnv, options: { keyPair?: DeviceKeyPair; installationId?: string; hardwareHash?: string } = {}) {
  return createPendingReleaseSession({ env, installationId: id, appVersion, hardwareHash, ...options });
}

function challengeFor(env: TestBrokerEnv, key: DeviceKeyPair, installationId = id) {
  return issueChallenge({ env, installationId, devicePublicKey: key.devicePublicKey, appVersion });
}

function postChallenge(env: TestBrokerEnv, key: DeviceKeyPair, installationId = id) {
  return app.request('http://broker.test/v1/trial/challenge', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ installation_id: installationId, device_public_key: key.devicePublicKey, app_version: appVersion }),
  }, env);
}

function verifyRequest(key: DeviceKeyPair, challenge: ChallengeResponse, changes: Partial<SignedVerifyRequestInput> = {}) {
  return signCanonicalVerifyRequest(key.privateKey, {
    installation_id: id,
    device_public_key: key.devicePublicKey,
    challenge: challenge.challenge,
    challenge_expires_at: challenge.challenge_expires_at,
    hardware_hash: hardwareHash,
    app_version: appVersion,
    signed_at: new Date().toISOString(),
    ...changes,
  });
}

function issueRequest({ keyPair, releaseToken }: Release, changes: Partial<SignedIssueRequestInput> = {}) {
  return signCanonicalIssueRequest(keyPair.privateKey, {
    installation_id: id,
    device_public_key: keyPair.devicePublicKey,
    release_token: releaseToken,
    hardware_hash: hardwareHash,
    reason: 'llm_start',
    budget_usd: 0.07,
    model: 'google/gemma-4-26b-a4b-it',
    signed_at: new Date().toISOString(),
    ...changes,
  });
}

async function getStatus(env: TestBrokerEnv, key: DeviceKeyPair, changes: { signedAt?: string; sentAt?: string } = {}) {
  const signed = await signCanonicalStatusRequest(key.privateKey, {
    installation_id: id, timestamp: changes.signedAt ?? new Date().toISOString(),
  });
  return getTrialStatus({ env, installationId: id, headers: {
    'X-Puripuly-Timestamp': changes.sentAt ?? signed.timestamp, 'X-Puripuly-Signature': signed.signature,
  } });
}

async function expectRefusal(response: Response, status: number, code: string, subcode: string | null) {
  expect({ status: response.status, body: await response.json() }).toMatchObject({ status, body: { error: { code, subcode } } });
}

const entitlement = (env: TestBrokerEnv) => env.__db.prepare(
  `SELECT status, revoked, managed_credential_ref, budget_usd, issued_at, expires_at, release_token_hash, release_token_expires_at
     FROM managed_entitlements WHERE installation_id = ?`,
).get(id);

const createdKeys = (upstream: { fetchMock: Upstream }) => upstream.fetchMock.mock.calls
  .filter(([url, init]) => String(url).endsWith('/api/v1/keys') && init?.method === 'POST')
  .map(([, init]) => JSON.parse(String(init?.body)) as Record<string, unknown>);

const deletedKeys = (upstream: { fetchMock: Upstream }) => upstream.fetchMock.mock.calls
  .filter(([, init]) => init?.method === 'DELETE')
  .map(([url]) => String(url).split('/').at(-1));

describe('original trial routes', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(start);
  });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it.each(['ml-dsa-44', 'ed25519'] as const)('gives one budgeted key to an installation proven with %s', async (algorithm) => {
    const upstream = mockOpenRouterManagementApi();
    const env = createTestBrokerEnv();
    const key = await createDeviceKeyPair(algorithm);
    if (algorithm === 'ed25519') seedBoundEd25519Installation(env.__db, id, key.devicePublicKey);

    const released = await release(env, { keyPair: key });
    expect(released).toMatchObject({
      releaseToken: expect.stringMatching(/^[A-Za-z0-9_-]{43}$/u), releaseTokenExpiresAt: at(900),
    });
    expect(entitlement(env)).toMatchObject({
      status: 'available', managed_credential_ref: null, release_token_hash: await sha256Base64Url(released.releaseToken),
    });

    const request = await issueRequest(released);
    const response = await postIssue(env, request);
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      openrouter_api_key: upstream.childKey.rawKey,
      openrouter_user_id: await deriveManagedOpenRouterUserId({
        installationId: id, secret: env.OPENROUTER_MANAGED_USER_HMAC_SECRET,
      }),
      managed_credential_ref: upstream.childKey.hash,
      managed_state: { lifecycle: 'active', managed_availability: true },
      expires_at: '2026-07-08T06:00:00.000Z',
      budget_usd: 0.07,
      model: 'google/gemma-4-26b-a4b-it',
    });
    expect(createdKeys(upstream)).toEqual([{
      name: expect.stringContaining(`puripuly-heart:${id}:`), limit: 0.07, limit_reset: null,
      include_byok_in_limit: false, expires_at: '2026-07-08T06:00:00.000Z',
    }]);
    expect(upstream.fetchMock.mock.calls[1]).toMatchObject([
      'https://openrouter.ai/api/v1/guardrails/test-managed-guardrail-id/assignments/keys',
      { body: JSON.stringify({ key_hashes: [upstream.childKey.hash] }) },
    ]);
    expect(env.__db.prepare('SELECT installation_id, managed_credential_ref FROM broker_issue_success_events').all())
      .toEqual([{ installation_id: id, managed_credential_ref: upstream.childKey.hash }]);

    await expectRefusal(await postIssue(env, request), 409, 'trial_not_eligible', 'managed_key_unrecoverable');
    const again = await postVerify(env, await verifyRequest(key, await challengeFor(env, key)));
    await expectRefusal(again, 409, 'trial_not_eligible', 'lifecycle_not_eligible');
    expect(createdKeys(upstream)).toHaveLength(1);
  });

  it('makes one key when the same release is used twice at once', async () => {
    const upstream = mockOpenRouterManagementApi();
    const env = createTestBrokerEnv();
    const request = await issueRequest(await release(env));

    const responses = await Promise.all([postIssue(env, request), postIssue(env, request)]);

    expect(responses.map(({ status }) => status).sort()).toEqual([200, 409]);
    expect(createdKeys(upstream)).toHaveLength(1);
  });

  it.each([{ challenge: 'A'.repeat(43) }, { challenge_expires_at: at(301) }])('refuses a signed answer to %j, which it did not set', async (forged) => {
    const env = createTestBrokerEnv();
    const key = await createDeviceKeyPair();
    const request = await verifyRequest(key, { ...await challengeFor(env, key), ...forged });
    await expectRefusal(await postVerify(env, request), 401, 'challenge_invalid', null);
  });

  it('spends a challenge once, even when it is answered twice at once', async () => {
    const env = createTestBrokerEnv();
    const key = await createDeviceKeyPair();
    const request = await verifyRequest(key, await challengeFor(env, key));

    const responses = await Promise.all([postVerify(env, request), postVerify(env, request)]);

    expect(responses.map(({ status }) => status).sort()).toEqual([200, 409]);
    await expectRefusal(await postVerify(env, request), 404, 'challenge_invalid', 'challenge_not_found');
  });

  it.each([
    ['verify', 'hardware_hash', 'hardware-other'],
    ['verify', 'app_version', '9.9.9'],
    ['verify', 'signed_at', at(1)],
    ['issue', 'hardware_hash', 'hardware-other'],
    ['issue', 'model', 'google/gemma-4-31b-it'],
    ['issue', 'release_token', 'A'.repeat(43)],
    ['issue', 'signed_at', at(1)],
    ['status', 'timestamp', at(1)],
  ] as const)('refuses %s when %s was changed after signing', async (route, field, value) => {
    const upstream = mockOpenRouterManagementApi();
    const env = createTestBrokerEnv();
    const released = await release(env);
    const key = released.keyPair;
    const send = {
      verify: async () => postVerify(env, { ...await verifyRequest(key, await challengeFor(env, key)), [field]: value }),
      issue: async () => postIssue(env, { ...await issueRequest(released), [field]: value }),
      status: () => getStatus(env, key, { sentAt: value }),
    };

    await expectRefusal(await send[route](), 401, 'challenge_invalid', 'signature_mismatch');
    expect(entitlement(env)).toMatchObject({ status: 'available', managed_credential_ref: null });
    expect(upstream.fetchMock).not.toHaveBeenCalled();
  });

  it.each([-61, -60, 60, 61])('accepts proofs signed within 60 seconds of Broker time (%i s)', async (seconds) => {
    mockOpenRouterManagementApi();
    const env = createTestBrokerEnv();
    const released = await release(env);
    const key = released.keyPair;
    const other = await createDeviceKeyPair();
    const challenge = await challengeFor(env, other, 'install-other');
    const responses = [
      await postVerify(env, await verifyRequest(other, challenge, {
        installation_id: 'install-other', hardware_hash: 'hardware-other', signed_at: at(seconds),
      })),
      await postIssue(env, await issueRequest(released, { signed_at: at(seconds) })),
      await getStatus(env, key, { signedAt: at(seconds) }),
    ];

    for (const response of responses) {
      if (Math.abs(seconds) <= 60) expect(response.status).toBe(200);
      else await expectRefusal(response, 401, 'challenge_invalid', 'timestamp_skew');
    }
  });

  it('ends a challenge after five minutes and a release after fifteen', async () => {
    const upstream = mockOpenRouterManagementApi();
    const env = createTestBrokerEnv();
    const key = await createDeviceKeyPair();
    const challenge = await challengeFor(env, key);
    expect(challenge.challenge_expires_at).toBe(at(300));
    vi.setSystemTime(start + 300_001);
    await expectRefusal(await postVerify(env, await verifyRequest(key, challenge)), 410, 'challenge_expired', null);

    vi.setSystemTime(start);
    const released = await release(env, { keyPair: key });
    vi.setSystemTime(start + 900_001);
    const expired = await postIssue(env, await issueRequest(released));
    expect(expired.status).toBe(410);
    expect(await expired.json()).toEqual({
      error: {
        code: 'challenge_expired', class: 'retryable', subcode: 'release_token_expired', retry_after_ms: 0,
        message: 'release_token has expired and must be reissued',
      },
      managed_state: { lifecycle: 'pending_release', managed_availability: true },
      current_entitlement: { provider: 'OpenRouter', budget_usd: 0.07, issued_at: null, expires_at: null },
    });
    expect(upstream.fetchMock).not.toHaveBeenCalled();
  });

  it('refuses unknown and replaced release tokens', async () => {
    const upstream = mockOpenRouterManagementApi();
    const env = createTestBrokerEnv();
    const released = await release(env);
    await expectRefusal(await postIssue(env, await issueRequest({ ...released, releaseToken: 'A'.repeat(43) })),
      401, 'challenge_invalid', 'release_token_invalid');

    await challengeFor(env, released.keyPair);
    await expectRefusal(await postIssue(env, await issueRequest(released)), 401, 'challenge_invalid', 'release_token_invalid');
    const renewed = await release(env, { keyPair: released.keyPair });
    await expectRefusal(await postIssue(env, await issueRequest(released)), 401, 'challenge_invalid', 'release_token_invalid');
    expect(upstream.fetchMock).not.toHaveBeenCalled();
    expect((await postIssue(env, await issueRequest(renewed))).status).toBe(200);
  });

  it('keeps each installation with its registered key', async () => {
    const upstream = mockOpenRouterManagementApi();
    const env = createTestBrokerEnv();
    const released = await release(env);
    const challenge = await challengeFor(env, released.keyPair);
    const other = await createDeviceKeyPair();
    const stored = env.__db.prepare('SELECT * FROM installations').all();

    await expectRefusal(await postChallenge(env, other), 409, 'trial_not_eligible', 'installation_binding_mismatch');
    await expectRefusal(await postChallenge(env, released.keyPair, 'install-other'), 409, 'trial_not_eligible', 'device_public_key_registered');
    await expectRefusal(await postVerify(env, await verifyRequest(other, challenge)), 409, 'trial_not_eligible', 'installation_binding_mismatch');
    await expectRefusal(await postIssue(env, await issueRequest({ ...released, keyPair: other })), 409, 'trial_not_eligible', 'installation_binding_mismatch');
    await expectRefusal(await postChallenge(env, await createDeviceKeyPair('ed25519'), 'install-new'), 426, 'invalid_request', 'installation_upgrade_required');

    expect(env.__db.prepare('SELECT * FROM installations').all()).toEqual(stored);
    expect(upstream.fetchMock).not.toHaveBeenCalled();
  });

  it.each([
    ['a trial waiting for its key', { status: 'pending_release', verified_hardware_hash: hardwareHash, verified_hardware_hash_salt_version: 7 }],
    ['an active key', { status: 'active', verified_hardware_hash: hardwareHash, verified_hardware_hash_salt_version: 7 }],
    ['an active key issued before hardware was stored with it', { status: 'active' }],
    ['a revoked key', { status: 'revoked', verified_hardware_hash: hardwareHash, verified_hardware_hash_salt_version: 7 }],
  ] as const)('refuses hardware that already has %s', async (_name, earlier) => {
    const env = createTestBrokerEnv();
    env.__db.prepare(`INSERT INTO installations (installation_id, device_public_key, app_version, hardware_hash, hardware_hash_salt_version)
      VALUES ('install-earlier', 'earlier-key', '1.0.0', ?, 7)`).run(hardwareHash);
    insertEntitlement(env, { installation_id: 'install-earlier', budget_usd: 0.07, managed_credential_ref: 'earlier-ref', ...earlier });
    const key = await createDeviceKeyPair();

    await expectRefusal(await postVerify(env, await verifyRequest(key, await challengeFor(env, key))),
      409, 'trial_not_eligible', 'hardware_duplicate');
    expect(entitlement(env)).toBeUndefined();
  });

  it('refuses hardware other than the hardware that was verified', async () => {
    const upstream = mockOpenRouterManagementApi();
    const env = createTestBrokerEnv();
    const released = await release(env);
    await expectRefusal(await postIssue(env, await issueRequest(released, { hardware_hash: 'hardware-other' })),
      409, 'trial_not_eligible', 'hardware_duplicate');
    env.__db.prepare('UPDATE installations SET hardware_hash_salt_version = 8').run();
    await expectRefusal(await postIssue(env, await issueRequest(released)), 409, 'trial_not_eligible', 'hardware_duplicate');
    expect(upstream.fetchMock).not.toHaveBeenCalled();
  });

  it.each(['issuing', 'delivery_pending', 'cleanup_required'])('leaves a Discord sign-in that is %s alone', async (status) => {
    const upstream = mockOpenRouterManagementApi();
    const env = createTestBrokerEnv();
    const released = await release(env);
    const challenge = await challengeFor(env, released.keyPair);
    env.__db.prepare(`UPDATE managed_entitlements SET source = 'discord', subject_ref = 'discord-person', status = ?,
      release_session_ref = 'session', release_token_hash = ?, release_token_expires_at = ?`)
      .run(status, await sha256Base64Url(released.releaseToken), at(900));
    const stored = env.__db.prepare('SELECT * FROM managed_entitlements').all();

    await expectRefusal(await postVerify(env, await verifyRequest(released.keyPair, challenge)), 409, 'trial_not_eligible', 'lifecycle_not_eligible');
    await expectRefusal(await postChallenge(env, released.keyPair), 409, 'trial_not_eligible', 'lifecycle_not_eligible');
    await expectRefusal(await postIssue(env, await issueRequest(released)), 401, 'challenge_invalid', 'release_token_invalid');
    expect(env.__db.prepare('SELECT * FROM managed_entitlements').all()).toEqual(stored);
    expect(upstream.fetchMock).not.toHaveBeenCalled();
  });

  it.each([
    { reason: 'decision_start' },
    { budget_usd: 0.06 },
    { budget_usd: 0.08 },
    { model: 'perplexity/pplx-decider-v1.3:free' },
    { installation_id: 'install\ntrial' },
    { hardware_hash: ' ' },
    { hardware_hash: 'h'.repeat(129) },
    { signed_at: 'Wed, 08 Apr 2026 06:00:00 GMT' },
    { hardware_hash: undefined },
    { release_token: 'short' },
  ])('makes no key for %j', async (changes) => {
    const upstream = mockOpenRouterManagementApi();
    const env = createTestBrokerEnv();
    const released = await release(env);
    await expectRefusal(await postIssue(env, await issueRequest(released, changes)), 400, 'invalid_request', null);
    expect(upstream.fetchMock).not.toHaveBeenCalled();
    expect((await postIssue(env, await issueRequest(released, { model: MANAGED_TRANSLATION_START_MODELS.at(-1)! }))).status).toBe(200);
  });

  it('accepts the models that released apps ask for', () => {
    expect(MANAGED_TRANSLATION_START_MODELS).toEqual(expect.arrayContaining([
      'google/gemma-4-26b-a4b-it',
      'google/gemma-4-31b-it',
      'deepseek/deepseek-v4.1-flash-1214',
      'deepseek/deepseek-v4.1-flash-1017',
    ]));
  });

  it.each([
    ['activation fails', "SET status = 'active'", 'success'],
    ['recording the issue fails', 'INSERT INTO broker_issue_success_events', 'success'],
    ['activation and deletion fail', "SET status = 'active'", 'cleanup_failure'],
    ['OpenRouter answers without a key reference', null, 'malformed_create'],
  ] as const)('spends the release and leaves no usable key when %s', async (_name, brokenSql, mode) => {
    const log = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const upstream = mockOpenRouterManagementApi({ mode });
    const env = createTestBrokerEnv({ beforeRun: ({ sql }) => {
      if (brokenSql && sql.includes(brokenSql)) throw new Error('synthetic D1 failure');
    } });
    const released = await release(env);
    const request = await issueRequest(released);

    const failed = await postIssue(env, request);
    const body = await failed.text();
    expect({ status: failed.status, body: JSON.parse(body) }).toMatchObject({
      status: 500, body: { error: { code: 'internal_error', class: 'retryable' }, managed_state: { lifecycle: 'pending_release' } },
    });
    expect(deletedKeys(upstream)).toEqual(mode === 'malformed_create' ? [] : [upstream.childKey.hash]);
    expect(entitlement(env)).toMatchObject({ status: 'available', managed_credential_ref: null, release_token_hash: null });
    await expectRefusal(await postIssue(env, request), 401, 'challenge_invalid', 'release_token_invalid');
    expect(createdKeys(upstream)).toHaveLength(1);

    const audits = log.mock.calls.filter(([event]) => event === 'managed_child_key_orphan_audit').map(([, details]) => details);
    expect(audits).toEqual(mode === 'success' ? [] : [expect.objectContaining({
      installation_id: id, managed_credential_ref: mode === 'malformed_create' ? null : upstream.childKey.hash,
    })]);
    for (const secret of [upstream.childKey.rawKey, released.releaseToken, env.OPENROUTER_MANAGEMENT_API_KEY]) {
      expect(body + JSON.stringify(log.mock.calls)).not.toContain(secret);
    }
  });

  it.each([
    ['none', null, true, 'discord_required'],
    ['pending_release', { status: 'pending_release', issued_at: null, expires_at: null }, true, 'pending_release'],
    ['active', { status: 'active', issued_at: at(-3600), expires_at: at(3600) }, true, 'active'],
    ['expired', { status: 'active', issued_at: at(-3600), expires_at: at(-1) }, false, 'active'],
    ['revoked', { status: 'revoked', issued_at: at(-3600), expires_at: at(3600) }, false, 'revoked'],
  ] as const)('reports only the public state of a trial that is %s', async (lifecycle, stored, available, reason) => {
    const env = createTestBrokerEnv();
    const key = await createDeviceKeyPair();
    await challengeFor(env, key);
    if (stored) {
      insertEntitlement(env, {
        installation_id: id, budget_usd: 0.04, managed_credential_ref: 'private-ref', release_session_ref: 'private-session',
        release_token_hash: 'private-hash', release_token_expires_at: at(900), ...stored,
      });
    }

    const response = await getStatus(env, key);

    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      managed_state: { lifecycle, managed_availability: available },
      current_entitlement: stored && {
        provider: 'OpenRouter', budget_usd: 0.04, issued_at: stored.issued_at, expires_at: stored.expires_at,
      },
      onboarding_eligibility: { eligible: !stored, reason, requires_discord_oauth: !stored },
    });
  });

  it('counts only proven requests toward the limit of an installation', async () => {
    mockOpenRouterManagementApi();
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => {
      controls.trialChallengeVerify.maxRequests = 1;
      controls.openrouterIssue.maxRequests = 1;
      controls.trialStatus.maxRequests = 1;
    });
    const key = await createDeviceKeyPair();
    const stranger = await createDeviceKeyPair();
    const challenge = await challengeFor(env, key);
    const forged = { ...await verifyRequest(stranger, challenge), device_public_key: key.devicePublicKey };
    await expectRefusal(await postVerify(env, forged), 401, 'challenge_invalid', 'signature_mismatch');
    const verified = await postVerify(env, await verifyRequest(key, challenge));
    expect(verified.status).toBe(200);
    const released = { keyPair: key, releaseToken: (await verified.json() as { release_token: string }).release_token };

    await expectRefusal(await getStatus(env, stranger), 401, 'challenge_invalid', 'signature_mismatch');
    expect((await getStatus(env, key)).status).toBe(200);
    await expectRefusal(await getStatus(env, key), 429, 'rate_limited', 'installation_rate_limited');

    const forgedIssue = { ...await issueRequest({ ...released, keyPair: stranger }), device_public_key: key.devicePublicKey };
    await expectRefusal(await postIssue(env, forgedIssue), 401, 'challenge_invalid', 'signature_mismatch');
    await seedRequestEvent(env, { endpoint: 'POST /v1/providers/openrouter/issue', installationId: id, observedAt: at(0) });
    await expectRefusal(await postIssue(env, await issueRequest(released)), 429, 'rate_limited', 'installation_rate_limited');
    vi.setSystemTime(start + 60_000);
    env.__db.prepare("DELETE FROM broker_request_events WHERE endpoint = 'POST /v1/providers/openrouter/issue'").run();
    expect((await postIssue(env, await issueRequest(released))).status).toBe(200);

    const again = await verifyRequest(key, await challengeFor(env, key));
    await expectRefusal(await postVerify(env, again), 429, 'rate_limited', 'installation_rate_limited');
  });

  it('limits new challenges by network address', async () => {
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => { controls.trialChallenge.maxRequests = 1; });
    const from = async (installationId: string, ip: string) => app.request('http://broker.test/v1/trial/challenge', {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'cf-connecting-ip': ip },
      body: JSON.stringify({
        installation_id: installationId, device_public_key: (await createDeviceKeyPair()).devicePublicKey, app_version: appVersion,
      }),
    }, env);
    expect((await from('install-1', '203.0.113.10')).status).toBe(200);
    await expectRefusal(await from('install-2', '203.0.113.10'), 429, 'rate_limited', 'ip_rate_limited');
    expect((await from('install-3', '198.51.100.10')).status).toBe(200);
  });

  it('refuses a blocked installation on every route', async () => {
    const upstream = mockOpenRouterManagementApi();
    const env = createTestBrokerEnv();
    const released = await release(env);
    const challenge = await challengeFor(env, released.keyPair);
    insertSubjectHook(env, {
      hook_kind: 'denylist', subject_type: 'installation_id', subject_value: id,
      outcome_code: 'trial_unavailable', outcome_class: 'security_fail', outcome_subcode: 'private-label',
    });
    for (const response of [
      await postChallenge(env, released.keyPair),
      await postVerify(env, await verifyRequest(released.keyPair, challenge)),
      await postIssue(env, await issueRequest(released)),
      await getStatus(env, released.keyPair),
    ]) {
      await expectRefusal(response, 503, 'trial_unavailable', null);
    }
    expect(upstream.fetchMock).not.toHaveBeenCalled();
  });
});
