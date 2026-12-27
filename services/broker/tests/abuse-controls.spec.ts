import { createHash, createHmac } from 'node:crypto';

import type { Context } from 'hono';
import { describe, expect, it } from 'vitest';

import {
  checkEndpointRateLimit,
  checkVelocityCapHook,
  extractRequestNetworkMetadata,
  getBrokerAbuseControlsConfig,
  getBrokerAbuseRuntimeState,
  matchSubjectHook,
  persistBrokerAbuseRuntimeState,
  type RequestAbuseContext,
} from '../src/abuse-controls';
import type { BrokerEnv } from '../src/contract';
import {
  deriveStableNetworkIdentityDigest,
  normalizeNetworkIdentityIp,
  resolveNetworkIdentitySecrets,
} from '../src/network-identity';
import {
  DEFAULT_BROKER_ABUSE_CONTROLS,
  type BrokerAbuseControlsConfigValue,
  type BrokerEndpointRateLimitConfig,
} from '../src/persistence';
import {
  insertSubjectHook,
  insertVelocityCapHook,
  readAbuseRuntimeState,
  replaceAbuseControlsValue,
  replaceAbuseRuntimeStateValue,
  stableIpHookValue,
  updateAbuseControls,
} from './test-support/abuse-controls';
import { createTestBrokerEnv, insertEntitlement, seedRequestEvent, type TestBrokerEnv } from './test-support/sqlite-d1';

const now = new Date('2026-04-08T06:00:00.000Z');
const minutesAgo = (minutes: number) => new Date(now.getTime() - minutes * 60_000).toISOString();
const ip = '203.0.113.42';
const endpoint = 'POST /v1/trial/challenge';

function context(env: TestBrokerEnv, input: Partial<RequestAbuseContext> = {}): RequestAbuseContext {
  return {
    endpoint, now, ip: null, installationId: null, hardwareHash: null,
    networkIdentitySecrets: resolveNetworkIdentitySecrets(env), ...input,
  };
}

const requestLimits = Object.entries(DEFAULT_BROKER_ABUSE_CONTROLS).filter(
  (entry): entry is [keyof BrokerAbuseControlsConfigValue, BrokerEndpointRateLimitConfig] =>
    'endpoint' in entry[1] && 'windowMinutes' in entry[1] && entry[1].endpoint !== 'POST /v1/puri/token',
);

describe('request limits', () => {
  it.each(requestLimits)('applies %s to its own requests within its window', async (name, limit) => {
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => { Object.assign(controls[name], { maxRequests: 2, windowMinutes: 10 }); });
    const subject = (index: number) => limit.scope === 'ip'
      ? { ip, installationId: `installation-${index}` }
      : { ip: `198.51.100.${index}`, installationId: 'installation' };
    const check = (index: number, other = {}) => checkEndpointRateLimit(
      env.BROKER_DB, context(env, { endpoint: limit.endpoint, ...subject(index), ...other }),
    );
    for (const [index, observedAt] of [minutesAgo(11), minutesAgo(9), minutesAgo(1)].entries()) {
      await seedRequestEvent(env, { endpoint: limit.endpoint, ...subject(index), observedAt });
    }
    expect(await check(3)).toBeNull();

    await seedRequestEvent(env, { endpoint: limit.endpoint, ...subject(3), observedAt: now.toISOString() });

    expect(await check(4)).toMatchObject({
      status: 429, code: 'rate_limited', class: 'retryable', retryAfterMs: 60_000,
      subcode: limit.scope === 'ip' ? 'ip_rate_limited' : 'installation_rate_limited',
    });
    expect(await check(4, limit.scope === 'ip' ? { ip: '192.0.2.1' } : { installationId: 'other' })).toBeNull();
  });

  it.each(['ip', 'installation_id'] as const)('applies a velocity cap by %s across routes, except recovery requests', async (scope) => {
    const env = createTestBrokerEnv();
    insertVelocityCapHook(env, {
      subject_type: scope, subject_value: scope === 'ip' ? await stableIpHookValue(env, ip) : 'installation',
      max_requests: 1, window_minutes: 10, outcome_code: 'trial_unavailable', outcome_class: 'retryable',
      outcome_subcode: 'private-label', reason: 'too many requests', expires_at: '2026-04-08T06:01:00.000Z',
    });
    const request = context(env, { ip, installationId: 'installation' });
    for (const uncounted of [
      'POST /v1/trial/challenge/verify/success',
      'POST /v1/trial/challenge/verify/fail',
      'POST /v1/providers/openrouter/managed-operation/status',
      'POST /v1/providers/openrouter/managed-operation/resume',
      'POST /v1/providers/openrouter/managed-key-delivery/ack',
    ]) {
      await seedRequestEvent(env, { endpoint: uncounted, ip, installationId: 'installation', observedAt: minutesAgo(1) });
    }
    await seedRequestEvent(env, { endpoint, ip, installationId: 'installation', observedAt: minutesAgo(9) });
    expect(await checkVelocityCapHook(env.BROKER_DB, request)).toBeNull();

    await seedRequestEvent(env, { endpoint: 'GET /v1/trial/status', ip, installationId: 'installation', observedAt: minutesAgo(1) });

    expect(await checkVelocityCapHook(env.BROKER_DB, request)).toEqual({
      status: 503, code: 'trial_unavailable', class: 'retryable', subcode: null, retryAfterMs: 60_000, message: 'too many requests',
    });
    expect(await checkVelocityCapHook(env.BROKER_DB, context(env, { ip: '192.0.2.1', installationId: 'other' }))).toBeNull();
    expect(await checkVelocityCapHook(env.BROKER_DB, { ...request, now: new Date('2026-04-08T06:01:00.000Z') })).toBeNull();
  });
});

describe('subject hooks', () => {
  it.each([
    ['ip', 'denylist'], ['ip', 'reputation'], ['installation_id', 'denylist'], ['hardware_hash', 'reputation'],
  ] as const)('blocks a matching %s by %s until the hook ends', async (subject, kind) => {
    const env = createTestBrokerEnv();
    const values = { ip: await stableIpHookValue(env, ip), installation_id: 'installation', hardware_hash: 'hardware' };
    insertSubjectHook(env, {
      hook_kind: kind, subject_type: subject, subject_value: values[subject], outcome_code: 'trial_unavailable',
      outcome_class: 'security_fail', reason: 'blocked', expires_at: '2026-04-08T06:01:00.000Z',
    });
    const request = context(env, { ip, installationId: 'installation', hardwareHash: 'hardware' });

    expect(await matchSubjectHook(env.BROKER_DB, request)).toEqual({
      hookKind: kind, status: 503, code: 'trial_unavailable', class: 'security_fail', subcode: null,
      retryAfterMs: 60_000, message: 'blocked',
    });
    expect(await matchSubjectHook(env.BROKER_DB, { ...request, now: new Date('2026-04-08T06:01:00.000Z') })).toBeNull();
    expect(await matchSubjectHook(env.BROKER_DB, context(env, {
      ip: '192.0.2.1', installationId: 'other', hardwareHash: 'other',
    }))).toBeNull();
    env.__db.exec('UPDATE broker_abuse_subject_hooks SET active = 0');
    expect(await matchSubjectHook(env.BROKER_DB, request)).toBeNull();
  });

  it.each(['installation_id', 'hardware_hash'] as const)('revokes the entitlements of a revoked %s before other hooks', async (subject) => {
    const env = createTestBrokerEnv();
    for (const [installation, hardware] of [['revoked', 'hardware'], ['kept', 'other']]) {
      env.__db.prepare(`INSERT INTO installations
        (installation_id, device_public_key, app_version, hardware_hash, hardware_hash_salt_version) VALUES (?, ?, '1.2.3', ?, 7)`)
        .run(installation, `key-${installation}`, hardware);
      insertEntitlement(env, { installation_id: installation, status: 'active', budget_usd: 0.07 });
    }
    for (const kind of ['denylist', 'revocation'] as const) {
      insertSubjectHook(env, {
        hook_kind: kind, subject_type: subject, subject_value: subject === 'installation_id' ? 'revoked' : 'hardware',
        outcome_code: 'trial_not_eligible', outcome_class: 'security_fail',
      });
    }

    expect(await matchSubjectHook(env.BROKER_DB, context(env, { installationId: 'revoked', hardwareHash: 'hardware' })))
      .toMatchObject({ hookKind: 'revocation', status: 409 });
    expect(env.__db.prepare('SELECT installation_id, revoked FROM managed_entitlements ORDER BY installation_id').all()).toEqual([
      { installation_id: 'kept', revoked: 0 }, { installation_id: 'revoked', revoked: 1 },
    ]);
  });
});

describe('stored configuration', () => {
  it('starts a new database with the limits used when the stored ones are invalid', async () => {
    const env = createTestBrokerEnv();
    expect(await getBrokerAbuseControlsConfig(env.BROKER_DB)).toEqual(DEFAULT_BROKER_ABUSE_CONTROLS);
  });

  it.each([
    ['trialChallenge', undefined],
    ['trialChallenge', { maxRequests: 0 }],
    ['openrouterIssue', { scope: 'ip' }],
    ['newActiveEntitlementsPerDay', { maxCount: 0 }],
    ['immediateAlerts', { warning: 70, brake: 70 }],
    ['pendingDiscordOAuthSessions', { maxPerIp: -1 }],
    ['retention', { issueSuccessDays: 1.5 }],
    ['dailyReport', { hourUtc: 24 }],
    ['puriTokenIp', { maxRequests: 0 }],
    ['puriTokenInstallation', { maxRequests: Number.MAX_SAFE_INTEGER + 1 }],
    ['puriEnrollmentLongIp', { windowMinutes: 1441 }],
    ['puriEnrollmentShortIp', { endpoint: 'POST /v1/trial/challenge' }],
  ] as const)('falls back to safe limits when %s is %j', async (name, change) => {
    const env = createTestBrokerEnv();
    replaceAbuseControlsValue(env, {
      ...DEFAULT_BROKER_ABUSE_CONTROLS,
      trialStatus: { ...DEFAULT_BROKER_ABUSE_CONTROLS.trialStatus, maxRequests: 9999 },
      [name]: change && { ...DEFAULT_BROKER_ABUSE_CONTROLS[name], ...change },
    });
    expect(await getBrokerAbuseControlsConfig(env.BROKER_DB)).toEqual(DEFAULT_BROKER_ABUSE_CONTROLS);
  });

  it('keeps issue records for at least the reported day', async () => {
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => { controls.retention.issueSuccessDays = 1; });
    expect((await getBrokerAbuseControlsConfig(env.BROKER_DB)).retention.issueSuccessDays).toBe(2);
  });

  it('keeps the brake on when the alert state has the shape of an older Worker', async () => {
    const env = createTestBrokerEnv();
    const brake = { active: true, reason: 'manual', changedAt: '2026-04-08T06:05:00.000Z', changedBy: 'operator' };
    const dailyReport = { lastDeliveredAt: null, lastDeliveredDateUtc: null };
    replaceAbuseRuntimeStateValue(env, {
      brake, alertLatches: { warn1: true, warn2: false, warn3: false, critical: false }, dailyReport,
    });
    expect(await getBrokerAbuseRuntimeState(env.BROKER_DB)).toEqual({
      brake, alertLatches: { warning: true, warningObservedAt: null }, dailyReport,
    });
  });

  it.each(['the brake', 'the report'])('keeps a concurrent change when %s is saved first', async (first) => {
    const env = createTestBrokerEnv();
    const before = await getBrokerAbuseRuntimeState(env.BROKER_DB);
    const brake = { active: true, reason: 'global_threshold', changedAt: now.toISOString(), changedBy: 'system' } as const;
    const dailyReport = { lastDeliveredAt: now.toISOString(), lastDeliveredDateUtc: '2026-04-07' };
    const changes = [{ ...before, brake }, { ...before, dailyReport }];
    for (const after of first === 'the brake' ? changes : changes.reverse()) {
      expect(await persistBrokerAbuseRuntimeState(env.BROKER_DB, before, after)).toBe(true);
    }
    expect(readAbuseRuntimeState(env)).toMatchObject({ brake, dailyReport });
    expect(await persistBrokerAbuseRuntimeState(env.BROKER_DB, before, { ...before, brake: { ...brake, reason: 'manual' } })).toBe(false);
  });
});

describe('network identity', () => {
  it('takes the network of a request only from Cloudflare and stores no plain address', async () => {
    const env = createTestBrokerEnv();
    const request = new Request('https://broker.test', {
      headers: { 'cf-connecting-ip': ip, 'x-test-cf-asn': '24940', 'cf-asn': '15169', 'x-forwarded-for': '198.51.100.1' },
    });
    const read = (cf?: object) => extractRequestNetworkMetadata({
      env, req: { raw: Object.assign(request, { cf }), header: (name: string) => request.headers.get(name) ?? undefined },
    } as unknown as Context<BrokerEnv>, { secrets: resolveNetworkIdentitySecrets(env), now });

    const spoofed = await read();
    expect(spoofed.asn).toBeNull();
    const network = await read({ asn: 24940 });
    expect(network).toMatchObject({
      asn: 24940, legacyIp: null, legacyIpHash: null, legacyIpPrefixHash: null, ipKeyVersion: 1, ipEpoch: '2026-04-08',
      ipDigest: createHmac('sha256', env.NETWORK_IDENTITY_HMAC_SECRET)
        .update(`puripuly-heart:network-identity:v1\n1\n2026-04-08\nip\n${ip}`).digest('hex'),
    });
    expect(JSON.stringify(network)).not.toContain(createHash('sha256').update(ip).digest('hex'));
    expect(JSON.stringify(network)).not.toContain(ip);
  });

  it.each([
    ['203.000.113.042', '203.0.113.42'],
    [' ::FFFF:203.0.113.42 ', '203.0.113.42'],
    ['2001:DB8::1', '2001:db8:0:0:0:0:0:1'],
    ['2001:0db8:0000:0000:0000:0000:0000:0001', '2001:db8:0:0:0:0:0:1'],
    ['not-an-ip', null],
    ['999.0.113.42', null],
    ['2001:db8:::1', null],
  ])('reads the address %s as %s', (value, normalized) => {
    expect(normalizeNetworkIdentityIp(value)).toBe(normalized);
  });

  it('matches stored hooks with the current and the previous secret', async () => {
    const env = createTestBrokerEnv();
    Object.assign(env, {
      NETWORK_IDENTITY_HMAC_SECRET: 'new-secret', NETWORK_IDENTITY_HMAC_KEY_VERSION: '2',
      NETWORK_IDENTITY_HMAC_SECRET_PREVIOUS: 'old-secret', NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS: '1',
    });
    const digest = (secret: string, version: number) => createHmac('sha256', secret)
      .update(`puripuly-heart:network-identity:v1\n${version}\nstable\nip\n${ip}`).digest('hex');
    expect(await deriveStableNetworkIdentityDigest(resolveNetworkIdentitySecrets(env)!, ip, 'ip')).toEqual([
      { keyVersion: 2, digest: digest('new-secret', 2) }, { keyVersion: 1, digest: digest('old-secret', 1) },
    ]);
  });

  it('refuses incomplete secrets and versions', () => {
    const base = { NETWORK_IDENTITY_HMAC_SECRET: 'current', NETWORK_IDENTITY_HMAC_KEY_VERSION: '2' };
    expect(resolveNetworkIdentitySecrets(base)).toMatchObject({ currentVersion: 2, previous: null });
    for (const change of [
      ...[undefined, null, '', '0', '01', 'v1', '1.5', 0, -2].map((version) => ({ NETWORK_IDENTITY_HMAC_KEY_VERSION: version })),
      { NETWORK_IDENTITY_HMAC_SECRET: ' ' },
      { NETWORK_IDENTITY_HMAC_SECRET_PREVIOUS: 'old' },
      { NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS: '1' },
      { NETWORK_IDENTITY_HMAC_SECRET_PREVIOUS: 'old', NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS: '2' },
    ]) {
      expect(resolveNetworkIdentitySecrets({ ...base, ...change }), JSON.stringify(change)).toBeNull();
    }
  });
});
