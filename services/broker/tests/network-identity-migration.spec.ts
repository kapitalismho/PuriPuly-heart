import { describe, expect, it } from 'vitest';

import { checkEndpointRateLimit, matchSubjectHook } from '../src/abuse-controls';
import {
  deriveStableNetworkIdentityDigest,
  normalizeNetworkIdentityIp,
  resolveNetworkIdentitySecrets,
  resolveRequestNetworkIdentity,
} from '../src/network-identity';
import { resolveNetworkIdentityMaxWindowMinutes, runNetworkIdentityBackfill } from '../src/network-identity-migration';
import { insertSubjectHook, insertVelocityCapHook, updateAbuseControls } from './test-support/abuse-controls';
import { readBrokerMigrationSql } from './test-support/migrations';
import { createTestBrokerEnv, seedRequestEvent, testNetworkIdentitySecrets, type TestBrokerEnv } from './test-support/sqlite-d1';

const NOW = new Date('2026-09-01T10:00:00.000Z');
const ENDPOINT = 'POST /v1/auth/qq/assert';
const IP = '203.0.113.90';
const denied = { outcome_code: 'trial_unavailable', outcome_class: 'terminal' };

const request = (env: TestBrokerEnv, ip = IP) => ({
  endpoint: ENDPOINT, now: NOW, ip, installationId: null, hardwareHash: null, networkIdentitySecrets: testNetworkIdentitySecrets(env),
});

const stored = (env: TestBrokerEnv, sql: string) => env.__db.prepare(sql).all();

function insertRawRequest(env: TestBrokerEnv, ip: string, observedAt: string) {
  env.__db.prepare('INSERT INTO broker_request_events (endpoint, ip, observed_at) VALUES (?, ?, ?)').run(ENDPOINT, ip, observedAt);
}

describe('request limits by network identity', () => {
  it('counts requests stored under the previous secret', async () => {
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => { controls.qqAuthAssertIp.maxRequests = 1; });
    for (const observedAt of ['2026-09-01T09:59:00.000Z', '2026-09-01T09:59:30.000Z']) {
      await seedRequestEvent(env, { endpoint: ENDPOINT, ip: IP, observedAt });
    }
    Object.assign(env, {
      NETWORK_IDENTITY_HMAC_SECRET: 'new-secret', NETWORK_IDENTITY_HMAC_KEY_VERSION: '2',
      NETWORK_IDENTITY_HMAC_SECRET_PREVIOUS: env.NETWORK_IDENTITY_HMAC_SECRET, NETWORK_IDENTITY_HMAC_KEY_VERSION_PREVIOUS: '1',
    });

    expect(await checkEndpointRateLimit(env.BROKER_DB, request(env))).toMatchObject({ status: 429, subcode: 'ip_rate_limited' });
    expect(await checkEndpointRateLimit(env.BROKER_DB, request(env, '203.0.113.91'))).toBeNull();
  });

  it('counts requests of every UTC day in the window', async () => {
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => {
      controls.qqAuthAssertIp.maxRequests = 2;
      controls.qqAuthAssertIp.windowMinutes = 2880;
    });
    for (const observedAt of ['2026-08-30T12:00:00.000Z', '2026-08-31T12:00:00.000Z', '2026-09-01T09:50:00.000Z']) {
      await seedRequestEvent(env, { endpoint: ENDPOINT, ip: IP, observedAt });
    }

    expect(await checkEndpointRateLimit(env.BROKER_DB, request(env))).toMatchObject({ status: 429, subcode: 'ip_rate_limited' });
    expect(await checkEndpointRateLimit(env.BROKER_DB, request(env, '203.0.113.91'))).toBeNull();
  });
});

describe('move from stored addresses to digests', () => {
  const readsHooks = 'SELECT subject_value FROM broker_abuse_subject_hooks UNION ALL SELECT subject_value FROM broker_velocity_cap_hooks';

  it('keeps hooks working and purges addresses only after all of them are converted', async () => {
    const env = createTestBrokerEnv({ throughMigration: '0019_managed_referral_settlement.sql' });
    const secrets = resolveNetworkIdentitySecrets(env)!;
    const threeDaysAgo = new Date('2026-08-29T10:00:00.000Z');
    insertRawRequest(env, IP, threeDaysAgo.toISOString());
    insertRawRequest(env, 'not-an-ip', NOW.toISOString());
    insertSubjectHook(env, { hook_kind: 'denylist', subject_type: 'ip', subject_value: IP, ...denied });
    insertVelocityCapHook(env, { subject_type: 'ip', subject_value: IP, max_requests: 9, window_minutes: 10_080, ...denied });
    env.__db.exec(readBrokerMigrationSql('0020_network_identity_hmac.sql'));
    const purge = () => env.__db.exec(readBrokerMigrationSql('0021_network_identity_purge.sql'));

    expect(await runNetworkIdentityBackfill(env.BROKER_DB, null, NOW)).toMatchObject({ hooksConverted: 0, rawHooks: 2, finalized: false });
    expect(await matchSubjectHook(env.BROKER_DB, request(env))).toMatchObject({ hookKind: 'denylist' });
    expect(purge).toThrow(/constraint/i);

    expect(await runNetworkIdentityBackfill(env.BROKER_DB, secrets, NOW))
      .toMatchObject({ requestEventsBackfilled: 1, hooksConverted: 2, rawHooks: 0, finalized: true });
    const identity = (await resolveRequestNetworkIdentity(IP, secrets, threeDaysAgo))!;
    expect(stored(env, 'SELECT ip, ip_digest, ip_epoch FROM broker_request_events'))
      .toEqual([{ ip: null, ip_digest: identity.digest, ip_epoch: '2026-08-29' }]);
    purge();
    expect(await matchSubjectHook(env.BROKER_DB, request(env))).toMatchObject({ hookKind: 'denylist' });
    expect(await matchSubjectHook(env.BROKER_DB, request(env, '203.0.113.91'))).toBeNull();
  });

  it('changes nothing once it is complete', async () => {
    const env = createTestBrokerEnv();
    insertSubjectHook(env, { hook_kind: 'denylist', subject_type: 'ip', subject_value: '203.0.113.111', ...denied });
    insertVelocityCapHook(env, { subject_type: 'ip', subject_value: 'not-an-ip', max_requests: 1, window_minutes: 60, ...denied });
    const before = stored(env, readsHooks);

    expect(await runNetworkIdentityBackfill(env.BROKER_DB, resolveNetworkIdentitySecrets(env), NOW)).toMatchObject({ mode: 'keyed', finalized: true });

    expect(stored(env, readsHooks)).toEqual(before);
  });

  it.each([
    { state: 'unreadable', mode: 'legacy', requestEventsBackfilled: 0 },
    { state: 'missing', mode: 'legacy', requestEventsBackfilled: 0 },
    { state: 'unknown', mode: 'dual', requestEventsBackfilled: 1 },
  ])('does not take $state progress for completion', async ({ state, mode, requestEventsBackfilled }) => {
    let failNextRead = false;
    const env = createTestBrokerEnv({
      throughMigration: '0019_managed_referral_settlement.sql',
      beforeFirst: () => {
        if (!failNextRead) return;
        failNextRead = false;
        throw new Error('migration state unavailable');
      },
    });
    const secrets = resolveNetworkIdentitySecrets(env)!;
    insertRawRequest(env, IP, NOW.toISOString());
    insertSubjectHook(env, { hook_kind: 'denylist', subject_type: 'ip', subject_value: IP, ...denied });
    env.__db.exec(readBrokerMigrationSql('0020_network_identity_hmac.sql'));
    if (state === 'missing') env.__db.exec(`DELETE FROM broker_config WHERE key = 'network_identity_migration'`);
    if (state === 'unknown') env.__db.exec(`UPDATE broker_config SET value = '{"phase":"other"}' WHERE key = 'network_identity_migration'`);
    failNextRead = state === 'unreadable';

    const result = await runNetworkIdentityBackfill(env.BROKER_DB, secrets, NOW);

    expect(result).toMatchObject({ mode, requestEventsBackfilled, hooksConverted: 1 });
    const [hook] = await deriveStableNetworkIdentityDigest(secrets, normalizeNetworkIdentityIp(IP)!, 'ip');
    expect(stored(env, readsHooks)).toEqual([{ subject_value: hook!.digest }]);
    expect(result.finalized).toBe(state === 'unknown');
    expect(stored(env, 'SELECT ip FROM broker_request_events')).toEqual([{ ip: state === 'unknown' ? null : IP }]);
  });

  it('waits while an active hook holds an unreadable address and names the hook', async () => {
    const env = createTestBrokerEnv({ throughMigration: '0019_managed_referral_settlement.sql' });
    const secrets = resolveNetworkIdentitySecrets(env)!;
    insertVelocityCapHook(env, { subject_type: 'ip', subject_value: 'not-an-ip', max_requests: 1, window_minutes: 60, ...denied });
    env.__db.exec(readBrokerMigrationSql('0020_network_identity_hmac.sql'));

    expect(await runNetworkIdentityBackfill(env.BROKER_DB, secrets, NOW)).toMatchObject({
      finalized: false, rawHooks: 1, unparseableHooks: 1, rawHookSampleIds: [{ table: 'broker_velocity_cap_hooks', id: 1 }],
    });

    env.__db.exec('UPDATE broker_velocity_cap_hooks SET active = 0');
    expect(await runNetworkIdentityBackfill(env.BROKER_DB, secrets, NOW)).toMatchObject({ finalized: true });
  });

  it('keeps request history for the longest configured window', async () => {
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => { controls.qqAuthAssertIp.windowMinutes = 10_080; });
    expect(await resolveNetworkIdentityMaxWindowMinutes(env.BROKER_DB)).toBe(10_080);
  });
});
