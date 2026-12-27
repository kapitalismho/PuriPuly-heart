import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { updateAbuseControls, updateAbuseRuntimeState } from './test-support/abuse-controls';
import { normalizedErrorEnvelope } from './test-support/errors';
import { createDeviceKeyPair, signCanonicalIssueRequest, signCanonicalVerifyRequest } from './test-support/installation-proof';
import { createPendingReleaseSession, mockOpenRouterManagementApi } from './test-support/openrouter-issue';
import { createTestBrokerEnv, insertEntitlement, type TestBrokerEnv } from './test-support/sqlite-d1';
import { issueChallenge, postIssue, postVerify, seedBoundEd25519Installation } from './test-support/trial-api';
import app from '../src/index';

const NOW = '2026-04-08T06:00:00.000Z';
const SIGNED_AT = '2026-04-08T06:00:30.000Z';
const appVersion = '1.2.3';

beforeEach(() => { vi.useFakeTimers(); vi.setSystemTime(new Date(NOW)); });
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); });

async function prepare() {
  const env = createTestBrokerEnv();
  const api = mockOpenRouterManagementApi();
  const waiting = await createDeviceKeyPair();
  const challenge = await issueChallenge({ env, installationId: 'waiting', devicePublicKey: waiting.devicePublicKey, appVersion });
  const verified = await createPendingReleaseSession({ env, installationId: 'verified', appVersion, hardwareHash: 'hardware-verified' });
  const newcomer = await createDeviceKeyPair();
  return {
    env, api,
    challenge: () => app.request('http://broker.test/v1/trial/challenge', {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ installation_id: 'newcomer', device_public_key: newcomer.devicePublicKey, app_version: appVersion }),
    }, env),
    verify: async () => postVerify(env, await signCanonicalVerifyRequest(waiting.privateKey, {
      installation_id: 'waiting', device_public_key: waiting.devicePublicKey, challenge: challenge.challenge,
      challenge_expires_at: challenge.challenge_expires_at, hardware_hash: 'hardware-waiting', app_version: appVersion, signed_at: SIGNED_AT,
    })),
    issue: async () => postIssue(env, await signCanonicalIssueRequest(verified.keyPair.privateKey, {
      installation_id: 'verified', device_public_key: verified.keyPair.devicePublicKey, release_token: verified.releaseToken,
      hardware_hash: verified.hardwareHash, reason: 'llm_start', budget_usd: 0.07, model: 'google/gemma-4-26b-a4b-it', signed_at: SIGNED_AT,
    })),
  };
}

function useUpCap(env: TestBrokerEnv, status: 'active' | 'revoked') {
  updateAbuseControls(env, (controls) => { controls.newActiveEntitlementsPerDay.maxCount = 1; });
  seedBoundEd25519Installation(env.__db, 'counted', 'device-counted');
  insertEntitlement(env, {
    installation_id: 'counted', status, budget_usd: 0.07, managed_credential_ref: 'key-counted', issued_at: NOW, expires_at: '2026-07-08T06:00:00.000Z',
  });
}

describe('trial issuance limits', () => {
  it.each(['active', 'revoked'] as const)('starts no trial once the day has its keys, one of them %s, but finishes a verified one', async (status) => {
    const trial = await prepare();
    useUpCap(trial.env, status);

    for (const blocked of [await trial.challenge(), await trial.verify()]) {
      expect(blocked.status).toBe(503);
      expect(await blocked.json()).toEqual(normalizedErrorEnvelope({
        code: 'issuance_suspended', class: 'retryable', subcode: 'global_cap_reached', retryAfterMs: 64_800_000,
        message: 'new entitlement issuance is temporarily suspended',
      }));
    }
    const issued = await trial.issue();
    expect(issued.status).toBe(200);
    expect(await issued.json()).toMatchObject({ openrouter_api_key: trial.api.childKey.rawKey, budget_usd: 0.07 });
  });

  it('starts and finishes no trial while the brake is on', async () => {
    const trial = await prepare();
    updateAbuseRuntimeState(trial.env, (state) => {
      state.brake = { active: true, reason: 'global_threshold', changedAt: NOW, changedBy: 'system' };
    });

    for (const blocked of [await trial.challenge(), await trial.verify(), await trial.issue()]) {
      expect(blocked.status).toBe(503);
      expect(await blocked.json()).toMatchObject({ error: { code: 'issuance_suspended', class: 'retryable', subcode: 'global_threshold' } });
    }
    expect(trial.api.fetchMock).not.toHaveBeenCalled();
  });
});
