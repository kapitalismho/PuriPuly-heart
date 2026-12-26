import { afterEach, describe, expect, it, vi } from 'vitest';

import { MANAGED_TRANSLATION_START_MODELS } from '../src/trial-policy';
import { signCanonicalIssueRequest } from './test-support/installation-proof';
import { normalizedErrorEnvelope } from './test-support/errors';
import {
  createPendingReleaseSession,
  mockOpenRouterManagementApi,
} from './test-support/openrouter-issue';
import { createTestBrokerEnv } from './test-support/sqlite-d1';
import { postIssue } from './test-support/trial-api';

interface PolicyViolationCase {
  name: string;
  overrides: Partial<{
    reason: string;
    budget_usd: number;
    model: string;
  }>;
  message: string;
}

const LAST_ALLOWED_MODEL = MANAGED_TRANSLATION_START_MODELS.at(-1)!;

describe('POST /v1/providers/openrouter/issue policy enforcement', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('allows every managed model ID that released app versions request', () => {
    expect(MANAGED_TRANSLATION_START_MODELS).toEqual(
      expect.arrayContaining([
        'google/gemma-4-26b-a4b-it',
        'google/gemma-4-31b-it',
        'deepseek/deepseek-v4.1-flash-1214',
        'deepseek/deepseek-v4.1-flash-1017',
      ]),
    );
  });

  it.each([
    {
      name: 'reason',
      overrides: { reason: 'decision_start' },
      message: 'reason must be llm_start',
    },
    {
      name: 'lower budget_usd',
      overrides: { budget_usd: 0.06 },
      message: 'budget_usd must equal 0.07',
    },
    {
      name: 'higher budget_usd',
      overrides: { budget_usd: 0.08 },
      message: 'budget_usd must equal 0.07',
    },
    {
      name: 'model',
      overrides: { model: 'perplexity/pplx-decider-v1.3:free' },
      message: `model must be one of ${MANAGED_TRANSLATION_START_MODELS.join(', ')}`,
    },
  ] satisfies PolicyViolationCase[])(
    'rejects an invalid $name without consuming the pending_release entitlement',
    async (testCase: PolicyViolationCase) => {
      vi.useFakeTimers();
      vi.setSystemTime(new Date('2026-04-08T06:00:00Z'));

      const management = mockOpenRouterManagementApi();
      const env = createTestBrokerEnv();
      const release = await createPendingReleaseSession({
        env,
        installationId: `install-issue-policy-${testCase.name}`,
        appVersion: '1.2.3',
        hardwareHash: `hardware-hash-issue-policy-${testCase.name}`,
      });
      const requestBody = await signCanonicalIssueRequest(release.keyPair.privateKey, {
        installation_id: `install-issue-policy-${testCase.name}`,
        device_public_key: release.keyPair.devicePublicKey,
        release_token: release.releaseToken,
        hardware_hash: release.hardwareHash,
        reason: 'llm_start',
        budget_usd: 0.07,
        model: LAST_ALLOWED_MODEL,
        signed_at: '2026-04-08T06:00:45.000Z',
        ...testCase.overrides,
      });

      const response = await postIssue(env, requestBody);

      expect(response.status).toBe(400);
      await expect(response.json()).resolves.toEqual(
        normalizedErrorEnvelope({
          code: 'invalid_request',
          class: 'terminal',
          message: testCase.message,
        }),
      );
      expect(management.fetchMock).not.toHaveBeenCalled();

      const entitlement = env.__db
        .prepare(
          `SELECT status, managed_credential_ref, issued_at, expires_at,
                  release_token_hash, release_token_expires_at
             FROM openrouter_entitlements
            WHERE installation_id = ?`,
        )
        .get(`install-issue-policy-${testCase.name}`) as Record<string, unknown>;

      expect(entitlement).toEqual({
        status: 'pending_release',
        managed_credential_ref: null,
        issued_at: null,
        expires_at: null,
        release_token_hash: expect.any(String),
        release_token_expires_at: release.releaseTokenExpiresAt,
      });

      const validRequest = await signCanonicalIssueRequest(release.keyPair.privateKey, {
        ...requestBody,
        reason: 'llm_start',
        budget_usd: 0.07,
        model: LAST_ALLOWED_MODEL,
      });
      const validResponse = await postIssue(env, validRequest);
      expect(validResponse.status).toBe(200);
      await expect(validResponse.json()).resolves.toMatchObject({
        managed_state: { lifecycle: 'active', managed_availability: true },
        budget_usd: 0.07,
        model: LAST_ALLOWED_MODEL,
      });
    },
  );
});
