import { describe, expect, it, vi } from 'vitest';

import { assignManagedGuardrail, cleanupManagedChildKey, createManagedChildKey } from '../src/openrouter-management';
import { deriveManagedOpenRouterUserId } from '../src/openrouter-user-id';

const keysUrl = 'https://openrouter.ai/api/v1/keys';
const managementApiKey = 'management-key';
const expiresAt = '2026-10-10T06:00:00.000Z';

function openRouter(...responses: Response[]) {
  const fetchImpl = vi.fn<typeof fetch>(async () => responses.shift()!);
  return {
    fetchImpl,
    requests: () => fetchImpl.mock.calls.map(([url, init]) => {
      expect(new Headers(init?.headers).get('authorization')).toBe('Bearer management-key');
      return [init?.method, String(url), init?.body ? JSON.parse(String(init.body)) as unknown : null];
    }),
  };
}

const disabled = () => Response.json({ data: { hash: 'hash', disabled: true } });
const missing = () => new Response(null, { status: 404 });
const deleted = () => new Response(null, { status: 204 });

describe('OpenRouter key management', () => {
  it.each([
    [{ installationId: 'installation', releaseSessionRef: 'session' }, 'puripuly-heart:installation:session', 0.07],
    [{ issueSource: 'qq', subjectRef: 'private-subject', issueRef: 'issue', limitUsd: 0.09 }, 'puripuly-heart:qq:issue', 0.09],
  ] as const)('creates a key for %j with one fixed budget', async (owner, name, limit) => {
    const { fetchImpl, requests } = openRouter(Response.json({ key: 'raw-key', data: { hash: 'hash', limit } }, { status: 201 }));
    expect(await createManagedChildKey({ managementApiKey, ...owner, expiresAt, requireEffectiveLimitVerification: true, fetchImpl }))
      .toEqual({ rawKey: 'raw-key', hash: 'hash' });
    expect(requests()).toEqual([
      ['POST', keysUrl, { name, limit, limit_reset: null, include_byok_in_limit: false, expires_at: expiresAt }],
    ]);
  });

  it.each([
    ['no key', { data: { hash: 'hash', limit: 0.09 } }, null],
    ['no hash', { key: 'raw-key', data: { limit: 0.09 } }, null],
    ['a lower budget', { key: 'raw-key', data: { hash: 'hash', limit: 0.07 } }, { rawKey: 'raw-key', hash: 'hash' }],
    ['no budget', { key: 'raw-key', data: { hash: 'hash' } }, { rawKey: 'raw-key', hash: 'hash' }],
  ])('rejects a created key with %s and hands over what must be deleted', async (_name, body, createdChildKey) => {
    const { fetchImpl } = openRouter(Response.json(body, { status: 201 }));
    await expect(createManagedChildKey({
      managementApiKey, installationId: 'installation', releaseSessionRef: 'session', expiresAt, limitUsd: 0.09,
      requireEffectiveLimitVerification: true, fetchImpl,
    })).rejects.toMatchObject({ operation: 'create_key', code: 'malformed_upstream', status: 201, createdChildKey });
  });

  it('puts the key under the guardrail and fails when OpenRouter did not', async () => {
    const assigned = openRouter(Response.json({ assigned_count: 1 }), Response.json({ assigned_count: 0 }));
    const input = { managementApiKey, guardrailId: 'guardrail', keyHash: 'hash', fetchImpl: assigned.fetchImpl };
    await assignManagedGuardrail(input);
    await expect(assignManagedGuardrail(input)).rejects.toMatchObject({ operation: 'assign_guardrail', code: 'malformed_upstream' });
    expect(assigned.requests()[0]).toEqual([
      'POST', 'https://openrouter.ai/api/v1/guardrails/guardrail/assignments/keys', { key_hashes: ['hash'] },
    ]);
  });

  it.each([
    ['disabled and deleted', disabled(), deleted(), null, null],
    ['already gone', missing(), missing(), null, null],
    ['not confirmed as disabled', Response.json({ data: { hash: 'hash' } }), deleted(), 'malformed_upstream', null],
    ['not confirmed as deleted', disabled(), Response.json({ deleted: false }), null, 'malformed_upstream'],
    [
      'refused', disabled(), Response.json({ error: { code: 500, message: 'delete failed' } }, { status: 500 }),
      null, 'upstream_http_error',
    ],
  ])('reports a key that is %s', async (_name, disable, remove, disableError, deleteError) => {
    const { fetchImpl, requests } = openRouter(disable, remove);
    const step = (operation: string, code: string | null) =>
      code ? { ok: false, error: expect.objectContaining({ operation, code }) } : { ok: true };

    expect(await cleanupManagedChildKey({ managementApiKey, keyHash: 'hash', fetchImpl })).toEqual(
      disableError || deleteError
        ? { ok: false, reason: { disable: step('disable_key', disableError), delete: step('delete_key', deleteError) } }
        : { ok: true },
    );
    expect(requests()).toEqual([
      ['PATCH', `${keysUrl}/hash`, { disabled: true }], ['DELETE', `${keysUrl}/hash`, null],
    ]);
  });
});

describe('OpenRouter user ID', () => {
  const secret = 'test-managed-user-hmac-secret';

  it('keeps the IDs that were already sent to OpenRouter', async () => {
    const id = 'ph-or-user-v1_zmPdMJAwX46j84JJDxHRglZWMLeAe8uqXVciPw3sNm8';
    expect(await deriveManagedOpenRouterUserId({ installationId: 'install-123', secret })).toBe(id);
    expect(await deriveManagedOpenRouterUserId({ issueSource: 'discord', subjectRef: ' install-123 ', secret: ` ${secret} ` })).toBe(id);
    expect(await deriveManagedOpenRouterUserId({ issueSource: 'qq', subjectRef: 'install-123', secret }))
      .toMatch(/^ph-or-user-v1_(?!zmPdMJAwX46)[\w-]{43}$/u);
  });

  it('has no ID without an owner or a secret', async () => {
    expect(await deriveManagedOpenRouterUserId({ installationId: ' ', secret })).toBeNull();
    expect(await deriveManagedOpenRouterUserId({ issueSource: 'qq', subjectRef: ' ', secret })).toBeNull();
    expect(await deriveManagedOpenRouterUserId({ installationId: 'install-123', secret: ' ' })).toBeNull();
  });
});
