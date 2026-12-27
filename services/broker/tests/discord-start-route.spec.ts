import { createHash } from 'node:crypto';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { exchangeDiscordCode, fetchDiscordUser, parseDiscordRedirectAllowlist } from '../src/discord-oauth';
import app from '../src/index';
import { updateAbuseControls } from './test-support/abuse-controls';
import { normalizedErrorEnvelope } from './test-support/errors';
import { createDeviceKeyPair } from './test-support/installation-proof';
import { createTestBrokerEnv, type TestBrokerEnv } from './test-support/sqlite-d1';

const callback = 'http://127.0.0.1:62187/discord/callback';

async function start(env: TestBrokerEnv, values: Record<string, string> = {}): Promise<Response> {
  return app.request('http://broker.test/v1/auth/discord/start', {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'cf-connecting-ip': '203.0.113.20' },
    body: JSON.stringify({
      installation_id: 'installation', redirect_uri: callback, app_version: '1.2.3',
      device_public_key: values.device_public_key ?? (await createDeviceKeyPair()).devicePublicKey, ...values,
    }),
  }, env);
}

const sessions = (env: TestBrokerEnv) => env.__db.prepare('SELECT * FROM discord_oauth_sessions').all();

describe('Discord sign-in start', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-04-30T06:00:00Z'));
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('opens a five-minute sign-in with a stored PKCE verifier and hashed state and nonce', async () => {
    const env = createTestBrokerEnv();
    const { devicePublicKey } = await createDeviceKeyPair();
    const response = await start(env, { device_public_key: devicePublicKey });

    expect(response.status).toBe(200);
    const body = await response.json() as { authorization_url: string; issue_nonce: string };
    expect(body).toEqual({
      authorization_url: expect.any(String), redirect_uri: callback, oauth_session_expires_at: '2026-04-30T06:05:00.000Z',
      issue_nonce: expect.any(String), fingerprint_salt: { version: 7, salt: 'shared-server-fingerprint-salt' },
      fingerprint_salt_version: 7,
    });
    const url = new URL(body.authorization_url);
    const [session] = sessions(env);
    expect(url.origin + url.pathname).toBe('https://discord.com/oauth2/authorize');
    expect(Object.fromEntries(url.searchParams)).toEqual({
      client_id: 'test-discord-client-id', response_type: 'code', redirect_uri: callback, scope: 'identify email',
      state: expect.any(String), code_challenge_method: 'S256',
      code_challenge: createHash('sha256').update(String(session!.pkce_code_verifier)).digest('base64url'),
    });
    expect(session).toMatchObject({
      installation_id: 'installation', device_public_key: devicePublicKey, redirect_uri: callback, status: 'pending',
      fingerprint_salt_version: 7, created_at: '2026-04-30T06:00:00.000Z', expires_at: '2026-04-30T06:05:00.000Z',
    });
    expect(Object.values(session!)).not.toContain(url.searchParams.get('state'));
    expect(Object.values(session!)).not.toContain(body.issue_nonce);
  });

  it.each([
    ['a known installation with another key', 'installation_binding_mismatch', 'installation_id is already bound to a different device_public_key'],
    ['a known key for another installation', 'device_public_key_registered', 'device_public_key is already registered to a different installation_id'],
  ])('refuses %s', async (_name, subcode, message) => {
    const env = createTestBrokerEnv();
    const { devicePublicKey } = await createDeviceKeyPair();
    env.__db.prepare("INSERT INTO installations (installation_id, device_public_key, app_version) VALUES ('installation', ?, '1.2.3')")
      .run(devicePublicKey);

    const response = await start(env, subcode === 'installation_binding_mismatch'
      ? {}
      : { installation_id: 'another', device_public_key: devicePublicKey });

    expect(response.status).toBe(409);
    expect(await response.json()).toEqual(
      normalizedErrorEnvelope({ code: 'trial_not_eligible', class: 'security_fail', subcode, message }),
    );
    expect(sessions(env)).toEqual([]);
  });

  it.each([
    [callback, 200],
    ['http://127.0.0.1:62188/discord/callback', 200],
    ['http://127.0.0.1:62189/discord/callback', 200],
    ['http://127.0.0.1:62190/discord/callback', 400],
    [`${callback}/`, 400],
    ['http://localhost:62187/discord/callback', 400],
  ])('answers the redirect address %s with %i', async (redirect_uri, status) => {
    expect((await start(createTestBrokerEnv(), { redirect_uri })).status).toBe(status);
  });

  it('refuses a configured redirect address outside 127.0.0.1', () => {
    expect(() => parseDiscordRedirectAllowlist(`${callback},http://localhost:62187/discord/callback`)).toThrow(/127\.0\.0\.1/u);
  });

  it('keeps one open sign-in per installation when two start at the same time', async () => {
    let waiting = 0;
    const both = Promise.withResolvers<void>();
    const env = createTestBrokerEnv({
      beforeFirst: async ({ sql }) => {
        if (!sql.includes('FROM discord_oauth_sessions') || !sql.includes("status = 'pending'")) return;
        if (++waiting === 2) both.resolve();
        await both.promise;
      },
    });
    updateAbuseControls(env, (controls) => { controls.pendingDiscordOAuthSessions.maxPerInstallation = 1; });
    const { devicePublicKey } = await createDeviceKeyPair();
    const responses = await Promise.all([1, 2].map(() => start(env, { device_public_key: devicePublicKey })));
    expect(responses.map(({ status }) => status).sort()).toEqual([200, 429]);
    expect(sessions(env)).toHaveLength(1);
  });

  it('limits sign-ins from one address across installations', async () => {
    const env = createTestBrokerEnv();
    updateAbuseControls(env, (controls) => { controls.pendingDiscordOAuthSessions.maxPerIp = 1; });
    expect((await start(env)).status).toBe(200);
    const response = await start(env, { installation_id: 'another' });
    expect(response.status).toBe(429);
    expect(await response.json()).toMatchObject({ error: { subcode: 'pending_discord_oauth_ip_limit', class: 'retryable' } });
    expect(sessions(env)).toHaveLength(1);
  });

  it.each(['not json', '{}', '{"access_token":"token","token_type":"Bearer","expires_in":"3600"}', '{"id":"1","email":123,"verified":true}'])(
    'rejects the Discord answer %s',
    async (answer) => {
      const fetcher: typeof fetch = async () => new Response(answer);
      await expect(exchangeDiscordCode({
        clientId: 'client', clientSecret: 'secret', code: 'code', redirectUri: callback, codeVerifier: 'verifier', fetcher,
      })).rejects.toThrow('malformed Discord token response');
      await expect(fetchDiscordUser({ accessToken: 'token', fetcher })).rejects.toThrow('malformed Discord user response');
    },
  );
});
