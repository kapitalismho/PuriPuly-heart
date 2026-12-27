import app from '../../src/index';

import type { TestBrokerEnv } from './sqlite-d1';

export interface TestExecutionContext {
  props: unknown;
  waitUntil(promise: Promise<unknown>): void;
  passThroughOnException(): void;
}

export function seedBoundEd25519Installation(
  db: TestBrokerEnv['__db'],
  installationId: string,
  devicePublicKey: string,
  appVersion = '1.2.3',
): void {
  db.prepare('INSERT INTO installations (installation_id, device_public_key, app_version) VALUES (?, ?, ?)')
    .run(installationId, devicePublicKey, appVersion);
}

export async function postDiscordStart(
  env: TestBrokerEnv,
  body: object | string,
): Promise<Response> {
  return app.request(
    'http://broker.test/v1/auth/discord/start',
    {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'cf-connecting-ip': '203.0.113.20',
      },
      body: typeof body === 'string' ? body : JSON.stringify(body),
    },
    env,
  );
}

export async function postDiscordIssue(
  env: TestBrokerEnv,
  body: object | string,
  options: { headers?: Record<string, string>; executionCtx?: TestExecutionContext } = {},
): Promise<Response> {
  return app.request(
    'http://broker.test/v1/providers/openrouter/discord/issue',
    {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        ...options.headers,
      },
      body: typeof body === 'string' ? body : JSON.stringify(body),
    },
    env,
    options.executionCtx,
  );
}
