import { expect, it } from 'vitest';

import app from '../src/index';
import { normalizedErrorEnvelope } from './test-support/errors';

it('tells every app up to 3.0.0 that its old release token expired, the answer on which it goes on to Discord sign-in', async () => {
  const answer = await app.request('http://broker.test/v1/providers/openrouter/issue', { method: 'POST', body: 'unread' }, {});

  expect(answer.status).toBe(410);
  expect(await answer.json()).toEqual(normalizedErrorEnvelope({
    code: 'challenge_expired', class: 'retryable', subcode: 'release_token_expired', retryAfterMs: 0,
    message: 'release_token has expired and must be reissued',
  }));
});
