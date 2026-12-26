import { describe, expect, it } from 'vitest';

import app from '../src/index';
import { BROKER_SERVICE_NAME } from '../src/contract';

describe('broker foundation', () => {
  it('publishes that inference bypasses the Broker and voice decisions stay on Perplexity', async () => {
    const response = await app.request('http://broker.test/v1/foundation');
    expect(response.status).toBe(200);

    await expect(response.json()).resolves.toMatchObject({
      serviceBoundary: {
        proxiesTranslationText: false,
        inferencePath: 'app-direct-to-openrouter',
      },
      managedTrialPolicy: {
        postReleaseRoutes: {
          voiceDecision: { provider: { only: ['perplexity'], allow_fallbacks: false } },
        },
      },
    });
  });

  it('reports broker liveness without implying proxy behavior', async () => {
    const response = await app.request('http://broker.test/healthz');

    expect(response.status).toBe(200);
    await expect(response.json()).resolves.toEqual({
      ok: true,
      service: BROKER_SERVICE_NAME,
    });
  });
});
