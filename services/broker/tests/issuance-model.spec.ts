import { afterEach, beforeEach, describe, it, vi } from 'vitest';

import { followTraces, hasQuint } from '../../quint-traces';
import worker from '../src/index';
import { IssuanceRoom, splitAccount, type IssuanceService, type IssuanceWorld } from './test-support/issuance-room';
import { createTestBrokerEnv } from './test-support/sqlite-d1';

const service: IssuanceService = { worker: worker as never, env: createTestBrokerEnv, account: splitAccount };

describe.skipIf(!hasQuint)('Issuance follows its model', () => {
  beforeEach(() => { vi.useFakeTimers({ toFake: ['Date'] }); });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it.each([
    { step: 'step', steps: 40 },
    { step: 'crowdedStep', steps: 40 },
    { step: 'troubledStep', steps: 50 },
  ])('$step', async ({ step, steps }) => {
    await followTraces<IssuanceWorld>(
      { spec: new URL('../spec/issuance.qnt', import.meta.url), main: 'issuance', step, traces: 150, steps },
      (world) => new IssuanceRoom(service, world),
    );
  }, 300_000);
});
