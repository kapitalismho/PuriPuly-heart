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
    { step: 'step', traces: 100, steps: 40 },
    { step: 'crowdedStep', traces: 100, steps: 40 },
    { step: 'troubledStep', traces: 100, steps: 50 },
    { step: 'slowStep', traces: 80, steps: 50 },
    { step: 'offeredStep', traces: 80, steps: 40 },
    { step: 'nightStep', traces: 200, steps: 30 },
    { step: 'lostStep', traces: 40, steps: 80 },
  ])('$step', async ({ step, traces, steps }) => {
    await followTraces<IssuanceWorld>(
      { spec: new URL('../spec/issuance.qnt', import.meta.url), main: 'issuance', step, traces, steps },
      (world) => new IssuanceRoom(service, world),
    );
  }, 300_000);
});
