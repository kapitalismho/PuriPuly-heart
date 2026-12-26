import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { hasQuint, readTraces, type TraceStep } from '../../quint-traces';
import worker from '../src/index';
import { IssuanceRoom, splitAccount, type IssuanceService, type IssuanceWorld } from './test-support/issuance-room';
import { createTestBrokerEnv } from './test-support/sqlite-d1';

const service: IssuanceService = { worker: worker as never, env: createTestBrokerEnv, account: splitAccount };

async function replays(trace: TraceStep<{ w: IssuanceWorld }>[], seed: string, number: number): Promise<void> {
  const [first, ...steps] = trace;
  const room = new IssuanceRoom(service, first.state.w);
  let before = first.state.w;
  const taken: string[] = [];
  for (const { action, picks, state } of steps) {
    taken.push(`${action} ${JSON.stringify(picks)}`);
    try {
      await room.follow({ action, picks, state: state.w }, before);
    } catch (error) {
      const why = error instanceof Error ? error.stack : String(error);
      throw new Error(`Trace ${number} of QUINT_SEED=${seed} fails at step ${taken.length}\n${taken.join('\n')}\n${why}`);
    }
    before = state.w;
  }
}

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
    const spec = new URL('../spec/issuance.qnt', import.meta.url);
    const count = Number(process.env.QUINT_TRACES ?? 150);
    const { seed, traces } = readTraces<{ w: IssuanceWorld }>({ spec, main: 'issuance', step, traces: count, steps });
    for (const [number, trace] of traces.entries()) await replays(trace, seed, number);
    expect(traces.length).toBeGreaterThan(0);
  }, 300_000);
});
