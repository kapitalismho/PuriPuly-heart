import { afterEach, beforeEach, describe, it, vi } from 'vitest';

import { followTraces, hasQuint } from '../../quint-traces';
import relay from '../src/index';
import { AdmissionRoom, type AdmissionWorld } from './admission-room';

describe.skipIf(!hasQuint)('Admission follows its model', () => {
  beforeEach(() => { vi.useFakeTimers({ toFake: ['Date', 'setTimeout', 'clearTimeout'] }); });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it.each(['step', 'busyStep'])('%s', async (step) => {
    await followTraces<AdmissionWorld>(
      { spec: new URL('../spec/admission.qnt', import.meta.url), main: 'admission', step, traces: 200, steps: 60 },
      (world) => new AdmissionRoom(relay as never, world),
    );
  }, 300_000);
});
