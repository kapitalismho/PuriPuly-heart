import type { Context } from 'hono';

import { appendRuntimeAuditBestEffort } from './abuse-monitoring';
import type { BrokerEnv } from './contract';

export const MANAGED_ISSUE_TIMING_EVENT_KIND = 'managed_issue_timing';

export type ManagedIssueStage =
  | 'reclaim'
  | 'preflight'
  | 'discord_token'
  | 'discord_user'
  | 'reserve'
  | 'create_key'
  | 'record_key'
  | 'assign_guardrail'
  | 'delivery';

export type ManagedIssueTiming = {
  operationId: string | null;
  mark(stage: ManagedIssueStage): void;
};

export async function withManagedIssueTiming(
  c: Context<BrokerEnv>,
  route: 'discord_issue' | 'resume',
  run: (timing: ManagedIssueTiming) => Promise<Response>,
): Promise<Response> {
  const startedAt = Date.now();
  let lastMarkAt = startedAt;
  const stages: Partial<Record<ManagedIssueStage, number>> = {};
  const timing: ManagedIssueTiming = {
    operationId: null,
    mark(stage) {
      const now = Date.now();
      stages[stage] = now - lastMarkAt;
      lastMarkAt = now;
    },
  };
  const response = run(timing);
  const record = async (status: number | null): Promise<void> => {
    if (Object.keys(stages).length === 0) return;
    const finishedAt = Date.now();
    await appendRuntimeAuditBestEffort(c.env.BROKER_DB, {
      eventKind: MANAGED_ISSUE_TIMING_EVENT_KIND,
      reason: route,
      payload: {
        operation_id: timing.operationId,
        status,
        total_ms: finishedAt - startedAt,
        stages,
      },
      createdAt: new Date(finishedAt).toISOString(),
    });
  };
  keepAlive(c, response.then((result) => record(result.status), () => record(null)));
  return response;
}

function keepAlive(c: Context<BrokerEnv>, promise: Promise<void>): void {
  try {
    c.executionCtx.waitUntil(promise);
  } catch {
    return;
  }
}
