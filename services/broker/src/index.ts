import { app } from './app';
import type { BrokerBindings } from './contract';
import { runManagedIssueSelfTestIfDue } from './managed-issue-self-test';
import { handleScheduled } from './scheduled';

const worker = {
  fetch: app.fetch.bind(app),
  request: app.request.bind(app),
  scheduled(
    controller: Parameters<typeof handleScheduled>[0],
    env: BrokerBindings,
    ctx: Parameters<typeof handleScheduled>[2],
  ): Promise<void> {
    ctx.waitUntil?.(runManagedIssueSelfTestIfDue(env, ctx as ExecutionContext));
    return handleScheduled(controller, env, ctx);
  },
};

export default worker;
