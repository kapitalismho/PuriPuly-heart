import { app } from './app';
import type { BrokerBindings } from './contract';
import {
  handleManagedIssueSelfTest,
  runManagedIssueSelfTestIfDue,
  SELF_TEST_PATH,
} from './managed-issue-self-test';
import { handleScheduled } from './scheduled';

export { UsEgress } from './us-egress';

app.post(SELF_TEST_PATH, (c) => handleManagedIssueSelfTest(c.req.raw, c.env, c.executionCtx));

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
