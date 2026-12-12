import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { preflightResponse } from '../../../test-support/worker-deployment-port.mjs';

const networkFetch = globalThis.fetch;
const origins = ['https://puripuly-relay.salee.sarl', 'https://puripuly-heart-agent-relay.kapitalismho.workers.dev'];
const storage = `https://api.cloudflare.com/client/v4/accounts/${process.env.CLOUDFLARE_ACCOUNT_ID}/r2/buckets/puripuly-heart-support-reports/`;

const script = `https://api.cloudflare.com/client/v4/accounts/${process.env.CLOUDFLARE_ACCOUNT_ID}/workers/scripts/puripuly-heart-agent-relay`;
const versionId = '22222222-3333-4444-8888-999999999999';
globalThis.fetch = async (input, init) => {
  const url = new URL(input instanceof Request ? input.url : String(input));
  if (origins.includes(url.origin)) {
    const headers = new Headers(init?.headers);
    headers.set('X-Deployment-Probe-Origin', url.origin);
    return networkFetch(`${process.env.LOCAL_HTTP_URL}${url.pathname}${url.search}`, { ...init, headers });
  }
  if (url.href.startsWith(storage)) {
    return networkFetch(`${process.env.LOCAL_HTTP_URL}/cloudflare/${url.href.slice(storage.length)}`, init);
  }
  if (url.href === `${script}/deployments` || url.href === `${script}/versions/${versionId}`) {
    if (init?.method !== 'GET' || init.redirect !== 'error'
      || new Headers(init.headers).get('authorization') !== 'Bearer synthetic-cloudflare-token') {
      throw new Error('Invalid cutover metadata read.');
    }
    const worker = JSON.parse(readFileSync(join(process.env.SCENARIO_ROOT, 'worker.json'), 'utf8'));
    const mode = process.env.SCENARIO_MODE;
    if (mode === 'metadata-unavailable') return Response.json({ success: false }, { status: 403 });
    const result = url.href.endsWith('/deployments') ? { deployments: [{
      strategy: 'percentage', created_on: new Date(Date.now() - (mode === 'recent-stop' ? 5 : 7) * 60_000).toISOString(),
      versions: mode === 'partial-stop' ? [{ version_id: versionId, percentage: 50 },
        { version_id: '33333333-3333-4444-8888-999999999999', percentage: 50 }] : [{ version_id: versionId, percentage: 100 }],
    }] } : { id: versionId, resources: { bindings: [
      { name: 'AGENT_SERVICE_ENABLED', type: 'plain_text', text: worker.vars.AGENT_SERVICE_ENABLED },
      { name: 'AGENT_USAGE_DB', type: 'd1', id: mode === 'wrong-chat-db' ? 'other' : process.env.AGENT_USAGE_D1_DATABASE_ID_PRODUCTION },
    ] } };
    return Response.json({ success: true, result });
  }
  const response = preflightResponse(input, init, {
    worker: 'puripuly-heart-agent-relay', hostname: 'puripuly-relay.salee.sarl', mode: process.env.SCENARIO_MODE,
  });
  if (response) return response;
  throw new Error(`Unexpected external request: ${url.origin}`);
};
