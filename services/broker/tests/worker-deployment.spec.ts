import { describe, expect, it } from 'vitest';

import { brokerDeployment, verifyWorkerTarget } from '../../worker-deployment.mjs';

const account = 'a'.repeat(32);
const token = 'synthetic-cloudflare-token';
const zoneId = 'b'.repeat(32);
const worker = brokerDeployment.workerName;
const hostname = brokerDeployment.route.pattern;
const workersUrl = `https://api.cloudflare.com/client/v4/accounts/${account}/workers`;
const urls = {
  subdomain: `${workersUrl}/subdomain`,
  worker: `${workersUrl}/scripts/${worker}/subdomain`,
  zones: `https://api.cloudflare.com/client/v4/zones?name=salee.sarl&account.id=${account}&match=all`,
  domainsAtHost: `${workersUrl}/domains?hostname=${hostname}`,
  domainsAtWorker: `${workersUrl}/domains?service=${worker}`,
  dns: `https://api.cloudflare.com/client/v4/zones/${zoneId}/dns_records?name.exact=${hostname}`,
} as const;
type Route = keyof typeof urls;
const env: Record<string, string | undefined> = {
  CLOUDFLARE_ACCOUNT_ID: account,
  CLOUDFLARE_API_TOKEN: token,
  BROKER_CANONICAL_WORKERS_DEV_URL: brokerDeployment.legacyOrigin,
};
const subdomainFailure = 'Cloudflare account must own the kapitalismho.workers.dev subdomain.';
const workerFailure = `Cloudflare account must already contain ${worker}.`;
const zoneFailure = 'Expected one active salee.sarl zone in the production Cloudflare account.';
const domainFailure = `Custom Domains for ${hostname} and ${worker} must be empty or matched to each other.`;
const dnsFailure = `DNS for ${hostname} must be empty for first deployment or contain only its Cloudflare-managed Worker record.`;
const activeZone = { id: zoneId, name: 'salee.sarl', status: 'active', account: { id: account } };
const domain = { id: 'synthetic-domain', hostname, service: worker, zone_id: zoneId, environment: 'production' };
const managedRecord = {
  name: hostname, type: 'AAAA', content: '100::', proxied: true,
  meta: { read_only: true, origin_worker_id: 'synthetic-worker-origin' },
};

function listPayload(
  result: unknown[],
  resultInfo: Record<string, unknown> = { count: result.length, page: 1, total_pages: result.length ? 1 : 0 },
) {
  return { success: true, result, result_info: resultInfo };
}

function defaultPayload(route: Route) {
  if (route === 'subdomain') return { success: true, result: { subdomain: 'kapitalismho' } };
  if (route === 'worker') return { success: true, result: { enabled: true, previews_enabled: false } };
  if (route === 'zones') return listPayload([activeZone]);
  return listPayload([]);
}

function fetcherWith(overrides: Partial<Record<Route, unknown>> = {}) {
  const calls: string[] = [];
  const fetcher: typeof fetch = async (input, init) => {
    expect(init?.method).toBe('GET');
    expect(init?.redirect).toBe('error');
    expect(init?.signal).toBeInstanceOf(AbortSignal);
    expect(new Headers(init?.headers).get('authorization')).toBe(`Bearer ${token}`);
    const url = input instanceof Request ? input.url : String(input);
    const route = (Object.keys(urls) as Route[]).find((name) => urls[name] === url);
    if (!route) throw new Error(`Unexpected request: ${url}`);
    calls.push(url);
    const value = route in overrides ? overrides[route] : defaultPayload(route);
    if (value instanceof Error) throw value;
    if (value instanceof Response) return value;
    return Response.json(value);
  };
  return { fetcher, calls };
}

function attached(overrides: Partial<Record<Route, unknown>> = {}): Partial<Record<Route, unknown>> {
  return {
    domainsAtHost: listPayload([domain]),
    domainsAtWorker: listPayload([domain]),
    dns: listPayload([managedRecord]),
    ...overrides,
  };
}

const invalidConfigurations: Array<[string, Record<string, string | undefined>, RegExp]> = [
  ['missing legacy origin', { BROKER_CANONICAL_WORKERS_DEV_URL: undefined }, /BROKER_CANONICAL_WORKERS_DEV_URL must be/],
  ['foreign legacy origin', { BROKER_CANONICAL_WORKERS_DEV_URL: 'https://puripuly-heart-broker.other.workers.dev' }, /BROKER_CANONICAL_WORKERS_DEV_URL must be/],
  ['invalid account ID', { CLOUDFLARE_ACCOUNT_ID: 'not-an-account' }, /CLOUDFLARE_ACCOUNT_ID must be a real account ID/],
  ['zero account ID', { CLOUDFLARE_ACCOUNT_ID: '0'.repeat(32) }, /CLOUDFLARE_ACCOUNT_ID must be a real account ID/],
  ['blank token', { CLOUDFLARE_API_TOKEN: ' \t ' }, /CLOUDFLARE_API_TOKEN is required/],
];

const preflightReadFailures: Array<[string, unknown]> = [
  ['network error', new Error('offline')],
  ['non-ok response', Response.json({ success: true, result: { subdomain: 'kapitalismho' } }, { status: 403 })],
  ['unsuccessful payload', { success: false, result: { subdomain: 'kapitalismho' } }],
  ['missing result', { success: true, result: null }],
  ['malformed JSON', new Response('not json', { status: 200 })],
];

const preflightEndpointFailures: Array<[string, Partial<Record<Route, unknown>>, string]> = [
  ['foreign account subdomain', { subdomain: { success: true, result: { subdomain: 'other-account' } } }, subdomainFailure],
  ['missing worker', { worker: new Response('', { status: 404 }) }, workerFailure],
  ['non-boolean worker availability', { worker: { success: true, result: { enabled: 'yes' } } }, workerFailure],
];

describe('production Cloudflare worker target verification', () => {
  it('accepts a first attach with authenticated, non-redirecting Cloudflare reads', async () => {
    const { fetcher, calls } = fetcherWith();
    await expect(verifyWorkerTarget(env, brokerDeployment, fetcher)).resolves.toBeUndefined();
    expect(calls).toEqual(Object.values(urls));
  });

  it('accepts redeploy with a matching custom domain and managed DNS record', async () => {
    const { fetcher, calls } = fetcherWith(attached());
    await expect(verifyWorkerTarget(
      { ...env, BROKER_CANONICAL_WORKERS_DEV_URL: `${brokerDeployment.legacyOrigin}/` },
      brokerDeployment,
      fetcher,
    )).resolves.toBeUndefined();
    expect(calls).toHaveLength(6);
  });

  it.each(invalidConfigurations)('rejects %s before remote access', async (_label, overrides, message) => {
    const { fetcher, calls } = fetcherWith();
    await expect(verifyWorkerTarget({ ...env, ...overrides }, brokerDeployment, fetcher)).rejects.toThrow(message);
    expect(calls).toEqual([]);
  });

  it.each(preflightReadFailures)('fails closed on %s during target preflight', async (_label, response) => {
    const { fetcher } = fetcherWith({ subdomain: response });
    await expect(verifyWorkerTarget(env, brokerDeployment, fetcher)).rejects.toThrow(subdomainFailure);
  });

  it.each(preflightEndpointFailures)('rejects %s', async (_label, overrides, message) => {
    const { fetcher } = fetcherWith(overrides);
    await expect(verifyWorkerTarget(env, brokerDeployment, fetcher)).rejects.toThrow(message);
  });

  it('rejects malformed zone responses or metadata', async () => {
    const zoneMismatches: unknown[] = [
      {},
      { success: true, result: [] },
      { success: true, result: [activeZone, activeZone] },
      { success: true, result: [{ ...activeZone, name: 'other.salee.sarl' }] },
      { success: true, result: [{ ...activeZone, status: 'pending' }] },
      { success: true, result: [{ ...activeZone, id: '0'.repeat(32) }] },
      { success: true, result: [{ ...activeZone, account: { id: 'c'.repeat(32) } }] },
      { success: true, result: activeZone },
      { success: true, result: [activeZone], result_info: [] },
      { success: true, result: [activeZone], result_info: { count: 2, page: 1, total_pages: 1 } },
      { success: true, result: [activeZone], result_info: { count: 1, page: 2, total_pages: 1 } },
      { success: true, result: [activeZone], result_info: { count: 1, page: 1, total_pages: 2 } },
    ];
    for (const zones of zoneMismatches) {
      const { fetcher } = fetcherWith({ zones });
      await expect(verifyWorkerTarget(env, brokerDeployment, fetcher)).rejects.toThrow(zoneFailure);
    }
  });

  it('rejects partial, mismatched or extra custom domain attachments', async () => {
    const domainMismatches: Array<[string, Partial<Record<Route, unknown>>]> = [
      ['host-only domain', { domainsAtHost: listPayload([domain]) }],
      ['worker-only domain', { domainsAtWorker: listPayload([domain]) }],
      ['different domain IDs', {
        domainsAtHost: listPayload([{ ...domain, id: 'host-domain' }]),
        domainsAtWorker: listPayload([{ ...domain, id: 'worker-domain' }]),
      }],
      ['extra host domain', {
        domainsAtHost: listPayload([domain, { ...domain, id: 'extra-domain' }]),
        domainsAtWorker: listPayload([domain]),
      }],
      ['wrong domain service', {
        domainsAtHost: listPayload([{ ...domain, service: 'other-worker' }]),
        domainsAtWorker: listPayload([{ ...domain, service: 'other-worker' }]),
      }],
      ['wrong domain hostname', {
        domainsAtHost: listPayload([{ ...domain, hostname: 'other.salee.sarl' }]),
        domainsAtWorker: listPayload([{ ...domain, hostname: 'other.salee.sarl' }]),
      }],
      ['wrong domain zone', {
        domainsAtHost: listPayload([{ ...domain, zone_id: 'c'.repeat(32) }]),
        domainsAtWorker: listPayload([{ ...domain, zone_id: 'c'.repeat(32) }]),
      }],
      ['non-production domain environment', {
        domainsAtHost: listPayload([{ ...domain, environment: 'preview' }]),
        domainsAtWorker: listPayload([{ ...domain, environment: 'preview' }]),
      }],
      ['empty domain ID', {
        domainsAtHost: listPayload([{ ...domain, id: '' }]),
        domainsAtWorker: listPayload([{ ...domain, id: '' }]),
      }],
      ['malformed domain list metadata', {
        domainsAtHost: { success: true, result: [domain], result_info: { count: 2, page: 1, total_pages: 1 } },
      }],
    ];
    for (const [label, overrides] of domainMismatches) {
      const { fetcher } = fetcherWith(overrides);
      await expect(verifyWorkerTarget(env, brokerDeployment, fetcher), label).rejects.toThrow(domainFailure);
    }
  });

  it('rejects missing or malformed managed DNS records', async () => {
    const invalidRecords: unknown[] = [
      { ...managedRecord, name: 'other.salee.sarl' },
      { ...managedRecord, type: 'CNAME' },
      { ...managedRecord, content: '192.0.2.1' },
      { ...managedRecord, proxied: false },
      { ...managedRecord, meta: { ...managedRecord.meta, read_only: false } },
      { ...managedRecord, meta: { ...managedRecord.meta, origin_worker_id: '' } },
      { ...managedRecord, meta: { read_only: true } },
      { ...managedRecord, meta: null },
    ];
    for (const record of invalidRecords) {
      const { fetcher } = fetcherWith(attached({ dns: listPayload([record]) }));
      await expect(verifyWorkerTarget(env, brokerDeployment, fetcher)).rejects.toThrow(dnsFailure);
    }
    const duplicate = fetcherWith(attached({ dns: listPayload([managedRecord, managedRecord]) }));
    await expect(verifyWorkerTarget(env, brokerDeployment, duplicate.fetcher)).rejects.toThrow(dnsFailure);
    const unexpected = fetcherWith({ dns: listPayload([managedRecord]) });
    await expect(verifyWorkerTarget(env, brokerDeployment, unexpected.fetcher)).rejects.toThrow(dnsFailure);
    const malformed = fetcherWith(attached({
      dns: listPayload([managedRecord], { count: 2, page: 1, total_pages: 1 }),
    }));
    await expect(verifyWorkerTarget(env, brokerDeployment, malformed.fetcher)).rejects.toThrow(dnsFailure);
  });
});
