import type { BrokerBindings } from './contract';

export class UsEgress {
  fetch(request: Request): Promise<Response> {
    return fetch(request);
  }
}

export function usEgressFetch(env: Pick<BrokerBindings, 'US_EGRESS'>): typeof fetch | undefined {
  const namespace = env.US_EGRESS;
  if (!namespace) return undefined;
  const stub = namespace.get(namespace.idFromName('openrouter'), { locationHint: 'enam' });
  return (input: RequestInfo | URL, init?: RequestInit) => stub.fetch(input, init);
}
