import type { BrokerBindings } from './contract';
import { ISSUANCE_CHECK_URL, runIssuanceChecks } from './issuance-check';
import { LOCKED_ACCOUNTS_URL, runLockedAccounts } from './locked-accounts';

export class UsEgress {
  constructor(
    _state: DurableObjectState,
    private readonly env: BrokerBindings,
  ) {}

  async fetch(request: Request): Promise<Response> {
    if (request.url === ISSUANCE_CHECK_URL) {
      await runIssuanceChecks(this.env);
      return new Response(null, { status: 204 });
    }
    if (request.url === LOCKED_ACCOUNTS_URL) {
      await runLockedAccounts(this.env);
      return new Response(null, { status: 204 });
    }
    return fetch(request);
  }
}
