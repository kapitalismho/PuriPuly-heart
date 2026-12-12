import { isRecord } from './type-guards';

export const google = 'gemini-decision-1';
export const deciderBase = 'perplexity/pplx-decider-v1.3';
export const decider = `${deciderBase}:free`;
export const terra = 'gpt-5.6-terra';
export const museBase = 'meta/muse-ember-1.1';
export const muse = `${museBase}:free`;
type MuseModel = typeof muse | typeof museBase;
export type DecisionModel = typeof google | typeof decider | typeof deciderBase;
export type ResponseModel = typeof terra | MuseModel;
export type Model = DecisionModel | ResponseModel;
export type ProviderEnv = {
  OPENAI_API_KEY?: string; GEMINI_DECISION_API_KEY?: string; OPENROUTER_API_KEY?: string;
  AGENT_MUSE_MODE?: string; AGENT_DECISION_MODE?: string; GEMINI_DECISION_TIER?: string;
  OPENROUTER_DECIDER_MODEL?: string; OPENROUTER_MUSE_MODEL?: string;
};

export type Policy = { benchmark: boolean; museEnabled: boolean; muse: MuseModel; decisions: DecisionModel[] };
export function providerPolicy(env: ProviderEnv): Policy {
  if (![undefined, 'disabled', 'qualified', 'benchmark-only'].includes(env.AGENT_MUSE_MODE)
    || ![undefined, 'chain', 'decider-only'].includes(env.AGENT_DECISION_MODE)
    || ![undefined, 'free', 'paid'].includes(env.GEMINI_DECISION_TIER)) throw configuration();
  const benchmark = env.AGENT_MUSE_MODE === 'benchmark-only';
  const deciderId = env.OPENROUTER_DECIDER_MODEL ?? decider;
  const museId = env.OPENROUTER_MUSE_MODEL ?? muse;
  if (deciderId !== decider && deciderId !== deciderBase || museId !== muse && museId !== museBase) throw configuration();
  return { benchmark, museEnabled: benchmark || env.AGENT_MUSE_MODE === 'qualified', muse: benchmark ? muse : museId,
    decisions: env.AGENT_DECISION_MODE === 'decider-only' ? [decider] : benchmark ? [google]
      : deciderId === decider ? [google, decider, deciderBase] : [google, deciderId] };
}

export function endpoint(env: ProviderEnv, model: Model) {
  const key = model === google ? env.GEMINI_DECISION_API_KEY : model === terra ? env.OPENAI_API_KEY : env.OPENROUTER_API_KEY;
  if (!key?.trim()) throw configuration({ stage: 'credentials' });
  const auth: Record<string, string> = model === google ? { 'x-goog-api-key': key } : { authorization: `Bearer ${key}` };
  if (openRouter(model)) auth['x-openrouter-metadata'] = 'enabled';
  const url = model === google ? 'https://generativelanguage.googleapis.com/v1beta/decisions'
    : isDecider(model) ? 'https://openrouter.ai/api/alpha/decisions'
    : isMuse(model) ? 'https://openrouter.ai/api/v1/responses' : 'https://api.openai.com/v1/responses';
  return { url, headers: { ...auth, 'content-type': 'application/json' } };
}

export type ProviderReceipt = {
  reason: 'unexpected_model' | 'free_cost_conflict'; requested_model: Model; model?: string; selected_model?: string;
  provider?: string; usage?: { input_tokens?: number; output_tokens?: number; cost?: number };
};

type ConfigurationIssue = { stage: 'credentials' | 'response' } | { stage: 'http'; http_status: number; reason?: string };

export class ProviderFailure extends Error {
  constructor(readonly code: 'upstream_unavailable' | 'upstream_invalid_response' | 'provider_configuration_error' | 'provider_refusal' | 'service_shutdown',
    readonly scope?: string, readonly until?: number, readonly receipt?: ProviderReceipt,
    readonly configurationIssue?: ConfigurationIssue) { super(code); }
  get wireCode() { return this.code === 'provider_configuration_error' ? 'service_shutdown' : this.code; }
}
export const configuration = (issue?: ConfigurationIssue) =>
  new ProviderFailure('provider_configuration_error', undefined, undefined, undefined, issue);
export const unavailable = () => new ProviderFailure('upstream_unavailable');
export const openRouter = (model: Model) => model !== terra && model !== google;
export const isMuse = (model: Model) => model === muse || model === museBase;
export const isDecider = (model: Model) => model === decider || model === deciderBase;

export function servedModel(model: Model, value: unknown): value is string {
  if (model === value) return true;
  if (typeof value !== 'string') return false;
  if (isDecider(model)) return /^perplexity\/pplx-decider-v1\.3(?:-\d{8})?(:free)?$/.test(value);
  if (isMuse(model)) return /^meta\/muse-ember-1\.1(?:-\d{8})?(:free)?$/.test(value);
  return model === terra && /^gpt-5\.6-terra-\d{4}-\d{2}-\d{2}$/.test(value);
}

export function selectedEndpoint(metadata: unknown) {
  const endpoints = isRecord(metadata) && isRecord(metadata.endpoints) ? metadata.endpoints.available : undefined;
  const selected = Array.isArray(endpoints) ? endpoints.find((item) => isRecord(item) && item.selected === true) : undefined;
  return {
    selected_model: isRecord(selected) && typeof selected.model === 'string' ? selected.model : undefined,
    provider: isRecord(selected) && typeof selected.provider === 'string' ? selected.provider : undefined,
  };
}

export function checkReceipt(model: Model, result: Record<string, unknown>, usage: unknown, metadata = result.openrouter_metadata) {
  const selected = openRouter(model) ? selectedEndpoint(metadata) : undefined;
  const mismatch = result.model != null && !servedModel(model, result.model)
    || selected?.selected_model !== undefined && !servedModel(model, selected.selected_model);
  const tokens = isRecord(usage) ? usage : {};
  const cost = typeof tokens.cost === 'number' && Number.isFinite(tokens.cost) && tokens.cost >= 0 ? tokens.cost : undefined;
  if (mismatch || (model.endsWith(':free') && cost !== undefined && cost > 0)) {
    const known = (id: unknown) => ([google, terra, muse, decider] as const).some((candidate) => servedModel(candidate, id)) ? id as string : undefined;
    const count = (value: unknown) => typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
    const input_tokens = count(tokens.input_tokens), output_tokens = count(tokens.output_tokens);
    const provider = selected?.provider ?? result.provider;
    throw new ProviderFailure('provider_configuration_error', undefined, undefined, {
      reason: mismatch ? 'unexpected_model' : 'free_cost_conflict', requested_model: model,
      model: known(result.model), selected_model: known(selected?.selected_model),
      provider: model === google ? 'Google' : typeof provider === 'string' && ['OpenAI', 'Meta', 'Perplexity'].includes(provider) ? provider : undefined,
      usage: input_tokens !== undefined || output_tokens !== undefined || cost !== undefined ? { input_tokens, output_tokens, cost } : undefined,
    });
  }
  return selected;
}

const pacificHour = new Intl.DateTimeFormat('en-US', { timeZone: 'America/Los_Angeles', hour: 'numeric', hourCycle: 'h23' });
const dayMs = 86_400_000;
function dailyReset(model: Model, now: number) {
  const utc = Math.floor(now / dayMs) * dayMs;
  if (model !== google) return utc + dayMs;
  for (const hour of [7, 8, 31, 32]) {
    const at = utc + hour * 3_600_000;
    if (at > now && Number(pacificHour.format(at)) === 0) return at;
  }
  throw new Error('invalid_pacific_midnight');
}

const googleConfigurationReasons = {
  API_KEY_INVALID: true, API_KEY_EXPIRED: true, API_KEY_SERVICE_BLOCKED: true, FREE_TIER_VERIFICATION_REQUIRED: true,
  SERVICE_DISABLED: true, BILLING_DISABLED: true, INVALID_ARGUMENT: true, UNAUTHENTICATED: true,
  PERMISSION_DENIED: true, FAILED_PRECONDITION: true, NOT_FOUND: true,
};

function googleConfigurationReason(detail: Record<string, unknown>) {
  if (Array.isArray(detail.details)) {
    for (const entry of detail.details) {
      if (isRecord(entry) && typeof entry.reason === 'string' && Object.hasOwn(googleConfigurationReasons, entry.reason)) return entry.reason;
    }
  }
  return typeof detail.status === 'string' && Object.hasOwn(googleConfigurationReasons, detail.status) ? detail.status : undefined;
}

function rejectedConfiguration(model: Model, http_status: number, detail: Record<string, unknown>) {
  const issue: ConfigurationIssue = { stage: 'http', http_status };
  const reason = model === google ? googleConfigurationReason(detail) : undefined;
  if (reason) issue.reason = reason;
  return configuration(issue);
}

export function providerFailure(model: Model, status: number, body?: unknown, headers?: Headers, now = Date.now()) {
  const envelope = isRecord(body) ? body : {};
  const detail = isRecord(envelope.error) ? envelope.error : envelope;
  const metadata = isRecord(detail.metadata) ? detail.metadata : {};
  const native = String(detail.code ?? '').toLowerCase();
  const type = openRouter(model) ? envelope.error_type ?? metadata.error_type : undefined;
  const httpStatus = status;
  if (status === 401) return rejectedConfiguration(model, httpStatus, detail);
  if (typeof type === 'string') {
    switch (type) {
      case 'refusal': case 'content_policy_violation': return new ProviderFailure('provider_refusal');
      case 'permission_denied': status = 403; break;
      case 'payment_required': status = 402; break;
      case 'not_found': status = 404; break;
      case 'rate_limit_exceeded': status = 429; break;
      case 'provider_overloaded': case 'provider_unavailable': case 'timeout': case 'server': status = 503; break;
      default: return configuration();
    }
  } else if (['safety', 'prohibited_content', 'blocklist', 'image_safety', 'content_blocked', 'content_filter',
    'moderation_blocked', 'misalignment_policy_violation', 'bio_policy'].includes(native)) {
    return new ProviderFailure('provider_refusal');
  }
  const retry = headers?.get('retry-after');
  const after = retry ? (/^\d+(?:\.\d+)?$/.test(retry) ? now + Number(retry) * 1000 : Date.parse(retry)) : 0;
  const retryAt = Number.isFinite(after) && after > now ? after : 0;
  const outage = (scope: string, reset = now + 5_000) => new ProviderFailure('upstream_unavailable', scope, Math.max(reset, retryAt));
  const message = typeof detail.message === 'string' ? detail.message : '';
  if (openRouter(model)) {
    const budget = status === 403 && ['openrouter_guardrail_budget', 'openrouter_workspace_budget', 'openrouter_key_limit']
      .includes(String(metadata.limit_source));
    if (status === 402 || budget) {
      const reset = typeof metadata.resets_at === 'string' ? Date.parse(metadata.resets_at) : NaN;
      const paidLimit = budget || metadata.limit_source === 'openrouter_key_limit' || metadata.limit_source === 'openrouter_in_flight_budget'
        || metadata.limit_source === 'openrouter_credits' && metadata.reason === 'weight_exceeds_budget';
      const scope = !paidLimit ? 'openrouter-account' : model.endsWith(':free') ? `budget:${model}` : 'openrouter-paid';
      return outage(scope, reset > now ? reset : now + 60_000);
    }
    if (status === 403 && Array.isArray(metadata.reasons)) return new ProviderFailure('provider_refusal');
    if (status === 403 && metadata.limit_source === 'privacy_policy') return configuration();
    if (status === 404) {
      if (native !== 'model_not_found' && message !== `Model not found: ${model}`) return configuration();
      if (model.endsWith(':free')) return outage(`offering:${model}`, now + 60_000);
    }
    if (status === 429 && model.endsWith(':free') && !('provider_code' in metadata || 'provider_name' in metadata || 'raw' in metadata)) {
      const reset = Number(headers?.get('x-ratelimit-reset'));
      const limit = Number(headers?.get('x-ratelimit-limit'));
      if (Number.isSafeInteger(reset) && reset > now && Number.isSafeInteger(limit) && limit > 0
        && headers?.get('x-ratelimit-remaining') === '0') return outage('openrouter-free', reset);
      if (/^(?:rate limit exceeded:\s*)?free-models-per-day\.?$/i.test(message)) return outage('openrouter-free', dailyReset(model, now));
    }
  } else {
    const info = `${native} ${String(detail.status ?? '')} ${message} ${JSON.stringify(detail.details ?? [])}`.toLowerCase();
    if (status === 429 && /per.day|daily|requestsperday|requests_per_day/.test(info)) return outage(model, dailyReset(model, now));
    if (/billing[_ ](disabled|hard_limit_reached|not[_ ]enabled)|insufficient_quota|usage_limit_reached/.test(info)) {
      return outage(model, now + 60_000);
    }
  }
  if (status === 408 || status === 429 || (!type && native === 'rate_limit_exceeded') || status >= 500 || status === 0) return outage(model);
  return [400, 402, 403, 404].includes(status) ? rejectedConfiguration(model, httpStatus, detail) : configuration();
}
