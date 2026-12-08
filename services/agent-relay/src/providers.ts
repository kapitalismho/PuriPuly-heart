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
  if (!key?.trim()) throw configuration();
  const auth: Record<string, string> = model === google ? { 'x-goog-api-key': key } : { authorization: `Bearer ${key}` };
  if (isMuse(model)) auth['x-openrouter-metadata'] = 'enabled';
  const url = model === google ? 'https://generativelanguage.googleapis.com/v1beta/decisions'
    : isDecider(model) ? 'https://openrouter.ai/api/alpha/decisions'
    : isMuse(model) ? 'https://openrouter.ai/api/v1/responses' : 'https://api.openai.com/v1/responses';
  return { url, headers: { ...auth, 'content-type': 'application/json' } };
}

export class ProviderFailure extends Error {
  constructor(readonly code: 'upstream_unavailable' | 'upstream_invalid_response' | 'provider_configuration_error' | 'provider_refusal' | 'service_shutdown',
    readonly scope?: string, readonly until?: number) { super(code); }
}
export const configuration = () => new ProviderFailure('provider_configuration_error');
export const unavailable = () => new ProviderFailure('upstream_unavailable');
export const openRouter = (model: Model) => model !== terra && model !== google;
export const isMuse = (model: Model) => model === muse || model === museBase;
export const isDecider = (model: Model) => model === decider || model === deciderBase;

export function servedModel(model: Model, value: unknown): value is string {
  if (model === value) return true;
  if (typeof value !== 'string') return false;
  if (isDecider(model)) return /^perplexity\/pplx-decider-v1\.3-\d{8}(:free)?$/.test(value);
  if (isMuse(model)) return /^meta\/muse-ember-1\.1-\d{8}(:free)?$/.test(value);
  return model === terra && /^gpt-5\.6-terra-\d{4}-\d{2}-\d{2}$/.test(value);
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

export function providerFailure(model: Model, status: number, body?: unknown, headers?: Headers, now = Date.now()) {
  const detail = isRecord(body) && isRecord(body.error) ? body.error : isRecord(body) ? body : {};
  const code = String(detail.code ?? '').toLowerCase();
  const info = `${code} ${String(detail.status ?? '')} ${String(detail.message ?? '')} ${JSON.stringify(detail.details ?? [])}`.toLowerCase();
  if (['safety', 'prohibited_content', 'blocklist', 'image_safety', 'content_blocked', 'content_filter', 'moderation_blocked'].includes(code)
    || (openRouter(model) && status === 403 && isRecord(detail.metadata) && Array.isArray(detail.metadata.reasons))) {
    return new ProviderFailure('provider_refusal');
  }
  const retry = headers?.get('retry-after');
  const after = retry ? (/^\d+(?:\.\d+)?$/.test(retry) ? now + Number(retry) * 1000 : Date.parse(retry)) : 0;
  let until = Math.max(now + 5_000, Number.isFinite(after) ? after : 0);
  let scope: string = model;
  if (status === 404 && model.endsWith(':free') && (code === 'model_not_found'
    || detail.message === `Model not found: ${model}`)) {
    return new ProviderFailure('upstream_unavailable', `offering:${model}`, now + 60_000);
  }
  if (openRouter(model) && (status === 401 || status === 403 || status === 404)) return configuration();
  if (openRouter(model) && (status === 402 || /insufficient_(credits|quota)|credit_limit|key_limit|budget_exceeded/.test(info))) {
    scope = 'openrouter-account';
    until = Math.max(until, now + 60_000);
  } else if ((status === 429 || code === 'rate_limit_exceeded') && /per.day|daily|free.model.*day|requestsperday|requests_per_day/.test(info)) {
    if (model.endsWith(':free') && /free/.test(info)) scope = 'openrouter-free';
    until = Math.max(until === now + 5_000 ? 0 : until, dailyReset(model, now));
  } else if ((model === google || model === terra) && /billing[_ ](disabled|hard_limit_reached|not[_ ]enabled)|insufficient_quota|usage_limit_reached/.test(info)) {
    until = Math.max(until, now + 60_000);
  } else if (status === 429 || code === 'rate_limit_exceeded') {
    if (model.endsWith(':free') && /free[-_ ](pool|quota|allowance).*(exhausted|depleted)/.test(info)) scope = 'openrouter-free';
  } else if (status === 408 || status >= 500 || status === 0) {
    if (openRouter(model) && [502, 503, 504].includes(status) && !isRecord(detail.metadata)) scope = 'openrouter-account';
  } else return configuration();
  return new ProviderFailure('upstream_unavailable', scope, until);
}
