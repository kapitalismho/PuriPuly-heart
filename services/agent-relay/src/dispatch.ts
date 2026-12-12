import { contracts } from './contracts';
import { abortOutcome, beforeAbort, deadlineExceeded, Lifetime, requestLifetime } from './lifetime';
import { checkReceipt, decider, deciderBase, endpoint, google, isMuse, Model, muse, museBase, Policy, ProviderEnv, ProviderFailure, providerFailure, ResponseModel, terra, unavailable } from './providers';
import { ClassifyRequest, RespondRequest } from './requests';
import { responseRequest } from './response-request';
import { classifierQuestions, decisionUsage, normalizeDecision, refusedAnswers } from './scope';
import { responseStream } from './stream';
import { isRecord } from './type-guards';
import { Accounting, Attempt, available, coolDown, freeUnavailable, pinMuse, Recorder } from './usage';
const questions = new Map([...contracts].map(([protocol, contract]) => [protocol, classifierQuestions(contract)]));

async function json(response: Response, signal: AbortSignal) {
  const reader = response.body?.getReader();
  if (!reader) return undefined;
  const cancel = () => { void reader.cancel().catch(() => {}); };
  signal.addEventListener('abort', cancel, { once: true });
  if (signal.aborted) cancel();
  const decoder = new TextDecoder();
  let text = '';
  try {
    for (;;) {
      const { value, done } = await beforeAbort(signal, () => reader.read());
      if (done) break;
      text += decoder.decode(value, { stream: true });
    }
    if (signal.aborted) throw unavailable();
    try { return JSON.parse(text + decoder.decode()) as unknown; } catch { return undefined; }
  } finally { signal.removeEventListener('abort', cancel); reader.releaseLock(); }
}

async function post(env: ProviderEnv, model: Model, body: string, signal: AbortSignal, recorder: Recorder) {
  const { url, headers } = endpoint(env, model);
  if (signal.aborted) throw unavailable();
  const attempt = recorder.start(model);
  let response: Response;
  try {
    response = await beforeAbort(signal, () => fetch(url, { method: 'POST', headers, body, signal, redirect: 'manual' }));
  } catch (err) {
    attempt.outcome = signal.aborted ? abortOutcome(signal) : 'network_error';
    throw err;
  }
  if (response.status >= 300 && response.status < 400) {
    attempt.outcome = 'provider_error';
    void response.body?.cancel();
    throw new ProviderFailure('provider_configuration_error');
  }
  if (!response.ok) {
    attempt.outcome = 'provider_error';
    const result = await json(response, signal).catch(() => undefined);
    if (isRecord(result)) {
      attempt.usage = model === google ? decisionUsage(model, result) : result.usage;
      attempt.served = result.model;
      checkReceipt(model, result, attempt.usage);
    }
    throw providerFailure(model, response.status, result, response.headers);
  }
  return { response, attempt };
}

async function failure(a: Accounting, model: Model, err: unknown, cancelled: boolean) {
  if (err instanceof ProviderFailure && err.receipt) throw err;
  if (cancelled) throw unavailable();
  const fault = err instanceof ProviderFailure ? err : providerFailure(model, 0);
  if (fault.code !== 'upstream_unavailable') throw fault;
  if (fault.scope && fault.until) await coolDown(a, fault.scope, fault.until);
}

const googleBudgetMs = 1000;

export async function classify(env: ProviderEnv, policy: Policy, a: Accounting, body: ClassifyRequest, signal: AbortSignal,
  recorder: Recorder, deadline: number) {
  const schema = questions.get(body.agent_protocol)!;
  const fallback = policy.decisions.indexOf(google);
  for (const [index, model] of policy.decisions.entries()) {
    if (model === deciderBase && policy.decisions.includes(decider) && !freeUnavailable(a, decider)) continue;
    const limit = index < fallback && available(a, google) ? deadline - googleBudgetMs : deadline;
    if (!available(a, model) || signal.aborted || Date.now() >= limit) continue;
    const budget = model === google ? Math.min(deadline, Date.now() + googleBudgetMs) : limit;
    const life = requestLifetime(budget, signal);
    try {
      const data = body.input[0].content;
      const { response, attempt } = await post(env, model, JSON.stringify({ model,
        ...(model === google ? { input: data } : { state: data, provider: { data_collection: 'deny' } }),
        questions: schema }), life.abort.signal, recorder);
      try {
        const result = await json(response, life.abort.signal);
        attempt.usage = decisionUsage(model, result);
        if (isRecord(result)) attempt.served = result.model;
        return normalizeDecision(model, schema, result);
      } catch (err) {
        attempt.outcome = life.abort.signal.aborted ? abortOutcome(life.abort.signal) : 'invalid_response';
        throw err;
      }
    } catch (err) {
      if (err instanceof ProviderFailure && err.code === 'provider_refusal') return {
        model, requested_model: model, model_source: 'request', answers: refusedAnswers,
      };
      if (err instanceof ProviderFailure && err.configurationIssue && !signal.aborted) {
        console.warn('relay_classifier_configuration_error', { model, ...err.configurationIssue });
        if (policy.decisions.length > 1) continue;
      }
      await failure(a, model, err, signal.aborted);
    } finally { life.abort.abort(); life.release(); }
  }
  throw unavailable();
}

export async function respond(env: ProviderEnv, policy: Policy, a: Accounting, body: RespondRequest, source: AbortSignal,
  recorder: Recorder, allowance: number, context?: Pick<ExecutionContext, 'waitUntil'>) {
  const life = requestLifetime(a.deadline, source);
  const candidates: ResponseModel[] = [];
  if (!policy.benchmark && a.route === 'terra') candidates.push(terra);
  if (policy.museEnabled) {
    if (policy.benchmark) candidates.push(muse);
    else if (a.route === 'muse-paid' || policy.muse === museBase) candidates.push(museBase);
    else candidates.push(muse, museBase);
  }
  let next = 0;
  let active: { model: ResponseModel; response: Response; attempt: Attempt; life: Lifetime; clear(): void } | undefined;
  const close = () => { if (active) { active.clear(); active.life.abort.abort(); active.life.release(); active = undefined; } };
  async function open() {
    while (next < candidates.length && !life.abort.signal.aborted) {
      const model = candidates[next++];
      if (model === museBase && candidates[next - 2] === muse && !freeUnavailable(a, muse)) continue;
      if (!available(a, model)) continue;
      const round = requestLifetime(a.deadline, life.abort.signal);
      const timer = model === terra && next < candidates.length ? setTimeout(() => round.abort.abort(deadlineExceeded()), 15_000) : undefined;
      const clear = () => clearTimeout(timer);
      try {
        const result = await post(env, model, responseRequest(model, body, a, allowance), round.abort.signal, recorder);
        if (!result.response.body || result.response.headers.get('content-type')?.split(';')[0] !== 'text/event-stream') {
          result.attempt.outcome = 'invalid_response';
          void result.response.body?.cancel();
          throw new ProviderFailure('upstream_invalid_response');
        }
        if (isMuse(model)) {
          const route = model === museBase ? 'muse-paid' : 'muse';
          if (a.route !== route) {
            try { await pinMuse(a, route); } catch {
              result.attempt.outcome = 'aborted';
              void result.response.body.cancel();
              throw new ProviderFailure('service_shutdown');
            }
          }
        }
        active = { ...result, model, life: round, clear };
        return { ...active, signal: round.abort.signal };
      } catch (err) {
        clear(); round.abort.abort(); round.release();
        await failure(a, model, err, life.abort.signal.aborted);
      }
    }
    throw unavailable();
  }
  const release = () => { close(); life.abort.abort(); life.release(); };
  try {
    return responseStream(await open(), {
      async recover(err, visible) {
        const model = active!.model;
        close();
        await failure(a, model, err, life.abort.signal.aborted);
        if (visible) throw unavailable();
        return open();
      }, settle: recorder.settle, release, cancel: () => life.abort.abort(), source, context,
      allowTools: !a.finalAdmission && body.allow_tools && body.route !== 'social' && body.route !== 'out_of_scope',
    });
  } catch (err) { release(); throw err; }
}
