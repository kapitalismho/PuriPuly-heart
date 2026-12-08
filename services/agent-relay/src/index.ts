import { createServicePage } from '../../service-page';
import { authenticate, hasTokenSecret } from './auth';
import { contractFor, supportedProtocols } from './contracts';
import { classify, respond } from './dispatch';
import { ProviderFailure, providerPolicy, ProviderReceipt } from './providers';
import { PhotoEnv, receivePhoto, receivePhotoAllowance } from './photo';
import { ClassifyRequest, isClassifyRequest, isRespondRequest, maxClassifyBytes, maxRespondBytes, readRequestJson, RespondRequest } from './requests';
import { receiveSupport, SupportEnv } from './support';
import { isRecord } from './type-guards';
import { Admission, checkAllowance, photoPolicy, usageRecorder, UsageEnv } from './usage';

type Env = UsageEnv & SupportEnv & PhotoEnv & {
  PURI_TOKEN_SECRET?: string;
  AGENT_SERVICE_ENABLED?: string;
};

const rootPage = createServicePage(
  'Agent Relay',
  'Agent Relay sends requests from the Puri assistant to its model provider and streams replies back to the app. It also handles photo translation requests and support reports that users choose to send.',
);

function photoAllowance(env: Env): number {
  try {
    return photoPolicy(env.PHOTO_POLICY).allowance;
  } catch {
    return photoPolicy().allowance;
  }
}
const supported = supportedProtocols.join(', ');

function error(status: number, code: string, message: string, provider_receipt?: ProviderReceipt): Response {
  const busy = code === 'service_busy';
  return Response.json({ error: { code, message, provider_receipt, ...(busy ? { retry_after_ms: 1000 } : {}) } }, {
    status,
    headers: { 'cache-control': 'no-store', ...(busy ? { 'retry-after': '1' } : {}) },
  });
}

function accountingFailure(receipt?: ProviderReceipt) {
  return error(503, 'service_shutdown', 'Usage accounting is unavailable. Try again later.', receipt);
}

function providerError(err: unknown, responseRequest = false) {
  if (!(err instanceof ProviderFailure) || err.code === 'service_shutdown') {
    return accountingFailure();
  }
  if (err.code === 'provider_configuration_error') {
    return error(503, err.wireCode, 'The configured model service rejected its credentials, request or response contract.', err.receipt);
  }
  if (responseRequest && err.code === 'upstream_unavailable') {
    return error(503, 'service_shutdown', 'The assistant model is temporarily unavailable. Try again later.');
  }
  return error(502, err.code, 'The assistant model could not complete this request. Try again later.');
}

export default {
  async fetch(request: Request, env: Env, context?: Pick<ExecutionContext, 'waitUntil'>): Promise<Response> {
    const started = Date.now();
    const url = new URL(request.url);
    const page = rootPage(url, request.method);
    if (page) return page;
    const classification = url.pathname === '/v1/classify';
    const support = url.pathname === '/v1/support';
    const photo = url.pathname === '/v1/photo';
    const photoAllowanceRequest = url.pathname === '/v1/photo/allowance';
    if (!classification && !support && !photo && !photoAllowanceRequest && url.pathname !== '/v1/respond') {
      return error(404, 'not_found', 'Unknown relay endpoint.');
    }
    if (request.method !== 'POST') {
      return error(405, 'method_not_allowed', 'Use POST /v1/classify, /v1/respond or /v1/support.');
    }
    if (!hasTokenSecret(env.PURI_TOKEN_SECRET)) {
      return error(503, 'service_shutdown', 'The assistant service is not configured. Try again later.');
    }
    const installation = await authenticate(request, env.PURI_TOKEN_SECRET);
    if (!installation) {
      return error(401, 'service_authentication_failed', 'The assistant service could not authenticate. Reconnect through PuriPuly.');
    }
    if (support) return receiveSupport(request, env, installation);
    if (photo) return receivePhoto(request, env, installation, context);
    if (photoAllowanceRequest) return receivePhotoAllowance(env, installation);
    if (env.AGENT_SERVICE_ENABLED !== 'true') {
      return error(503, 'service_shutdown', 'The assistant service is stopped. Settings, Cancel and the static guide remain available.');
    }
    let body: unknown;
    try {
      body = await readRequestJson(request, classification ? maxClassifyBytes : maxRespondBytes);
    } catch (caught) {
      if (caught instanceof Error && caught.message === 'request_too_large') {
        return error(413, 'request_too_large', 'The agent request exceeds the supported byte limit.');
      }
      return error(400, classification ? 'unsupported_agent_protocol' : 'invalid_request', 'Send a valid agent request.');
    }
    if (!isRecord(body) || !contractFor(body.agent_protocol) || body.turn_id === undefined) {
      return error(400, 'unsupported_agent_protocol', `Update the app to use a supported agent protocol (${supported}).`);
    }
    if (!(classification ? isClassifyRequest(body) : isRespondRequest(body))) {
      return error(400, classification ? 'unsupported_agent_protocol' : 'invalid_request', `Use a supported agent_protocol (${supported}) and its classification or response fields only.`);
    }
    let policy;
    try { policy = providerPolicy(env); } catch (err) { return providerError(err); }
    let admission: Admission;
    try {
      admission = await checkAllowance(env, installation, (body as ClassifyRequest | RespondRequest).turn_id, classification);
    } catch {
      return error(503, 'service_shutdown', 'Usage accounting is unavailable. No model request was started. Try again later.');
    }
    if ('error' in admission) {
      if (admission.error === 'service_turn_exhausted') {
        return error(429, admission.error, 'This prompt turn is expired or has reached its model request limit. Submit a new prompt.');
      }
      if (admission.error === 'service_busy') {
        return error(429, admission.error, 'An assistant request is already running. Wait for it to finish before trying again.');
      }
      return error(429, admission.error, 'The daily limit of 30 submitted prompts is reached for this UTC day. Settings, Cancel and the static guide remain available.');
    }
    const accounting = admission.accounting;
    accounting.protocol = (body as ClassifyRequest | RespondRequest).agent_protocol;
    const recorder = usageRecorder(accounting, context);
    try {
      if (!classification) return await respond(env, policy, accounting, body as RespondRequest, request.signal,
        recorder, photoAllowance(env), context);
      const result = await classify(env, policy, accounting, body as ClassifyRequest, request.signal, recorder,
        Math.min(started + 4800, accounting.deadline));
      await recorder.settle();
      return Response.json(result, { headers: { 'cache-control': 'no-store' } });
    } catch (err) {
      try { await recorder.settle(); } catch { return accountingFailure(err instanceof ProviderFailure ? err.receipt : undefined); }
      return providerError(err, !classification);
    }
  },
};
