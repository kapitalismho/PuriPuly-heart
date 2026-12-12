import { PhotoResponseOutput } from './photo-output';
import { checkReceipt, configuration, isMuse, ProviderFailure, providerFailure, ProviderReceipt, ResponseModel, unavailable } from './providers';
import { abortOutcome } from './lifetime';
import type { Attempt, AttemptOutcome } from './usage';
import { isRecord } from './type-guards';

type Settlement = (result: unknown) => Promise<void>;

async function* upstreamEvents(reader: ReadableStreamDefaultReader<Uint8Array>): AsyncGenerator<unknown> {
  const decoder = new TextDecoder();
  let fragments: string[] = [];
  let data: string | string[] | undefined;
  while (true) {
    const { value, done } = await reader.read();
    const chunk = decoder.decode(value, { stream: !done });
    let offset = 0;
    let boundary: number;
    while ((boundary = chunk.indexOf('\n', offset)) !== -1) {
      let line = chunk.slice(offset, boundary);
      offset = boundary + 1;
      if (fragments.length) {
        fragments.push(line);
        line = fragments.join('');
        fragments = [];
      }
      if (line.endsWith('\r')) line = line.slice(0, -1);
      if (line.startsWith('data:')) {
        const part = line.slice(line.charCodeAt(5) === 32 ? 6 : 5);
        if (data === undefined) data = part;
        else if (typeof data === 'string') data = [data, part];
        else data.push(part);
      } else if (!line && data !== undefined) {
        yield JSON.parse(typeof data === 'string' ? data : data.join('\n'));
        data = undefined;
      }
    }
    if (offset < chunk.length) fragments.push(chunk.slice(offset));
    if (done) {
      if (fragments.length || data !== undefined) throw new Error('upstream_invalid_response');
      return;
    }
  }
}

function roundOutcome(signal: AbortSignal, cancelled: boolean, failure: unknown): AttemptOutcome {
  if (signal.aborted) return abortOutcome(signal);
  if (cancelled) return 'aborted';
  if (failure instanceof ProviderFailure) return failure.code === 'upstream_invalid_response' ? 'invalid_response' : 'provider_error';
  return failure === undefined ? 'interrupted' : 'network_error';
}

export type StreamRound = { response: Response; signal: AbortSignal; model?: ResponseModel; attempt?: Attempt; clear?(): void };
type StreamOptions = {
  settle: Settlement; release(): void; cancel(): void; source: AbortSignal; context?: Pick<ExecutionContext, 'waitUntil'>;
  photo?: boolean; allowTools?: boolean; recover?(err: unknown, visible: boolean): Promise<StreamRound>;
};

export function responseStream(initial: StreamRound, options: StreamOptions): Response {
  const { source, settle, release, context } = options;
  const photoOutput = options.photo ? new PhotoResponseOutput() : undefined;
  const encoder = new TextEncoder();
  let cancelled = false;
  let downstreamCancelled = false;
  let completed = false;
  let visible = false;
  let result: unknown;
  let pump: Promise<void>;
  const stop = () => { cancelled = true; options.cancel(); };
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      const emit = (event: Record<string, unknown>) => {
        if (!cancelled) controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
      };
      source.addEventListener('abort', stop, { once: true });
      if (source.aborted) stop();
      pump = (async () => {
        let code = 'upstream_unavailable';
        let receipt: ProviderReceipt | undefined;
        try {
          let round = initial;
          for (;;) {
            const reader = round.response.body!.getReader();
            const interrupt = () => { void reader.cancel().catch(() => {}); };
            round.signal.addEventListener('abort', interrupt, { once: true });
            if (round.signal.aborted) interrupt();
            let failure: unknown;
            let refusal = false;
            try {
              for await (const event of upstreamEvents(reader)) {
                if (cancelled || round.signal.aborted) break;
                if (!isRecord(event)) throw new ProviderFailure('upstream_invalid_response');
                const snapshot = isRecord(event.response) ? event.response : undefined;
                const failed = event.type === 'error' || event.type === 'response.failed';
                const evidence = snapshot ?? event;
                const usage = evidence.usage ?? event.usage;
                if (round.attempt && (snapshot || failed || usage !== undefined)) {
                  if (usage !== undefined) round.attempt.usage = usage;
                  if (evidence.model !== undefined) round.attempt.served = evidence.model;
                }
                const endpoint = round.model && (snapshot || failed || usage !== undefined || event.openrouter_metadata)
                  ? checkReceipt(round.model, evidence, usage, evidence.openrouter_metadata ?? event.openrouter_metadata) : undefined;
                const selected = photoOutput?.accept(event);
                if (selected) emit({ type: 'text_delta', text: selected });
                if (round.model && (event.type === 'response.refusal.delta' || event.type === 'response.refusal.done'
                  || event.type === 'response.content_part.added' && isRecord(event.part) && event.part.type === 'refusal')) refusal = true;
                if (event.type === 'response.output_text.delta') {
                  if (typeof event.delta !== 'string') throw new ProviderFailure('upstream_invalid_response');
                  if (!photoOutput && event.delta) {
                    visible = true;
                    round.clear?.();
                    emit({ type: 'text_delta', text: event.delta });
                  }
                } else if (failed) {
                  result = snapshot;
                  const native = isRecord(evidence.error) ? evidence.error.code : evidence.code;
                  const status = typeof native === 'number' && native >= 400 && native <= 599 ? native
                    : native === 'server_error' ? 500 : native === 'rate_limit_exceeded' ? 429 : 400;
                  throw round.model ? providerFailure(round.model, status, evidence) : unavailable();
                } else if (event.type === 'response.completed' || event.type === 'response.incomplete') {
                  result = event.response;
                  if (!isRecord(result) || result.object !== 'response' || !Array.isArray(result.output)) {
                    throw new ProviderFailure('upstream_invalid_response');
                  }
                  if (round.model && isMuse(round.model)) {
                    if (typeof result.model !== 'string') throw configuration();
                    result.requested_model = round.model;
                    if (!options.allowTools && result.output.some((item) => isRecord(item) && item.type === 'function_call')) {
                      throw new ProviderFailure('upstream_invalid_response');
                    }
                    result.output = result.output.filter((item) => isRecord(item) && (item.type === 'message' || item.type === 'function_call'));
                    result.selected_model = endpoint?.selected_model;
                    if (endpoint?.provider) result.provider = endpoint.provider;
                    result.relay_tools_enabled = options.allowTools;
                    delete result.openrouter_metadata;
                  }
                  const pending = event.type === 'response.completed' ? photoOutput?.finish(result) : undefined;
                  if (pending) emit({ type: 'text_delta', text: pending });
                  round.clear?.();
                  try { await settle(result); } catch { throw new ProviderFailure('service_shutdown'); }
                  delete result.instructions;
                  delete result.tools;
                  emit({ type: 'completed', response: result });
                  completed = true;
                  return;
                }
              }
            } catch (err) {
              failure = err instanceof SyntaxError || err instanceof Error && err.message === 'upstream_invalid_response'
                ? new ProviderFailure('upstream_invalid_response') : err;
            } finally {
              round.signal.removeEventListener('abort', interrupt);
              await reader.cancel().catch(() => {});
              reader.releaseLock();
            }
            if (round.attempt) round.attempt.outcome = roundOutcome(round.signal, cancelled, failure);
            if (refusal && !(failure instanceof ProviderFailure && (failure.receipt || failure.code === 'service_shutdown'))) throw new ProviderFailure('provider_refusal');
            if (cancelled || !options.recover) throw failure instanceof ProviderFailure ? failure : unavailable();
            round = await options.recover(failure, visible);
          }
        } catch (err) {
          code = err instanceof ProviderFailure ? err.wireCode : 'service_shutdown';
          if (err instanceof ProviderFailure) receipt = err.receipt;
        } finally {
          release();
          source.removeEventListener('abort', stop);
          try {
            if (!completed) await settle(result);
          } catch {
            code = 'service_shutdown';
          }
          if (!cancelled && !completed) emit({ type: 'error', error: { code, provider_receipt: receipt } });
          if (!downstreamCancelled) controller.close();
        }
      })();
      context?.waitUntil(pump);
    },
    async cancel() {
      downstreamCancelled = true;
      stop();
      await pump;
    },
  });
  return new Response(body, { headers: { 'content-type': 'text/event-stream', 'cache-control': 'no-store' } });
}
