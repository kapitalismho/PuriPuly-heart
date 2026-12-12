export const requestDeadlineMs = 300_000;
export const requestLeaseMs = 360_000;

// A deadline abort carries a TimeoutError reason; a caller or client abort keeps its own reason.
export const deadlineExceeded = () => new DOMException('Request deadline exceeded', 'TimeoutError');
export const abortOutcome = (signal: AbortSignal) =>
  signal.reason instanceof DOMException && signal.reason.name === 'TimeoutError' ? 'timeout' as const : 'aborted' as const;

export type Lifetime = { abort: AbortController; release(): void };
export function requestLifetime(deadline: number, source: AbortSignal): Lifetime {
  const abort = new AbortController();
  const cancel = () => abort.abort(source.reason);
  const expire = () => abort.abort(deadlineExceeded());
  const timer = setTimeout(expire, Math.max(0, deadline - Date.now()));
  source.addEventListener('abort', cancel, { once: true });
  if (source.aborted) cancel();
  else if (deadline <= Date.now()) expire();
  return { abort, release() {
    clearTimeout(timer);
    source.removeEventListener('abort', cancel);
  } };
}

export function beforeAbort<T>(signal: AbortSignal, operation: () => Promise<T>): Promise<T> {
  if (signal.aborted) return Promise.reject(new Error('request_aborted'));
  const { promise, resolve, reject } = Promise.withResolvers<T>();
  const cancelled = () => reject(new Error('request_aborted'));
  signal.addEventListener('abort', cancelled, { once: true });
  try {
    operation().then((value) => {
      signal.removeEventListener('abort', cancelled);
      resolve(value);
    }, (error: unknown) => {
      signal.removeEventListener('abort', cancelled);
      reject(error);
    });
  } catch (error) {
    signal.removeEventListener('abort', cancelled);
    reject(error);
  }
  return promise;
}
