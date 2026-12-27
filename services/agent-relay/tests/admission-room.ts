import type { DatabaseSync } from 'node:sqlite';
import { setImmediate } from 'node:timers/promises';
import { vi } from 'vitest';

import type { TraceStep } from '../../quint-traces';
import { DecisionModel, google, isDecider, terra } from '../src/providers';
import { isRecord } from '../src/type-guards';
import { accountingDatabase, authHeaders, decisionResult, installationHash, testEnv } from './fixtures';

type Fields = Record<string, unknown>;

export interface AdmissionWorld {
  now: number;
  slots: Map<number, { turn: number; classifies: boolean; until: number }>;
  turns: Map<number, { day: number; until: number; admissions: number; classified: boolean; route: string }>;
  earlierTurns: number;
  cool: Map<string, number>;
  terra: number;
  ledger: Map<[number, string], { attempts: number; missing: number }>;
  outcomes: Map<[number, string, string], number>;
  answered: Map<number, number>;
  photos: Map<number, { day: number; until: number; settled: boolean; missing: boolean }>;
  earlierPhotos: number;
  runs: Map<number, { kind: string; model: string; step: string; last: boolean }>;
  asked: number;
  said: { to: number; what: string };
}

export interface RelayWorker {
  fetch(request: Request, env: never, context: never): Promise<Response>;
}

const START = Date.UTC(2026, 7, 10);
const DAY = 86_400_000;
const PROTOCOL = 11;
const at = (milliseconds: number) => START + milliseconds;
const date = (day: number) => new Date(START + day * DAY).toISOString().slice(0, 10);
const hex = (value: number) => String(value).repeat(32);
const frame = (event: Fields) => new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`);

class Call {
  dead = false;
  offersTools = false;
  readonly leaves = new AbortController();
  answer?: { status: number; code: string };
  events: Fields[] = [];
  reader?: ReadableStreamDefaultReader<Uint8Array>;
  upstream?: { model: string; tools: boolean; reply(response: Response): void; breaks(): void };
  stream?: ReadableStreamDefaultController<Uint8Array>;
}

export class AdmissionRoom {
  private readonly db: DatabaseSync;
  private readonly d1: D1Database;
  private readonly calls = new Map<number, Call>();
  private readonly finished = new Set<number>();
  private readonly late: number[] = [];
  private died = false;

  constructor(private readonly relay: RelayWorker, world: AdmissionWorld) {
    vi.clearAllTimers();
    vi.setSystemTime(at(world.now));
    const { sqlite, db } = accountingDatabase();
    this.db = sqlite;
    this.d1 = db;
    const turn = sqlite.prepare('INSERT INTO prompt_turns (installation_hash, turn_id, utc_date, expires_at, model_admissions, classifier_admitted) VALUES (?, ?, ?, ?, ?, 0)');
    for (let n = 0; n < world.earlierTurns; n += 1) turn.run(installationHash, `earlier-${n}`, date(0), at(DAY), 1);
    for (const [id, { until, admissions }] of world.turns) turn.run(installationHash, hex(id), date(0), at(until), admissions);
    if (world.terra) sqlite.prepare('INSERT INTO terra_daily (utc_date, tokens) VALUES (?, ?)').run(date(0), world.terra * 1_000_000);
    const photo = sqlite.prepare('INSERT INTO photo_admissions (installation_hash, request_id, period_start, owner, expires_at, settled, requested_at) VALUES (?, ?, ?, ?, ?, 1, ?)');
    for (let n = 0; n < world.earlierPhotos; n += 1) photo.run(installationHash, `earlier-${n}`, START, 'earlier', START, START);
    vi.stubGlobal('fetch', (input: RequestInfo | URL, init: RequestInit) => this.answersOutside(String(input), init));
    for (const level of ['info', 'warn', 'error'] as const) vi.spyOn(console, level).mockImplementation(() => undefined);
  }

  private database(call: Call): D1Database {
    const until = <T>(work: () => Promise<T>) => (call.dead ? Promise.withResolvers<T>().promise : work());
    return {
      prepare: (sql: string) => ({
        bind: (...values: (string | number | null)[]) => {
          const statement = this.d1.prepare(sql).bind(...values);
          return {
            sql, values,
            first: () => until(() => statement.first()),
            all: () => until(() => statement.all()),
            run: () => until(() => statement.run()),
          };
        },
      }),
      batch: (statements: D1PreparedStatement[]) => until(() => this.d1.batch(statements)),
    } as unknown as D1Database;
  }

  private answersOutside(address: string, init: RequestInit): Promise<Response> {
    const sent = JSON.parse(String(init.body)) as Fields;
    const photo = sent.model === 'gpt-6-luna';
    const text = photo
      ? Buffer.from(String(/base64,\/9j\/([^"]+)/.exec(String(init.body))![1]), 'base64').toString()
      : String(init.body);
    const run = Number(/run-(\d+)/.exec(text)![1]);
    const call = this.calls.get(run);
    if (this.finished.has(run)) this.late.push(run);
    if (!call) return Promise.withResolvers<Response>().promise;
    const { promise, resolve, reject } = Promise.withResolvers<Response>();
    call.offersTools = sent.tools !== undefined && sent.tool_choice !== 'none';
    call.upstream = {
      model: photo ? '' : String(sent.model), tools: call.offersTools,
      reply: resolve, breaks: () => reject(new TypeError('connection lost')),
    };
    init.signal!.addEventListener('abort', () => { call.upstream = undefined; });
    if (!address.startsWith('https://')) reject(new Error(address));
    return promise;
  }

  private ask(r: number, path: string, body: object): void {
    const call = new Call();
    this.calls.set(r, call);
    const request = new Request(`https://relay.test${path}`, {
      method: 'POST', headers: authHeaders(), body: JSON.stringify(body), signal: call.leaves.signal,
    });
    const env = {
      ...testEnv(), AGENT_USAGE_DB: this.database(call), AGENT_MUSE_MODE: 'qualified', AGENT_DECISION_MODE: 'chain',
      GEMINI_DECISION_TIER: 'free', PHOTO_SERVICE_ENABLED: 'true', PHOTO_OPENAI_API_KEY: 'synthetic-photo-key',
    };
    void this.relay.fetch(request, env as never, { waitUntil: () => undefined } as never).then((response) => this.hears(call, response));
  }

  private async hears(call: Call, response: Response): Promise<void> {
    if (response.headers.get('content-type') !== 'text/event-stream') {
      const body = await response.json() as { error?: { code: string } };
      call.answer = { status: response.status, code: body.error?.code ?? 'classified' };
      return;
    }
    call.reader = response.body!.getReader();
    const decoder = new TextDecoder();
    for (;;) {
      const { value, done } = await call.reader.read();
      if (done) break;
      for (const part of decoder.decode(value).split('\n\n').filter(Boolean)) call.events.push(JSON.parse(part.slice(6)) as Fields);
    }
    const last = call.events.at(-1);
    const promised = isRecord(last?.response) ? last.response.relay_tools_enabled ?? call.offersTools : call.offersTools;
    call.answer = {
      status: response.status,
      code: last?.type === 'error' ? (last.error as { code: string }).code
        : promised === call.offersTools ? String(last?.type) : 'reports other tools than it offered',
    };
  }

  private async settles(): Promise<void> {
    const givesUp = performance.now() + 30_000;
    for (let quiet = 0; quiet < 5;) {
      if (performance.now() > givesUp) throw new Error('A request neither answered nor waits for a provider');
      await setImmediate();
      quiet = [...this.calls.values()].every(({ answer, upstream, stream }) => answer ?? upstream ?? stream) ? quiet + 1 : 0;
    }
  }

  private replies(r: number, answer: string): void {
    const call = this.calls.get(r)!;
    const { model, reply, breaks } = call.upstream!;
    call.upstream = undefined;
    const rejects = (status: number, error: Fields) => reply(Response.json({ error }, { status }));
    switch (answer) {
      case 'opens':
      case 'unmetered': {
        if (model === google || isDecider(model as DecisionModel)) {
          const { usage, ...result } = decisionResult(model as DecisionModel);
          return reply(Response.json(answer === 'opens' ? { ...result, usage } : result));
        }
        const body = new ReadableStream<Uint8Array>({
          start: (controller) => { call.stream = controller; },
          cancel: () => { call.stream = undefined; },
        });
        return reply(new Response(body, { headers: { 'content-type': 'text/event-stream' } }));
      }
      case 'busy': return rejects(503, { message: 'overloaded' });
      case 'breaks': return breaks();
      case 'spent': return rejects(429, { message: 'Rate limit exceeded: free-models-per-day' });
      case 'refuses': return rejects(400, { code: 'content_filter', message: 'refused' });
      case 'misconfigured': return rejects(400, { code: 'invalid', message: 'invalid' });
      case 'garbage': return reply(new Response('garbage', { headers: { 'content-type': 'text/plain' } }));
      default: throw new Error(`The driver does not know the answer ${answer}`);
    }
  }

  private streams(r: number, event: string, model: string): void {
    const call = this.calls.get(r)!;
    const stream = call.stream!;
    const usage = { input_tokens: 3_900_000, output_tokens: 100_000, ...(model === terra ? {} : { cost: 0 }) };
    const finished = { object: 'response', status: 'completed', output: [], ...(model === '' ? {} : { model }) };
    if (event !== 'text') call.stream = undefined;
    const ends = (...events: Fields[]) => {
      for (const sent of events) stream.enqueue(frame(sent));
      stream.close();
    };
    switch (event) {
      case 'text': return stream.enqueue(frame({ type: 'response.output_text.delta', delta: 'hello' }));
      case 'completes': return ends({ type: 'response.completed', response: { ...finished, usage } });
      case 'completes unmetered': return ends({ type: 'response.completed', response: finished });
      case 'breaks': return stream.error(new TypeError('connection lost'));
      case 'stops': return ends();
      case 'refuses': return ends({ type: 'response.refusal.delta', delta: 'no' });
      case 'fails': return ends({ type: 'response.failed', response: { error: { code: 'server_error' } } });
      case 'fails metered': return ends({ type: 'response.failed', response: { error: { code: 'server_error' }, usage } });
      default: throw new Error(`The driver does not know the event ${event}`);
    }
  }

  async follow({ action, picks, state: world }: TraceStep<AdmissionWorld>, before: AdmissionWorld): Promise<void> {
    const r = picks.r as number;
    const call = this.calls.get(r)!;
    switch (action) {
      case 'promptIsClassified':
        this.ask(world.asked, '/v1/classify', {
          agent_protocol: PROTOCOL, turn_id: hex(picks.turn as number), input: [{ role: 'user', content: `run-${world.asked}` }],
        });
        break;
      case 'replyIsAsked':
        this.ask(world.asked, '/v1/respond', {
          agent_protocol: PROTOCOL, turn_id: hex(picks.turn as number), effort: 'high', route: 'work', allow_tools: true,
          input: [{ type: 'configuration_update', reasoning: { effort: 'high' } }, { role: 'user', content: `run-${world.asked}` }],
        });
        break;
      case 'photoIsAsked':
        this.ask(world.asked, '/v1/photo', {
          photo_protocol: 2, request_id: hex(picks.photo as number), target_language: 'ko', image_size: [1280, 720],
          image_base64: `/9j/${Buffer.from(`run-${world.asked}`.padEnd(9)).toString('base64')}`,
        });
        break;
      case 'providerAnswers':
      case 'photoIsAnswered':
        this.replies(r, picks.answer as string);
        break;
      case 'streamStarts':
        this.replies(r, 'opens');
        break;
      case 'textArrives':
        this.streams(r, 'text', before.runs.get(r)!.model);
        break;
      case 'streamGoesOn':
      case 'photoStreams':
        this.streams(r, picks.event as string, before.runs.get(r)!.model);
        break;
      case 'clientLeaves':
        if (picks.closes === true) void call.reader!.cancel();
        else call.leaves.abort();
        break;
      case 'workerDies':
        call.dead = true;
        this.died = true;
        this.calls.delete(r);
        break;
      case 'timePasses':
      case 'timeRunsOut':
        await vi.advanceTimersByTimeAsync(world.now - before.now);
        break;
      default:
        throw new Error(`The driver does not know ${action}`);
    }
    await this.settles();
    this.matches(world);
  }

  private matches(world: AdmissionWorld): void {
    const rows = (sql: string) => this.db.prepare(sql).all() as Record<string, never>[];
    const sorted = (values: unknown[]) => values.map((value) => JSON.stringify(value)).sort();
    const finished = [...this.calls].filter(([, call]) => call.answer);
    const { to, what } = world.said;
    const model = {
      slots: sorted([...world.slots].map(([slot, held]) => [slot, hex(held.turn), held.classifies ? 1 : 0, at(held.until)])),
      turns: sorted([...world.turns].map(([id, turn]) =>
        [hex(id), date(turn.day), at(turn.until), turn.admissions, turn.classified ? 1 : 0, turn.route || null])),
      cool: sorted([...world.cool].filter(([, until]) => until > world.now).map(([scope, until]) => [scope, at(until)])),
      terra: world.terra * 1_000_000,
      ledger: sorted([...world.ledger].map(([[day, name], { attempts, missing }]) => [date(day), name, attempts, missing])),
      outcomes: sorted([...world.outcomes].map(([[day, name, outcome], attempts]) => [date(day), name, outcome, attempts])),
      answered: sorted([...world.answered].map(([day, requests]) => [date(day), requests])),
      photos: sorted([...world.photos].map(([id, photo]) =>
        [hex(id), at(photo.day * DAY), at(photo.until), photo.settled ? 1 : 0, photo.missing ? 1 : 0])),
      runs: sorted([...world.runs].map(([r, run]) => [r, run.model, run.step, run.kind === 'respond' && !run.last])),
      said: to === 0 ? [] : [[to, what]],
      open: [],
      late: [],
      timers: 0,
    };
    const code = {
      slots: sorted(rows('SELECT slot, turn_id, classification, expires_at FROM request_slots WHERE slot < 2').map(Object.values)),
      turns: sorted(rows(`SELECT turn_id, utc_date, expires_at, model_admissions, classifier_admitted, response_route FROM prompt_turns
        WHERE turn_id NOT LIKE 'earlier-%'`).map(Object.values)),
      cool: sorted(rows(`SELECT scope, until_ms FROM provider_cooldowns WHERE until_ms > ${Date.now()}`).map(Object.values)),
      terra: (rows(`SELECT tokens FROM terra_daily WHERE utc_date = '${new Date().toISOString().slice(0, 10)}'`)[0]?.tokens ?? 0) as number,
      ledger: sorted(rows(`SELECT utc_date, model, SUM(attempts), SUM(missing_usage_count) FROM provider_usage_daily
        GROUP BY utc_date, model`).map(Object.values)),
      outcomes: sorted(rows('SELECT utc_date, model, outcome, attempts FROM provider_missing_usage_daily').map(Object.values)),
      answered: sorted(rows('SELECT utc_date, SUM(requests) FROM protocol_daily GROUP BY utc_date').map(Object.values)),
      photos: sorted(rows(`SELECT request_id, period_start, expires_at, settled, missing_usage FROM photo_admissions
        WHERE request_id NOT LIKE 'earlier-%'`).map(Object.values)),
      runs: sorted([...this.calls].filter(([, call]) => !call.answer).map(([r, call]) => {
        const run = world.runs.get(r);
        return [r, call.upstream?.model ?? run?.model, call.upstream ? 'waiting' : call.stream ? 'streaming' : 'silent',
          run?.kind === 'respond' && (call.upstream?.tools ?? !run.last)];
      })),
      said: finished.map(([r, call]) => [r, what === 'left' && r === to ? 'left' : call.answer!.code]),
      open: finished.filter(([, call]) => call.upstream ?? call.stream).map(([r]) => r),
      late: this.late,
      timers: this.died || finished.length < this.calls.size ? 0 : vi.getTimerCount(),
    };
    for (const [r] of finished) {
      this.calls.delete(r);
      this.finished.add(r);
    }
    if (JSON.stringify(model) !== JSON.stringify(code)) {
      throw new Error(`The model and the code differ\nmodel ${JSON.stringify(model, null, 1)}\ncode ${JSON.stringify(code, null, 1)}`);
    }
  }
}
