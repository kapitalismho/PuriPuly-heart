import { createHmac } from 'node:crypto';
import type { DatabaseSync } from 'node:sqlite';
import { vi } from 'vitest';

import type { TraceStep } from '../../../quint-traces';
import { createDeviceKeyPair, signCanonicalDiscordIssueRequest, type DeviceKeyPair } from './installation-proof';
import type { TestBrokerEnv } from './sqlite-d1';

type Value = string | number | bigint | null;
type Fields = Record<string, unknown>;

export interface IssuanceOp {
  person: string;
  place: string;
  state: string;
  why: string;
  known: boolean;
  attempt: number;
  key: number;
  sent: boolean;
  clean: boolean;
  cleaner: number;
  offer: string;
  offered: number;
}

export interface IssuanceWorld {
  now: number;
  cap: number;
  ops: Map<number, IssuanceOp>;
  accounts: Map<string, { state: string; place: string; key: number; since: number; started: boolean }>;
  runs: Map<number, { kind: string; op: number; step: string; attempt: number; key: number }>;
  asked: number;
  keys: Set<number>;
  made: number;
  source: Map<number, { op: number; attempt: number }>;
  acknowledged: Set<number>;
  said: { how: string; what: string };
}

export interface BrokerWorker {
  fetch(request: Request, env: never, context: never): Response | Promise<Response>;
  scheduled(controller: { scheduledTime: number; cron: string }, env: never, context: never): Promise<void>;
}

export interface IssuanceService {
  worker: BrokerWorker;
  env(): TestBrokerEnv;
  account(db: DatabaseSync, person: string): { state: string; place: string; ref: string | null };
}

const START = Date.UTC(2026, 7, 10);
const REDIRECT = 'http://127.0.0.1:62187/discord/callback';
const OPENROUTER = 'https://openrouter.ai/api/v1';
const SNOWFLAKES: Record<string, string> = { dana: '175928847299117063', dave: '175928847299117064' };
const secret = {
  discord: 'replay-discord-user-ref-secret',
  qq: 'replay-qq-auth-hmac-psk',
};
const hmac = (key: string, text: string) => createHmac('sha256', key).update(text);

export const isDiscord = (person: string) => person in SNOWFLAKES;
export const subjectRef = (person: string) => isDiscord(person)
  ? `ph-discord-user-v1_${hmac(secret.discord, `puripuly-heart:discord-user:v1\n${SNOWFLAKES[person]}`).digest('base64url')}`
  : `ph-qq-subject-v1_${hmac(secret.qq, `puripuly-heart:qq-subject:v1\nqq-${person}`).digest('base64url')}`;
const installation = (place: string) => `installation-${place}`;
const operation = (o: number) => `ph-mop-v1_${String(o).repeat(32)}`;
const resumeToken = (o: number) => String(o).repeat(43);
const OTHER_KEYS = Array.from({ length: 120 }, (_, index) => ({ hash: `other-${index}`, name: `other-${index}`, limit: 0.07 }));
const keyHash = (key: number) => `key-${key}`;
const keyNumber = (ref: unknown) => (typeof ref === 'string' ? Number(ref.slice('key-'.length)) : 0);
const PRIVATE = new RegExp(`sk-replay|(\\d)\\1{42}|qq-quinn|qq-quy|${[...Object.values(SNOWFLAKES), ...Object.values(secret)].join('|')}`);

const pairs = new Map<string, DeviceKeyPair>();
async function pair(place: string): Promise<DeviceKeyPair> {
  let found = pairs.get(place);
  if (!found) pairs.set(place, found = await createDeviceKeyPair());
  return found;
}

async function soon(work: Promise<unknown>, what: string): Promise<void> {
  const late = Promise.withResolvers<never>();
  const timer = setTimeout(() => late.reject(new Error(`${what} neither finished nor stopped`)), 5_000);
  await Promise.race([work, late.promise]).finally(() => clearTimeout(timer));
}

type Outcome = 'works' | 'fails' | 'refused' | 'lost';
type Failure = 'unavailable' | 'kept' | 'unread' | 'cut' | 'garbled';

class Task {
  dead = false;
  at = 'asked';
  answer?: Response;
  failure?: unknown;
  key = 0;
  gate = Promise.withResolvers<Outcome>();
  stopped = Promise.withResolvers<void>();
  until?: () => boolean;
  cleaning?: 'works' | Failure;
  readonly background: Promise<unknown>[] = [];

  stop(at: string): Promise<Outcome> {
    this.at = at;
    this.until = undefined;
    this.gate = Promise.withResolvers<Outcome>();
    this.stopped.resolve();
    return this.gate.promise;
  }
}

class Statement {
  constructor(
    readonly room: IssuanceRoom, readonly task: Task | undefined, readonly sql: string, readonly values: Value[] = [],
  ) {}

  bind(...values: Value[]) { return new Statement(this.room, this.task, this.sql, values); }

  async first(column?: string) {
    const [result] = await this.room.perform(this.task, [this]);
    const row = result.results[0] as Fields | undefined;
    return row ? (column ? row[column] ?? null : row) : null;
  }

  async run() { return (await this.room.perform(this.task, [this]))[0]; }

  async all() { return this.run(); }
}

export class IssuanceRoom {
  private readonly env: TestBrokerEnv;
  private readonly db: DatabaseSync;
  private readonly tasks = new Map<number, Task>();
  private readonly upstream = new Map<number, string>();
  private readonly offers = new Map<number, Fields>();
  private readonly claims = new Set<string>();
  private current?: Task;
  private made = 0;
  private leaked?: string;
  private entered = false;
  readonly transcript: unknown[] = [];

  constructor(private readonly service: IssuanceService, world: IssuanceWorld) {
    this.env = { ...service.env(), DISCORD_USER_REF_SECRET: secret.discord, QQ_AUTH_HMAC_PSK: secret.qq };
    this.db = this.env.__db;
    this.setClock(world.now);
    this.configure(world.cap);
    vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => this.answersOutside(String(input), init, false));
    for (const level of ['info', 'warn', 'error'] as const) {
      vi.spyOn(console, level).mockImplementation((...entries: unknown[]) => this.guards(JSON.stringify(entries)));
    }
  }

  private guards(text: string) {
    if (PRIVATE.test(text)) this.leaked = text;
  }

  private varies<Kind>(kinds: Kind[]): Kind {
    return kinds[this.transcript.length % kinds.length];
  }

  private async seeds(world: IssuanceWorld): Promise<void> {
    for (const [person, account] of world.accounts) {
      if (account.state === 'free') continue;
      const since = new Date(START + account.since * 1000).toISOString();
      if (!isDiscord(person)) {
        this.db.prepare(
          `INSERT INTO qq_managed_entitlements (qq_subject_ref, status, issue_ref, budget_usd, reserved_at, child_key_creation_started_at)
           VALUES (?, 'issuing', 'issue-before-operations', 0.07, ?, ?)`,
        ).run(subjectRef(person), since, account.started ? since : null);
        continue;
      }
      const place = installation(account.place);
      this.db.prepare('INSERT INTO installations (installation_id, device_public_key, app_version) VALUES (?, ?, ?)')
        .run(place, (await pair(account.place)).devicePublicKey, '2.14.0');
      this.db.prepare(
        `INSERT INTO discord_identities (discord_user_ref, entitlement_installation_id, status, created_at, updated_at)
         VALUES (?, ?, 'issuing', ?, ?)`,
      ).run(subjectRef(person), place, since, since);
      this.db.prepare(
        `INSERT INTO openrouter_entitlements (installation_id, status, budget_usd, verified_hardware_hash, verified_hardware_hash_salt_version,
           discord_user_ref, discord_issue_status, discord_issue_reserved_at)
         VALUES (?, 'pending_release', 0.07, ?, 7, ?, 'issuing', ?)`,
      ).run(place, `hardware-${account.place}`, subjectRef(person), since);
    }
  }

  private setClock(now: number) {
    vi.setSystemTime(new Date(START + now * 1000));
  }

  private configure(cap: number) {
    const read = (key: string) => {
      const row = this.db.prepare('SELECT value FROM broker_config WHERE key = ?').get(key) as { value: string };
      return JSON.parse(row.value) as Record<string, Fields>;
    };
    const write = (key: string, value: unknown) =>
      this.db.prepare('UPDATE broker_config SET value = ? WHERE key = ?').run(JSON.stringify(value), key);
    const controls = read('abuse_controls');
    for (const limit of Object.values(controls)) if ('maxRequests' in limit) limit.maxRequests = 1_000_000;
    controls.pendingDiscordOAuthSessions.maxPerIp = 1_000_000;
    controls.newActiveEntitlementsPerDay.maxCount = cap;
    write('abuse_controls', controls);
    write('fingerprint_salt', { current: { version: 7, salt: 'replay-salt' }, previous: null, rotated_at: null });
  }

  async perform(task: Task | undefined, statements: Statement[]): Promise<D1Result[]> {
    if (task?.dead) return new Promise(() => undefined);
    let changed = 0;
    this.db.exec('BEGIN');
    let results: D1Result[];
    try {
      results = statements.map(({ sql, values }) => {
        const before = this.db.prepare('SELECT total_changes() AS changes').get() as { changes: number };
        for (const value of values) if (typeof value === 'string') this.guards(value);
        const rows = this.db.prepare(sql).all(...values);
        const after = this.db.prepare('SELECT total_changes() AS total, changes() AS last').get() as { total: number; last: number };
        const changes = after.total === before.changes ? 0 : after.last;
        changed += changes;
        return { success: true, results: rows, meta: { changes } } as unknown as D1Result;
      });
      this.db.exec('COMMIT');
    } catch (error) {
      this.db.exec('ROLLBACK');
      throw error;
    }
    if (task && task.at !== 'done' && changed > 0 && task.until?.()) await task.stop('database');
    return results;
  }

  private database(task?: Task): D1Database {
    return {
      prepare: (sql: string) => new Statement(this, task, sql),
      batch: (statements: Statement[]) => this.perform(task, statements),
    } as unknown as D1Database;
  }

  private bindings(task?: Task): TestBrokerEnv {
    return {
      ...this.env,
      BROKER_DB: this.database(task),
      US_EGRESS: {
        idFromName: (name: string) => name,
        get: () => ({ fetch: (input: RequestInfo | URL, init?: RequestInit) => this.answersOutside(String(input), init, true) }),
      },
    };
  }

  private async answersOutside(address: string, init: RequestInit | undefined, fromUs: boolean): Promise<Response> {
    const method = init?.method ?? 'GET';
    const task = this.current;
    const url = new URL(address);
    if (url.hostname === 'discord.test') {
      this.guards(String(init?.body));
      this.transcript.push(['alert', url.pathname, JSON.parse(String(init?.body))]);
      return new Response(null, { status: 204 });
    }
    if (address === 'https://discord.com/api/oauth2/token') {
      return Response.json({ access_token: new URLSearchParams(String(init?.body)).get('code'), token_type: 'Bearer' });
    }
    if (address === 'https://discord.com/api/users/@me') {
      const person = String((init?.headers as Record<string, string>).authorization).slice('Bearer '.length);
      return Response.json({ id: SNOWFLAKES[person], verified: true });
    }
    if (!address.startsWith(OPENROUTER) || !task) throw new Error(`Nothing answers ${method} ${address}`);
    const path = address.slice(OPENROUTER.length);
    this.transcript.push(['openrouter', method, path, fromUs, init?.body ? JSON.parse(String(init.body)) : null]);
    if (method === 'POST' && path === '/keys') return this.creates(task, JSON.parse(String(init?.body)).name, fromUs);
    if (method === 'POST') {
      if (!fromUs) throw new Error('The guardrail was not assigned from the US');
      return (await task.stop('guarding')) === 'works'
        ? Response.json({ assigned_count: 1 })
        : Response.json({ error: { message: 'unavailable' } }, { status: 503 });
    }
    return this.cleans(task, method, path);
  }

  private async creates(task: Task, name: string, fromUs: boolean): Promise<Response> {
    if (!fromUs) throw new Error('The key was not created from the US');
    const outcome = await task.stop('sending');
    if (outcome === 'refused') return Response.json({ error: { code: 400, message: 'refused' } }, { status: 400 });
    if (outcome === 'lost') {
      const status = this.varies([0, 201, 408, 429, 503]);
      if (status === 0) throw new TypeError('connection lost');
      return new Response('unreadable', { status });
    }
    const key = task.key || this.makes(name);
    task.key = key;
    return Response.json({ key: `sk-replay-${key}`, data: { hash: keyHash(key), name, limit: 0.07 } }, { status: 201 });
  }

  private makes(name: string): number {
    this.made += 1;
    this.upstream.set(this.made, name);
    return this.made;
  }

  private async cleans(task: Task, method: string, path: string): Promise<Response> {
    const lists = path.startsWith('/keys?');
    const claims = this.db.prepare(
      'SELECT cleanup_token AS token, managed_credential_ref AS ref FROM managed_operation_attempts WHERE cleanup_token IS NOT NULL',
    ).all() as { token: string; ref: string | null }[];
    const unseen = claims.filter(({ token }) => !this.claims.has(token));
    if (unseen.length > 0) {
      for (const { token } of unseen) this.claims.add(token);
      const { ref } = unseen[0];
      const failures: Failure[] = ref === null ? ['cut', 'garbled'] : this.upstream.has(keyNumber(ref)) ? ['kept', 'unread'] : [];
      task.cleaning = (await task.stop('cleaning')) === 'works' ? 'works' : this.varies(['unavailable', ...failures]);
    }
    const unavailable = () => Response.json({ error: { message: 'unavailable' } }, { status: 503 });
    if (!task.cleaning || task.cleaning === 'unavailable') return unavailable();
    if (lists) {
      if (task.cleaning === 'garbled') return Response.json({ data: {} });
      const offset = Number(new URLSearchParams(path.slice('/keys?'.length)).get('offset'));
      if (task.cleaning === 'cut' && offset > 0) return unavailable();
      const keys = [...OTHER_KEYS, ...[...this.upstream].map(([key, name]) => ({ hash: keyHash(key), name, limit: 0.07 }))];
      return Response.json({ data: keys.slice(offset, offset + 100) });
    }
    const key = keyNumber(path.slice('/keys/'.length));
    if (!this.upstream.has(key)) return Response.json({ error: { message: 'not found' } }, { status: 404 });
    if (method === 'PATCH') return Response.json({ data: { hash: keyHash(key), disabled: true } });
    if (method === 'DELETE') {
      if (task.cleaning === 'works') this.upstream.delete(key);
      return Response.json({ deleted: true });
    }
    return task.cleaning === 'unread' ? unavailable() : Response.json({ data: { hash: keyHash(key) } });
  }

  private context(task?: Task) {
    return {
      waitUntil: (promise: Promise<unknown>) => { task?.background.push(promise.catch(() => undefined)); },
      passThroughOnException: () => undefined,
      props: {},
    } as never;
  }

  private post(path: string, body: object, task?: Task): Promise<Response> {
    const request = new Request(`https://broker.test${path}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'cf-connecting-ip': '203.0.113.9' },
      body: JSON.stringify(body),
    });
    return Promise.resolve(this.service.worker.fetch(request, this.bindings(task) as never, this.context(task)));
  }

  private async issueRequest(o: number, person: string, place: string): Promise<[string, object]> {
    const now = new Date().toISOString();
    const binding = {
      delivery_ack_supported: true, installation_id: installation(place), operation_id: operation(o), resume_token: resumeToken(o),
    };
    if (!isDiscord(person)) {
      return ['/v1/auth/qq/assert', {
        qq_identity: `qq-${person}`, credential: hmac(secret.qq, `qq-${person}`).digest('hex'), asserted_at: now, ...binding,
      }];
    }
    const { devicePublicKey, privateKey } = await pair(place);
    const started = await (await this.post('/v1/auth/discord/start', {
      installation_id: installation(place), device_public_key: devicePublicKey, redirect_uri: REDIRECT, app_version: '3.0.0',
    })).json() as { authorization_url?: string; issue_nonce: string };
    if (!started.authorization_url) throw new Error(`Discord sign-in did not start: ${JSON.stringify(started)}`);
    const signed = await signCanonicalDiscordIssueRequest(privateKey, {
      installation_id: installation(place), device_public_key: devicePublicKey,
      state: new URL(started.authorization_url).searchParams.get('state')!, code: person, redirect_uri: REDIRECT,
      hardware_hash: `hardware-${place}`, hardware_hash_salt_version: 7, app_version: '3.0.0', reason: 'llm_start',
      budget_usd: 0.07, model: 'google/gemma-4-26b-a4b-it', issue_nonce: started.issue_nonce, signed_at: now,
    });
    return ['/v1/providers/openrouter/discord/issue', { ...signed, ...binding }];
  }

  private operationRequest(o: number, place: string) {
    return { operation_id: operation(o), resume_token: resumeToken(o), installation_id: installation(place) };
  }

  private async goes(r: number, task: Task, world: IssuanceWorld, act: () => void): Promise<void> {
    const expected = world.runs.get(r);
    if (expected) task.until = this.reaches(expected, world);
    task.stopped = Promise.withResolvers<void>();
    this.current = task;
    act();
    await soon(task.stopped.promise, 'The request');
    this.current = undefined;
    if (task.at === 'done') {
      await soon(Promise.all(task.background), 'Background work');
      if (task.failure) throw task.failure;
      if (expected) throw new Error(`The model waits at ${expected.step}, the code answered ${await this.describe(task.answer)}`);
      return;
    }
    if (!expected) throw new Error(`The model answered ${JSON.stringify(world.said)}, the code waits at ${task.at}`);
    const outside = ['sending', 'guarding', 'cleaning'].includes(expected.step);
    if (outside ? task.at !== expected.step : task.at !== 'database') {
      throw new Error(`The model waits at ${expected.step}, the code waits at ${task.at}`);
    }
  }

  private reaches(run: { op: number; step: string; attempt: number; key: number }, world: IssuanceWorld): (() => boolean) | undefined {
    const op = world.ops.get(run.op);
    if (!op) return undefined;
    switch (run.step) {
      case 'started':
        return () => {
          const seen = this.readOp(run.op, op);
          return seen.state === 'CREATING' && seen.attempt === run.attempt;
        };
      case 'reserved':
        return () => {
          const account = this.service.account(this.db, op.person);
          return account.state === 'reserved' && account.ref === null && (account.place === installation(op.place) || !isDiscord(op.person));
        };
      case 'delivering':
        return () => this.service.account(this.db, op.person).ref === keyHash(run.key)
          && this.service.account(this.db, op.person).state === 'delivering';
      case 'settling':
        return () => this.readOp(run.op, op).offered === run.key;
      default:
        return undefined;
    }
  }

  private async opens(r: number, world: IssuanceWorld, call: (task: Task) => Promise<Response | void>): Promise<void> {
    const task = new Task();
    this.tasks.set(r, task);
    await this.goes(r, task, world, () => {
      void call(task).then(
        (answer) => { task.answer = answer ?? undefined; },
        (error: unknown) => { task.failure = error; },
      ).finally(() => {
        task.at = 'done';
        task.stopped.resolve();
      });
    });
    await this.hears(r, task, world);
  }

  private async continues(r: number, world: IssuanceWorld, outcome: Outcome): Promise<void> {
    const task = this.tasks.get(r)!;
    await this.goes(r, task, world, () => task.gate.resolve(outcome));
    await this.hears(r, task, world);
  }

  private async describe(answer: Response | undefined): Promise<string> {
    return answer ? `${answer.status} ${await answer.clone().text()}` : 'nothing';
  }

  private async hears(r: number, task: Task, world: IssuanceWorld): Promise<void> {
    if (task.at !== 'done') return;
    this.tasks.delete(r);
    if (task.answer) await this.compares(task.answer, world, task.key);
  }

  private async compares(answer: Response, world: IssuanceWorld, key = 0): Promise<void> {
    const body = await answer.clone().json() as Fields;
    this.transcript.push(['answer', answer.status, Object.fromEntries(answer.headers), body]);
    const said = this.reads(answer.status, body, world);
    if (said.how === 'key') {
      this.offers.set(key, body);
      const stored = this.db.prepare('SELECT * FROM managed_key_deliveries WHERE delivery_id = ?').get(String(body.delivery_id));
      if (JSON.stringify(stored).includes(String(body.delivery_ack_token))) throw new Error('The delivery token is stored');
    }
    if (JSON.stringify(said) !== JSON.stringify({ how: world.said.how, what: world.said.what })) {
      throw new Error(`The model answers ${JSON.stringify(world.said)}, the code ${answer.status} ${JSON.stringify(body)}`);
    }
  }

  private reads(status: number, body: Fields, world: IssuanceWorld): { how: string; what: string } {
    if (typeof body.openrouter_api_key === 'string') return { how: 'key', what: '' };
    if (typeof body.state === 'string') {
      const own = this.askedOp === undefined || body.operation_id === operation(this.askedOp);
      return { how: !own ? 'other' : status === 410 ? 'expired' : 'state', what: body.state };
    }
    if (body.ok === true) return { how: 'acknowledged', what: world.said.what === '' ? '' : String(body.status) };
    const { message, subcode, code } = body.error as Fields;
    const binding = /^managed operation binding (\w+)$/.exec(String(message));
    return { how: 'refused', what: binding ? binding[1] : String(subcode ?? code) };
  }

  private askedOp?: number;

  private async asks(o: number, person: string, place: string, world: IssuanceWorld): Promise<void> {
    this.askedOp = o;
    const [path, body] = await this.issueRequest(o, person, place);
    await this.opens(world.asked, world, (task) => this.post(path, body, task));
  }

  private async resumes(o: number, world: IssuanceWorld): Promise<void> {
    this.askedOp = o;
    const body = this.operationRequest(o, world.ops.get(o)!.place);
    await this.opens(world.asked, world, (task) => this.post('/v1/providers/openrouter/managed-operation/resume', body, task));
  }

  async follow({ action, picks, state: world }: TraceStep<IssuanceWorld>, before: IssuanceWorld): Promise<void> {
    if (!this.entered) await this.seeds(before);
    this.entered = true;
    const r = picks.r as number;
    const run = before.runs.get(r);
    this.askedOp = run?.kind === 'issue' || run?.kind === 'resume' ? run.op : undefined;
    this.transcript.push([action, picks]);
    switch (action) {
      case 'keyIsAsked':
      case 'asksFor':
        await this.asks(picks.o as number, picks.person as string, picks.place as string, world);
        break;
      case 'resumeIsAsked':
        await this.resumes(picks.o as number, world);
        break;
      case 'appReturns':
        this.setClock(world.now);
        if (before.ops.size > 0) await this.resumes(1, world);
        else await this.asks(1, world.ops.get(1)!.person, world.ops.get(1)!.place, world);
        break;
      case 'statusIsAsked': {
        const o = picks.o as number;
        this.askedOp = o;
        const body = this.operationRequest(o, before.ops.get(o)!.place);
        await this.compares(await this.post('/v1/providers/openrouter/managed-operation/status', body), world);
        break;
      }
      case 'runGoesOn':
        await this.continues(r, world, 'works');
        break;
      case 'keyIsMade':
        await this.continues(r, world, 'works');
        break;
      case 'keyShows':
        this.tasks.get(r)!.key = this.makes(this.keyName(run!.op, run!.attempt));
        break;
      case 'keyIsRejected':
        await this.continues(r, world, 'refused');
        break;
      case 'keyReplyIsLost':
        if (picks.arrives === 'now') this.makes(this.keyName(run!.op, run!.attempt));
        await this.continues(r, world, 'lost');
        break;
      case 'lateKeyIsMade': {
        const { op, attempt } = picks.request as { op: number; attempt: number };
        this.makes(this.keyName(op, attempt));
        break;
      }
      case 'guardrailAnswers':
      case 'guardrailSays':
        if (picks.works !== true) await this.continues(r, world, 'fails');
        break;
      case 'cleanupAnswers':
      case 'cleanupSays':
        await this.continues(r, world, picks.works === true ? 'works' : 'fails');
        break;
      case 'runDies':
        this.tasks.get(r)!.dead = true;
        this.tasks.delete(r);
        if (picks.reached === true && run!.step === 'sending') this.makes(this.keyName(run!.op, run!.attempt));
        else if (picks.reached === true) this.upstream.delete(run!.key);
        break;
      case 'keyIsAcknowledged':
        await this.acknowledges(picks.key as number, picks.halfway === true, world, before);
        break;
      case 'asksAtNight': {
        this.setClock(world.now);
        const { person, place } = world.ops.get(world.ops.size)!;
        await this.asks(world.ops.size, person, place, world);
        break;
      }
      case 'dayTurns':
      case 'timePasses':
      case 'passes':
        this.setClock(world.now);
        break;
      case 'cronRuns':
      case 'dayEnds':
        this.setClock(world.now);
        await this.opens(world.asked, world, async (task) => {
          await this.service.worker.scheduled({ scheduledTime: Date.now(), cron: '* * * * *' }, this.bindings(task) as never, this.context(task));
        });
        break;
      default:
        throw new Error(`The driver does not know ${action}`);
    }
    this.matches(world);
  }

  private keyName(o: number, attempt: number): string {
    const row = this.db.prepare('SELECT provider_key_name AS name FROM managed_operation_attempts WHERE operation_id = ? AND attempt_index = ?')
      .get(operation(o), attempt) as { name: string };
    return row.name;
  }

  private async acknowledges(key: number, halfway: boolean, world: IssuanceWorld, before: IssuanceWorld): Promise<void> {
    const offer = this.offers.get(key)!;
    const body = {
      delivery_id: offer.delivery_id, managed_credential_ref: offer.managed_credential_ref, delivery_ack_token: offer.delivery_ack_token,
    };
    const path = '/v1/providers/openrouter/managed-key-delivery/ack';
    const events = this.db.prepare('SELECT COUNT(*) AS n FROM broker_issue_success_events WHERE managed_credential_ref = ?');
    const recorded = () => Number(events.get(String(offer.managed_credential_ref))!.n);
    const expected = recorded() + (world.acknowledged.size - before.acknowledged.size);
    await this.sends(path, body, halfway, offer, world);
    if (recorded() !== expected) throw new Error(`The key has ${recorded()} success events, not ${expected}`);
  }

  private async sends(path: string, body: object, halfway: boolean, offer: Fields, world: IssuanceWorld): Promise<void> {
    if (!halfway) return this.compares(await this.post(path, body), world);
    const task = new Task();
    const acknowledged = this.db.prepare(`SELECT 1 FROM managed_key_deliveries WHERE delivery_id = ? AND status = 'acknowledged'`);
    task.until = () => acknowledged.get(String(offer.delivery_id)) !== undefined;
    void this.post(path, body, task);
    await soon(task.stopped.promise, 'The acknowledgement');
    task.dead = true;
  }

  private readOp(o: number, expected: Pick<IssuanceOp, 'person' | 'place'>): IssuanceOp {
    const id = operation(o);
    const row = this.db.prepare('SELECT * FROM managed_operations WHERE operation_id = ?').get(id) as Fields | undefined;
    const attempt = this.db.prepare('SELECT * FROM managed_operation_attempts WHERE operation_id = ? AND attempt_index = ?')
      .get(id, Number(row?.current_attempt_index ?? 0)) as Fields | undefined;
    const delivery = this.db.prepare('SELECT * FROM managed_key_deliveries WHERE operation_id = ? ORDER BY attempt_index DESC LIMIT 1')
      .get(id) as Fields | undefined;
    const clean = attempt?.outcome === 'cleaned';
    const owned = row?.subject_ref === subjectRef(expected.person) && row?.installation_id === installation(expected.place);
    return {
      person: owned ? expected.person : String(row?.subject_ref),
      place: owned ? expected.place : String(row?.installation_id),
      state: String(row?.state),
      why: row?.state === 'FAILED' ? String(row.failure_reason) : '',
      known: row?.hardware_hash !== null,
      attempt: Number(row?.attempt_count),
      key: clean ? 0 : keyNumber(attempt?.managed_credential_ref),
      sent: attempt?.create_in_flight === 1,
      clean,
      cleaner: attempt?.cleanup_token ? 1 : 0,
      offer: String(delivery?.status ?? 'none'),
      offered: keyNumber(delivery?.managed_credential_ref),
    };
  }

  private matches(world: IssuanceWorld): void {
    if (this.leaked) throw new Error(`Private text was stored or logged: ${this.leaked}`);
    const model = {
      ops: [...world.ops].map(([o, op]) => [o, {
        person: op.person, place: op.place, state: op.state, why: op.state === 'FAILED' ? op.why : '', known: op.known,
        attempt: op.attempt, key: op.clean ? 0 : op.key, sent: op.sent, clean: op.clean, cleaner: op.cleaner > 0 ? 1 : 0,
        offer: op.offer, offered: op.offered,
      }]),
      accounts: [...world.accounts].map(([person, account]) => [person, account.state, account.key]),
      keys: [...world.keys].sort((a, b) => a - b),
    };
    const code = {
      ops: [...world.ops].map(([o, op]) => [o, this.readOp(o, op)]),
      accounts: [...world.accounts.keys()].map((person) => {
        const account = this.service.account(this.db, person);
        return [person, account.state, keyNumber(account.ref)];
      }),
      keys: [...this.upstream.keys()].sort((a, b) => a - b),
    };
    if (JSON.stringify(model) !== JSON.stringify(code)) {
      throw new Error(`The model and the code differ\nmodel ${JSON.stringify(model, null, 1)}\ncode ${JSON.stringify(code, null, 1)}`);
    }
  }
}

export function splitAccount(db: DatabaseSync, person: string): { state: string; place: string; ref: string | null } {
  const free = { state: 'free', place: '', ref: null };
  const ref = subjectRef(person);
  if (!isDiscord(person)) {
    const row = db.prepare('SELECT status, managed_credential_ref FROM qq_managed_entitlements WHERE qq_subject_ref = ?').get(ref) as Fields | undefined;
    if (!row) return free;
    const states: Record<string, string> = {
      issuing: 'reserved', delivery_pending: 'delivering', active: 'active', cleanup_required: 'stuck',
    };
    return { state: states[String(row.status)], place: '', ref: row.managed_credential_ref as string | null };
  }
  const identity = db.prepare('SELECT status, entitlement_installation_id AS place FROM discord_identities WHERE discord_user_ref = ?').get(ref) as Fields | undefined;
  const row = db.prepare('SELECT * FROM openrouter_entitlements WHERE discord_user_ref = ?').get(ref) as Fields | undefined;
  if (!identity && !row) return free;
  if (!identity || !row || identity.place !== row.installation_id) return { state: `split ${JSON.stringify({ identity, row })}`, place: '', ref: null };
  const states: Record<string, string> = {
    issuing: 'reserved', delivery_pending: 'delivering', active: 'active', cleanup_required: 'stuck',
  };
  return {
    state: states[String(row.discord_issue_status)], place: String(row.installation_id), ref: row.managed_credential_ref as string | null,
  };
}
