import type { DatabaseSync } from 'node:sqlite';
import { vi } from 'vitest';

import { app } from '../../src/app';
import type { BrokerBindings } from '../../src/contract';
import { handleScheduled } from '../../src/scheduled';
import { UsEgress } from '../../src/us-egress-object';
import { createTestBrokerEnv, type TestBrokerEnv } from './sqlite-d1';

const OPENROUTER = 'https://openrouter.ai/api/v1';
const MINUTE_MS = 60_000;

export interface ProviderKey {
  hash: string;
  name: string;
  secret?: string;
  disabled?: boolean;
  usage: number;
  byok_usage: number;
  last_used_at: string | null;
}

export class OpenRouterWorld {
  readonly env: TestBrokerEnv;
  readonly keys = new Map<string, ProviderKey>();
  readonly requests: string[] = [];
  readonly webhooks: string[] = [];
  readonly objects: string[] = [];
  created = 0;
  createMs = 500;
  answer?: (method: string, path: string) => Response | undefined;
  answerCreate?: (count: number, create: () => void) => Response | undefined;
  private readonly background: Promise<unknown>[] = [];

  constructor(startedAt: string) {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date(startedAt));
    vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) => this.fetch(new Request(input, init)));
    this.env = createTestBrokerEnv();
    this.env.US_EGRESS = {
      idFromName: (name: string) => name,
      get: (name: string) => {
        this.objects.push(name);
        const object = new UsEgress({} as DurableObjectState, this.env as unknown as BrokerBindings);
        return { fetch: (input: RequestInfo | URL, init?: RequestInit) => object.fetch(new Request(input, init)) };
      },
    };
  }

  get db(): DatabaseSync {
    return this.env.__db;
  }

  async post(path: string, body: unknown, ip = '198.51.100.7', headers: Record<string, string> = {}): Promise<Response> {
    return this.public(`https://puripuly-broker.salee.sarl${path}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', ...headers },
      body: JSON.stringify(body),
    }, ip);
  }

  async public(url: string, init: RequestInit, ip = '198.51.100.7'): Promise<Response> {
    if (url.startsWith(OPENROUTER)) return this.fetch(new Request(url, init));
    const request = new Request(url, init);
    request.headers.set('cf-connecting-ip', ip);
    const response = await app.fetch(request, this.env as unknown as BrokerBindings, {
      waitUntil: (promise: Promise<unknown>) => { this.background.push(promise); },
      passThroughOnException() {},
      props: {},
    } as never);
    await Promise.all(this.background.splice(0));
    return response;
  }

  async sleep(ms: number): Promise<void> {
    const end = Date.now() + ms;
    while (Math.floor(end / MINUTE_MS) > Math.floor(Date.now() / MINUTE_MS)) {
      vi.setSystemTime((Math.floor(Date.now() / MINUTE_MS) + 1) * MINUTE_MS);
      await this.cron();
    }
    if (Date.now() < end) vi.setSystemTime(end);
  }

  async cron(): Promise<void> {
    await handleScheduled({ scheduledTime: Date.now() }, this.env, {});
  }

  addKey(key: Pick<ProviderKey, 'hash' | 'name'> & Partial<ProviderKey>): void {
    this.keys.set(key.hash, { usage: 0, byok_usage: 0, last_used_at: null, ...key });
  }

  private async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);
    if (url.hostname === 'discord.test') {
      this.webhooks.push(url.pathname);
      return new Response(null, { status: 204 });
    }
    if (!request.url.startsWith(OPENROUTER)) throw new Error(`Nothing answers ${request.method} ${request.url}`);
    const path = request.url.slice(OPENROUTER.length);
    this.requests.push(`${request.method} ${path}`);
    const override = this.answer?.(request.method, path);
    if (override) return override;
    const bearer = request.headers.get('authorization')?.slice('Bearer '.length);
    if (path === '/key' || path === '/chat/completions') {
      const own = [...this.keys.values()].find((key) => key.secret === bearer);
      if (!own || own.disabled) return Response.json({ error: { message: 'User not found.' } }, { status: 401 });
      if (path === '/key') return Response.json({ data: { usage: own.usage } });
      own.usage += 0.000001;
      own.last_used_at = new Date().toISOString();
      return Response.json({ choices: [{ message: { content: 'OK' } }] });
    }
    if (path === '/keys' && request.method === 'POST') {
      const { name } = await request.json() as { name: string };
      this.created += 1;
      vi.setSystemTime(Date.now() + this.createMs);
      const key = { hash: `made-${this.created}`, name, secret: `sk-or-v1-made-${this.created}` };
      const create = () => this.addKey(key);
      const answer = this.answerCreate?.(this.created, create);
      if (answer) return answer;
      create();
      return Response.json({ key: key.secret, data: { hash: key.hash, name } }, { status: 201 });
    }
    if (path.endsWith('/assignments/keys')) return Response.json({ assigned_count: 1 });
    if (path.startsWith('/keys?')) {
      const offset = Number(url.searchParams.get('offset'));
      return Response.json({ data: [...this.keys.values()].slice(offset, offset + 100).map(publicKey) });
    }
    const key = this.keys.get(path.slice('/keys/'.length));
    if (!key) return Response.json({ error: { message: 'not found' } }, { status: 404 });
    if (request.method === 'DELETE') {
      this.keys.delete(key.hash);
      return Response.json({ deleted: true });
    }
    if (request.method === 'PATCH') key.disabled = (await request.json() as { disabled: boolean }).disabled;
    return Response.json({ data: publicKey(key) });
  }
}

function publicKey({ secret: _secret, ...key }: ProviderKey) {
  return key;
}

export function dumpTables(db: DatabaseSync, except: readonly string[]): Record<string, unknown[]> {
  const tables = db.prepare(
    `SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name`,
  ).all() as { name: string }[];
  return Object.fromEntries(tables
    .filter(({ name }) => !except.includes(name))
    .map(({ name }) => [name, db.prepare(`SELECT * FROM ${name}`).all().map((row) => ({ ...row }))]));
}
