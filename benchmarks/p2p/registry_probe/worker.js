import { DurableObject } from "cloudflare:workers";

const HEX64 = /^[0-9a-f]{64}$/;
const TTL_MS = 60_000;

export class Room extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    ctx.storage.sql.exec(
      "CREATE TABLE IF NOT EXISTS member (key TEXT PRIMARY KEY, relays TEXT NOT NULL, expires INTEGER NOT NULL)"
    );
  }

  register(key, relays) {
    const now = Date.now();
    const sql = this.ctx.storage.sql;
    sql.exec("DELETE FROM member WHERE expires < ?", now);
    sql.exec("INSERT OR REPLACE INTO member VALUES (?, ?, ?)", key, JSON.stringify(relays), now + TTL_MS);
    return sql
      .exec("SELECT key, relays FROM member WHERE key != ?", key)
      .toArray()
      .map((row) => ({ key: row.key, relays: JSON.parse(row.relays) }));
  }

  leave(key) {
    this.ctx.storage.sql.exec("DELETE FROM member WHERE key = ?", key);
  }
}

function relaysFrom(value) {
  if (!Array.isArray(value)) return [];
  return value
    .slice(0, 3)
    .filter((r) => r && typeof r.host === "string" && r.host.length <= 64 && Number.isInteger(r.port))
    .map((r) => ({ host: r.host, port: r.port }));
}

export default {
  async fetch(request, env) {
    const parts = new URL(request.url).pathname.split("/").filter(Boolean);
    if (request.method !== "POST" || parts.length !== 2 || parts[0] !== env.PROBE_PATH) {
      return new Response("not found", { status: 404 });
    }
    const body = await request.json().catch(() => null);
    if (!body || !HEX64.test(body.room) || !HEX64.test(body.key)) {
      return new Response("bad request", { status: 400 });
    }
    const room = env.ROOM.get(env.ROOM.idFromName(body.room));
    if (parts[1] === "register") {
      return Response.json({ peers: await room.register(body.key, relaysFrom(body.relays)), colo: request.cf?.colo ?? null });
    }
    if (parts[1] === "leave") {
      await room.leave(body.key);
      return Response.json({ ok: true });
    }
    return new Response("not found", { status: 404 });
  },
};
