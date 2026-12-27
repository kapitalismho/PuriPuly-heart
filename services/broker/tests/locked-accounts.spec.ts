import { createHmac } from 'node:crypto';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { sha256Base64Url } from '../src/crypto';
import { createDeviceKeyPair, signCanonicalDiscordIssueRequest } from './test-support/installation-proof';
import { buildManagedOperationId, buildManagedOperationResumeToken } from './test-support/managed-operation';
import { dumpTables, OpenRouterWorld } from './test-support/openrouter-world';

const NOW = '2026-12-28T06:00:20.000Z';
const RESERVED = '2026-09-10T05:00:00.000Z';
const REDIRECT = 'http://127.0.0.1:62187/discord/callback';
const PRIVATE_TABLES = ['locked_account_runs', 'locked_accounts'];
const DISCORD_IDS = { tracked: '175928847299117001', untracked: '175928847299117002' } as const;
type Person = keyof typeof DISCORD_IDS;

const subject = (world: OpenRouterWorld, person: Person) =>
  `ph-discord-user-v1_${createHmac('sha256', world.env.DISCORD_USER_REF_SECRET)
    .update(`puripuly-heart:discord-user:v1\n${DISCORD_IDS[person]}`).digest('base64url')}`;
const keyName = (person: Person) => person === 'tracked'
  ? 'puripuly-heart:mop:discord:tracked:a1'
  : 'puripuly-heart:untracked-installation:untracked-session';

function lock(world: OpenRouterWorld, person: Person) {
  const subjectRef = subject(world, person);
  const installationId = `${person}-installation`;
  world.db.prepare(
    `INSERT INTO installations (installation_id, device_public_key, hardware_hash, hardware_hash_salt_version, app_version, created_at, last_seen_at)
     VALUES (?, ?, ?, 7, '2.14.0', ?, ?)`,
  ).run(installationId, `${person}-device`, `${person}-hardware`, RESERVED, RESERVED);
  world.db.prepare(
    `INSERT INTO managed_entitlements (source, subject_ref, installation_id, status, budget_usd, reserved_at, quarantined_at, created_at, updated_at)
     VALUES ('discord', ?, ?, ?, 0.07, ?, ?, ?, ?)`,
  ).run(subjectRef, installationId, person === 'tracked' ? 'issuing' : 'cleanup_required', RESERVED,
    person === 'tracked' ? null : RESERVED, RESERVED, RESERVED);
  if (person === 'untracked') {
    world.db.prepare(
      `INSERT INTO discord_oauth_sessions (state_hash, installation_id, device_public_key, redirect_uri, issue_nonce_hash, fingerprint_salt_version, discord_user_ref, status, created_at, expires_at)
       VALUES ('untracked-session', ?, 'untracked-device', ?, 'nonce', 7, ?, 'failed', ?, ?)`,
    ).run(installationId, REDIRECT, subjectRef, RESERVED, RESERVED);
    return;
  }
  world.db.prepare(
    `INSERT INTO managed_operations (operation_id, issue_source, subject_ref, installation_id, device_public_key, state, attempt_count,
       current_attempt_index, resume_token_hash, auth_expires_at, failure_reason, client_action, created_at, updated_at)
     VALUES ('ph-mop-v1_tracked', 'discord', ?, ?, 'tracked-device', 'FAILED', 1, 1, 'ph-mop-resume-v1_' || printf('%064d', 0),
       ?, 'authorization_expired', 'action_required', ?, ?)`,
  ).run(subjectRef, installationId, RESERVED, RESERVED, RESERVED);
  world.db.prepare(
    `INSERT INTO managed_operation_attempts (operation_id, attempt_index, provider_key_name, outcome, created_at, updated_at, create_in_flight, legacy_cleanup_state)
     VALUES ('ph-mop-v1_tracked', 1, ?, 'unknown', ?, ?, 1, 'resolved')`,
  ).run(keyName('tracked'), RESERVED, RESERVED);
}

function addControl(world: OpenRouterWorld, hash: string, at: string) {
  world.db.prepare(
    `INSERT INTO managed_entitlements (source, subject_ref, issue_ref, status, managed_credential_ref, budget_usd,
       reserved_at, issued_at, delivered_at, expires_at, created_at, updated_at)
     VALUES ('qq', 'ph-qq-subject-v1_' || ?, ?, 'active', ?, 0.07, ?, ?, ?, '2027-01-10T05:00:00.000Z', ?, ?)`,
  ).run(hash, hash, hash, at, at, at, at, at);
}

function setUp(people: Person[] = ['tracked', 'untracked']) {
  const world = new OpenRouterWorld(NOW);
  for (let index = 0; index < 130; index += 1) world.addKey({ hash: `other-${index}`, name: `other-${index}` });
  for (const [hash, at] of [['before-key', '2026-08-20T05:00:00.000Z'], ['after-key', '2026-10-05T05:00:00.000Z']]) {
    addControl(world, hash, at);
    world.addKey({ hash, name: hash, usage: 0.02 });
  }
  for (const person of people) lock(world, person);
  return world;
}

async function run(world: OpenRouterWorld, kind: 'inspect' | 'release', digest: string | null = null) {
  world.db.prepare('INSERT INTO locked_account_runs (kind, digest, requested_at) VALUES (?, ?, ?)')
    .run(kind, digest, new Date().toISOString());
  await world.sleep(60_000);
  const finished = world.db.prepare('SELECT * FROM locked_account_runs ORDER BY run_id DESC LIMIT 1').get()!;
  return { digest: String(finished.digest), result: JSON.parse(String(finished.result)) as Record<string, unknown> };
}

const verdicts = (world: OpenRouterWorld) => Object.fromEntries(world.db.prepare(
  'SELECT installation_id, verdict, reason, outcome FROM locked_accounts',
).all().map((row) => [String(row.installation_id).split('-')[0], [row.verdict, row.reason, row.outcome]]));

async function signIn(world: OpenRouterWorld, person: Person): Promise<unknown> {
  world.env.DISCORD_FETCH = async (input: RequestInfo | URL) => Response.json(String(input).endsWith('/token')
    ? { access_token: 'token', token_type: 'Bearer' }
    : { id: DISCORD_IDS[person], verified: true });
  const device = await createDeviceKeyPair();
  const installationId = crypto.randomUUID();
  const started = await (await world.post('/v1/auth/discord/start', {
    installation_id: installationId, device_public_key: device.devicePublicKey, redirect_uri: REDIRECT, app_version: '3.0.0',
  })).json() as { authorization_url: string; issue_nonce: string };
  const signed = await signCanonicalDiscordIssueRequest(device.privateKey, {
    installation_id: installationId, device_public_key: device.devicePublicKey,
    state: new URL(started.authorization_url).searchParams.get('state')!, code: 'code', redirect_uri: REDIRECT,
    hardware_hash: await sha256Base64Url(installationId), hardware_hash_salt_version: 7, app_version: '3.0.0',
    reason: 'llm_start', budget_usd: 0.07, model: 'google/gemma-4-26b-a4b-it', issue_nonce: started.issue_nonce,
    signed_at: new Date().toISOString(),
  });
  const issued = await (await world.post('/v1/providers/openrouter/discord/issue', {
    ...signed, delivery_ack_supported: true,
    operation_id: buildManagedOperationId(), resume_token: buildManagedOperationResumeToken(),
  })).json() as Record<string, unknown>;
  if (typeof issued.openrouter_api_key !== 'string') return issued.error;
  return (await world.post('/v1/providers/openrouter/managed-key-delivery/ack', {
    delivery_id: issued.delivery_id, managed_credential_ref: issued.managed_credential_ref,
    delivery_ack_token: issued.delivery_ack_token,
  })).json();
}

describe('locked Discord accounts', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it.each([
    ['no key exists', false, 'no_key'],
    ['only an unused key exists', true, 'unused'],
  ])('lets each locked account sign in again when %s', async (_case, withKey, verdict) => {
    const world = setUp();
    await world.cron();
    if (withKey) {
      for (const person of ['tracked', 'untracked'] as const) world.addKey({ hash: `${person}-key`, name: keyName(person) });
      world.db.exec(`UPDATE managed_operation_attempts SET legacy_cleanup_checked_at = '${new Date().toISOString()}'`);
    }
    expect(await signIn(world, 'untracked')).toMatchObject({ code: expect.any(String) });
    await world.cron();
    const before = dumpTables(world.db, PRIVATE_TABLES);
    const upstream = [...world.keys.keys()];

    const { digest, result } = await run(world, 'inspect');

    expect(result).toMatchObject({ accounts: 2, tracked: 1, [verdict]: 2 });
    expect(JSON.stringify(result)).not.toMatch(/ph-|installation|key-/u);
    expect(verdicts(world)).toEqual({ tracked: [verdict, null, null], untracked: [verdict, null, null] });
    expect(dumpTables(world.db, PRIVATE_TABLES)).toEqual(before);
    expect([...world.keys.keys()]).toEqual(upstream);

    expect((await run(world, 'release', 'another-digest')).result).toEqual({ refused: 'digest_mismatch' });
    expect(dumpTables(world.db, PRIVATE_TABLES)).toEqual(before);

    expect((await run(world, 'release', digest)).result).toEqual({ released: 2, left_locked: 0 });
    expect(world.keys.has('tracked-key') || world.keys.has('untracked-key')).toBe(false);
    for (const person of ['tracked', 'untracked'] as const) {
      expect(await signIn(world, person)).toEqual({ ok: true, status: 'acknowledged' });
    }
  });

  it('leaves an account with a used key and its key alone', async () => {
    const world = setUp(['untracked']);
    world.addKey({ hash: 'untracked-key', name: keyName('untracked'), last_used_at: RESERVED });
    world.keys.delete('before-key');
    const before = dumpTables(world.db, ['broker_daily_summary_deliveries', ...PRIVATE_TABLES]);

    const { digest } = await run(world, 'inspect');
    expect(verdicts(world)).toEqual({ untracked: ['used', null, null] });
    expect((await run(world, 'release', digest)).result).toEqual({ left_locked: 1 });
    expect(world.keys.get('untracked-key')?.disabled).toBeUndefined();
    expect(dumpTables(world.db, ['broker_daily_summary_deliveries', ...PRIVATE_TABLES])).toEqual(before);
  });

  it('accepts deleted keys among the nearest delivered ones, reads each once and ignores farther ones', async () => {
    const world = setUp();
    for (const [side, near, far] of [['before', '2026-09-0', '2026-07-01'], ['after', '2026-09-2', '2026-11-01']]) {
      for (const day of [1, 2, 3]) {
        addControl(world, `${side}-${day}`, `${near}${day}T05:00:00.000Z`);
        world.addKey({ hash: `${side}-${day}`, name: `${side}-${day}` });
      }
      addControl(world, `${side}-deleted`, `${near}4T05:00:00.000Z`);
      addControl(world, `${side}-far`, `${far}T05:00:00.000Z`);
    }
    world.answer = (_method, path) => path.endsWith('-far') ? Response.json({ error: {} }, { status: 500 }) : undefined;

    await run(world, 'inspect');

    expect(verdicts(world)).toEqual({ tracked: ['no_key', null, null], untracked: ['no_key', null, null] });
    expect(world.requests.filter((request) => /^GET \/keys\/(before|after)-/u.test(request)))
      .toEqual(['GET /keys/before-deleted', 'GET /keys/after-deleted']);
  });

  it.each<[string, string, (world: OpenRouterWorld) => void]>([
    ['a page fails', 'listing_incomplete', (world) => {
      world.answer = (_method, path) => path.includes('offset=100')
        ? Response.json({ error: {} }, { status: 500 }) : undefined;
    }],
    ['a key has no usage fields', 'listing_incomplete', (world) => {
      world.addKey({ hash: 'odd', name: 'odd', byok_usage: undefined });
    }],
    ...['before', 'after'].flatMap((side): [string, string, (world: OpenRouterWorld) => void][] => [
      [`every delivered key ${side} it is absent`, 'control_key_missing', (world) => { world.keys.delete(`${side}-key`); }],
      [`no delivered key ${side} it is known`, 'control_key_missing', (world) => {
        world.db.prepare('DELETE FROM managed_entitlements WHERE managed_credential_ref = ?').run(`${side}-key`);
      }],
    ]),
    ['a delivered key near it is hidden from the listings', 'control_key_missing', (world) => {
      addControl(world, 'hidden', '2026-09-01T05:00:00.000Z');
      world.answer = (_method, path) => path === '/keys/hidden'
        ? Response.json({ data: { hash: 'hidden', name: 'hidden', usage: 0, byok_usage: 0, last_used_at: null } }) : undefined;
    }],
    ['a delivered key near it cannot be read', 'control_key_missing', (world) => {
      addControl(world, 'unreadable', '2026-09-20T05:00:00.000Z');
      world.answer = (_method, path) => path === '/keys/unreadable'
        ? Response.json({ error: {} }, { status: 500 }) : undefined;
    }],
    ['a delivered key near it is in one listing only', 'control_key_missing', (world) => {
      addControl(world, 'flickering', '2026-09-01T05:00:00.000Z');
      let listed = 0;
      world.answer = (_method, path) => {
        if (path.includes('offset=0') && (listed += 1) === 2) world.addKey({ hash: 'flickering', name: 'flickering' });
        return undefined;
      };
    }],
    ['the two listings disagree', 'listings_disagree', (world) => {
      let listed = 0;
      world.answer = (_method, path) => {
        if (path.includes('offset=0') && (listed += 1) === 2) {
          world.addKey({ hash: 'late', name: keyName('untracked') });
        }
        return undefined;
      };
    }],
    ['several keys match', 'several_keys', (world) => {
      world.addKey({ hash: 'one', name: keyName('untracked') });
      world.addKey({ hash: 'two', name: 'puripuly-heart:untracked-installation:other' });
    }],
    ['the key name has an unknown ending', 'key_name_unverified', (world) => {
      world.addKey({ hash: 'one', name: 'puripuly-heart:untracked-installation:other' });
    }],
    ['a recorded key exists but is not listed', 'listing_misses_key', (world) => {
      world.db.exec(`UPDATE managed_entitlements SET managed_credential_ref = 'hidden' WHERE source = 'discord'`);
      world.answer = (_method, path) => path === '/keys/hidden' ? Response.json({ data: { hash: 'hidden' } }) : undefined;
    }],
    ['a delivery is recorded', 'delivery_recorded', (world) => {
      world.db.prepare(
        `INSERT INTO managed_key_deliveries (delivery_id, issue_source, subject_ref, managed_credential_ref, ack_token_hash, status, created_at, expires_at, acknowledged_at)
         VALUES ('delivery', 'discord', ?, 'delivered-key', 'ph-delivery-ack-token-v1_' || printf('%064d', 0), 'acknowledged', ?, ?, ?)`,
      ).run(subject(world, 'untracked'), RESERVED, RESERVED, RESERVED);
    }],
    ['the session of its reservation is lost', 'key_name_unknown', (world) => {
      world.db.exec('DELETE FROM discord_oauth_sessions');
    }],
  ])('keeps an account locked when %s', async (_case, reason, change) => {
    const world = setUp(['untracked']);
    await world.cron();
    change(world);
    const { digest, result } = await run(world, 'inspect');
    expect(result).toMatchObject({ undetermined: 1, reasons: { [reason]: 1 } });
    world.answer = undefined;
    const before = dumpTables(world.db, PRIVATE_TABLES);
    const upstream = [...world.keys.keys()];

    expect((await run(world, 'release', digest)).result).toEqual({ left_locked: 1 });
    expect(dumpTables(world.db, PRIVATE_TABLES)).toEqual(before);
    expect([...world.keys.keys()]).toEqual(upstream);
  });

  it.each([['', false], [' and the person was refused again', true]])(
    'keeps an account locked when its installation is lost%s', async (_case, triedAgain) => {
      const world = setUp(['untracked']);
      world.addKey({ hash: 'lost-key', name: 'puripuly-heart:lost-installation:lost-session', usage: 0.02 });
      world.db.exec(`UPDATE managed_entitlements SET installation_id = NULL, budget_usd = NULL WHERE source = 'discord';
        DELETE FROM discord_oauth_sessions`);
      if (triedAgain) {
        expect(await signIn(world, 'untracked')).toMatchObject({ code: expect.any(String) });
        await world.cron();
        expect(world.db.prepare('SELECT state FROM managed_operations').all()).toEqual([{ state: 'FAILED' }]);
      }

      const { digest, result } = await run(world, 'inspect');
      expect(result).toMatchObject({ undetermined: 1, reasons: { key_name_unknown: 1 } });
      expect((await run(world, 'release', digest)).result).toEqual({ left_locked: 1 });
      expect(world.db.prepare(`SELECT 1 FROM managed_entitlements WHERE source = 'discord'`).all()).toHaveLength(1);
    },
  );

  it.each<[string, Person, string]>([
    ['a later attempt', 'tracked', 'puripuly-heart:mop:discord:tracked:a2'],
    ['its installation before tracking', 'tracked', 'puripuly-heart:tracked-installation:some-session'],
    ['an earlier installation of the same person', 'untracked', 'puripuly-heart:earlier-installation:earlier-session'],
  ])('finds a used key named after %s', async (_case, person, name) => {
    const world = setUp([person]);
    world.addKey({ hash: 'used-key', name, usage: 0.02 });
    world.db.prepare(
      `INSERT INTO discord_oauth_sessions (state_hash, installation_id, device_public_key, redirect_uri, issue_nonce_hash, fingerprint_salt_version, discord_user_ref, status, created_at, expires_at)
       VALUES ('earlier-session', 'earlier-installation', 'earlier-device', ?, 'nonce', 7, ?, 'failed', '2026-08-01T00:00:00.000Z', '2026-08-01T00:10:00.000Z')`,
    ).run(REDIRECT, subject(world, person));

    await run(world, 'inspect');
    expect(verdicts(world)).toEqual({ [person]: ['used', null, null] });
  });

  it.each<[string, Person, string]>([
    ['reserved', 'untracked', 'UPDATE managed_entitlements SET reserved_at = ?'],
    ['tried', 'tracked', 'UPDATE managed_operations SET created_at = ?'],
  ])('skips an account that was %s less than 24 hours ago', async (_case, person, change) => {
    const world = setUp([person]);
    world.db.prepare(change).run(new Date(Date.parse(NOW) - 23 * 60 * 60_000).toISOString());

    expect((await run(world, 'inspect')).result).toMatchObject({ accounts: 0, skipped_recent: 1 });
  });

  it('refuses a plan that was edited after the inspection', async () => {
    const world = setUp(['untracked']);
    world.db.exec('DELETE FROM discord_oauth_sessions');
    const { digest } = await run(world, 'inspect');
    world.db.exec(`UPDATE locked_accounts SET verdict = 'no_key', reason = NULL`);

    expect((await run(world, 'release', digest)).result).toEqual({ refused: 'digest_mismatch' });
  });

  it.each<[string, boolean, (world: OpenRouterWorld) => void]>([
    ['used_since_inspection', true, (world) => { world.keys.get('untracked-key')!.usage = 0.01; }],
    ['delete_unconfirmed', true, (world) => {
      world.answer = (method) => {
        if (method !== 'DELETE') return undefined;
        world.keys.get('untracked-key')!.name = 'hidden from the search';
        return Response.json({ deleted: true });
      };
    }],
    ['key_still_listed', false, (world) => { world.addKey({ hash: 'untracked-key', name: keyName('untracked') }); }],
    ['changed', false, (world) => {
      world.answer = (_method, path) => {
        if (path.startsWith('/keys?')) world.db.exec(`UPDATE managed_entitlements SET issue_ref = 'changed' WHERE source = 'discord'`);
        return undefined;
      };
    }],
  ])('keeps the account locked when the release finds %s', async (outcome, withKey, change) => {
    const world = setUp(['untracked']);
    if (withKey) world.addKey({ hash: 'untracked-key', name: keyName('untracked') });
    const { digest } = await run(world, 'inspect');
    change(world);

    expect((await run(world, 'release', digest)).result).toEqual({ [outcome]: 1, left_locked: 1 });
    expect(world.db.prepare(`SELECT 1 FROM managed_entitlements WHERE source = 'discord'`).all()).toHaveLength(1);
    expect(world.requests.some((request) => request.startsWith('PATCH'))).toBe(outcome === 'delete_unconfirmed');
  });

  it('ignores a key that belongs to another account on the same installation', async () => {
    const world = setUp(['untracked']);
    world.addKey({ hash: 'neighbour-key', name: 'puripuly-heart:untracked-installation:neighbour', usage: 0.03 });
    world.db.prepare(
      `INSERT INTO managed_entitlements (source, subject_ref, status, managed_credential_ref, budget_usd, reserved_at, issued_at, delivered_at, expires_at, created_at, updated_at)
       VALUES ('discord', 'ph-discord-user-v1_neighbour', 'active', 'neighbour-key', 0.07, ?, ?, ?, ?, ?, ?)`,
    ).run(RESERVED, RESERVED, RESERVED, RESERVED, RESERVED, RESERVED);

    const { digest } = await run(world, 'inspect');
    expect(verdicts(world)).toEqual({ untracked: ['no_key', null, null] });
    await run(world, 'release', digest);
    expect(world.keys.has('neighbour-key')).toBe(true);
  });

  it('skips an account whose rows changed after the inspection', async () => {
    const world = setUp();
    world.addKey({ hash: 'untracked-key', name: keyName('untracked') });
    const { digest } = await run(world, 'inspect');
    world.db.exec(`UPDATE managed_entitlements SET updated_at = '${NOW}', issue_ref = 'changed' WHERE quarantined_at IS NOT NULL`);

    expect((await run(world, 'release', digest)).result).toEqual({ changed: 1, released: 1, left_locked: 1 });
    expect(world.keys.get('untracked-key')?.disabled).toBeUndefined();
  });

  it('turns a key back on when it was used after all', async () => {
    const world = setUp(['untracked']);
    world.addKey({ hash: 'untracked-key', name: keyName('untracked') });
    const { digest } = await run(world, 'inspect');
    world.answer = (method, path) => {
      if (method === 'PATCH' && path === '/keys/untracked-key') world.keys.get('untracked-key')!.usage = 0.01;
      return undefined;
    };

    expect((await run(world, 'release', digest)).result).toEqual({ used_since_inspection: 1, left_locked: 1 });
    expect(world.keys.get('untracked-key')?.disabled).toBe(false);
  });

  it('continues with the same digest after a deletion failed', async () => {
    const world = setUp(['untracked']);
    world.addKey({ hash: 'untracked-key', name: keyName('untracked') });
    const { digest } = await run(world, 'inspect');
    world.answer = (method) => method === 'DELETE' ? Response.json({ error: {} }, { status: 500 }) : undefined;
    expect((await run(world, 'release', digest)).result).toEqual({ delete_failed: 1, left_locked: 1 });

    world.answer = undefined;
    expect((await run(world, 'release', digest)).result).toEqual({ released: 1, left_locked: 0 });
    expect(await signIn(world, 'untracked')).toEqual({ ok: true, status: 'acknowledged' });
  });
});
