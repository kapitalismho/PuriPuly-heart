import { afterEach, describe, expect, it, vi } from 'vitest';

import { deliverImmediateMonitoringSideEffects, evaluateImmediateAbuseState } from '../src/abuse-monitoring';
import { sendDiscordEmbed } from '../src/discord-alerts';
import { readAbuseRuntimeState, updateAbuseControls } from './test-support/abuse-controls';
import { createTestBrokerEnv, type TestBrokerEnv } from './test-support/sqlite-d1';

const minute = (value: number) => new Date(Date.parse('2026-04-08T06:00:00.000Z') + value * 60_000);

function environment() {
  const env = createTestBrokerEnv();
  updateAbuseControls(env, (controls) => { controls.immediateAlerts = { warning: 1, brake: 2 }; });
  return env;
}

function issue(env: TestBrokerEnv, ...minutes: number[]) {
  for (const value of minutes) {
    env.__db.prepare(`INSERT INTO broker_issue_success_events (issue_source, subject_ref, managed_credential_ref, observed_at)
      VALUES ('qq', 'ph-qq-subject-v1_person', ?, ?)`).run(`private-key-${value}`, minute(value).toISOString());
  }
}

const evaluate = (env: TestBrokerEnv, value: number) => evaluateImmediateAbuseState(env.BROKER_DB, minute(value));

const audits = (env: TestBrokerEnv) => env.__db.prepare('SELECT event_kind FROM broker_abuse_runtime_audit ORDER BY id').all()
  .map(({ event_kind }) => event_kind);

describe('issuance incidents', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it.each([
    { issued: [0, 10], incident: null, title: null, brake: { active: false } },
    { issued: [0, 10, 20], incident: 'issuance_spike_warning', title: 'Broker issuance-spike warning', brake: { active: false } },
    {
      issued: [10, 20, 30], incident: 'automatic_issuance_brake', title: 'Broker automatic issuance brake',
      brake: { active: true, reason: 'global_threshold', changedBy: 'system' },
    },
  ])('answers issues at minutes $issued with $incident', async ({ issued, incident, title, brake }) => {
    const env = environment();
    const send = vi.fn(async (_url: string | URL, _init: RequestInit) => new Response(null, { status: 204 }));
    vi.stubGlobal('fetch', send);
    issue(env, ...issued);

    const result = await evaluate(env, 65);
    await deliverImmediateMonitoringSideEffects(env, result);

    expect(result.packet.incident_kind).toBe(incident);
    expect(readAbuseRuntimeState(env).brake).toMatchObject(brake);
    expect(send.mock.calls.map(([, init]) => (JSON.parse(String(init.body)) as { embeds: unknown[] }).embeds[0]))
      .toEqual(title ? [expect.objectContaining({ title })] : []);
    expect(JSON.stringify(send.mock.calls)).not.toContain('private-key');
    expect(audits(env)).toEqual(incident ? [incident, 'immediate_monitoring_side_effects_delivered'] : []);
  });

  it('warns once until the hourly count falls below the limit again', async () => {
    const env = environment();
    issue(env, 0, 10);
    const incidents = [];
    for (const value of [10, 11, 120]) incidents.push((await evaluate(env, value)).packet.incident_kind);
    issue(env, 121, 122);
    incidents.push((await evaluate(env, 122)).packet.incident_kind);
    expect(incidents).toEqual(['issuance_spike_warning', null, null, 'issuance_spike_warning']);

    expect((await evaluate(env, 90)).warningTransition).toBe(false);
    expect(readAbuseRuntimeState(env).alertLatches).toMatchObject({ warning: true, warningObservedAt: minute(122).toISOString() });
  });

  it('warns once when two requests see the limit at the same time', async () => {
    const env = environment();
    issue(env, 0, 10);
    const results = await Promise.all([evaluate(env, 10), evaluate(env, 10)]);
    expect(results.filter(({ packet }) => packet.incident_kind)).toHaveLength(1);
    expect(audits(env)).toEqual(['issuance_spike_warning']);
  });

  it('records a failed alert without failing the issue', async () => {
    const env = environment();
    vi.stubGlobal('fetch', async () => new Response(null, { status: 503 }));
    issue(env, 0, 10);
    await deliverImmediateMonitoringSideEffects(env, await evaluate(env, 10));
    expect(audits(env)).toEqual(['issuance_spike_warning', 'immediate_monitoring_side_effects_failed']);
  });

  it('attaches details that do not fit into a Discord message', async () => {
    const send = vi.fn(async (_url: string | URL, _init: RequestInit) => new Response(null, { status: 204 }));
    const payload = { schema_version: 'v1', long: 'x'.repeat(5000) };
    await sendDiscordEmbed('https://discord.test/webhook', {
      title: 'Alert', color: 1, description: 'Description', jsonCodeBlock: { attachmentFilename: 'alert.json', payload }, fields: [],
    }, send as unknown as typeof fetch);

    const form = send.mock.calls[0]![1].body as FormData;
    const { embeds: [embed] } = JSON.parse(String(form.get('payload_json'))) as { embeds: Array<{ description: string }> };
    expect(embed!.description).toContain('"file":"alert.json"');
    expect(embed!.description.length).toBeLessThanOrEqual(4096);
    expect(await (form.get('files[0]') as File).text()).toBe(JSON.stringify(payload));
  });
});
