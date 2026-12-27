import { deriveStableNetworkIdentityDigest, normalizeNetworkIdentityIp } from '../../src/network-identity';
import {
  DEFAULT_BROKER_ABUSE_CONTROLS,
  type BrokerAbuseControlsConfigValue,
  type BrokerAbuseRuntimeStateValue,
} from '../../src/persistence';
import type { TestBrokerEnv } from './sqlite-d1';

export const TEST_DEFAULT_ABUSE_CONTROLS = DEFAULT_BROKER_ABUSE_CONTROLS;

function readConfig(env: TestBrokerEnv, key: string): unknown {
  return JSON.parse(String(env.__db.prepare('SELECT value FROM broker_config WHERE key = ?').get(key)!.value));
}

function replaceConfig(env: TestBrokerEnv, key: string, value: unknown): void {
  env.__db.prepare('UPDATE broker_config SET value = ?, updated_at = ? WHERE key = ?')
    .run(JSON.stringify(value), new Date().toISOString(), key);
}

export function updateAbuseControls(env: TestBrokerEnv, mutate: (controls: BrokerAbuseControlsConfigValue) => void): void {
  const controls = readConfig(env, 'abuse_controls') as BrokerAbuseControlsConfigValue;
  mutate(controls);
  replaceAbuseControlsValue(env, controls);
}

export function replaceAbuseControlsValue(env: TestBrokerEnv, value: unknown): void {
  replaceConfig(env, 'abuse_controls', value);
}

export function readAbuseRuntimeState(env: TestBrokerEnv): BrokerAbuseRuntimeStateValue {
  return readConfig(env, 'abuse_runtime_state') as BrokerAbuseRuntimeStateValue;
}

export function updateAbuseRuntimeState(env: TestBrokerEnv, mutate: (state: BrokerAbuseRuntimeStateValue) => void): void {
  const state = readAbuseRuntimeState(env);
  mutate(state);
  replaceAbuseRuntimeStateValue(env, state);
}

export function replaceAbuseRuntimeStateValue(env: TestBrokerEnv, value: unknown): void {
  replaceConfig(env, 'abuse_runtime_state', value);
}

export function insertVelocityCapHook(
  env: TestBrokerEnv,
  input: {
    subject_type: 'ip' | 'installation_id';
    subject_value: string;
    max_requests: number;
    window_minutes: number;
    outcome_code: string;
    outcome_class: string;
    outcome_subcode?: string | null;
    reason?: string | null;
    expires_at?: string | null;
  },
): void {
  env.__db.prepare(`INSERT INTO broker_velocity_cap_hooks
    (subject_type, subject_value, max_requests, window_minutes, outcome_code, outcome_class, outcome_subcode, reason, expires_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`).run(
    input.subject_type, input.subject_value, input.max_requests, input.window_minutes, input.outcome_code, input.outcome_class,
    input.outcome_subcode ?? null, input.reason ?? null, input.expires_at ?? null,
  );
}

export function insertSubjectHook(
  env: TestBrokerEnv,
  input: {
    hook_kind: 'denylist' | 'reputation' | 'revocation';
    subject_type: 'ip' | 'installation_id' | 'hardware_hash';
    subject_value: string;
    outcome_code: string;
    outcome_class: string;
    outcome_subcode?: string | null;
    reason?: string | null;
    expires_at?: string | null;
  },
): void {
  env.__db.prepare(`INSERT INTO broker_abuse_subject_hooks
    (hook_kind, subject_type, subject_value, outcome_code, outcome_class, outcome_subcode, reason, expires_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)`).run(
    input.hook_kind, input.subject_type, input.subject_value, input.outcome_code, input.outcome_class,
    input.outcome_subcode ?? null, input.reason ?? null, input.expires_at ?? null,
  );
}

export async function stableIpHookValue(env: TestBrokerEnv, ip: string): Promise<string> {
  const [current] = await deriveStableNetworkIdentityDigest(
    { current: env.NETWORK_IDENTITY_HMAC_SECRET, previous: null, previousVersion: null, currentVersion: 1 },
    normalizeNetworkIdentityIp(ip)!,
    'ip',
  );
  return current!.digest;
}
