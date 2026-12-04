import type { Context } from 'hono';

import {
  getBrokerAbuseControlsConfig,
  resolveClientIp,
  resolveRequestNetworkIdentitySecrets,
} from './abuse-controls';
import { errorResponse } from './broker-error';
import type { BrokerEnv } from './contract';
import {
  canonicalBase64Url,
  installationProofAlgorithm,
  sha256Base64Url,
  validInstallationSignature,
  verifyRawInstallationSignature,
} from './crypto';
import { MANAGED_OPERATION_AUTH_TTL_MS } from './managed-operation';
import { resolveRequestNetworkIdentityCandidates } from './network-identity';
import { deleteExpiredChallengePreflightInstallations } from './preflight-retention';
import { parseIsoDate, readJsonBody, validatePublicInput } from './public-input';

export const INSTALLATION_ROTATE_PATH = '/v1/installation/rotate';
const ROTATION_DOMAIN = 'puripuly-heart:installation-rotate:v1';
const OPERATION_ID_DOMAIN = 'puripuly-heart:installation-rotation-id:v1';
const MAX_SKEW_MS = 60_000;
const NONCE_RETENTION_MS = 300_000;
const abandonedUntrackedDiscordIssueSql = `
  e.discord_issue_status = 'issuing' AND e.managed_credential_ref IS NULL
  AND e.discord_user_ref IS NOT NULL AND julianday(e.discord_issue_reserved_at) IS NOT NULL
  AND julianday(e.discord_issue_reserved_at) < julianday(?)
  AND NOT EXISTS (
    SELECT 1 FROM managed_operations o
     WHERE o.installation_id = e.installation_id AND o.subject_ref = e.discord_user_ref AND o.issue_source = 'discord'
       AND (
         (o.state NOT IN ('ACTIVE', 'FAILED') AND julianday(o.created_at) >= julianday(e.discord_issue_reserved_at)
           AND (julianday(o.auth_expires_at) >= julianday(?)
             OR o.state IN ('CREATING', 'CREATE_UNKNOWN', 'RECONCILING', 'CLEANUP_REQUIRED', 'DELIVERY_PENDING')))
         OR EXISTS (
           SELECT 1 FROM managed_operation_attempts a
            WHERE a.operation_id = o.operation_id AND julianday(a.created_at) >= julianday(e.discord_issue_reserved_at)
              AND (a.outcome <> 'cleaned' OR a.create_in_flight = 1 OR a.cleanup_token IS NOT NULL OR a.legacy_cleanup_state = 'pending')
         )
       )
  )
  AND NOT EXISTS (
    SELECT 1 FROM managed_key_deliveries d
     WHERE d.installation_id = e.installation_id AND d.subject_ref = e.discord_user_ref AND d.issue_source = 'discord'
       AND d.status IN ('pending', 'cleanup_required')
  )`;
const encoder = new TextEncoder();
const REQUEST_FIELDS = [
  'installation_id', 'old_public_key', 'new_public_key', 'operation_id',
  'nonce', 'signed_at', 'old_signature', 'new_signature',
] as const;

type RotationRequest = Record<typeof REQUEST_FIELDS[number], string>;
type RotationStatus = 'committed' | 'unregistered' | 'replacement_bound' | 'legacy_busy' | 'conflict';

const ROTATION_STATE = `
  WITH request(installation_id, old_public_key, new_public_key, operation_id, old_key_canonical) AS (VALUES (?, ?, ?, ?, ?)),
       rotation_state(status) AS (
         SELECT CASE
           WHEN EXISTS (
             SELECT 1 FROM installation_key_rotations k
             JOIN installations i ON i.installation_id = k.installation_id AND i.device_public_key = k.new_public_key
             WHERE k.installation_id = r.installation_id AND k.old_public_key = r.old_public_key
               AND k.new_public_key = r.new_public_key AND k.operation_id = r.operation_id
           ) THEN 'committed'
           WHEN EXISTS (
             SELECT 1 FROM installation_key_rotations k
             WHERE k.installation_id = r.installation_id OR k.old_public_key = r.old_public_key
               OR k.new_public_key = r.new_public_key OR k.operation_id = r.operation_id
           ) OR EXISTS (
             SELECT 1 FROM installations i
             WHERE (i.installation_id = r.installation_id OR i.device_public_key IN (r.old_public_key, r.new_public_key))
               AND NOT (i.installation_id = r.installation_id AND i.device_public_key IN (r.old_public_key, r.new_public_key))
           ) THEN 'conflict'
           WHEN EXISTS (
             SELECT 1 FROM installations i
             WHERE i.installation_id = r.installation_id AND i.device_public_key = r.old_public_key
           ) THEN 'legacy_busy'
           WHEN NOT r.old_key_canonical THEN 'conflict'
           WHEN EXISTS (
             SELECT 1 FROM installations i
             WHERE i.installation_id = r.installation_id AND i.device_public_key = r.new_public_key
           ) THEN 'replacement_bound'
           ELSE 'unregistered'
         END FROM request r
       )`;

export async function handleInstallationRotate(c: Context<BrokerEnv>): Promise<Response> {
  c.header('Cache-Control', 'no-store');
  const now = new Date();
  const body = await readJsonBody(c);
  if (!body.ok || !validRequest(body.value)) {
    return errorResponse(c, 400, {
      code: 'invalid_request', class: 'terminal', message: 'Installation rotation requires an exact, valid signed request',
    });
  }
  const request = body.value;
  if (Math.abs(now.getTime() - Date.parse(request.signed_at)) > MAX_SKEW_MS) {
    return invalidProof(c);
  }
  const rateLimit = await admitNetworkAttempt(c, now);
  if (rateLimit) {
    return rateLimit;
  }
  const { installation_id, old_public_key, new_public_key, operation_id, nonce, signed_at } = request;
  const expectedOperationId = await sha256Base64Url(
    [OPERATION_ID_DOMAIN, installation_id, old_public_key, new_public_key].join('\n'),
  );
  if (expectedOperationId !== operation_id) {
    return invalidProof(c);
  }
  const payload = encoder.encode([
    ROTATION_DOMAIN, 'POST', INSTALLATION_ROTATE_PATH, installation_id, 'ed25519', old_public_key,
    'ml-dsa-44', new_public_key, operation_id, nonce, signed_at,
  ].join('\n'));
  if (!await verifyRawInstallationSignature({ devicePublicKey: old_public_key, signature: request.old_signature, payload }) ||
    !await verifyRawInstallationSignature({ devicePublicKey: new_public_key, signature: request.new_signature, payload })) {
    return invalidProof(c);
  }

  const db = c.env.BROKER_DB;
  await deleteExpiredChallengePreflightInstallations(db, { installationId: installation_id, devicePublicKey: old_public_key, now });
  const nowIso = now.toISOString();
  const abandonedBefore = new Date(now.getTime() - MANAGED_OPERATION_AUTH_TTL_MS).toISOString();
  const bindings = [installation_id, old_public_key, new_public_key, operation_id] as const;
  const requestBindings = [...bindings, Number(canonicalBase64Url(old_public_key, 32))] as const;
  const results = await db.batch<{ status: RotationStatus }>([
    db.prepare(`${ROTATION_STATE}
      INSERT INTO installation_rotation_nonces (installation_id, nonce, expires_at)
      SELECT request.installation_id, ?, ? FROM request, rotation_state
       WHERE rotation_state.status IN ('committed', 'replacement_bound', 'legacy_busy')
      ON CONFLICT (installation_id, nonce) DO NOTHING`,
    ).bind(...requestBindings, nonce, new Date(now.getTime() + NONCE_RETENTION_MS).toISOString()),
    db.prepare(`UPDATE installations AS i SET device_public_key = ?
      WHERE changes() = 1 AND i.installation_id = ? AND i.device_public_key = ?
        AND (i.challenge IS NULL OR julianday(i.challenge_expires_at) < julianday(?))
        AND NOT EXISTS (
          SELECT 1 FROM installation_issue_finalizations f
          WHERE f.installation_id = i.installation_id AND f.device_public_key = i.device_public_key
            AND (f.managed_credential_ref IS NOT NULL OR julianday(f.expires_at) >= julianday(?))
        )
        AND NOT EXISTS (
          SELECT 1 FROM openrouter_entitlements e WHERE e.installation_id = i.installation_id
            AND e.status = 'pending_release' AND (
              (e.release_session_ref IS NOT NULL AND e.release_token_hash IS NOT NULL
                AND julianday(e.release_token_expires_at) >= julianday(?))
              OR e.discord_issue_status = 'delivery_pending'
              OR (e.discord_issue_status = 'cleanup_required' AND e.discord_legacy_quarantined_at IS NULL)
              OR (e.discord_issue_status = 'issuing' AND NOT (${abandonedUntrackedDiscordIssueSql}))
            )
        )
        AND NOT EXISTS (
          SELECT 1 FROM discord_oauth_sessions s
          WHERE s.installation_id = i.installation_id AND s.device_public_key = i.device_public_key
            AND s.status IN ('pending', 'processing') AND julianday(s.expires_at) >= julianday(?)
        )
        AND NOT EXISTS (
          SELECT 1 FROM managed_operations o
          WHERE o.installation_id = i.installation_id AND o.device_public_key = i.device_public_key
            AND o.issue_source = 'discord' AND o.state NOT IN ('ACTIVE', 'FAILED')
            AND (julianday(o.auth_expires_at) >= julianday(?)
              OR o.state IN ('CREATING', 'CREATE_UNKNOWN', 'RECONCILING', 'CLEANUP_REQUIRED', 'DELIVERY_PENDING'))
        )
        AND NOT EXISTS (
          SELECT 1 FROM managed_key_deliveries d
          WHERE d.installation_id = i.installation_id AND d.issue_source = 'discord'
            AND d.status IN ('pending', 'cleanup_required')
        )`,
    ).bind(new_public_key, installation_id, old_public_key, nowIso, nowIso, nowIso, abandonedBefore, nowIso, nowIso, nowIso),
    db.prepare(`INSERT INTO installation_key_rotations (
      installation_id, old_public_key, new_public_key, operation_id, committed_at
    ) SELECT ?, ?, ?, ?, ? WHERE changes() = 1`).bind(...bindings, nowIso),
    db.prepare(`UPDATE openrouter_entitlements AS e
        SET discord_issue_status = 'cleanup_required', discord_legacy_quarantined_at = ?
      WHERE changes() = 1 AND e.installation_id = ? AND e.status = 'pending_release'
        AND ${abandonedUntrackedDiscordIssueSql}`,
    ).bind(nowIso, installation_id, abandonedBefore, nowIso),
    db.prepare(`UPDATE discord_identities AS d SET status = 'cleanup_required', updated_at = ?
      WHERE changes() = 1 AND d.entitlement_installation_id = ? AND d.status = 'issuing'
        AND EXISTS (
          SELECT 1 FROM openrouter_entitlements e
           WHERE e.installation_id = d.entitlement_installation_id AND e.discord_user_ref = d.discord_user_ref
             AND e.discord_legacy_quarantined_at = ?
        )`,
    ).bind(nowIso, installation_id, nowIso),
    db.prepare(`${ROTATION_STATE} SELECT status FROM rotation_state`).bind(...requestBindings),
  ]);
  const { status } = results[5].results[0];
  if (status === 'conflict') {
    return errorResponse(c, 409, {
      code: 'invalid_request', class: 'security_fail', subcode: 'installation_binding_mismatch',
      message: 'The installation identity or rotation is already bound',
    });
  }
  if (status !== 'unregistered' && results[0].meta.changes !== 1) {
    return invalidProof(c);
  }
  return c.json({ installation_id, device_public_key: new_public_key, operation_id, status });
}

function validRequest(value: Record<string, unknown>): value is RotationRequest {
  if (Object.keys(value).length !== REQUEST_FIELDS.length || REQUEST_FIELDS.some((field) => typeof value[field] !== 'string')) {
    return false;
  }
  const request = value as RotationRequest;
  const signedAt = parseIsoDate(request.signed_at);
  return !validatePublicInput('installation_id', request.installation_id) && !/\p{Cs}/u.test(request.installation_id) &&
    installationProofAlgorithm(request.old_public_key) === 'ed25519' && installationProofAlgorithm(request.new_public_key) === 'ml-dsa-44' &&
    canonicalBase64Url(request.operation_id, 32) && canonicalBase64Url(request.nonce, 32) &&
    validInstallationSignature(request.old_public_key, request.old_signature) &&
    validInstallationSignature(request.new_public_key, request.new_signature) &&
    signedAt !== null && signedAt.toISOString() === request.signed_at;
}

function invalidProof(c: Context<BrokerEnv>): Response {
  return errorResponse(c, 401, {
    code: 'invalid_request', class: 'security_fail', subcode: 'installation_rotation_proof_invalid',
    message: 'Installation rotation proof is invalid, expired, or already used',
  });
}

async function admitNetworkAttempt(c: Context<BrokerEnv>, now: Date): Promise<Response | null> {
  const secrets = resolveRequestNetworkIdentitySecrets(c);
  if (!secrets) {
    return errorResponse(c, 503, {
      code: 'internal_error', class: 'retryable', message: 'Installation rotation is unavailable',
    });
  }
  const db = c.env.BROKER_DB;
  const { maxRequests, windowMinutes } = (await getBrokerAbuseControlsConfig(db)).puriTokenIp;
  const durationMs = windowMinutes * 60_000;
  const start = Math.floor(now.getTime() / durationMs) * durationMs;
  const windowStart = new Date(start);
  const expiresAt = start + durationMs;
  const identities = await resolveRequestNetworkIdentityCandidates(resolveClientIp(c), secrets, windowStart, windowStart);
  const subjects = identities.length ? identities.map(({ digest }) => digest) : ['unattributed'];
  const windowIso = windowStart.toISOString();
  const admission = await db.prepare(`INSERT INTO installation_rotation_rate_limits (
    subject_key, window_started_at, expires_at, request_count, ip_key_version, ip_epoch
  ) SELECT ?, ?, ?, 1, ?, ? WHERE (
    SELECT COALESCE(SUM(request_count), 0) FROM installation_rotation_rate_limits
    WHERE subject_key IN (${subjects.map(() => '?').join(', ')}) AND window_started_at = ?
  ) < ?
  ON CONFLICT (subject_key, window_started_at) DO UPDATE SET request_count = request_count + 1`,
  ).bind(
    subjects[0], windowIso, new Date(expiresAt).toISOString(),
    identities[0]?.keyVersion ?? null, identities[0]?.epoch ?? null,
    ...subjects, windowIso, maxRequests,
  ).run();
  return admission.meta.changes === 1 ? null : errorResponse(c, 429, {
    code: 'rate_limited', class: 'retryable', subcode: 'ip_rate_limited',
    message: 'Installation rotation request limit exceeded', retryAfterMs: expiresAt - now.getTime(),
  });
}

export async function deleteExpiredInstallationRotationState(db: D1Database, now: Date): Promise<void> {
  const cutoff = now.toISOString();
  await db.batch([
    db.prepare('DELETE FROM installation_rotation_nonces WHERE expires_at <= ?').bind(cutoff),
    db.prepare('DELETE FROM installation_rotation_rate_limits WHERE expires_at <= ?').bind(cutoff),
    db.prepare('DELETE FROM installation_issue_finalizations WHERE expires_at < ? AND managed_credential_ref IS NULL').bind(cutoff),
  ]);
}
