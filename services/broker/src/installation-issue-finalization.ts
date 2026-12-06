import { deliverManagedCleanupIncident } from './abuse-monitoring';
import type { BrokerBindings } from './contract';
import { randomBase64Url } from './crypto';
import { MANAGED_CLEANUP_CLAIM_TTL_MS, MANAGED_CLEANUP_RETRY_MS, SCHEDULED_MANAGED_DELIVERY_LIMIT, type ManagedCleanupBudget } from './managed-cleanup';
import { cleanupManagedChildKey } from './openrouter-management';

const FINALIZATION_TTL_MS = 5 * 60_000;

export interface InstallationIssueFinalization {
  installationId: string;
  devicePublicKey: string;
  claimId: string;
}

export function prepareInstallationIssueFinalizationClaim(
  db: D1Database,
  claim: InstallationIssueFinalization,
  requirePreviousWrite = false,
): D1PreparedStatement {
  const now = new Date();
  return db.prepare(
    `INSERT INTO installation_issue_finalizations (installation_id, device_public_key, claim_id, expires_at)
     SELECT installation_id, device_public_key, ?, ? FROM installations
      WHERE installation_id = ? AND device_public_key = ?
        ${requirePreviousWrite ? 'AND changes() = 1' : ''}
     ON CONFLICT(installation_id) DO UPDATE SET
       device_public_key = excluded.device_public_key, claim_id = excluded.claim_id, expires_at = excluded.expires_at
      WHERE installation_issue_finalizations.cleanup_token IS NULL
        AND (installation_issue_finalizations.claim_id = excluded.claim_id
          OR (installation_issue_finalizations.managed_credential_ref IS NULL
            AND julianday(installation_issue_finalizations.expires_at) < julianday(?)))`,
  ).bind(
    claim.claimId, new Date(now.getTime() + FINALIZATION_TTL_MS).toISOString(),
    claim.installationId, claim.devicePublicKey, now.toISOString(),
  );
}

export async function claimInstallationIssueFinalization(
  db: D1Database,
  claim: InstallationIssueFinalization,
): Promise<boolean> {
  const result = await prepareInstallationIssueFinalizationClaim(db, claim).run();
  return result.meta.changes === 1;
}

export const installationIssueFinalizationOwnerSql = `EXISTS (
  SELECT 1 FROM installation_issue_finalizations
   WHERE installation_id = ? AND device_public_key = ? AND claim_id = ? AND cleanup_token IS NULL
)`;

export function prepareInstallationIssueCredentialCustody(
  db: D1Database,
  claim: InstallationIssueFinalization,
  credential: { ref: string; discordUserRef?: string; operationId?: string | null; attemptIndex?: number | null },
): D1PreparedStatement {
  return db.prepare(
    `UPDATE installation_issue_finalizations
        SET managed_credential_ref = ?, discord_user_ref = ?, operation_id = ?, attempt_index = ?
      WHERE changes() = 1
        AND installation_id = ? AND device_public_key = ? AND claim_id = ? AND cleanup_token IS NULL`,
  ).bind(
    credential.ref, credential.discordUserRef ?? null, credential.operationId ?? null, credential.attemptIndex ?? null,
    claim.installationId, claim.devicePublicKey, claim.claimId,
  );
}

export async function hasInstallationIssueCustody(
  db: D1Database, claim: InstallationIssueFinalization, credentialRef: string,
): Promise<boolean> {
  return (await db.prepare(
    `SELECT 1 FROM installation_issue_finalizations
      WHERE installation_id = ? AND device_public_key = ? AND claim_id = ? AND managed_credential_ref = ?`,
  ).bind(claim.installationId, claim.devicePublicKey, claim.claimId, credentialRef).first()) !== null;
}

export async function commitInstallationIssueResponse(
  db: D1Database, claim: InstallationIssueFinalization, credentialRef: string,
): Promise<boolean> {
  const binding = [claim.installationId, claim.devicePublicKey, claim.claimId, credentialRef] as const;
  try {
    const [, released] = await db.batch([
      db.prepare(
        `UPDATE openrouter_entitlements SET no_ack_response_claim_id = ?
          WHERE installation_id = ? AND managed_credential_ref = ? AND status = 'active'
            AND EXISTS (
              SELECT 1 FROM installation_issue_finalizations f JOIN installations i USING (installation_id)
               WHERE f.installation_id = ? AND f.device_public_key = ? AND i.device_public_key = f.device_public_key
                 AND f.claim_id = ? AND f.managed_credential_ref = ? AND f.cleanup_token IS NULL
            )`,
      ).bind(claim.claimId, claim.installationId, credentialRef, ...binding),
      db.prepare(
        `DELETE FROM installation_issue_finalizations WHERE changes() = 1
          AND installation_id = ? AND device_public_key = ? AND claim_id = ? AND managed_credential_ref = ? AND cleanup_token IS NULL`,
      ).bind(...binding),
    ]);
    return released.meta.changes === 1;
  } catch (error) {
    const committed = await db.prepare(
      `SELECT 1 FROM openrouter_entitlements
        WHERE installation_id = ? AND managed_credential_ref = ? AND no_ack_response_claim_id = ? AND status = 'active'`,
    ).bind(claim.installationId, credentialRef, claim.claimId).first();
    if (!committed) throw error;
    return true;
  }
}

export async function releaseUnpreparedInstallationIssue(
  db: D1Database, claim: InstallationIssueFinalization,
): Promise<void> {
  await db.prepare(
    `DELETE FROM installation_issue_finalizations
      WHERE installation_id = ? AND device_public_key = ? AND claim_id = ?
        AND managed_credential_ref IS NULL AND cleanup_token IS NULL`,
  ).bind(claim.installationId, claim.devicePublicKey, claim.claimId).run();
}

export async function adoptQuarantinedDiscordCredential(
  db: D1Database,
  input: { installationId: string; discordUserRef: string; sessionHash: string; credentialRef: string },
  now: Date,
): Promise<InstallationIssueFinalization | null> {
  const [custody, recorded] = await db.batch<{ device_public_key: string }>([
    db.prepare(
      `INSERT INTO installation_issue_finalizations (
         installation_id, device_public_key, claim_id, expires_at, managed_credential_ref, discord_user_ref
       ) SELECT i.installation_id, i.device_public_key, ?, ?, ?, e.discord_user_ref
          FROM installations i JOIN openrouter_entitlements e USING (installation_id)
         WHERE i.installation_id = ? AND e.discord_user_ref = ? AND e.discord_issue_session_hash = ?
           AND e.status = 'pending_release' AND e.discord_issue_status = 'cleanup_required'
           AND e.discord_legacy_quarantined_at IS NOT NULL
           AND (e.managed_credential_ref IS NULL OR e.managed_credential_ref = ?)
       ON CONFLICT(installation_id) DO UPDATE SET
         device_public_key = excluded.device_public_key, expires_at = excluded.expires_at,
         managed_credential_ref = excluded.managed_credential_ref, discord_user_ref = excluded.discord_user_ref
        WHERE installation_issue_finalizations.claim_id = excluded.claim_id
          AND installation_issue_finalizations.managed_credential_ref IS NULL
          AND installation_issue_finalizations.cleanup_token IS NULL
       RETURNING device_public_key`,
    ).bind(input.sessionHash, now.toISOString(), input.credentialRef, input.installationId, input.discordUserRef, input.sessionHash, input.credentialRef),
    db.prepare(
      `UPDATE openrouter_entitlements SET managed_credential_ref = ?
        WHERE changes() = 1 AND installation_id = ? AND discord_issue_session_hash = ?`,
    ).bind(input.credentialRef, input.installationId, input.sessionHash),
  ]);
  return recorded.meta.changes === 1
    ? { installationId: input.installationId, claimId: input.sessionHash, devicePublicKey: custody.results[0].device_public_key }
    : null;
}

type CleanupEnv = Pick<BrokerBindings, 'BROKER_DB' | 'OPENROUTER_MANAGEMENT_API_KEY' | 'DISCORD_IMMEDIATE_ALERT_WEBHOOK_URL'>;

interface UndeliveredIssue {
  claim_id: string;
  managed_credential_ref: string;
  discord_user_ref: string | null;
  operation_id: string | null;
  attempt_index: number | null;
}

export async function reconcileUndeliveredInstallationIssues(
  env: CleanupEnv, now: Date, budget: ManagedCleanupBudget,
): Promise<void> {
  if (budget.remainingCandidates === 0) return;
  const { results } = await env.BROKER_DB.prepare(
    `SELECT installation_id FROM installation_issue_finalizations
      WHERE expires_at < ? AND managed_credential_ref IS NOT NULL
      ORDER BY expires_at LIMIT ?`,
  ).bind(now.toISOString(), Math.min(SCHEDULED_MANAGED_DELIVERY_LIMIT, budget.remainingCandidates)).all<{ installation_id: string }>();
  for (const candidate of results) {
    budget.remainingCandidates -= 1;
    await cleanupUndeliveredInstallationIssue(env, candidate.installation_id, now);
  }
}

export async function cleanupUndeliveredInstallationIssue(
  env: CleanupEnv, installationId: string, now: Date, owner?: InstallationIssueFinalization,
): Promise<void> {
  const db = env.BROKER_DB;
  const cleanupToken = randomBase64Url(24);
  const deadline = new Date(now.getTime() + MANAGED_CLEANUP_CLAIM_TTL_MS).toISOString();
  const issue = await db.prepare(
    `UPDATE installation_issue_finalizations SET cleanup_token = ?, expires_at = ?
      WHERE installation_id = ? AND managed_credential_ref IS NOT NULL AND
        ${owner ? '(device_public_key = ? AND claim_id = ? AND cleanup_token IS NULL)' : 'expires_at < ?'}
      RETURNING claim_id, managed_credential_ref, discord_user_ref, operation_id, attempt_index`,
  ).bind(cleanupToken, deadline, installationId, ...(owner ? [owner.devicePublicKey, owner.claimId] : [now.toISOString()]))
    .first<UndeliveredIssue>();
  if (!issue) return;

  const cleanup = await cleanupManagedChildKey({
    managementApiKey: env.OPENROUTER_MANAGEMENT_API_KEY,
    keyHash: issue.managed_credential_ref,
  });
  const owned = `EXISTS (
    SELECT 1 FROM installation_issue_finalizations
     WHERE installation_id = ? AND managed_credential_ref = ? AND cleanup_token = ?
  )`;
  const ownership = [installationId, issue.managed_credential_ref, cleanupToken] as const;
  const statements = [
    db.prepare(
      `DELETE FROM broker_issue_success_events WHERE installation_id = ? AND managed_credential_ref = ?
          AND ${owned}`,
    ).bind(installationId, issue.managed_credential_ref, ...ownership),
  ];
  if (issue.discord_user_ref) {
    statements.push(db.prepare(
      `UPDATE discord_oauth_sessions SET status = 'failed', pkce_code_verifier = NULL
        WHERE state_hash = ? AND installation_id = ? AND status IN ('processing', 'consumed') AND ${owned}`,
    ).bind(issue.claim_id, installationId, ...ownership));
    if (cleanup.ok) {
      statements.push(
        db.prepare(
          `DELETE FROM openrouter_entitlements
            WHERE installation_id = ? AND discord_user_ref = ? AND managed_credential_ref = ?
              AND discord_issue_session_hash = ?
              AND status IN ('active', 'pending_release') AND ${owned}`,
        ).bind(installationId, issue.discord_user_ref, issue.managed_credential_ref, issue.claim_id, ...ownership),
        db.prepare(
          `DELETE FROM discord_identities
            WHERE changes() = 1 AND discord_user_ref = ? AND entitlement_installation_id = ?
              AND status IN ('issuing', 'active', 'cleanup_required')
              AND NOT EXISTS (SELECT 1 FROM openrouter_entitlements WHERE discord_user_ref = discord_identities.discord_user_ref)`,
        ).bind(issue.discord_user_ref, installationId),
      );
    } else {
      statements.push(
        db.prepare(
          `UPDATE openrouter_entitlements SET status = 'pending_release', discord_issue_status = 'cleanup_required',
                  discord_issue_delivered_at = NULL, issued_at = NULL, expires_at = NULL
            WHERE installation_id = ? AND discord_user_ref = ? AND managed_credential_ref = ?
              AND discord_issue_session_hash = ?
              AND status IN ('active', 'pending_release') AND ${owned}`,
        ).bind(installationId, issue.discord_user_ref, issue.managed_credential_ref, issue.claim_id, ...ownership),
        db.prepare(
          `UPDATE discord_identities SET status = 'cleanup_required', updated_at = ?
            WHERE changes() = 1 AND discord_user_ref = ? AND entitlement_installation_id = ?
              AND status IN ('issuing', 'active')`,
        ).bind(now.toISOString(), issue.discord_user_ref, installationId),
      );
    }
  } else {
    statements.push(db.prepare(
      `UPDATE openrouter_entitlements SET status = 'pending_release', managed_credential_ref = ?,
              issued_at = NULL, expires_at = NULL, release_session_ref = NULL,
              release_token_hash = NULL, release_token_expires_at = NULL
        WHERE installation_id = ? AND managed_credential_ref = ?
          AND status IN ('active', 'pending_release') AND ${owned}`,
    ).bind(cleanup.ok ? null : issue.managed_credential_ref, installationId, issue.managed_credential_ref, ...ownership));
  }
  if (cleanup.ok && issue.operation_id && issue.attempt_index !== null) {
    statements.push(
      db.prepare(
        `UPDATE managed_operation_attempts SET outcome = 'cleaned', create_in_flight = 0, updated_at = ?
          WHERE operation_id = ? AND attempt_index = ? AND managed_credential_ref = ? AND ${owned}`,
      ).bind(now.toISOString(), issue.operation_id, issue.attempt_index, issue.managed_credential_ref, ...ownership),
      db.prepare(
        `UPDATE managed_operations SET state = 'FAILED', client_action = 'action_required',
                failure_reason = 'terminal_provider_failure', updated_at = ?
          WHERE changes() = 1 AND operation_id = ? AND current_attempt_index = ? AND state IN ('ACTIVE', 'CREATING')`,
      ).bind(now.toISOString(), issue.operation_id, issue.attempt_index),
    );
  }
  statements.push(cleanup.ok
    ? db.prepare(
        `DELETE FROM installation_issue_finalizations
          WHERE installation_id = ? AND managed_credential_ref = ? AND cleanup_token = ?`,
      ).bind(...ownership)
    : db.prepare(
        `UPDATE installation_issue_finalizations SET expires_at = ?
          WHERE installation_id = ? AND managed_credential_ref = ? AND cleanup_token = ?`,
      ).bind(new Date(now.getTime() + MANAGED_CLEANUP_RETRY_MS).toISOString(), ...ownership));
  const results = await db.batch(statements);
  if (!cleanup.ok && results.at(-1)?.meta.changes === 1) {
    await deliverManagedCleanupIncident(env, {
      issueSource: 'discord', managedCredentialRef: issue.managed_credential_ref,
      phase: owner ? 'managed_issue' : 'stale_delivery', cleanupRequiredRecorded: true, occurredAt: now.toISOString(),
    });
  }
}
