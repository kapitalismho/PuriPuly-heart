import type { Context } from 'hono';

import { encodeBase64Url, installationProofAlgorithm, randomBase64Url, sha256Base64Url, validInstallationSignature, verifyInstallationSignature } from './crypto';

import {
  checkActiveIssuanceBrake,
  checkEndpointRateLimit,
  checkVelocityCapHook,
  getBrokerAbuseControlsConfig,
  matchSubjectHook,
  recordRequestEvent,
  resolveClientIp,
  resolveRequestNetworkIdentitySecrets,
} from './abuse-controls';

import type { NetworkIdentitySecrets } from './network-identity';
import { resolveBrokerRequestEventIpMatch } from './abuse-controls';
import { isManagedOperationId } from './managed-operation';
import {
  discordLegacyCleanupRequired,
  errorResponse as publicErrorResponse,
  internalErrorResponseWithEntitlement,
} from './broker-error';
import type { BrokerEnv } from './contract';
import {
  bindingConflictResponse,
  DISCORD_USER_REF_VERSION,
  discordRules,
  getInstallation,
  getInstallationBindingConflict,
  reserveForDiscordIssue,
} from './discord-entitlement';
import {
  assertRedirectAllowed,
  buildDiscordAuthorizationUrl,
  deriveDiscordAccountCreatedAt,
  exchangeDiscordCode,
  fetchDiscordUser,
  generatePkcePair,
  parseDiscordRedirectAllowlist,
  type DiscordUserResponse,
} from './discord-oauth';
import { getFingerprintSaltConfig } from './fingerprint-salt';
import { existingOrNewInstallationBindingParameters, existingOrNewInstallationBindingSql } from './installation-binding';
import { withManagedIssueTiming, type ManagedIssueTiming } from './issue-timing';
import { issueManagedKey, restoreAttempt, startIssueAttempt } from './managed-issue-flow';
import { getInstallationEntitlementRecord } from './managed-state';
import { deleteExpiredChallengePreflightInstallations } from './preflight-retention';
import { nonEmptyString, parseIsoDate, readJsonBody, stringValue, validatePublicInput } from './public-input';
import type {
  BrokerPendingDiscordOAuthSessionsConfig,
  DiscordOAuthSessionRecord,
  InstallationRecord,
  OpenRouterEntitlementRecord,
} from './persistence';

import {
  MANAGED_TRANSLATION_START_MODELS,
  MANAGED_TRIAL_BUDGET_POLICY,
  TRIAL_PROVIDER_POLICY,
} from './trial-policy';


export const DISCORD_OAUTH_SESSION_TTL_SECONDS = 300;

const DISCORD_AUTH_START_ENDPOINT = 'POST /v1/auth/discord/start';
const DISCORD_OPENROUTER_ISSUE_METHOD = 'POST';
const DISCORD_OPENROUTER_ISSUE_PATH = '/v1/providers/openrouter/discord/issue';
const DISCORD_ISSUE_MAX_CLOCK_SKEW_SECONDS = 60;
const DISCORD_ISSUE_REASON = TRIAL_PROVIDER_POLICY.managedFreeTrial.startupReason;
const DISCORD_ACCOUNT_MIN_AGE_MS = 30 * 24 * 60 * 60 * 1000;

const textEncoder = new TextEncoder();
const DISCORD_USER_REF_PREFIX = `ph-discord-user-v${DISCORD_USER_REF_VERSION}_`;
const DISCORD_USER_REF_PAYLOAD_PREFIX = `puripuly-heart:discord-user:v${DISCORD_USER_REF_VERSION}`;

interface DiscordAuthStartRequestBody {
  installation_id?: unknown;
  device_public_key?: unknown;
  redirect_uri?: unknown;
  app_version?: unknown;
}

interface DiscordOpenRouterIssueRequestBody {
  code?: unknown;
  state?: unknown;
  installation_id?: unknown;
  device_public_key?: unknown;
  redirect_uri?: unknown;
  hardware_hash?: unknown;
  hardware_hash_salt_version?: unknown;
  app_version?: unknown;
  reason?: unknown;
  budget_usd?: unknown;
  model?: unknown;
  issue_nonce?: unknown;
  signed_at?: unknown;
  signature_alg?: unknown;
  signature?: unknown;
  delivery_ack_supported?: unknown;
  operation_id?: unknown;
  resume_token?: unknown;
}

interface DiscordOpenRouterIssueInput {
  code: string;
  state: string;
  installationId: string;
  devicePublicKey: string;
  redirectUri: string;
  hardwareHash: string;
  hardwareHashSaltVersion: number;
  appVersion: string;
  reason: string;
  budgetUsd: number;
  model: string;
  issueNonce: string;
  signedAt: string;
  signature: string;
  operationId: string;
  resumeToken: string;
}

interface DiscordEligibilityDecision {
  ok: boolean;
  discordAccountCreatedAt: string | null;
  discordEmailVerified: 0 | 1 | null;
  subcode?: 'discord_email_unverified' | 'discord_account_too_new' | 'discord_invalid_snowflake';
  message?: string;
}

export async function handleDiscordAuthStart(
  c: Context<BrokerEnv>,
): Promise<Response> {
  const body = await readJsonBody<DiscordAuthStartRequestBody>(c);
  if (!body.ok) {
    return invalidRequestBodyResponse(c, body.reason);
  }

  const installationId = stringValue(body.value.installation_id);
  const devicePublicKey = nonEmptyString(body.value.device_public_key);
  const redirectUri = stringValue(body.value.redirect_uri);
  const appVersion = stringValue(body.value.app_version);

  if (!installationId || !devicePublicKey || !redirectUri || !appVersion) {
    return invalidRequestResponse(
      c,
      'installation_id, device_public_key, redirect_uri, and app_version are required',
    );
  }

  const installationIdBoundsError = validatePublicInput(
    'installation_id',
    installationId,
  );
  if (installationIdBoundsError) {
    return invalidRequestResponse(c, installationIdBoundsError);
  }

  const appVersionBoundsError = validatePublicInput('app_version', appVersion);
  if (appVersionBoundsError) {
    return invalidRequestResponse(c, appVersionBoundsError);
  }

  if (!installationProofAlgorithm(devicePublicKey)) {
    return invalidRequestResponse(
      c,
      'device_public_key must be a supported installation public key',
    );
  }

  let redirectAllowlist: string[];
  try {
    redirectAllowlist = parseDiscordRedirectAllowlist(
      c.env.DISCORD_REDIRECT_URI_ALLOWLIST,
    );
    assertRedirectAllowed(redirectUri, redirectAllowlist);
  } catch (error) {
    return invalidRequestResponse(
      c,
      error instanceof Error ? error.message : 'Discord redirect URI is invalid',
    );
  }

  const now = new Date();
  await deleteExpiredChallengePreflightInstallations(c.env.BROKER_DB, { installationId, devicePublicKey, now });
  const existingInstallation = await getInstallation(c.env.BROKER_DB, installationId);
  const trustedInstallationId =
    existingInstallation && existingInstallation.device_public_key !== devicePublicKey
      ? null
      : installationId;
  const requestContext = {
    endpoint: DISCORD_AUTH_START_ENDPOINT,
    now,
    ip: resolveClientIp(c),
    networkIdentitySecrets: resolveRequestNetworkIdentitySecrets(c),
    installationId: trustedInstallationId,
    hardwareHash: null,
  };

  await recordRequestEvent(c.env.BROKER_DB, requestContext);

  const rateLimitDecision = await checkEndpointRateLimit(
    c.env.BROKER_DB,
    requestContext,
  );
  if (rateLimitDecision) {
    return publicErrorResponse(c, rateLimitDecision.status, {
      code: rateLimitDecision.code,
      class: rateLimitDecision.class,
      subcode: rateLimitDecision.subcode,
      retryAfterMs: rateLimitDecision.retryAfterMs,
      message: rateLimitDecision.message,
      entitlement: null,
    });
  }

  const controls = await getBrokerAbuseControlsConfig(c.env.BROKER_DB);
  const pendingControls = controls.pendingDiscordOAuthSessions;
  const pendingLimitDecision = await checkPendingDiscordOAuthIpLimit(
    c.env.BROKER_DB,
    requestContext,
    pendingControls,
  );
  if (pendingLimitDecision) {
    return pendingLimitDecision(c);
  }

  const bindingGateResponse = await discordInstallationBindingGuardResponse(c, {
    installationId,
    devicePublicKey,
    existingInstallation,
    entitlement: null,
  });
  if (bindingGateResponse) {
    return bindingGateResponse;
  }

  const fingerprintSalt = await getFingerprintSaltConfig(c.env.BROKER_DB);
  const pkce = await generatePkcePair();
  const state = randomBase64Url(32);
  const issueNonce = randomBase64Url(32);
  const expiresAt = new Date(
    now.getTime() + DISCORD_OAUTH_SESSION_TTL_SECONDS * 1000,
  ).toISOString();

  const insertSucceeded = await insertPendingDiscordOAuthSession(c.env.BROKER_DB, {
    stateHash: await sha256Base64Url(state),
    installationId,
    devicePublicKey,
    redirectUri,
    pkceCodeVerifier: pkce.codeVerifier,
    issueNonceHash: await sha256Base64Url(issueNonce),
    fingerprintSaltVersion: fingerprintSalt.current.version,
    nowIso: now.toISOString(),
    expiresAt,
    maxPendingPerInstallation: pendingControls.maxPerInstallation,
  });

  if (!insertSucceeded) {
    const bindingConflict = await discordInstallationBindingGuardResponse(c, {
      installationId, devicePublicKey, entitlement: null,
    });
    if (bindingConflict) return bindingConflict;
    return pendingInstallationLimitResponse(c, pendingControls);
  }

  return c.json({
    authorization_url: buildDiscordAuthorizationUrl({
      clientId: c.env.DISCORD_CLIENT_ID,
      redirectUri,
      state,
      codeChallenge: pkce.codeChallenge,
    }),
    redirect_uri: redirectUri,
    oauth_session_expires_at: expiresAt,
    issue_nonce: issueNonce,
    fingerprint_salt: {
      version: fingerprintSalt.current.version,
      salt: fingerprintSalt.current.salt,
    },
    fingerprint_salt_version: fingerprintSalt.current.version,
  });
}

export async function handleDiscordOpenRouterIssue(
  c: Context<BrokerEnv>,
): Promise<Response> {
  return withManagedIssueTiming(c, 'discord_issue', (timing) => issueDiscordOpenRouterKey(c, timing));
}

async function issueDiscordOpenRouterKey(
  c: Context<BrokerEnv>,
  timing: ManagedIssueTiming,
): Promise<Response> {
  const body = await readJsonBody<DiscordOpenRouterIssueRequestBody>(c);
  if (!body.ok) {
    return invalidRequestBodyResponse(c, body.reason);
  }

  const input = validateDiscordIssuePublicInput(c, body.value);
  if (!input.ok) {
    return input.response;
  }

  const now = new Date();
  const nowIso = now.toISOString();
  await deleteExpiredChallengePreflightInstallations(c.env.BROKER_DB, {
    installationId: input.value.installationId,
    devicePublicKey: input.value.devicePublicKey,
    now,
  });
  const requestContext = {
    endpoint: `${DISCORD_OPENROUTER_ISSUE_METHOD} ${DISCORD_OPENROUTER_ISSUE_PATH}`,
    now,
    ip: resolveClientIp(c),
    networkIdentitySecrets: resolveRequestNetworkIdentitySecrets(c),
    installationId: input.value.installationId,
    hardwareHash: input.value.hardwareHash,
  };
  const currentEntitlement = await getInstallationEntitlementRecord(
    c.env.BROKER_DB,
    input.value.installationId,
  );

  const subjectHook = await matchSubjectHook(c.env.BROKER_DB, requestContext);
  if (subjectHook) {
    const hookEntitlement = await getInstallationEntitlementRecord(
      c.env.BROKER_DB,
      input.value.installationId,
    );
    return publicErrorResponse(c, subjectHook.status, {
      code: subjectHook.code,
      class: subjectHook.class,
      subcode: subjectHook.subcode,
      retryAfterMs: subjectHook.retryAfterMs,
      message: subjectHook.message,
      entitlement: hookEntitlement,
    });
  }

  const issuanceBrakeDecision = await checkActiveIssuanceBrake(
    c.env.BROKER_DB,
    currentEntitlement,
  );
  if (issuanceBrakeDecision) {
    return publicErrorResponse(c, issuanceBrakeDecision.status, {
      code: issuanceBrakeDecision.code,
      class: issuanceBrakeDecision.class,
      subcode: issuanceBrakeDecision.subcode,
      retryAfterMs: issuanceBrakeDecision.retryAfterMs,
      message: issuanceBrakeDecision.message,
      entitlement: currentEntitlement,
    });
  }

  const stateHash = await sha256Base64Url(input.value.state);
  const codeHash = await sha256Base64Url(input.value.code);
  const issueNonceHash = await sha256Base64Url(input.value.issueNonce);
  const session = await getDiscordOAuthSession(c.env.BROKER_DB, stateHash);

  if (!session) {
    return discordStateUnknownResponse(c);
  }

  const sessionGateResponse = await validateDiscordSessionGate(c, {
    db: c.env.BROKER_DB,
    stateHash,
    session,
    input: input.value,
    issueNonceHash,
    now,
    nowIso,
  });
  if (sessionGateResponse) {
    return sessionGateResponse;
  }

  const bindingGateResponse = await discordInstallationBindingGuardResponse(c, {
    installationId: input.value.installationId,
    devicePublicKey: input.value.devicePublicKey,
    entitlement: currentEntitlement,
  });
  if (bindingGateResponse) {
    return bindingGateResponse;
  }

  const signedAtDate = parseIsoDate(input.value.signedAt);
  if (!signedAtDate) {
    return invalidRequestResponse(c, 'signed_at must be a valid ISO-8601 timestamp');
  }

  if (
    Math.abs(signedAtDate.getTime() - now.getTime()) >
    DISCORD_ISSUE_MAX_CLOCK_SKEW_SECONDS * 1000
  ) {
    return discordSignatureSkewResponse(c);
  }

  const signatureIsValid = await verifyInstallationSignature({
    method: DISCORD_OPENROUTER_ISSUE_METHOD,
    path: DISCORD_OPENROUTER_ISSUE_PATH,
    devicePublicKey: input.value.devicePublicKey,
    signature: input.value.signature,
    payload: buildCanonicalDiscordIssuePayload({
      input: input.value,
      codeHash,
    }),
  });
  if (!signatureIsValid) {
    return discordSignatureMismatchResponse(c);
  }

  await recordRequestEvent(c.env.BROKER_DB, requestContext);

  const rateLimitDecision = await checkEndpointRateLimit(
    c.env.BROKER_DB,
    requestContext,
  );
  if (rateLimitDecision) {
    return publicErrorResponse(c, rateLimitDecision.status, {
      code: rateLimitDecision.code,
      class: rateLimitDecision.class,
      subcode: rateLimitDecision.subcode,
      retryAfterMs: rateLimitDecision.retryAfterMs,
      message: rateLimitDecision.message,
      entitlement: currentEntitlement,
    });
  }

  const velocityCapDecision = await checkVelocityCapHook(
    c.env.BROKER_DB,
    requestContext,
  );
  if (velocityCapDecision) {
    return publicErrorResponse(c, velocityCapDecision.status, {
      code: velocityCapDecision.code,
      class: velocityCapDecision.class,
      subcode: velocityCapDecision.subcode,
      retryAfterMs: velocityCapDecision.retryAfterMs,
      message: velocityCapDecision.message,
      entitlement: currentEntitlement,
    });
  }

  if (currentEntitlement?.discord_legacy_quarantined_at) {
    return discordLegacyCleanupRequired(c, currentEntitlement);
  }

  const claimed = await claimDiscordOAuthSession(c.env.BROKER_DB, {
    stateHash,
    nowIso,
    installationId: input.value.installationId,
    devicePublicKey: input.value.devicePublicKey,
  });
  if (!claimed) {
    const bindingConflict = await discordInstallationBindingGuardResponse(c, {
      installationId: input.value.installationId,
      devicePublicKey: input.value.devicePublicKey,
      entitlement: currentEntitlement,
    });
    if (bindingConflict) return bindingConflict;
    return discordSessionAlreadyProcessingResponse(c);
  }
  timing.operationId = input.value.operationId;
  timing.mark('preflight');

  let discordUser: DiscordUserResponse;
  let discordTokenResponse: Awaited<ReturnType<typeof exchangeDiscordCode>> | null = null;
  try {
    discordTokenResponse = await exchangeDiscordCode({
      clientId: c.env.DISCORD_CLIENT_ID,
      clientSecret: c.env.DISCORD_CLIENT_SECRET,
      code: input.value.code,
      redirectUri: session.redirect_uri,
      codeVerifier: session.pkce_code_verifier!,
      fetcher: c.env.DISCORD_FETCH,
    });
    timing.mark('discord_token');
    discordUser = await fetchDiscordUser({
      accessToken: discordTokenResponse.access_token,
      fetcher: c.env.DISCORD_FETCH,
    });
    timing.mark('discord_user');
  } catch {
    await failDiscordOAuthSession(c.env.BROKER_DB, {
      stateHash,
      nowIso,
      discordEmailVerified: null,
      discordAccountCreatedAt: null,
    });
    return discordOAuthFailedResponse(c);
  }

  const eligibility = assertDiscordEligibility(discordUser, now);
  if (!eligibility.ok) {
    await failDiscordOAuthSession(c.env.BROKER_DB, {
      stateHash,
      nowIso,
      discordEmailVerified: eligibility.discordEmailVerified,
      discordAccountCreatedAt: eligibility.discordAccountCreatedAt,
    });
    return discordEligibilityErrorResponse(
      c,
      eligibility.subcode ?? 'discord_invalid_snowflake',
      eligibility.message ?? 'Discord account identity is invalid',
    );
  }

  const discordUserRef = await deriveDiscordUserRef({
    discordUserId: discordUser.id,
    secret: c.env.DISCORD_USER_REF_SECRET,
  });
  if (!discordUserRef) {
    await failDiscordOAuthSession(c.env.BROKER_DB, {
      stateHash,
      nowIso,
      discordEmailVerified: eligibility.discordEmailVerified,
      discordAccountCreatedAt: eligibility.discordAccountCreatedAt,
    });
    return internalErrorResponseWithEntitlement(c, null);
  }

  await markDiscordOAuthSessionEligible(c.env.BROKER_DB, {
    stateHash,
    nowIso,
    discordUserRef,
    discordEmailVerified: eligibility.discordEmailVerified,
    discordAccountCreatedAt: eligibility.discordAccountCreatedAt,
  });

  const checkedSession = {
    stateHash,
    nowIso,
    discordEmailVerified: eligibility.discordEmailVerified,
    discordAccountCreatedAt: eligibility.discordAccountCreatedAt,
  };
  const start = await startIssueAttempt(c, {
    source: 'discord',
    subjectRef: discordUserRef,
    operationId: input.value.operationId,
    resumeToken: input.value.resumeToken,
    installationId: input.value.installationId,
    devicePublicKey: input.value.devicePublicKey,
    now,
  });
  if (!start.started) {
    return 'response' in start
      ? start.response
      : invalidRequestResponse(c, `managed operation binding ${start.invalid}`);
  }
  const { attempt } = start;
  const reservation = {
    installationId: input.value.installationId,
    devicePublicKey: input.value.devicePublicKey,
    hardwareHash: input.value.hardwareHash,
    hardwareHashSaltVersion: input.value.hardwareHashSaltVersion,
    appVersion: input.value.appVersion,
    discordUserRef,
    sessionHash: stateHash,
    now,
  };
  const refusal = await reserveForDiscordIssue(c, reservation, attempt);
  timing.mark('reserve');
  if (refusal) {
    await restoreAttempt(c.env.BROKER_DB, attempt, now, refusal.terminal);
    await failDiscordOAuthSession(c.env.BROKER_DB, checkedSession);
    return refusal.respond();
  }
  return issueManagedKey(c, {
    attempt,
    rules: {
      ...discordRules(c, reservation, attempt),
      spendProof: () => consumeDiscordOAuthSession(c.env.BROKER_DB, stateHash, nowIso),
      rejectProof: (childKey) =>
        bestEffortFailDiscordOAuthSession(c.env.BROKER_DB, {
          ...checkedSession,
          sensitiveValues: collectDiscordIssueSensitiveValues({
            input: input.value,
            session,
            discordTokenResponse,
            discordUser,
            childKey,
          }),
        }),
      failed: async () =>
        internalErrorResponseWithEntitlement(
          c,
          await getInstallationEntitlementRecord(c.env.BROKER_DB, input.value.installationId),
        ),
    },
    resumed: false,
    timing,
    now,
  });
}

function validateDiscordIssuePublicInput(
  c: Context<BrokerEnv>,
  body: DiscordOpenRouterIssueRequestBody,
):
  | { ok: true; value: DiscordOpenRouterIssueInput }
  | { ok: false; response: Response } {
  const code = nonEmptyString(body.code);
  const state = nonEmptyString(body.state);
  const installationId = stringValue(body.installation_id);
  const devicePublicKey = nonEmptyString(body.device_public_key);
  const redirectUri = nonEmptyString(body.redirect_uri);
  const hardwareHash = nonEmptyString(body.hardware_hash);
  const hardwareHashSaltVersion =
    typeof body.hardware_hash_salt_version === 'number'
      ? body.hardware_hash_salt_version
      : null;
  const appVersion = stringValue(body.app_version);
  const reason = nonEmptyString(body.reason);
  const budgetUsd = typeof body.budget_usd === 'number' ? body.budget_usd : null;
  const model = nonEmptyString(body.model);
  const issueNonce = nonEmptyString(body.issue_nonce);
  const signedAt = nonEmptyString(body.signed_at);
  const signatureAlg = stringValue(body.signature_alg);
  const signature = nonEmptyString(body.signature);
  const deliveryAckSupported = body.delivery_ack_supported === true;
  const operationId = typeof body.operation_id === 'string' ? body.operation_id : null;
  const resumeToken = typeof body.resume_token === 'string' ? body.resume_token : null;
  if (operationId !== null && !isManagedOperationId(operationId)) {
    return {
      ok: false,
      response: invalidRequestResponse(c, 'operation_id must be a ph-mop-v1_ operation identity'),
    };
  }
  if ((operationId === null) !== (resumeToken === null)) {
    return {
      ok: false,
      response: invalidRequestResponse(c, 'operation_id and resume_token must be provided together'),
    };
  }
  if (operationId === null || resumeToken === null || !deliveryAckSupported) {
    return {
      ok: false,
      response: invalidRequestResponse(
        c,
        'operation_id, resume_token, and delivery_ack_supported are required',
      ),
    };
  }

  if (
    !code ||
    !state ||
    !installationId ||
    !devicePublicKey ||
    !redirectUri ||
    !hardwareHash ||
    hardwareHashSaltVersion === null ||
    !appVersion ||
    !reason ||
    budgetUsd === null ||
    !model ||
    !issueNonce ||
    !signedAt ||
    !signatureAlg ||
    !signature
  ) {
    return {
      ok: false,
      response: invalidRequestResponse(
        c,
        'code, state, installation_id, device_public_key, redirect_uri, hardware_hash, hardware_hash_salt_version, app_version, reason, budget_usd, model, issue_nonce, signed_at, signature_alg, and signature are required',
      ),
    };
  }

  const installationIdBoundsError = validatePublicInput(
    'installation_id',
    installationId,
  );
  if (installationIdBoundsError) {
    return { ok: false, response: invalidRequestResponse(c, installationIdBoundsError) };
  }

  const hardwareHashBoundsError = validatePublicInput('hardware_hash', hardwareHash);
  if (hardwareHashBoundsError) {
    return { ok: false, response: invalidRequestResponse(c, hardwareHashBoundsError) };
  }

  const appVersionBoundsError = validatePublicInput('app_version', appVersion);
  if (appVersionBoundsError) {
    return { ok: false, response: invalidRequestResponse(c, appVersionBoundsError) };
  }

  for (const [field, value] of [
    ['code', code],
    ['state', state],
    ['redirect_uri', redirectUri],
    ['issue_nonce', issueNonce],
    ['signed_at', signedAt],
  ] as const) {
    const fieldError = validateDiscordIssueTextField(field, value);
    if (fieldError) {
      return { ok: false, response: invalidRequestResponse(c, fieldError) };
    }
  }

  if (!validInstallationSignature(devicePublicKey, signature)) {
    return {
      ok: false,
      response: invalidRequestResponse(
        c,
        'device_public_key and signature must be matching installation proof values',
      ),
    };
  }

  if (!Number.isSafeInteger(hardwareHashSaltVersion) || hardwareHashSaltVersion < 0) {
    return {
      ok: false,
      response: invalidRequestResponse(
        c,
        'hardware_hash_salt_version must be a non-negative integer',
      ),
    };
  }

  if (signatureAlg !== installationProofAlgorithm(devicePublicKey)) {
    return {
      ok: false,
      response: invalidRequestResponse(c, 'signature_alg must match device_public_key'),
    };
  }

  if (reason !== DISCORD_ISSUE_REASON) {
    return { ok: false, response: invalidRequestResponse(c, 'reason must be llm_start') };
  }

  if (budgetUsd !== MANAGED_TRIAL_BUDGET_POLICY.hardLimit) {
    return {
      ok: false,
      response: invalidRequestResponse(
        c,
        `budget_usd must equal ${MANAGED_TRIAL_BUDGET_POLICY.hardLimit}`,
      ),
    };
  }

  if (!MANAGED_TRANSLATION_START_MODELS.includes(model)) {
    return {
      ok: false,
      response: invalidRequestResponse(
        c,
        `model must be one of ${MANAGED_TRANSLATION_START_MODELS.join(', ')}`,
      ),
    };
  }

  return {
    ok: true,
    value: {
      code,
      state,
      installationId,
      devicePublicKey,
      redirectUri,
      hardwareHash,
      hardwareHashSaltVersion,
      appVersion,
      reason,
      budgetUsd,
      model,
      issueNonce,
      signedAt,
      signature,
      operationId,
      resumeToken,
    },
  };
}

function validateDiscordIssueTextField(field: string, value: string): string | null {
  if (value.trim().length === 0) {
    return `${field} must not be blank or whitespace-only`;
  }

  if (Array.from(value).length > 2048) {
    return `${field} must be at most 2048 characters`;
  }

  if (/[\p{Cc}\r\n\u0085\u2028\u2029]/u.test(value)) {
    return `${field} must not contain control characters or newlines`;
  }

  return null;
}

async function validateDiscordSessionGate(
  c: Context<BrokerEnv>,
  input: {
    db: D1Database;
    stateHash: string;
    session: DiscordOAuthSessionRecord;
    input: DiscordOpenRouterIssueInput;
    issueNonceHash: string;
    now: Date;
    nowIso: string;
  },
): Promise<Response | null> {
  const expiresAt = parseIsoDate(input.session.expires_at);
  if (
    input.session.status === 'expired' ||
    !expiresAt ||
    expiresAt.getTime() < input.now.getTime()
  ) {
    await expireDiscordOAuthSession(input.db, {
      stateHash: input.stateHash,
      nowIso: input.nowIso,
    });
    return discordSessionExpiredResponse(c);
  }

  if (input.session.status === 'processing') {
    return discordSessionAlreadyProcessingResponse(c);
  }

  if (input.session.status !== 'pending') {
    await clearTerminalDiscordOAuthSessionVerifier(input.db, {
      stateHash: input.stateHash,
    });
    return discordSessionTerminalResponse(c, input.session.status);
  }

  if (!input.session.pkce_code_verifier) {
    return discordSessionTerminalResponse(c, 'failed');
  }

  if (
    input.session.installation_id !== input.input.installationId ||
    input.session.device_public_key !== input.input.devicePublicKey ||
    input.session.redirect_uri !== input.input.redirectUri ||
    input.session.issue_nonce_hash !== input.issueNonceHash
  ) {
    return discordSessionBindingMismatchResponse(c);
  }

  if (
    Number(input.session.fingerprint_salt_version) !==
    input.input.hardwareHashSaltVersion
  ) {
    return discordHardwareSaltMismatchResponse(c);
  }

  return null;
}

async function discordInstallationBindingGuardResponse(
  c: Context<BrokerEnv>,
  input: {
    installationId: string;
    devicePublicKey: string;
    existingInstallation?: InstallationRecord | null;
    entitlement: OpenRouterEntitlementRecord | null;
  },
): Promise<Response | null> {
  const conflict = await getInstallationBindingConflict(c.env.BROKER_DB, input);
  return conflict && bindingConflictResponse(c, conflict, input.entitlement);
}

async function getDiscordOAuthSession(
  db: D1Database,
  stateHash: string,
): Promise<DiscordOAuthSessionRecord | null> {
  return db
    .prepare(
      `SELECT state_hash,
              installation_id,
              device_public_key,
              redirect_uri,
              pkce_code_verifier,
              issue_nonce_hash,
              fingerprint_salt_version,
              discord_user_ref,
              discord_email_verified,
              discord_account_created_at,
              eligibility_checked_at,
              status,
              created_at,
              expires_at,
              processing_started_at,
              consumed_at
         FROM discord_oauth_sessions
        WHERE state_hash = ?`,
    )
    .bind(stateHash)
    .first<DiscordOAuthSessionRecord>();
}

async function claimDiscordOAuthSession(
  db: D1Database,
  input: {
    stateHash: string;
    nowIso: string;
    installationId: string;
    devicePublicKey: string;
  },
): Promise<boolean> {
  const result = await db
    .prepare(
      `UPDATE discord_oauth_sessions
          SET status = 'processing',
              processing_started_at = ?
        WHERE state_hash = ?
          AND status = 'pending'
          AND julianday(expires_at) >= julianday(?)
          AND ${existingOrNewInstallationBindingSql}`,
    )
    .bind(
      input.nowIso, input.stateHash, input.nowIso,
      ...existingOrNewInstallationBindingParameters(input.installationId, input.devicePublicKey),
    )
    .run();

  return Number(result.meta.changes ?? 0) === 1;
}

async function consumeDiscordOAuthSession(
  db: D1Database,
  stateHash: string,
  nowIso: string,
): Promise<boolean> {
  const result = await db
    .prepare(
      `UPDATE discord_oauth_sessions
          SET status = 'consumed',
              pkce_code_verifier = NULL,
              consumed_at = ?
        WHERE state_hash = ?
          AND status = 'processing'`,
    )
    .bind(nowIso, stateHash)
    .run();
  return Number(result.meta.changes ?? 0) === 1;
}

async function failDiscordOAuthSession(
  db: D1Database,
  input: {
    stateHash: string;
    nowIso: string;
    discordEmailVerified: 0 | 1 | null;
    discordAccountCreatedAt: string | null;
  },
): Promise<void> {
  await db
    .prepare(
      `UPDATE discord_oauth_sessions
          SET status = 'failed',
              pkce_code_verifier = NULL,
              discord_email_verified = ?,
              discord_account_created_at = ?,
              eligibility_checked_at = ?
        WHERE state_hash = ?`,
    )
    .bind(
      input.discordEmailVerified,
      input.discordAccountCreatedAt,
      input.nowIso,
      input.stateHash,
    )
    .run();
}

async function bestEffortFailDiscordOAuthSession(
  db: D1Database,
  input: {
    stateHash: string;
    nowIso: string;
    discordEmailVerified: 0 | 1 | null;
    discordAccountCreatedAt: string | null;
    sensitiveValues: string[];
  },
): Promise<void> {
  try {
    await failDiscordOAuthSession(db, input);
  } catch (error) {
    console.error('discord_oauth_session_fail_cleanup_failed', {
      state_hash: input.stateHash,
      failure: redactSensitiveDiagnostics(
        normalizeFailureForLog(error),
        input.sensitiveValues,
      ),
      broker_timestamp: new Date().toISOString(),
    });
  }
}

async function expireDiscordOAuthSession(
  db: D1Database,
  input: {
    stateHash: string;
    nowIso: string;
  },
): Promise<void> {
  await db
    .prepare(
      `UPDATE discord_oauth_sessions
          SET status = 'expired',
              pkce_code_verifier = NULL
        WHERE state_hash = ?
          AND status IN ('pending', 'expired')`,
    )
    .bind(input.stateHash)
    .run();
  void input.nowIso;
}

async function clearTerminalDiscordOAuthSessionVerifier(
  db: D1Database,
  input: {
    stateHash: string;
  },
): Promise<void> {
  await db
    .prepare(
      `UPDATE discord_oauth_sessions
          SET pkce_code_verifier = NULL
        WHERE state_hash = ?
          AND status IN ('consumed', 'canceled', 'failed', 'expired')`,
    )
    .bind(input.stateHash)
    .run();
}

async function markDiscordOAuthSessionEligible(
  db: D1Database,
  input: {
    stateHash: string;
    nowIso: string;
    discordUserRef: string;
    discordEmailVerified: 0 | 1 | null;
    discordAccountCreatedAt: string | null;
  },
): Promise<void> {
  await db
    .prepare(
      `UPDATE discord_oauth_sessions
          SET pkce_code_verifier = NULL,
              discord_user_ref = ?,
              discord_email_verified = ?,
              discord_account_created_at = ?,
              eligibility_checked_at = ?
        WHERE state_hash = ?
          AND status = 'processing'`,
    )
    .bind(
      input.discordUserRef,
      input.discordEmailVerified,
      input.discordAccountCreatedAt,
      input.nowIso,
      input.stateHash,
    )
    .run();
}

function assertDiscordEligibility(
  user: DiscordUserResponse,
  now: Date,
): DiscordEligibilityDecision {
  if (user.verified !== true) {
    return {
      ok: false,
      discordAccountCreatedAt: null,
      discordEmailVerified: user.verified === false ? 0 : null,
      subcode: 'discord_email_unverified',
      message: 'Discord email verification is required',
    };
  }

  let discordAccountCreatedAt: string;
  try {
    discordAccountCreatedAt = deriveDiscordAccountCreatedAt(user.id);
  } catch {
    return {
      ok: false,
      discordAccountCreatedAt: null,
      discordEmailVerified: 1,
      subcode: 'discord_invalid_snowflake',
      message: 'Discord account identity is invalid',
    };
  }

  const createdAt = parseIsoDate(discordAccountCreatedAt);
  if (!createdAt) {
    return {
      ok: false,
      discordAccountCreatedAt: null,
      discordEmailVerified: 1,
      subcode: 'discord_invalid_snowflake',
      message: 'Discord account identity is invalid',
    };
  }

  if (now.getTime() - createdAt.getTime() < DISCORD_ACCOUNT_MIN_AGE_MS) {
    return {
      ok: false,
      discordAccountCreatedAt,
      discordEmailVerified: 1,
      subcode: 'discord_account_too_new',
      message: 'Discord account must be at least 30 days old',
    };
  }

  return {
    ok: true,
    discordAccountCreatedAt,
    discordEmailVerified: 1,
  };
}

async function deriveDiscordUserRef(input: {
  discordUserId: string;
  secret: string;
}): Promise<string | null> {
  const discordUserId = input.discordUserId.trim();
  const secret = input.secret.trim();
  if (!discordUserId || !secret) {
    return null;
  }

  const key = await crypto.subtle.importKey(
    'raw',
    textEncoder.encode(secret),
    {
      name: 'HMAC',
      hash: 'SHA-256',
    },
    false,
    ['sign'],
  );
  const signature = await crypto.subtle.sign(
    'HMAC',
    key,
    textEncoder.encode(`${DISCORD_USER_REF_PAYLOAD_PREFIX}\n${discordUserId}`),
  );

  return `${DISCORD_USER_REF_PREFIX}${encodeBase64Url(new Uint8Array(signature))}`;
}

function collectDiscordIssueSensitiveValues(input: {
  input: DiscordOpenRouterIssueInput;
  session: DiscordOAuthSessionRecord;
  discordTokenResponse: Awaited<ReturnType<typeof exchangeDiscordCode>> | null;
  discordUser: DiscordUserResponse;
  childKey: { rawKey: string; hash: string } | null;
}): string[] {
  return [
    input.input.code,
    input.input.state,
    input.session.pkce_code_verifier,
    input.discordTokenResponse?.access_token ?? null,
    input.discordTokenResponse?.refresh_token ?? null,
    input.discordUser.id,
    typeof input.discordUser.email === 'string' ? input.discordUser.email : null,
    input.childKey?.rawKey ?? null,
  ].filter((value): value is string => Boolean(value));
}

function redactSensitiveDiagnostics(value: unknown, sensitiveValues: string[]): unknown {
  if (typeof value === 'string') {
    return redactSensitiveString(value, sensitiveValues);
  }

  if (Array.isArray(value)) {
    return value.map((entry) => redactSensitiveDiagnostics(entry, sensitiveValues));
  }

  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value).map(([key, entry]) => [
        key,
        redactSensitiveDiagnostics(entry, sensitiveValues),
      ]),
    );
  }

  return value;
}

function redactSensitiveString(value: string, sensitiveValues: string[]): string {
  let redacted = value;
  for (const sensitiveValue of [...sensitiveValues].sort(
    (left, right) => right.length - left.length,
  )) {
    redacted = redacted.split(sensitiveValue).join('[REDACTED]');
  }
  return redacted;
}

function normalizeFailureForLog(error: unknown): Record<string, unknown> {
  if (error instanceof Error) {
    return {
      name: error.name,
      message: error.message,
    };
  }

  return {
    name: 'UnknownFailure',
    message: String(error),
  };
}

function buildCanonicalDiscordIssuePayload(input: {
  input: DiscordOpenRouterIssueInput;
  codeHash: string;
}): Uint8Array {
  return textEncoder.encode(
    [
      DISCORD_OPENROUTER_ISSUE_METHOD,
      DISCORD_OPENROUTER_ISSUE_PATH,
      input.input.installationId,
      input.input.devicePublicKey,
      input.input.state,
      input.codeHash,
      input.input.redirectUri,
      input.input.hardwareHash,
      String(input.input.hardwareHashSaltVersion),
      input.input.appVersion,
      input.input.reason,
      String(input.input.budgetUsd),
      input.input.model,
      input.input.issueNonce,
      input.input.signedAt,
    ].join('\n'),
  );
}

function discordStateUnknownResponse(c: Context<BrokerEnv>): Response {
  return publicErrorResponse(c, 410, {
    code: 'challenge_expired',
    class: 'retryable',
    subcode: 'discord_oauth_state_unknown',
    retryAfterMs: 0,
    message: 'Discord OAuth session was not found or expired',
    entitlement: null,
  });
}

function discordSessionExpiredResponse(c: Context<BrokerEnv>): Response {
  return publicErrorResponse(c, 410, {
    code: 'challenge_expired',
    class: 'retryable',
    subcode: 'discord_oauth_session_expired',
    retryAfterMs: 0,
    message: 'Discord OAuth session has expired and must be restarted',
    entitlement: null,
  });
}

function discordOAuthFailedResponse(c: Context<BrokerEnv>): Response {
  return publicErrorResponse(c, 410, {
    code: 'challenge_expired',
    class: 'retryable',
    subcode: 'discord_oauth_failed',
    retryAfterMs: 0,
    message: 'Discord OAuth verification failed; restart Discord OAuth onboarding',
    entitlement: null,
  });
}

function discordSessionTerminalResponse(
  c: Context<BrokerEnv>,
  status: string,
): Response {
  return publicErrorResponse(c, 409, {
    code: 'challenge_invalid',
    class: 'security_fail',
    subcode: `discord_oauth_session_${status}`,
    message: 'Discord OAuth session can no longer issue a managed key',
    entitlement: null,
  });
}

function discordSessionAlreadyProcessingResponse(c: Context<BrokerEnv>): Response {
  return publicErrorResponse(c, 409, {
    code: 'trial_unavailable',
    class: 'retryable',
    subcode: 'discord_oauth_session_processing',
    message: 'Discord OAuth session is already processing',
    entitlement: null,
  });
}

function discordSessionBindingMismatchResponse(c: Context<BrokerEnv>): Response {
  return publicErrorResponse(c, 409, {
    code: 'trial_not_eligible',
    class: 'security_fail',
    subcode: 'discord_session_binding_mismatch',
    message: 'Discord OAuth session binding does not match the issue request',
    entitlement: null,
  });
}

function discordHardwareSaltMismatchResponse(c: Context<BrokerEnv>): Response {
  return publicErrorResponse(c, 409, {
    code: 'trial_not_eligible',
    class: 'terminal',
    subcode: 'hardware_salt_mismatch',
    message: 'hardware_hash_salt_version does not match the pending Discord OAuth session',
    entitlement: null,
  });
}

function discordSignatureSkewResponse(c: Context<BrokerEnv>): Response {
  return publicErrorResponse(c, 401, {
    code: 'challenge_invalid',
    class: 'security_fail',
    subcode: 'timestamp_skew',
    message: 'signed_at must be within ±60 seconds of broker time',
    entitlement: null,
  });
}

function discordSignatureMismatchResponse(c: Context<BrokerEnv>): Response {
  return publicErrorResponse(c, 401, {
    code: 'challenge_invalid',
    class: 'security_fail',
    subcode: 'signature_mismatch',
    message: 'signature verification failed for the registered device_public_key',
    entitlement: null,
  });
}

function discordEligibilityErrorResponse(
  c: Context<BrokerEnv>,
  subcode:
    | 'discord_email_unverified'
    | 'discord_account_too_new'
    | 'discord_invalid_snowflake',
  message: string,
): Response {
  return publicErrorResponse(c, 409, {
    code: 'trial_not_eligible',
    class: 'terminal',
    subcode,
    message,
    entitlement: null,
  });
}

async function resolveRequestEventIpMatchForPendingLimit(
  db: D1Database,
  context: {
    endpoint: string;
    now: Date;
    ip: string | null;
    installationId: string | null;
    networkIdentitySecrets?: NetworkIdentitySecrets | null;
  },
  windowStart: Date,
): Promise<{ predicate: string; binds: string[] } | null> {
  return resolveBrokerRequestEventIpMatch(db, {
    endpoint: context.endpoint,
    now: context.now,
    ip: context.ip,
    installationId: context.installationId,
    hardwareHash: null,
    networkIdentitySecrets: context.networkIdentitySecrets ?? null,
  }, windowStart);
}

async function checkPendingDiscordOAuthIpLimit(
  db: D1Database,
  context: {
    endpoint: string;
    now: Date;
    ip: string | null;
    installationId: string | null;
    networkIdentitySecrets?: NetworkIdentitySecrets | null;
  },
  pendingControls: BrokerPendingDiscordOAuthSessionsConfig,
): Promise<((c: Context<BrokerEnv>) => Response) | null> {
  if (!context.ip) {
    return null;
  }

  const windowStart = new Date(
    context.now.getTime() - pendingControls.windowMinutes * 60_000,
  );
  const match = await resolveRequestEventIpMatchForPendingLimit(
    db,
    context,
    windowStart,
  );
  if (!match) {
    return null;
  }
  const ipStartCount = await db
    .prepare(
      `SELECT COUNT(*) AS count
         FROM broker_request_events
        WHERE endpoint = ?
          AND (${match.predicate})
          AND observed_at >= ?`,
    )
    .bind(context.endpoint, ...match.binds, windowStart.toISOString())
    .first<{ count: number }>();

  if (Number(ipStartCount?.count ?? 0) > pendingControls.maxPerIp) {
    return (c: Context<BrokerEnv>) =>
      publicErrorResponse(c, 429, {
        code: 'rate_limited',
        class: 'retryable',
        subcode: 'pending_discord_oauth_ip_limit',
        retryAfterMs: pendingControls.windowMinutes * 60_000,
        message: 'pending Discord OAuth session limit exceeded for client IP',
        entitlement: null,
      });
  }

  return null;
}

async function insertPendingDiscordOAuthSession(
  db: D1Database,
  input: {
    stateHash: string;
    installationId: string;
    devicePublicKey: string;
    redirectUri: string;
    pkceCodeVerifier: string;
    issueNonceHash: string;
    fingerprintSaltVersion: number;
    nowIso: string;
    expiresAt: string;
    maxPendingPerInstallation: number;
  },
): Promise<boolean> {
  const result = await db
    .prepare(
      `INSERT INTO discord_oauth_sessions (
          state_hash,
          installation_id,
          device_public_key,
          redirect_uri,
          pkce_code_verifier,
          issue_nonce_hash,
          fingerprint_salt_version,
          status,
          created_at,
          expires_at
        )
        SELECT ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?
         WHERE (
           SELECT COUNT(*)
             FROM discord_oauth_sessions
            WHERE installation_id = ?
              AND status = 'pending'
              AND expires_at > ?
         ) < ? AND ${existingOrNewInstallationBindingSql}`,
    )
    .bind(
      input.stateHash,
      input.installationId,
      input.devicePublicKey,
      input.redirectUri,
      input.pkceCodeVerifier,
      input.issueNonceHash,
      input.fingerprintSaltVersion,
      input.nowIso,
      input.expiresAt,
      input.installationId,
      input.nowIso,
      input.maxPendingPerInstallation,
      ...existingOrNewInstallationBindingParameters(input.installationId, input.devicePublicKey),
    )
    .run();

  return Number(result.meta.changes ?? 0) === 1;
}

function pendingInstallationLimitResponse(
  c: Context<BrokerEnv>,
  pendingControls: BrokerPendingDiscordOAuthSessionsConfig,
): Response {
  return publicErrorResponse(c, 429, {
    code: 'rate_limited',
    class: 'retryable',
    subcode: 'pending_discord_oauth_installation_limit',
    retryAfterMs: pendingControls.windowMinutes * 60_000,
    message: 'pending Discord OAuth session limit exceeded for installation_id',
    entitlement: null,
  });
}

function invalidRequestBodyResponse(
  c: Context<BrokerEnv>,
  reason: 'invalid_json' | 'not_object',
): Response {
  return invalidRequestResponse(
    c,
    reason === 'invalid_json'
      ? 'request body must be valid JSON'
      : 'request body must be a JSON object',
  );
}

function invalidRequestResponse(
  c: Context<BrokerEnv>,
  message: string,
): Response {
  return publicErrorResponse(c, 400, {
    code: 'invalid_request',
    class: 'terminal',
    message,
    entitlement: null,
  });
}
