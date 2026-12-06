import { sha256Base64Url } from './hash';

const encoder = new TextEncoder();

export type InstallationProofAlgorithm = 'ed25519' | 'ml-dsa-44';

export interface DeviceKeyPair {
  algorithm: InstallationProofAlgorithm;
  privateKey: CryptoKey;
  devicePublicKey: string;
}

export interface SignedVerifyRequestInput {
  installation_id: string;
  device_public_key: string;
  challenge: string;
  challenge_expires_at: string;
  hardware_hash: string;
  app_version: string;
  signed_at: string;
}

export interface SignedStatusRequestInput {
  installation_id: string;
  timestamp: string;
}

export interface SignedIssueRequestInput {
  installation_id: string;
  device_public_key: string;
  release_token: string;
  hardware_hash: string;
  reason: string;
  budget_usd: number;
  model: string;
  signed_at: string;
}

export interface SignedDiscordIssueRequestInput {
  installation_id: string;
  device_public_key: string;
  state: string;
  code: string;
  redirect_uri: string;
  hardware_hash: string;
  hardware_hash_salt_version: number;
  app_version: string;
  reason: string;
  budget_usd: number;
  model: string;
  issue_nonce: string;
  signed_at: string;
}

export async function createDeviceKeyPair(
  algorithm: InstallationProofAlgorithm = 'ml-dsa-44',
): Promise<DeviceKeyPair> {
  const isMl = algorithm === 'ml-dsa-44';
  const keyPair = await crypto.subtle.generateKey(
    isMl ? 'ML-DSA-44' : 'Ed25519', true, ['sign', 'verify'],
  ) as CryptoKeyPair;
  const rawPublicKey = await crypto.subtle.exportKey(
    isMl ? 'raw-public' as 'raw' : 'raw', keyPair.publicKey,
  );

  return {
    algorithm,
    privateKey: keyPair.privateKey,
    devicePublicKey: (isMl ? 'ml-dsa-44:' : '') + encodeBase64Url(new Uint8Array(rawPublicKey)),
  };
}

export async function signCanonicalVerifyRequest(
  privateKey: CryptoKey,
  input: SignedVerifyRequestInput,
): Promise<SignedVerifyRequestInput & { signature: string }> {
  return {
    ...input,
    signature: await signPayload(privateKey, 'POST', '/v1/trial/challenge/verify', canonicalVerifyPayload(input)),
  };
}

export async function signNonCanonicalVerifyRequest(
  privateKey: CryptoKey,
  input: SignedVerifyRequestInput,
): Promise<SignedVerifyRequestInput & { signature: string }> {
  return {
    ...input,
    signature: await signPayload(privateKey, 'POST', '/v1/trial/challenge/verify', nonCanonicalVerifyPayload(input)),
  };
}

export async function signCanonicalStatusRequest(
  privateKey: CryptoKey,
  input: SignedStatusRequestInput,
): Promise<SignedStatusRequestInput & { signature: string }> {
  return {
    ...input,
    signature: await signPayload(privateKey, 'GET', '/v1/trial/status', canonicalStatusPayload(input)),
  };
}

export async function signNonCanonicalStatusRequest(
  privateKey: CryptoKey,
  input: SignedStatusRequestInput,
): Promise<SignedStatusRequestInput & { signature: string }> {
  return {
    ...input,
    signature: await signPayload(privateKey, 'GET', '/v1/trial/status', nonCanonicalStatusPayload(input)),
  };
}

export async function signCanonicalIssueRequest(
  privateKey: CryptoKey,
  input: SignedIssueRequestInput,
): Promise<SignedIssueRequestInput & { signature: string }> {
  return {
    ...input,
    signature: await signPayload(privateKey, 'POST', '/v1/providers/openrouter/issue', canonicalIssuePayload(input)),
  };
}

export async function signCanonicalDiscordIssueRequest(
  privateKey: CryptoKey,
  input: SignedDiscordIssueRequestInput,
): Promise<
  SignedDiscordIssueRequestInput & {
    signature_alg: InstallationProofAlgorithm;
    signature: string;
  }
> {
  return {
    ...input,
    signature_alg: privateKey.algorithm.name.toLowerCase() as InstallationProofAlgorithm,
    signature: await signPayload(
      privateKey,
      'POST',
      '/v1/providers/openrouter/discord/issue',
      await canonicalDiscordIssuePayload(input),
    ),
  };
}

export async function signNonCanonicalIssueRequest(
  privateKey: CryptoKey,
  input: SignedIssueRequestInput,
): Promise<SignedIssueRequestInput & { signature: string }> {
  return {
    ...input,
    signature: await signPayload(privateKey, 'POST', '/v1/providers/openrouter/issue', nonCanonicalIssuePayload(input)),
  };
}

function canonicalVerifyPayload(input: SignedVerifyRequestInput): string {
  return [
    input.installation_id,
    input.device_public_key,
    input.challenge,
    input.challenge_expires_at,
    input.hardware_hash,
    input.app_version,
    input.signed_at,
  ].join('\n');
}

function nonCanonicalVerifyPayload(input: SignedVerifyRequestInput): string {
  return [
    input.challenge,
    input.installation_id,
    input.device_public_key,
    input.challenge_expires_at,
    input.hardware_hash,
    input.app_version,
    input.signed_at,
  ].join('\n');
}

function canonicalStatusPayload(input: SignedStatusRequestInput): string {
  return [input.installation_id, input.timestamp].join('\n');
}

function nonCanonicalStatusPayload(input: SignedStatusRequestInput): string {
  return [input.timestamp, input.installation_id].join('\n');
}

function canonicalIssuePayload(input: SignedIssueRequestInput): string {
  return [
    input.installation_id,
    input.device_public_key,
    input.release_token,
    input.hardware_hash,
    input.reason,
    String(input.budget_usd),
    input.model,
    input.signed_at,
  ].join('\n');
}

function nonCanonicalIssuePayload(input: SignedIssueRequestInput): string {
  return [
    input.release_token,
    input.installation_id,
    input.device_public_key,
    input.hardware_hash,
    input.reason,
    String(input.budget_usd),
    input.model,
    input.signed_at,
  ].join('\n');
}

async function canonicalDiscordIssuePayload(
  input: SignedDiscordIssueRequestInput,
): Promise<string> {
  return [
    'POST',
    '/v1/providers/openrouter/discord/issue',
    input.installation_id,
    input.device_public_key,
    input.state,
    await sha256Base64Url(input.code),
    input.redirect_uri,
    input.hardware_hash,
    String(input.hardware_hash_salt_version),
    input.app_version,
    input.reason,
    String(input.budget_usd),
    input.model,
    input.issue_nonce,
    input.signed_at,
  ].join('\n');
}

async function signPayload(
  privateKey: CryptoKey,
  method: 'GET' | 'POST',
  path: string,
  payload: string,
): Promise<string> {
  const algorithm = privateKey.algorithm.name;
  const message = algorithm === 'ML-DSA-44'
    ? ['puripuly-heart:installation-proof:v2', 'ml-dsa-44', method, path, payload].join('\n')
    : payload;
  const signature = await crypto.subtle.sign(
    algorithm,
    privateKey,
    encoder.encode(message),
  );
  return encodeBase64Url(new Uint8Array(signature));
}

export function encodeBase64Url(bytes: Uint8Array): string {
  const binary = Array.from(bytes, (value) => String.fromCharCode(value)).join('');
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/u, '');
}
