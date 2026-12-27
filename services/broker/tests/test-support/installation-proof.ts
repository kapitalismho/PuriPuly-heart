import { sha256Base64Url } from './hash';

const encoder = new TextEncoder();

export type InstallationProofAlgorithm = 'ed25519' | 'ml-dsa-44';

export interface DeviceKeyPair {
  algorithm: InstallationProofAlgorithm;
  privateKey: CryptoKey;
  devicePublicKey: string;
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
      '/v1/providers/openrouter/discord/issue',
      await canonicalDiscordIssuePayload(input),
    ),
  };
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
  path: string,
  payload: string,
): Promise<string> {
  const algorithm = privateKey.algorithm.name;
  const message = algorithm === 'ML-DSA-44'
    ? ['puripuly-heart:installation-proof:v2', 'ml-dsa-44', 'POST', path, payload].join('\n')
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
