const BASE64URL_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';
const ML_DSA_44_KEY_PREFIX = 'ml-dsa-44:';
const encoder = new TextEncoder();

export type InstallationProofAlgorithm = 'ed25519' | 'ml-dsa-44';

export function canonicalBase64Url(value: string, byteLength: number): boolean {
  const bits = byteLength * 8;
  const length = Math.ceil(bits / 6);
  return value.length === length && !/[^A-Za-z0-9_-]/u.test(value) &&
    BASE64URL_ALPHABET.indexOf(value.charAt(length - 1)) % (1 << (length * 6 - bits)) === 0;
}

export function installationProofAlgorithm(key: string): InstallationProofAlgorithm | null {
  if (key.startsWith(ML_DSA_44_KEY_PREFIX)) {
    return canonicalBase64Url(key.slice(ML_DSA_44_KEY_PREFIX.length), 1312) ? 'ml-dsa-44' : null;
  }
  return key.length === 43 && !/[^A-Za-z0-9_-]/u.test(key) ? 'ed25519' : null;
}

export function validInstallationSignatureEncoding(signature: string): boolean {
  return canonicalBase64Url(signature, 64) || canonicalBase64Url(signature, 2420);
}

export function validInstallationSignature(key: string, signature: string): boolean {
  const algorithm = installationProofAlgorithm(key);
  return algorithm !== null && canonicalBase64Url(signature, algorithm === 'ed25519' ? 64 : 2420);
}

interface InstallationSignature {
  devicePublicKey: string;
  signature: string;
  payload: Uint8Array;
}

export function verifyInstallationSignature(
  input: InstallationSignature & { method: string; path: string },
): Promise<boolean> {
  return verifyProof(input, input);
}

export function verifyRawInstallationSignature(input: InstallationSignature): Promise<boolean> {
  return verifyProof(input);
}

async function verifyProof(
  input: InstallationSignature,
  route?: { method: string; path: string },
): Promise<boolean> {
  const algorithm = installationProofAlgorithm(input.devicePublicKey);
  if (!algorithm || !canonicalBase64Url(input.signature, algorithm === 'ed25519' ? 64 : 2420)) {
    return false;
  }
  const isLegacy = algorithm === 'ed25519';
  const name = isLegacy ? 'Ed25519' : 'ML-DSA-44';
  const encodedKey = isLegacy ? input.devicePublicKey : input.devicePublicKey.slice(ML_DSA_44_KEY_PREFIX.length);
  let payload = input.payload;
  if (!isLegacy && route) {
    const prefix = encoder.encode(
      `puripuly-heart:installation-proof:v2\nml-dsa-44\n${route.method}\n${route.path}\n`,
    );
    payload = new Uint8Array(prefix.length + input.payload.length);
    payload.set(prefix);
    payload.set(input.payload, prefix.length);
  }
  try {
    const publicKey = await crypto.subtle.importKey(
      isLegacy ? 'raw' : ('raw-public' as 'raw'),
      decodeBase64Url(encodedKey),
      { name },
      false,
      ['verify'],
    );
    return await crypto.subtle.verify(
      { name },
      publicKey,
      decodeBase64Url(input.signature),
      payload.buffer instanceof ArrayBuffer ? payload as Uint8Array<ArrayBuffer> : new Uint8Array(payload),
    );
  } catch {
    return false;
  }
}

export function isBase64Url(value: string, byteLength?: number): boolean {
  if (!/^[A-Za-z0-9_-]+$/u.test(value)) {
    return false;
  }

  try {
    const decoded = decodeBase64Url(value);
    return byteLength === undefined || decoded.length === byteLength;
  } catch {
    return false;
  }
}

function decodeBase64Url(value: string): Uint8Array<ArrayBuffer> {
  const padding = (4 - (value.length % 4 || 4)) % 4;
  const normalized = value.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat(padding);
  const binary = atob(normalized);
  const bytes = new Uint8Array(binary.length);

  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }

  return bytes;
}

export function encodeBase64Url(bytes: Uint8Array): string {
  const binary = Array.from(bytes, (value) => String.fromCharCode(value)).join('');
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/u, '');
}

export async function sha256Base64Url(value: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', encoder.encode(value));
  return encodeBase64Url(new Uint8Array(digest));
}

export function randomBase64Url(byteLength: number): string {
  const bytes = new Uint8Array(byteLength);
  crypto.getRandomValues(bytes);
  return encodeBase64Url(bytes);
}
