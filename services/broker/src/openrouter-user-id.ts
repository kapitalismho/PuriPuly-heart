import type { ManagedIssueSource } from './managed-issuance';

const OPENROUTER_USER_ID_VERSION = 'v1';
const OPENROUTER_USER_ID_PREFIX = `ph-or-user-${OPENROUTER_USER_ID_VERSION}_`;
const OPENROUTER_USER_ID_PAYLOAD_PREFIX =
  `puripuly-heart:openrouter-user:${OPENROUTER_USER_ID_VERSION}`;

export interface DeriveManagedOpenRouterUserIdInput {
  issueSource: ManagedIssueSource;
  subjectRef: string;
  secret: string;
}

export async function deriveManagedOpenRouterUserId(
  input: DeriveManagedOpenRouterUserIdInput,
): Promise<string | null> {
  const normalizedSubject = normalizeOpenRouterUserSubject(input);
  const normalizedSecret = input.secret.trim();

  if (!normalizedSubject || !normalizedSecret) {
    return null;
  }

  const encoder = new TextEncoder();
  const key = await crypto.subtle.importKey(
    'raw',
    encoder.encode(normalizedSecret),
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
    encoder.encode(`${OPENROUTER_USER_ID_PAYLOAD_PREFIX}\n${normalizedSubject}`),
  );

  return `${OPENROUTER_USER_ID_PREFIX}${toBase64Url(signature)}`;
}

function normalizeOpenRouterUserSubject(
  input: DeriveManagedOpenRouterUserIdInput,
): string | null {
  if (input.issueSource === 'qq') {
    const normalizedSubjectRef = input.subjectRef.trim();
    return normalizedSubjectRef ? `qq\n${normalizedSubjectRef}` : null;
  }

  const normalizedSubjectRef = input.subjectRef.trim();
  return normalizedSubjectRef || null;
}

function toBase64Url(value: ArrayBuffer): string {
  let binary = '';

  for (const byte of new Uint8Array(value)) {
    binary += String.fromCharCode(byte);
  }

  return btoa(binary).replace(/\+/gu, '-').replace(/\//gu, '_').replace(/=+$/u, '');
}
