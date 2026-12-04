# Cloudflare-hosted signature verification — #567, R1

The hosted Workers runtime verified Windows Python signatures for both ML-DSA variants **only with `webcrypto_modern_algorithms` enabled**. This was an anonymous [Workers Playground](https://developers.cloudflare.com/workers/playground/) preview, not a Node/emulator run, an account deployment, or a request to the production Broker. No production code, bindings, private keys, or tokens were uploaded.

## Interoperability

On December 4, 2026, Python 3.14 on Windows, `cryptography==50.0.2`, generated three ephemeral keys, signed and locally verified each message. The preview received only public test data. Two previews used the [Broker compatibility date](../../services/broker/wrangler.jsonc) `2026-04-08`: one explicitly set `compatibility_flags: []`, the other set only `webcrypto_modern_algorithms`. Each ran the same ES module. The Playground HTTP tab returned the following results from native `crypto.subtle.importKey(format, bytes, {name}, false, ['verify'])` and `crypto.subtle.verify({name}, key, signature, bytes)`:

| Web Crypto name | Flag off | Flag on |
| --- | --- | --- |
| `Ed25519` | `raw`, `spki` pass; `raw-public` unsupported | `raw`, `raw-public`, `spki` pass |
| `ML-DSA-44` | All three formats unsupported | `raw-public`, `spki` pass; `raw` unsupported |
| `ML-DSA-65` | All three formats unsupported | `raw-public`, `spki` pass; `raw` unsupported |

“Pass” means `true` on the exact bytes **and `false` after flipping bit 0 of the first byte**; unsupported returned `NotSupportedError`. `raw-public` takes the decoded raw public key, not DER; `spki` used a separate DER SubjectPublicKeyInfo encoding of the same public key. Signature and raw public key were transmitted as unpadded base64url. ML-DSA was pure `private_key.sign(message)`, default empty context, **not** a prehash/external-mu signature. Workers' [modern Web Crypto API](https://developers.cloudflare.com/workers/runtime-apis/web-crypto/#modern-algorithms) follows an evolving draft.

To reproduce the verification, generate a fresh key for each algorithm. Join these ASCII fields by one LF with no trailing LF, substituting that key's base64url text: `puripuly-heart:puri-token:v1`, `POST`, `/v1/puri/token`, `puripuly-agent-relay`, `00000000-0000-7000-8000-000000000567`, public key, `2.13.0`, `2026-12-04T00:00:00.000Z`, `AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8`. Reconstruct the byte string in the Worker using `TextEncoder`, rather than forwarding a Python digest. Exact signed lengths were 226, 1,933 and 2,786 bytes respectively. This exercises the [v1 transcript layout](../../services/broker/src/puri-token.ts), **not** a proposed migration format; the v1 transcript does not bind a variant tag. The synthetic timestamp was fixed deliberately: this verifier does not authorize installations or mint tokens.

## Hosted transport, not Worker CPU

A separate preview with the flag on received seven-field, compact UTF-8 JSON proof bodies as actual same-origin browser POSTs. One handler read the whole body and returned `ok`; the other also parsed it, reconstructed the transcript, imported the key and checked the signature before returning `ok`. The client timed `fetch` to consuming the response text, six successful pairs per variant, rotating order across variants and alternating which handler went first. A GET separately sent the signature in `X-Puripuly-Signature` with `X-Puripuly-Timestamp`; the Worker reported the complete value length for all three. This tests header carriage, not the trial-status signature transcript.

| Variant | POST body bytes | Header value bytes | Read-body RTT ms, median (range) | Verify RTT ms, median (range) |
| --- | ---: | ---: | ---: | ---: |
| Ed25519 | 367 | 86 | 25.15 (23.3–29.5) | 25.85 (23.5–28.7) |
| ML-DSA-44 | 5,217 | 3,227 | 25.70 (23.7–27.3) | 27.10 (25.6–30.1) |
| ML-DSA-65 | 7,255 | 4,412 | 24.95 (24.3–27.4) | 25.05 (23.1–30.0) |

These are preview-path round trips on one connection environment, not isolated network transit, Worker CPU, an increase per signature, or end-to-end production auth. An initial pass displayed a result in the preview, but its console did not expose the full sample set; the table uses only the completed repeat, read back through the preview HTTP tab. No D1, rate limiting, nonce consumption or production Worker telemetry here; see the [local Broker exchange](broker.md) for the actual handler boundary. Larger signatures passed this edge, not every user's proxy. No preview was deployed or shared; the temporary input and browser tab were removed.
