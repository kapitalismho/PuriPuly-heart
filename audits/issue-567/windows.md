# #567 — Windows client crypto and storage

**Finding:** Both ML-DSA variants work with the pinned Windows Python crypto wheel, including restoration from a 32-byte seed. Neither variant's encoded public key fits in the current Windows keyring record. A versioned seed-and-binding record does fit and survived a fresh process. This removes the storage-size obstacle, not the need for a Broker-approved migration. ML-DSA-44 had smaller proofs and lower steady-state median costs than ML-DSA-65 on this machine. Windows results alone do not select a variant or authorize a default change.

## Runtime and method

- Source checkout `032d0d32f14c8e2070663af7034e9504ebbeb574`; Windows 11 Education x64, build 26300; AMD Ryzen 7 9800X3D, 8 cores / 16 logical processors. Isolated `uv run --isolated --no-project` environment with CPython 3.14.10 x64 (MSC 1944), `cryptography==50.0.2`, `keyring==25.7.0`, `pywin32-ctypes==0.2.3`, and HTTPX 0.28.1, matching the relevant project lock versions. The `cryptography` wheel reported OpenSSL **4.0.3**; Python `ssl` separately reported OpenSSL **3.5.9**. These are source-process results, not packaged artifact or TLS-negotiation evidence.
- Crypto timing used `perf_counter_ns` around one Python API operation at a time. Per algorithm and operation: 10 initial samples, each in a separate fresh interpreter whose first crypto operation was generating that algorithm's key; 1,000 subsequent samples (500 each in two of those processes). Algorithms were interleaved in a fixed shuffled order across rounds, with one child running at a time. The first serialize, restore, sign and verify calls follow generation in the same process; they do not each independently include backend startup. OS scheduling was not controlled. Timings exclude child launch, the clock-independent assertions, Credential Manager, message assembly, base64url/JSON, and network. Sub-microsecond values are timer-scale, not useful for relative comparisons.
- Each run signed the current [`/v1/puri/token` canonical message](../../src/puripuly_heart/core/managed_identity.py) as reconstructed by the [Broker](../../services/broker/src/puri-token.ts): UTF-8 lines `puripuly-heart:puri-token:v1`, `POST`, `/v1/puri/token`, `puripuly-agent-relay`, installation UUID, unpadded base64url raw public key, app version, millisecond UTC `signed_at`, and unpadded base64url nonce, with no trailing newline. Shared inputs: `018f995a-8400-7000-8000-000000000001`, `2.13.0`, `2026-12-04T12:00:00.123Z`, and nonce bytes `00` through `1f` (inclusive). The public key line changes to the actual public key for each trial; the route/shape and other fields do not change. Independently checked all three message builders against the app's canonical join; the Ed25519 body and trial-status signature also matched the actual signing methods. JSON used `signature_alg` values `ed25519`, `ml-dsa-44`, `ml-dsa-65`; the latter two are experimental identifiers and are not accepted by the current Broker. ML-DSA used `sign`/`verify`, pure mode with explicit `b""` context, not external μ or a prehash.
- Fresh measurements checked that each 32-byte seed restored the same raw public key and that the signature verified after raw public import. Each child also rejected an altered message, a different same-algorithm key, a truncated signature, and a signature from a different family. ML-DSA rejected a nonempty wrong context and accepted the default context as equivalent to the explicit empty context. These are local signature checks, not authorization or replay tests.

## Windows crypto timings

Microseconds, `min / p50 / p95 / max`, nearest-rank p95. With 10 initial samples, p95 equals the observed maximum and is not a cold-tail estimate. Export columns are calls on an existing object; restore includes seed import, public derivation and raw public export. Verify uses an already imported public key and a valid signature on the matching token message.

| Algorithm | Operation | Initial (n=10) | Subsequent (n=1,000) |
| --- | --- | ---: | ---: |
| Ed25519 | Key generation | 1687.6 / 1749.7 / 2320.5 / 2320.5 | 17.4 / 17.6 / 17.8 / 33.9 |
| | Seed export | 5.8 / 6.3 / 9.5 / 9.5 | 0.4 / 0.5 / 0.6 / 3.2 |
| | Raw public export | 1.6 / 1.8 / 3.1 / 3.1 | 0.3 / 0.4 / 0.4 / 1.3 |
| | Restore seed + derive/export public | 30.2 / 31.35 / 58.3 / 58.3 | 18.7 / 19.0 / 19.2 / 48.2 |
| | Raw public import | 1.9 / 2.0 / 3.6 / 3.6 | 0.8 / 1.0 / 1.0 / 2.4 |
| | Sign | 132.5 / 136.4 / 256.4 / 256.4 | 17.8 / 18.1 / 18.2 / 26.1 |
| | Verify | 54.5 / 55.1 / 108.1 / 108.1 | 48.7 / 49.3 / 51.1 / 93.8 |
| ML-DSA-44 | Key generation | 20554.8 / 21155.25 / 22178.4 / 22178.4 | 66.4 / 68.2 / 83.7 / 269.8 |
| | Seed export | 3.2 / 3.5 / 6.5 / 6.5 | <0.1 / 0.1 / 0.3 / 1.5 |
| | Raw public export | 1.5 / 1.65 / 3.1 / 3.1 | 0.2 / 0.3 / 0.6 / 2.6 |
| | Restore seed + derive/export public | 88.8 / 91.6 / 181.6 / 181.6 | 70.7 / 72.1 / 88.3 / 175.4 |
| | Raw public import | 6.7 / 6.8 / 13.3 / 13.3 | 4.0 / 4.2 / 5.4 / 59.4 |
| | Sign | 269.7 / 456.15 / 770.0 / 770.0 | 155.1 / 303.6 / 1027.1 / 2280.2 |
| | Verify | 86.4 / 87.15 / 87.7 / 87.7 | 79.1 / 80.2 / 90.8 / 189.6 |
| ML-DSA-65 | Key generation | 20686.0 / 21206.55 / 22540.5 / 22540.5 | 118.4 / 121.0 / 132.7 / 263.2 |
| | Seed export | 3.4 / 3.8 / 4.1 / 4.1 | <0.1 / 0.1 / 0.5 / 18.4 |
| | Raw public export | 1.5 / 1.6 / 2.5 / 2.5 | 0.2 / 0.3 / 1.0 / 5.3 |
| | Restore seed + derive/export public | 141.6 / 145.4 / 148.0 / 148.0 | 113.4 / 117.1 / 128.7 / 306.7 |
| | Raw public import | 6.8 / 6.9 / 7.1 / 7.1 | 5.1 / 5.3 / 5.9 / 18.0 |
| | Sign | 345.2 / 468.85 / 2602.7 / 2602.7 | 225.3 / 523.75 / 1435.3 / 4144.1 |
| | Verify | 126.4 / 127.9 / 142.6 / 142.6 | 119.5 / 121.7 / 131.2 / 250.6 |

The largest local differences were the roughly 21 ms first ML-DSA key generation (versus 1.75 ms median for Ed25519) and the warm signing tail (1.03/1.44 ms p95 for ML-DSA-44/65 versus 0.018 ms). First generation includes any lazy backend initialization; these data do not separate it. These operations occur at setup or token refresh, not per audio chunk. No claim about app latency, CPU under load, translation throughput, or GPU cost follows from this run.

## Encoded proof cost on the client

Used `httpx.Client.build_request(..., json=request)` without sending, the same JSON serialization boundary as the [token owner's transport](../../src/puripuly_heart/app/adapters/_agent_relay_http.py). Numbers below exclude transport framing. The prototype trial status used the current two-line `installation_id + "\n" + timestamp` payload (61 bytes for all variants), and the same header names as the current [trial endpoint](../../services/broker/src/trial-handshake.ts).

| Quantity | Ed25519 | ML-DSA-44 | ML-DSA-65 |
| --- | ---: | ---: | ---: |
| Secret seed, raw / base64url bytes | 32 / 43 | 32 / 43 | 32 / 43 |
| Public key, raw / base64url bytes | 32 / 43 | 1312 / 1750 | 1952 / 2603 |
| Signature, raw / base64url bytes | 64 / 86 | 2420 / 3227 | 3309 / 4412 |
| Canonical token message (bytes) | 226 | 1933 | 2786 |
| Token JSON request bytes (`Content-Length`) | 367 | 5217 | 7255 |
| Trial `X-Puripuly-Signature` value / HTTP/1-style line bytes | 86 / 110 | 3227 / 3251 | 4412 / 4436 |
| Trial `X-Puripuly-Timestamp` value / HTTP/1-style line bytes | 24 / 48 | 24 / 48 | 24 / 48 |
| Public text / signature text / JSON body, shallow Python bytes | 84 / 127 / 400 | 1791 / 3268 / 5250 | 2644 / 4453 / 7288 |

The actual encoded ML-DSA fixtures exceed the current 4,096-byte token body cap by 1,121 and 3,159 bytes respectively, before any future protocol fields. The current trial endpoint also expects a 64-byte Ed25519 signature; client header construction does not establish transit through Worker ingress, proxies or Broker validation. Python sizes are `sys.getsizeof` for those three objects only, not native key state, allocator peak/RSS, filesystem overhead, or total app memory. This probe made no Broker/Relay request and did not measure Worker interoperability, server CPU, TLS or network latency.

## Real Windows SecretStore boundary

The app's [SecretStore factory](../../src/puripuly_heart/app/wiring/wiring_secrets_factory.py) was called with its keyring backend, a disposable config path and a unique randomized service prefix for the synthetic entries. It returned the real `KeyringSecretStore`; `keyring` selected `keyring.backends.Windows.WinVaultKeyring`, using Generic Credentials through `pywin32-ctypes` with persistence value 3 (`CRED_PERSIST_ENTERPRISE`). No product service or entry, settings file, app host, provider, telemetry or discovery path was used. Independently read only the owned targets with native `CredRead`; raw blobs matched UTF-16LE with no extra bytes. This checks process restart on this workstation, not logoff, vault roaming, OS reboot, or another user profile.

- ASCII boundary controls: 1,279 chars (2,558 bytes) and 1,280 chars (2,560 bytes) round-tripped; 1,281 chars (2,562 bytes) raised `CredWrite` Win32 error **1783** and left no credential. Ed25519's encoded public key round-tripped as an 86-byte credential blob. The actual ML-DSA-44 (3,500 bytes) and ML-DSA-65 (5,206 bytes) encoded public-key writes both raised the same error and left no credential. The current Ed25519 private/public/binding blobs measured 86 bytes each (258 payload bytes across three entries, not accounting for vault metadata or any copies).
- The prototype `pph-id:2:<alg>:<seed-base64url>:<binding-base64url>` record measured 104 ASCII chars / 208 native blob bytes for Ed25519 and 106 / 212 for either ML-DSA variant. The app factory and native backend stored these records; the prototype validator, not production, restored them. One fresh interpreter per algorithm read its previously written secret, derived the same public key (checked against a separately passed public-key SHA-256, not a separately passed seed), signed the token fixture and verified with a raw imported public key.
- The first record load and 30 subsequent record loads measured from immediately before `SecretStore.get` to return after parsing, derivation and the two fingerprint checks. Factory creation, signing, verification and process startup are excluded; the first record load in each interpreter was also its first crypto operation, but not its first keyring access (the factory probes migration keys within the same isolated service).

| Algorithm | First (one sample), μs | Subsequent min / p50 / p95 / max (n=30), μs |
| --- | ---: | ---: |
| Ed25519 | 838.5 | 160.0 / 164.25 / 184.8 / 211.9 |
| ML-DSA-44 | 11772.5 | 228.2 / 229.95 / 250.1 / 270.3 |
| ML-DSA-65 | 11720.2 | 273.2 / 277.95 / 288.5 / 312.1 |

- Rejected with the stored value left unchanged: malformed alphabet, short seed, a correctly encoded substitute 32-byte seed with the original binding, known-algorithm swap, unknown algorithm, unknown record version, oversized record, incorrect installation ID, missing record, and a replacement seed **plus recomputed local binding** when compared to the independent expected public key. The latter **did** pass the local consistency check in isolation: an unkeyed local digest is not proof against an actor able to rewrite the whole record.
- With the **unchanged** Ed25519 identity loader using three synthetic legacy entries, a valid existing ID/public key loaded and kept a synthetic managed credential. A same-length substituted private seed resulted in `managed identity binding requires recovery`; no provisioning/persistence call, installation reset or credential clearing occurred. The settings-state port was controlled and carried a valid existing UUID throughout; this did not exercise real app settings migration.
- Updating even one keyring entry left the old value under `username@service`, while the new value read back from the primary target. App `delete` removed both. Both storage runs cleaned their exclusively owned names in `finally`; separate child interpreters confirmed native primary and compound target absence (22 services for size/overwrite checks and 15 for restart/recovery checks). This verifies logical deletion, not forensic erasure.

The preliminary minimal environment lacked `requests`; its app import was corrected by including the locked transport dependency. An initial timing attempt exceeded its 25 s bound and supplied no distributions; the narrower benchmark completed (30 fresh processes and 6 warm batches). The first storage limit run passed size/boundary checks and cleanup but its restart child used a backend object type instead of the public API class for raw import. Fresh restart and rejection checks above are from the corrected run, which used `*PublicKey.from_public_bytes` and a new synthetic service prefix.

## Storage and rollout recommendation if adoption is approved

Store only the 32-byte seed plus bounded, explicit version and algorithm metadata and a consistency fingerprint. Parse the record strictly before crypto: cap text length (tested at 128 ASCII characters), recognize only supported version/algorithm pairs, require canonical unpadded base64url of exactly 32 decoded seed bytes, derive the public key with the corresponding class, and check a version/domain-separated digest over algorithm, installation ID and derived raw public key. The tested binding was base64url(SHA-256(`puripuly-heart:managed-identity-storage:v2\n` + algorithm + LF + installation ID + LF + raw public bytes)). When available, check independently trusted binding metadata too; Broker's authenticated algorithm/public-key binding remains authoritative. Missing, corrupt or unsupported material on a known installation requires recovery, not automatic key regeneration or a downgrade.

Keep legacy Ed25519 data readable under its existing format. Stage the replacement under a distinct immutable credential slot, retaining the installation ID and managed-credential references. Read back and verify the staged seed before sending any transition. Do not use the current replacement/regeneration path for this; it creates a new installation ID and clears managed credentials/state. Do not use overwrites to retire a secret: the native keyring's compound copy can retain the previous value. Use app deletion and check both targets when policy authorizes retirement.

Design an idempotent Broker transition that authenticates the original installation and possession of both keys, binds the algorithm/version and replacement public key with replay/freshness protection, and can reconcile an interrupted commit using the same staged identity. Keep old-key and stage records until the authoritative outcome can be recovered; once committed, capability, signature or local persistence failure must not authorize ordinary Ed25519 proofs. Recovery after missing staged material, old-client behavior, and legacy retirement need an explicit owner-approved policy. This probe does not establish cross-system crash consistency or migrate any record. Token, trial and managed issuance proofs and their Broker bindings need coherent versioning; fixing the token sign call or the Windows blob alone cannot provide authenticated continuity.
