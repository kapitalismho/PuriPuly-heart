# Network lab: Hyperswarm across simulated NATs

Questions for the [owner design decisions of 2026-11-27](decision.md#owner-design-decisions-2026-11-27):

- Which NAT pairs connect directly, and how long does connecting or failing take?
- Does a participant relay work, and how?
- Does the 0.5 s heartbeat with about 1 s loss detection trigger on healthy but impaired links?
- How long does recovery take after an outage or a network change?

Added 2026-12-02 for [identity binding](decision.md#remaining-work-2026-12-01): what can someone who knows the topic, but is not in the instance, learn or receive? See [section 5](#5-an-outsider-who-knows-the-topic).

**Setup.** [patchbay 0.8.0](https://github.com/n0-computer/patchbay) built Linux network namespaces inside WSL2 Ubuntu 24.04 on the development PC. The [orchestrator](netlab/src/main.rs) built the routers and links, and [`netpeer.cjs`](netlab/netpeer.cjs) ran inside each simulated host. That probe ran the real `hyperswarm@4.17.2` / `hyperdht@6.36.0` / `dht-rpc@6.28.0` / `udx-native@1.22.2` stack, with `blind-relay@1.6.1` as a dependency of HyperDHT.

- **DHT:** a private DHT of one bootstrapper and four persistent nodes on public lab addresses. Nothing touched the public DHT.
- **Access links:** each peer host had a 10 ms one-way access link. The direct path between two peers is therefore about 20 ms one way.
- **Connections:** peers connected with `joinPeer` on deterministic keys.
- **Liveness traffic:** each side sent a numbered liveness message every 0.5 s over the Noise stream.
- **Clock:** all timestamps use `CLOCK_MONOTONIC`, shared by every namespace. WSL's wall clock ran about 10% slow during the session, so an earlier pass was discarded.

**NAT models** (patchbay presets):

| Name | Model | HyperDHT class |
|---|---|---|
| `open` | full cone | consistent |
| `moderate` | port-restricted cone; typical home router | consistent |
| `strict` | symmetric, random port per destination | randomized |
| `cgnat` | moderate home router behind ISP CGNAT | consistent |
| `cgnat_sym` | moderate home router behind symmetric CGNAT | randomized |

Raw logs are local only. [`netlab/summary.json`](netlab/summary.json) holds the summary that [`analyse.py`](netlab/analyse.py) produced.

## 1. Direct connection by NAT pair

The table shows time from process start to an open connection, in seconds, for two runs per pair. "fail" means no connection within 45 s.

| | open | moderate | strict | cgnat | cgnat_sym |
|---|---|---|---|---|---|
| **open** | 0.28, 0.28 | 0.28, 0.28 | 0.32, 0.32 | 0.28, 0.28 | 0.33, 0.32 |
| **moderate** | | 0.28, 0.28 | 0.88, 12.3 | 0.28, 0.28 | 0.47, 4.5 |
| **strict** | | | **fail** | 4.8, 13.2 | **fail** |
| **cgnat** | | | | 0.28, 0.28 | 0.44, 1.7 |
| **cgnat_sym** | | | | | **fail** |

- **Both randomized:** only these three pairs fail. Each failure is fast: the first `HOLEPUNCH_ABORTED` comes after 0.38–0.39 s. Hyperswarm then retried three times in 45 s with growing backoff.
- **Consistent to consistent:** about 0.28 s on this 20 ms lab path.
- **Randomized to consistent (not open):** the connection succeeds but slowly. It took 0.4–13 s here, and up to 21 s in the discarded pass. HyperDHT's random punching guesses ports and is limited to one at a time, at least 20 s apart (`randomPunchInterval`, `_randomPunchLimit = 1` in `hyperdht/index.js`).

## 2. Participant relay

In every variant, A and B could not connect directly (both randomized). The table shows how they were bridged.

| Variant | Relay path | A–B data first flowed | One-way delay | After the relay was killed |
|---|---|---|---|---|
| Built-in `relayThrough`, C **open** | HyperDHT blind relay on C, used after a forced holepunch failure | 8.0 s | 41.8 ms (direct pairs 21 ms) | transport closed after 13.2 s |
| Built-in `relayThrough`, C **moderate** | same | never in 240 s; relay pairings 12 requested, 0 matched | — | — |
| Same, A and B `cgnat_sym` | same | never in 240 s | — | — |
| No relay (control) | — | never | — | — |
| App forwarding, C and D **moderate** | A→C→B over existing links, also via D | 54.9 s (when A–C opened). A–D never opened, and B–D only after 301 s | 41.9 ms | no other path: 40 s+ silence |
| App forwarding, C **moderate**, D **open** | via D and via C | 0.71 s via D, 30.5 s via C | 41.7 ms | killing C: longest silence 0.52 s |

- **Built-in relay:** HyperDHT's `relayThrough` opens a **new** connection to the relay key. When the relay is behind any NAT, each randomized peer must random-punch to it. That attempt competes with its other punches under the one-at-a-time, 20 s limit, and it kept aborting. The built-in relay works only through a participant that peers can reach without random punching, i.e. an open/public one.
- **App forwarding:** forwarding over connections that already exist works, and adds one hop. It is available only once both randomized peers have reached the relay participant. In the 3–4 person runs, a randomized peer reached a moderate participant after 2.2 s, 37 s, 54.6 s and 165 s, and one such pair never connected in 300 s. A second relay path hid the loss of the first completely.

## 3. Heartbeat under impaired links

A–B ran for 120 s per condition, both `moderate`. Both hosts used patchbay's link presets. Results are per direction.

| Condition | One-way p50 | Longest gap between messages | Gaps > 1 s | Gaps > 2 s |
|---|---|---|---|---|
| base (10 ms) | 21 ms | 0.54 / 0.54 s | 0 / 0 | 0 / 0 |
| `wifi` | 9 ms | 0.53 / 0.53 s | 0 / 0 | 0 / 0 |
| `wifi_bad` (25 ms, 1.5% bursty loss) | 53 ms | 0.56 / 0.74 s | 0 / 0 | 0 / 0 |
| `mobile_4g` (25 ms, 0.3% bursty loss) | 52 ms | 4.3 / 5.7 s | 1 / 1 | 1 / 1 |
| `mobile_3g` (80 ms, 0.5% bursty loss) | 163 ms | 0.58 / 2.35 s | 0 / 2 | 0 / 1 |

The mobile gaps were real stalls on a reliable stream, not lost heartbeats. After each gap the next message arrived 1.5–5.3 s late, so any original sent then would have been just as late. A 2 s threshold removed only one of the four triggers. No trigger occurred on the Wi-Fi presets.

## 4. Detection and recovery

These used B's link going down, then up, or B moving behind a different NAT (`replug`).

| Event | Detected (1 s rule) | Data again after the link returned |
|---|---|---|
| 3 s outage | 0.71–0.83 s | 0.29–0.46 s, same connection |
| 10 s outage | 0.97–0.99 s | 0.15–1.6 s, same connection |
| 30 s outage | 0.97–0.98 s | **35 s** in one run, 1.0–1.2 s in another |
| Network change | — | **14.6 s and 14.9 s** after the move |

- **Same connection:** UDX keeps a connection through outages up to about 13 s, then closes it with `ETIMEDOUT`.
- **Slow 30 s run:** a new connection opened on one side only and timed out 13 s later, before a clean reconnect.
- **Network change:** recovery waited for that 13 s timeout.

**Variant: close on 2 s of silence and let Hyperswarm redial** (one run each):

- Network change: 6.1 s.
- 10 s outage: 0.4 s.
- 30 s outage: 18.3 s, because redials during the outage failed and raised Hyperswarm's backoff.

Not adopted; the effect is mixed.

## 5. An outsider who knows the topic

The identity binding proposed for "prevent mistakes" derives the topic from the VRChat instance ID. That ID is not secret: it is the world ID, a 5-digit number, the owner's ID and the region, with no nonce, in this PC's logs. This run asks what a person holding only the topic can do.

**Setup.** One run per variant:
- **Members:** A and B, each behind a `moderate` NAT, join the topic as server and client.
- **Outsider:** O, also behind a `moderate` NAT, knows only the topic. It does not announce. It looks up the topic and dials every key it finds.
- **Variants:**
  - `open`: no firewall on the members.
  - `allowlist`: each member's Hyperswarm `firewall` accepts only the other member's key.
- **Packet count:** an nftables counter on O's host counts packets arriving from A's and B's public addresses.

| Variant | Lookup | O's connection attempts | Member IPs learned by O | Member messages received by O in 45 s | Packets from member IPs at O |
|---|---|---|---|---|---|
| `open` | both keys in 0.16 s | both opened in 0.11 s | yes | 178 | 179 / 179 |
| `allowlist` | both keys in 0.15 s | both rejected; `PEER_CONNECTION_FAILED` after 8.0 s | no | 0 | 0 / 0 |

- **Lookup alone does not reveal members' addresses.** An announce record holds the key and up to three DHT node addresses (`lib/announcer.js`). No member address appeared in either variant.
- **Connecting does.**
  - The server sends its own addresses in the handshake reply.
  - HyperDHT calls the firewall before that reply (`_addHandshake` in `lib/server.js`), so a rejected key gets neither the addresses nor any packet.
  - The firewall sees only the remote key and transport fields, not application data. It can protect members only if they know which keys to accept **before** connecting.
- **Messages:** in `open`, members treated O like any other connection. In the app, whether originals reach a connection is decided by the binding rule.
- **Game log:** the three VRChat logs on this PC hold no chatbox lines, so the game's log offers no channel for a secret shared only inside the instance.

## 6. Topic from the roster: cost of changing it

A proposed fix for section 5 derives the topic from the protocol version, the instance ID **and the sorted `usr_` IDs of everyone in the instance**. People inside the instance read that roster from their own logs; an outsider must know everyone present. The topic then changes whenever someone joins or leaves. This run measures what that change costs, against the instance-only topic.

**Setup.** A, B and C each sit behind a `moderate` NAT. The lab sends each client its roster update:
- A and B start connected with roster {A, B}.
- **Join:** the lab tells A, B and C that the roster is {A, B, C}. C joins its topic only on this update, under either policy.
- **Leave:** 30 s later, C is killed, and A and B get the roster {A, B}.
- **Update order** (log skew):
  - `none`: all at once;
  - `newcomer_late`: C 2 s after A and B;
  - `member_late`: B 2 s after A and C.
- Two runs per cell. An nftables counter on each client counts packets it sends to the DHT nodes from the join until 20 s after the leave (50 s).

| Update order | Topic | Mesh complete after the last update | A–B connection | DHT packets / bytes sent per client (A, B) |
|---|---|---|---|---|
| `none` | instance | 0.16 s | kept; longest gap 0.51–0.52 s | 61–63 / 3.0–3.1 KB |
| `none` | roster | 0.17–0.18 s | kept; longest gap 0.51 s | 99–119 / 8.2–10.2 KB |
| `newcomer_late` | instance | 0.15–0.16 s | kept | 61–63 / 3.0–3.1 KB |
| `newcomer_late` | roster | 0.16 s | kept | 101–103 / 8.6–8.7 KB |
| `member_late` | instance | already complete | kept | 61 / 3.0 KB |
| `member_late` | roster | 0.15 s | kept | 111–118 / 9.3–9.7 KB |

- **Existing connections survive the change.** No A–B connection closed in any run, and the longest A–B gap stayed at the 0.5 s message interval.
- **A newcomer connects about as fast once everyone's roster matches.** On this lab's 5-node DHT, one announce or lookup took about 45 ms. Real public-DHT times were not measured.
- **The roster topic waits for the slowest log.** With `member_late` on the instance topic, C had already reached B before B's roster changed. The roster topic waited for B's update.
- **Traffic:** each change costs each client one announce, lookup and unannounce. That is about 25 more packets and 3 KB per client per change on this small DHT; a public DHT has more nodes per announce. No Puri server is involved under either policy.

**What the lab leaves out: the newcomer's world load.** In this PC's VRChat logs, a newcomer's own roster appeared 8–26 s after its `Joining` line (median 13 s, 13 entries): every `OnPlayerJoined` line came with the local player at the end of loading. On the instance topic, the newcomer can look up and connect while the world loads. On the roster topic, it cannot start until loading ends and every member's log agrees. The roster topic therefore adds public-DHT discovery plus connection time to activation after each join. That is 0.3 s for consistent NATs in [section 1](#1-direct-connection-by-nat-pair) and 0.4–13 s for randomized-to-consistent pairs, plus unmeasured DHT time. Activation still has to wait for every member's log to show the newcomer under either topic, so the slowest-log wait itself is not new. Leaves add nothing: no new connection is needed.

## 7. Public DHT against a registry on our Workers (real internet)

This section left the lab. It asks how long two clients that learn the same new roster take to find each other and exchange a message, by two discovery methods:
- **Topic:** both join the roster topic on the **public** HyperDHT.
- **Registry:** both call a temporary metadata-only registry on our Workers, then the client that receives the other's key dials it.

**Setup.**
- Two clients ran in one process in WSL on the development PC, using the same packages as the lab. HyperDHT classified both as consistent and firewalled.
- **Fresh clients per trial:** each trial used new keys and new clients, and both bootstrapped and listened before the clock started. That startup took 5.9 s (median; max 9.3 s) to bootstrap and 2.3 s (max 3.2 s) to listen. In the app this happens once at launch, not per roster change.
- **Clock:** time 0 is the moment both clients learn the new roster. Each trial ends when both have received a message.
- **The [registry](registry_probe/worker.js):**
  - a Worker plus one SQLite Durable Object per room, on `workers.dev`;
  - register-and-list in one request, with a 60 s lease;
  - it stores only the random key and the client's three DHT relay-node addresses, which let the dialer skip the key lookup;
  - logging was off, and the URL path held a random secret.
- **Order:** 10 trials per method, alternating order. Rooms were random, so every registry trial hit a new Durable Object.
- **Cleanup:** afterwards the Durable Object class was deleted by migration and the Worker was deleted. The account reported it gone.

| Method | Trials connected | Time to both messages, p50 / p90 / max | Detail |
|---|---:|---|---|
| Topic on the public DHT | 10/10 | 2.67 / 3.01 / 5.00 s | Announce finished at 2.58 s median. In 7 trials the connection opened before the announce finished. |
| Registry on our Workers | 10/10 | 0.93 / 0.99 / 1.00 s | Register request 0.56 s median, max 0.77 s, on a new TLS connection and a new Durable Object; served from Hong Kong or Tokyo. Connection 0.22 s after the last response. |

- **The registry was about 1.7 s faster at the median** and 2 s faster at p90.
- **Warm requests:** on a kept-alive connection to an existing room, a register took 0.09–0.14 s after the first two requests.
- **Not measured:**
  - Both clients shared one PC, so the connection itself crossed no NAT. Cross-network connection time from [section 1](#1-direct-connection-by-nat-pair) applies equally to both methods.
  - One PC, one network and one afternoon. Public-DHT times vary with the DHT's node mix.
- **Use:**
  - About 70 Worker requests and as many Durable Object requests, smoke tests included.
  - In use, each roster change would cost each client one register (one Worker and one Durable Object request), plus a leave when it departs.

## What this means for the decisions

- **Heartbeat (decision 2).** Detection measured 0.7–1.0 s. Keep 0.5 s / about 1 s. On mobile links expect a fallback about once per minute or two. Each one coincides with a real multi-second stall, so the recovery and drain rules will run in practice, not only on disconnects.
- **Participant relay (decision 4).** The owner put the relay on hold on 2026-12-01 ([decision 7](decision.md#owner-decisions-2026-12-01)). If it is reconsidered: do not rely on HyperDHT's built-in `relayThrough` through a participant behind NAT.
  - **Form:** forward end-to-end encrypted messages over connections that already exist, and prefer an open/public participant when there is one.
  - **Availability:** a randomized participant may take minutes to reach the others, and may not reach some of them at all. So the relay often does not exist yet when it is needed, which narrows the gain estimated earlier from independent pair outcomes.
  - **Unchanged:** it still does not help a two-person room.
- **Recovery.** After a network change, direct delivery comes back in about 15 s. After a long outage it can take up to 35 s. The Peer fallback carries that time; nothing here requires faster reconnection.
- **Identity binding (section 5).** With the topic derived from the instance ID and self-reported IDs, anyone who knows the instance ID can:
  - learn the public IP of every Puri user in that instance, without appearing in its roster;
  - with a modified Puri, claim the ID of a member who does not run Puri. Senders would then send it their originals, and receivers would count that member as covered and stop Peer for them.

  A firewall prevents both only with a list of keys to accept, and that list needs a source the outsider does not have.
- **Topic from the roster (section 6).** It narrows those outsiders to people who know everyone in the instance at that moment. Running connections survive each change, and no Puri server is involved. The cost is time after each join: the newcomer can no longer connect during its world load, so activation waits a further DHT discovery plus connection. Peer serves meanwhile.
- **Registry (section 7).**
  - **Gain:** discovery on the public DHT took 2.7 s at the median, against 0.9 s for a Workers registry. So a registry would start P2P about 1.7 s sooner after each join; Peer covers that time either way.
  - **Costs:**
    - our Workers see room hashes, keys, relay-node addresses and the clients' IPs;
    - one Worker and one Durable Object request per client per roster change;
    - a second discovery path, needed because #496 requires P2P to keep working during a Worker outage.
  - **Owner decision (2026-12-02):** no registry ([decision 11](decision.md#owner-decisions-2026-12-02)).

## Limits

- **Network model:** simulated IPv4 NAT models on Linux, with a 10 ms access link and a private 5-node DHT. Real ISP NATs, port-allocation behavior, the public DHT and its node mix, IPv6, Windows' UDP stack and firewall prompts, sleep/resume and VRChat were not exercised.
- **Run counts:** one or two runs per cell; ranges, not rates.
- **Population:** these results do not say what share of users is randomized.
- **Next step:** check Windows behavior and real networks with the packaged client ([remaining work](decision.md#remaining-work-2026-12-01)).

## Reproduce

Requires WSL2 or Linux with `tc`, `nft` and unprivileged user namespaces, plus Node 24 and Rust.

```sh
WORK=$HOME/puri-netlab
mkdir -p "$WORK/node" && cd "$WORK/node" && touch empty.npmrc global.npmrc
npm install --prefix . --userconfig ./empty.npmrc --globalconfig ./global.npmrc \
  --registry https://registry.npmjs.org/ --cache ./cache --ignore-scripts --no-audit --no-fund --save-exact \
  hyperswarm@4.17.2 hyperdht@6.36.0 dht-rpc@6.28.0 udx-native@1.22.2
cd -
bash -l benchmarks/p2p/netlab/sync_build.sh
OUT=$WORK/out
bash -l benchmarks/p2p/netlab/run.sh "$OUT" matrix 2 45
for v in open_relay strict cgnat_sym control forward forward_open; do bash -l benchmarks/p2p/netlab/run.sh "$OUT" relay $v; done
bash -l benchmarks/p2p/netlab/run.sh "$OUT" heartbeat 120
for k in 0 2000; do bash -l benchmarks/p2p/netlab/run.sh "$OUT" recovery $k; done
for v in open allowlist; do bash -l benchmarks/p2p/netlab/run.sh "$OUT" outsider $v; done
for r in 0 1; do for p in instance roster; do for s in none newcomer_late member_late; do
  bash -l benchmarks/p2p/netlab/run.sh "$OUT" rotation $p $s $r
done; done; done
python benchmarks/p2p/netlab/analyse.py "$OUT"
```

Section 7 uses the public DHT and a Cloudflare account.
- **Deploy:** run `wrangler deploy --config benchmarks/p2p/registry_probe/wrangler.jsonc --var PROBE_PATH:<random hex>` with a wrangler that is already logged in.
- **Probe:** run `node benchmarks/p2p/registry_probe/probe.cjs "$WORK/node" https://<worker>.workers.dev/<random hex> 10`.
- **Clean up:**
  1. Deploy a stub Worker under the same name, with no Durable Object binding and a second migration `{ "tag": "v2", "deleted_classes": ["Room"] }`. This deletes the stored data.
  2. Then run `wrangler delete`.
