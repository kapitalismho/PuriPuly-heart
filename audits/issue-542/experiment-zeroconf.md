# PY-16 experiment — Windows OSCQuery with zeroconf 0.154.0

**Result: compatible in the tested IPv4 loopback case; no reason established to change the defer decision.** The baseline and candidate both advertised the app receiver, discovered an endpoint, fell back to UDP 9000 after its mDNS goodbye, rediscovered a replacement on a new UDP port, and closed. The candidate also passed the three focused OSCQuery test modules. **A lock-only upgrade would break release preparation:** the existing corresponding-source builder and license-path verifier still expect 0.150.0. This is experiment evidence, not an adoption or packaging change.

## Inputs and isolation

- [PY-16 decision](python-decisions.md#keepdefer-networking-audio-and-tooling-alternatives), report revision `3229e8cb0d709d8a6f1864979116c932142ba7e9`; PuriPuly 2.13.0 source and test inputs archived from `0c3c558c4cf235d58c33680846f1c4fc6df572cc`.
- Windows 11 x64 (build 26300), CPython 3.14.10, uv 0.13.6. Separate fresh venvs: A `zeroconf==0.150.0`, B `zeroconf==0.154.0`; both used `ifaddr==0.2.0`, `python-osc==1.10.2`, `httpx==0.28.1` and the same lock-constrained supporting libraries. Both processes loaded `incoming.cp314-win_amd64.pyd` from their own wheel installs; the application adapter was imported from the archived source.
- Ran the production [OSC integration owner](../../src/puripuly_heart/app/services/osc/control_runtime.py), [discovery monitor](../../src/puripuly_heart/core/runtime/oscquery.py), zeroconf adapter, receiver and UDP sender inside a small Python host. Queried the owner snapshot used in `osc status`, not the CLI transport or GUI. The harness supplied only canonical startup state, two controlled local HTTP responders in sequence, and UDP sinks. It did not start a normal app host, model/provider, overlay, process detector or game, read user settings, or access a credential store. App-data environment variables pointed at disposable directories.
- The harness changed the zeroconf socket binding/destination port only for isolation. Both publisher and browser used real IPv4 mDNS datagrams to `224.0.0.251`, joined on `127.0.0.1` and sent from that interface with multicast TTL 0 on an ephemeral port (not 5353). A separate raw socket decoded the multicast responses on the wire; no application discovery event or cache entry was injected. Synthetic host and instance names avoided exposing a workstation name. All HTTP and OSC test endpoints used `127.0.0.1` with dynamically allocated ports, except the real automatic fallback port 9000, bound exclusively by the probe **before** launch (abort if unavailable). A and B used it in sequence. Package retrieval accessed public PyPI separately from the runtime probe.

## Live observations

| Phase | A: 0.150.0 | B: 0.154.0 | Evidence |
| --- | --- | --- | --- |
| Start without peer | mDNS UDP `50157`; app OSC RX `50160`; fallback `9000` | mDNS UDP `50163`; app OSC RX `50166`; fallback `9000` | Raw wire contained both app PTR records with DNS TTL 120; `GET /?HOST_INFO` on the app's actual loopback HTTP port reported the same bound OSC receive port. |
| Discover first peer | `discovered` → `50158` | `discovered` → `50164` | Peer announcement decoded (DNS TTL 20); actual `/?HOST_INFO` resolved the UDP destination (not supplied by mDNS TXT); `/avatar` returned that peer's distinct tree. Only its sink received `/chatbox/input` `['py16-first', True, False]`. |
| Peer unregisters | `fallback` → `9000` | `fallback` → `9000` | Peer goodbye decoded (DNS TTL 0); snapshot had no remote and the same live receiver. Only the guarded fallback sink received `py16-fallback`. |
| Discover replacement | `discovered` → `50159` | `discovered` → `50165` | Second name and TCP/UDP endpoint, distinct multicast announcement and avatar, same app receive port, no forced refresh. Only its sink received `py16-next`; the retired peer UDP sink remained open to check no stale delivery. |
| Close | `closed`, effective `off`; original TCP sockets closed and app UDP port rebound exclusively | Same | Raw wire contained both app PTR goodbyes (DNS TTL 0); target, advertisement and receive port cleared, HTTP server stopped serving and original listening descriptors became invalid. Both harness processes exited successfully. |

Each delivery checked the exact OSC address and decoded arguments at the destination and looked for the same payload on both unintended sockets in a 200 ms quiet window. `avatar_observation` retained its previous `available` value after peer loss in both versions, but the remote target cleared; that field on its own is not proof of peer presence. Earlier runs reached recovery and both app goodbyes but first used the wrong snapshot key (`availability` rather than `local_availability`), then timed out attempting a new TCP connection to the closed endpoint instead of seeing immediate refusal. The successful closure observation uses the original listening sockets and UDP rebind; it does not claim the TCP connect produced a refusal.

## Focused project tests

Candidate: **23 collected and passed, none skipped** (pytest 9.1.1, pytest-asyncio 1.4.0): `tests/core/test_oscquery_service.py` (10), `tests/core/test_oscquery_transient_mdns.py` (3), `tests/core/runtime/test_oscquery_runtime.py` (10). The first minimal environment had a missing `requests` import during collection; supplying the frozen diagnostics network dependencies allowed all three modules to collect and execute. The service advertisement/tree test used the same real loopback-only multicast configuration; mocked service/interleaving tests, fake mDNS callbacks, and tests with real HTTP but substituted discovery remain component evidence, not wire evidence for those scenarios.

## Wheel, source and release boundary

Exact non-yanked [A artifacts](https://pypi.org/project/zeroconf/0.150.0/#files) and [B artifacts](https://pypi.org/project/zeroconf/0.154.0/#files); SHA-256 computed over the downloaded files:

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `zeroconf-0.150.0-cp314-cp314-win_amd64.whl` | 1549661 | `cd09bf1242af33769c88e1f0236ce52f6c74144a741c848fe38a79e68df80414` |
| `zeroconf-0.150.0.tar.gz` | 213634 | `a5fe7feab1de6ef5e541e0a3d07e534fd91629b813fc27281593584100f63164` |
| `zeroconf-0.154.0-cp314-cp314-win_amd64.whl` | 1092797 | `7c0649ad9fb596e298f217c82c788902edbbdf619af297a87b83095e9b2725b0` |
| `zeroconf-0.154.0.tar.gz` | 226489 | `830315497af9bbd75924c2218cd3b64f0bde0e808ee316aabb5d9288836c0c43` |

Candidate tag [`0.154.0`](https://github.com/python-zeroconf/python-zeroconf/tree/0.154.0) peels to `a8ed0a8b6fac3d0acd7aa037985a74e7a2d816ef`. A artifacts also matched the source revision's lock. Re-resolving the disposable lock changed only the zeroconf stanza; `ifaddr 0.2.0` met both wheels' `>=0.1.7` requirement. The real Windows requirements filter kept both packages and the candidate wheel hash. Staged only these distributions with the release `--python-platform x86_64-pc-windows-msvc --require-hashes --no-deps --no-build --target` flags; this was not a full installer or redistributable package build.

- Staged metadata, upstream `COPYING`, and all **18** `.pyd` members per wheel matched the wheel bytes; fresh isolated Python processes loaded the staged native parser, rather than the probe venv's parser. Wheel and sdist declared the same release version and `LGPL-2.1-or-later`; their `COPYING` texts matched after normalizing only CRLF in the Windows wheels to LF. Initial metadata/license probe assertions assumed unparenthesized `Requires-Dist` and identical newline encoding; the wheel metadata actually uses `ifaddr (>=0.1.7)` and the license newline difference is present in both releases.
- Executed the unmodified [PowerShell lock guard](../../scripts/ci/prepare-soxr-release-inputs.ps1) by itself against both real locks (no SoXR build). It accepted A; it rejected B with `uv.lock no longer pins zeroconf 0.150.0`. The [license verifier](../../src/puripuly_heart/release_evidence/release_identity.py) accepted the old dist-info path in the A stage and rejected it in B; it accepted `zeroconf-0.154.0.dist-info/licenses/COPYING` in B when passed that path explicitly.
- Assembled only the Zeroconf slice of `PuriPulyHeart-soxr-third-party-source-bundle.zip` (actual byte-verified upstream candidate sdist, release-shaped entry and separate LGPL text) and reopened it with the real source-bundle verifier. Candidate bytes matched the expected SHA after ZIP readback. As a negative control, the same member name/manifest with actual old sdist bytes still passed the structural verifier but failed the explicit SHA check. The current builder stages a version/URL and the verifier checks archive membership, not this source digest; do not treat the notice's hash-verification statement as observed release enforcement. No claim of reconstructing the wheel or qualifying redistribution from this slice.

## Addendum — changed duplicate-announcement behavior

The [0.151.6 change](https://github.com/python-zeroconf/python-zeroconf/commit/c245c2fab48ebedd145895b9fa5ee36f86715159) shortens the receive-side duplicate window from 1000 to 800 ms. Reused the Windows x64 A/B wheels, `ifaddr 0.2.0`, archived OSCQuery adapter, and private IPv4 multicast setup above. A raw loopback socket sent the same valid 154-byte `_osc._udp.local.` announcement within each run (PTR/SRV/TXT/A, DNS TTL 120); a separate socket witnessed every copy. Read the live PTR cache record's `created` timestamp 120 ms after each repeat and counted the adapter's `services_changed` callbacks. Send times are relative to probe start; cache times are relative to the first accepted record.

| Announcement | A: 0.150.0 send → PTR cache time | B: 0.154.0 send → PTR cache time |
| --- | ---: | ---: |
| First | +0.2 → +0.0 ms | +0.0 → +0.0 ms |
| Short repeat (both suppress) | +251.6 → +0.0 ms | +251.7 → +0.0 ms |
| Between the windows | +939.7 → +0.0 ms | +939.4 → **+939.6 ms** |
| Late repeat (both admit) | +2057.9 → +2057.7 ms | +2052.7 → +2052.9 ms |

Both versions discovered the first UDP target and stayed at **one** callback through all identical repeats. The positive control changed only the SRV port (+2353.5 ms A, +2362.5 ms B); both produced a second callback and selected the new target. The current app's library path therefore reaches the fix: the repeat refreshed its DNS cache sooner but caused no extra app discovery notification or retarget. Initial discovery latency and reliability under prolonged loss or near expiry were not measured. The app calls `Zeroconf()` without arguments, and both wheels resolve those defaults to IPv4-only; the [0.152.1 scoped IPv6 fix](https://github.com/python-zeroconf/python-zeroconf/pull/1926) is outside that default path and was not exercised. **Defer remains appropriate** on this evidence; no earlier tests were rerun.

## What this does not establish

This establishes local plain IPv4 discovery, graceful removal/recovery and cleanup under both wheels, not a speedup or benefit in an affected upstream edge case. The private mDNS port does not test standard-port contention/coexistence, legacy source-port handling, multiple adapters, ifaddr adapter enumeration, adapter churn or scoped IPv6. The real loss was an explicit DNS goodbye, not silent TTL expiry, a crash or connection loss. No VRChat behavior, chatbox rendering, installed-host runtime or full Windows installer/compliance build was tested. If later selected, align the lock, corresponding-source pin/URL/hash, ZIP manifest, notices and release identity license path; add a hash check for the archived source, and qualify the assembled host on a controlled standard-port and, where possible, scoped IPv6 network. SoXR itself need not change for PY-16.

## Replay (disposable Windows work only)

Use Bash on Windows with Git, uv 0.13.6, installed x64 CPython 3.14.10 and PowerShell. Run from the repository root. Save the five embedded probe files below into `$ZROOT`, not into the checkout. The port-9000 ownership check is intentional: do not bypass it or run with a game/unowned OSC listener on that port. A SHA mismatch, bind failure or failing assertion is a failed probe, not grounds to continue with another network interface or package.

```bash
set -e
ZROOT="$(uv run --no-project --python 3.14.10 -- python -I -c \
 'import tempfile; print(tempfile.mkdtemp(prefix="pph-542-zc-").replace(chr(92), chr(47)))')"
ZROOT="${ZROOT%$'\r'}"
export UV_NO_CONFIG=1 UV_NO_PROGRESS=1 UV_CACHE_DIR="$ZROOT/cache"
uv venv --no-project --no-config --python 3.14.10 "$ZROOT/A"
uv venv --no-project --no-config --python 3.14.10 "$ZROOT/B"
A="$ZROOT/A/Scripts/python.exe"
B="$ZROOT/B/Scripts/python.exe"
git archive --format=zip -o "$ZROOT/source.zip" 0c3c558c4 \
  src tests scripts/ci/prepare-soxr-release-inputs.ps1 \
  scripts/ci/build-native-experimental.ps1 pyproject.toml uv.lock
"$A" -I -m zipfile -e "$ZROOT/source.zip" "$ZROOT/source"
# Save get_artifacts.py, local_mdns.py, probe.py, package_probe.py and pin_probe.ps1 into $ZROOT.
"$A" -I "$ZROOT/get_artifacts.py"
"$A" -I -c 'import pathlib,sys,tomllib; p=pathlib.Path(sys.argv[1]); lock=tomllib.loads((p/"source/uv.lock").read_text(encoding="utf8")); (p/"constraints.txt").write_text("\n".join(x["name"]+"=="+x["version"] for x in lock["package"] if x["name"]!="zeroconf"),encoding="utf8")' "$ZROOT"
for spec in "A:0.150.0" "B:0.154.0"; do
  SIDE=${spec%:*}; V=${spec#*:}; P="$ZROOT/$SIDE/Scripts/python.exe"
  uv pip install --python "$P" --only-binary :all: -c "$ZROOT/constraints.txt" \
    "$ZROOT/wheels/zeroconf-$V-cp314-cp314-win_amd64.whl" python-osc httpx pytest pytest-asyncio \
    'requests[socks]' 'httpx2[socks]' 'python-socks[asyncio]' truststore
done
"$A" -E -s -B "$ZROOT/probe.py"
"$B" -E -s -B "$ZROOT/probe.py"
"$B" -E -s -B "$ZROOT/local_mdns.py"

uv lock --project "$ZROOT/source" --python 3.14.10 --upgrade-package 'zeroconf==0.154.0'
uv export --project "$ZROOT/source" --locked --no-dev --no-emit-project \
  --format requirements-txt --output-file "$ZROOT/candidate-export.txt" >/dev/null
for spec in 'stage-a:0.150.0:cd09bf1242af33769c88e1f0236ce52f6c74144a741c848fe38a79e68df80414' \
            'stage:0.154.0:7c0649ad9fb596e298f217c82c788902edbbdf619af297a87b83095e9b2725b0'; do
  STAGE=${spec%%:*}; REMAINING=${spec#*:}; V=${REMAINING%:*}; HASH=${REMAINING#*:}
  printf 'zeroconf==%s --hash=sha256:%s\nifaddr==0.2.0 --hash=sha256:085e0305cfe6f16ab12d72e2024030f5d52674afad6911bb1eee207177b8a748\n' \
    "$V" "$HASH" >"$ZROOT/stage-req.txt"
  uv pip install --python "$B" --python-version 3.14.10 --python-platform x86_64-pc-windows-msvc \
    --require-hashes --no-deps --no-build --find-links "$ZROOT/wheels" \
    --target "$ZROOT/$STAGE/site-packages" -r "$ZROOT/stage-req.txt"
done
"$B" -E -s -B "$ZROOT/package_probe.py"
powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$ZROOT/pin_probe.ps1"
# Once done, remove only the newly created $ZROOT and its contents.
```

<details>
<summary><code>get_artifacts.py</code></summary>

```python
import hashlib
import json
from pathlib import Path
import tomllib
from urllib.request import build_opener, ProxyHandler

root = Path(__file__).parent
lock = tomllib.loads((root / 'source/uv.lock').read_text(encoding='utf8'))
a = next(x for x in lock['package'] if x['name'] == 'zeroconf')
expected = {a['version']: {x['url'].rsplit('/', 1)[1]: (x['url'], x['hash'].partition(':')[2]) for x in [a['sdist'], *a['wheels']]}}
expected['0.154.0'] = {'zeroconf-0.154.0.tar.gz': (None, '830315497af9bbd75924c2218cd3b64f0bde0e808ee316aabb5d9288836c0c43')}
fetch = build_opener(ProxyHandler({})).open
wheels = root / 'wheels'
wheels.mkdir(exist_ok=True)
for version in ('0.150.0', '0.154.0'):
    with fetch(f'https://pypi.org/pypi/zeroconf/{version}/json', timeout=8) as f:
        release = json.load(f)
    assert release['info']['version'] == version
    for filename in (f'zeroconf-{version}-cp314-cp314-win_amd64.whl', f'zeroconf-{version}.tar.gz'):
        asset = next(x for x in release['urls'] if x['filename'] == filename and not x['yanked'])
        with fetch(asset['url'], timeout=10) as f:
            data = f.read()
        sha = hashlib.sha256(data).hexdigest()
        assert len(data) == asset['size'] and sha == asset['digests']['sha256']
        if filename in expected[version]:
            url, lock_sha = expected[version][filename]
            assert url in (None, asset['url']) and sha == lock_sha
        (wheels / filename).write_bytes(data)
        print(filename, len(data), sha, asset['url'])
```

</details>


<details>
<summary><code>local_mdns.py</code></summary>

```python
from contextlib import ExitStack, contextmanager
from pathlib import Path
import os
import socket
import sys
import tempfile
from unittest.mock import patch

import zeroconf
from zeroconf import _core
from zeroconf._utils import net

LO = '127.0.0.1'
GROUP = '224.0.0.251'

@contextmanager
def isolated_mdns():
    # Reserve a unique destination port, never use the machine's mDNS port.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reserve:
        reserve.bind((LO, 0))
        port = reserve.getsockname()[1]
    original_class, original_socket = zeroconf.Zeroconf, net.new_socket

    def local_socket(bind_addr, port=5353, ip_version=net.IPVersion.V4Only, apple_p2p=False):
        assert bind_addr in (('',), (LO,)) and ip_version is net.IPVersion.V4Only
        return original_socket(bind_addr, mdns_port if port == 5353 else port, ip_version, apple_p2p)

    mdns_port = port
    original_options = net.set_respond_socket_multicast_options

    def local_options(sock, ip_version):
        original_options(sock, ip_version)
        assert sock.getsockname() == (LO, mdns_port)
        assert sock.getsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, 4) == socket.inet_aton(LO)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 0)

    class LoopbackZeroconf(original_class):
        def __init__(self, *args, **kwargs):
            assert not args and not kwargs
            super().__init__(interfaces=[LO], ip_version=net.IPVersion.V4Only)

        def async_send(self, out, addr=None, port=5353, v6_flow_scope=(), transport=None):
            assert addr in (None, GROUP, LO) and port in (5353, mdns_port)
            return super().async_send(out, addr, mdns_port, v6_flow_scope, transport)

    with ExitStack() as stack:
        stack.enter_context(patch.object(zeroconf, 'Zeroconf', LoopbackZeroconf))
        stack.enter_context(patch.object(net, 'new_socket', local_socket))
        stack.enter_context(patch.object(net, 'set_respond_socket_multicast_options', local_options))
        stack.enter_context(patch.object(socket, 'gethostname', lambda: 'probe-542'))
        yield mdns_port

@contextmanager
def isolated_paths():
    with tempfile.TemporaryDirectory(prefix='oscquery-') as tmp:
        for name in ('LOCALAPPDATA', 'APPDATA', 'XDG_CONFIG_HOME', 'XDG_CACHE_HOME', 'XDG_DATA_HOME'):
            os.environ[name] = str(Path(tmp) / name)
        yield

if __name__ == '__main__':
    import pytest
    source = Path(__file__).parent / 'source'
    os.chdir(source)
    print('pytest candidate:', sys.version.split()[0], zeroconf.__version__, flush=True)
    with isolated_paths(), isolated_mdns():
        sys.exit(pytest.main(['-o', 'addopts=', '-p', 'no:cacheprovider', '-v',
                              'tests/core/test_oscquery_service.py',
                              'tests/core/test_oscquery_transient_mdns.py',
                              'tests/core/runtime/test_oscquery_runtime.py']))
```

</details>


<details>
<summary><code>probe.py</code></summary>

```python
import asyncio
from contextlib import ExitStack, suppress
from importlib.metadata import version
import json
from pathlib import Path
import platform
import socket
import sys
from uuid import uuid4

import httpx
from pythonosc.osc_message import OscMessage
import zeroconf as zc
from zeroconf._protocol import incoming
from local_mdns import GROUP, LO, isolated_mdns, isolated_paths

SOURCE = Path(__file__).parent / 'source' / 'src'
sys.path.insert(0, str(SOURCE))
from puripuly_heart.app.services.osc.state_publisher import OscCanonicalState
from puripuly_heart.app.wiring.wiring_vrc_mic_sync import compose_vrc_mic_sync
from puripuly_heart.core.osc import oscquery
from puripuly_heart.core.osc.receiver_contract import VrcMicState
from puripuly_heart.core.osc.udp_sender import VrchatOscUdpSender
from puripuly_heart.core.runtime.oscquery import VRCHAT_OSC_DEFAULT_INPUT_PORT as FALLBACK

assert Path(oscquery.__file__).is_relative_to(SOURCE)
assert Path(zc.__file__).is_relative_to(Path(sys.prefix))
assert Path(incoming.__file__).suffix == '.pyd'
QUERY = oscquery.OSCJSON_SERVICE_TYPE
UDP = oscquery.OSC_SERVICE_TYPE

async def await_until(label, observe):
    try:
        async with asyncio.timeout(6):
            while not (result := observe()):
                await asyncio.sleep(.025)
            return result
    except TimeoutError as e:
        raise AssertionError(f'did not observe {label}') from e

async def recv_matching(sock, match, timeout=2):
    async with asyncio.timeout(timeout):
        while True:
            data, addr = await asyncio.get_running_loop().sock_recvfrom(sock, 8192)
            if (result := match(data, addr)) is not None:
                return result

async def witness(sock, port, alias, goodbye=False):
    def match(data, addr):
        wire = incoming.DNSIncoming(data)
        if not wire.valid or wire.is_query():
            return None
        for rec in wire.answers():
            if getattr(rec, 'alias', None) == alias and (rec.ttl == 0) == goodbye:
                assert addr == (LO, port), addr
                return int(rec.ttl)
        return None
    return await recv_matching(sock, match)

async def payload(sock, label, quiet=False):
    def match(data, addr):
        packet = OscMessage(data)
        if packet.address == '/chatbox/input' and packet.params == [label, True, False]:
            assert addr[0] == LO
            return packet.params
        return None
    if not quiet:
        return await recv_matching(sock, match)
    try:
        unexpected = await recv_matching(sock, match, timeout=.2)
    except TimeoutError:
        return
    raise AssertionError(f'retired or unintended socket received {unexpected}')

class Peer:
    def __init__(self, name, sink, publisher):
        self.name = name
        self.sink = sink
        self.publisher = publisher
        self.paths = []
        self.server = self.info = None

    async def http(self, reader, writer):
        try:
            req = await reader.readuntil(b'\r\n\r\n')
            method, path, _ = req.split(b'\r\n', 1)[0].split()
            assert writer.get_extra_info('peername')[0] == LO and method == b'GET'
            path = path.decode('ascii')
            self.paths.append(path)
            if path == '/?HOST_INFO':
                response = {'OSC_IP': LO, 'OSC_PORT': self.sink.getsockname()[1]}
            else:
                assert path == '/avatar'
                response = {'FULL_PATH': '/avatar', 'DESCRIPTION': self.name, 'CONTENTS': {}}
            data = json.dumps(response).encode('ascii')
            writer.write(b'HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n'
                         + f'Content-Length: {len(data)}\r\n\r\n'.encode('ascii') + data)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def start(self):
        self.server = await asyncio.start_server(self.http, LO, 0)
        port = self.server.sockets[0].getsockname()[1]
        self.info = zc.ServiceInfo(QUERY, self.name + '.' + QUERY, addresses=[socket.inet_aton(LO)],
                                   port=port, properties={'NAME': self.name, 'txtvers': '1'},
                                   server=self.name + '.local.', host_ttl=20, other_ttl=20)
        await asyncio.to_thread(self.publisher.register_service, self.info)

    async def stop(self):
        if self.info is not None:
            await asyncio.to_thread(self.publisher.unregister_service, self.info)
            self.info = None
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None

async def run(mdns_port):
    ctx = ExitStack()
    targets = []
    for port in (FALLBACK, 0, 0):
        sock = ctx.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((LO, port))
        sock.setblocking(False)
        targets.append(sock)
    fallback, first_sink, next_sink = targets
    fallback_port, first_port, next_port = [s.getsockname()[1] for s in targets]
    wire = ctx.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
    wire.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    wire.bind(('', mdns_port))
    wire.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(GROUP)+socket.inet_aton(LO))
    wire.setblocking(False)
    short = uuid4().hex[:8]
    publisher = await asyncio.to_thread(zc.Zeroconf)
    first = Peer('VRChat-probe-first-' + short, first_sink, publisher)
    nxt = Peer('VRChat-probe-next-' + short, next_sink, publisher)
    service = oscquery.ZeroconfOscQueryService(service_name='PuriPuly OSC probe ' + short)
    state = VrcMicState()
    sender = VrchatOscUdpSender(host=LO, port=fallback_port)
    configured_port = next_port  # deliberately differs from automatic fallback

    def unexpected_setting(*args):
        raise AssertionError('unexpected settings mutation')

    owner = compose_vrc_mic_sync(state_provider=lambda: state, gate_provider=lambda: None,
        log_diagnostic=lambda text, level: print(text, level), error_sink=print,
        settings_provider=lambda: None, apply_settings=unexpected_setting,
        application_provider=lambda: None, sender_provider=lambda: sender,
        osc_state_provider=OscCanonicalState, language_state_provider=lambda: ('ko', 'en', 'en', 'ko'),
        translation_model_normalizer=unexpected_setting, query_service=service)
    snapshot = owner.output_snapshot

    def check_status(phase, port, peer=None):
        st = snapshot()
        query = owner.query_runtime
        if (st['destination_source'], st['effective_send_port'], st['query_service_started']) != (phase, port, True):
            return None
        if peer is not None and (query.avatar_tree or {}).get('DESCRIPTION') != peer.name:
            return None
        assert st['discovered_remote'] == (None if peer is None else {'host': LO, 'send_port': port}), st
        assert st['receiver_available'] and st['sender_available'] and st['effective_mode'] == 'automatic', st
        assert not st['query_failure'] and not st['runtime_failures'] and not st['service_failures'], st
        return {k: st[k] for k in ('destination_source', 'effective_send_port', 'effective_receive_port',
                                    'query_advertised_port', 'discovery_observation', 'avatar_observation')}

    async def delivery(label, expected):
        sender.send_chatbox(label)
        received = await payload(expected, label)
        await asyncio.gather(*(payload(s, label, quiet=True) for s in targets if s is not expected))
        return received

    try:
        print('environment:', platform.platform(), sys.version.split()[0],
              {n: version(n) for n in ('zeroconf', 'ifaddr', 'httpx', 'python-osc')}, Path(incoming.__file__).name,
              'mdns_port', mdns_port, 'sinks', [fallback_port, first_port, next_port], flush=True)
        await owner.configure_connection(mode='automatic', send_port=configured_port, receive_port=9001, host=LO)
        await owner.wait_automatic_query_start()
        initial = await await_until('initial fallback', lambda: check_status('fallback', FALLBACK))
        rx = initial['effective_receive_port']
        ad = service.advertisement
        ad_name = oscquery.mdns_instance_name(ad.service_name)
        ad_port = ad.query_port
        assert len({mdns_port, fallback_port, first_port, next_port, rx, ad_port}) == 6
        assert await witness(wire, mdns_port, ad_name + '.' + QUERY) == 120
        assert await witness(wire, mdns_port, ad_name + '.' + UDP) == 120
        app_http = service._http_server
        app_http_sockets = tuple(app_http.sockets)
        assert app_http_sockets and app_http.is_serving()
        async with httpx.AsyncClient(trust_env=False, timeout=2) as http:
            app_host = (await http.get(f'http://{LO}:{ad_port}/?HOST_INFO')).raise_for_status().json()
            assert (app_host['OSC_IP'], app_host['OSC_PORT']) == (LO, rx)
        print('initial fallback:', initial, 'actual app multicast PTR pair and HTTP PORT matched', flush=True)

        await first.start()
        assert await witness(wire, mdns_port, first.info.name) == 20
        a = await await_until('first discovered', lambda: check_status('discovered', first_port, first))
        assert a['effective_receive_port'] == rx and a['query_advertised_port'] == rx
        assert '/?HOST_INFO' in first.paths and '/avatar' in first.paths
        print('first discovery:', a, first.paths, await delivery('py16-first', first_sink), flush=True)

        first_name = first.info.name
        await first.stop()
        assert await witness(wire, mdns_port, first_name, goodbye=True) == 0
        lost = await await_until('removed and fallback', lambda: check_status('fallback', FALLBACK))
        assert lost['effective_receive_port'] == rx and owner.query_runtime.service_info is None
        print('goodbye/fallback:', lost, await delivery('py16-fallback', fallback), flush=True)

        await nxt.start()
        assert await witness(wire, mdns_port, nxt.info.name) == 20
        b = await await_until('replacement discovered', lambda: check_status('discovered', next_port, nxt))
        assert b['effective_receive_port'] == rx and b['query_advertised_port'] == rx
        assert '/?HOST_INFO' in nxt.paths and '/avatar' in nxt.paths
        print('replacement discovered:', b, nxt.paths, await delivery('py16-next', next_sink), flush=True)

        await owner.close()
        assert await witness(wire, mdns_port, ad_name + '.' + QUERY, goodbye=True) == 0
        assert await witness(wire, mdns_port, ad_name + '.' + UDP, goodbye=True) == 0
        closed = snapshot()
        assert closed['effective_mode'] == 'off' and closed['effective_receive_port'] is None
        assert closed['query_advertised_port'] is None and closed['discovered_remote'] is None
        assert not closed['query_service_started'] and closed['local_availability'] == 'closed'
        assert service.advertisement is None and not service.started and not service.failures
        with ctx.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as released:
            released.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            released.bind((LO, rx))
        assert not app_http.is_serving() and not app_http.sockets
        assert all(sock.fileno() == -1 for sock in app_http_sockets)
        print('close:', closed['local_availability'], closed['effective_mode'],
              'both multicast goodbyes, exclusive UDP rebind, original TCP sockets closed', flush=True)
    finally:
        await owner.close()
        await first.stop()
        await nxt.stop()
        await asyncio.to_thread(publisher.close)
        sender.close()
        ctx.close()

with isolated_paths(), isolated_mdns() as port:
    try:
        asyncio.run(run(port))
    except BaseException:
        raise
```

</details>


<details>
<summary><code>package_probe.py</code></summary>

```python
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile

root = Path(__file__).parent
source = root / 'source'
sys.path.insert(0, str(source / 'src'))
from puripuly_heart.release_evidence import release_identity as r
from puripuly_heart.release_evidence.native_distribution import filter_requirements

old = ('0.150.0', 'cd09bf1242af33769c88e1f0236ce52f6c74144a741c848fe38a79e68df80414',
       'a5fe7feab1de6ef5e541e0a3d07e534fd91629b813fc27281593584100f63164',
       'https://files.pythonhosted.org/packages/09/ea/34bb185645ecaa18d34e5883bffea71aa9bffbbb994634884e8b2f3ad0c4/zeroconf-0.150.0.tar.gz')
new = ('0.154.0', '7c0649ad9fb596e298f217c82c788902edbbdf619af297a87b83095e9b2725b0',
       '830315497af9bbd75924c2218cd3b64f0bde0e808ee316aabb5d9288836c0c43',
       'https://files.pythonhosted.org/packages/d6/dd/b1eb6a87dc0376289fb78c13231c4702797da49dd0da062c5d46a4cff865/zeroconf-0.154.0.tar.gz')

def sha(data):
    return hashlib.sha256(data).hexdigest()

with zipfile.ZipFile(root/'source.zip') as za:
    a = tomllib.loads(za.read('uv.lock').decode())
b = tomllib.loads((source/'uv.lock').read_text(encoding='utf8'))
a_pkgs, b_pkgs = ({(p['name'], p['version']): p for p in x['package']} for x in (a, b))
assert a_pkgs.pop(('zeroconf', old[0]))['sdist']['hash'] == 'sha256:' + old[2]
assert b_pkgs.pop(('zeroconf', new[0]))['sdist']['hash'] == 'sha256:' + new[2]
assert a_pkgs == b_pkgs and b_pkgs['ifaddr', '0.2.0']['wheels']
print('candidate resolver changes only zeroconf stanza; retained ifaddr 0.2.0', flush=True)

filtered = root / 'candidate-filtered.txt'
assert set(filter_requirements(root/'candidate-export.txt', filtered)) == {'flet-desktop', 'soxr'}
text = filtered.read_text(encoding='utf8')
assert 'zeroconf==0.154.0 \\' in text and text[text.index('zeroconf==0.154.0'):].split('\n\n')[0].count(new[1]) == 1
assert 'ifaddr==0.2.0 \\' in text
print('native requirements filter retains candidate wheel hash and ifaddr', flush=True)

stage_a, stage_b = root/'stage-a', root/'stage'
old_license = next(p for p in r.PACKAGED_LICENSE_PATHS if p.startswith('zeroconf-'))
new_license = old_license.replace(old[0], new[0])
for stage, (ver, wheel_hash, source_hash, source_url) in zip((stage_a, stage_b), (old, new), strict=True):
    wheel = root/'wheels'/f'zeroconf-{ver}-cp314-cp314-win_amd64.whl'
    sdist = root/'wheels'/f'zeroconf-{ver}.tar.gz'
    actual = stage/'site-packages'
    d = f'zeroconf-{ver}.dist-info'
    assert sha(wheel.read_bytes()) == wheel_hash and sha(sdist.read_bytes()) == source_hash
    with zipfile.ZipFile(wheel) as w, tarfile.open(sdist) as t:
        metadata = BytesParser().parsebytes(w.read(f'{d}/METADATA'))
        source_metadata = BytesParser().parsebytes(t.extractfile(f'zeroconf-{ver}/PKG-INFO').read())
        assert metadata['Version'] == source_metadata['Version'] == ver
        assert metadata['License-Expression'] == source_metadata['License-Expression'] == 'LGPL-2.1-or-later'
        assert metadata.get_all('Requires-Dist') == ['ifaddr (>=0.1.7)']
        assert 'Tag: cp314-cp314-win_amd64' in w.read(f'{d}/WHEEL').decode()
        assert t.extractfile(f'zeroconf-{ver}/COPYING').read() == w.read(f'{d}/licenses/COPYING').replace(b'\r\n', b'\n')
        pyds = [n for n in w.namelist() if n.endswith('.pyd')]
        assert pyds and t.getmember(f'zeroconf-{ver}/src/zeroconf/_protocol/incoming.py')
        for n in (f'{d}/licenses/COPYING', f'{d}/METADATA', *pyds):
            assert (actual/n).read_bytes() == w.read(n)
    subprocess.run([sys.executable, '-I', '-S', '-B', '-c',
        'import sys; from pathlib import Path; p=Path(sys.argv[1]); sys.path.insert(0,str(p)); '
        'import zeroconf,ifaddr; from zeroconf._protocol import incoming; '
        'assert all(Path(m.__file__).is_relative_to(p) for m in [zeroconf,ifaddr,incoming]); '
        'assert zeroconf.__version__ == sys.argv[2] and Path(incoming.__file__).suffix == ".pyd"',
        str(actual), ver], check=True)
    print(ver, 'same sdist/wheel version and COPYING; staged metadata/license and', len(pyds), 'native extension(s) byte match; staged native parser imports', flush=True)

assert r.verify_packaged_license_payloads(stage_a, dependency_root='site-packages', license_paths=(old_license,))
try:
    r.verify_packaged_license_payloads(stage_b, dependency_root='site-packages', license_paths=(old_license,))
except RuntimeError as e:
    assert old_license in str(e)
    print('candidate rejects stale release license path:', old_license, flush=True)
else:
    raise AssertionError('stale license path passed')
assert r.verify_packaged_license_payloads(stage_b, dependency_root='site-packages', license_paths=(new_license,))

srcdir = stage_b/'third_party/soxr'
srcdir.mkdir(parents=True, exist_ok=True)
shutil.copyfile(source/'src/puripuly_heart/data/licenses/COPYING.LGPL-2.1.txt', srcdir/r.SOXR_LICENSE_FILENAME)
archive = srcdir/'PuriPulyHeart-soxr-third-party-source-bundle.zip'
manifest = root/'prepared.json'
manifest.write_text(json.dumps({'third_party_source_bundle_path': str(archive)}), encoding='utf8')
source_name = f'zeroconf-{new[0]}.tar.gz'
source_row = {'name': 'python-zeroconf', 'filename': source_name, 'url': new[3],
              'license': 'LGPL-2.1-or-later', 'modifications': []}
for ver in (old[0], new[0]):
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as w:
        w.writestr('manifest.json', json.dumps({'zeroconf_version': new[0], 'sources': [source_row]}))
        w.write(root/'wheels'/f'zeroconf-{ver}.tar.gz', source_name)
    assert r.verify_soxr_packaging(stage_b, source, manifest)['bundle']['sources'] == [{'filename': source_name}]
    with zipfile.ZipFile(archive) as w:
        valid = sha(w.read(source_name)) == new[2]
        assert valid == (ver == new[0])
        if valid:
            row = json.loads(w.read('manifest.json'))['sources'][0]
            assert row == source_row
    print('source slice, archived bytes', ver, ': membership accepted; SHA match:', valid, flush=True)
```

</details>


<details>
<summary><code>pin_probe.ps1</code></summary>

```powershell
$ErrorActionPreference = 'Stop'
$path = Join-Path $PSScriptRoot 'source/scripts/ci/prepare-soxr-release-inputs.ps1'
$script = Get-Content -LiteralPath $path -Raw -Encoding utf8
$guardText = [regex]::Match($script, '(?ms)^if \(\$uvLock -notmatch[^\r\n]*name = "zeroconf"[^\r\n]*\r?\n[^\r\n]+\r?\n\}').Value
if (!$guardText) { throw 'No stage-1 zeroconf lock guard found' }
$guard = [scriptblock]::Create($guardText)
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::OpenRead((Join-Path $PSScriptRoot 'source.zip'))
try {
    $reader = [IO.StreamReader]::new($archive.GetEntry('uv.lock').Open())
    try { $uvLock = $reader.ReadToEnd() } finally { $reader.Dispose() }
} finally { $archive.Dispose() }
& $guard
Write-Output 'Unmodified release pin accepted original lock (0.150.0).'
$uvLock = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'source/uv.lock') -Raw -Encoding utf8
try {
    & $guard
    throw 'Unmodified release pin unexpectedly accepted candidate lock.'
} catch {
    if ($_.Exception.Message -ne 'uv.lock no longer pins zeroconf 0.150.0') { throw }
    Write-Output "Unmodified release pin rejected resolved candidate lock: $($_.Exception.Message)"
}
```

</details>
