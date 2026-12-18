"""Rebuild the frozen conversational ASR inputs from publisher audio, without ASR."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import shutil
import tarfile
import unicodedata
import wave
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation
from scipy.signal import resample_poly

BENCHMARK = Path(__file__).resolve().parent
RATE = 16000
CONTROL_SEED = 30820261027
BUCKETS = ("short", "medium", "long")
JA_SPEAKERS = ("spk01", "spk02", "spk03", "spk04", "spk05", "spk06", "spk09", "spk10")


def sha(data):
    return hashlib.sha256(data).hexdigest()


@cache
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_bytes(obj, lines=False):
    values = obj if lines else [obj]
    return "".join(
        json.dumps(v, ensure_ascii=False, indent=None if lines else 2) + "\n" for v in values
    ).encode()


def emit(path, data, compare):
    if compare:
        if not path.is_file() or sha(data) != digest(path):
            raise ValueError(f"Frozen content mismatch: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return sha(data)


def keyed(seed, *parts):
    return sha(":".join((seed, *parts)).encode())


def bucket(seconds):
    if 0.5 <= seconds <= 2:
        return "short"
    if 2 < seconds <= 5:
        return "medium"
    if 5 < seconds <= 15:
        return "long"
    return None


@cache
def header(path):
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getcomptype()) != (1, 2, "NONE"):
            raise ValueError(f"Expected publisher mono PCM16: {path}")
        return w.getframerate(), w.getnframes()


def samples(path, start=0, end=None):
    hz, frames = header(path)
    a = round(start * hz)
    b = frames if end is None else round(end * hz)
    if not 0 <= a < b <= frames:
        raise ValueError(f"Out of publisher waveform bounds: {path} {a}:{b}/{frames}")
    with wave.open(str(path), "rb") as w:
        w.setpos(a)
        pcm = w.readframes(b - a)
    if len(pcm) != 2 * (b - a):
        raise ValueError(f"Truncated source PCM: {path}")
    audio = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
    if hz != RATE:
        g = math.gcd(hz, RATE)
        audio = resample_poly(audio, RATE // g, hz // g)
    return audio


def quantize(audio):
    return np.clip(np.rint(audio.astype(np.float64) * 32768), -32768, 32767)


def wav_bytes(audio):
    output = io.BytesIO()
    with wave.open(output, "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        w.writeframes(quantize(audio).astype("<i2").tobytes())
    return output.getvalue()


def activity(audio):
    padded = np.pad(audio, (0, -len(audio) % 320))
    rms = np.sqrt(np.mean(padded.reshape(-1, 320).astype(np.float64) ** 2, axis=1))
    threshold = max(10 ** (-50 / 20), float(np.max(rms)) * 10 ** (-30 / 20))
    frames = binary_dilation(
        binary_closing(rms > threshold, structure=np.ones(3)), structure=np.ones(3)
    )
    mask = np.repeat(frames, 320)[: len(audio)]
    if not mask.any():
        raise ValueError("No active speech under shared energy estimate")
    return mask


def pink(count, seed):
    white = np.random.default_rng(seed).normal(size=count)
    spectrum = np.fft.rfft(white)
    frequencies = np.fft.rfftfreq(count, 1 / RATE)
    scale = np.zeros_like(frequencies)
    scale[1:] = 1 / np.sqrt(np.maximum(frequencies[1:], 20))
    noise = np.fft.irfft(spectrum * scale, n=count)
    noise -= np.mean(noise)
    return noise.astype(np.float32)


def noisy(clean, mask, noise, snr):
    power = np.mean(clean[mask].astype(np.float64) ** 2)
    factor = math.sqrt(power / (np.mean(noise[mask].astype(np.float64) ** 2) * 10 ** (snr / 10)))
    mixed = clean + noise * factor
    gain = min(1.0, 0.98 / float(np.max(np.abs(mixed))))
    out = mixed * gain
    # Measure the exported waveform against the same gain applied to exported clean PCM.
    signal = quantize(clean[mask]) * gain
    residual = quantize(out[mask]) - signal
    measured = 10 * math.log10(np.mean(signal**2) / np.mean(residual**2))
    if abs(measured - snr) > 0.1:
        raise ValueError(f"Exported SNR {measured} differs from requested {snr}")
    return out, {"snr_target_db": snr, "pcm16_snr_db": measured, "joint_gain": gain}


def fetch(path, url, offline, info=None):
    if not path.is_file():
        if offline:
            raise FileNotFoundError(f"Offline source missing: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".download")
        with urlopen(url, timeout=180) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response, f, 1 << 20)
        tmp.replace(path)
    if info:
        if path.stat().st_size != info["size"]:
            raise ValueError(f"Publisher size mismatch: {path}")
        if "lfs" in info:
            ok = digest(path) == info["lfs"]["oid"]
        else:
            content = path.read_bytes()
            ok = (
                hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
                == info["oid"]
            )
        if not ok:
            raise ValueError(f"Pinned publisher object mismatch: {path}")
    return path


def in_parallel(function, items):
    with ThreadPoolExecutor(10) as pool:
        return list(pool.map(function, items))


def hf_tree(root, cfg, dirs, offline):
    inv = root / "hf-inventory.json"
    api = f"https://huggingface.co/api/datasets/{cfg['repo']}/tree/{cfg['revision']}"
    if not inv.exists():
        if offline:
            raise FileNotFoundError(inv)

        def entries(d):
            url = f"{api}/{d}?limit=1000"
            records = []
            while url:
                with urlopen(url, timeout=60) as response:
                    records.extend(json.load(response))
                    match = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
                    url = match[1] if match else None
            return records

        result = [r for group in in_parallel(entries, dirs) for r in group if r["type"] == "file"]
        emit(inv, json_bytes(result), False)
    files = {r["path"]: r for r in json.loads(inv.read_bytes())}
    url = f"https://huggingface.co/datasets/{cfg['repo']}/resolve/{cfg['revision']}/"
    return files, lambda name: fetch(root / name, url + name, offline, files[name])


def unpack(archive, wanted, root):
    pending = {name for name in wanted if not (root / name).exists()}
    if pending:
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                name = member.name.removeprefix("./")
                if name not in pending or not member.isfile():
                    continue
                dst = root / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(dst.suffix + ".extract")
                with tmp.open("wb") as out:
                    shutil.copyfileobj(tar.extractfile(member), out, 1 << 20)
                tmp.replace(dst)
                pending.remove(name)
                if not pending:
                    break
        if pending:
            raise ValueError(f"Missing archive members: {sorted(pending)}")


@dataclass(frozen=True)
class Turn:
    uid: str
    session: str
    conversation: str
    dyad: str
    speaker: str
    start: float
    end: float
    ref: str
    annotation: str
    audio: str
    local_segment: bool = False
    eligible: bool = True
    waveform_seconds: float | None = None
    # Exact same-track PCM match, when required: [first, past-last), track frames, source Hz.
    pcm_match: tuple[int, int, int, int] | None = None

    @property
    def duration(self):
        return self.waveform_seconds if self.local_segment else round(self.end - self.start, 6)

    def context(self):
        return {
            "source_id": self.uid,
            "speaker": self.speaker,
            "start_s": self.start,
            "end_s": self.end,
            "reference": self.ref,
            "annotation": self.annotation,
        }


def edacc_phase_rows(td, recordings, inventory):
    """Use reviewed whole-turn IDs, not a time crop or a lexical blacklist."""
    segments = defaultdict(list)
    for line in (td / "segments").read_text().splitlines():
        uid, recording, start, end = line.split()
        segments[recording].append((float(start), float(end), uid))
    parts = {p["recording"]: p for p in inventory["parts"]}
    if (
        set(recordings) != parts.keys()
        or parts.keys() != segments.keys()
        or len(parts) != len(inventory["parts"])
    ):
        raise ValueError(
            "EdAcc phase review must cover every publisher recording part exactly once"
        )
    for recording in recordings:
        rows = sorted(segments[recording])
        positions = {uid: i for i, (_, _, uid) in enumerate(rows)}
        part = parts[recording]
        retained = bytearray(len(rows))
        previous = -1
        for region in part["regions"]:
            first, last = positions[region["first_id"]], positions[region["last_id"]]
            if (
                not previous < first <= last
                or rows[first][0] != region["start_s"]
                or max(rows[i][1] for i in range(first, last + 1)) != region["end_s"]
            ):
                raise ValueError(
                    f"EdAcc phase boundary does not match source: {recording} {region}"
                )
            retained[first : last + 1] = b"\1" * (last + 1 - first)
            previous = last
        if len(rows) != part["source_turn_count"] or sum(retained) != part["region_turn_count"]:
            raise ValueError(f"EdAcc phase turn counts do not match source: {recording}")
        # Keep all rows for the shared isolation test: an excluded turn can
        # overlap a retained one on the publisher's mixed channel.
        for (start, end, uid), member in zip(rows, retained, strict=True):
            yield uid, recording, start, end, member


def english(root, cfg, offline, check_only=False, *, inputs):
    prefix = "edacc_v1.0/"
    metadata = ["conv.list", "segments", "text", "stm", "utt2spk"]
    td = root / prefix / "test"
    files = [prefix + "test/" + n for n in metadata]
    archive = root / "edacc_v1.0.tar.gz"

    def ensure(names):
        if not all((root / n).exists() for n in names):
            if check_only:
                raise FileNotFoundError(next(root / n for n in names if not (root / n).exists()))
            fetch(archive, cfg["archive"], offline)
            with archive.open("rb") as f:
                if hashlib.file_digest(f, "md5").hexdigest() != cfg["archive_md5"]:
                    raise ValueError("EdAcc archive differs from publisher MD5")
            unpack(archive, names, root)

    ensure(files)
    binding = cfg["conversation_regions"]
    raw = (inputs / binding["path"]).read_bytes()
    if sha(raw) != binding["sha256"]:
        raise ValueError("EdAcc conversation region inventory differs from its frozen SHA-256")
    inventory = json.loads(raw)
    if inventory["source_sha256"] != {n: sha((td / n).read_bytes()) for n in metadata}:
        raise ValueError("EdAcc publisher annotations differ from the reviewed source")
    recordings = (td / "conv.list").read_text().splitlines()
    ensure([prefix + "data/" + r + ".wav" for r in recordings])

    def keyed_text(name):
        return dict(
            re.split(r"[ \t]", line, maxsplit=1)
            for line in (td / name).read_text(encoding="utf-8").splitlines()
        )

    refs, speakers = keyed_text("text"), keyed_text("utt2spk")
    stm = {
        (r, sp, float(a), float(b)): txt
        for r, _, sp, a, b, _, txt in (
            line.split(maxsplit=6) for line in (td / "stm").read_text(encoding="utf-8").splitlines()
        )
    }
    turns = []
    for uid, r, a, b, member in edacc_phase_rows(td, recordings, inventory):
        sp = speakers[uid]
        txt = stm[r, sp, a, b]
        conv = r.split("_P")[0]
        # P0/P1 are parts of one conversation. A/B are only local speaker labels.
        speaker = conv + "-" + sp.rsplit("-", 1)[-1]
        audio = f"{prefix}data/{r}.wav"
        hz, frames = header(root / audio)
        good = (
            member
            and 0 <= a < b <= frames / hz
            and txt != "IGNORE_TIME_SEGMENT_IN_SCORING"
            and not re.search(r"[<>()\[\]]", txt + refs[uid])
        )
        turns.append(
            Turn(
                uid,
                r,
                conv,
                conv,
                speaker,
                a,
                b,
                refs[uid],
                f"{prefix}test/text#{uid}",
                audio,
                eligible=good,
            )
        )
    return turns


def ja_track_header(root, cfg, files, track, offline):
    if (root / track).is_file():
        return header(root / track)
    # The pinned tracks can contain metadata *after* the data chunk as well as
    # before it. Cache just the RIFF header up to the PCM payload, keyed by LFS object.
    info = files[track]
    prefix = root / "wave-headers" / (info["lfs"]["oid"] + ".riff")
    if not prefix.is_file():
        if offline:
            raise FileNotFoundError(f"Offline RIFF header missing: {prefix} ({track})")
        url = f"https://huggingface.co/datasets/{cfg['repo']}/resolve/{cfg['revision']}/{track}"
        # Do not fetch the full recording simply to find its frame count.
        request = Request(url, headers={"Range": "bytes=0-4095"})
        with urlopen(request, timeout=60) as response:
            data = response.read(4096)
        stream = io.BytesIO(data)
        with wave.open(stream, "rb") as w:
            end = stream.tell()
            if end + w.getnframes() * w.getsampwidth() * w.getnchannels() > info["size"]:
                raise ValueError(f"RIFF data chunk exceeds publisher file size: {track}")
        emit(prefix, data[:end], False)
    return header(prefix)


def japanese(root, cfg, offline):
    dirs = [
        f"{sp}/{folder}"
        for sp in JA_SPEAKERS
        for folder in ("conf_env", "seg_info", "transcript_segment", "speech_segment", "speech")
    ]
    files, get = hf_tree(root, cfg, dirs, offline)
    configs = sorted(n for n in files if "/conf_env/" in n and n.endswith(".yaml"))
    in_parallel(get, configs)
    selected = set()
    for p in configs:
        sp, _, name = p.split("/")
        session = Path(name).stem
        if re.search(r'power:\s*category:\s*"silent"', (root / p).read_text()) or (
            sp in ("spk09", "spk10") and session == "dialogue061"
        ):
            selected.add((sp, session))
    items = defaultdict(list)
    needed = []
    for p in sorted(files):
        sp, folder, name = p.split("/")
        session = name.split("-")[0].split(".")[0]
        if (sp, session) not in selected:
            continue
        if folder == "seg_info" or (
            folder == "speech" and sp in ("spk09", "spk10") and session == "dialogue061"
        ):
            needed.append(p)
        if folder == "speech_segment":
            ref = p.replace("/speech_segment/", "/transcript_segment/").replace(".wav", ".txt")
            if files.get(ref, {}).get("size", 0):
                needed.extend((p, ref))
                items[sp, session].append((p, ref))
    in_parallel(get, needed)
    tracks = [f"{sp}/speech/{session}.wav" for sp, session in sorted(selected)]
    geometries = dict(
        zip(
            tracks,
            in_parallel(lambda track: ja_track_header(root, cfg, files, track, offline), tracks),
            strict=True,
        )
    )
    turns = []
    for sp, session in sorted(selected):
        dyad = f"pair{(int(sp[3:])+1)//2:02}"
        conversation = f"{dyad}-{session}"
        timing = f"{sp}/seg_info/{session}.txt"
        times = [
            tuple(map(float, line.split()))
            for line in (root / timing).read_text().splitlines()
            if line.strip()
        ]
        track = f"{sp}/speech/{session}.wav"
        track_hz, track_frames = geometries[track]
        whole_duration = track_frames / track_hz
        original = None
        matched = {}
        for p, ref in items[sp, session]:
            hz, frames = header(root / p)
            if hz != track_hz:
                raise ValueError(f"Segment and original sample rates differ: {p}, {track}")
            dur = frames / hz
            possible = [
                i
                for i, (a, b) in enumerate(times)
                if abs(dur - (min(whole_duration, b + 0.25) - max(0.0, a - 0.25))) <= 3 / hz
            ]
            pcm_match = None
            if (
                len(possible) != 1
                or conversation == "pair05-dialogue061"
                or times[possible[0]][1] > whole_duration
            ):
                # Require unique, exact PCM evidence for ambiguous joins, replay,
                # and an annotation ending beyond physical EOF. Never extend PCM
                # or shorten the publisher's VAD annotation to make a join pass.
                if original is None:
                    get(track)
                    with wave.open(str(root / track), "rb") as w:
                        original = w.readframes(track_frames)
                with wave.open(str(root / p), "rb") as w:
                    clip = w.readframes(frames)
                if len(clip) != frames * 2 or len(original) != track_frames * 2:
                    raise ValueError(f"Truncated source PCM: {p} or {track}")
                at = original.find(clip)
                if at >= 0 and at % 2 == 0 and original.find(clip, at + 1) == -1:
                    possible = [
                        i
                        for i, (a, b) in enumerate(times)
                        if abs(at / (2 * hz) - max(0.0, a - 0.25)) <= 3 / hz
                        and abs((at / 2 + frames) / hz - min(whole_duration, b + 0.25)) <= 3 / hz
                    ]
                    if len(possible) == 1:
                        pcm_match = at // 2, at // 2 + frames, track_frames, hz
                else:
                    possible = []
            if len(possible) == 1:
                i = possible[0]
                if i in matched:
                    raise ValueError(f"Two source segments claim {timing}:{i+1}")
                matched[i] = (p, ref, dur, pcm_match)
        for i, (a, b) in enumerate(times):
            if i in matched:
                p, ref, dur, pcm_match = matched[i]
                uid = sp + "-" + Path(p).stem
                txt = (root / ref).read_text(encoding="utf-8").rstrip("\r\n")
                turns.append(
                    Turn(
                        uid,
                        conversation,
                        conversation,
                        dyad,
                        sp,
                        a,
                        b,
                        txt,
                        ref,
                        p,
                        True,
                        True,
                        dur,
                        pcm_match,
                    )
                )
            else:
                turns.append(
                    Turn(
                        f"{sp}-{session}-vad{i}",
                        conversation,
                        conversation,
                        dyad,
                        sp,
                        a,
                        b,
                        "",
                        f"{timing}:{i+1}",
                        track,
                        eligible=False,
                    )
                )
    return turns


def magic(root, cfg, lang, offline, check_only=False):
    if lang == "ko":
        td = root / "TXT"
        if (
            not (root / "AUDIOINFO.txt").exists()
            or len(list(td.glob("*.txt"))) != 22
            or len(list((root / "WAV").glob("*.wav"))) != 22
        ):
            files, get = hf_tree(root, cfg, ["", "WAV", "TXT"], offline)
            in_parallel(
                get,
                [
                    p
                    for p in files
                    if p.startswith(("WAV/", "TXT/"))
                    or p in ("README.md", "README.txt", "AUDIOINFO.txt", "SPKINFO.txt")
                ],
            )
    else:
        td = root / "MDT2021S003/TXT"
        stems = cfg["test_recordings"]
        if len(stems) != 43 or len(set(stems)) != 43:
            raise ValueError("Expected 43 official Mandarin test conversations")
        needed = [
            f"MDT2021S003/{sub}/{s}.{ext}"
            for sub, ext in [("WAV", "wav"), ("TXT", "txt")]
            for s in stems
        ]
        needed.append(cfg["test_partition"])
        if not all((root / n).exists() for n in needed):
            if check_only:
                raise FileNotFoundError(next(root / n for n in needed if not (root / n).exists()))
            archive = fetch(root / "archive/MagicData-RAMC.tar.gz", cfg["archive"], offline)
            if digest(archive) != cfg["archive_sha256"]:
                raise ValueError("RAMC archive digest mismatch")
            unpack(archive, needed, root)
        partition = root / cfg["test_partition"]
        if digest(partition) != cfg["test_partition_sha256"]:
            raise ValueError("RAMC publisher test partition digest mismatch")
        published_frames = {
            Path(name).stem: int(frames)
            for name, frames in (
                line.split("\t") for line in partition.read_text().splitlines()[1:]
            )
        }
        if published_frames.keys() != set(stems):
            raise ValueError("RAMC recording set differs from publisher test partition")
    turns = []
    texts = sorted(td.glob("*.txt")) if lang == "ko" else [td / f"{s}.txt" for s in stems]
    if lang == "ko" and len(texts) != 22:
        raise ValueError("Expected 22 Korean source tracks")
    for path in texts:
        stem = path.stem
        session = stem.rsplit("_0_", 1)[0] if lang == "ko" else stem
        prefix = path.parent.parent.relative_to(root)
        audio = (prefix / "WAV" / f"{stem}.wav").as_posix()
        hz, frames = header(root / audio)
        if lang == "zh" and (hz != RATE or frames != published_frames[stem]):
            raise ValueError(f"RAMC recording header differs from publisher test inventory: {stem}")
        for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            interval, sp, _, txt = line.split("\t", 3)
            a, b = map(float, interval.strip("[]").split(","))
            uid = f"{stem}-L{i:04}"
            slate = re.search(
                r"매직\s*데이터|(?:녹음|포즈|일시\s*정지|끝낼 땐|일시정지)|开始录音|录音结束|语音采集|[爱愛]数智慧|魔数智擎",
                txt,
            )
            good = (
                sp not in ("", "0", "G00000000")
                and (lang != "ko" or stem.endswith("_" + sp))
                and not slate
                and b <= frames / hz
                and a >= 0
            )
            turns.append(
                Turn(
                    uid,
                    session,
                    session,
                    session.split("_")[0],
                    sp,
                    a,
                    b,
                    txt,
                    f"{path.relative_to(root).as_posix()}:{i}",
                    audio,
                    eligible=bool(good),
                )
            )
    return turns


def group_turns(turns):
    groups = defaultdict(list)
    for t in turns:
        groups[t.session].append(t)
    return {s: sorted(rows, key=lambda t: (t.start, t.end, t.uid)) for s, rows in groups.items()}


def lexical(t):
    return t.eligible and any(c.isalnum() for c in t.ref) and not re.search(r"[<>\[\]+【】]", t.ref)


def eligible(groups, reserved):
    candidates = []
    for rows in groups.values():
        previous_end = -1
        for i, t in enumerate(rows):
            isolated = previous_end <= t.start and (
                i + 1 == len(rows) or t.end <= rows[i + 1].start
            )
            previous_end = max(previous_end, t.end)
            if isolated and t.conversation != reserved and lexical(t) and bucket(t.duration):
                candidates.append(t)
    return candidates


def replay_window(lang, groups, seed):
    if lang == "en":
        session, start = "EDACC-C08", 352
    elif lang == "ja":
        session, start = "pair05-dialogue061", 0
    else:
        # Korean partner clocks are not certified synchronized. Never mix them or
        # use one file's transcript as the other's reference.
        views = groups
        n_speakers = 2
        if lang == "ko":
            views = defaultdict(list)
            for rows in groups.values():
                for t in rows:
                    views[Path(t.audio).stem].append(t)
            n_speakers = 1
        for session in sorted(views, key=lambda s: keyed(seed, "replay", s)):
            rows = views[session]
            for start in range(30, int(max(t.end for t in rows)) - 120):
                selected = [t for t in rows if t.start < start + 120 and t.end > start]
                if (
                    len(selected) >= 8
                    and len({t.speaker for t in selected}) == n_speakers
                    and all(
                        t.start >= start and t.end <= start + 120 and lexical(t) for t in selected
                    )
                ):
                    return session, start, selected
        raise ValueError(f"No complete source-annotated 120s window: {lang}")
    selected = [t for t in groups[session] if t.start < start + 120 and t.end > start]
    if (
        len(selected) != {"en": 24, "ja": 12}[lang]
        or len({t.speaker for t in selected}) != 2
        or not all(t.start >= start and t.end <= start + 120 and t.ref for t in selected)
        or (lang == "en" and any(not t.eligible for t in selected))
    ):
        raise ValueError(f"Publisher replay edge, speaker or reference changed: {lang}")
    return session, start, selected


def self_speaker(replay_turns, seed):
    speech = Counter()
    for t in replay_turns:
        speech[t.speaker] += t.end - t.start
    return min(speech, key=lambda s: (-speech[s], keyed(seed, "self-replay", s)))


def choose(candidates, cfg, seed):
    cap = cfg["caps"]
    uses = {k: Counter() for k in cap}
    selections = []
    counts = Counter()
    ranks = {t.uid: keyed(seed, "rank", t.uid) for t in candidates}

    def pick(options):
        def available(t):
            return counts[bucket(t.duration)] < cfg["per_bin"] and all(
                uses[k][getattr(t, k)] < v for k, v in cap.items()
            )

        def order(t):
            return tuple(uses[k][getattr(t, k)] for k in ("dyad", "conversation", "speaker")) + (
                ranks[t.uid],
            )

        chosen = min(
            (t for t in options if t.uid not in taken and available(t)), key=order, default=None
        )
        if chosen is None:
            raise ValueError(f"Cannot fill source quotas/caps; counts={counts}")
        for k in uses:
            uses[k][getattr(chosen, k)] += 1
        counts[bucket(chosen.duration)] += 1
        selections.append(chosen)
        taken.add(chosen.uid)
        return chosen

    anchors = {}
    taken = set()
    for feature, pattern in cfg["anchors"].items():
        t = pick(t for t in candidates if re.search(pattern, t.ref, re.I))
        anchors[feature] = t.uid
    for b in BUCKETS:
        options = [t for t in candidates if bucket(t.duration) == b]
        while counts[b] < cfg["per_bin"]:
            pick(options)
    selected = sorted(selections, key=lambda t: (BUCKETS.index(bucket(t.duration)), ranks[t.uid]))
    return selected, noise_parents(selected, seed), anchors


def noise_parents(selected, seed):
    return {
        t.uid
        for b in BUCKETS
        for t in sorted(
            (x for x in selected if bucket(x.duration) == b),
            key=lambda t: keyed(seed, "noise-parent", t.uid),
        )[:10]
    }


def repeat_key(text):
    return "".join(
        c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c)[0] in "LN"
    )


@dataclass(frozen=True)
class PublisherPCM:
    track: str
    first_frame: int
    past_last_frame: int
    sample_rate: int
    pcm_sha256: str
    exact: bool


def publisher_pcm(track, original, clip, vad_start, sample_rate):
    """Locate a whole publisher segment near its padded VAD start on the source track."""
    frames = len(clip) // 2
    expected = int(max(0, vad_start - 0.25) * sample_rate)
    lo = max(0, expected - 3)
    hi = min(len(original) // 2, expected + frames + 3)
    matches = [
        first for first in range(lo, hi - frames + 1) if original.startswith(clip, 2 * first)
    ]
    exact = len(matches) == 1
    if exact:
        lo = matches[0]
        hi = lo + frames
    return PublisherPCM(track, lo, hi, sample_rate, sha(clip), exact)


def ja_publisher_pcm(root, cfg, candidates, offline):
    _, get = hf_tree(root, cfg, (), offline)
    tracks = defaultdict(list)
    for t in candidates:
        clip = Path(t.audio)
        track = clip.parent.parent / "speech" / f"{clip.stem.partition('-')[0]}.wav"
        tracks[track.as_posix()].append(t)

    def inspect(track):
        with wave.open(str(get(track)), "rb") as w:
            rate = w.getframerate()
            original = w.readframes(w.getnframes())
        result = {}
        for t in tracks[track]:
            with wave.open(str(root / t.audio), "rb") as w:
                clip = w.readframes(w.getnframes())
            result[t.uid] = publisher_pcm(track, original, clip, t.start, rate)
        return result

    return {uid: pcm for group in in_parallel(inspect, tracks) for uid, pcm in group.items()}


def pcm_intersection(a, b):
    if a.sample_rate != b.sample_rate:
        raise ValueError("Same-dialogue publisher tracks must share a sample clock")
    return min(a.past_last_frame, b.past_last_frame) - max(a.first_frame, b.first_frame)


def pcm_conflicts(candidates, geometry):
    conflicts = {t.uid: set() for t in candidates}
    conversations, payloads = defaultdict(list), defaultdict(list)
    for t in candidates:
        pcm = geometry[t.uid]
        related = conflicts[t.uid]
        for uid in conversations[t.conversation]:
            if pcm_intersection(pcm, geometry[uid]) > 0:
                related.add(uid)
        related.update(payloads[pcm.pcm_sha256])
        for uid in related:
            conflicts[uid].add(t.uid)
        conversations[t.conversation].append(t.uid)
        payloads[pcm.pcm_sha256].append(t.uid)
    return conflicts


def extend(candidates, locked, policy, geometry, conflicts):
    """Add clips to a locked selection under explicit totals, without revisiting it."""
    caps, quotas = policy["caps"], policy["quotas"]
    uses = {k: Counter(getattr(t, k) for t in locked) for k in caps}
    counts = Counter(bucket(t.duration) for t in locked)
    seen = {repeat_key(t.ref) for t in locked}
    taken = {t.uid for t in locked}
    excluded = {x["source_annotation_id"] for x in policy["exclusions"]}
    ranks = {t.uid: keyed(policy["seed"], "rank", t.uid) for t in candidates}
    added = []
    for b in policy["bin_order"]:
        while counts[b] < quotas[b]:
            options = [
                t
                for t in candidates
                if bucket(t.duration) == b
                and t.uid not in taken
                and t.uid not in excluded
                and geometry[t.uid].exact
                and not conflicts[t.uid] & taken
                and repeat_key(t.ref) not in seen
                and all(uses[k][getattr(t, k)] < v for k, v in caps.items())
            ]
            if not options:
                raise ValueError(
                    f"Source pool cannot fill {b} quota under caps: {counts[b]}/{quotas[b]}"
                )
            chosen = min(
                options,
                key=lambda t: (
                    *(uses[k][getattr(t, k)] for k in policy["tie_break"]),
                    ranks[t.uid],
                ),
            )
            for k in uses:
                uses[k][getattr(chosen, k)] += 1
            counts[b] += 1
            seen.add(repeat_key(chosen.ref))
            taken.add(chosen.uid)
            added.append(chosen)
    return sorted(added, key=lambda t: (BUCKETS.index(bucket(t.duration)), ranks[t.uid]))


def check_extension(candidates, locked, added, policy, geometry, conflicts):
    chosen = [*locked, *added]
    ids = {t.uid for t in chosen}
    excluded = {x["source_annotation_id"] for x in policy["exclusions"]}
    keys = {repeat_key(t.ref) for t in locked}
    repeated = False
    for t in added:
        repeated = repeated or repeat_key(t.ref) in keys
        keys.add(repeat_key(t.ref))
    if (
        len(ids) != len(chosen)
        or not ids <= {t.uid for t in candidates}
        or excluded & ids
        or repeated
        or Counter(bucket(t.duration) for t in chosen) != Counter(policy["quotas"])
        or any(
            max(Counter(getattr(t, k) for t in chosen).values()) > cap
            for k, cap in policy["caps"].items()
        )
    ):
        raise ValueError("Selection violates the declared pool, quotas, caps or repeat limit")
    for t in added:
        if not geometry[t.uid].exact:
            raise ValueError(f"Added clip has no unique exact source PCM match: {t.uid}")
        if partners := conflicts[t.uid] & ids:
            raise ValueError(
                f"Added clip overlaps or duplicates source PCM: {t.uid}, {sorted(partners)}"
            )


def pcm_selection_audit(candidates, locked, added, geometry, conflicts):
    locked_by_id = {t.uid: t for t in locked}
    added_ids = {t.uid for t in added}
    picked = locked_by_id.keys() | added_ids
    locked_repeats = {repeat_key(t.ref) for t in locked}
    exact = [t for t in candidates if t.uid not in locked_by_id and geometry[t.uid].exact]
    after_locked = [t for t in exact if not conflicts[t.uid] & locked_by_id.keys()]
    eligible = [t for t in after_locked if repeat_key(t.ref) not in locked_repeats]

    def counts(turns):
        values = Counter(bucket(t.duration) for t in turns)
        return {b: values[b] for b in BUCKETS}

    exceptions = []
    for t in locked:
        for other in sorted(conflicts[t.uid] & locked_by_id.keys()):
            if t.uid < other:
                a, b = geometry[t.uid], geometry[other]
                exceptions.append(
                    {
                        "source_annotation_ids": [t.uid, other],
                        "same_track": a.track == b.track,
                        "overlapping_frames": (
                            max(0, pcm_intersection(a, b))
                            if t.conversation == locked_by_id[other].conversation
                            else None
                        ),
                        "both_exact": a.exact and b.exact,
                        "duplicate_pcm": a.pcm_sha256 == b.pcm_sha256,
                    }
                )

    return {
        "outside_locked_exact_by_bin": counts(exact),
        "after_locked_pcm_conflicts_by_bin": counts(after_locked),
        "after_locked_pcm_and_text_conflicts_by_bin": counts(eligible),
        "after_locked_pcm_and_text_conflicts_by_dyad": {
            dyad: counts(t for t in eligible if t.dyad == dyad)
            for dyad in sorted({t.dyad for t in candidates})
        },
        "legacy_without_exact_pcm": sorted(uid for uid in locked_by_id if not geometry[uid].exact),
        "legacy_only_exceptions": exceptions,
        "excluded_without_exact_pcm": sorted(
            t.uid for t in candidates if t.uid not in locked_by_id and not geometry[t.uid].exact
        ),
        "unselected_exact_pcm_conflicts_with_selected": {
            t.uid: sorted(conflicts[t.uid] & picked)
            for t in exact
            if t.uid not in added_ids and conflicts[t.uid] & picked
        },
    }


def distribution(members, cohorts):
    tables = {}
    for name, field in (
        ("length_bucket", None),
        ("speaker_id", "speaker"),
        ("dyad_id", "dyad"),
        ("conversation_id", "conversation"),
    ):
        table = defaultdict(Counter)
        for cohort, t in members:
            value = bucket(t.duration) if field is None else getattr(t, field)
            table[value][cohort] += 1
        keys = BUCKETS if field is None else sorted(table)
        tables[name] = {
            k: {**{c: table[k][c] for c in cohorts}, "total": sum(table[k].values())} for k in keys
        }
    return tables


def selection_record(lang, cfg, policy_path, turns, candidates, members, replay_conversation):
    policy = json.loads(policy_path.read_bytes())
    cohorts = tuple(policy["cohorts"].values())
    locked = {t.uid for cohort, t in members if cohort == policy["cohorts"]["locked"]}
    remaining = [t for t in candidates if t.uid not in locked]
    locked_text = {repeat_key(t.ref) for _, t in members if t.uid in locked}

    def by(field):
        table = defaultdict(Counter)
        for t in remaining:
            table[getattr(t, field)][bucket(t.duration)] += 1
        return {k: {b: table[k][b] for b in BUCKETS} for k in sorted(table)}

    return {
        "language": lang,
        "selection_policy_sha256": digest(policy_path),
        "source_revision": cfg["revision"],
        "pool": {
            "speaker_tracks": len({(t.speaker, t.conversation) for t in turns}),
            "conversations": len({t.conversation for t in turns}),
            "reserved_replay_conversation": replay_conversation,
            "publisher_vad_turns": len(turns),
            "transcribed_publisher_segments": sum(t.eligible for t in turns),
            "eligible_by_bin": {
                b: sum(bucket(t.duration) == b for t in candidates) for b in BUCKETS
            },
            "eligible_after_locked_by_bin": {
                b: sum(bucket(t.duration) == b for t in remaining) for b in BUCKETS
            },
            "eligible_after_locked_by_dyad": by("dyad"),
            "eligible_after_locked_by_speaker": by("speaker"),
            "eligible_after_locked_by_conversation": by("conversation"),
            "eligible_after_locked_repeating_locked_text": sum(
                repeat_key(t.ref) in locked_text for t in remaining
            ),
        },
        "achieved": distribution(members, cohorts),
        "entries": [
            {
                "id": f"{lang}-{t.uid}",
                "source_annotation_id": t.uid,
                "cohort": cohort,
                "length_bucket": bucket(t.duration),
                "speaker_id": t.speaker,
                "dyad_id": t.dyad,
                "conversation_id": t.conversation,
                "source_start_s": t.start,
                "source_end_s": t.end,
                "source_annotation": t.annotation,
                "source_audio_path": t.audio,
            }
            for cohort, t in members
        ],
    }


def expanded_selection(args, lang, cfg, seed, turns, candidates, replay_conversation, geometry):
    """Lock the earlier selection and add only declared clips; never reselect outside --freeze."""
    policy_path = args.inputs / cfg["expansion"]
    policy = json.loads(policy_path.read_bytes())
    locked_name, added_name = policy["cohorts"]["locked"], policy["cohorts"]["added"]
    conflicts = pcm_conflicts(candidates, geometry)
    if args.freeze:
        locked, _, _ = choose(candidates, cfg, seed)
        added = extend(candidates, locked, policy, geometry, conflicts)
    else:
        frozen = json.loads((args.inputs / policy["files"]["selection"]).read_bytes())
        pool = {t.uid: t for t in candidates}
        missing = [
            e["source_annotation_id"]
            for e in frozen["entries"]
            if e["source_annotation_id"] not in pool
        ]
        if missing or {e["cohort"] for e in frozen["entries"]} != {locked_name, added_name}:
            raise ValueError(
                f"Frozen selection is not reproducible from eligible sources: {missing}"
            )
        locked, added = (
            [pool[e["source_annotation_id"]] for e in frozen["entries"] if e["cohort"] == name]
            for name in (locked_name, added_name)
        )
    if (
        sha("".join(t.uid + "\n" for t in locked).encode())
        != policy["legacy"]["source_annotation_ids_sha256"]
    ):
        raise ValueError("Locked selection differs from its frozen baseline")
    check_extension(candidates, locked, added, policy, geometry, conflicts)
    members = [(locked_name, t) for t in locked] + [(added_name, t) for t in added]
    record = selection_record(
        lang, cfg, policy_path, turns, candidates, members, replay_conversation
    )
    record["publisher_pcm_audit"] = pcm_selection_audit(
        candidates, locked, added, geometry, conflicts
    )
    for entry in record["entries"]:
        entry["publisher_pcm"] = asdict(geometry[entry["source_annotation_id"]])
    return members, record, policy


CARD_FIELDS = (
    "language",
    "clean_id",
    "cohort",
    "reference",
    "reference_sha256",
    "meaning_status",
    "meaning_note",
    "punctuation_status",
    "punctuation_note",
    "source_review",
)
REVIEW_FIELDS = (
    "source_revision",
    "source_annotation_id",
    "source_annotation",
    "speaker_id",
    "dyad_id",
    "conversation_id",
)


def check_cards(path, rows):
    """Require exactly one source-only meaning/punctuation card per clean input."""
    clean = {r["id"]: r for r in rows if r["variant"] == "clean"}
    seen = set()
    summary = defaultdict(Counter)
    for line in path.read_bytes().splitlines():
        card = json.loads(line)
        row = clean.get(card.get("clean_id"))
        review = card.get("source_review")
        if (
            tuple(card) != CARD_FIELDS
            or row is None
            or card["clean_id"] in seen
            or any(
                card[k] != row[k] for k in ("language", "cohort", "reference", "reference_sha256")
            )
            or card["reference_sha256"] != sha(card["reference"].encode())
            or card["meaning_status"] not in ("clear", "uncertain")
            or card["punctuation_status"] not in ("assessable", "unassessable")
            or not all(
                isinstance(card[k], str) and card[k].strip()
                for k in ("meaning_note", "punctuation_note")
            )
            or not isinstance(review, dict)
            or any(review.get(k) != row[k] for k in REVIEW_FIELDS)
            or review.get("listening_performed") is not False
            or review.get("candidate_outputs_used") is not False
        ):
            raise ValueError(f"Invalid source-only card: {card.get('clean_id')}")
        seen.add(card["clean_id"])
        for k in ("meaning_status", "punctuation_status"):
            summary[f"{card['cohort']}:{k}"][card[k]] += 1
    if seen != clean.keys():
        raise ValueError(f"Cards must cover each clean input once: {sorted(clean.keys() - seen)}")
    return {
        "cards": len(seen),
        "sha256": digest(path),
        **{k: dict(v) for k, v in sorted(summary.items())},
    }


def render(args, lang, cfg, seed):
    root = args.data_root / "sources" / lang
    if not args.check_only:
        root.mkdir(parents=True, exist_ok=True)
    if lang == "en":
        turns = english(root, cfg, args.offline, args.check_only, inputs=args.inputs)
    elif lang == "ja":
        turns = japanese(root, cfg, args.offline)
    else:
        turns = magic(root, cfg, lang, args.offline, args.check_only)
    groups = group_turns(turns)
    session, start, replay_turns = replay_window(lang, groups, seed)
    candidates = eligible(groups, replay_turns[0].conversation)
    cohorts = {}
    if "expansion" in cfg:
        geometry = ja_publisher_pcm(root, cfg, candidates, args.offline)
        members, record, policy = expanded_selection(
            args, lang, cfg, seed, turns, candidates, replay_turns[0].conversation, geometry
        )
        selected = [t for _, t in members]
        cohorts = {t.uid: cohort for cohort, t in members}
        paired = noise_parents(
            [t for cohort, t in members if cohort == policy["cohorts"]["locked"]], seed
        )
        anchors = None
    else:
        selected, paired, anchors = choose(candidates, cfg, seed)
    rows = []
    cards = []
    derivatives = []
    clean_hashes = set()

    def save_audio(filename, audio):
        path = f"{lang}/{filename}.wav"
        return {
            "path": path,
            "sha256": emit(args.data_root / path, wav_bytes(audio), args.check_only),
        }

    for t in selected:
        clean_id = f"{lang}-{t.uid}"
        audio = samples(
            root / t.audio, 0 if t.local_segment else t.start, None if t.local_segment else t.end
        )
        duration = len(audio) / RATE
        if bucket(duration) != bucket(t.duration):
            raise ValueError(f"Export changes duration bin: {clean_id}, {duration} vs {t.duration}")
        mask = activity(audio)
        source = {
            "source": cfg["dataset"],
            "source_revision": cfg["revision"],
            "split": cfg["split"],
            "license": cfg["license"],
            "speaker_id": t.speaker,
            "conversation_id": t.conversation,
            "dyad_id": t.dyad,
            "source_recording_id": t.session,
            "source_start_s": t.start,
            "source_end_s": t.end,
            "source_annotation_id": t.uid,
            "source_annotation": t.annotation,
            "source_audio_path": t.audio,
            "source_audio_sha256": digest(root / t.audio),
            "source_entire_segment": t.local_segment,
        }
        if t.pcm_match is not None:
            first, stop, total, hz = t.pcm_match
            source["exact_source_pcm"] = {
                "first_frame": first,
                "past_last_frame": stop,
                "track_frames": total,
                "sample_rate": hz,
                "timing_basis": "source_start_s/end_s are unmodified VAD annotations, not PCM boundaries",
            }
        row = {
            "id": clean_id,
            "language": lang,
            "variant": "clean",
            "noise_pair_id": None,
            "reference": t.ref,
            "reference_sha256": sha(t.ref.encode()),
            "duration_s": duration,
            "length_bucket": bucket(duration),
            "group": bucket(duration),
            "noise_pair_selected": t.uid in paired,
            "active_fraction": float(mask.mean()),
            **source,
            **save_audio(clean_id, audio),
        }
        if cohorts:
            row["cohort"] = cohorts[t.uid]
            if row["cohort"] == policy["cohorts"]["added"] and row["sha256"] in clean_hashes:
                raise ValueError(f"Added clip duplicates rendered clean PCM: {clean_id}")
            clean_hashes.add(row["sha256"])
        rows.append(row)
        neighbors = groups[t.session]
        if lang == "ko":
            neighbors = [n for n in neighbors if n.audio == t.audio]
        idx = neighbors.index(t)
        cards.append(
            {
                "language": lang,
                "clean_id": clean_id,
                "reference": t.ref,
                "reference_sha256": row["reference_sha256"],
                "source": source,
                "previous": neighbors[idx - 1].context() if idx else None,
                "next": neighbors[idx + 1].context() if idx + 1 < len(neighbors) else None,
            }
        )
        if cohorts:
            cards[-1]["cohort"] = cohorts[t.uid]
        if t.uid in paired:
            noise_seed = int(keyed(seed, "noise", clean_id)[:16], 16)
            noise = pink(len(audio), noise_seed)
            for snr in (15, 5):
                variant = f"noise{snr}"
                uid = f"{clean_id}-{variant}"
                augmented, stats = noisy(audio, mask, noise, snr)
                derivatives.append(
                    {
                        **row,
                        "id": uid,
                        "variant": variant,
                        "noise_pair_id": clean_id,
                        "noise": {**stats, "seed": noise_seed},
                        **save_audio(uid, augmented),
                    }
                )
    rows.extend(sorted(derivatives, key=lambda r: -r["noise"]["snr_target_db"]))
    for i, d in enumerate((1.0, 2.0, 3.0, 2.5, 4.0)):
        uid = f"{lang}-control-{i}"
        n = round(RATE * d)
        audio = np.zeros(n, np.float32) if i < 2 else pink(n, CONTROL_SEED + i) * 0.01
        control = {
            "id": uid,
            "language": lang,
            "variant": "control",
            "group": "control",
            "noise_pair_id": None,
            "reference": "",
            "duration_s": d,
            "control": "silence" if i < 2 else "pink noise only",
            **save_audio(uid, audio),
        }
        if cohorts:
            control["cohort"] = None
        rows.append(control)
    tracks = sorted(
        {t.audio if lang != "ja" else f"{t.speaker}/speech/dialogue061.wav" for t in replay_turns}
    )
    mixed = None
    for track in tracks:
        audio = samples(root / track, start, start + 120)
        if len(audio) != 120 * RATE:
            raise ValueError(f"Incomplete source replay track: {track}")
        if mixed is None:
            mixed = audio
        else:
            mixed += audio
    mixed /= len(tracks)
    mask = activity(mixed)
    noise_seed = int(keyed(seed, "replay-noise", lang)[:16], 16)
    augmented, stats = noisy(mixed, mask, pink(len(mixed), noise_seed), 15)
    renditions = {
        v: save_audio("replay-" + v, x) for v, x in [("clean", mixed), ("noise15", augmented)]
    }
    condition = {
        "en": "Original mixed conversation.",
        "ja": "Moderate distant noise at recording (49.5 dB); publisher noise-suppressed tracks, clean means no additional noise. Sparse segment IDs matched by exact PCM to the synchronized source track and publisher VAD bounds.",
        "ko": "One continuous smartphone channel and its own publisher annotations only, not a synchronized two-party conversation. Peer speech audibility in this channel is not independently established.",
        "zh": "Publisher mixed conversation.",
    }[lang]

    def replay_turn(t):
        return {
            "id": f"{lang}-{t.uid}",
            "offset_s": t.start - start,
            "duration_s": t.end - t.start,
            "speech_end_s": t.end - start,
            "speech_end_method": "Publisher annotation end (JA publisher VAD), not a listened endpoint.",
            "reference_available": bool(t.ref),
            "reference": t.ref,
            "source_annotation": t.annotation,
            "speaker_id": t.speaker,
        }

    replay = {
        "language": lang,
        "replay_window_id": f"r2-{lang}-{session}-{start}",
        "duration_s": 120,
        "source_session": session,
        "source_start_s": start,
        "source_end_s": start + 120,
        "source_tracks": {p: digest(root / p) for p in tracks},
        "mix_policy": (
            "Arithmetic mean of synchronized source tracks at unchanged offsets."
            if len(tracks) > 1
            else "Original continuous mono source at unchanged offsets."
        ),
        "source_condition": condition,
        "paths": {v: r["path"] for v, r in renditions.items()},
        "sha256": {v: r["sha256"] for v, r in renditions.items()},
        "noise": {**stats, "seed": noise_seed},
        "turns": [replay_turn(t) for t in replay_turns],
    }
    self_replay = None
    if "self_replay" in cfg:
        speaker = self_speaker(replay_turns, seed)
        [track] = [p for p in tracks if p.split("/")[0] == speaker]
        own = samples(root / track, start, start + 120)
        mask = activity(own)
        noise_seed = int(keyed(seed, "self-replay-noise", lang)[:16], 16)
        augmented, stats = noisy(own, mask, pink(len(own), noise_seed), 15)
        renditions = {
            v: save_audio("replay-self-" + v, x)
            for v, x in [("clean", own), ("noise15", augmented)]
        }
        self_replay = {
            "language": lang,
            "replay_window_id": f"{replay['replay_window_id']}-self-{speaker}",
            "channel": "self",
            "derived_from_replay_window_id": replay["replay_window_id"],
            "speaker_id": speaker,
            "speaker_rule": (
                "Speaker with the most publisher-annotated speech seconds inside the derived "
                "replay window; ties by sha256 '<seed>:self-replay:<speaker>'. No ASR output used."
            ),
            "duration_s": 120,
            "source_session": session,
            "source_start_s": start,
            "source_end_s": start + 120,
            "source_tracks": {track: digest(root / track)},
            "mix_policy": "One speaker's own synchronized source track at unchanged offsets; not mixed.",
            "source_condition": condition
            + " Partner speech audibility in this track is not independently established.",
            "paths": {v: r["path"] for v, r in renditions.items()},
            "sha256": {v: r["sha256"] for v, r in renditions.items()},
            "noise": {**stats, "seed": noise_seed},
            "turns": [replay_turn(t) for t in replay_turns if t.speaker == speaker],
            "partner_turns": [replay_turn(t) for t in replay_turns if t.speaker != speaker],
        }
        frames = np.flatnonzero(np.diff(np.concatenate(([1], mask[::320].astype(int), [1]))))
        pauses = [int(b - a) * 0.02 for a, b in zip(frames[::2], frames[1::2], strict=True)]
    outputs = {
        f"{lang}.jsonl": json_bytes(rows, True),
        f"replay-{lang}.json": json_bytes(replay),
        f"annotation-input-{lang}.jsonl": json_bytes(cards, True),
    }
    if self_replay is not None:
        outputs[cfg["self_replay"]] = json_bytes(self_replay)
    if cohorts:
        outputs[policy["files"]["selection"]] = json_bytes(record)
        cards_path = args.inputs / policy["files"]["cards"]
        card_summary = (
            check_cards(cards_path, rows)
            if cards_path.is_file() or not args.freeze
            else "missing; author before inference"
        )
    hashes = {
        name: emit(args.inputs / name, data, not args.freeze) for name, data in outputs.items()
    }
    report = {
        "language": lang,
        "seed": seed,
        "candidate_blind": True,
        "listening_performed": False,
        "source_rows": len(turns),
        "eligible_by_duration": dict(Counter(bucket(t.duration) for t in candidates)),
        "selected_by_duration": dict(Counter(bucket(t.duration) for t in selected)),
        "conversation_counts": dict(Counter(t.conversation for t in selected)),
        "dyad_counts": dict(Counter(t.dyad for t in selected)),
        "speaker_counts": dict(Counter(t.speaker for t in selected)),
    }
    if anchors is not None:
        report["coverage_anchors"] = {
            f: {"id": lang + "-" + uid, "reference": next(t.ref for t in selected if t.uid == uid)}
            for f, uid in anchors.items()
        }
    else:
        report["anchor_matches"] = {
            f: [lang + "-" + t.uid for t in selected if re.search(p, t.ref, re.I)]
            for f, p in cfg["anchors"].items()
        }
        report["selection"] = {
            "policy_sha256": record["selection_policy_sha256"],
            "pool": record["pool"],
            "publisher_pcm_audit": record["publisher_pcm_audit"],
            "achieved": record["achieved"],
            "cohorts_by_variant": {
                v: dict(Counter(str(r["cohort"]) for r in rows if r["variant"] == v))
                for v in ("clean", "noise15", "noise5", "control")
            },
            "cards": card_summary,
            "exposure_audit_sha256": digest(args.inputs / policy["files"]["exposure_audit"]),
        }
    if self_replay is not None:
        report["self_replay"] = {
            "replay_window_id": self_replay["replay_window_id"],
            "speaker_id": self_replay["speaker_id"],
            "turns": len(self_replay["turns"]),
            "partner_turns": len(self_replay["partner_turns"]),
            "source_energy_pauses_ge_500ms": {
                "count": sum(p >= 0.5 for p in pauses),
                "seconds": round(sum(p for p in pauses if p >= 0.5), 2),
                "method": "Shared 20-ms activity estimate on clean PCM; not Silero VAD.",
            },
        }
    report |= {
        "variants": dict(Counter(r["variant"] for r in rows)),
        "replay_window_id": replay["replay_window_id"],
        "replay_turns": len(replay_turns),
        "input_sha256": hashes,
        "source_configuration_sha256": digest(args.inputs / "sources.json"),
        "preparation_code_sha256": digest(Path(__file__)),
    }
    emit(args.report_dir / f"preparation-{lang}.json", json_bytes(report), False)
    print(
        json.dumps({"language": lang, "variants": report["variants"], "hashes": hashes}), flush=True
    )


def application_clips(rows, cfg, seed):
    clean = {r["id"]: r for r in rows if r["variant"] == "clean"}
    critical = min(
        (r for r in clean.values() if re.search(cfg["anchors"]["number"], r["reference"], re.I)),
        key=lambda r: keyed(seed, "application-number", r["id"]),
    )
    del clean[critical["id"]]
    ordinary_roles = []
    for b in ("long", "medium", "short"):
        ordinary_roles.append(
            min(
                (r for r in clean.values() if bucket(r["duration_s"]) == b),
                key=lambda r: keyed(seed, "application-" + b, r["id"]),
            )
        )
    return [*ordinary_roles, critical]


def application_inputs(args, config):
    record = {
        "basis": (
            "Deliberate reuse of four distinct frozen primary clean PCM files per language, "
            "not independent accuracy evidence. No model outputs. First reserve the smallest "
            "seeded application-number hash among clean references matching the source number "
            "pattern; select the smallest application-{long,medium,short} hash in each duration "
            "bin after excluding the reserved parent. Unchanged mono waveform, no track mixing."
        ),
        "order": [
            "overlap:self:longer",
            "overlap:peer:ordinary",
            "back_to_back:self:short",
            "back_to_back:peer:meaning-critical",
        ],
        "languages": {},
    }
    for lang, cfg in config["languages"].items():
        manifest = args.inputs / f"{lang}.jsonl"
        rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
        locked = None
        if "expansion" in cfg:
            policy = json.loads((args.inputs / cfg["expansion"]).read_bytes())
            locked = policy["cohorts"]["locked"]
            rows = [r for r in rows if r["cohort"] == locked]
        clips = []
        for row in application_clips(rows, cfg, config["seed"]):
            path = args.data_root / row["path"]
            if digest(path) != row["sha256"] or header(path) != (
                RATE,
                round(row["duration_s"] * RATE),
            ):
                raise ValueError(f"Application fixture differs from frozen primary PCM: {path}")
            mask = activity(samples(path))
            clips.append(
                {
                    **{k: row[k] for k in ("id", "path", "sha256", "reference", "duration_s")},
                    "speech_end_s": (len(mask) - int(np.argmax(mask[::-1]))) / RATE,
                    "speech_end_method": (
                        "Last active 20-ms frame end on the exported mono PCM, bounded by file end: "
                        "frame RMS > max(-50 dBFS, peak frame RMS - 30 dB), three-frame binary "
                        "closing then three-frame dilation. Source energy estimate, not lexical truth."
                    ),
                }
            )
        record["languages"][lang] = {"manifest_sha256": digest(manifest), "clips": clips}
        if locked is not None:
            record["languages"][lang]["cohort"] = locked
    result = emit(args.application_inputs, json_bytes(record), not args.freeze)
    print(json.dumps({"application_inputs_sha256": result}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=BENCHMARK / "inputs")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--report-dir", type=Path, help="Required unless using --application-inputs.")
    p.add_argument("--language", choices=["en", "ja", "ko", "zh", "all"], default="all")
    p.add_argument(
        "--application-inputs",
        type=Path,
        help="Only derive the four-language application fixture inventory from already frozen primary inputs. Use --freeze to write; otherwise compare.",
    )
    p.add_argument(
        "--offline", action="store_true", help="Never acquire missing upstream source files."
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--freeze",
        action="store_true",
        help="Write source-derived manifests; otherwise require exact frozen manifest bytes.",
    )
    group.add_argument(
        "--check-only",
        action="store_true",
        help="Never acquire sources; reconstruct in memory and require existing WAVs and manifests to match.",
    )
    args = p.parse_args()
    args.offline = args.offline or args.check_only
    if args.application_inputs is None and args.report_dir is None:
        p.error("--report-dir is required unless using --application-inputs")
    if args.data_root.resolve() == (BENCHMARK / "data").resolve():
        p.error("Use a round-specific data root; the old PCM must not be overwritten.")
    config = json.loads((args.inputs / "sources.json").read_bytes())
    if args.application_inputs:
        if args.language != "all":
            p.error("Application fixtures require all four frozen primary manifests.")
        application_inputs(args, config)
        return
    for lang, cfg in config["languages"].items():
        if args.language in ("all", lang):
            render(args, lang, cfg, config["seed"])


if __name__ == "__main__":
    main()
