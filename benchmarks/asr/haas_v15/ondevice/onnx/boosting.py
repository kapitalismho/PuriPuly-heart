"""Zero-dependency SentencePiece BPE encoder, Vocabulary, BoostingTree, and Guards.

Mirrors ``haas_asr.vocabulary``, ``haas_asr.boosting``, and ``HaasCoreML``'s Swift
implementation so custom vocabularies work identically in ONNX Runtime without PyTorch,
NeMo, or SentencePiece installed at inference time.
"""

from __future__ import annotations

import base64
import difflib
import heapq
import json
import math
import re
import struct
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WORD_START = "\u2581"
CONTEXT_SCORE = 1.0
DEPTH_SCALING = 0.5
SPEECH_RMS = 0.012
GUARD_PUNCT = frozenset("、。？！?!,.")
GUARD_MAX_WHOLE_INSERT = 2
GUARD_MAX_EXTRA_BOOST = 3
GUARD_MAX_EXTRA_PLAIN = 4


def default_alpha(num_words: int) -> float:
    """Default boosting strength calibrated by vocabulary size (2.0 for <=20 words,
    tapering smoothly with log(N) to 1.5 around 170 words and 1.25 at >=500 words)."""
    if num_words <= 20:
        return 2.0
    t = math.log(num_words / 20.0) / math.log(500.0 / 20.0)
    raw = max(1.25, 2.0 - 0.75 * min(t, 1.0))
    return math.floor(raw * 100.0 + 0.5) / 100.0


def _clean(text: str) -> str:
    return unicodedata.normalize("NFC", text.strip())


def _katakana(text: str) -> str:
    return "".join(chr(ord(c) + 0x60) if 0x3041 <= ord(c) <= 0x3096 else c for c in text)


def _fold(c: str) -> str:
    o = ord(c)
    if 0xFF01 <= o <= 0xFF5E:
        c = chr(o - 0xFEE0)
    if c == "\u3000":
        return " "
    lower = c.lower()
    return lower if len(lower) == 1 else c


def _script(c: str) -> str:
    if "a" <= c.lower() <= "z":
        return "latin"
    if c.isdigit():
        return "digit"
    if "\u30a0" <= c <= "\u30ff" or "\u3040" <= c <= "\u309f":
        return "kana"
    if "\u3400" <= c <= "\u9fff" or c == "\u3005":
        return "kanji"
    return "other " + c


def _latin(c: str | None) -> bool:
    return c is not None and _script(c) == "latin"


def _katakana_letter(c: str | None) -> bool:
    return c is not None and ("\u30a1" <= c <= "\u30fa")


def _katakana_cont(c: str | None) -> bool:
    return c is not None and (("\u30a1" <= c <= "\u30fa") or c == "ー")


def _katakana_base(chars: str | list[str], idx: int) -> bool:
    while idx >= 0 and chars[idx] == "ー":
        idx -= 1
    return idx >= 0 and ("\u30a1" <= chars[idx] <= "\u30fa")


def word_run_start(text: str, pos: int) -> int:
    if pos <= 0:
        return 0
    folded = [_fold(c) for c in text]
    if _latin(folded[pos - 1]) and (pos == len(text) or _latin(folded[pos])):
        while pos > 0 and _latin(folded[pos - 1]):
            pos -= 1
    elif _katakana_base(folded, pos - 1) and (pos == len(text) or _katakana_cont(folded[pos])):
        while pos > 0 and _katakana_cont(folded[pos - 1]) and _katakana_base(folded, pos - 1):
            pos -= 1
    return pos


@dataclass(frozen=True)
class _Form:
    chars: str
    gaps: frozenset[int]
    write: str


def _make_form(spelling: str, write: str) -> _Form:
    chars: list[str] = []
    gaps: set[int] = set()
    for c in spelling:
        if c.isspace():
            if chars:
                gaps.add(len(chars))
            continue
        f = _fold(c)
        if chars and _script(chars[-1]) != _script(f):
            gaps.add(len(chars))
        chars.append(f)
    return _Form("".join(chars), frozenset(gaps), write)


def _match(text: str, folded: list[str], i: int, form: _Form) -> int:
    if _latin(form.chars[0]) and i > 0 and _latin(folded[i - 1]):
        return -1
    if _katakana_letter(form.chars[0]) and i > 0 and _katakana_base(folded, i - 1):
        return -1
    j = i
    for k, c in enumerate(form.chars):
        if k in form.gaps:
            while j < len(text) and text[j].isspace():
                j += 1
        if j >= len(text) or folded[j] != c:
            return -1
        j += 1
    if _latin(form.chars[-1]) and j < len(text) and _latin(folded[j]):
        return -1
    if _katakana_base(folded, j - 1) and j < len(text) and _katakana_cont(folded[j]):
        return -1
    return j


def _open(text: str, folded: list[str], i: int, form: _Form) -> bool:
    if _latin(form.chars[0]) and i > 0 and _latin(folded[i - 1]):
        return False
    if _katakana_letter(form.chars[0]) and i > 0 and _katakana_base(folded, i - 1):
        return False
    j = i
    for k, c in enumerate(form.chars):
        if k in form.gaps:
            while j < len(text) and text[j].isspace():
                j += 1
        if j >= len(text):
            return True
        if folded[j] != c:
            return False
        j += 1
    return j == len(text) and (_latin(form.chars[-1]) or _katakana_base(folded, j - 1))


class Vocabulary:
    """Custom vocabulary matching ``haas_asr.Vocabulary``."""

    def __init__(
        self,
        words: dict[str, list[str] | tuple[str, ...]] | list[str],
        alpha: float | None = None,
    ):
        if alpha is not None and (not math.isfinite(alpha) or alpha <= 0):
            raise ValueError("alpha must be a positive number")
        if not isinstance(words, dict):
            words = {w: () for w in words}
        self.words: dict[str, tuple[str, ...]] = {}
        for text, readings in words.items():
            text = _clean(text)
            if not text:
                raise ValueError("a word's written form is empty")
            if isinstance(readings, str):
                readings = [readings]
            kept = dict.fromkeys(r for r in map(_clean, readings) if r and r != text)
            self.words[text] = tuple(kept)
        self.alpha = default_alpha(len(self.words)) if alpha is None else float(alpha)

        spellings: list[str] = []
        for text, readings in self.words.items():
            for reading in readings:
                kana = all("\u3040" <= c <= "\u30ff" for c in reading)
                for variant in (reading, _katakana(reading) if kana else reading):
                    lv = variant.lower()
                    if lv not in spellings:
                        spellings.append(lv)
            lt = text.lower()
            if lt not in spellings:
                spellings.append(lt)
        self.spellings = tuple(spellings)

        forms = {}
        for text, readings in self.words.items():
            match_sps: list[str] = []
            for r in (*readings, text):
                match_sps.append(r)
                if all("\u3040" <= c <= "\u30ff" for c in r):
                    kata = _katakana(r)
                    if kata != r:
                        match_sps.append(kata)
            for sp in match_sps:
                form = _make_form(sp, text)
                if form.chars:
                    forms[(form.chars, form.write)] = form
        self._forms: dict[str, list[_Form]] = {}
        for form in sorted(forms.values(), key=lambda f: -len(f.chars)):
            self._forms.setdefault(form.chars[0], []).append(form)

    @classmethod
    def parse(cls, entries: list[str], alpha: float | None = None) -> Vocabulary:
        words: dict[str, list[str]] = {}
        for entry in entries:
            parts = re.split(r"[=＝]", entry, maxsplit=1)
            text = parts[0].strip()
            readings = re.split(r"[,、，]", parts[1]) if len(parts) > 1 else []
            words.setdefault(text, []).extend(readings)
        return cls(words, alpha=alpha)

    def __bool__(self) -> bool:
        return bool(self.words)

    def find(self, text: str) -> list[tuple[int, int, str]]:
        folded = [_fold(c) for c in text]
        found: list[tuple[int, int, str]] = []
        i = 0
        while i < len(text):
            for form in self._forms.get(folded[i], ()):
                end = _match(text, folded, i, form)
                if end > i:
                    found.append((i, end, form.write))
                    i = end
                    break
            else:
                i += 1
        return found

    def format(self, text: str) -> str:
        out: list[str] = []
        last = 0
        for start, end, write in self.find(text):
            out.append(text[last:start])
            out.append(write)
            last = end
        out.append(text[last:])
        return "".join(out)

    def unfinished(self, text: str) -> int:
        folded = [_fold(c) for c in text]
        for i in range(len(text)):
            if any(_open(text, folded, i, form) for form in self._forms.get(folded[i], ())):
                return i
        return len(text)


class _CharsMap:
    """SentencePiece Darts-clone double-array normalizer trie."""

    def __init__(self, blob: bytes):
        if len(blob) < 4:
            raise ValueError("normalisation table too short")
        (trie_size,) = struct.unpack_from("<I", blob, 0)
        if trie_size % 4 != 0 or 4 + trie_size > len(blob):
            raise ValueError("malformed normalisation table")
        self.units = struct.unpack_from(f"<{trie_size // 4}I", blob, 4)
        self.strings = blob[4 + trie_size :]

    def longest_match(self, data: bytes, pos: int) -> tuple[int, bytes] | None:
        if not self.units:
            return None
        u0 = self.units[0]
        position = (u0 >> 10) << ((u0 & (1 << 9)) >> 6)
        best: tuple[int, int] | None = None
        for i in range(pos, len(data)):
            byte = data[i]
            position ^= byte
            if position >= len(self.units):
                break
            unit = self.units[position]
            if (unit & ((1 << 31) | 0xFF)) != byte:
                break
            position ^= (unit >> 10) << ((unit & (1 << 9)) >> 6)
            if ((unit >> 8) & 1) and position < len(self.units):
                best = (i - pos + 1, self.units[position] & ((1 << 31) - 1))
        if best is None or best[1] >= len(self.strings):
            return None
        end = self.strings.find(b"\x00", best[1])
        if end < 0:
            end = len(self.strings)
        return best[0], self.strings[best[1] : end]


class TextEncoder:
    """SentencePiece BPE encoder from ``tokenizer.json`` (no sentencepiece dependency)."""

    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("model_type") != "bpe":
            raise ValueError(f"{path.name} is not a BPE tokenizer")
        self.pieces: list[str] = []
        self.scores: list[float] = []
        self.normal_ids: dict[bytes, int] = {}
        self.reserved_ids: dict[bytes, int] = {}
        self.unknown_id = -1
        for idx, (piece, score, ptype) in enumerate(data["pieces"]):
            self.pieces.append(piece)
            self.scores.append(float(score))
            raw = piece.encode("utf-8")
            if ptype == "normal":
                self.normal_ids[raw] = idx
            elif ptype == "unknown":
                self.reserved_ids[raw] = idx
                self.unknown_id = idx
            elif ptype in ("byte", "control"):
                self.reserved_ids[raw] = idx
            else:
                raise ValueError(f"unsupported piece type {ptype!r}")
        if self.unknown_id < 0:
            raise ValueError("tokenizer has no unknown piece")
        self.add_dummy_prefix = bool(data.get("add_dummy_prefix", True))
        self.remove_extra_whitespaces = bool(data.get("remove_extra_whitespaces", False))
        self.escape_whitespaces = bool(data.get("escape_whitespaces", True))
        b64 = data.get("precompiled_charsmap") or ""
        self.normalizer = _CharsMap(base64.b64decode(b64)) if b64 else None

    @property
    def vocab_size(self) -> int:
        return len(self.pieces)

    def piece_id(self, piece: str) -> int | None:
        raw = piece.encode("utf-8")
        return self.reserved_ids.get(raw, self.normal_ids.get(raw))

    def normalize(self, text: str) -> str:
        raw = text.encode("utf-8")
        pos = 0
        if self.remove_extra_whitespaces:
            while pos < len(raw) and raw[pos] == 0x20:
                pos += 1
        if pos >= len(raw):
            return ""
        space = WORD_START.encode("utf-8") if self.escape_whitespaces else b" "
        out = bytearray()
        if self.add_dummy_prefix:
            out.extend(space)
        prev_space = self.remove_extra_whitespaces
        while pos < len(raw):
            match = self.normalizer.longest_match(raw, pos) if self.normalizer else None
            if match is not None:
                consumed, repl = match
            else:
                b0 = raw[pos]
                k = 1 if b0 < 0x80 else 2 if (b0 >> 5) == 0x6 else 3 if (b0 >> 4) == 0xE else 4
                try:
                    raw[pos : pos + k].decode("utf-8")
                    consumed, repl = k, raw[pos : pos + k]
                except UnicodeDecodeError:
                    consumed, repl = 1, "\ufffd".encode()
            p = 0
            while prev_space and p < len(repl) and repl[p] == 0x20:
                p += 1
            if p < len(repl):
                chunk = repl[p:]
                if self.escape_whitespaces:
                    out.extend(chunk.replace(b" ", space))
                else:
                    out.extend(chunk)
                prev_space = repl[-1] == 0x20
            pos += consumed
            if not self.remove_extra_whitespaces:
                prev_space = False
        if self.remove_extra_whitespaces:
            while out.endswith(space):
                del out[-len(space) :]
        return out.decode("utf-8", errors="replace")

    def encode(self, text: str) -> list[int]:
        norm = self.normalize(text)
        if not norm:
            return []
        syms = [c.encode("utf-8") for c in norm]
        n = len(syms)
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n)) + [-1]
        heap: list[tuple[float, int, int, int]] = []

        def push_pair(left: int, right: int) -> None:
            if left < 0 or right < 0:
                return
            merged = syms[left] + syms[right]
            tid = self.normal_ids.get(merged)
            if tid is not None:
                heapq.heappush(heap, (-self.scores[tid], left, right, len(merged)))

        for i in range(1, n):
            push_pair(i - 1, i)
        while heap:
            _, left, right, size = heapq.heappop(heap)
            if not syms[left] or not syms[right] or len(syms[left]) + len(syms[right]) != size:
                continue
            syms[left] = syms[left] + syms[right]
            nxt[left] = nxt[right]
            if nxt[right] >= 0:
                prev[nxt[right]] = left
            syms[right] = b""
            push_pair(prev[left], left)
            push_pair(left, nxt[left])

        out: list[int] = []
        i = 0
        while i >= 0:
            piece = syms[i]
            tid = self.reserved_ids.get(piece, self.normal_ids.get(piece))
            if tid is not None and tid != self.unknown_id:
                out.append(tid)
            else:
                for byte in piece:
                    key = f"<0x{byte:02X}>".encode()
                    out.append(self.reserved_ids.get(key, self.unknown_id))
            i = nxt[i]
        return out

    def word_forms(self, word: str) -> list[list[int]]:
        ids = self.encode(word)
        if not ids:
            return [ids]
        first = self.pieces[ids[0]]
        if not first.startswith(WORD_START):
            return [ids]
        rest = first[len(WORD_START) :]
        inside: list[int] | None = []
        if rest:
            one = self.piece_id(rest)
            if one is not None:
                inside = [one]
            else:
                chars = [self.piece_id(ch) for ch in rest]
                inside = (
                    None if any(c is None for c in chars) else [c for c in chars if c is not None]
                )
        if inside is None or not (inside + ids[1:]):
            return [ids]
        return [inside + ids[1:], ids]


class BoostingTree:
    """NeMo ContextGraph phrase-boosting tree with cached ``advance(state)``."""

    ROOT = 0

    def __init__(self, vocabulary: Vocabulary, encoder: TextEncoder):
        self.alpha = float(vocabulary.alpha)
        self.vocab_size = encoder.vocab_size
        self._nodes: list[dict] = [
            {
                "token": -1,
                "token_score": 0.0,
                "node_score": 0.0,
                "is_end": False,
                "children": {},
                "order": [],
                "fail": 0,
            }
        ]
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        sequences = [seq for sp in vocabulary.spellings for seq in encoder.word_forms(sp)]
        self._build(sequences)
        self._fill_fail()

    def _build(self, sequences: list[list[int]]) -> None:
        score = CONTEXT_SCORE
        for tokens in sequences:
            node = self.ROOT
            for i, tok in enumerate(tokens):
                is_last = i == len(tokens) - 1
                children = self._nodes[node]["children"]
                if tok in children:
                    child = children[tok]
                    ts = max(score, self._nodes[child]["token_score"])
                    self._nodes[child]["token_score"] = ts
                    self._nodes[child]["node_score"] = self._nodes[node]["node_score"] + ts
                    self._nodes[child]["is_end"] = is_last or self._nodes[child]["is_end"]
                    node = child
                else:
                    ts = score * DEPTH_SCALING + math.log(i + 1) if i > 0 else score
                    child = len(self._nodes)
                    self._nodes.append(
                        {
                            "token": tok,
                            "token_score": ts,
                            "node_score": self._nodes[node]["node_score"] + ts,
                            "is_end": is_last,
                            "children": {},
                            "order": [],
                            "fail": 0,
                        }
                    )
                    children[tok] = child
                    self._nodes[node]["order"].append(tok)
                    node = child

    def _fill_fail(self) -> None:
        queue: list[int] = []
        for tok in self._nodes[self.ROOT]["order"]:
            child = self._nodes[self.ROOT]["children"][tok]
            self._nodes[child]["fail"] = self.ROOT
            queue.append(child)
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            for tok in self._nodes[cur]["order"]:
                child = self._nodes[cur]["children"][tok]
                fail = self._nodes[cur]["fail"]
                if tok in self._nodes[fail]["children"]:
                    fail = self._nodes[fail]["children"][tok]
                else:
                    fail = self._nodes[fail]["fail"]
                    while tok not in self._nodes[fail]["children"]:
                        fail = self._nodes[fail]["fail"]
                        if self._nodes[fail]["token"] == -1:
                            break
                    if tok in self._nodes[fail]["children"]:
                        fail = self._nodes[fail]["children"][tok]
                self._nodes[child]["fail"] = fail
                queue.append(child)

    def _backoff(self, s: int) -> float:
        n = self._nodes[s]
        return 0.0 if n["is_end"] else float(self._nodes[n["fail"]]["node_score"] - n["node_score"])

    def advance(self, state: int) -> tuple[np.ndarray, np.ndarray]:
        cached = self._cache.get(state)
        if cached is not None:
            return cached
        scores = np.zeros(self.vocab_size, dtype=np.float32)
        nxt = np.full(self.vocab_size, -1, dtype=np.int32)
        backoff = 0.0
        s = state
        while s != self.ROOT:
            node = self._nodes[s]
            for tok in node["order"]:
                if nxt[tok] < 0:
                    child = node["children"][tok]
                    scores[tok] = backoff + self._nodes[child]["token_score"]
                    nxt[tok] = child
            backoff += self._backoff(s)
            s = node["fail"]
        root_children = self._nodes[self.ROOT]["children"]
        for tok in range(self.vocab_size):
            if nxt[tok] < 0:
                child = root_children.get(tok)
                if child is not None:
                    scores[tok] = backoff + self._nodes[child]["token_score"]
                    nxt[tok] = child
                else:
                    scores[tok] = backoff
                    nxt[tok] = self.ROOT
        scores *= np.float32(self.alpha)
        res = (scores, nxt)
        self._cache[state] = res
        return res


def has_speech(audio: np.ndarray, sample_rate: int = 16_000, rms: float = SPEECH_RMS) -> bool:
    x = np.asarray(audio, dtype=np.float32).ravel()
    frame = int(0.03 * sample_rate)
    if x.size == 0 or frame <= 0:
        return False
    rem = (-x.size) % frame
    if rem:
        x = np.pad(x, (0, rem))
    frames = x.reshape(-1, frame)
    return bool((np.sqrt((frames * frames).mean(axis=1)) >= rms).any())


def _has_interior_punct(s: str) -> bool:
    for idx in range(1, len(s) - 1):
        c = s[idx]
        if c in GUARD_PUNCT:
            if (
                c in ".,"
                and s[idx - 1].isascii()
                and s[idx - 1].isdigit()
                and s[idx + 1].isascii()
                and s[idx + 1].isdigit()
            ):
                continue
            return True
    return False


def _script_len(s: str) -> int:
    return sum(
        (
            3
            if (
                "a" <= c <= "z"
                or "A" <= c <= "Z"
                or "\uff21" <= c <= "\uff3a"
                or "\uff41" <= c <= "\uff5a"
            )
            else (2 if ("\u3400" <= c <= "\u9fff" or c == "\u3005") else 1)
        )
        for c in s
    )


def _spoken_len_budget(
    hs: str,
    words: dict[str, tuple[str, ...]],
    spans: list[tuple[int, int, str]],
) -> int:
    reading_budget = sum(max([e - s, *(len(r) for r in words.get(w, ()))]) for s, e, w in spans)
    return max(len(hs), reading_budget, _script_len(hs))


def guarded(plain: str, boosted: str, vocabulary: Vocabulary) -> str:
    found = vocabulary.find(boosted)
    ops = difflib.SequenceMatcher(None, plain, boosted, autojunk=False).get_opcodes()
    intervals: list[list] = []
    for s, e, w in found:
        lo = hi = None
        for k, (tag, i1, i2, j1, j2) in enumerate(ops):
            touches = (
                (tag in ("replace", "insert") and s < j2 and e > j1)
                or (tag == "delete" and s < j1 < e)
                or (tag == "delete" and i2 - i1 <= 1 and j1 in (s, e))
            )
            if touches:
                if lo is None:
                    lo = k
                hi = k
        if lo is not None:
            intervals.append([lo, hi, [(s, e, w)]])
    intervals.sort(key=lambda item: item[0])
    merged: list[list] = []
    for lo, hi, f_list in intervals:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
            merged[-1][2].extend(f_list)
        else:
            merged.append([lo, hi, f_list])
    by_start = {lo: (hi, f_list) for lo, hi, f_list in merged}
    out: list[str] = []
    k = 0
    while k < len(ops):
        if k in by_start:
            hi, f_list = by_start[k]
            i1, i2 = ops[k][1], ops[hi][2]
            j1, j2 = ops[k][3], ops[hi][4]
            ps, hs = plain[i1:i2], boosted[j1:j2]
            cross_punct = _has_interior_punct(ps) and not any(c in GUARD_PUNCT for c in hs)
            pure_whole_insert = (
                i1 == i2
                and (j2 - j1) > GUARD_MAX_WHOLE_INSERT
                and any(s >= j1 and e <= j2 for s, e, _ in f_list)
            )
            too_much_boost = (len(hs) - _script_len(ps)) > GUARD_MAX_EXTRA_BOOST
            budget = _spoken_len_budget(hs, vocabulary.words, f_list)
            too_much_plain = (len(ps) - budget) > GUARD_MAX_EXTRA_PLAIN
            if (
                not cross_punct
                and not pure_whole_insert
                and not too_much_boost
                and not too_much_plain
            ):
                out.append(hs)
            else:
                out.append(ps)
            k = hi + 1
        else:
            tag, i1, i2, j1, j2 = ops[k]
            out.append(boosted[j1:j2] if tag == "equal" else plain[i1:i2])
            k += 1
    return "".join(out)


def choose(plain: str, boosted: str, vocabulary: Vocabulary, speech: bool) -> str:
    """The text to keep for one stretch of audio: the plain decode where the two agree or
    the audio has no speech, else the boosted decode's whole-word edits; written forms
    applied."""
    text = plain if boosted == plain or not speech else guarded(plain, boosted, vocabulary)
    return vocabulary.format(text)


class StreamGuard:
    """Monotonic streaming guard matching ``haas_asr.boosting.StreamGuard``."""

    _AGREED = 3

    def __init__(self, vocabulary: Vocabulary):
        self.vocabulary = vocabulary
        self.text = ""
        self._plain = 0
        self._boosted = 0

    def update(self, plain: str, boosted: str, speech: bool) -> str:
        rp, rb = plain[self._plain :], boosted[self._boosted :]
        cut = self._settled(rp, rb)
        if cut is not None:
            self.text += choose(rp[: cut[0]], rb[: cut[1]], self.vocabulary, speech)
            self._plain += cut[0]
            self._boosted += cut[1]
        return self.text

    def finish(self, plain: str, boosted: str, speech: bool) -> str:
        self.text += choose(plain[self._plain :], boosted[self._boosted :], self.vocabulary, speech)
        self._plain = len(plain)
        self._boosted = len(boosted)
        return self.text

    def _open_from(self, text: str) -> int:
        half = text.find("\ufffd")
        return min(self.vocabulary.unfinished(text), len(text) if half < 0 else half)

    def _settled(self, plain: str, boosted: str) -> tuple[int, int] | None:
        texts = (plain, boosted)
        limits = [self._open_from(t) for t in texts]
        spans = [[(s, e) for s, e, _ in self.vocabulary.find(t)] for t in texts]

        def before(pos: int, side: int) -> int:
            pos = min(pos, limits[side])
            while True:
                moved = word_run_start(texts[side], pos)
                moved = next((s for s, e in spans[side] if s < moved < e), moved)
                if moved == pos:
                    return pos
                pos = moved

        blocks = difflib.SequenceMatcher(None, plain, boosted, autojunk=False).get_matching_blocks()
        for i, j, size in reversed(blocks):
            if (i or j) and size < self._AGREED:
                continue
            end = j + size
            while True:
                moved = before(i + before(end, 1) - j, 0) - i + j
                if moved == end:
                    break
                end = moved
            if end > j:
                return i + end - j, end
        return None
