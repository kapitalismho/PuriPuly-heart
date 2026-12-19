from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from json.decoder import scanstring
from typing import Literal

from .prompt import FONT_HINTS, LAYOUT_HINTS

BBox = tuple[int, int, int, int]


class PhotoParseError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PhotoBlock:
    bbox: BBox
    source: str
    translation: str
    layout: str | None = None
    font: str | None = None


@dataclass(frozen=True, slots=True)
class BboxReady:
    index: int
    bbox: BBox
    kind: Literal["bbox_ready"] = field(default="bbox_ready", init=False)
    contour: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class SourceReady:
    index: int
    bbox: BBox
    source: str
    source_line_count: int
    kind: Literal["source_ready"] = field(default="source_ready", init=False)


@dataclass(frozen=True, slots=True)
class BlockComplete:
    index: int
    bbox: BBox
    source: str
    translation: str
    layout: str | None = None
    font: str | None = None
    kind: Literal["block_complete"] = field(default="block_complete", init=False)


PhotoParseEvent = BboxReady | SourceReady | BlockComplete

_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)\Z")
_WHITESPACE = " \t\r\n"
_STYLE_FIELD = re.compile(
    r"(?:^|[_-])(?:font|style|palette|typeface|typography|weight)(?=$|[_-]|[A-Z])"
)
_PUNCTUATION = {
    "root_colon": (":", "blocks_start"),
    "block_colon": (":", "field_value"),
    "style_colon": (":", "style_value"),
}


class PhotoBlockParser:
    def __init__(
        self, *, google: bool = False, custom: bool = False, contour: bool = False
    ) -> None:
        if contour and (not google or custom):
            raise ValueError("contour masks require Gemini")
        self._contour = contour
        self._boxes = ("bbox_2d", "box_2d", "bbox") if custom else ("box_2d" if google else "bbox",)
        if contour:
            self._boxes = ()
        self._fields = (*self._boxes, "source", "layout", "translation")
        self._root_fields: set[str] = set()
        self._style: list[str] = []
        self._style_depth = 0
        self._style_quoted = False
        self._font: str | None = None
        self._state = "preamble"
        self._depth = 0
        self._string: list[str] | None = None
        self._escaped = False
        self._number: list[str] | None = None
        self._coordinates: list[int] = []
        self._field_name: str | None = None
        self._seen_fields: set[str] = set()
        self._source_emitted = False
        self._bbox: BBox | None = None
        self._source: str | None = None
        self._translation: str | None = None
        self._layout: str | None = None
        self._blocks: list[PhotoBlock] = []
        self._error: PhotoParseError | None = None
        self._finished = False
        self._offset = 0

    def feed(self, delta: str) -> list[PhotoParseEvent]:
        if self._finished:
            raise PhotoParseError("cannot feed a finished photo response")
        if not isinstance(delta, str):
            raise TypeError("photo delta must be a string")
        events: list[PhotoParseEvent] = []
        if self._error is not None:
            return events
        for char in delta:
            self._offset += 1
            try:
                self._consume(char, events)
            except PhotoParseError as error:
                self._error = error
                break
        return events

    def finish(self) -> list[PhotoBlock]:
        if self._error is not None:
            raise self._error
        if self._state != "done" or self._depth != 0 or self._string is not None:
            self._fail("incomplete photo response")
        self._finished = True
        return list(self._blocks)

    def _fail(self, message: str) -> None:
        self._error = PhotoParseError(f"{message} at character {self._offset}")
        raise self._error

    def _consume(self, char: str, events: list[PhotoParseEvent]) -> None:
        if self._state == "style_value":
            if self._style_quoted:
                if self._escaped:
                    self._escaped = False
                elif char == "\\":
                    self._escaped = True
                elif char == '"':
                    self._style_quoted = False
            elif self._style_depth == 0 and char in ",}":
                try:
                    value = json.loads("".join(self._style))
                except ValueError, RecursionError:
                    self._fail("invalid style value")
                if self._depth == 3 and self._field_name == "mask":
                    self._accept_contour(value, events)
                elif self._depth == 3 and self._field_name == "font" and value in FONT_HINTS:
                    self._font = value
                self._style.clear()
                self._state = "root_end" if self._depth == 1 else "field_separator"
            elif char == '"':
                self._style_quoted = True
            elif char in "[{":
                self._style_depth += 1
            elif char in "]}":
                self._style_depth -= 1
            if self._state == "style_value":
                self._style.append(char)
                return
        if self._string is not None:
            self._string.append(char)
            if self._escaped:
                self._escaped = False
            elif char == "\\":
                self._escaped = True
            elif char == '"':
                token = "".join(self._string)
                self._string = None
                try:
                    value, end = scanstring(token, 1)
                    if end != len(token):
                        value = json.loads(token)
                except ValueError:
                    self._fail("invalid JSON string")
                self._accept_string(value, events)
            return
        if self._number is not None:
            if char in _WHITESPACE or char in ",]":
                token = "".join(self._number)
                self._number = None
                if not _INTEGER.fullmatch(token):
                    self._fail("bbox coordinates must be JSON integers")
                try:
                    self._coordinates.append(int(token))
                except ValueError:
                    self._fail("invalid bbox integer")
                self._state = "bbox_separator"
            else:
                self._number.append(char)
                return
        if self._state == "preamble":
            if char == "[":
                self._fail("photo response must be an object, not a top-level list")
            if char == "{":
                self._depth = 1
                self._state = "root_key"
            return
        if self._state == "done":
            return
        if char in _WHITESPACE:
            return
        if self._state in {"root_key", "block_key"}:
            if char != '"':
                self._fail("expected a JSON field name")
            self._string = ['"']
            return
        if self._state in _PUNCTUATION:
            expected, next_state = _PUNCTUATION[self._state]
            if char != expected:
                self._fail(f"expected {expected!r}")
            self._state = next_state
            return
        if self._state == "root_end":
            if char == ",":
                self._state = "root_key"
            elif char == "}" and "blocks" in self._root_fields:
                self._depth -= 1
                self._state = "done"
            else:
                self._fail("expected blocks and end of photo response")
            return
        if self._state == "blocks_start":
            if char != "[":
                self._fail("blocks must be an array")
            self._depth += 1
            self._state = "block_or_end"
            return
        if self._state in {"block_or_end", "block_required"}:
            if char == "]" and self._state == "block_or_end":
                self._depth -= 1
                self._state = "root_end"
                return
            if char != "{":
                self._fail("expected a block object")
            self._depth += 1
            self._field_name = None
            self._seen_fields.clear()
            self._source_emitted = False
            self._coordinates = []
            self._bbox = None
            self._source = None
            self._translation = None
            self._layout = None
            self._font = None
            self._state = "block_key"
            return
        if self._state == "field_value":
            if self._field_name in self._boxes:
                if char != "[":
                    self._fail("bbox must be an array")
                self._depth += 1
                self._state = "bbox_number"
            else:
                if char != '"':
                    self._fail(f"{self._field_name} must be a string")
                self._string = ['"']
            return
        if self._state == "bbox_number":
            if char not in "-0123456789":
                self._fail("bbox coordinates must be integers")
            self._number = [char]
            return
        if self._state == "bbox_separator":
            if char == "," and len(self._coordinates) < 4:
                self._state = "bbox_number"
            elif char == "]" and len(self._coordinates) == 4:
                self._depth -= 1
                a, b, c, d = self._coordinates
                self._bbox = (a, b, c, d)
                events.append(BboxReady(index=len(self._blocks), bbox=self._bbox))
                self._emit_source(events)
                self._state = "field_separator"
            else:
                self._fail("bbox must contain exactly four integers")
            return
        if self._state == "field_separator":
            if char == ",":
                self._state = "block_key"
                return
            if char != "}":
                self._fail("expected a comma or end of block")
            if self._bbox is None or self._source is None or self._translation is None:
                self._fail("incomplete block")
            self._depth -= 1
            block = PhotoBlock(
                self._bbox, self._source, self._translation, self._layout, self._font
            )
            events.append(
                BlockComplete(
                    index=len(self._blocks),
                    bbox=block.bbox,
                    source=block.source,
                    translation=block.translation,
                    layout=block.layout,
                    font=block.font,
                )
            )
            self._blocks.append(block)
            self._state = "blocks_separator"
            return
        if self._state == "blocks_separator":
            if char == ",":
                self._state = "block_required"
            elif char == "]":
                self._depth -= 1
                self._state = "root_end"
            else:
                self._fail("expected a comma or end of blocks")
            return
        self._fail("invalid photo response")

    def _accept_string(self, value: str, events: list[PhotoParseEvent]) -> None:
        if self._state == "root_key":
            if value in self._root_fields or (value != "blocks" and not _STYLE_FIELD.search(value)):
                self._fail("unexpected or duplicate photo field")
            self._root_fields.add(value)
            self._state = "root_colon" if value == "blocks" else "style_colon"
        elif self._state == "block_key":
            style = value not in self._fields
            if style and not (self._contour and value == "mask") and not _STYLE_FIELD.search(value):
                self._fail(f"unexpected block field {value!r}")
            if value in self._seen_fields or (value in self._boxes and self._bbox is not None):
                self._fail(f"duplicate block field {value!r}")
            self._seen_fields.add(value)
            self._field_name = value
            self._state = "style_colon" if style else "block_colon"
        elif self._state == "field_value" and self._field_name == "source":
            self._source = value
            self._emit_source(events)
            self._state = "field_separator"
        elif self._state == "field_value" and self._field_name == "layout":
            self._layout = value if value in LAYOUT_HINTS else None
            self._state = "field_separator"
        elif self._state == "field_value" and self._field_name == "translation":
            self._translation = value
            self._state = "field_separator"
        else:
            self._fail("unexpected JSON string")

    def _accept_contour(self, value: object, events: list[PhotoParseEvent]) -> None:
        if (
            not isinstance(value, list)
            or not 3 <= len(value) <= 32
            or any(
                not isinstance(point, list)
                or len(point) != 2
                or any(type(n) is not int or not 0 <= n <= 1000 for n in point)
                for point in value
            )
        ):
            self._fail("invalid contour mask")
        points = tuple((x, y) for x, y in value)
        xs, ys = zip(*points, strict=True)
        if not sum(x * points[i - 1][1] - y * points[i - 1][0] for i, (x, y) in enumerate(points)):
            self._fail("empty contour mask")
        self._bbox = (min(ys), min(xs), max(ys), max(xs))
        events.append(BboxReady(len(self._blocks), self._bbox, contour=points))
        self._emit_source(events)

    def _emit_source(self, events: list[PhotoParseEvent]) -> None:
        if self._bbox is not None and self._source is not None and not self._source_emitted:
            events.append(
                SourceReady(
                    index=len(self._blocks),
                    bbox=self._bbox,
                    source=self._source,
                    source_line_count=self._source.count("\n") + 1,
                )
            )
            self._source_emitted = True
