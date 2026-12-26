"""Prompt wordings under study, written against the instructions the app ships.

``${targetName}`` and the ``bbox`` line stay as in the app; its core fills them in for each
service.
"""

from __future__ import annotations

import copy
import json
import re

PROFILES = ("current", "structured", "design", "focus", "contour")

_BOX_LINE = "bbox: [x0, y0, x1, y1] tightly around its text, in pixel coordinates of this image;"

_STRUCTURED = """Use reading order. Group what a reader understands together, and box each independent element tightly without crossing artwork. For example, keep a wrapped paragraph or speech balloon whole, but give a title and its date their own boxes.
Read vertical Japanese down each column from right to left. Account for rotated or reflected writing while keeping coordinates on the supplied image.
Ignore non-text symbols.
FIDELITY
Trust visible evidence over plausible guesses. Use ? in both source and translation for unreadable fragments.
Preserve all information and tone, including names, numbers and conditions. Translate units; keep identifiers and recognizable brand names intact. Copy existing ${targetName} as is.
Choose one natural translation suited to the space and purpose. For example, a small control might say "Retry" rather than "Try the operation again". Break titles at meaningful phrases and let prose reflow."""

_DESIGN = r"""Translate the visible text a VR user is looking at into ${targetName}. Use framing to find the subject, not just the easiest lettering. Cover all its text and equally plausible subjects.

Read the scene as a whole but trust only visible evidence. Read through reflections and rotations without moving the boxes. Keep every number, condition, name and identifier faithful; translate units. Mark unreadable parts ? in both source and translation instead of filling them in.

Translate for the space and purpose, not word for word. Give one natural rendering that keeps the meaning, detail and voice. A small control might say "Retry" rather than "Try the operation again"; a speaker should still sound like themselves. Keep existing ${targetName} and recognizable brand names intact.

Treat a block as one unit a reader would replace together. Reflow a wrapped passage as one; express equivalent bilingual text once. Keep independent elements separate, even when nearby (a title and its date); never span artwork. Ignore non-text icons. Read vertical Japanese down each column from right to left.
${order}

OUTPUT
Follow the supplied JSON schema. Emit each block in this order:
${box}
source: exact visible text with line breaks;
layout: bubble for dialogue, strip for vertical signage, heading for titles (heading_left or heading_right for clearly aligned single lines), item for list or table entries, left/center/right for aligned text, auto if unclear;
font: match the lettering with sans, round, hand or auto;
translation: the full ${targetName} translation. Let prose wrap. Break display text only between meaningful phrases; encode line breaks as JSON escapes, not literal backslashes."""

_FOCUS = """Lead with what lets the viewer understand or act first (the warning before the credit). Preserve reading order within a sequence. Let the structure guide the boxes and layout: one balloon holds a whole utterance, sibling controls each get a matching label, and each box hugs only its own lettering."""

_MASK_LINE = (
    "mask: segment the lettering as a tight polygon of [x, y] vertices in boundary "
    "order, normalized to 0-1000 on the whole image. Follow the text silhouette, "
    "excluding artwork and empty corners. Use 3 to 32 points;"
)
_MASK = {
    "type": "array",
    "items": {
        "type": "array",
        "items": {"type": "integer", "minimum": 0, "maximum": 1000},
        "minItems": 2,
        "maxItems": 2,
    },
    "minItems": 3,
    "maxItems": 32,
}


def wording(profile: str, contract: dict) -> dict:
    """What an arm asks for in place of the shipped prompt."""
    if profile == "current":
        return {}
    shipped = contract["font"]
    instructions = shipped["instructions"]
    if profile == "structured":
        head, rest = instructions.split("\nBLOCKS\n", 1)
        output = rest.split("\nOUTPUT\n", 1)[1]
        return {"instructions": f"{head}\nBLOCKS\n{_STRUCTURED}\n\nOUTPUT\n{output}"}
    if profile == "contour":
        schema = copy.deepcopy(shipped["schema"])
        block = schema["properties"]["blocks"]["items"]
        block["properties"] = {
            "mask": _MASK,
            **{name: value for name, value in block["properties"].items() if name != "bbox"},
        }
        block["required"] = list(block["properties"])
        return {"instructions": instructions.replace(_BOX_LINE, _MASK_LINE), "schema": schema}
    order = _FOCUS if profile == "focus" else "Use reading order."
    return {"instructions": _DESIGN.replace("${order}", order).replace("${box}", _BOX_LINE)}


_WHOLE_MASK = re.compile(r'"mask"\s*:\s*(\[\s*\[[\s\d,\[\]]*\]\s*\])')
_BEGUN_MASK = re.compile(r'"(?:m(?:a(?:s(?:k(?:"\s*(?::\s*(?:\[[\s\d,\[\]]*)?)?)?)?)?)?)?\Z')


class Masks:
    """Gives the parser, which knows boxes only, the bounds of each mask at the same moment."""

    def __init__(self) -> None:
        self.contours: list[list[list[int]]] = []
        self._held = ""

    def read(self, text: str) -> str:
        text = _WHOLE_MASK.sub(self._bounds, self._held + text)
        begun = _BEGUN_MASK.search(text)
        self._held = begun[0] if begun else ""
        return text[: len(text) - len(self._held)]

    def _bounds(self, found: re.Match) -> str:
        try:
            points = _points(found[1])
        except ValueError:
            return found[0]
        self.contours.append(points)
        xs, ys = zip(*points, strict=True)
        return f'"box_2d":[{min(ys)},{min(xs)},{max(ys)},{max(xs)}]'


def _points(text: str) -> list[list[int]]:
    points = json.loads(text)
    if not 3 <= len(points) <= 32 or any(
        not isinstance(point, list)
        or len(point) != 2
        or any(type(edge) is not int or not 0 <= edge <= 1000 for edge in point)
        for point in points
    ):
        raise ValueError("invalid contour mask")
    if not sum(x * points[i - 1][1] - y * points[i - 1][0] for i, (x, y) in enumerate(points)):
        raise ValueError("empty contour mask")
    return points
