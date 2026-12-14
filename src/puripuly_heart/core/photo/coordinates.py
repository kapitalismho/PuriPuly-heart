from __future__ import annotations

import base64
import re

from puripuly_heart.runtime_layout import current_runtime_layout

from .parsing import BBox, PhotoBlock
from .prompt import PhotoPrompt
from .protocol import PhotoProviderError

_TARGETS = {
    "NORTH": (80, 105, 352, 162),
    "RIVER": (916, 303, 1133, 359),
    "PARK": (362, 583, 558, 639),
}


def inferred_coordinates(model: str) -> str | None:
    name = model.lower().split("/")[-1]
    if re.search(r"(?<![a-z0-9])gemma[-_ ]?4(?![a-z0-9.])", name):
        return "normalized_yxyx"
    if re.search(r"(?<![a-z0-9])qwen[-_ ]?2[._-]5[-_ ]?vl(?![a-z])", name):
        return "pixel_xyxy"
    if re.search(
        r"(?<![a-z0-9])(?:qwen[-_ ]?(?:[23][-_ ]?vl|3[._]5|4)|glm[-_ ]?4\.6v|"
        r"minicpm[-_ ]?v[-_ ]?4[._][57])(?![a-z0-9.])",
        name,
    ):
        return "normalized_xyxy"
    return None


def calibration_request() -> tuple[str, PhotoPrompt]:
    jpeg = current_runtime_layout().package_resource("data", "photo-calibration.jpg").read_bytes()
    return base64.b64encode(jpeg).decode("ascii"), PhotoPrompt(
        'Locate all printed words. Return only JSON: {"blocks":[{"bbox_2d":[a,b,c,d],'
        '"source":"word","translation":"word"}]}. One tight bounding box per word. '
        "Use your native bounding box coordinate order and units, as four integers. "
        "Copy the exact visible word into both source and translation.",
        "Locate the words in this 1280x720 image.",
        "bbox_2d",
        False,
    )


def to_pixels(box: BBox, mode: str, width: int, height: int) -> tuple[float, float, float, float]:
    if mode == "pixel_xyxy":
        return box
    if mode == "normalized_yxyx":
        y0, x0, y1, x1 = box
    elif mode == "normalized_xyxy":
        x0, y0, x1, y1 = box
    else:
        raise ValueError("unsupported photo coordinates")
    return x0 * width / 1000, y0 * height / 1000, x1 * width / 1000, y1 * height / 1000


def _overlap(box: BBox, mode: str, target: BBox) -> float:
    left, top, right, bottom = to_pixels(box, mode, 1280, 720)
    x0, y0, x1, y1 = target
    width = min(right, x1) - max(left, x0)
    height = min(bottom, y1) - max(top, y0)
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    return intersection / ((x1 - x0) * (y1 - y0) + (right - left) * (bottom - top) - intersection)


def calibrated_coordinates(blocks: list[PhotoBlock]) -> str:
    votes: set[str] = set()
    matched: set[str] = set()
    for block in blocks:
        word = block.source.strip().upper()
        if word not in _TARGETS or not all(0 <= value <= 1280 for value in block.bbox):
            continue
        for mode in ("pixel_xyxy", "normalized_xyxy", "normalized_yxyx"):
            if _overlap(block.bbox, mode, _TARGETS[word]) >= 0.5:
                votes.add(mode)
                matched.add(word)
    if len(votes) != 1 or len(matched) < 2:
        raise PhotoProviderError("photo_coordinates_uncertain", retryable=False)
    return votes.pop()
