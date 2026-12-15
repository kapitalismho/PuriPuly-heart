from __future__ import annotations

from dataclasses import dataclass

from puripuly_heart.core.language import get_llm_language_name

_LAYOUT_HINTS = ("auto", "bubble", "strip", "heading", "item", "left", "center", "right")
LAYOUT_HINTS = (*_LAYOUT_HINTS, "heading_left", "heading_right")
FONT_HINTS = ("sans", "round", "hand", "auto")

_TARGET = """You translate text seen in a VR world into ${targetName} for a VR user.

TARGET
Select text-bearing targets using framing and scene context.
Include equally plausible targets and all their visible text.

BLOCKS"""

_BLOCKS = """Use reading order. Treat each block as an area of lettering to replace, not a transcription of a row.
One paragraph or speech balloon = one block. Include ALL wrapped lines together, even in narrow columns. Translate the whole passage once. Do not produce a block per line.
Use separate tight boxes for headings, subtitles, dates, times and inset text. Never box across an illustration; split a title on opposite sides of artwork into one box per side.
日本語の縦書きは右の列を上から下まで読んでから左の列に移る。行を横につなげない。"""

_FIDELITY = """Separate paragraphs, columns, list items, table rows, captions, labels, and menu items are separate blocks. A menu item and its price on the same row are one block.
Skip arrows, icons, and other symbols that are not text.

FIDELITY
Only use characters you can actually see: if a word is faint, tiny, or damaged, do not guess it from context or from what such signs usually say; mark it ? in the source and ? in the translation.
Write natural ${targetName} that keeps the tone of the original.
Translate every language except ${targetName}; ${targetName} text is copied as is.
Keep every number exactly and write units in ${targetName}.
Translate the meaning of ordinary words; transliterate only proper names of places, people, and organizations, never substituting a different name, and use the same ${targetName} for the same name everywhere.
Brand, product, and software names may stay as written."""

_FIT = r"Use natural, economical ${targetName} that fits the design. Keep all details. Suggest \n between balanced phrases in centered titles; let prose reflow and never stack letters."

_OUTPUT = r"""OUTPUT
Follow the supplied JSON schema. Emit each block in this order:
bbox: [x0, y0, x1, y1] tightly around its text, in pixel coordinates of this image;
source: exact source, with \n for physical line breaks."""

_LAYOUT_TRANSLATION = r"""layout: choose the source design: bubble for speech balloons, strip for a narrow vertical sign or title (not dialogue), heading for large display text, item for list or table entries, left/center/right for aligned prose or captions, auto if uncertain;
translation: translate the entire block into ${targetName}, not a rewrite in the source language. Translate even long passages. If the block repeats the same thing in several languages, write it once in ${targetName}."""

_LEGACY_TRANSLATION = """translation: the ${targetName} translation of the whole block. If the block says the same thing in several languages, translate it once."""


_FONT = "font: match visible letterforms: sans, round or hand. When unclear, use the medium and context; auto if still uncertain."


def photo_instructions(*, layout: bool, font: bool = True) -> str:
    if layout:
        grouping = _BLOCKS
        fidelity = _FIDELITY + "\n" + _FIT
        translation = _LAYOUT_TRANSLATION
        if font:
            translation = translation.replace(
                "\ntranslation:",
                "\nUse heading_left or heading_right only for a single-line display heading "
                "with a clear left or right alignment; otherwise use heading for display text."
                f"\n{_FONT}\ntranslation:",
            )
    else:
        grouping = "Follow reading order.\nLines of one sentence or paragraph form one block."
        fidelity = _FIDELITY
        translation = _LEGACY_TRANSLATION
    return "\n".join((_TARGET, grouping, fidelity, "", _OUTPUT, translation))


_BBOX_LINE = "bbox: [x0, y0, x1, y1] tightly around its text, in pixel coordinates of this image;"
_GOOGLE_BBOX_LINE = (
    "box_2d: [ymin, xmin, ymax, xmax] tightly around its text, normalized to 0-1000;"
)


@dataclass(frozen=True, slots=True)
class PhotoPrompt:
    instructions: str
    user_message: str
    _coordinate_field: str
    _layout: bool
    _font: bool = True

    @property
    def schema(self) -> dict[str, object]:
        field = self._coordinate_field
        properties: dict[str, object] = {
            field: {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 4,
                "maxItems": 4,
            },
            "source": {"type": "string"},
        }
        if self._layout:
            layouts = LAYOUT_HINTS if self._font else _LAYOUT_HINTS
            properties["layout"] = {"type": "string", "enum": list(layouts)}
            if self._font:
                properties["font"] = {"type": "string", "enum": list(FONT_HINTS)}
        properties["translation"] = {"type": "string"}
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["blocks"],
            "properties": {
                "blocks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": list(properties),
                        "properties": properties,
                    },
                }
            },
        }


def render_photo_prompt(
    target_language: str,
    width: int = 1280,
    height: int = 720,
    *,
    google: bool = False,
    layout: bool = True,
    font: bool = True,
) -> PhotoPrompt:
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive integers")
    target_name = get_llm_language_name(target_language)
    instructions = photo_instructions(layout=layout, font=font).replace(
        "${targetName}", target_name
    )
    if google:
        instructions = instructions.replace(_BBOX_LINE, _GOOGLE_BBOX_LINE)
    return PhotoPrompt(
        instructions=instructions,
        user_message=f"Target language: {target_name}.\nThe image is {width}x{height} pixels.",
        _coordinate_field="box_2d" if google else "bbox",
        _layout=layout,
        _font=font,
    )


def custom_photo_prompt(
    target_language: str,
    width: int,
    height: int,
    mode: str,
    *,
    layout: bool = True,
    font: bool = True,
) -> PhotoPrompt:
    prompt = render_photo_prompt(target_language, width, height, layout=layout, font=font)
    field, order, units = {
        "normalized_xyxy": ("bbox_2d", "xmin, ymin, xmax, ymax", "normalized to 0-1000"),
        "normalized_yxyx": ("box_2d", "ymin, xmin, ymax, xmax", "normalized to 0-1000"),
        "pixel_xyxy": (
            "bbox_2d",
            "xmin, ymin, xmax, ymax",
            f"in pixels of the {width}x{height} image",
        ),
    }[mode]
    instructions = prompt.instructions.replace(
        "Follow the supplied JSON schema.",
        'Return only a JSON object {"blocks":[...]} with one object per block. '
        'If there is no text, return {"blocks":[]}.',
    ).replace(_BBOX_LINE, f"{field}: [{order}] as four integers tightly around its text, {units};")
    return PhotoPrompt(instructions, prompt.user_message, field, layout, font)
