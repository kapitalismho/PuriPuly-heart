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


PHOTO_PROMPT_PROFILES = ("current", "structured", "design", "focus", "contour")

_STRUCTURED_BLOCKS = """Use reading order. Group what a reader understands together, and box each independent element tightly without crossing artwork. For example, keep a wrapped paragraph or speech balloon whole, but give a title and its date their own boxes.
Read vertical Japanese down each column from right to left. Account for rotated or reflected writing while keeping coordinates on the supplied image.
Ignore non-text symbols."""

_STRUCTURED_FIDELITY = """FIDELITY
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


def photo_instructions(*, layout: bool, font: bool = True, profile: str = "current") -> str:
    if profile != "current" and (profile not in PHOTO_PROMPT_PROFILES or not layout or not font):
        raise ValueError("unsupported photo prompt profile or layout")
    if profile in ("design", "focus"):
        order = _FOCUS if profile == "focus" else "Use reading order."
        return _DESIGN.replace("${order}", order).replace("${box}", _BBOX_LINE)
    if layout:
        grouping = _STRUCTURED_BLOCKS if profile == "structured" else _BLOCKS
        fidelity = _STRUCTURED_FIDELITY if profile == "structured" else _FIDELITY + "\n" + _FIT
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
    _contour: bool = False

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
        if self._contour:
            properties[field] = {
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
    profile: str = "current",
) -> PhotoPrompt:
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive integers")
    target_name = get_llm_language_name(target_language)
    instructions = photo_instructions(layout=layout, font=font, profile=profile).replace(
        "${targetName}", target_name
    )
    contour = profile == "contour"
    if contour:
        if not google:
            raise ValueError("contour masks require Gemini")
        instructions = instructions.replace(
            _BBOX_LINE,
            "mask: segment the lettering as a tight polygon of [x, y] vertices in boundary "
            "order, normalized to 0-1000 on the whole image. Follow the text silhouette, "
            "excluding artwork and empty corners. Use 3 to 32 points;",
        )
    elif google:
        instructions = instructions.replace(_BBOX_LINE, _GOOGLE_BBOX_LINE)
    return PhotoPrompt(
        instructions=instructions,
        user_message=f"Target language: {target_name}.\nThe image is {width}x{height} pixels.",
        _coordinate_field="mask" if contour else "box_2d" if google else "bbox",
        _layout=layout,
        _font=font,
        _contour=contour,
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
