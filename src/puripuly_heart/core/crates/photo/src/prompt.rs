use puripuly_messages::photo::{FontHint, LayoutHint};
use puripuly_settings::{LANGUAGES, language_info};
use serde_json::{Map, Value, json};

use crate::coordinates::Coordinates;

const TARGET: &str = "You translate text seen in a VR world into ${targetName} for a VR user.

TARGET
Select text-bearing targets using framing and scene context.
Include equally plausible targets and all their visible text.

BLOCKS";

const PLAIN_BLOCKS: &str = "Follow reading order.
Lines of one sentence or paragraph form one block.";

const BLOCKS: &str = "Use reading order. Treat each block as an area of lettering to replace, not a transcription of a row.
One paragraph or speech balloon = one block. Include ALL wrapped lines together, even in narrow columns. Translate the whole passage once. Do not produce a block per line.
Use separate tight boxes for headings, subtitles, dates, times and inset text. Never box across an illustration; split a title on opposite sides of artwork into one box per side.
日本語の縦書きは右の列を上から下まで読んでから左の列に移る。行を横につなげない。";

const FIDELITY: &str = "Separate paragraphs, columns, list items, table rows, captions, labels, and menu items are separate blocks. A menu item and its price on the same row are one block.
Skip arrows, icons, and other symbols that are not text.

FIDELITY
Only use characters you can actually see: if a word is faint, tiny, or damaged, do not guess it from context or from what such signs usually say; mark it ? in the source and ? in the translation.
Write natural ${targetName} that keeps the tone of the original.
Translate every language except ${targetName}; ${targetName} text is copied as is.
Keep every number exactly and write units in ${targetName}.
Translate the meaning of ordinary words; transliterate only proper names of places, people, and organizations, never substituting a different name, and use the same ${targetName} for the same name everywhere.
Brand, product, and software names may stay as written.";

const FIT: &str = r"Use natural, economical ${targetName} that fits the design. Keep all details. Suggest \n between balanced phrases in centered titles; let prose reflow and never stack letters.";

const OUTPUT: &str = r"OUTPUT
Follow the supplied JSON schema. Emit each block in this order:
bbox: [x0, y0, x1, y1] tightly around its text, in pixel coordinates of this image;
source: exact source, with \n for physical line breaks.";

const SCHEMA_LINE: &str = "Follow the supplied JSON schema.";
const SCHEMA_IN_WORDS: &str = r#"Return only a JSON object {"blocks":[...]} with one object per block. If there is no text, return {"blocks":[]}."#;
const BOX_LINE: &str =
    "bbox: [x0, y0, x1, y1] tightly around its text, in pixel coordinates of this image;";
const GOOGLE_BOX_LINE: &str =
    "box_2d: [ymin, xmin, ymax, xmax] tightly around its text, normalized to 0-1000;";

const LAYOUT: &str = r"layout: choose the source design: bubble for speech balloons, strip for a narrow vertical sign or title (not dialogue), heading for large display text, item for list or table entries, left/center/right for aligned prose or captions, auto if uncertain;";
const FONT: &str = "Use heading_left or heading_right only for a single-line display heading with a clear left or right alignment; otherwise use heading for display text.
font: match visible letterforms: sans, round or hand. When unclear, use the medium and context; auto if still uncertain.";
const TRANSLATION: &str = "translation: translate the entire block into ${targetName}, not a rewrite in the source language. Translate even long passages. If the block repeats the same thing in several languages, write it once in ${targetName}.";
const PLAIN_TRANSLATION: &str = "translation: the ${targetName} translation of the whole block. If the block says the same thing in several languages, translate it once.";

const LAYOUTS: [LayoutHint; 10] = [
    LayoutHint::Auto,
    LayoutHint::Bubble,
    LayoutHint::Strip,
    LayoutHint::Heading,
    LayoutHint::Item,
    LayoutHint::Left,
    LayoutHint::Center,
    LayoutHint::Right,
    LayoutHint::HeadingLeft,
    LayoutHint::HeadingRight,
];
const LAYOUTS_WITHOUT_FONT: usize = 8;
const FONTS: [FontHint; 4] = [
    FontHint::Sans,
    FontHint::Round,
    FontHint::Hand,
    FontHint::Auto,
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Detail {
    Plain,
    Layout,
    #[default]
    LayoutAndFont,
    Other(&'static Wording),
}

#[derive(Debug, PartialEq, Eq)]
pub struct Wording {
    pub instructions: String,
    pub schema: Option<Value>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boxes {
    Pixels,
    Google,
    Stated(Coordinates),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Prompt {
    pub instructions: String,
    pub user_message: String,
    pub schema: Value,
}

pub fn prompt(language: &str, size: [u32; 2], boxes: Boxes, detail: Detail) -> Prompt {
    let target = language_info(language).map_or("English", |language| language.name);
    let [width, height] = size;
    let instructions = instructions(detail).replace("${targetName}", target);
    let (field, instructions) = match boxes {
        Boxes::Pixels => ("bbox", instructions),
        Boxes::Google => ("box_2d", instructions.replace(BOX_LINE, GOOGLE_BOX_LINE)),
        Boxes::Stated(coordinates) => {
            const NORMALIZED: &str = "normalized to 0-1000";
            let (field, order, units) = match coordinates {
                Coordinates::NormalizedXyxy => {
                    ("bbox_2d", "xmin, ymin, xmax, ymax", NORMALIZED.to_owned())
                }
                Coordinates::NormalizedYxyx => {
                    ("box_2d", "ymin, xmin, ymax, xmax", NORMALIZED.to_owned())
                }
                Coordinates::PixelXyxy => (
                    "bbox_2d",
                    "xmin, ymin, xmax, ymax",
                    format!("in pixels of the {width}x{height} image"),
                ),
            };
            let line =
                format!("{field}: [{order}] as four integers tightly around its text, {units};");
            let instructions = instructions
                .replace(SCHEMA_LINE, SCHEMA_IN_WORDS)
                .replace(BOX_LINE, &line);
            (field, instructions)
        }
    };
    Prompt {
        instructions,
        user_message: format!("Target language: {target}.\nThe image is {width}x{height} pixels."),
        schema: schema(field, detail),
    }
}

pub fn contract() -> Value {
    let variant = |detail| {
        [
            ("instructions".to_owned(), instructions(detail).into()),
            ("schema".to_owned(), schema("bbox", detail)),
        ]
    };
    let mut contract = Map::from_iter(variant(Detail::Plain));
    for (name, detail) in [("layout", Detail::Layout), ("font", Detail::LayoutAndFont)] {
        contract.insert(name.to_owned(), Map::from_iter(variant(detail)).into());
    }
    let languages = LANGUAGES
        .iter()
        .map(|language| (language.code.to_owned(), language.name.into()));
    contract.insert("languages".to_owned(), Map::from_iter(languages).into());
    contract.into()
}

fn instructions(detail: Detail) -> String {
    let (blocks, fields) = match detail {
        Detail::Other(wording) => return wording.instructions.clone(),
        Detail::Plain => (
            [PLAIN_BLOCKS, FIDELITY].as_slice(),
            [PLAIN_TRANSLATION].as_slice(),
        ),
        Detail::Layout => (
            [BLOCKS, FIDELITY, FIT].as_slice(),
            [LAYOUT, TRANSLATION].as_slice(),
        ),
        Detail::LayoutAndFont => (
            [BLOCKS, FIDELITY, FIT].as_slice(),
            [LAYOUT, FONT, TRANSLATION].as_slice(),
        ),
    };
    [&[TARGET], blocks, &["", OUTPUT], fields]
        .concat()
        .join("\n")
}

fn schema(field: &str, detail: Detail) -> Value {
    if let Detail::Other(Wording {
        schema: Some(schema),
        ..
    }) = detail
    {
        return schema.clone();
    }
    let text = || json!({ "type": "string" });
    let mut properties = Map::new();
    properties.insert(
        field.to_owned(),
        json!({ "type": "array", "items": { "type": "integer" }, "minItems": 4, "maxItems": 4 }),
    );
    properties.insert("source".to_owned(), text());
    let layouts = match detail {
        Detail::Plain => &[],
        Detail::Layout => &LAYOUTS[..LAYOUTS_WITHOUT_FONT],
        Detail::LayoutAndFont | Detail::Other(_) => &LAYOUTS[..],
    };
    if !layouts.is_empty() {
        properties.insert(
            "layout".to_owned(),
            json!({ "type": "string", "enum": layouts }),
        );
    }
    if matches!(detail, Detail::LayoutAndFont | Detail::Other(_)) {
        properties.insert(
            "font".to_owned(),
            json!({ "type": "string", "enum": FONTS }),
        );
    }
    properties.insert("translation".to_owned(), text());
    let required: Vec<_> = properties.keys().cloned().collect();
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["blocks"],
        "properties": {
            "blocks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": required,
                    "properties": properties,
                },
            }
        },
    })
}
