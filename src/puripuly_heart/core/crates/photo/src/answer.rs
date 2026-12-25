use puripuly_messages::photo::{FontHint, LayoutHint};
use serde_json::Value;

use crate::coordinates::Box;

const STYLES: [&str; 6] = [
    "font",
    "style",
    "palette",
    "typeface",
    "typography",
    "weight",
];
const WHITESPACE: [char; 4] = [' ', '\t', '\r', '\n'];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Naming {
    Pixels,
    Google,
    Any,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub bbox: Box,
    pub source: String,
    pub layout: LayoutHint,
    pub font: FontHint,
    pub translation: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Found {
    Box { index: u64, bbox: Box },
    Source { index: u64, source: String },
    Block { index: u64, block: Block },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unreadable;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Field {
    Box,
    Source,
    Layout,
    Translation,
    Font,
    Style,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Preamble,
    RootKey,
    RootColon,
    BlocksStart,
    BlockOrEnd,
    BlockRequired,
    BlockKey,
    Colon,
    Value,
    BoxNumber,
    BoxSeparator,
    FieldSeparator,
    BlocksSeparator,
    RootEnd,
    Done,
    Broken,
}

#[derive(Clone, Debug, Default)]
struct Text {
    raw: String,
    escaped: bool,
}

#[derive(Clone, Debug, Default)]
struct Style {
    raw: String,
    depth: usize,
    quoted: bool,
    escaped: bool,
}

#[derive(Clone, Debug, Default)]
struct Draft {
    seen: Vec<String>,
    field: Option<Field>,
    edges: Vec<f64>,
    bbox: Option<Box>,
    source: Option<String>,
    source_told: bool,
    layout: LayoutHint,
    font: FontHint,
    translation: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Answer {
    naming: Naming,
    state: State,
    text: Option<Text>,
    number: Option<String>,
    style: Option<Style>,
    root: Vec<String>,
    draft: Option<Draft>,
    blocks: u64,
}

impl Naming {
    fn names_a_box(self, field: &str) -> bool {
        match self {
            Self::Pixels => field == "bbox",
            Self::Google => field == "box_2d",
            Self::Any => matches!(field, "bbox_2d" | "box_2d" | "bbox"),
        }
    }
}

impl Answer {
    pub fn new(naming: Naming) -> Self {
        Self {
            naming,
            state: State::Preamble,
            text: None,
            number: None,
            style: None,
            root: Vec::new(),
            draft: None,
            blocks: 0,
        }
    }

    pub fn read(&mut self, text: &str) -> Vec<Found> {
        let mut found = Vec::new();
        if self.state == State::Broken {
            return found;
        }
        for next in text.chars() {
            if self.take(next, &mut found).is_err() {
                self.state = State::Broken;
                break;
            }
        }
        found
    }

    pub fn finish(&self) -> Result<(), Unreadable> {
        if self.state == State::Done {
            Ok(())
        } else {
            Err(Unreadable)
        }
    }

    fn take(&mut self, next: char, found: &mut Vec<Found>) -> Result<(), Unreadable> {
        if let Some(style) = &mut self.style {
            if style.quoted || style.depth > 0 || !matches!(next, ',' | '}') {
                return style.take(next);
            }
            self.end_style()?;
        }
        if let Some(text) = &mut self.text {
            text.raw.push(next);
            if text.escaped {
                text.escaped = false;
            } else if next == '\\' {
                text.escaped = true;
            } else if next == '"' {
                let text = serde_json::from_str(&text.raw).map_err(|_| Unreadable)?;
                self.text = None;
                return self.end_text(text, found);
            }
            return Ok(());
        }
        if let Some(number) = &mut self.number {
            if !WHITESPACE.contains(&next) && !matches!(next, ',' | ']') {
                number.push(next);
                return Ok(());
            }
            let edge = integer(number)?;
            self.number = None;
            self.draft()?.edges.push(edge);
            self.state = State::BoxSeparator;
        }
        match (self.state, next) {
            (State::Preamble, '[') => return Err(Unreadable),
            (State::Preamble, '{') => self.state = State::RootKey,
            (State::Preamble | State::Done, _) => {}
            (_, _) if WHITESPACE.contains(&next) => {}
            (State::RootKey | State::BlockKey, '"') => self.begin_text(),
            (State::RootColon, ':') => self.state = State::BlocksStart,
            (State::Colon, ':') => self.begin_value()?,
            (State::BlocksStart, '[') => self.state = State::BlockOrEnd,
            (State::BlockOrEnd | State::BlockRequired, '{') => {
                self.draft = Some(Draft::default());
                self.state = State::BlockKey;
            }
            (State::BlockOrEnd | State::BlocksSeparator, ']') => self.state = State::RootEnd,
            (State::Value, '[') if self.draft()?.field == Some(Field::Box) => {
                self.state = State::BoxNumber;
            }
            (State::Value, '"') if self.draft()?.field != Some(Field::Box) => self.begin_text(),
            (State::BoxNumber, '-' | '0'..='9') => self.number = Some(next.into()),
            (State::BoxSeparator, ',') if self.draft()?.edges.len() < 4 => {
                self.state = State::BoxNumber;
            }
            (State::BoxSeparator, ']') => self.end_box(found)?,
            (State::FieldSeparator, ',') => self.state = State::BlockKey,
            (State::FieldSeparator, '}') => self.end_block(found)?,
            (State::BlocksSeparator, ',') => self.state = State::BlockRequired,
            (State::RootEnd, ',') => self.state = State::RootKey,
            (State::RootEnd, '}') if self.root.iter().any(|name| name == "blocks") => {
                self.state = State::Done;
            }
            _ => return Err(Unreadable),
        }
        Ok(())
    }

    fn draft(&mut self) -> Result<&mut Draft, Unreadable> {
        self.draft.as_mut().ok_or(Unreadable)
    }

    fn begin_text(&mut self) {
        self.text = Some(Text {
            raw: "\"".to_owned(),
            escaped: false,
        });
    }

    fn begin_value(&mut self) -> Result<(), Unreadable> {
        let styled = match &self.draft {
            Some(draft) => matches!(draft.field, Some(Field::Style | Field::Font)),
            None => true,
        };
        if styled {
            self.style = Some(Style::default());
        }
        self.state = State::Value;
        Ok(())
    }

    fn end_style(&mut self) -> Result<(), Unreadable> {
        let Some(style) = self.style.take() else {
            return Ok(());
        };
        let value: Value = serde_json::from_str(&style.raw).map_err(|_| Unreadable)?;
        let Some(draft) = &mut self.draft else {
            self.state = State::RootEnd;
            return Ok(());
        };
        if draft.field == Some(Field::Font)
            && let Ok(font) = serde_json::from_value::<FontHint>(value)
            && font != FontHint::Legacy
        {
            draft.font = font;
        }
        self.state = State::FieldSeparator;
        Ok(())
    }

    fn end_text(&mut self, text: String, found: &mut Vec<Found>) -> Result<(), Unreadable> {
        match self.state {
            State::RootKey => {
                let blocks = text == "blocks";
                if self.root.contains(&text) || !blocks && !is_style(&text) {
                    return Err(Unreadable);
                }
                self.root.push(text);
                self.state = if blocks {
                    State::RootColon
                } else {
                    State::Colon
                };
            }
            State::BlockKey => {
                let is_box = self.naming.names_a_box(&text);
                let field = match text.as_str() {
                    _ if is_box => Field::Box,
                    "source" => Field::Source,
                    "layout" => Field::Layout,
                    "translation" => Field::Translation,
                    "font" => Field::Font,
                    _ if is_style(&text) => Field::Style,
                    _ => return Err(Unreadable),
                };
                let draft = self.draft()?;
                if draft.seen.contains(&text) || is_box && draft.bbox.is_some() {
                    return Err(Unreadable);
                }
                draft.seen.push(text);
                draft.field = Some(field);
                self.state = State::Colon;
            }
            _ => {
                let index = self.blocks;
                let draft = self.draft()?;
                match draft.field {
                    Some(Field::Source) => {
                        draft.source = Some(text);
                        draft.tell_source(index, found);
                    }
                    Some(Field::Layout) => {
                        draft.layout = serde_json::from_value(text.into()).unwrap_or_default();
                    }
                    Some(Field::Translation) => draft.translation = Some(text),
                    _ => return Err(Unreadable),
                }
                self.state = State::FieldSeparator;
            }
        }
        Ok(())
    }

    fn end_box(&mut self, found: &mut Vec<Found>) -> Result<(), Unreadable> {
        let index = self.blocks;
        let draft = self.draft()?;
        let bbox = draft.edges.as_slice().try_into().map_err(|_| Unreadable)?;
        draft.bbox = Some(bbox);
        found.push(Found::Box { index, bbox });
        draft.tell_source(index, found);
        self.state = State::FieldSeparator;
        Ok(())
    }

    fn end_block(&mut self, found: &mut Vec<Found>) -> Result<(), Unreadable> {
        let draft = self.draft.take().ok_or(Unreadable)?;
        let (Some(bbox), Some(source), Some(translation)) =
            (draft.bbox, draft.source, draft.translation)
        else {
            return Err(Unreadable);
        };
        found.push(Found::Block {
            index: self.blocks,
            block: Block {
                bbox,
                source,
                layout: draft.layout,
                font: draft.font,
                translation,
            },
        });
        self.blocks += 1;
        self.state = State::BlocksSeparator;
        Ok(())
    }
}

impl Style {
    fn take(&mut self, next: char) -> Result<(), Unreadable> {
        if self.quoted {
            if self.escaped {
                self.escaped = false;
            } else if next == '\\' {
                self.escaped = true;
            } else if next == '"' {
                self.quoted = false;
            }
        } else {
            match next {
                '"' => self.quoted = true,
                '[' | '{' => self.depth += 1,
                ']' | '}' => self.depth = self.depth.checked_sub(1).ok_or(Unreadable)?,
                _ => {}
            }
        }
        self.raw.push(next);
        Ok(())
    }
}

impl Draft {
    fn tell_source(&mut self, index: u64, found: &mut Vec<Found>) {
        if self.bbox.is_some()
            && !self.source_told
            && let Some(source) = &self.source
        {
            self.source_told = true;
            found.push(Found::Source {
                index,
                source: source.clone(),
            });
        }
    }
}

fn integer(text: &str) -> Result<f64, Unreadable> {
    let digits = text.strip_prefix('-').unwrap_or(text);
    let leading_zero = digits.len() > 1 && digits.starts_with('0');
    if digits.is_empty() || leading_zero || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(Unreadable);
    }
    text.parse().map_err(|_| Unreadable)
}

fn is_style(name: &str) -> bool {
    STYLES.iter().any(|style| {
        name.match_indices(style).any(|(at, _)| {
            let before = name[..at].chars().next_back();
            let after = name[at + style.len()..].chars().next();
            before.is_none_or(|before| matches!(before, '_' | '-'))
                && after.is_none_or(|after| matches!(after, '_' | '-' | 'A'..='Z'))
        })
    })
}
