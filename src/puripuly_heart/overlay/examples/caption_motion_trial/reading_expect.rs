use super::{reading_cases, Result, Turn};
use puripuly_heart_overlay::{renderer::LineRole, VisibleCaptionBlock};
use serde_json::{json, Value};

#[derive(Clone, Copy)]
pub(super) struct Expected {
    pub primary: &'static [&'static str],
    pub secondary: &'static [&'static str],
}
const NONE: &[&str] = &[];
const PINYIN: &[&str] = &["běi", "jīng", "de", "nǚ", "ér"];
const SCHOOL: &[&str] = &["がっこう", "い"];
const BOTH_JA: &[&str] = &["とうきょう", "がっこう"];
const HARD: &[&str] = &["gachi", "hakgyo"];
impl Expected {
    pub fn for_fixture(fixture: &str) -> Self {
        let (primary, secondary): (&[&str], &[&str]) = match fixture {
            "both-fit" => (&["gachi"], PINYIN),
            "primary-pending" => (NONE, NONE),
            "primary-ready" => (HARD, NONE),
            "secondary-school" => (NONE, SCHOOL),
            "primary-school-promoted" => (SCHOOL, NONE),
            "secondary-zh" => (NONE, PINYIN),
            "primary-zh" => (PINYIN, NONE),
            "crlf-secondary" => (NONE, &["gachi"]),
            "double-cr" => (&["gachi"], NONE),
            "pressure-priority" | "pressure-secondary-only" => (NONE, PINYIN),
            "pressure-primary-only" => (BOTH_JA, NONE),
            _ => unreachable!("unknown reading fixture {fixture}"),
        };
        Self { primary, secondary }
    }
}
fn check_units(
    source: &str,
    units: &[puripuly_heart_overlay::readings::ReadingSpan],
    base: &[puripuly_heart_overlay::CaptionLineLayout],
    block: &VisibleCaptionBlock,
    role: LineRole,
    want: &[&str],
) -> Result<()> {
    use unicode_segmentation::UnicodeSegmentation;
    if units.is_empty() {
        return if want.is_empty() {
            Ok(())
        } else {
            Err("missing converted word units".into())
        };
    }
    let mut tail = source;
    let mut position = 0;
    let mut clusters = source.graphemes(true);
    for u in units {
        tail = tail
            .strip_prefix(&u.text)
            .ok_or("unit does not match immutable captured source")?;
        if u.start != position || u.text.is_empty() {
            return Err("noncontiguous source unit".into());
        }
        let mut bytes = 0;
        while bytes < u.text.len() {
            let c = clusters.next().ok_or("unit past source")?;
            position += c.chars().count();
            bytes += c.len();
        }
        if bytes != u.text.len() || position != u.end {
            return Err("unit splits a grapheme or has a wrong scalar offset".into());
        }
    }
    if !tail.is_empty() {
        return Err("word units fail to cover source".into());
    }
    if want.is_empty() {
        return Ok(());
    }
    let mut guides = block.reading_lines.iter().filter(|l| l.role == role);
    let mut tail = source;
    let mut cursor = 0;
    for line in base {
        let text = line.text.strip_suffix('…').unwrap_or(&line.text);
        let offset = tail.find(text).ok_or("base row not found in its source")?;
        if !tail[..offset].chars().all(char::is_whitespace) {
            return Err("base row skips source text".into());
        }
        cursor += tail[..offset].chars().count();
        let end = cursor + text.chars().count();
        let mut words = Vec::new();
        for u in units
            .iter()
            .filter(|u| u.start < end && cursor < u.end && u.reading.is_some())
        {
            if u.start < cursor || u.end > end {
                return Err("word with a guide split by a base row".into());
            }
            words.push(u.reading.as_deref().unwrap());
        }
        if !words.is_empty() {
            let guide = guides.next().ok_or("missing guide for its base row")?;
            if !guide.text.split_whitespace().eq(words)
                || guide.visual_bounds.top_px < line.visual_bounds.bottom_px
            {
                return Err("guide not attached below its expected source word row".into());
            }
        }
        tail = &tail[offset + text.len()..];
        cursor = end;
    }
    if guides.next().is_some() {
        return Err("extra guide on a hidden source row".into());
    }
    Ok(())
}
pub(super) fn check(fixture: &str, t: Turn, b: &VisibleCaptionBlock) -> Result<Value> {
    let expected = Expected::for_fixture(fixture);
    for (role, want) in [
        (LineRole::PrimaryReading, expected.primary),
        (LineRole::SecondaryReading, expected.secondary),
    ] {
        let got: Vec<_> = b
            .reading_lines
            .iter()
            .filter(|l| l.role == role)
            .flat_map(|l| l.text.split_whitespace())
            .collect();
        if got != want {
            return Err(format!(
                "{fixture}: {role:?}: actual rendered guide words {got:?}, expected {want:?}"
            )
            .into());
        }
    }
    let lines: Vec<_> = b.primary_lines.iter().map(|l| l.text.as_str()).collect();
    let s = b.secondary_line.as_ref().map(|l| l.text.as_str());
    let input = t.readings.ok_or("missing captured reading payload")?;
    let primary = input.primary_reading_text.as_deref().unwrap_or(t.main);
    let secondary = input
        .secondary_reading_text
        .as_deref()
        .unwrap_or(t.secondary);
    check_units(
        primary,
        input.primary_readings.as_deref().unwrap_or_default(),
        &b.primary_lines,
        b,
        LineRole::PrimaryReading,
        expected.primary,
    )?;
    check_units(
        secondary,
        input.secondary_readings.as_deref().unwrap_or_default(),
        b.secondary_line.as_slice(),
        b,
        LineRole::SecondaryReading,
        expected.secondary,
    )?;
    if fixture == "crlf-secondary" && (t.secondary != "같이\n학교" || secondary != "같이\r\n학교")
    {
        return Err("hard CRLF source lost its ordinary projection".into());
    }
    if fixture == "double-cr" && primary != "같이\r\r학교" {
        return Err("consecutive source breaks were collapsed".into());
    }
    if fixture == "secondary-school" && !t.secondary.contains("学\n校")
        || fixture == "primary-school-promoted" && !t.main.contains("学\n校")
    {
        return Err("word-split ordinary projection missing".into());
    }
    let secondary = if fixture == "crlf-secondary" {
        "같이…"
    } else {
        secondary
    };
    let primary_ok = match fixture {
        "double-cr" => {
            b.truncated_primary
                && lines.len() == 2
                && lines[0] == "같이"
                && !lines.join("").contains("학교")
        }
        "primary-school-promoted" => {
            !b.truncated_primary
                && (1..=2).contains(&lines.len())
                && lines.concat() == reading_cases::school_source()
                && lines.iter().any(|l| l.contains("学校"))
        }
        _ => !b.truncated_primary && lines == primary.lines().collect::<Vec<_>>(),
    };
    if !primary_ok || s != Some(secondary) || b.truncated_secondary != (fixture == "crlf-secondary")
    {
        return Err(format!("{fixture}: base text or truncation differs: {lines:?}, {s:?}").into());
    }
    if fixture == "secondary-school"
        && !s.is_some_and(|l| l == reading_cases::school_source() && l.contains("学校"))
    {
        return Err("projected secondary split a captured word".into());
    }
    Ok(
        json!({"primary_lines":lines,"secondary_text":secondary,"guide_tokens":{"primary":expected.primary,"secondary":expected.secondary}}),
    )
}
pub(super) fn milestone(name: &str, turns: &[Turn], blocks: &[VisibleCaptionBlock]) -> Result<()> {
    let fixtures: &[(&str, &str)] = match name {
        "reference-pair" => &[("R:both", "both-fit"), ("R:zh", "secondary-zh")],
        "pending-pair" => &[("R:zh", "secondary-zh"), ("R:ko", "primary-pending")],
        "full-up" => &[
            ("R:ko", "primary-pending"),
            ("R:school", "secondary-school"),
        ],
        "guide-ready" | "text-revision" | "guide-rest" => {
            &[("R:ko", "primary-ready"), ("R:school", "secondary-school")]
        }
        "promoted" => &[
            ("R:school", "primary-school-promoted"),
            ("R:zh", "secondary-zh"),
        ],
        "partner-expired" | "promotion-rest" => &[("R:school", "primary-school-promoted")],
        "overflow" | "overflow-hold" | "cue-removal" => {
            &[("R:pressure", "pressure-priority"), ("R:cue", "primary-zh")]
        }
        "cue-direction" | "cue-late" | "cue-priority" | "clear" | "idle" => &[],
        _ => return Err(format!("unbound reading landmark: {name}").into()),
    };
    for &(id, fixture) in fixtures {
        let t = turns
            .iter()
            .find(|t| t.id == id)
            .ok_or("missing expected reading turn")?;
        let b = blocks
            .iter()
            .find(|b| b.id == id)
            .ok_or("missing prepared reading block")?;
        check(fixture, *t, b)?;
    }
    Ok(())
}
