use crate::{haptic::HapticCue, notice::MAX_LINES};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    Haptic(HapticCue),
    Notice { lines: Vec<String>, locale: String },
}

pub fn parse_command(line: &str) -> Result<Command, String> {
    let value: serde_json::Value =
        serde_json::from_str(line).map_err(|error| format!("invalid stdin command: {error}"))?;
    match value["type"].as_str() {
        Some("haptic") => value["cue"].as_str().and_then(HapticCue::parse)
            .map(Command::Haptic)
            .ok_or_else(|| "invalid haptic cue".to_owned()),
        Some("notice") => {
            let lines = value["lines"].as_array().filter(|lines| lines.len() <= MAX_LINES)
                .and_then(|lines| lines.iter().map(|line| line.as_str().map(str::to_owned)).collect());
            match (lines, value["locale"].as_str()) {
                (Some(lines), Some(locale)) => Ok(Command::Notice { lines, locale: locale.to_owned() }),
                _ => Err("invalid notice".into()),
            }
        }
        _ => Err("unsupported stdin command".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_supported_commands_and_rejects_invalid_input() {
        assert_eq!(parse_command("{\"type\":\"haptic\",\"cue\":\"ready\"}\n"), Ok(Command::Haptic(HapticCue::Ready)));
        assert_eq!(parse_command(" {\"cue\": \"applied\", \"type\": \"haptic\"} "), Ok(Command::Haptic(HapticCue::Applied)));
        assert_eq!(parse_command("{\"type\":\"haptic\",\"cue\":\"check\"}"), Ok(Command::Haptic(HapticCue::Check)));
        assert_eq!(
            parse_command("{\"type\":\"notice\",\"lines\":[\"\\ub9d0\\ud558\\uae30\",\"b\"],\"locale\":\"ko\"}"),
            Ok(Command::Notice { lines: vec!["말하기".into(), "b".into()], locale: "ko".into() })
        );
        assert_eq!(
            parse_command("{\"type\":\"notice\",\"lines\":[],\"locale\":\"ko\"}"),
            Ok(Command::Notice { lines: vec![], locale: "ko".into() })
        );
        for invalid in [
            "", "not json", "[]", "{}",
            "{\"type\":\"haptic\"}",
            "{\"type\":\"haptic\",\"cue\":\"other\"}",
            "{\"type\":\"haptic\",\"cue\":1}",
            "{\"type\":\"other\",\"cue\":\"ready\"}",
            "{\"type\":\"notice\",\"lines\":[\"a\"]}",
            "{\"type\":\"notice\",\"lines\":[1],\"locale\":\"ko\"}",
            "{\"type\":\"notice\",\"lines\":[\"a\",\"b\",\"c\"],\"locale\":\"ko\"}",
        ] {
            assert!(parse_command(invalid).is_err(), "{invalid:?}");
        }
    }
}
