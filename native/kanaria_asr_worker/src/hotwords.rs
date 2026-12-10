use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use parapper_models::decoder::hotword::HotwordEntry;
use parapper_models::decoder::reazon_hotword::reazon_hotword_graph;
use serde::Serialize;

use crate::protocol::HotwordSpec;

pub struct Vocabulary {
    tokens: Vec<String>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Rejection {
    pub surface: String,
    pub reason: String,
}

#[derive(Debug, Default, PartialEq)]
pub struct Validation {
    pub accepted: Vec<HotwordEntry>,
    pub rejected: Vec<Rejection>,
}

impl Vocabulary {
    pub fn load(path: &Path) -> Result<Self> {
        let contents = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read Kanaria tokens: {}", path.display()))?;
        Self::parse(&contents)
    }

    pub fn parse(contents: &str) -> Result<Self> {
        let mut tokens = vec![None; contents.lines().count()];
        for line in contents.lines() {
            let (token, raw_id) = line
                .rsplit_once('\t')
                .or_else(|| line.rsplit_once(' '))
                .ok_or_else(|| anyhow!("invalid Kanaria token line"))?;
            let id = raw_id.parse::<usize>()?;
            let slot = tokens
                .get_mut(id)
                .ok_or_else(|| anyhow!("Kanaria token id {id} exceeds vocabulary"))?;
            if slot.replace(token.to_owned()).is_some() {
                bail!("duplicate Kanaria token id {id}");
            }
        }
        if tokens.is_empty() || tokens.iter().any(Option::is_none) {
            bail!("Kanaria token table is not contiguous");
        }
        Ok(Self {
            tokens: tokens.into_iter().flatten().collect(),
        })
    }

    fn check(&self, entries: &[HotwordEntry]) -> Result<()> {
        reazon_hotword_graph(&self.tokens, entries).map(drop)
    }

    pub fn validate(&self, specs: Vec<HotwordSpec>) -> Validation {
        let mut validation = Validation::default();
        for spec in specs {
            let mut candidate = HotwordEntry {
                surface: spec.surface,
                readings: Vec::new(),
                phrase_score: None,
            };
            let mut reading_error = None;
            for reading in spec.readings {
                if candidate.readings.contains(&reading) {
                    continue;
                }
                candidate.readings.push(reading);
                if let Err(error) = self.check(std::slice::from_ref(&candidate)) {
                    candidate.readings.pop();
                    reading_error.get_or_insert(error);
                }
            }
            validation.accepted.push(candidate);
            if let Err(error) = self.check(&validation.accepted) {
                let candidate = validation.accepted.pop().expect("candidate was pushed");
                validation.rejected.push(Rejection {
                    surface: candidate.surface,
                    reason: match reading_error {
                        Some(reading_error) => format!("{error:#}; {reading_error:#}"),
                        None => format!("{error:#}"),
                    },
                });
            }
        }
        validation
    }
}

#[cfg(test)]
fn entry(surface: &str, readings: Vec<String>) -> HotwordEntry {
    HotwordEntry {
        surface: surface.to_owned(),
        readings,
        phrase_score: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKENS: &str = "<blk> 0\nア 1\nイ 2\nリ 3\nあ\t4\nい 5\nり 6\nV 7\nR 8\nC 9\nh 10\na 11\nt 12\n<unk> 13\n<sos/eos> 14\n";

    fn vocabulary() -> Vocabulary {
        Vocabulary::parse(TOKENS).unwrap()
    }

    fn spec(surface: &str, readings: &[&str]) -> HotwordSpec {
        HotwordSpec {
            surface: surface.to_owned(),
            readings: readings.iter().map(|value| (*value).to_owned()).collect(),
        }
    }

    #[test]
    fn token_table_must_be_contiguous_and_unique() {
        assert!(Vocabulary::parse("<blk> 0\nア 2\n").is_err());
        assert!(Vocabulary::parse("<blk> 0\nア 0\n").is_err());
        assert!(Vocabulary::parse("<blk>0\n").is_err());
        assert!(Vocabulary::parse("").is_err());
    }

    #[test]
    fn accepts_tokenizable_surfaces_and_kana_readings() {
        let validation = vocabulary().validate(vec![
            spec("アイリ", &["あいり"]),
            spec("V R Chat", &[]),
            spec("愛", &["ア"]),
        ]);
        assert_eq!(validation.rejected, Vec::new());
        assert_eq!(
            validation.accepted,
            vec![
                entry("アイリ", vec!["あいり".to_owned()]),
                entry("V R Chat", Vec::new()),
                entry("愛", vec!["ア".to_owned()]),
            ]
        );
    }

    #[test]
    fn rejects_out_of_vocabulary_entries_without_failing_the_set() {
        let validation = vocabulary().validate(vec![
            spec("Kanaria", &[]),
            spec("アイリ", &[]),
            spec("   ", &[]),
            spec("愛理", &["ぽ"]),
        ]);
        assert_eq!(validation.accepted, vec![entry("アイリ", Vec::new())]);
        let rejected: Vec<_> = validation
            .rejected
            .iter()
            .map(|rejection| rejection.surface.as_str())
            .collect();
        assert_eq!(rejected, ["Kanaria", "   ", "愛理"]);
        assert!(validation.rejected[0].reason.contains("out-of-vocabulary"));
        assert!(validation.rejected[2].reason.contains("reading"));
    }

    #[test]
    fn drops_only_the_invalid_readings_of_an_entry() {
        let validation = vocabulary().validate(vec![spec("愛理", &["ぽ", "あいり", "あいり"])]);
        assert_eq!(validation.rejected, Vec::new());
        assert_eq!(
            validation.accepted,
            vec![entry("愛理", vec!["あいり".to_owned()])]
        );
    }

    #[test]
    fn rejects_an_entry_whose_reading_would_select_a_second_surface() {
        let validation =
            vocabulary().validate(vec![spec("アイリ", &[]), spec("愛理", &["あいり"])]);
        assert_eq!(validation.accepted, vec![entry("アイリ", Vec::new())]);
        assert_eq!(validation.rejected.len(), 1);
        assert_eq!(validation.rejected[0].surface, "愛理");
    }
}
