use super::model::Turn;
use puripuly_heart_overlay::readings::{CaptionReadings, ReadingSpan};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    sync::{Arc, LazyLock},
};

pub const CONTRACT: &str = "fixed-panel-readings-v1";
#[derive(Deserialize)]
struct Role {
    ordinary: String,
    language: String,
    reading_text: Option<Arc<str>>,
    units: Arc<[ReadingSpan]>,
}
#[derive(Deserialize)]
struct Bank {
    roles: BTreeMap<String, Role>,
    observed_school_source: String,
}
static BANK: LazyLock<Bank> = LazyLock::new(|| {
    serde_json::from_str(include_str!("reading-fixtures.json")).expect("converted fixture wire")
});

#[derive(Clone, Copy)]
struct Use {
    role: &'static Role,
    ready: bool,
    project: bool,
}
impl Use {
    fn text(self) -> &'static str {
        if self.project {
            &self.role.ordinary
        } else {
            self.role
                .reading_text
                .as_deref()
                .unwrap_or(&self.role.ordinary)
        }
    }
    fn alias(self) -> Option<Arc<str>> {
        if self.project {
            self.role.reading_text.clone()
        } else {
            None
        }
    }
    fn units(self) -> Option<Arc<[ReadingSpan]>> {
        self.ready.then(|| self.role.units.clone())
    }
}
fn role(key: &str, project: bool, ready: bool) -> Use {
    Use {
        role: &BANK.roles[key],
        ready,
        project,
    }
}
fn payload(p: Option<Use>, s: Option<Use>) -> CaptionReadings {
    CaptionReadings {
        primary_reading_text: p.and_then(Use::alias),
        primary_reading_eligible: p.is_some(),
        primary_readings: p.and_then(Use::units),
        secondary_reading_text: s.and_then(Use::alias),
        secondary_reading_eligible: s.is_some(),
        secondary_readings: s.and_then(Use::units),
    }
}
struct Payloads {
    both: CaptionReadings,
    pending: CaptionReadings,
    ready: CaptionReadings,
    school_s: CaptionReadings,
    school_p: CaptionReadings,
    zh: CaptionReadings,
}
static DATA: LazyLock<Payloads> = LazyLock::new(|| Payloads {
    both: payload(
        Some(role("gachi", false, true)),
        Some(role("beijing", false, true)),
    ),
    pending: payload(Some(role("hard", false, false)), None),
    ready: payload(Some(role("hard", false, true)), None),
    school_s: payload(None, Some(role("school", true, true))),
    school_p: payload(Some(role("school", true, true)), None),
    zh: payload(None, Some(role("beijing", false, true))),
});
pub fn school_source() -> &'static str {
    &BANK.observed_school_source
}
pub fn both() -> Turn {
    Turn {
        id: "R:both",
        main: role("gachi", false, true).text(),
        secondary: role("beijing", false, true).text(),
        languages: [
            &BANK.roles["gachi"].language,
            &BANK.roles["beijing"].language,
        ],
        peer: false,
        lower_slot: false,
        readings: Some(&DATA.both),
    }
}
pub fn korean(ready: bool, revised: bool) -> Turn {
    Turn {
        id: "R:ko",
        main: role("hard", false, ready).text(),
        secondary: if revised {
            "Let's meet at school."
        } else {
            "Meet at school."
        },
        languages: ["ko", "en"],
        peer: false,
        lower_slot: false,
        readings: Some(if ready { &DATA.ready } else { &DATA.pending }),
    }
}
pub fn school(promoted: bool) -> Turn {
    let ordinary = role("school", true, true).text();
    let lang = BANK.roles["school"].language.as_str();
    assert_eq!(
        BANK.roles["school"].reading_text.as_deref(),
        Some(BANK.observed_school_source.as_str())
    );
    if promoted {
        Turn {
            id: "R:school",
            main: ordinary,
            secondary: "At the school gate",
            languages: [lang, "en"],
            peer: true,
            lower_slot: false,
            readings: Some(&DATA.school_p),
        }
    } else {
        Turn {
            id: "R:school",
            main: "School gate\nAfter class",
            secondary: ordinary,
            languages: ["en", lang],
            peer: true,
            lower_slot: false,
            readings: Some(&DATA.school_s),
        }
    }
}
pub fn chinese() -> Turn {
    Turn {
        id: "R:zh",
        main: "Beijing\nFamily visit",
        secondary: role("beijing", false, true).text(),
        languages: ["en", "zh"],
        peer: false,
        lower_slot: false,
        readings: Some(&DATA.zh),
    }
}
pub fn chinese_cue() -> Turn {
    static PRIMARY: LazyLock<CaptionReadings> =
        LazyLock::new(|| payload(Some(role("beijing", false, true)), None));
    Turn {
        id: "R:cue",
        main: role("beijing", false, true).text(),
        secondary: "Reading space limit. Next: both captions clear.",
        languages: ["zh", "en"],
        peer: false,
        lower_slot: false,
        readings: Some(&PRIMARY),
    }
}

pub(super) mod controls {
    use super::*;
    #[cfg(test)]
    pub fn hard_secondary() -> Turn {
        static S: LazyLock<CaptionReadings> =
            LazyLock::new(|| payload(None, Some(role("hard", true, true))));
        Turn {
            id: "R:hard",
            main: "First line\nSecond line",
            secondary: role("hard", true, true).text(),
            languages: ["en", "ko"],
            peer: true,
            lower_slot: false,
            readings: Some(&S),
        }
    }
    #[cfg(test)]
    pub fn consecutive_breaks() -> Turn {
        static S: LazyLock<CaptionReadings> =
            LazyLock::new(|| payload(Some(role("double_cr", true, true)), None));
        Turn {
            id: "R:double-cr",
            main: role("double_cr", true, true).text(),
            secondary: "source",
            languages: ["ko", "en"],
            peer: true,
            lower_slot: false,
            readings: Some(&S),
        }
    }
    static TWO_WORDS: LazyLock<Role> = LazyLock::new(|| {
        let word = |key: &str, text: &str| {
            BANK.roles[key]
                .units
                .iter()
                .find(|s| s.text == text)
                .unwrap()
                .clone()
        };
        let mut units = [
            word("tokyo", "東京"),
            word("hard", "\r\n"),
            word("school", "学校"),
        ];
        let mut end = 0;
        for span in &mut units {
            span.start = end;
            end += span.text.chars().count();
            span.end = end;
        }
        Role {
            ordinary: "東京\r\n学校".into(),
            language: "ja".into(),
            reading_text: None,
            units: units.into(),
        }
    });
    fn pressure_payload(p: bool, s: bool) -> CaptionReadings {
        payload(
            p.then_some(Use {
                role: &TWO_WORDS,
                ready: true,
                project: false,
            }),
            s.then_some(role("beijing", false, true)),
        )
    }
    pub fn pressure(p: bool, s: bool) -> Turn {
        static PAIR: LazyLock<CaptionReadings> = LazyLock::new(|| pressure_payload(true, true));
        static UPPER: LazyLock<CaptionReadings> = LazyLock::new(|| pressure_payload(true, false));
        static LOWER: LazyLock<CaptionReadings> = LazyLock::new(|| pressure_payload(false, true));
        Turn {
            id: "R:pressure",
            main: &TWO_WORDS.ordinary,
            secondary: role("beijing", false, true).text(),
            languages: ["ja", "zh"],
            peer: true,
            lower_slot: false,
            readings: Some(match (p, s) {
                (true, true) => &PAIR,
                (true, false) => &UPPER,
                (false, true) => &LOWER,
                _ => unreachable!(),
            }),
        }
    }
}
