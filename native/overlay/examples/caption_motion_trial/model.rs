use serde::Serialize;
use serde_json::{json, Value};

pub use puripuly_heart_overlay::basic_scroll::{CONTRACT, DURATION_MS as DURATION, WIDTH};
pub const PRESENTATION: &str = "compact-viewport-column-v2";
pub const PIXEL_PROOF: &str = "viewport-and-compact-oracle-v2";
pub const CASES: [(&str, &str, &str); 9] = [
    ("static", "Held caption at canonical placement", "Compare visibility, outline and physical size at unchanged settings. Hold until deliberate clear; no later submit should be needed."),
    ("reuse", "Full scroll and mid-motion retarget", "Watch the moving survivor continue from its current pose on the second arrival; watch both settle."),
    ("revision", "Secondary fill and revised translation", "The new texts appear promptly without restarting the full-slot movement."),
    ("placement", "Slot placement and expiry", "Self and Peer start at the top. Watch the survivor stay in its slot, rise when a newer partner arrives below, and follow presenter order on a late older insertion."),
    ("interrupt", "Expiry, burst, clear and recover", "The survivor finishes its push after expiry. Watch rapid supersession, clipped re-entry and fresh content after clear."),
    ("divider", "Fixed speaker divider during signed motion", "Watch the single rule stay fixed while captions overlap, move upward and reverse."),
    ("large", "Large 1.2 calibration", "Check readable wrapped text, edges and two-slot clipping; compare panel footprint at 1.2, not normal size."),
    ("ink-exception", "Very tall ink and immediate scroll recovery", "A deliberately tall stack of accent marks settles the column without animation. Watch the next ordinary arrangement scroll immediately."),
    ("readings", "Reading guides during scroll and revision", "Compare the base text and word guides during arrival, a late guide update, translation revision and expiry. The divider must stay near the middle; guides travel with their caption."),
];

pub fn describe() -> Value {
    let allocation = "One fixed full-width column, two 3072-wide composed viewports and two corresponding 1536-wide full-UV outputs. Both variants present the whole panel with a premultiplied area filter after the divider. Column capacity = 2*max(930, viewport height) - viewport height. Out-of-capacity ink renders at canonical placement before filtering; fitting motion resumes on the next eligible arrangement.";
    json!({
        "schema_version":1,
        "motion_contract":CONTRACT,
        "presentation_contract":PRESENTATION,
        "pixel_proof_contract":PIXEL_PROOF,
        "readings_contract":super::reading_cases::CONTRACT,
        "duration_ms":DURATION,
        "allocation_policy":allocation,
        "curve":{"name":"Flutter easeOutCubic","bezier":[0.215,0.61,0.355,1.0]},
        "cases":CASES.map(|(id,title,observation)| json!({
            "id":id,"title":title,"observation":observation,
            "variants":["off","scroll"],"estimated_seconds":steps(id).last().unwrap().ms / 1000 + 2
        })),
        "variant_semantics":{
            "off":"Stationary control using the same 3072-wide caption column",
            "scroll":"Basic scroll reference with a fixed divider"
        },
        "evidence_limitations":[
            "Synthetic semantic inputs, not app admission, real expiry or compatibility retries.",
            "Reading fixtures replay frozen converted word units; they do not run a converter or extend a turn's TTL.",
            "Offline D3D11 pixels; live records successful OpenVR requests, not compositor or HMD visibility.",
            "No live readback or PNG encoding."
        ]
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Turn {
    pub id: &'static str,
    pub main: &'static str,
    pub secondary: &'static str,
    pub languages: [&'static str; 2],
    pub peer: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub lower_slot: bool,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub readings: Option<&'static puripuly_heart_overlay::readings::CaptionReadings>,
}

impl Turn {
    pub fn lower(self) -> Self {
        Self {
            lower_slot: true,
            ..self
        }
    }

    #[cfg(windows)]
    pub fn slot(&self, index: usize) -> usize {
        if self.lower_slot {
            1
        } else {
            index
        }
    }
}

const A: Turn = Turn {
    id: "A:1",
    main: "A  오늘은 역 앞에서 만나요. AV W/M 1.,!?",
    secondary: "",
    languages: ["ko", "en"],
    peer: false,
    lower_slot: false,
    readings: None,
};
const B: Turn = Turn {
    id: "B:1",
    main: "B  다음 정거장에서 만나요",
    secondary: "",
    languages: ["ko", "ja"],
    peer: false,
    lower_slot: false,
    readings: None,
};
const BB: Turn = Turn {
    secondary: "次の駅で会いましょう。",
    ..B
};
const C: Turn = Turn {
    id: "C:1",
    main: "C  日本語の長い字幕が二行に折り返されても、次の駅に着く前に一緒に地図を確認しましょう。",
    secondary: "请在下一站下车，然后一起看地图。",
    languages: ["ja", "zh"],
    peer: true,
    lower_slot: false,
    readings: None,
};
const CC: Turn = Turn {
    main: "C  訂正：目的地は次の駅ではなく、その先にある公園の入口です。一緒に歩いて行きましょう。",
    ..C
};
const D: Turn = Turn {
    id: "D:1",
    main: "D  新的一行。",
    secondary: "새로운 문장이에요.",
    languages: ["zh", "ko"],
    peer: true,
    lower_slot: false,
    readings: None,
};
const E: Turn = Turn {
    id: "E:1",
    main: "E  다시 시작합니다",
    secondary: "Fresh after clear",
    languages: ["ko", "en"],
    peer: false,
    lower_slot: false,
    readings: None,
};
const PB: Turn = Turn { peer: true, ..BB };

pub fn exceptional_turn() -> Turn {
    static STACK: std::sync::LazyLock<String> =
        std::sync::LazyLock::new(|| format!("A{}", "\u{301}".repeat(128)));
    Turn {
        main: STACK.as_str(),
        languages: ["en", "zh"],
        ..C
    }
}
fn overlap_turn() -> Turn {
    static TEXT: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        let accent = "\u{301}".repeat(30);
        format!("A{accent} B{accent} C{accent}")
    });
    Turn {
        id: "O:1",
        main: TEXT.as_str(),
        languages: ["en", "ko"],
        ..D
    }
}
#[derive(Serialize)]
pub struct Step {
    pub ms: u64,
    pub name: &'static str,
    pub after_publication: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_ms: Option<[Option<u64>; 2]>,
    pub input: Option<Vec<Turn>>,
}
pub(super) fn input(ms: u64, name: &'static str, turns: &[Turn]) -> Step {
    Step {
        ms,
        after_publication: None,
        expires_ms: None,
        name,
        input: Some(turns.to_vec()),
    }
}
pub(super) fn mark(ms: u64, name: &'static str) -> Step {
    Step {
        ms,
        after_publication: None,
        expires_ms: None,
        name,
        input: None,
    }
}
fn mark_after(ms: u64, name: &'static str, anchor: &'static str) -> Step {
    Step {
        after_publication: Some(anchor),
        ..mark(ms, name)
    }
}
#[cfg(windows)]
pub fn comparison_steps() -> Vec<Step> {
    use super::reading_cases::{chinese, korean, school};
    vec![
        input(0, "pair", &[A, BB]),
        input(600, "full-up", &[BB, C]),
        input(1200, "second", &[C, D]),
        input(1290, "retarget", &[D, E]),
        input(1850, "replace", &[A, B]),
        input(2350, "push", &[B, C]),
        input(2440, "upper-expired", &[C.lower()]),
        input(3000, "pair-again", &[A, B]),
        input(3600, "burst", &[B, C]),
        input(3620, "fast-retarget", &[C, D]),
        input(3640, "next-fast", &[D, E]),
        input(3660, "last-fast", &[E, A]),
        input(4300, "reset", &[B, korean(false, false)]),
        input(4900, "guide-push", &[korean(false, false), school(false)]),
        input(4940, "guide-ready", &[korean(true, false), school(false)]),
        input(4970, "revision", &[korean(true, true), school(false)]),
        input(5500, "promotion", &[school(true), chinese()]),
        input(6100, "retain-lower", &[chinese().lower()]),
        input(6650, "clear-push", &[chinese(), B]),
        input(6700, "clear", &[]),
        input(7200, "fresh", &[E]),
        mark(7800, "idle"),
    ]
}

pub fn steps(id: &str) -> Vec<Step> {
    let mut script = match id {
        "readings" => {
            use super::reading_cases::{
                both, chinese, chinese_cue, controls::pressure, korean, school,
            };
            let card = |id, main, secondary| Turn {
                id,
                main,
                secondary,
                languages: ["en", "en"],
                peer: false,
                lower_slot: false,
                readings: None,
            };
            vec![
                input(
                    0,
                    "cue-direction",
                    &[card(
                        "I:direction",
                        "Reading direction",
                        "Top: both rows have guides. Bottom: translation only.",
                    )],
                ),
                input(3000, "reference-pair", &[both(), chinese()]),
                input(
                    5800,
                    "cue-late",
                    &[card(
                        "I:late",
                        "Late guides",
                        "Watch the Korean main gain guides as it moves up.",
                    )],
                ),
                input(8800, "pending-pair", &[chinese(), korean(false, false)]),
                input(10500, "full-up", &[korean(false, false), school(false)]),
                input(10570, "guide-ready", &[korean(true, false), school(false)]),
                input(10630, "text-revision", &[korean(true, true), school(false)]),
                mark_after(10500 + DURATION, "guide-rest", "full-up"),
                input(13600, "promoted", &[school(true), chinese()]),
                input(13696, "partner-expired", &[school(true)]),
                mark_after(13600 + DURATION, "promotion-rest", "promoted"),
                input(
                    16800,
                    "cue-priority",
                    &[card(
                        "I:priority",
                        "Reading priority",
                        "With limited space, the translation keeps its guide.",
                    )],
                ),
                input(19800, "overflow", &[pressure(true, true), chinese_cue()]),
                mark(22700, "overflow-hold"),
                input(
                    23300,
                    "cue-removal",
                    &[
                        pressure(true, true),
                        Turn {
                            secondary: "Next: both captions and their guides disappear.",
                            ..chinese_cue()
                        },
                    ],
                ),
                input(26300, "clear", &[]),
                mark(27800, "idle"),
            ]
        }
        "ink-exception" => vec![
            input(0, "pair", &[A, B]),
            input(500, "moving", &[B, C]),
            input(600, "exception", &[B, exceptional_turn()]),
            mark(1000, "exception-hold"),
            input(1300, "recover-start", &[E, B]),
            mark(1410, "recover-mid"),
            mark(1520, "recover-rest"),
            mark(2000, "idle"),
        ],
        "static" => vec![
            input(0, "held", &[A]),
            mark(3500, "idle"),
            input(5500, "clear", &[]),
            mark(6200, "clear-idle"),
        ],
        "placement" => vec![
            input(0, "first-self", &[A]),
            input(800, "join", &[A, B]),
            input(1500, "top-expired", &[B.lower()]),
            input(2200, "lower-revised", &[BB.lower()]),
            input(2900, "full-up", &[BB, C]),
            mark(2900 + DURATION, "push-rest"),
            input(3600, "bottom-expired", &[BB]),
            input(4300, "clear", &[]),
            input(5000, "first-peer", &[C]),
            input(5700, "upper-insertion", &[A, C]),
            mark(5700 + DURATION, "insertion-rest"),
            input(6400, "peer-retained", &[C.lower()]),
            input(7100, "fill-above", &[PB, C]),
            input(7800, "peer-push", &[C, D]),
            mark(7860, "peer-middle"),
            input(7900, "peer-retarget", &[D, E]),
            mark(7900 + DURATION, "peer-rest"),
            mark(8900, "idle"),
        ],
        "interrupt" => vec![
            input(0, "pair", &[A, B]),
            input(1000, "full-up", &[B, C]),
            input(1090, "partner-expired", &[B]),
            mark_after(1000 + DURATION, "survivor-rest", "full-up"),
            input(1900, "pair-again", &[A, B]),
            mark(1900 + DURATION, "older-rest"),
            input(2600, "first-fast", &[B, C]),
            input(2620, "fast-retarget", &[C, D]),
            input(2640, "next-fast", &[D, E]),
            input(2660, "empty-viewport", &[E, A]),
            mark(2750, "re-entry"),
            input(2780, "coalesced-replacement", &[B, D]),
            input(3550, "new-scroll", &[D, E]),
            input(3630, "clear", &[]),
            mark(4000, "clear-idle"),
            input(4250, "fresh", &[E]),
            mark(5200, "idle"),
        ],
        "revision" => vec![
            input(0, "first", &[A, B]),
            input(1600, "full-up", &[B, C]),
            mark(1650, "mid-scroll"),
            input(1690, "updated", &[BB, CC]),
            mark_after(1600 + DURATION, "rest", "full-up"),
            mark(4000, "idle"),
        ],
        "divider" => vec![
            input(0, "pair", &[PB, C]),
            input(1800, "push", &[C, D]),
            mark(1860, "mid-push"),
            mark(1800 + DURATION, "rest"),
            input(
                2500,
                "overlap-start",
                &[Turn { id: D.id, ..C }, overlap_turn()],
            ),
            mark(2610, "overlap-mid"),
            mark(2720, "overlap-rest"),
            input(3300, "return", &[C, D]),
            input(3800, "forward", &[D, PB]),
            mark(4250, "forward-hold"),
            input(4500, "reverse", &[C, D]),
            mark(4950, "reverse-hold"),
            mark(5300, "idle"),
        ],
        "reuse" | "large" => vec![
            input(0, "pair", &[A, BB]),
            input(1600, "full-up", &[BB, C]),
            mark(1660, "mid-scroll"),
            input(1700, "retarget", &[C, D]),
            mark(1750, "mid-retarget"),
            mark(1700 + DURATION, "second-rest"),
            mark(3000, "idle"),
        ],
        _ => unreachable!(),
    };
    let mut previous = None;
    for step in &mut script {
        step.after_publication = step.after_publication.or(previous);
        if step.input.is_some() {
            previous = Some(step.name);
        }
    }
    script
}
