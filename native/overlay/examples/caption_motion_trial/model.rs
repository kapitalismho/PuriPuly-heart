use serde::Serialize;
use serde_json::{json, Value};

pub use puripuly_heart_overlay::basic_scroll::{CONTRACT, DURATION_MS as DURATION, WIDTH};
pub const CASES: [(&str, &str, &str); 8] = [
    ("static", "Held caption: visible source versus atlas", "Compare visibility, outline and physical size at unchanged settings. Hold until deliberate clear; no later submit should be needed."),
    ("reuse", "Full scroll and mid-motion retarget", "Watch the moving survivor continue from its current pose on the second arrival; watch both settle."),
    ("revision", "Secondary fill and revised translation", "The new texts appear promptly without restarting the half-slot movement."),
    ("placement", "Canonical placement and expiry", "Check centered lone Self, bottom lone Peer, half/full upward moves, downward/upward re-centering, and insertion above Peer without movement."),
    ("interrupt", "Reverse, burst, clear and recover", "Watch reversal, rapid supersession, clipped re-entry and fresh content after clear."),
    ("divider", "Fixed speaker divider and bidirectional wrap", "Watch the single rule stay fixed. Look for a flash or doubled text as D crosses the texture seam and returns."),
    ("large", "Large 1.2 calibration", "Check readable wrapped text, edges and two-slot clipping; compare panel footprint at 1.2, not normal size."),
    ("ink-exception", "Very tall ink and immediate scroll recovery", "A deliberately tall stack of accent marks settles the column without animation. Watch the next ordinary arrangement scroll immediately."),
];

pub fn describe() -> Value {
    let allocation = "3072-wide backing fixed through UI scale 1.2. Larger custom geometry can resize only at a calibration reset. Required atlas rows = 3*max(930, viewport rows)+4, limited to 16384 on D3D feature level 11 or 8192 on level 10. Unsupported atlas extent fails explicitly. Ink exceeding the fixed column span is rendered in the canonical viewport without motion; fitting arrangements resume ordinary motion immediately. Bounds ticks allocate no images.";
    json!({"schema_version":1,"motion_contract":CONTRACT,"duration_ms":DURATION,"allocation_policy":allocation,"curve":{"name":"Flutter easeOutCubic","bezier":[0.215,0.61,0.355,1.0]},"cases":CASES.map(|(id,title,observation)| json!({"id":id,"title":title,"observation":observation,"variants":["off","scroll"],"estimated_seconds":steps(id).last().unwrap().ms / 1000 + 2})),"variant_semantics":{"off":"Matched 3072-wide direct viewport and canonical placement without motion (not the 4096 production baseline)","scroll":"Production Basic scroll, 3072-wide periodic cropped column and independent divider","slide":"Available separately via the production executable and original measurement probe"},"evidence_limitations":["Synthetic semantic inputs, not app admission, real expiry or compatibility retries.","GPU readback and OpenVR requests do not establish headset or PICO visibility.","No readings or extra first-caption or translation effects."]})
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Turn {
    pub id: &'static str,
    pub main: &'static str,
    pub secondary: &'static str,
    pub languages: [&'static str; 2],
    pub peer: bool,
}
const A: Turn = Turn {
    id: "A:1",
    main: "A  오늘은 역 앞에서 만나요. AV W/M 1.,!?",
    secondary: "",
    languages: ["ko", "en"],
    peer: false,
};
const B: Turn = Turn {
    id: "B:1",
    main: "B  다음 정거장에서 만나요",
    secondary: "",
    languages: ["ko", "ja"],
    peer: false,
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
};
const E: Turn = Turn {
    id: "E:1",
    main: "E  다시 시작합니다",
    secondary: "Fresh after clear",
    languages: ["ko", "en"],
    peer: false,
};
const PB: Turn = Turn { peer: true, ..BB };

pub fn exceptional_turn() -> Turn {
    static STACK: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| format!("A{}", "\u{301}".repeat(128)));
    Turn { main: STACK.as_str(), languages: ["en","zh"], ..C }
}
#[derive(Serialize)]
pub struct Step {
    pub ms: u64,
    pub name: &'static str,
    pub after_publication: Option<&'static str>,
    pub input: Option<Vec<Turn>>,
}
fn input(ms: u64, name: &'static str, turns: &[Turn]) -> Step {
    Step {
        ms,
        after_publication: None,
        name,
        input: Some(turns.to_vec()),
    }
}
fn mark(ms: u64, name: &'static str) -> Step {
    Step {
        ms,
        after_publication: None,
        name,
        input: None,
    }
}
fn mark_after(ms: u64, name: &'static str, anchor: &'static str) -> Step {
    Step { after_publication: Some(anchor), ..mark(ms, name) }
}
pub fn steps(id: &str) -> Vec<Step> {
    let mut script = match id {
        "ink-exception" => vec![
            input(0, "pair", &[A,B]), input(500, "moving", &[B,C]),
            input(600, "exception", &[B,exceptional_turn()]), mark(1000, "exception-hold"),
            input(1300, "recover-start", &[E,B]), mark(1410, "recover-mid"),
            mark(1520, "recover-rest"), mark(2000, "idle"),
        ],
        "static" => vec![
            input(0, "held", &[A]),
            mark(3500, "idle"),
            input(5500, "clear", &[]),
            mark(6200, "clear-idle"),
        ],
        "placement" => vec![
            input(0, "center-self", &[A]),
            input(800, "half-up", &[A, B]),
            input(1500, "top-expired-recenter", &[B]),
            input(2200, "pair", &[B, C]),
            input(2900, "bottom-expired-recenter", &[B]),
            input(3600, "lone-peer", &[C]),
            input(4300, "upper-insertion", &[A, C]),
            input(5000, "peer-no-move", &[C]),
            input(5700, "full-up", &[C, D]),
            mark(6800, "idle"),
        ],
        "interrupt" => vec![
            input(0, "pair", &[A, B]),
            input(1000, "full-up", &[B, C]),
            input(1090, "reverse", &[B]),
            input(1900, "pair-again", &[A, B]),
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
            input(0, "first", &[B]),
            input(1600, "half-up", &[B, C]),
            mark(1650, "mid-scroll"),
            input(1690, "updated", &[BB, CC]),
            mark_after(1600 + DURATION, "rest", "half-up"),
            mark(4000, "idle"),
        ],
        "divider" => vec![
            input(0, "pair", &[PB, C]),
            input(1800, "push", &[C, D]),
            mark(1860, "mid-push"),
            mark(1800 + DURATION, "rest"),
            input(2500, "advance-one", &[D, PB]),
            input(2900, "advance-two", &[PB, C]),
            input(3300, "advance-three", &[C, D]),
            input(3800, "seam-forward", &[D, PB]),
            mark(4250, "forward-hold"),
            input(4500, "seam-reverse", &[C, D]),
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
