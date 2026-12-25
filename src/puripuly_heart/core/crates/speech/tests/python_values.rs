mod common;

use std::collections::{BTreeMap, HashMap};

use puripuly_base::speech::{Arrival, BLOCK, Boundary, Heard, Interruption, Piece, Position};
use puripuly_base::{Channel, Failure, FailureCategory, Time};
use puripuly_speech::{Cutting, Mute, Replay, Settings, features, segments};
use serde::Deserialize;

const SCORE_LIMIT: f32 = 1e-4;
const FEATURE_LIMIT: f32 = 1e-4;
const TIME_LIMIT_MS: u64 = 33;

fn multiplies_exactly() -> bool {
    is_x86_feature_detected!("avx512vnni") || is_x86_feature_detected!("avxvnni")
}

#[test]
fn silero_scores() {
    let expected: BTreeMap<String, Vec<f32>> = common::values("scores.json");
    let mut silero = common::silero(Channel::Own);
    let mut furthest = 0.0_f32;
    for (name, scores) in expected {
        silero.forget();
        let sound = common::sound(&name);
        let blocks = sound.as_chunks::<BLOCK>().0;
        assert_eq!(blocks.len(), scores.len());
        for (block, expected) in blocks.iter().zip(scores) {
            let score = silero.score(block).unwrap();
            furthest = furthest.max((score - expected).abs());
        }
    }
    println!("furthest from Python: {furthest}");
    assert!(furthest <= SCORE_LIMIT, "{furthest}");
}

#[derive(Deserialize)]
struct Judged {
    sound: String,
    samples: usize,
    features: Vec<f32>,
    score: f32,
    score_without_vnni: f32,
}

#[test]
fn smart_turn_features_and_scores() {
    let expected: Vec<Judged> = common::values("smart-turn.json");
    let mut model = common::smart_turn();
    let (mut furthest_feature, mut furthest_score) = (0.0_f32, 0.0_f32);
    for case in expected {
        let sound = &common::sound(&case.sound)[..case.samples];
        let sound = &sound[sound.len().saturating_sub(8 * 16_000)..];
        let mut window = vec![0.0; 8 * 16_000 - sound.len()];
        window.extend_from_slice(sound);
        let found = features(&window);
        assert_eq!(found.len(), 80 * 800);
        for (found, expected) in found.iter().step_by(97).zip(&case.features) {
            furthest_feature = furthest_feature.max((found - expected).abs());
        }
        let score = model.score(&window).unwrap();
        let expected = if multiplies_exactly() {
            case.score
        } else {
            case.score_without_vnni
        };
        furthest_score = furthest_score.max((score - expected).abs());
    }
    println!("furthest from Python: features {furthest_feature}, scores {furthest_score}");
    assert!(furthest_feature <= FEATURE_LIMIT, "{furthest_feature}");
    assert!(furthest_score <= SCORE_LIMIT, "{furthest_score}");
}

#[derive(Clone, Copy, Default, Deserialize)]
struct Chosen {
    onset: Option<f64>,
    hangover_ms: Option<u64>,
    pre_roll_ms: Option<u64>,
    cloud: Option<bool>,
    smart_turn: Option<bool>,
}

impl Chosen {
    fn over(self, settings: Settings) -> Settings {
        let cutting = match settings.cutting {
            Cutting::ForDelivery { cloud, smart_turn } => Cutting::ForDelivery {
                cloud: self.cloud.unwrap_or(cloud),
                smart_turn: self.smart_turn.unwrap_or(smart_turn),
            },
            other => other,
        };
        Settings {
            onset: self.onset.unwrap_or(settings.onset),
            hangover_ms: self.hangover_ms.unwrap_or(settings.hangover_ms),
            pre_roll_ms: self.pre_roll_ms.unwrap_or(settings.pre_roll_ms),
            cutting,
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Act {
    Play {
        play: String,
        from: usize,
        to: Option<usize>,
    },
    Quiet {
        quiet: usize,
    },
    HandedOver {
        #[serde(rename = "handed_over")]
        _handed_over: bool,
    },
    Stall {
        stall: u64,
    },
    Fail {
        #[serde(rename = "fail")]
        _fail: bool,
    },
    Mute {
        mute: String,
    },
    Change {
        change: Chosen,
    },
    Lost {
        lost: Option<u64>,
    },
}

#[derive(Debug, Deserialize, PartialEq)]
struct Expected {
    onset: bool,
    lead_at: Option<u64>,
    lead: usize,
    from: u64,
    samples: usize,
    crc: u32,
    boundary: String,
    silence_ms: u64,
    unfinished: bool,
    at_ms: u64,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    peer: bool,
    settings: Chosen,
    #[serde(default)]
    judge: Option<String>,
    #[serde(default)]
    shared: bool,
    #[serde(default)]
    mute: Option<String>,
    script: Vec<Act>,
    segments: Vec<Expected>,
    breaks: Vec<String>,
    scores: Option<f32>,
    heard_samples: usize,
    heard_crc: u32,
    without_vnni: Option<WithoutVnni>,
}

#[derive(Deserialize)]
struct WithoutVnni {
    segments: BTreeMap<usize, Expected>,
    scores: f32,
}

fn crc(samples: &[f32]) -> u32 {
    let bytes: Vec<u8> = samples
        .iter()
        .flat_map(|sample| ((sample * 32768.0) as i16).to_le_bytes())
        .collect();
    crc32fast::hash(&bytes)
}

fn mute(state: &str, now: Time) -> Mute {
    match state {
        "muted" => Mute::Muted { from: now },
        "open" => Mute::Open,
        _ => Mute::Unknown { since: now },
    }
}

fn python_name(boundary: Boundary, peer: bool) -> &'static str {
    match boundary {
        Boundary::Silence => "silence",
        Boundary::Pause if peer => "delivery_pause",
        Boundary::Pause => "decay",
        Boundary::Deadline => "delivery_deadline",
        Boundary::Interrupted => "source_discontinuity",
        Boundary::SourceEnded => "source_eof",
    }
}

fn run(scenario: &Scenario, sounds: &HashMap<String, Vec<f32>>) -> Vec<Heard> {
    let (channel, settings) = if scenario.peer {
        (Channel::Peer, Settings::PEER)
    } else {
        (Channel::Own, Settings::OWN)
    };
    let mut settings = scenario.settings.over(settings);
    let judged = scenario.peer && scenario.judge.is_none();
    let mut replay = Replay::new(
        channel,
        settings,
        common::silero(channel),
        judged.then(common::smart_turn),
    );
    replay.share_segments(scenario.shared);
    if let Some(state) = &scenario.mute {
        replay.mute(mute(state, Time::ZERO));
    }
    let (mut at, mut waited, mut ended) = (0_u64, 0_u64, None);
    let mut heard = Vec::new();
    for act in &scenario.script {
        let sound = match act {
            Act::Play { play, from, to } => {
                let sound = &sounds[play];
                &sound[*from..to.unwrap_or(sound.len()).min(sound.len())]
            }
            Act::Quiet { quiet } => &vec![0.0; *quiet][..],
            _ => &[],
        };
        if !sound.is_empty() {
            for samples in sound.chunks(BLOCK) {
                let first = Position(at);
                at += samples.len() as u64;
                heard.extend(
                    replay
                        .arrive(Arrival::Sound(Piece {
                            at: first,
                            heard: Time(at / 16 + waited),
                            samples: samples.to_vec(),
                        }))
                        .unwrap(),
                );
            }
            continue;
        }
        let now = Time(at / 16 + waited);
        match act {
            Act::Lost { lost } => {
                at += lost.unwrap_or(0);
                let lost = Interruption::Lost { samples: *lost };
                heard.extend(replay.arrive(Arrival::Interrupted(lost)).unwrap());
            }
            Act::HandedOver { .. } => {
                let handed_over = Arrival::Interrupted(Interruption::HandedOver);
                heard.extend(replay.arrive(handed_over).unwrap());
            }
            Act::Stall { stall } => {
                waited += stall;
                heard.extend(replay.wait(now.after(*stall)));
            }
            Act::Mute { mute: state } => replay.mute(mute(state, now)),
            Act::Change { change } => {
                settings = change.over(settings);
                replay.change(settings);
            }
            Act::Fail { .. } => {
                ended = Some(Failure::new(
                    "capture",
                    "read",
                    "device_lost",
                    FailureCategory::Unavailable,
                ));
            }
            Act::Play { .. } | Act::Quiet { .. } => {}
        }
    }
    heard.extend(replay.arrive(Arrival::Ended(ended)).unwrap());
    heard
}

#[test]
fn segments_of_every_scenario() {
    let mut scenarios: Vec<Scenario> = common::values("segments.json");
    for scenario in &mut scenarios {
        if let Some(other) = scenario.without_vnni.take_if(|_| !multiplies_exactly()) {
            for (index, segment) in other.segments {
                scenario.segments[index] = segment;
            }
            scenario.scores = Some(other.scores);
        }
    }
    let sounds: HashMap<String, Vec<f32>> = ["sentence-en", "talk-ko", "short-en", "noisy-ko"]
        .map(|name| (name.to_owned(), common::sound(name)))
        .into();
    let mut different = Vec::new();
    let mut count = 0;
    for scenario in &scenarios {
        let heard = run(scenario, &sounds);
        let leads: Vec<(Option<u64>, usize)> = heard
            .iter()
            .filter_map(|event| match event {
                Heard::Began { from, lead, .. } => Some((
                    lead.first()
                        .map(|block| block.at.0)
                        .filter(|at| at < &from.0),
                    lead.iter()
                        .filter(|block| block.at < *from)
                        .map(|block| block.samples.len())
                        .sum(),
                )),
                _ => None,
            })
            .collect();
        let ends: Vec<Time> = heard
            .iter()
            .filter_map(|event| match event {
                Heard::Ended { at, .. } => Some(*at),
                _ => None,
            })
            .collect();
        let mut breaks: Vec<&str> = heard
            .iter()
            .filter_map(|event| match event {
                Heard::Interrupted(Interruption::HandedOver) => Some("command_pause"),
                Heard::Interrupted(_) => Some("source_discontinuity"),
                _ => None,
            })
            .collect();
        if !scenario
            .script
            .iter()
            .any(|act| matches!(act, Act::Fail { .. }))
        {
            breaks.push("source_eof");
        }
        let scores: f32 = heard
            .iter()
            .filter_map(|event| match event {
                Heard::Sound { block, .. } => Some(block.likeness),
                _ => None,
            })
            .sum();
        let sound: Vec<f32> = heard
            .iter()
            .filter_map(|event| match event {
                Heard::Sound { block, .. } => Some(block.samples.iter().copied()),
                _ => None,
            })
            .flatten()
            .filter(|sample| *sample != 0.0)
            .collect();
        let found: Vec<Expected> = segments(heard)
            .into_iter()
            .zip(leads)
            .zip(ends)
            .enumerate()
            .map(|(index, ((segment, (lead_at, lead)), at))| {
                let expected_at = scenario
                    .segments
                    .get(index)
                    .map_or(u64::MAX, |expected| expected.at_ms);
                Expected {
                    onset: segment.onset,
                    lead_at,
                    lead,
                    from: segment.from.0,
                    samples: segment.samples.len(),
                    crc: crc(&segment.samples),
                    boundary: python_name(segment.boundary, scenario.peer).to_owned(),
                    silence_ms: segment.silence_ms,
                    unfinished: segment.unfinished,
                    at_ms: if at.0.abs_diff(expected_at) <= TIME_LIMIT_MS
                        || segment.boundary == Boundary::Interrupted
                    {
                        expected_at
                    } else {
                        at.0
                    },
                }
            })
            .collect();
        count += found.len();
        let same = found == scenario.segments
            && breaks == scenario.breaks
            && scenario
                .scores
                .is_none_or(|expected| (scores - expected).abs() < 1e-3)
            && sound.len() == scenario.heard_samples
            && crc(&sound) == scenario.heard_crc;
        if !same {
            let pairs = found.iter().zip(&scenario.segments);
            let first = pairs
                .enumerate()
                .find(|(_, (found, expected))| found != expected);
            different.push(format!(
                "{}: {} of {} segments, {breaks:?} of {:?}, {} of {} samples, scores {scores} of {:?}, first {first:?}",
                scenario.name,
                found.len(),
                scenario.segments.len(),
                scenario.breaks,
                sound.len(),
                scenario.heard_samples,
                scenario.scores,
            ));
        }
    }
    println!("{count} segments in {} scenarios", scenarios.len());
    assert!(different.is_empty(), "{}", different.join("\n"));
}
