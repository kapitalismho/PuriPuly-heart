use std::collections::BTreeMap;
use std::sync::Arc;

use puripuly_base::speech::{
    Boundary, LanguageRun, Outcome, Recognized, Recognizer, SegmentId, SourceLanguage, Speaker,
    SpeakerChange, SpeakerRun, SpeechId, Transcript,
};
use puripuly_base::{
    Channel, ContextEntry, Failure, FailureCategory, Piece, Seen, TargetState, Time, Turn, TurnId,
    TurnPhase, Voice,
};
use puripuly_conversation::{
    Conversation, Effect, Event, Kind, Languages, Limits, Service, Settings, Ticket, TypedLine,
};
use serde_json::{Value, json};

fn exported(name: &str) -> Value {
    let path = format!(
        "{}/../../../../../protocol/values/conversation/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    let content = std::fs::read_to_string(path).expect("the exported values are in the repository");
    serde_json::from_str(&content).expect("the exported values are JSON")
}

fn text(value: &Value) -> &str {
    value.as_str().expect("a text")
}

fn number(value: &Value) -> u64 {
    value.as_u64().expect("a number")
}

fn list(value: &Value) -> &[Value] {
    value.as_array().expect("a list")
}

fn failure() -> Failure {
    Failure::new(
        "translation",
        "translate",
        "provider_error",
        FailureCategory::Provider,
    )
}

struct Replay {
    conversation: Conversation,
    channel: Channel,
    settings: Settings,
    recognizer: Arc<Recognizer>,
    now: Time,
    tickets: Vec<Ticket>,
    numbers: BTreeMap<u64, u64>,
    shown: Vec<TurnId>,
    history: Vec<(TurnId, Value)>,
    told: BTreeMap<TurnId, Arc<Turn>>,
    pieces: BTreeMap<TurnId, (String, Arc<Piece>)>,
    held: Vec<SegmentId>,
    log: Vec<Value>,
}

impl Replay {
    fn new(channel: Channel, sequence: &Value) -> Self {
        let provider: Arc<str> = text(&sequence["provider"]).into();
        let detected = sequence["detected"] == true;
        let languages = |source: &str, detected, targets: Vec<Arc<str>>| Languages {
            source: source.into(),
            detected,
            targets,
        };
        let settings = Settings {
            own: languages(
                "ko",
                channel == Channel::Own && detected,
                match channel {
                    Channel::Own => list(&sequence["targets"])
                        .iter()
                        .map(|target| text(target).into())
                        .collect(),
                    Channel::Peer => vec!["en".into()],
                },
            ),
            peer: languages("en", detected, vec!["ko".into()]),
            peer_speakers: sequence["speakers"] == true,
            translating: true,
            concurrency: 10,
            prompt: None,
            captions: true,
            caption_scale_percent: 100,
        };
        let mut conversation = Conversation::new(Arc::new(settings.clone()), Limits::default());
        conversation.on_event(
            Time::ZERO,
            Event::ServiceReplaced(Some(Service {
                insists: sequence["insists"] == true,
                slots: None,
            })),
        );
        let source = match (channel, detected) {
            (Channel::Own, false) => SourceLanguage::Fixed("ko".into()),
            (Channel::Peer, false) => SourceLanguage::Fixed("en".into()),
            (_, true) => SourceLanguage::Detected {
                expected: Arc::default(),
            },
        };
        Self {
            conversation,
            channel,
            settings,
            recognizer: Arc::new(Recognizer {
                provider,
                revision: 0,
                source,
            }),
            now: Time::ZERO,
            tickets: Vec::new(),
            numbers: BTreeMap::new(),
            shown: Vec::new(),
            history: Vec::new(),
            told: BTreeMap::new(),
            pieces: BTreeMap::new(),
            held: Vec::new(),
            log: Vec::new(),
        }
    }

    fn pass(&mut self, until: Option<Time>) {
        while let Some(wake) = self.conversation.next_wake() {
            if until.is_some_and(|until| wake > until) {
                break;
            }
            self.now = wake;
            self.send(Event::Tick);
        }
    }

    fn note(&mut self, entry: Value) {
        let mut entry = entry;
        entry
            .as_array_mut()
            .expect("an entry is a list")
            .insert(0, self.now.0.into());
        self.log.push(entry);
    }

    fn send(&mut self, event: Event) {
        for effect in self.conversation.on_event(self.now, event) {
            match effect {
                Effect::Translate(request) => {
                    self.tickets.push(request.ticket);
                    let kind = match request.kind {
                        Kind::Final | Kind::Repair => "final",
                        Kind::Preview => "preview",
                        Kind::Continuation => "continuation",
                    };
                    let context: Vec<Value> = request
                        .context
                        .iter()
                        .map(|entry| context(entry, &request.target))
                        .collect();
                    self.note(json!([
                        "ask",
                        self.tickets.len(),
                        kind,
                        &*request.source.text,
                        &*request.source.language,
                        &*request.target,
                        context
                    ]));
                }
                Effect::StopTranslation(ticket) => {
                    let index = self.tickets.iter().position(|known| *known == ticket);
                    self.note(json!(["stop", index.expect("only what was asked") + 1]));
                }
                Effect::Turn(turn) if turn.channel == self.channel => match self.channel {
                    Channel::Own => self.moved(turn),
                    Channel::Peer => self.record(&turn),
                },
                Effect::Withdrawn(turn) => {
                    self.told.remove(&turn);
                    self.history.retain(|(known, _)| *known != turn);
                }
                Effect::Piece(piece) => self.piece(piece),
                Effect::PieceGone(piece) => {
                    let (name, _) = self.pieces.remove(&piece).expect("only what was shown");
                    self.note(json!(["gone", name]));
                }
                Effect::Holding(segments) => self.held = segments,
                _ => {}
            }
        }
    }

    fn moved(&mut self, turn: Arc<Turn>) {
        let before = self.told.insert(turn.id, turn.clone());
        let state = |state: &TargetState| match state {
            TargetState::Pending => ("pending", None),
            TargetState::Ready(answer) => ("ready", Some(answer.to_string())),
            TargetState::Failed | TargetState::Expired => ("failed", None),
            TargetState::Cancelled => ("cancelled", None),
            TargetState::SourceOnly => ("source_only", None),
        };
        if !turn.typed() {
            let known = self.shown.iter().position(|known| *known == turn.id);
            let number = known.unwrap_or_else(|| {
                self.shown.push(turn.id);
                self.shown.len() - 1
            });
            let status = match turn.phase {
                TurnPhase::Open | TurnPhase::Closed => "active",
                TurnPhase::Complete => "complete",
                TurnPhase::Failed => "failed",
                TurnPhase::Cancelled => "cancelled",
                TurnPhase::Expired => "expired",
            };
            let targets = turn.targets.iter().map(|target| {
                let (state, answer) = state(&target.state);
                json!([&*target.language, state, answer])
            });
            let targets: Vec<Value> = targets.collect();
            let number = number + 1;
            self.log
                .retain(|entry| entry[0] != self.now.0 || entry[1] != "turn" || entry[2] != number);
            self.note(json!([
                "turn",
                number,
                &*turn.source.text,
                turn.phase != TurnPhase::Open,
                status,
                targets
            ]));
            return;
        }
        for (index, target) in turn.targets.iter().enumerate() {
            let pending = |turn: &Arc<Turn>| turn.targets[index].state == TargetState::Pending;
            if pending(&turn) || before.as_ref().is_some_and(|before| !pending(before)) {
                continue;
            }
            let (state, answer) = state(&target.state);
            self.note(json!([
                "line",
                &*turn.source.text,
                &*target.language,
                if state == "ready" {
                    "translated"
                } else {
                    state
                },
                answer
            ]));
        }
    }

    fn record(&mut self, turn: &Turn) {
        let (outcome, answer) = match &turn.targets[0].state {
            TargetState::Pending | TargetState::Cancelled => return,
            TargetState::Ready(answer) => ("translated", Some(&**answer)),
            TargetState::SourceOnly => ("source_only", None),
            _ => ("failed", None),
        };
        let line = (turn.id, json!([&*turn.source.text, outcome, answer]));
        let place = |id: TurnId| self.history.iter().position(|(known, _)| *known == id);
        match (place(turn.id), turn.after.and_then(place)) {
            (Some(known), _) => self.history[known] = line,
            (None, Some(before)) => self.history.insert(before + 1, line),
            (None, None) => self.history.push(line),
        }
    }

    fn piece(&mut self, piece: Arc<Piece>) {
        let voice = match &piece.voice {
            Voice::Undivided => Value::Null,
            Voice::Unclear => json!([null, null]),
            Voice::Known { speaker, color } => json!([&*speaker.label, color]),
        };
        let known = self.pieces.get(&piece.id);
        let recolored = known.is_some_and(|(_, known)| {
            Piece {
                voice: piece.voice.clone(),
                ..Piece::clone(known)
            } == *piece
        });
        let name = known.map_or_else(
            || format!("{} {}", self.now.0, piece.source.text.trim()),
            |(name, _)| name.clone(),
        );
        if piece.as_original {
            self.note(json!(["original", &*piece.source.text]));
        } else if recolored {
            self.note(json!(["voice", name, voice]));
        } else {
            let absorbed: Vec<&str> = piece
                .absorbs
                .iter()
                .filter_map(|id| self.pieces.get(id))
                .map(|(name, _)| &**name)
                .collect();
            self.note(json!([
                "piece",
                name,
                if piece.preview { "preview" } else { "final" },
                &*piece.source.text,
                &*piece.source.language,
                piece.translation.as_deref().unwrap_or_default(),
                absorbed,
                if piece.preview { Value::Null } else { voice }
            ]));
        }
        self.pieces.insert(piece.id, (name, piece));
    }

    fn speech(&self, step: &Value) -> SpeechId {
        let number = match (&step["speech"], &step["segment"], &step["number"]) {
            (Value::Null, Value::Null, unit) => {
                return SpeechId::Unit {
                    channel: self.channel,
                    stream: number(&step["stream"]),
                    number: number(unit),
                };
            }
            (Value::Null, segment, _) => number(segment),
            (speech, ..) => number(speech),
        };
        if &*self.recognizer.provider == "gemini_transcribe" && self.channel == Channel::Peer {
            SpeechId::Unit {
                channel: self.channel,
                stream: 0,
                number,
            }
        } else {
            SpeechId::Segment(SegmentId {
                channel: self.channel,
                number,
            })
        }
    }

    fn act(&mut self, step: &Value) {
        let at = self.now;
        let recognizer = self.recognizer.clone();
        let transcript = |text: &str| Transcript {
            text: text.into(),
            ..Transcript::default()
        };
        let segment = |value: &Value| SegmentId {
            channel: self.channel,
            number: number(value),
        };
        let recognized = match text(&step["event"]) {
            "tick" => return self.send(Event::Tick),
            "typed" => {
                let line = TypedLine::new(text(&step["text"])).expect("typed lines have text");
                return self.send(Event::Typed(line));
            }
            "switched" => {
                self.settings.translating = step["on"] == true;
                let settings = Arc::new(self.settings.clone());
                return self.send(Event::Configured(settings));
            }
            "service" => {
                let service = Service {
                    insists: step["insists"] == true,
                    slots: None,
                };
                let service = (step["available"] == true).then_some(service);
                return self.send(Event::ServiceReplaced(service));
            }
            "languages" => {
                let targets = list(&step["targets"])
                    .iter()
                    .map(|target| text(target).into());
                match self.channel {
                    Channel::Own => self.settings.own.targets = targets.collect(),
                    Channel::Peer => self.settings.peer.targets = targets.collect(),
                }
                let settings = Arc::new(self.settings.clone());
                return self.send(Event::Configured(settings));
            }
            "answered" => {
                let ours = self
                    .numbers
                    .iter()
                    .find(|(_, theirs)| **theirs == number(&step["request"]));
                let ticket = self.tickets[*ours.expect("both asked it").0 as usize - 1];
                let result = step["text"].as_str().map(Arc::from).ok_or_else(failure);
                return self.send(Event::Answered { ticket, result });
            }
            seen @ ("whole" | "over") => {
                let name = text(&step["piece"]).trim();
                let known = self.pieces.iter().find(|(_, (known, _))| known == name);
                let piece = *known.expect("only shown pieces are seen").0;
                let seen = if seen == "over" {
                    Seen::Over
                } else {
                    Seen::Whole(text(&step["text"]).into())
                };
                return self.send(Event::Seen { piece, seen });
            }
            "began" => {
                let SpeechId::Segment(segment) = self.speech(step) else {
                    return self.send(Event::Tick);
                };
                Recognized::Began {
                    segment,
                    heard_from: at,
                    at,
                    onset: true,
                    recognizer,
                }
            }
            "ended" => {
                let SpeechId::Segment(segment) = self.speech(step) else {
                    panic!("only segments end");
                };
                if let Some(holding) = step["holding"].as_array() {
                    let holding: Vec<u64> = holding.iter().map(number).collect();
                    let held: Vec<u64> = self.held.iter().map(|held| held.number).collect();
                    assert_eq!(held, holding, "speech that can still be joined");
                }
                Recognized::Ended {
                    segment,
                    at,
                    boundary: match step["boundary"].as_str() {
                        Some("delivery_pause") => Boundary::Pause,
                        Some("delivery_deadline") => Boundary::Deadline,
                        _ => Boundary::Silence,
                    },
                    silence_ms: step["silence"].as_u64().unwrap_or(600),
                    unfinished: step["unfinished"] == true,
                    length_ms: step["length"].as_u64().unwrap_or(1_000),
                }
            }
            guess @ ("guess" | "early") => {
                let transcript = transcript(text(&step["text"]));
                Recognized::Guess {
                    speech: self.speech(step),
                    recognizer,
                    settled: if guess == "guess" && self.channel == Channel::Own {
                        transcript.text.len()
                    } else {
                        0
                    },
                    transcript,
                    early: guess == "early",
                    at,
                }
            }
            "frozen" => Recognized::Frozen {
                speech: self.speech(step),
                at,
            },
            "closed" | "unit" => {
                let mut transcript = transcript(text(&step["text"]));
                transcript.speakers = speakers(&step["speakers"], &recognizer.provider);
                let mut end = 0;
                transcript.languages = parts(&step["languages"])
                    .map(|(words, language)| {
                        let start = end;
                        end += words.len();
                        LanguageRun {
                            text: start..end,
                            language: language.unwrap_or_default().into(),
                        }
                    })
                    .collect();
                Recognized::Closed {
                    speech: self.speech(step),
                    recognizer,
                    outcome: match step["outcome"].as_str() {
                        Some("degraded") => Outcome::Partial(transcript, failure()),
                        Some("empty") => Outcome::Empty,
                        Some("cancelled") => Outcome::Cancelled,
                        Some("streamed") => Outcome::Streamed,
                        _ if transcript.text.is_empty() => Outcome::Empty,
                        _ => Outcome::Final(transcript),
                    },
                    joined: step["joined"]
                        .as_array()
                        .map(|joined| joined.iter().map(segment).collect())
                        .unwrap_or_default(),
                    voiced_to: None,
                    at,
                }
            }
            "speakers" => {
                if let Some(merged) = step["merged"].as_array() {
                    let speaker = |label: &Value| Speaker {
                        service: self.recognizer.provider.clone(),
                        scope: "session".into(),
                        label: text(label).into(),
                    };
                    let change = SpeakerChange::Merged {
                        from: speaker(&merged[0]),
                        into: speaker(&merged[1]),
                    };
                    self.send(Event::Recognized(Recognized::Speakers(change)));
                }
                Recognized::Speakers(SpeakerChange::Revised {
                    speech: self.speech(step),
                    speakers: speakers(&step["speakers"], &recognizer.provider),
                })
            }
            other => panic!("{other}"),
        };
        self.send(Event::Recognized(recognized));
    }
}

fn context(entry: &ContextEntry, target: &str) -> Value {
    let translation = entry
        .translations
        .iter()
        .find(|translation| &*translation.language == target);
    json!([
        match entry.channel {
            Channel::Own => "self",
            Channel::Peer => "peer",
        },
        &*entry.source.text,
        &*entry.source.language,
        translation.map(|translation| &*translation.text)
    ])
}

fn parts(value: &Value) -> impl Iterator<Item = (&str, Option<&str>)> {
    let parts = value.as_array().into_iter().flatten();
    parts.map(|part| (text(&part[0]), part[1].as_str()))
}

fn speakers(value: &Value, provider: &Arc<str>) -> Arc<[SpeakerRun]> {
    let mut end = 0;
    parts(value)
        .map(|(words, label)| {
            let start = end;
            end += words.len();
            SpeakerRun {
                text: start..end,
                speaker: label.map(|label| Speaker {
                    service: provider.clone(),
                    scope: "session".into(),
                    label: label.into(),
                }),
                spoken_ms: None,
                overlaps: false,
            }
        })
        .collect()
}

impl Replay {
    fn take(&mut self, expected: &[Value]) -> Vec<Value> {
        let mut log = std::mem::take(&mut self.log);
        for entry in &mut log {
            let mut theirs = expected.iter().filter(|theirs| {
                let numbered = |index| index != 2;
                (0..9)
                    .filter(|index| numbered(*index))
                    .all(|index| theirs[index] == entry[index])
            });
            if entry[1] == "ask"
                && let Some(theirs) = theirs.next()
            {
                self.numbers.insert(number(&entry[2]), number(&theirs[2]));
            }
            if entry[1] == "ask" || entry[1] == "stop" {
                let known = self.numbers.get(&number(&entry[2]));
                entry[2] = known.map_or(Value::Null, |known| (*known).into());
            }
        }
        sorted(log)
    }
}

fn sorted(mut entries: Vec<Value>) -> Vec<Value> {
    entries.sort_by_key(|entry| (number(&entry[0]), entry.to_string()));
    entries
}

fn compare(channel: Channel, name: &str) {
    let mut wrong = Vec::new();
    let sequences = exported(name);
    for (index, sequence) in list(&sequences).iter().enumerate() {
        let mut replay = Replay::new(channel, sequence);
        let steps = list(&sequence["steps"]);
        for (at, step) in steps.iter().enumerate() {
            let time = Time(number(&step["at"]));
            replay.now = time;
            replay.act(step);
            let next = steps.get(at + 1).map(|next| Time(number(&next["at"])));
            if let Some(next) = next {
                replay.pass(Some(next));
            }
            let expected = sorted(list(&step["then"]).to_vec());
            let told = replay.take(&expected);
            let mut history = Vec::new();
            if at + 1 == steps.len() && channel == Channel::Peer {
                let theirs = list(&sequence["history"]).iter().cloned();
                let ours = replay.history.iter().map(|(_, line)| line.clone());
                if !theirs.clone().eq(ours.clone()) {
                    history.extend(theirs.chain([Value::Null]).chain(ours));
                }
            }
            if told != expected || !history.is_empty() {
                let shown = |entries: &[Value]| {
                    let entries: Vec<String> = entries.iter().map(Value::to_string).collect();
                    entries.join("\n    ")
                };
                wrong.push(format!(
                    "sequence {index} ({}), step {at} at {}: {}\n  Python\n    {}\n  here\n    {}\n  history\n    {}",
                    sequence["provider"],
                    time.0,
                    step["event"],
                    shown(&expected),
                    shown(&told),
                    shown(&history)
                ));
                break;
            }
        }
    }
    let count = list(&sequences).len();
    assert!(
        wrong.is_empty(),
        "{} of {count} sequences differ\n{}",
        wrong.len(),
        wrong[..wrong.len().min(12)].join("\n")
    );
}

#[test]
fn the_users_speech_becomes_the_turns_python_makes_of_it() {
    compare(Channel::Own, "own.json");
}

#[test]
fn the_other_sides_speech_becomes_the_pieces_python_makes_of_it() {
    compare(Channel::Peer, "peer.json");
}
