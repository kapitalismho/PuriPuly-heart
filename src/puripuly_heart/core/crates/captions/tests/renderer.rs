use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use puripuly_base::{
    Channel, Clock, Origin, Piece, Seen, Target as Language, TargetState, Text, Time, Turn, TurnId,
    TurnPhase, Voice,
};
use puripuly_captions::{
    CaptionsHandle, Cause, Command, Guide, GuideRequest, Guides, Lifecycle, Position, Programs,
    Renderers, Report, Settings, Setup, Target, start,
};
use puripuly_messages::renderer::{Bounds, FromRenderer, InteractionMode, Surface, ToRenderer};
use puripuly_messages::to_line;
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedReceiver;

fn main() {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    match arguments.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["run-desktop-overlay"] => return renderer(None),
        ["stand-in", script] => return renderer(Some(script.to_owned())),
        _ => {}
    }
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        talks_to_a_renderer().await;
        replaces_a_renderer_that("hangs").await;
        replaces_a_renderer_that("breaks").await;
        ends_a_renderer_that_does_not_leave().await;
        says_what_is_missing().await;
        a_typed_line_gives_the_recorded_scenes().await;
        a_heard_piece_is_seen_once_it_is_drawn().await;
    });
    println!("7 renderer checks passed");
}

fn renderer(script: Option<String>) {
    let mut lines = std::io::stdin().lock().lines();
    let first = lines.next().unwrap().unwrap();
    let Ok(ToRenderer::Start(start)) = serde_json::from_str(&first) else {
        panic!("no start line")
    };
    let script = match start.surface {
        Surface::Desktop { locale, .. } => script.unwrap_or(locale),
        Surface::Steamvr { .. } => script.expect("only a stand-in takes the place of the headset"),
    };
    let (behavior, journal) = script.split_once('|').unwrap();
    let again = Path::new(journal).exists();
    let mut journal = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(journal)
        .unwrap();
    writeln!(journal, "{first}").unwrap();
    println!("The Dart VM service is listening on http://127.0.0.1:1/");
    eprintln!("a line for the log");
    let say = |message: FromRenderer| println!("{}", to_line(&message));
    let mut ready = false;
    for line in lines.map_while(Result::ok) {
        writeln!(journal, "{line}").unwrap();
        match serde_json::from_str(&line).unwrap() {
            ToRenderer::Scene(scene) => {
                if behavior == "breaks" && !again && !scene.blocks.is_empty() {
                    std::process::exit(1);
                }
                if !ready {
                    ready = true;
                    say(FromRenderer::Ready);
                    say(FromRenderer::Moved(Bounds {
                        x: 10.0,
                        y: 20.0,
                        width: 1344.0,
                        height: 336.0,
                    }));
                }
                if behavior != "hangs" || again {
                    say(FromRenderer::Applied {
                        scene: scene.number,
                    });
                }
            }
            ToRenderer::Interaction(interaction) => say(FromRenderer::Interaction(interaction)),
            _ => {}
        }
    }
    if behavior == "stays" {
        std::thread::sleep(Duration::from_secs(60));
    }
}

struct NoGuides;

impl Guides for NoGuides {
    fn guide(&self, _: &GuideRequest) -> Guide {
        Guide::None
    }
}

fn captions(
    behavior: &str,
    journal: &Path,
    window: PathBuf,
) -> (CaptionsHandle, UnboundedReceiver<Report>) {
    let settings = Settings {
        target: Target::Desktop,
        locale: format!("{behavior}|{}", journal.display()).into(),
        ..Settings::default()
    };
    let mut setup = Setup::new(settings, Arc::new(NoGuides), Clock::default());
    setup.renderers = Renderers::Programs(Programs {
        directory: PathBuf::new(),
        checkout: None,
        window: Some(window),
    });
    start(setup)
}

fn this_program() -> PathBuf {
    std::env::current_exe().unwrap()
}

fn line() -> Arc<Turn> {
    Arc::new(Turn {
        id: TurnId(1),
        place: TurnId(1),
        after: None,
        channel: Channel::Own,
        origin: Origin::Typed,
        heard: Arc::default(),
        source: Text {
            text: "안녕하세요".into(),
            language: "ko".into(),
        },
        targets: vec![Language {
            language: "en".into(),
            state: TargetState::Ready("Hello".into()),
        }],
        phase: TurnPhase::Complete,
        started: Time::ZERO,
    })
}

fn told(journal: &Path) -> Vec<ToRenderer> {
    let journal = std::fs::read_to_string(journal).unwrap();
    journal
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn texts(message: &ToRenderer) -> Option<Vec<String>> {
    match message {
        ToRenderer::Scene(scene) => Some(
            scene
                .blocks
                .iter()
                .map(|block| block.primary_text.to_string())
                .collect(),
        ),
        _ => None,
    }
}

async fn talks_to_a_renderer() {
    let directory = tempfile::tempdir().unwrap();
    let journal = directory.path().join("journal");
    let (captions, mut reports) = captions("fine", &journal, this_program());
    assert!(captions.command(Command::Lock(true)).await.is_err());
    captions.command(Command::Set(true)).await.unwrap();
    let status = captions.settled().await;
    assert_eq!(
        (status.lifecycle, status.effective),
        (Lifecycle::Connected, Some(Target::Desktop))
    );
    assert_eq!(
        reports.recv().await,
        Some(Report::WindowMoved(Some(Position { x: 10.0, y: 20.0 })))
    );
    captions.turn(line());
    assert!(captions.command(Command::Lock(true)).await.unwrap().locked);
    let mut locked = captions.watch();
    locked.wait_for(|status| status.locked).await.unwrap();
    let leaving = Instant::now();
    captions.close().await;
    assert!(leaving.elapsed() < Duration::from_secs(3));

    let told = told(&journal);
    assert!(matches!(told[0], ToRenderer::Start(_)));
    assert_eq!(texts(&told[1]), Some(vec![]));
    assert_eq!(
        told.iter().filter_map(texts).next_back(),
        Some(vec!["안녕하세요".to_owned()])
    );
    let locks = told.iter().filter(
        |message| matches!(message, ToRenderer::Interaction(asked) if asked.mode == InteractionMode::PassThrough),
    );
    assert_eq!(locks.count(), 1);
}

async fn replaces_a_renderer_that(behavior: &str) {
    let directory = tempfile::tempdir().unwrap();
    let journal = directory.path().join("journal");
    let (captions, _reports) = captions(behavior, &journal, this_program());
    captions.command(Command::Set(true)).await.unwrap();
    captions.settled().await;
    captions.turn(line());
    let mut status = captions.watch();
    let restarting = status
        .wait_for(|status| status.restarting)
        .await
        .unwrap()
        .clone();
    assert_eq!(restarting.lifecycle, Lifecycle::Starting);
    let status = captions.settled().await;
    assert_eq!(
        (status.lifecycle, status.cause),
        (Lifecycle::Connected, None)
    );
    captions.close().await;

    let told = told(&journal);
    let second = told
        .iter()
        .rposition(|message| matches!(message, ToRenderer::Start(_)))
        .unwrap();
    assert!(second > 0);
    assert_eq!(
        texts(&told[second + 1]),
        Some(vec!["안녕하세요".to_owned()])
    );
}

async fn ends_a_renderer_that_does_not_leave() {
    let directory = tempfile::tempdir().unwrap();
    let (captions, _reports) = captions("stays", &directory.path().join("journal"), this_program());
    captions.command(Command::Set(true)).await.unwrap();
    captions.settled().await;
    let leaving = Instant::now();
    let again = async {
        tokio::time::sleep(Duration::from_millis(100)).await;
        let refused = captions.command(Command::Set(true)).await;
        captions.close().await;
        refused
    };
    let ((), refused) = tokio::join!(captions.close(), again);
    assert!(refused.is_err());
    let took = leaving.elapsed();
    assert!(
        took >= Duration::from_secs(3) && took < Duration::from_secs(6),
        "{took:?}"
    );
}

async fn says_what_is_missing() {
    let directory = tempfile::tempdir().unwrap();
    let missing = directory.path().join("missing.exe");
    let (captions, _reports) = captions("fine", &directory.path().join("journal"), missing.clone());
    captions.command(Command::Set(true)).await.unwrap();
    let status = captions.settled().await;
    assert_eq!(
        (status.lifecycle, status.cause),
        (Lifecycle::Failed, Some(Cause::MissingExecutable))
    );
    assert_eq!(
        status.failure.unwrap().fields["detail"],
        missing.display().to_string()
    );
    captions.close().await;
}

fn recorded(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/recordings")
        .join(name);
    let recording: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    recording["expected"]["scenes"].clone()
}

fn shown(line: &str) -> Value {
    let scene: Value = serde_json::from_str(line).unwrap();
    let blocks = scene["blocks"].as_array().unwrap().iter().map(|block| {
        let mut lines =
            vec![json!({"text": block["primary_text"], "language": block["primary_language"]})];
        if block["secondary_enabled"] == true && block["secondary_text"] != "" {
            lines.push(
                json!({"text": block["secondary_text"], "language": block["secondary_language"]}),
            );
        }
        json!({"channel": block["channel"], "variant": block["block_variant"], "lines": lines})
    });
    blocks.collect()
}

async fn gives(turns: Vec<Turn>, name: &str) {
    let expected = recorded(name);
    let directory = tempfile::tempdir().unwrap();
    let journal = directory.path().join("journal");
    let mut setup = Setup::new(Settings::default(), Arc::new(NoGuides), Clock::default());
    setup.renderers = Renderers::StandIn(vec![
        this_program().display().to_string(),
        "stand-in".to_owned(),
        format!("fine|{}", journal.display()),
    ]);
    let (captions, _reports) = start(setup);
    captions.command(Command::Set(true)).await.unwrap();
    assert_eq!(captions.settled().await.effective, Some(Target::SteamVr));
    let drawn = || {
        let journal = std::fs::read_to_string(&journal).unwrap();
        let mut scenes: Vec<_> = journal.lines().skip(1).map(shown).collect();
        scenes.dedup();
        scenes
    };
    let reach = async |count: usize| {
        let enough = async {
            while drawn().len() < count {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        let _ = tokio::time::timeout(Duration::from_secs(5), enough).await;
    };
    for turn in turns {
        captions.turn(Arc::new(turn));
        reach(2).await;
    }
    reach(expected.as_array().unwrap().len()).await;
    captions.close().await;
    assert_eq!(Value::from(drawn()), expected);
}

fn typed(phase: TurnPhase, targets: &[(&str, TargetState)]) -> Turn {
    Turn {
        id: TurnId(1),
        place: TurnId(1),
        after: None,
        channel: Channel::Own,
        origin: Origin::Typed,
        heard: Arc::default(),
        source: Text {
            text: "안녕하세요, 오늘 뭐 해요?".into(),
            language: "ko".into(),
        },
        targets: targets
            .iter()
            .map(|(language, state)| Language {
                language: (*language).into(),
                state: state.clone(),
            })
            .collect(),
        phase,
        started: Time::ZERO,
    }
}

fn ready(text: &str) -> TargetState {
    TargetState::Ready(text.into())
}

async fn a_typed_line_gives_the_recorded_scenes() {
    let english = ready("Hi, what are you up to today?");
    let one = vec![
        typed(TurnPhase::Closed, &[("en", TargetState::Pending)]),
        typed(TurnPhase::Complete, &[("en", english.clone())]),
    ];
    gives(one, "typed-line.json").await;

    let japanese = ready("こんにちは、今日は何してるの？");
    let two = vec![
        typed(
            TurnPhase::Closed,
            &[("en", TargetState::Pending), ("ja", TargetState::Pending)],
        ),
        typed(
            TurnPhase::Closed,
            &[("en", TargetState::Pending), ("ja", japanese.clone())],
        ),
        typed(TurnPhase::Complete, &[("en", english), ("ja", japanese)]),
    ];
    gives(two, "typed-line-two-languages.json").await;

    let untranslated = vec![typed(
        TurnPhase::Complete,
        &[("en", TargetState::SourceOnly)],
    )];
    gives(untranslated, "typed-line-untranslated.json").await;
}

async fn a_heard_piece_is_seen_once_it_is_drawn() {
    let directory = tempfile::tempdir().unwrap();
    let journal = directory.path().join("journal");
    let (captions, mut reports) = captions("fine", &journal, this_program());
    captions.command(Command::Set(true)).await.unwrap();
    captions.settled().await;
    let translation: Arc<str> = "안녕하세요".into();
    captions.piece(Arc::new(Piece {
        id: TurnId(1),
        place: TurnId(1),
        source: Text {
            text: "Hello".into(),
            language: "en".into(),
        },
        heard: Arc::default(),
        target: "ko".into(),
        translation: Some(translation.clone()),
        preview: false,
        as_original: false,
        absorbs: Vec::new(),
        needs: Vec::new(),
        voice: Voice::Undivided,
    }));
    let mut seen = async || loop {
        if let Report::Seen(piece, seen) = reports.recv().await.unwrap() {
            return (piece, seen);
        }
    };
    assert_eq!(seen().await, (TurnId(1), Seen::Whole(translation.clone())));
    let drawn = told(&journal).iter().filter_map(texts).next_back();
    assert_eq!(drawn, Some(vec![translation.to_string()]));
    captions.command(Command::Set(false)).await.unwrap();
    assert_eq!(seen().await, (TurnId(1), Seen::Over));
    captions.close().await;
}
