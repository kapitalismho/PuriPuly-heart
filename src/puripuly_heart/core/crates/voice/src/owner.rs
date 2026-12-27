use std::io::ErrorKind;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use puripuly_audio::Sounds;
use puripuly_audio::microphone::{Hold, Purpose};
use puripuly_base::speech::{Arrival, Piece, SoundSource};
use puripuly_base::{Clock, Time, paths};
use puripuly_child::{Child, End, Manner, News};
use puripuly_listening::Tools;
use puripuly_secrets::SecretStore;
use puripuly_settings::Settings;
use serde_json::{Value, json};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, watch};
use tokio::task::{AbortHandle, spawn_blocking};
use tokio::time::sleep_until;
use uuid::Uuid;
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

use crate::decide::{Addresses, Decider, TrialKeys};
use crate::journal::{Entry, Journal, Trial};
use crate::machine::{CLEANUP_FAILED, Effect, Event, Machine, Microphone};
use crate::plan::{Decision, Plan, Reason, Receipt, Said, Turn, Verdict};
use crate::program::Program;
use crate::recognize::recognize;
use crate::status::{Happened, Status};
use crate::wire::{self, Frame, Kind};
use crate::{local, log_lines, questions};

const LISTENS_FOR: Duration = Duration::from_millis(100);
const CHILD: Manner = Manner {
    name: "voice input",
    below_normal: false,
    log: log::Level::Info,
};

pub type Record = Box<dyn Fn(Option<&str>, &str) + Send + Sync>;

pub struct Setup {
    pub settings: watch::Receiver<Arc<Settings>>,
    pub tools: Tools,
    pub secrets: SecretStore,
    pub trial_keys: Arc<dyn TrialKeys>,
    pub record: Record,
    pub program: Program,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Report {
    Happened(Happened),
    Began(Turn),
    Run(Plan),
    Stop { turn: Turn, reason: &'static str },
}

enum Request {
    Apply(oneshot::Sender<Status>),
    Reserve(bool, oneshot::Sender<()>),
    CarriedOut(Turn, Receipt),
    Interpret(String, oneshot::Sender<Decision>),
    Close(oneshot::Sender<()>),
}

enum Told {
    Microphone(Turn, Microphone),
    Sound(Turn, Piece),
    Recognized(Turn, Result<Said, Reason>),
    Tried(Turn, Trial),
    Decided(Turn, Decision),
    Interpreted(u64, Decision),
}

#[derive(Clone)]
pub struct VoiceHandle {
    requests: UnboundedSender<Request>,
    status: watch::Receiver<Status>,
}

pub fn start(setup: Setup) -> (VoiceHandle, UnboundedReceiver<Report>) {
    let (requests, inbox) = mpsc::unbounded_channel();
    let (reports, outbox) = mpsc::unbounded_channel();
    let (tell, told) = mpsc::unbounded_channel();
    let machine = Machine::new(Uuid::new_v4());
    let (status, watched) = watch::channel(machine.status());
    let clock = setup.tools.clock;
    let decider = Decider {
        settings: setup.settings.clone(),
        secrets: setup.secrets.clone(),
        trial_keys: setup.trial_keys,
        http: setup.tools.http.clone(),
        addresses: Addresses::default(),
    };
    let owner = Owner {
        machine,
        clock,
        counter_ahead_ms: counter_ms() - i64::try_from(clock.now().0).unwrap_or(0),
        settings: setup.settings,
        tools: setup.tools,
        secrets: setup.secrets,
        decider: Arc::new(decider),
        record: setup.record,
        journal: Journal::default(),
        sounds: None,
        program: setup.program,
        child: None,
        hold: None,
        listening: None,
        sound: None,
        recording: None,
        recognizing: None,
        deciding: None,
        asked: None,
        questions_asked: 0,
        waiting: Vec::new(),
        prepared: false,
        tell,
        reports,
        status,
    };
    tokio::spawn(owner.run(inbox, told));
    let handle = VoiceHandle {
        requests,
        status: watched,
    };
    (handle, outbox)
}

impl VoiceHandle {
    pub async fn apply(&self) -> Status {
        let (answer, applied) = oneshot::channel();
        self.ask(Request::Apply(answer));
        applied
            .await
            .unwrap_or_else(|_| self.status.borrow().clone())
    }

    pub fn reserve_microphone(&self, reserved: bool) -> impl Future<Output = ()> + Send + use<> {
        let (answer, done) = oneshot::channel();
        self.ask(Request::Reserve(reserved, answer));
        async {
            let _ = done.await;
        }
    }

    pub fn carried_out(&self, turn: Turn, receipt: Receipt) {
        self.ask(Request::CarriedOut(turn, receipt));
    }

    pub async fn interpret(&self, transcript: String) -> Decision {
        let (answer, decided) = oneshot::channel();
        self.ask(Request::Interpret(transcript, answer));
        decided
            .await
            .unwrap_or_else(|_| undecided(Verdict::Unavailable("host_stopping".into())))
    }

    pub fn watch(&self) -> watch::Receiver<Status> {
        self.status.clone()
    }

    pub async fn close(&self) {
        let (answer, closed) = oneshot::channel();
        self.ask(Request::Close(answer));
        let _ = closed.await;
    }

    fn ask(&self, request: Request) {
        let _ = self.requests.send(request);
    }
}

fn undecided(verdict: Verdict) -> Decision {
    Decision {
        verdict,
        route: None,
    }
}

fn counter_ms() -> i64 {
    let (mut count, mut frequency) = (0, 0);
    let read = unsafe {
        QueryPerformanceCounter(&mut count).and(QueryPerformanceFrequency(&mut frequency))
    };
    match read {
        Ok(()) if frequency > 0 => {
            i64::try_from(i128::from(count) * 1_000 / i128::from(frequency)).unwrap_or(0)
        }
        _ => 0,
    }
}

struct Listening {
    turn: Turn,
    over: Arc<AtomicBool>,
    opening: AbortHandle,
}

impl Drop for Listening {
    fn drop(&mut self) {
        self.over.store(true, Ordering::Relaxed);
        self.opening.abort();
    }
}

struct Asked {
    number: u64,
    answer: oneshot::Sender<Decision>,
    work: AbortHandle,
}

struct Owner {
    machine: Machine,
    clock: Clock,
    counter_ahead_ms: i64,
    settings: watch::Receiver<Arc<Settings>>,
    tools: Tools,
    secrets: SecretStore,
    decider: Arc<Decider>,
    record: Record,
    journal: Journal,
    sounds: Option<Sounds>,
    program: Program,
    child: Option<(Uuid, Child<&'static str>)>,
    hold: Option<Hold>,
    listening: Option<Listening>,
    sound: Option<(Turn, UnboundedSender<Piece>)>,
    recording: Option<(Turn, UnboundedReceiver<Piece>)>,
    recognizing: Option<(Turn, AbortHandle)>,
    deciding: Option<AbortHandle>,
    asked: Option<Asked>,
    questions_asked: u64,
    waiting: Vec<oneshot::Sender<Status>>,
    prepared: bool,
    tell: UnboundedSender<Told>,
    reports: UnboundedSender<Report>,
    status: watch::Sender<Status>,
}

async fn next_news(child: &mut Option<(Uuid, Child<&'static str>)>) -> News<&'static str> {
    match child {
        Some((_, child)) => child.next().await,
        None => std::future::pending().await,
    }
}

impl Owner {
    async fn run(
        mut self,
        mut inbox: UnboundedReceiver<Request>,
        mut told: UnboundedReceiver<Told>,
    ) {
        let mut closing = Vec::new();
        let mut open = true;
        let mut configured = true;
        self.configure();
        while !self.machine.is_closed() {
            let wake = self.machine.next_wake().map(|at| self.clock.instant(at));
            let alarm = async {
                match wake {
                    Some(wake) => sleep_until(wake.into()).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                biased;
                request = inbox.recv(), if open => match request {
                    Some(Request::Close(answer)) => {
                        closing.push(answer);
                        self.close();
                    }
                    Some(request) => self.requested(request),
                    None => {
                        open = false;
                        self.close();
                    }
                },
                changed = self.settings.changed(), if configured => match changed {
                    Ok(()) => self.configure(),
                    Err(_) => configured = false,
                },
                news = next_news(&mut self.child) => self.program_news(news),
                Some(told) = told.recv() => self.told(told),
                () = alarm => self.handle(Event::Tick),
            }
        }
        for answer in closing {
            let _ = answer.send(());
        }
    }

    fn configure(&mut self) {
        let settings = self.settings.borrow_and_update().clone();
        let voice = &settings.intent.voice_input;
        self.handle(Event::Wanted(voice.enabled.then_some(voice.hand)));
    }

    fn close(&mut self) {
        self.answer_asked(Verdict::Unavailable("host_stopping".into()));
        self.handle(Event::Close);
    }

    fn requested(&mut self, request: Request) {
        match request {
            Request::Apply(answer) => {
                self.configure();
                self.waiting.push(answer);
                self.handle(Event::StartAgain);
            }
            Request::Reserve(reserved, answer) => {
                self.handle(Event::MicrophoneReserved(reserved));
                let _ = answer.send(());
            }
            Request::CarriedOut(turn, receipt) => {
                let entry = self.journal.carried_out(self.clock.now(), turn, &receipt);
                self.write_down(Some(entry));
                self.handle(Event::CarriedOut(turn, receipt));
            }
            Request::Interpret(transcript, answer) => self.interpret(transcript, answer),
            Request::Close(_) => {}
        }
    }

    fn interpret(&mut self, transcript: String, answer: oneshot::Sender<Decision>) {
        if self.machine.is_busy() {
            let _ = answer.send(undecided(Verdict::Unavailable(
                "native_command_busy".into(),
            )));
            return;
        }
        self.answer_asked(Verdict::Cancelled("superseded".into()));
        self.questions_asked += 1;
        let number = self.questions_asked;
        let (decider, tell) = (self.decider.clone(), self.tell.clone());
        let work = async move {
            let decision = decider.decide(transcript.into(), &|_| {}).await;
            let _ = tell.send(Told::Interpreted(number, decision));
        };
        let work = tokio::spawn(work).abort_handle();
        self.asked = Some(Asked {
            number,
            answer,
            work,
        });
    }

    fn answer_asked(&mut self, verdict: Verdict) {
        if let Some(asked) = self.asked.take() {
            asked.work.abort();
            let _ = asked.answer.send(undecided(verdict));
        }
    }

    fn decide(&self, turn: Turn, transcript: Arc<str>) -> AbortHandle {
        let (decider, tell) = (self.decider.clone(), self.tell.clone());
        let work = async move {
            let tried = |trial| {
                let _ = tell.send(Told::Tried(turn, trial));
            };
            let decision = decider.decide(transcript, &tried).await;
            let _ = tell.send(Told::Decided(turn, decision));
        };
        tokio::spawn(work).abort_handle()
    }

    fn program_news(&mut self, news: News<&'static str>) {
        match news {
            News::Said(line) => {
                if let Some((session, _)) = &self.child {
                    let frame = wire::read(&line, *session);
                    let frame = frame.map(|frame| self.in_our_time(frame));
                    self.handle(Event::Input(frame));
                }
            }
            News::Ended(end) => {
                self.child = None;
                self.handle(Event::ProgramEnded(match end {
                    End::NotFound(reason) => reason,
                    End::NotStarted(_, error) if error.kind() == ErrorKind::NotFound => {
                        "executable_missing"
                    }
                    End::NotStarted(..) => "spawn_failed",
                    End::Exited(_) => "child_exited",
                    End::Unconfirmed => CLEANUP_FAILED,
                }));
            }
        }
    }

    fn in_our_time(&self, mut frame: Frame) -> Frame {
        if let Kind::Started { clock_ms } = &mut frame.kind {
            *clock_ms = clock_ms.saturating_sub(self.counter_ahead_ms);
        }
        frame
    }

    fn told(&mut self, told: Told) {
        match told {
            Told::Microphone(turn, news) => self.handle(Event::Microphone(turn, news)),
            Told::Sound(turn, piece) => {
                if self.machine.takes_sound(turn) {
                    self.journal.sound(turn, &piece.samples);
                    let samples = piece.samples.len();
                    self.handle(Event::Microphone(turn, Microphone::Sound(samples)));
                    if let Some((_, sound)) = self.sound.as_ref().filter(|(of, _)| *of == turn) {
                        let _ = sound.send(piece);
                    }
                }
            }
            Told::Recognized(turn, result) => self.handle(Event::Recognized(turn, result)),
            Told::Tried(turn, trial) => self.journal.tried(turn, trial),
            Told::Decided(turn, decision) => self.handle(Event::Decided(turn, decision)),
            Told::Interpreted(number, decision) => {
                if let Some(asked) = self.asked.take_if(|asked| asked.number == number) {
                    let _ = asked.answer.send(decision);
                }
            }
        }
    }

    fn handle(&mut self, event: Event) {
        let now = self.clock.now();
        for effect in self.machine.on_event(now, event) {
            self.carry_out(now, effect);
        }
        let status = self.machine.status();
        if status.available && !std::mem::replace(&mut self.prepared, true) {
            local::with_rules(|| {
                local::prepare();
                questions::prepare();
            });
        }
        if self.machine.settled() {
            for answer in self.waiting.drain(..) {
                let _ = answer.send(status.clone());
            }
        }
        self.status.send_if_modified(|known| {
            let changed = *known != status;
            if changed {
                *known = status;
            }
            changed
        });
    }

    fn carry_out(&mut self, now: Time, effect: Effect) {
        match effect {
            Effect::Launch(session, hand) => {
                let program = self.program.clone();
                let child = Child::start(CHILD, move || program.launch(session, hand));
                self.child = Some((session, child));
            }
            Effect::CloseProgram => {
                if let Some((_, child)) = &mut self.child {
                    child.close();
                }
            }
            Effect::KillProgram => {
                if let Some((_, child)) = &mut self.child {
                    child.kill();
                }
            }
            Effect::Sound(cue) => self.play(cue.as_str()),
            Effect::Pulse(cue) => {
                if self.settings.borrow().intent.voice_input.haptics {
                    self.tell_program(&json!({"type": "haptic", "cue": cue.pulse()}));
                }
            }
            Effect::Write(text) => {
                let settings = self.settings.borrow().clone();
                let locale = &settings.intent.ui.locale;
                let lines = text.map_or_else(Vec::new, |text| text.lines(locale));
                self.tell_program(&json!({"type": "notice", "lines": lines, "locale": locale}));
            }
            Effect::TakeMicrophone => {
                self.hold
                    .get_or_insert_with(|| self.tools.microphone.hold());
            }
            Effect::GiveBackMicrophone => self.hold = None,
            Effect::Record(turn) => self.record(turn),
            Effect::Recognize(turn) => {
                if let Some((_, recording)) = self.recording.take_if(|(of, _)| *of == turn) {
                    let settings = self.settings.borrow().clone();
                    self.journal
                        .recognizer(turn, settings.intent.stt.provider.as_str());
                    let recognizing = recognize(
                        self.tools.clone(),
                        settings,
                        self.secrets.clone(),
                        recording,
                    );
                    let tell = self.tell.clone();
                    let work = async move {
                        let _ = tell.send(Told::Recognized(turn, recognizing.await));
                    };
                    self.recognizing = Some((turn, tokio::spawn(work).abort_handle()));
                }
            }
            Effect::SoundComplete(turn) => {
                self.sound.take_if(|(of, _)| *of == turn);
                self.listening.take_if(|listening| listening.turn == turn);
            }
            Effect::Forget(turn) => {
                self.sound.take_if(|(of, _)| *of == turn);
                self.listening.take_if(|listening| listening.turn == turn);
                self.recording.take_if(|(of, _)| *of == turn);
                if let Some((_, work)) = self.recognizing.take_if(|(of, _)| *of == turn) {
                    work.abort();
                }
            }
            Effect::Decide(turn, said) => {
                self.journal.heard(turn, &said);
                self.deciding = Some(self.decide(turn, said.0));
            }
            Effect::StopDeciding => {
                if let Some(work) = self.deciding.take() {
                    work.abort();
                }
            }
            Effect::Began(turn) => {
                self.answer_asked(Verdict::Cancelled("superseded".into()));
                self.report(Report::Began(turn));
            }
            Effect::Happened(happened) => {
                let entry = match &happened {
                    Happened::Command(last) => self.journal.command(now, last),
                    Happened::Decision(last) => self.journal.decision(now, last),
                };
                self.write_down(entry);
                self.report(Report::Happened(happened));
            }
            Effect::Run(plan) => {
                self.journal.runs(plan.turn, &plan.wanted.omissions);
                self.report(Report::Run(plan));
            }
            Effect::Stop(turn, reason) => self.report(Report::Stop { turn, reason }),
            Effect::Note(note) => log_lines::write(&note),
        }
    }

    fn play(&mut self, name: &'static str) {
        let settings = self.settings.borrow();
        let voice = &settings.intent.voice_input;
        if !voice.sound_muted && voice.sound_volume > 0 {
            let start = || Sounds::start(paths::shared_data().join("voice_input").join("sounds"));
            let sounds = self.sounds.get_or_insert_with(start);
            sounds.play(name, voice.sound_volume);
        }
    }

    fn tell_program(&self, message: &Value) {
        if let Some((_, child)) = &self.child {
            child.tell(message.to_string());
        }
    }

    fn write_down(&self, entry: Option<Entry>) {
        if let Some(Entry { heard, facts }) = entry {
            (self.record)(heard.as_ref().map(|said| &*said.0), &facts);
        }
    }

    fn report(&self, report: Report) {
        let _ = self.reports.send(report);
    }

    fn record(&mut self, turn: Turn) {
        let (sound, recording) = mpsc::unbounded_channel();
        self.sound = Some((turn, sound));
        self.recording = Some((turn, recording));
        let over = Arc::new(AtomicBool::new(false));
        let (microphone, tell) = (self.tools.microphone.clone(), self.tell.clone());
        let ended = over.clone();
        let opening = async move {
            match microphone.open(Purpose::Command).await {
                Ok(listener) => {
                    let _ = tell.send(Told::Microphone(turn, Microphone::Open));
                    spawn_blocking(move || hear(listener, turn, &ended, &tell));
                }
                Err(failure) => {
                    log::warn!("voice command microphone: {failure}");
                    let _ = tell.send(Told::Microphone(turn, Microphone::Failed));
                }
            }
        };
        self.listening = Some(Listening {
            turn,
            over,
            opening: tokio::spawn(opening).abort_handle(),
        });
    }
}

fn hear(mut source: impl SoundSource, turn: Turn, over: &AtomicBool, tell: &UnboundedSender<Told>) {
    while !over.load(Ordering::Relaxed) {
        let told = match source.next(LISTENS_FOR) {
            Arrival::Sound(piece) => Told::Sound(turn, piece),
            Arrival::Interrupted(_) => Told::Microphone(turn, Microphone::Interrupted),
            Arrival::Nothing => continue,
            Arrival::Ended(_) => {
                let _ = tell.send(Told::Microphone(turn, Microphone::Failed));
                return;
            }
        };
        if tell.send(told).is_err() {
            return;
        }
    }
}
