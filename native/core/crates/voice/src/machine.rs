use puripuly_base::Time;
use puripuly_base::speech::RATE;
use puripuly_messages::{VoiceOutcome, VoicePhase};
use puripuly_settings::Hand;
use uuid::Uuid;

pub use crate::feedback::{Cue, Notice};
pub use crate::gesture::{GRACE_MS, HOLD_MS, Session, Stage};

use crate::feedback::{self, Feedback, PENDING_MS};
use crate::gesture::Gesture;
use crate::plan::{Decision, Plan, Reason, Receipt, Said, Turn, Verdict};
use crate::status::{Happened, LastCommand, LastDecision, LastGesture, Shown, Status};
use crate::wire::{Frame, Kind};

pub const CLEANUP_FAILED: &str = "cleanup_failed";
pub const START_MS: u64 = 5_000;
pub const STOP_MS: u64 = 1_000;
pub const RECOGNIZED_MS: u64 = 90_000;
pub const RUN_MS: u64 = 60_000;
pub const PENDING_AFTER_MS: u64 = 1_000;
pub const LISTENING_MS: u64 = 20_000;
pub const LONGEST_SAMPLES: usize = RATE * 6;

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Wanted(Option<Hand>),
    StartAgain,
    LineVisible(bool),
    MicrophoneReserved(bool),
    Input(Result<Frame, &'static str>),
    ProgramEnded(&'static str),
    Microphone(Turn, Microphone),
    Recognized(Turn, Result<Said, Reason>),
    Decided(Turn, Decision),
    CarriedOut(Turn, Receipt),
    Tick,
    Close,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Microphone {
    Open,
    Sound(usize),
    Interrupted,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    Launch(Uuid, Hand),
    CloseProgram,
    KillProgram,
    Cue(Cue),
    TakeMicrophone,
    GiveBackMicrophone,
    Record(Turn),
    Recognize(Turn),
    SoundComplete(Turn),
    Forget(Turn),
    Decide(Turn, Said),
    StopDeciding,
    Show(Notice),
    ClearNotice,
    Began(Turn),
    Happened(Happened),
    Run(Plan),
    Stop(Turn, &'static str),
    Note(Note),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Note {
    ProgramStarted,
    ProgramFailed(Reason),
    Lost(Reason),
    Ended(Turn, &'static str, Reason),
    Decided(Turn, LastDecision),
    CarriedOut(Turn, &'static str, Option<Reason>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Program {
    Gone,
    Starting { until: Time },
    Running,
    Closing { until: Time },
    Killed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Borrowed {
    No,
    UntilRearmed,
    Until(Time),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Command {
    turn: Turn,
    samples: usize,
    result_until: Option<Time>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Stop {
    No,
    Asked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Authority {
    None,
    Speaking(Turn),
    Deciding(Turn),
    Running(Turn, Time, Stop),
}

impl Authority {
    fn turn(self) -> Option<Turn> {
        match self {
            Self::None => None,
            Self::Speaking(turn) | Self::Deciding(turn) | Self::Running(turn, ..) => Some(turn),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Machine {
    ids: Uuid,
    wanted: Option<Hand>,
    hand: Hand,
    generation: u64,
    program: Program,
    session: Option<Session>,
    reserved: bool,
    line: bool,
    borrowed: Borrowed,
    command: Option<Command>,
    authority: Authority,
    heard: Option<(Turn, Said)>,
    newest: Option<Turn>,
    pending: Option<Time>,
    notice: bool,
    phase: VoicePhase,
    listening_until: Option<Time>,
    result: Option<Shown>,
    last_command: Option<LastCommand>,
    last_decision: Option<LastDecision>,
    last_terminal: Option<LastGesture>,
    last_loss: Option<LastGesture>,
    closed: bool,
    effects: Vec<Effect>,
}

impl Machine {
    pub fn new(ids: Uuid) -> Self {
        Self {
            ids,
            wanted: None,
            hand: Hand::Left,
            generation: 0,
            program: Program::Gone,
            session: None,
            reserved: false,
            line: false,
            borrowed: Borrowed::No,
            command: None,
            authority: Authority::None,
            heard: None,
            newest: None,
            pending: None,
            notice: false,
            phase: VoicePhase::Idle,
            listening_until: None,
            result: None,
            last_command: None,
            last_decision: None,
            last_terminal: None,
            last_loss: None,
            closed: false,
            effects: Vec::new(),
        }
    }

    pub fn on_event(&mut self, now: Time, event: Event) -> Vec<Effect> {
        self.overdue(now);
        match event {
            Event::Wanted(_) | Event::StartAgain if self.closed => {}
            Event::Wanted(wanted) => {
                if wanted != self.wanted {
                    self.want(now, wanted);
                    self.give_back();
                }
            }
            Event::StartAgain => {
                if self.session.as_ref().is_some_and(Session::failed) {
                    self.want(now, self.wanted);
                }
            }
            Event::LineVisible(visible) => self.line = visible,
            Event::MicrophoneReserved(reserved) => {
                self.reserved = reserved;
                let recording = self.command.map(|command| command.result_until.is_none());
                if reserved && recording == Some(true) {
                    self.end_command("failed", "microphone_failed".into());
                }
            }
            Event::Input(frame) => self.input(now, frame),
            Event::ProgramEnded(reason) => {
                let current = matches!(self.program, Program::Starting { .. } | Program::Running);
                self.program = Program::Gone;
                if current || reason == CLEANUP_FAILED {
                    self.fail_session(now, reason);
                }
            }
            Event::Microphone(turn, news) => self.microphone(now, turn, news),
            Event::Recognized(turn, result) => self.recognized(turn, result),
            Event::Decided(turn, decision) => self.decided(now, turn, decision),
            Event::CarriedOut(turn, receipt) => self.carried_out(turn, &receipt),
            Event::Tick => {}
            Event::Close => {
                self.closed = true;
                self.revoke("host_stopping");
                self.want(now, None);
                self.give_back();
            }
        }
        self.launch(now);
        std::mem::take(&mut self.effects)
    }

    pub fn next_wake(&self) -> Option<Time> {
        let program = match self.program {
            Program::Starting { until } | Program::Closing { until } => Some(until),
            _ => None,
        };
        let running = match self.authority {
            Authority::Running(_, until, Stop::No) => Some(until),
            _ => None,
        };
        let borrowed = match self.borrowed {
            Borrowed::Until(until) => Some(until),
            Borrowed::No | Borrowed::UntilRearmed => None,
        };
        [
            program,
            running,
            self.session.as_ref().and_then(Session::overdue_at),
            borrowed,
            self.command.and_then(|command| command.result_until),
            self.pending,
            self.listening_until,
        ]
        .into_iter()
        .flatten()
        .min()
    }

    pub fn settled(&self) -> bool {
        let session = self.session.as_ref();
        match self.program {
            Program::Gone => session.is_none_or(Session::failed),
            Program::Running => session.is_some_and(|session| session.running),
            _ => false,
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed && self.program == Program::Gone
    }

    pub fn is_busy(&self) -> bool {
        matches!(
            self.authority,
            Authority::Speaking(_) | Authority::Deciding(_)
        )
    }

    pub fn takes_sound(&self, turn: Turn) -> bool {
        self.command
            .is_some_and(|command| command.turn == turn && command.result_until.is_none())
    }

    pub fn status(&self) -> Status {
        let session = self.session.as_ref();
        let number = |of: fn(&Session) -> u64| session.map_or(0, of);
        Status {
            enabled: session.is_some(),
            hand: self.hand,
            generation: self.generation,
            session: session.map(|session| session.id),
            seq: number(|session| session.seq),
            ms: number(|session| session.ms),
            epoch: number(|session| session.epoch),
            turn: number(|session| session.turn),
            state: session.map_or("disabled", |session| session.stage.as_str()),
            reason: session.and_then(|session| session.reason.clone()),
            running: session.is_some_and(|session| session.running),
            available: session.is_some_and(|session| session.connected),
            capture_available: session.is_some_and(|session| session.microphone_since.is_some()),
            ready: session.is_some_and(|session| session.ready),
            last_command: self.last_command.clone(),
            last_decision: self.last_decision.clone(),
            last_terminal: self.last_terminal.clone(),
            last_loss: self.last_loss.clone(),
            phase: self.phase,
            result: self.result.clone(),
        }
    }

    fn overdue(&mut self, now: Time) {
        let past = |until: Option<Time>| until.is_some_and(|until| until <= now);
        match self.program {
            Program::Starting { until } if until <= now => {
                self.fail_session(now, "startup_timeout");
            }
            Program::Closing { until } if until <= now => {
                self.program = Program::Killed;
                self.effects.push(Effect::KillProgram);
            }
            _ => {}
        }
        if past(self.session.as_ref().and_then(Session::overdue_at)) {
            self.fail_session(now, "turn_timeout");
        }
        if matches!(self.borrowed, Borrowed::Until(until) if until <= now) {
            self.give_back();
        }
        if past(self.command.and_then(|command| command.result_until)) {
            self.end_command("failed", "sealed_timeout".into());
        }
        if let Authority::Running(turn, until, Stop::No) = self.authority
            && until <= now
        {
            self.authority = Authority::Running(turn, until, Stop::Asked);
            self.effects.push(Effect::Stop(turn, "execution_timeout"));
        }
        if past(self.listening_until) {
            self.idle();
        }
        if past(self.pending) {
            self.pending = None;
            if self.line {
                self.show(Notice::new("pending", PENDING_MS));
            }
        }
    }

    fn want(&mut self, now: Time, wanted: Option<Hand>) {
        let reason = if wanted.is_some() {
            "hand_changed"
        } else {
            "disabled"
        };
        self.fail_session(now, reason);
        if self.program != Program::Gone {
            self.close_program(now);
        }
        self.wanted = wanted;
        self.generation += 1;
        self.session = wanted.map(|hand| {
            self.hand = hand;
            let number = u128::from(self.generation);
            let id = Uuid::from_u128(self.ids.as_u128().wrapping_add(number));
            Session::new(id, hand)
        });
        if wanted.is_none() {
            self.result = None;
        }
    }

    fn close_program(&mut self, now: Time) {
        if matches!(self.program, Program::Starting { .. } | Program::Running) {
            self.program = Program::Closing {
                until: now.after(STOP_MS),
            };
            self.effects.push(Effect::CloseProgram);
        }
    }

    fn launch(&mut self, now: Time) {
        let Some(session) = &self.session else {
            return;
        };
        if session.failed() {
            self.close_program(now);
        } else if self.program == Program::Gone {
            self.program = Program::Starting {
                until: now.after(START_MS),
            };
            self.effects.push(Effect::Launch(session.id, session.hand));
        }
    }

    fn fail_session(&mut self, now: Time, reason: &'static str) {
        let Some(session) = self.session.as_mut().filter(|session| !session.failed()) else {
            return;
        };
        if session.connected {
            let mut loss = session.noted("lost", Some(reason.into()), false);
            loss.turn.number = 0;
            self.last_loss = Some(loss);
        }
        session.fail(reason.into());
        self.lose(now, reason);
        self.effects
            .push(Effect::Note(Note::ProgramFailed(reason.into())));
    }

    fn lose(&mut self, now: Time, reason: &'static str) {
        if self.borrowed == Borrowed::UntilRearmed {
            self.borrowed = Borrowed::Until(now.after(HOLD_MS + GRACE_MS));
        }
        self.end_command("cancelled", reason.into());
        self.revoke("input_retired");
    }

    fn input(&mut self, now: Time, frame: Result<Frame, &'static str>) {
        if !matches!(self.program, Program::Starting { .. } | Program::Running) {
            return;
        }
        let Some(session) = self.session.as_mut().filter(|session| !session.failed()) else {
            return;
        };
        let started = matches!(
            frame,
            Ok(Frame {
                kind: Kind::Started { .. },
                ..
            })
        );
        let gesture = match frame.and_then(|frame| session.accept(now, frame)) {
            Ok(gesture) => gesture,
            Err(reason) => return self.fail_session(now, reason),
        };
        if started {
            self.program = Program::Running;
            self.effects.push(Effect::Note(Note::ProgramStarted));
        }
        let Some(gesture) = gesture else {
            return;
        };
        let turn = session.current();
        match gesture {
            Gesture::Rearmed => self.give_back(),
            Gesture::Candidate => self.candidate(turn),
            Gesture::Admitted => self.admitted(now, turn),
            Gesture::Released { complete } => {
                self.last_terminal = Some(session.noted("released", None, complete));
                self.released(now, turn, complete);
            }
            Gesture::Cancelled(reason) => {
                self.last_terminal = Some(session.noted("cancelled", Some(reason.into()), false));
                if self.command.is_some_and(|command| command.turn == turn) {
                    self.end_command("cancelled", reason.into());
                }
            }
            Gesture::Lost(reason) => {
                self.last_loss = Some(session.noted("lost", Some(reason.into()), false));
                self.lose(now, reason);
                self.effects.push(Effect::Note(Note::Lost(reason.into())));
            }
        }
    }

    fn candidate(&mut self, turn: Turn) {
        self.end_command("cancelled", "superseded".into());
        self.borrowed = Borrowed::UntilRearmed;
        self.effects.push(Effect::TakeMicrophone);
        self.command = Some(Command {
            turn,
            samples: 0,
            result_until: None,
        });
        if self.reserved {
            self.end_command("failed", "configuration_unavailable".into());
            return;
        }
        self.effects.push(Effect::Record(turn));
    }

    fn admitted(&mut self, now: Time, turn: Turn) {
        self.revoke("superseded");
        if self.command.is_none() {
            return;
        }
        self.authority = Authority::Speaking(turn);
        self.effects.push(Effect::Began(turn));
        self.effects.push(Effect::Recognize(turn));
        self.now_ready(now, turn);
    }

    fn now_ready(&mut self, now: Time, turn: Turn) {
        if !self.session.as_ref().is_some_and(|session| session.ready) || !self.newest(turn) {
            return;
        }
        self.phase = VoicePhase::Listening;
        self.listening_until = Some(now.after(LISTENING_MS));
        self.note_command("capture_ready", turn, None);
        self.deliver(feedback::listening(self.line));
    }

    fn released(&mut self, now: Time, turn: Turn, complete: bool) {
        let Some(command) = self.command.as_mut().filter(|command| command.turn == turn) else {
            return;
        };
        if !complete {
            self.end_command("failed", "microphone_not_ready".into());
            return;
        }
        command.result_until = Some(now.after(RECOGNIZED_MS));
        self.give_back();
        self.effects.push(Effect::SoundComplete(turn));
        self.note_command("capture_ended", turn, None);
        if self.newest(turn) {
            self.pending = Some(now.after(PENDING_AFTER_MS));
            if self.phase == VoicePhase::Listening {
                self.phase = VoicePhase::Heard;
                self.listening_until = None;
            }
        }
    }

    fn microphone(&mut self, now: Time, turn: Turn, news: Microphone) {
        let Some(command) = self
            .command
            .as_mut()
            .filter(|command| command.turn == turn && command.result_until.is_none())
        else {
            return;
        };
        match news {
            Microphone::Open => {
                if let Some(session) = &mut self.session {
                    let already = session.ready;
                    session.microphone(Some(now));
                    if !already {
                        self.now_ready(now, turn);
                    }
                }
            }
            Microphone::Sound(samples) => {
                command.samples += samples;
                if command.samples > LONGEST_SAMPLES {
                    self.end_command("cancelled", "limit".into());
                }
            }
            Microphone::Interrupted => {
                self.end_command("failed", "microphone_interrupted".into());
            }
            Microphone::Failed => self.end_command("failed", "microphone_failed".into()),
        }
    }

    fn recognized(&mut self, turn: Turn, result: Result<Said, Reason>) {
        let Some(command) = self.command.filter(|command| command.turn == turn) else {
            return;
        };
        match result {
            Err(reason) => self.end_command("failed", reason),
            Ok(_) if command.result_until.is_none() => {
                self.end_command("failed", "recognition_failed".into());
            }
            Ok(said) => {
                self.command = None;
                self.note_command("transcript_ready", turn, None);
                self.heard = Some((turn, said.clone()));
                self.authority = Authority::Deciding(turn);
                self.effects.push(Effect::Decide(turn, said));
            }
        }
    }

    fn decided(&mut self, now: Time, turn: Turn, decision: Decision) {
        if self.authority != Authority::Deciding(turn) {
            return;
        }
        self.note_decision(turn, &decision);
        self.authority = Authority::None;
        let result = feedback::decision_result(turn, &decision);
        match decision.verdict {
            Verdict::Accepted(wanted) => {
                self.authority = Authority::Running(turn, now.after(RUN_MS), Stop::No);
                self.effects.push(Effect::Run(Plan { turn, wanted }));
            }
            Verdict::Rejected(reason) | Verdict::Unavailable(reason) => {
                self.tell(turn, feedback::ended(&reason, false, self.line), result);
            }
            Verdict::Cancelled(reason) => {
                self.tell(turn, feedback::ended(&reason, true, self.line), result);
            }
        }
    }

    fn note_decision(&mut self, turn: Turn, decision: &Decision) {
        let last = LastDecision {
            turn,
            status: decision.verdict.as_str(),
            route: decision.route,
            reason: decision.verdict.reason().cloned(),
        };
        self.last_decision = Some(last.clone());
        self.effects
            .push(Effect::Happened(Happened::Decision(last.clone())));
        self.effects.push(Effect::Note(Note::Decided(turn, last)));
    }

    fn carried_out(&mut self, turn: Turn, receipt: &Receipt) {
        if !matches!(self.authority, Authority::Running(running, ..) if running == turn) {
            return;
        }
        self.authority = Authority::None;
        self.effects.push(Effect::Note(Note::CarriedOut(
            turn,
            receipt.status.as_str(),
            receipt.reason.clone(),
        )));
        let result = feedback::execution_result(turn, receipt);
        self.tell(turn, feedback::executed(receipt, self.line), result);
    }

    fn revoke(&mut self, reason: &'static str) {
        let authority = std::mem::replace(&mut self.authority, Authority::None);
        match authority {
            Authority::None | Authority::Speaking(_) => return,
            Authority::Deciding(turn) => {
                let reason = if reason == "input_retired" {
                    "input_lost"
                } else {
                    reason
                };
                let verdict = Verdict::Cancelled(reason.into());
                let route = None;
                self.note_decision(turn, &Decision { verdict, route });
                self.effects.push(Effect::StopDeciding);
            }
            Authority::Running(turn, _, _) => self.effects.push(Effect::Stop(turn, reason)),
        }
        if let Some(turn) = authority.turn() {
            self.tell(turn, Feedback::default(), None);
        }
    }

    fn end_command(&mut self, kind: &'static str, reason: Reason) {
        let Some(command) = self.command.take() else {
            return;
        };
        let turn = command.turn;
        if self.authority == Authority::Speaking(turn) {
            self.authority = Authority::None;
        }
        if let Some(session) = &mut self.session
            && session.current() == turn
        {
            session.microphone(None);
        }
        self.effects.push(Effect::Forget(turn));
        self.note_command(kind, turn, Some(reason.clone()));
        self.effects
            .push(Effect::Note(Note::Ended(turn, kind, reason.clone())));
        let result = feedback::ended_result(turn, &reason);
        let feedback = feedback::ended(&reason, kind == "cancelled", self.line);
        self.tell(turn, feedback, result);
    }

    fn give_back(&mut self) {
        if self.borrowed != Borrowed::No {
            self.borrowed = Borrowed::No;
            self.effects.push(Effect::GiveBackMicrophone);
        }
    }

    fn note_command(&mut self, kind: &'static str, turn: Turn, reason: Option<Reason>) {
        let last = LastCommand { kind, reason, turn };
        self.last_command = Some(last.clone());
        self.effects.push(Effect::Happened(Happened::Command(last)));
    }

    fn newest(&mut self, turn: Turn) -> bool {
        let place = |turn: Turn| (turn.epoch, turn.number);
        let older = |newest: Turn| newest.session == turn.session && place(turn) < place(newest);
        if self.newest.is_some_and(older) {
            return false;
        }
        if self.newest != Some(turn) {
            self.newest = Some(turn);
            self.pending = None;
        }
        true
    }

    fn tell(&mut self, turn: Turn, feedback: Feedback, result: Option<VoiceOutcome>) {
        if !self.newest(turn) {
            return;
        }
        self.pending = None;
        self.idle();
        if let Some(outcome) = result {
            let heard = self.heard.as_ref().filter(|(heard, _)| *heard == turn);
            self.result = Some(Shown {
                outcome,
                heard: heard.map(|(_, said)| said.clone()),
            });
        }
        self.deliver(feedback);
    }

    fn idle(&mut self) {
        self.phase = VoicePhase::Idle;
        self.listening_until = None;
    }

    fn deliver(&mut self, feedback: Feedback) {
        if let Some(cue) = feedback.cue
            && self.program == Program::Running
            && self.session.as_ref().is_some_and(|session| session.running)
        {
            self.effects.push(Effect::Cue(cue));
        }
        match feedback.notice {
            Some(notice) => self.show(notice),
            None if self.notice => {
                self.notice = false;
                self.effects.push(Effect::ClearNotice);
            }
            None => {}
        }
    }

    fn show(&mut self, notice: Notice) {
        self.notice = true;
        self.effects.push(Effect::Show(notice));
    }
}
