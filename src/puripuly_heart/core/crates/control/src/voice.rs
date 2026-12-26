use std::sync::Arc;

use puripuly_base::Channel;
use puripuly_captions as captions;
use puripuly_catalog::{Event as Happened, Outcome as Told, Status};
use puripuly_listening::Phase;
use puripuly_messages::VoiceCommand;
use puripuly_settings::{CaptureTarget, PresetSlot, Settings};
use puripuly_view::{Check, Scope, candidate_problems};
use puripuly_voice::{
    self as voice, Control, Done, Goal, Observed, Omission, Plan as Wanted, Turn,
};
use serde_json::{Map, Value, json};
use tokio::sync::watch;

use crate::answer::Answer;
use crate::core::{Core, Done as Worked, Plan, Shared};
use crate::edits;
use crate::runtime::Runtime;
use crate::schedule::{Lane, OpId};
use crate::sound::{self, By};
use crate::spoken::{self, Candidate, Denied, Outcome, Row, Switched};
use crate::work;

pub(crate) const EXECUTE: &str = "voice_input.execute";
const AT_ONCE: usize = 2;
const COMPETING: [&str; 26] = [
    "settings.apply",
    "languages.swap",
    "prompt.reset",
    "recognition.use_local",
    "provider.apply",
    "presets.save",
    "presets.rename",
    "presets.apply",
    "presets.activate",
    "presets.clear",
    "overlay.set",
    "secrets.set",
    "secrets.delete",
    "credentials.set",
    "credentials.clear",
    "audio.target.set",
    "audio.test",
    "audio.diagnose",
    "voice_input.set",
    "auth.login",
    "auth.logout",
    "accounts.sign_in",
    "accounts.sign_out",
    "app.stop",
    "capture.set",
    "translation.set",
];

type Stopped = Option<&'static str>;
type Ended = (Done, voice::Reason);

pub(crate) struct Voice {
    pub status: voice::Status,
    pub last: Option<Value>,
    pub reserved: bool,
    turn: Option<Turn>,
    stale: Stopped,
    current: Option<OpId>,
    runs: Vec<Run>,
    stepping: bool,
    closing: bool,
}

struct Run {
    op: OpId,
    turn: Turn,
    step: Option<OpId>,
    stop: watch::Sender<Stopped>,
    receipt: voice::Receipt,
}

#[derive(Clone, Copy)]
struct Capturing {
    talk: bool,
    listen: bool,
}

struct Execution<R: Runtime> {
    shared: Arc<Shared<R>>,
    op: OpId,
    turn: Turn,
    stopped: watch::Receiver<Stopped>,
    rows: Vec<Row>,
    omissions: Vec<Omission>,
}

struct Chosen {
    goals: Vec<Goal>,
    candidate: Candidate,
}

type Denials<T> = Vec<(T, Denied)>;

impl Voice {
    pub fn new(status: voice::Status) -> Self {
        Self {
            status,
            last: None,
            reserved: false,
            turn: None,
            stale: None,
            current: None,
            runs: Vec::new(),
            stepping: false,
            closing: false,
        }
    }

    pub fn heard(&self) -> Option<VoiceCommand> {
        let shown = self
            .status
            .result
            .as_ref()
            .filter(|_| self.status.enabled)?;
        Some(VoiceCommand {
            id: shown.outcome.id.clone(),
            text: shown.heard.as_ref()?.0.to_string(),
        })
    }

    fn run(&mut self, op: OpId) -> Option<&mut Run> {
        self.runs.iter_mut().find(|run| run.op == op)
    }
}

impl Capturing {
    fn with(mut self, control: Control, on: bool) -> Self {
        match control {
            Control::Talk => self.talk = on,
            Control::Listen => self.listen = on,
            Control::Translation | Control::Captions => {}
        }
        self
    }

    fn channels(self) -> Vec<Channel> {
        [(self.talk, Channel::Own), (self.listen, Channel::Peer)]
            .into_iter()
            .filter_map(|(on, channel)| on.then_some(channel))
            .collect()
    }
}

fn selected(settings: &Settings, channel: Channel) -> &str {
    let intent = &settings.intent;
    let (route, provider) = match channel {
        Channel::Own => (intent.translation.self_voice_route, &intent.stt.provider),
        Channel::Peer => (
            intent.translation.peer_voice_route,
            &intent.peer_stt.provider,
        ),
    };
    if settings.uses_direct_voice(channel) {
        route.as_str()
    } else {
        provider.as_str()
    }
}

fn preset(settings: &Settings, slot: Option<u8>) -> Option<&PresetSlot> {
    settings.intent.presets.slot(slot?)
}

impl<R: Runtime> Core<R> {
    pub fn competes(&mut self, command: &str) {
        if !self.voice.stepping && COMPETING.contains(&command) {
            self.retire_command("state_changed");
        }
    }

    pub fn intent_moves(&mut self, by: Option<OpId>) {
        let current = self.voice.current.and_then(|op| self.voice.run(op)?.step);
        if by.is_none() || by != current {
            self.retire_command("state_changed");
        }
    }

    pub fn retire_command(&mut self, reason: &'static str) {
        self.voice.stale = Some(reason);
        let Some(op) = self.voice.current.take() else {
            return;
        };
        let step = self.voice.run(op).and_then(|run| {
            run.stop.send_replace(Some(reason));
            run.step
        });
        if let Some(step) = step {
            self.cancel(step);
        }
    }

    pub fn cancel_command(&mut self, op: OpId) {
        if self.voice.current == Some(op) {
            self.retire_command("cancelled");
        }
    }

    pub fn close_voice(&mut self) -> Vec<OpId> {
        self.voice.closing = true;
        self.retire_command("host_stopping");
        self.voice.runs.iter().map(|run| run.op).collect()
    }

    fn began(&mut self, turn: Turn) {
        self.retire_command("superseded");
        self.voice.turn = Some(turn);
        self.voice.stale = None;
    }

    fn refuses(&self, turn: Turn) -> Option<Ended> {
        let voice = &self.voice;
        if voice.closing {
            return Some((Done::Cancelled, "host_stopping".into()));
        }
        if let Some(stale) = voice.stale {
            return Some((Done::Cancelled, stale.into()));
        }
        if voice.turn != Some(turn) {
            return Some((Done::Cancelled, "input_retired".into()));
        }
        (voice.runs.len() >= AT_ONCE).then(|| (Done::Rejected, "execution_cleanup_busy".into()))
    }

    fn tell_execution(&mut self, op: OpId, turn: Turn, answer: &Answer) {
        let Some(record) = self.operations.get(op) else {
            return;
        };
        let outcome = &answer.outcome;
        let mut event = json!({
            "operation_id": record.id,
            "request_id": record.id,
            "revision": self.schedule.revision(),
            "status": outcome.status.as_str(),
            "terminal": outcome.status.terminal(),
            "kind": "execution",
            "session": turn.session,
            "epoch": turn.epoch,
            "turn": turn.number,
        });
        if let Some(reason) = outcome.details.get("reason") {
            event["reason"] = reason.clone();
        }
        self.events.publish(Happened::VoiceInput(&event));
        let own = |last: &Value| last["operation_id"] == event["operation_id"];
        if self.voice.turn == Some(turn) || self.voice.last.as_ref().is_none_or(own) {
            self.voice.last = Some(event);
        }
    }

    fn switched(&self, control: Control) -> Switched {
        match control {
            Control::Talk => self.captured(Channel::Own),
            Control::Listen => self.captured(Channel::Peer),
            Control::Translation => {
                let (on, ready) = (self.translating, self.ready());
                Switched::new((on, on && ready), !on || ready, || {
                    "translation_not_converged".into()
                })
            }
            Control::Captions => self.captioned(),
        }
    }

    fn captured(&self, channel: Channel) -> Switched {
        let state = self.sound.of(channel);
        let on = state.phase == Phase::On;
        let serves = state.provider.as_deref() == Some(selected(&self.settings, channel));
        let converged = if state.wanted {
            on && serves && state.trouble.is_none()
        } else {
            !on
        };
        Switched::new((state.wanted, on), converged, || {
            let trouble = state.trouble.as_ref();
            trouble
                .map_or("capture_not_converged", |trouble| trouble.reason.as_str())
                .into()
        })
    }

    fn captioned(&self) -> Switched {
        let status = &self.captions;
        let ready = status.running
            && status.visible
            && status.lifecycle == captions::Lifecycle::Connected
            && status.effective.is_some();
        let stopped = !status.running
            && status.lifecycle == captions::Lifecycle::Off
            && status.effective.is_none();
        let converged = if status.wanted { ready } else { stopped };
        Switched::new((status.wanted, ready), converged, || {
            let cause = status.cause.map(captions::Cause::as_str);
            cause.unwrap_or("overlay_not_converged").into()
        })
    }

    fn capturing(&self) -> Capturing {
        Capturing {
            talk: self.sound.talk.wanted,
            listen: self.sound.listen.wanted,
        }
    }

    fn admits(&self, settings: &Settings, wanted: Capturing) -> Result<(), Denied> {
        let channels = wanted.channels();
        if channels.is_empty() {
            return Ok(());
        }
        if self.sound.testing() {
            return Err(Denied::new("audio_test_active"));
        }
        match self.machines.gpu_refusal(settings, &channels) {
            Some(code) => Err(Denied::new(code)),
            None => Ok(()),
        }
    }

    fn already_listens(&self, settings: &Settings) -> bool {
        let target = |settings: &Settings| settings.intent.desktop_audio.capture_target.clone();
        let peer = Channel::Peer;
        self.sound.listen.phase == Phase::On
            && target(settings) == target(&self.settings)
            && self.sound.listen.provider.as_deref() == Some(selected(settings, peer))
    }
}

impl<R: Runtime> Shared<R> {
    pub fn voice_reported(self: &Arc<Self>, report: voice::Report) {
        let status = self.runtime.voice_status();
        self.change(|core| {
            core.voice.status = status;
            match report {
                voice::Report::Happened(happened) => {
                    let told = happened.to_json();
                    core.events.publish(Happened::VoiceInput(&told));
                }
                voice::Report::Began(turn) => core.began(turn),
                voice::Report::Stop { turn, reason } => {
                    if core.voice.turn == Some(turn) {
                        core.retire_command(reason);
                    }
                }
                voice::Report::Run(wanted) => self.execute(core, wanted),
            }
        });
    }

    fn execute(self: &Arc<Self>, core: &mut Core<R>, wanted: Wanted) {
        let Wanted { turn, wanted } = wanted;
        let goals = spoken::in_order(wanted.goals);
        let rows: Vec<Row> = goals.into_iter().map(Row::new).collect();
        let omissions = wanted.omissions;
        let unended = spoken::receipt(Done::Failed, Some("execution_failed".into()), &rows);
        if core.schedule.frozen() {
            let receipt = voice::Receipt {
                status: Done::Cancelled,
                reason: Some("host_stopping".into()),
                ..unended
            };
            self.runtime.carried_out(turn, receipt);
            return;
        }
        let refused = core.refuses(turn);
        let runs = refused.is_none();
        let (stop, stopped) = watch::channel(None);
        let pending = answer(turn, &rows, &omissions, None);
        let plan = match refused {
            Some((status, reason)) => {
                let receipt = spoken::receipt(status, Some(reason.clone()), &rows);
                let answer = answer(turn, &rows, &omissions, Some((status, Some(reason))));
                Plan::now(move |core: &mut Core<R>| {
                    let run = core.voice.runs.iter_mut().find(|run| run.turn == turn);
                    if let Some(run) = run {
                        run.receipt = receipt;
                    }
                    answer
                })
            }
            None => Plan::known(Lane::Free, move |shared, op| {
                let execution = Execution {
                    shared,
                    op,
                    turn,
                    stopped,
                    rows,
                    omissions,
                };
                execution.run()
            }),
        };
        let shared = self.clone();
        let plan = plan.telling(move |answer, core| {
            let place = core.voice.runs.iter().position(|run| run.turn == turn);
            if let Some(place) = place {
                let run = core.voice.runs.remove(place);
                core.tell_execution(run.op, turn, &answer);
                if core.voice.current == Some(run.op) {
                    core.voice.current = None;
                }
                if core.voice.current.is_none() && core.voice.turn == Some(turn) {
                    core.voice.turn = None;
                }
                shared.runtime.carried_out(turn, run.receipt);
            }
            answer
        });
        let Some(op) = core.submit_own(EXECUTE, plan) else {
            self.runtime.carried_out(turn, unended);
            return;
        };
        core.voice.runs.push(Run {
            op,
            turn,
            step: None,
            stop,
            receipt: unended,
        });
        if runs {
            core.voice.current = Some(op);
            core.tell_execution(op, turn, &pending);
            core.operations.begun(op, pending.outcome);
        }
    }

    pub fn reserve_microphone(&self, core: &mut Core<R>) {
        let reserved = core.sound.reserves_microphone();
        if std::mem::replace(&mut core.voice.reserved, reserved) != reserved {
            drop(self.runtime.reserve_microphone(reserved));
        }
    }
}

fn answer(
    turn: Turn,
    rows: &[Row],
    omissions: &[Omission],
    ended: Option<(Done, Option<voice::Reason>)>,
) -> Answer {
    let (status, reason) = match ended {
        Some((status, reason)) => (spoken::status(status), reason),
        None => (Status::Pending, None),
    };
    let omissions: Vec<&str> = omissions.iter().map(|omission| omission.as_str()).collect();
    let told = Told::new(status)
        .with("session", turn.session.to_string())
        .with("epoch", turn.epoch)
        .with("turn", turn.number)
        .with("goals", rows.iter().map(Row::to_json).collect::<Value>())
        .with("omissions", omissions);
    match reason {
        Some(reason) => told.with("reason", reason.as_ref()).into(),
        None => told.into(),
    }
}

impl<R: Runtime> Execution<R> {
    async fn run(mut self) -> Worked {
        let ended = self.carry_out().await.err();
        for row in &mut self.rows {
            row.conclude(ended.as_ref().map(|(status, reason)| (*status, reason)));
        }
        let (status, reason) = match ended {
            Some((status, reason)) => (status, Some(reason)),
            None => spoken::concluded(&self.rows, &self.omissions),
        };
        let receipt = spoken::receipt(status, reason.clone(), &self.rows);
        self.shared.look(|core| {
            if let Some(run) = core.voice.run(self.op) {
                run.receipt = receipt;
            }
        });
        let ended = Some((status, reason));
        Ok(answer(self.turn, &self.rows, &self.omissions, ended))
    }

    async fn carry_out(&mut self) -> Result<(), Ended> {
        self.guard()?;
        self.slots_unchanged()?;
        let waits = Plan::act(Lane::Ordered, |_| std::future::ready(Ok(Answer::applied())));
        self.step("voice_input.wait", waits.quiet()).await?;
        self.guard()?;
        self.dispatch().await?;
        self.guard()
    }

    fn look<T>(&self, look: impl FnOnce(&Core<R>) -> T) -> T {
        self.shared.look(|core| look(core))
    }

    fn settings(&self) -> Arc<Settings> {
        self.look(|core| core.settings.clone())
    }

    fn capturing(&self) -> Capturing {
        self.look(Core::capturing)
    }

    fn guard(&self) -> Result<(), Ended> {
        self.look(|core| self.guarded(core))
    }

    fn guarded(&self, core: &Core<R>) -> Result<(), Ended> {
        if core.voice.current != Some(self.op) || core.schedule.frozen() {
            return Err(self.cancelled());
        }
        Ok(())
    }

    fn cancelled(&self) -> Ended {
        let reason = self.stopped.borrow().unwrap_or("interrupted");
        (Done::Cancelled, reason.into())
    }

    fn slots_unchanged(&self) -> Result<(), Ended> {
        let settings = self.settings();
        for row in &self.rows {
            if let Goal::Preset { slot, revision } = row.goal
                && preset(&settings, Some(slot)).is_none_or(|slot| slot.revision != revision)
            {
                return Err((Done::Rejected, "slot_revision_conflict".into()));
            }
        }
        Ok(())
    }

    async fn step(&self, command: &str, plan: Plan<R>) -> Result<(Answer, Option<u64>), Ended> {
        let step = self.shared.change(|core| {
            self.guarded(core)?;
            core.voice.stepping = true;
            let step = core.submit_own(command, plan);
            core.voice.stepping = false;
            if let Some(run) = core.voice.run(self.op) {
                run.step = step;
            }
            step.ok_or((Done::Failed, "execution_failed".into()))
        })?;
        self.shared.finished(step).await;
        self.shared
            .look(|core| {
                if let Some(run) = core.voice.run(self.op) {
                    run.step = None;
                }
                let record = core.operations.get(step)?;
                Some((record.answer.clone()?, record.saved))
            })
            .ok_or((Done::Failed, "execution_failed".into()))
    }

    fn tell_progress(&self) {
        let pending = answer(self.turn, &self.rows, &self.omissions, None);
        self.shared
            .look(|core| core.operations.begun(self.op, pending.outcome));
    }

    async fn dispatch(&mut self) -> Result<(), Ended> {
        let of = |rows: &[Row], on: bool| -> Vec<Control> {
            let facts = rows.iter().flat_map(|row| &row.switches);
            facts
                .filter(|fact| fact.on == on)
                .map(|fact| fact.control)
                .collect()
        };
        let (off, on) = (of(&self.rows, false), of(&self.rows, true));
        let goals: Vec<Goal> = self
            .rows
            .iter()
            .filter(|row| row.switches.is_empty() && row.goal != Goal::Status)
            .map(|row| row.goal)
            .collect();
        let (mut chosen, mut denied, refused) = self.foresee(&goals, &off, &on).await?;
        self.guard()?;
        let mut changed = false;
        for control in off {
            changed |= self.switch(control, false, None).await? != Done::Noop;
        }
        if !goals.is_empty() {
            if changed {
                let capturing = self.capturing();
                (chosen, denied) = self.choose(&goals, capturing).await?;
            }
            changed |= self.configure(&goals, chosen, denied).await?;
        }
        for control in on {
            let known = refused.iter().find(|(refused, _)| *refused == control);
            let known = known.filter(|_| !changed).map(|(_, denied)| denied.clone());
            changed |= !self.switch(control, true, known).await?.succeeded();
        }
        if self.rows.iter().any(|row| row.goal == Goal::Status) {
            self.guard()?;
            let (observation, observed) = self.look(observe);
            for row in &mut self.rows {
                if row.goal == Goal::Status {
                    row.status = Done::Applied;
                    row.details
                        .insert("observation".into(), observation.clone());
                    row.observed = Some(observed.clone());
                }
            }
        }
        Ok(())
    }

    async fn foresee(
        &self,
        goals: &[Goal],
        off: &[Control],
        on: &[Control],
    ) -> Result<(Option<Chosen>, Denials<Goal>, Denials<Control>), Ended> {
        let mut capturing = off.iter().fold(self.capturing(), |capturing, control| {
            capturing.with(*control, false)
        });
        let (chosen, denied) = self.choose(goals, capturing).await?;
        let settings = self.settings();
        let projected = chosen
            .as_ref()
            .map_or(&*settings, |chosen| &chosen.candidate.settings);
        let mut refused = Vec::new();
        for control in on {
            let next = capturing.with(*control, true);
            match self.check(*control, projected, next).await? {
                Ok(()) => capturing = next,
                Err(denied) => refused.push((*control, denied)),
            }
        }
        Ok((chosen, denied, refused))
    }

    async fn choose(
        &self,
        goals: &[Goal],
        capturing: Capturing,
    ) -> Result<(Option<Chosen>, Denials<Goal>), Ended> {
        let settings = self.settings();
        let (preset, languages) = match goals {
            [preset @ Goal::Preset { .. }, languages @ ..] => (Some(*preset), languages),
            languages => (None, languages),
        };
        let mut denials: Denials<Goal> = Vec::new();
        let mut deny = |goals: &[Goal], denied: &Denied| {
            denials.retain(|(goal, _)| !goals.contains(goal));
            denials.extend(goals.iter().map(|goal| (*goal, denied.clone())));
        };
        for level in spoken::choices(preset, languages) {
            let mut possible = Vec::new();
            for goals in level {
                let found = spoken::candidate(&settings, &goals).and_then(|candidate| {
                    self.look(|core| core.admits(&candidate.settings, capturing))?;
                    Ok(candidate)
                });
                match found {
                    Ok(candidate) => possible.push(Chosen { goals, candidate }),
                    Err(denied) => deny(&goals, &denied),
                }
            }
            for chosen in possible {
                let suits = match self.ready(&chosen.candidate) {
                    Ok(()) if capturing.listen => {
                        self.finds_program(&chosen.candidate.settings).await?
                    }
                    ready => ready,
                };
                self.guard()?;
                match suits {
                    Ok(()) => {
                        denials.retain(|(goal, _)| !chosen.goals.contains(goal));
                        return Ok((Some(chosen), denials));
                    }
                    Err(denied) => deny(&chosen.goals, &denied),
                }
            }
        }
        Ok((None, denials))
    }

    fn ready(&self, candidate: &Candidate) -> Result<(), Denied> {
        Denied::unless_ready(self.look(|core| {
            candidate_problems(
                &core.settings,
                preset(&core.settings, candidate.preset),
                &candidate.settings,
                &core.evidence,
            )
        }))
    }

    async fn finds_program(&self, settings: &Settings) -> Result<Result<(), Denied>, Ended> {
        let CaptureTarget::Process(program) = &settings.intent.desktop_audio.capture_target else {
            return Ok(Ok(()));
        };
        if self.look(|core| core.already_listens(settings)) {
            return Ok(Ok(()));
        }
        let mut stopped = self.stopped.clone();
        let missing = tokio::select! {
            biased;
            _ = stopped.wait_for(Option::is_some) => return Err(self.cancelled()),
            missing = self.shared.runtime.missing_program(program) => missing,
        };
        Ok(missing.map_or(Ok(()), |missing| Err(Denied::new(missing))))
    }

    async fn check(
        &self,
        control: Control,
        settings: &Settings,
        capturing: Capturing,
    ) -> Result<Result<(), Denied>, Ended> {
        let listens = control == Control::Listen;
        let scope = match control {
            Control::Talk => Scope::Own,
            Control::Listen => Scope::Peer,
            Control::Translation => Scope::Translation,
            Control::Captions => return Ok(Ok(())),
        };
        let admitted = self.look(|core| {
            if listens && !core.settings.state.peer_translation.eula_accepted {
                return Err(Denied::new("desktop_peer_consent_required"));
            }
            if control == Control::Translation {
                return Ok(());
            }
            core.admits(settings, capturing)
        });
        if admitted.is_err() {
            return Ok(admitted);
        }
        if listens && let Err(missing) = self.finds_program(settings).await? {
            return Ok(Err(missing));
        }
        self.guard()?;
        Ok(Denied::unless_ready(self.look(|core| {
            Check {
                committed: &core.settings,
                evidence: &core.evidence,
                doubted: &Default::default(),
            }
            .inspect(settings, scope)
        })))
    }

    async fn configure(
        &mut self,
        goals: &[Goal],
        mut chosen: Option<Chosen>,
        mut denied: Denials<Goal>,
    ) -> Result<bool, Ended> {
        while let Some(option) = chosen.take() {
            let outcome = self.adopt(&option).await?;
            self.guard()?;
            if outcome.status == Done::Cancelled {
                return Err(self.cancelled());
            }
            let ends = option.candidate.preset.is_none() || goals.len() == 1;
            if outcome.status.succeeded() || outcome.saved || ends {
                break;
            }
            (chosen, denied) = self.choose(&goals[1..], self.capturing()).await?;
        }
        for row in &mut self.rows {
            if let Some((_, denied)) = denied.iter().find(|(goal, _)| *goal == row.goal) {
                row.end(denied.clone().into());
            }
        }
        self.tell_progress();
        let configures = |row: &&Row| goals.contains(&row.goal);
        let mut configured = self.rows.iter().filter(configures);
        Ok(configured.any(|row| !row.status.succeeded()))
    }

    async fn adopt(&mut self, chosen: &Chosen) -> Result<Outcome, Ended> {
        let Chosen { goals, candidate } = chosen;
        let unchanged: Vec<Goal> = self.look(|core| {
            let settles = goals.len() > 1 && core.runs(&core.settings);
            let already = |goal: &&Goal| settles && spoken::already(&core.settings, **goal);
            goals.iter().filter(already).copied().collect()
        });
        let (settings, slot) = (candidate.settings.clone(), candidate.preset);
        let plan = Plan::change(move |held| edits::apply_spoken(held, settings, slot));
        let (answer, committed) = match self.step("settings.apply", plan).await {
            Ok(done) => done,
            Err((status, reason)) => {
                self.end(goals, |_| Some(Outcome::ended(status, reason.clone())));
                return Err((status, reason));
            }
        };
        let mut outcome = Outcome::configured(answer, committed);
        if outcome.status == Done::Cancelled {
            outcome.reason = Some(self.cancelled().1);
        }
        let given_up = matches!(outcome.status, Done::Rejected | Done::Failed) && !outcome.saved;
        self.end(goals, |goal| {
            let language = !matches!(goal, Goal::Preset { .. });
            if slot.is_some() && language && given_up {
                return None;
            }
            if outcome.status == Done::Applied && unchanged.contains(&goal) {
                return Some(Outcome::kept());
            }
            Some(outcome.clone())
        });
        Ok(outcome)
    }

    fn end(&mut self, goals: &[Goal], ended: impl Fn(Goal) -> Option<Outcome>) {
        for row in &mut self.rows {
            if goals.contains(&row.goal)
                && let Some(outcome) = ended(row.goal)
            {
                row.end(outcome);
            }
        }
    }

    async fn switch(
        &mut self,
        control: Control,
        on: bool,
        denied: Option<Denied>,
    ) -> Result<Done, Ended> {
        self.guard()?;
        let before = self.look(|core| core.switched(control));
        self.note(control, |fact| {
            fact.details.insert("before".into(), before.to_json());
        });
        let turned = self.turn(control, on, denied, &before).await;
        let after = self.look(|core| core.switched(control));
        let stopped = turned.as_ref().err().cloned();
        let mut status = Done::Unattempted;
        self.note(control, |fact| {
            fact.details.insert("after".into(), after.to_json());
            if let Some((_, reason)) = &stopped {
                let done = after.matches(on);
                fact.status = if done { Done::Applied } else { Done::Cancelled };
                fact.reason = (!done).then(|| reason.clone());
            }
            status = fact.status;
        });
        self.tell_progress();
        turned?;
        self.guard()?;
        if status == Done::Cancelled {
            return Err(self.cancelled());
        }
        Ok(status)
    }

    fn note(&mut self, control: Control, note: impl FnOnce(&mut spoken::Fact)) {
        let mut facts = self.rows.iter_mut().flat_map(|row| &mut row.switches);
        if let Some(fact) = facts.find(|fact| fact.control == control) {
            note(fact);
        }
    }

    async fn turn(
        &mut self,
        control: Control,
        on: bool,
        denied: Option<Denied>,
        before: &Switched,
    ) -> Result<(), Ended> {
        let settings = self.settings();
        let agreed = settings.state.peer_translation.eula_accepted;
        if control == Control::Listen && on && !agreed {
            self.note(control, |fact| {
                fact.status = Done::Skipped;
                fact.reason = Some("desktop_peer_consent_required".into());
            });
            return Ok(());
        }
        if before.matches(on) {
            self.note(control, |fact| fact.status = Done::Noop);
            return Ok(());
        }
        let denied = match denied {
            Some(denied) => Some(denied),
            None if on => {
                let capturing = self.capturing().with(control, true);
                self.check(control, &settings, capturing).await?.err()
            }
            None => None,
        };
        if let Some(denied) = denied {
            self.note(control, |fact| fact.deny(denied));
            return Ok(());
        }
        let (command, plan) = match control {
            Control::Talk => (
                "capture.set",
                sound::capture(Channel::Own, on, false, By::Voice),
            ),
            Control::Listen => (
                "capture.set",
                sound::capture(Channel::Peer, on, false, By::Voice),
            ),
            Control::Translation => ("translation.set", work::translate(on, false)),
            Control::Captions => ("overlay.set", work::show_captions(on)),
        };
        let (answer, committed) = self.step(command, plan).await?;
        if let Some(revision) = committed {
            self.note(control, |fact| {
                fact.details.insert("saved".into(), true.into());
                fact.details
                    .insert("committed_revision".into(), revision.into());
            });
        }
        if matches!(
            answer.outcome.status,
            Status::Cancelled | Status::Interrupted
        ) {
            return Err(self.cancelled());
        }
        let after = self.look(|core| core.switched(control));
        let moved = after.desired != before.desired || committed.is_some();
        self.note(control, |fact| {
            if answer.outcome.status == Status::Applied && after.matches(on) {
                fact.status = Done::Applied;
            } else {
                fact.switched(&answer, moved, after.reason);
            }
        });
        Ok(())
    }
}

fn observe<R: Runtime>(core: &Core<R>) -> (Value, Observed) {
    let settings = &core.settings;
    let switched = Control::ALL.map(|control| (control, core.switched(control)));
    let controls: Map<String, Value> = switched
        .iter()
        .map(|(control, state)| (control.as_str().to_owned(), state.to_json()))
        .collect();
    let observation = json!({
        "revision": core.schedule.revision(),
        "presets": spoken::presets(settings),
        "languages": spoken::languages(settings),
        "controls": controls,
        "configuration_converged": core.runs(settings),
    });
    let languages = &settings.intent.languages;
    let observed = Observed {
        preset: settings.active_preset(),
        source: languages.source_language.clone(),
        target: languages.target_language.clone(),
        controls: switched
            .iter()
            .map(|(control, state)| (*control, state.effective))
            .collect(),
    };
    (observation, observed)
}
