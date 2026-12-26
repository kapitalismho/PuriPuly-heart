use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use puripuly_audio::loopback::Captured;
use puripuly_audio::microphone::{self, Choice, Listing, Stage, Way};
use puripuly_audio::program::Program;
use puripuly_base::{Channel, Failure, FailureCategory};
use puripuly_captions as captions;
use puripuly_catalog::{
    AudioTest, CANDIDATE_SECONDS, Candidate, CaptureState, CaptureStatus, Commit, DeviceInUse,
    Diagnosis, Diagnostic, Event as Happened, Outcome, Probed, RecognitionProbe, Restoration,
    TestState, Tried, TriedSample, VoiceFailure, candidates,
};
use puripuly_host::Failures;
use puripuly_listening::{Phase, Reading, State, Waiting};
use puripuly_messages::{Feed, Level, Message, MicrophoneWay, SoundDevice};
use puripuly_settings::{CaptureTarget, ProcessTarget, Settings};
use puripuly_view::{Stored, known, loopback_options};
use tokio::time::Instant;

use crate::answer::Answer;
use crate::core::{Core, Edited, Plan, Shared};
use crate::runtime::{Runtime, Trial};
use crate::schedule::{Lane, Resource};
use crate::work::key_rejected;

const CHANNELS: [Channel; 2] = [Channel::Own, Channel::Peer];
const CANDIDATE_LIMIT: Duration = Duration::from_millis((CANDIDATE_SECONDS * 1_000.0) as u64);
const ACCESS_DENIED: &str = "0x80070005";
const RECOGNITION_SAMPLE: &[u8] = include_bytes!("../../../../data/diagnostics/eung.wav");
const SAMPLE_HEADER: usize = 44;
const SAMPLE_RATE: u32 = 22_050;

#[derive(Default)]
pub(crate) struct Sound {
    pub talk: State,
    pub listen: State,
    pub tried_talk: bool,
    pub told_talk: bool,
    pub microphone: microphone::State,
    pub pc_sound: Option<Captured>,
    pub microphones: Arc<Listing>,
    pub outputs: Vec<String>,
    pub programs: Vec<Program>,
    pub test: AudioTest,
    diagnosing: bool,
    diagnosis: Diagnosis,
    measured: [bool; 2],
}

fn resource(channel: Channel) -> Resource {
    match channel {
        Channel::Own => Resource::Talk,
        Channel::Peer => Resource::Listen,
    }
}

fn capture_lane(channel: Channel, on: bool) -> Lane {
    let resource = resource(channel);
    Lane::Switch { resource, on }
}

fn side(channel: Channel) -> usize {
    match channel {
        Channel::Own => 0,
        Channel::Peer => 1,
    }
}

fn feed(channel: Channel) -> Feed {
    match channel {
        Channel::Own => Feed::LevelsSelf,
        Channel::Peer => Feed::LevelsPeer,
    }
}

fn denied(failure: &Failure) -> bool {
    failure
        .fields
        .get("windows_code")
        .and_then(|code| code.as_str())
        == Some(ACCESS_DENIED)
        || failure.causes.iter().any(denied)
}

fn silent(failure: &Failure) -> bool {
    let outcomes = || {
        failure.causes.iter().map(|cause| {
            cause
                .fields
                .get("outcome")
                .and_then(|outcome| outcome.as_str())
        })
    };
    outcomes().next().is_some() && outcomes().all(|outcome| outcome == Some("silent"))
}

fn test_reason(channel: Channel, failure: &Failure) -> &'static str {
    let code = failure.code.as_str();
    let unresolved = |cause: &Failure| cause.code == "capture.self.device_resolution_failed";
    if code.ends_with("target_unavailable") {
        "target_unavailable"
    } else if code.contains("vad") || code.contains("onnxruntime") {
        "vad_unavailable"
    } else if channel == Channel::Own && failure.causes.iter().any(unresolved) {
        "input_route_unavailable"
    } else if channel == Channel::Own && silent(failure) {
        "no_audio_frames"
    } else {
        "source_open_failed"
    }
}

impl Sound {
    pub fn of(&self, channel: Channel) -> &State {
        match channel {
            Channel::Own => &self.talk,
            Channel::Peer => &self.listen,
        }
    }

    pub fn set(&mut self, channel: Channel, state: State) -> bool {
        let state = State {
            serving: None,
            refused: None,
            ..state
        };
        if channel == Channel::Own && state.settled() {
            self.told_talk = state.wanted;
        }
        let known = match channel {
            Channel::Own => &mut self.talk,
            Channel::Peer => &mut self.listen,
        };
        let moved = *known != state;
        *known = state;
        moved
    }

    fn never_restore(&mut self, channel: Channel) {
        self.test.restore.retain(|kept| *kept != channel);
    }

    pub fn testing(&self) -> bool {
        self.test.state() != "off"
    }

    pub fn reserves_microphone(&self) -> bool {
        self.testing() || self.diagnosing
    }

    pub fn waits_for_test(&self) -> bool {
        self.test.state() == "pending"
    }

    fn device(&self, channel: Channel) -> Option<DeviceInUse> {
        match channel {
            Channel::Own => microphone_in_use(&self.microphone),
            Channel::Peer => match self.pc_sound.as_ref()? {
                Captured::Output { name, fallback } => Some(DeviceInUse::Output {
                    name: name.clone(),
                    fallback: *fallback,
                }),
                Captured::Program(target) => Some(program_in_use(target)),
                Captured::NoOutput | Captured::Ended(_) => None,
            },
        }
    }

    pub fn shown(&self, channel: Channel) -> Option<SoundDevice> {
        let (name, way, fallback) = match self.device(channel)? {
            DeviceInUse::Microphone {
                name,
                way,
                fallback,
                ..
            } => (name, Some(way), fallback),
            DeviceInUse::Output { name, fallback } => (name, None, fallback),
            DeviceInUse::Program { .. } => return None,
        };
        Some(SoundDevice {
            name,
            way,
            fallback,
        })
    }

    pub fn tested(&self) -> AudioTest {
        let mut test = self.test.clone();
        for channel in CHANNELS {
            let device = self.device(channel);
            let tested = test.channel(channel);
            tested.device = device.filter(|_| tested.state != TestState::Off);
        }
        test
    }

    fn test_failed(&mut self, failures: &Failures, channel: Channel, failure: &Failure) {
        let tested = self.test.channel(channel);
        if matches!(tested.state, TestState::Off | TestState::Failed) {
            return;
        }
        tested.state = TestState::Failed;
        tested.failure_reason = Some(test_reason(channel, failure));
        tested.failure = Some(Diagnostic(failures.report(failure)));
        tested.level = 0.0;
        tested.probability = 0.0;
        tested.speech = false;
    }

    pub fn microphone_moved(&mut self, failures: &Failures, state: microphone::State) {
        if state.stage == Stage::Failed
            && let Some(failure) = &state.failure
        {
            self.test_failed(failures, Channel::Own, failure);
        }
        self.microphone = state;
    }

    pub fn pc_sound_moved(&mut self, failures: &Failures, captured: Captured) {
        let peer = Channel::Peer;
        match &captured {
            Captured::Ended(failure) => self.test_failed(failures, peer, failure),
            Captured::Output { .. } | Captured::Program(_) => {
                let tested = self.test.channel(peer);
                if tested.state == TestState::Pending {
                    tested.state = TestState::Ready;
                }
            }
            Captured::NoOutput => {}
        }
        self.pc_sound = Some(captured);
    }

    fn heard(&mut self, failures: &Failures, channel: Channel, reading: &Reading) {
        if let Some(failure) = &reading.failure {
            self.test_failed(failures, channel, failure);
            return;
        }
        let tested = self.test.channel(channel);
        if tested.state == TestState::Off {
            return;
        }
        tested.state = TestState::Ready;
        tested.failure_reason = None;
        tested.failure = None;
        tested.level = reading.level;
        tested.probability = reading.probability;
        tested.speech = reading.speech;
        tested.threshold = Some(reading.threshold);
    }

    fn level(&self, channel: Channel, reading: &Reading) -> Level {
        let fell_back = matches!(
            self.device(channel),
            Some(DeviceInUse::Output { fallback: true, .. })
        );
        let failure = match &reading.failure {
            Some(failure) => Some(self.test_message(channel, failure)),
            None => fell_back.then(|| Message::new(puripuly_audio::loopback::FALLBACK)),
        };
        Level {
            level: reading.level.clamp(0.0, 1.0),
            probability: reading.probability.clamp(0.0, 1.0),
            threshold: reading.threshold.clamp(0.0, 1.0),
            speech: reading.speech,
            failure,
        }
    }

    fn test_message(&self, channel: Channel, failure: &Failure) -> Message {
        let reason = test_reason(channel, failure);
        let id = match (channel, reason) {
            (Channel::Own, "source_open_failed") => {
                let Some(tried) = self.microphone.attempts.first() else {
                    return Message::new("audio_test.error.generic");
                };
                let id = if denied(failure) {
                    "audio_test.error.microphone_access_denied"
                } else {
                    "audio_test.error.microphone_open_failed"
                };
                return Message::new(id).with("device", &*tried.device.name);
            }
            (Channel::Peer, "source_open_failed") => {
                "audio_test.error.peer_source_open_failed".to_owned()
            }
            _ => format!("audio_test.error.{reason}"),
        };
        Message::new(if known(&id) {
            id
        } else {
            "audio_test.error.generic".to_owned()
        })
    }
}

fn microphone_in_use(state: &microphone::State) -> Option<DeviceInUse> {
    let (device, way) = (state.device.as_ref()?, state.way?);
    (state.stage == Stage::Open).then(|| DeviceInUse::Microphone {
        name: device.name.to_string(),
        host_api: way.host_api().to_owned(),
        way: match way {
            Way::Wasapi => MicrophoneWay::Wasapi,
            Way::Converted => MicrophoneWay::Converted,
            Way::Mme => MicrophoneWay::Mme,
        },
        fallback: state.fallback,
    })
}

fn program_in_use(target: &ProcessTarget) -> DeviceInUse {
    let file = |path: &str| path.rsplit('\\').next().unwrap_or(path).to_owned();
    let (name, kind) = match target {
        ProcessTarget::Generic(path) => (file(path), "generic"),
        ProcessTarget::Vrchat(path) => (file(path), "vrchat"),
        ProcessTarget::Discord(channel) => (channel.executable().to_owned(), "discord"),
    };
    DeviceInUse::Program {
        name,
        kind: kind.to_owned(),
    }
}

impl<R: Runtime> Core<R> {
    pub fn starts(&self, channel: Channel) -> bool {
        self.schedule.starting(resource(channel))
            || matches!(self.sound.of(channel).phase, Phase::Starting(_))
    }

    pub fn list_loopback(&mut self) {
        let target = self.settings.intent.desktop_audio.capture_target.clone();
        let programs: Vec<puripuly_view::Program> = self
            .sound
            .programs
            .iter()
            .map(|program| puripuly_view::Program {
                target: program.target.clone(),
                name: program.name.clone(),
                count: program.count,
                selectable: program.selectable,
            })
            .collect();
        let options = loopback_options(&programs, &self.sound.outputs, &target);
        if self.evidence.devices.loopback != options {
            self.evidence_mut().devices.loopback = options;
        }
    }

    pub fn list_microphones(&mut self, listing: Arc<Listing>) {
        let shown = listing.shown();
        let devices = &mut self.evidence_mut().devices;
        devices.host_apis = listing.host_apis().map(str::to_owned).to_vec();
        devices.microphones = shown
            .into_iter()
            .map(|shown| puripuly_view::Microphone {
                name: shown.name.to_string(),
                host_api: shown.host_api.to_owned(),
            })
            .collect();
        self.sound.microphones = listing;
    }
}

impl<R: Runtime> Shared<R> {
    pub fn capture_status(&self, core: &Core<R>, channel: Channel) -> CaptureStatus {
        let state = core.sound.of(channel);
        let trouble = state.trouble.as_ref();
        let direct = core.settings.uses_direct_voice(channel);
        let credential = direct
            .then(|| match core.evidence.keys.stored.get("gemini_api_key") {
                Some(Stored::Unreadable) => None,
                _ => Some(core.evidence.keys.present("gemini_api_key")),
            })
            .flatten();
        CaptureStatus {
            state: match state.phase {
                Phase::Off => CaptureState::Stopped,
                Phase::Starting(Waiting::Model) => CaptureState::WaitingForModel,
                Phase::Starting(Waiting::Recognition) => CaptureState::WaitingForProvider,
                Phase::Starting(Waiting::Sound) => CaptureState::Starting,
                Phase::On => CaptureState::Running,
                Phase::Stopping => CaptureState::Stopping,
                Phase::Failed => CaptureState::Faulted,
            },
            wanted: state.wanted,
            provider: state.provider.as_ref().map(ToString::to_string),
            provider_failed: trouble.is_some_and(|trouble| {
                trouble.reason == puripuly_listening::Reason::ProviderFailed
            }),
            failure_reason: trouble.map(|trouble| trouble.reason.as_str().to_owned()),
            target_reason: trouble
                .and_then(|trouble| trouble.target_reason())
                .map(str::to_owned),
            can_retry: state.can_retry(),
            failure: trouble.map(|trouble| Diagnostic(self.failures.report(&trouble.failure))),
            device: core
                .sound
                .device(channel)
                .filter(|_| state.phase == Phase::On),
            recognizer: core.machines.recognizer(channel),
            credential,
            voice_failures: state
                .voices
                .iter()
                .map(|voice| VoiceFailure {
                    target: voice.target.to_string(),
                    action: voice.action.to_owned(),
                    failure: Diagnostic(self.failures.report(&voice.failure)),
                })
                .collect(),
        }
    }

    pub fn capture_outcome(&self, core: &Core<R>, channel: Channel) -> Outcome {
        let status = self.capture_status(core, channel);
        let trouble = core.sound.of(channel).trouble.as_ref();
        let action = trouble.and_then(|trouble| trouble.action());
        Outcome::capture(&core.settings, channel, &status, action)
    }

    async fn captured(self: &Arc<Self>, channel: Channel, on: bool) -> Outcome {
        let state = self.runtime.capture(channel, on).await;
        self.change(|core| {
            if !on {
                core.sound.never_restore(channel);
            }
            core.sound.set(channel, state);
            core.events.publish(Happened::Capture { channel });
            self.capture_outcome(core, channel)
        })
    }

    async fn restored(self: &Arc<Self>, channel: Channel) -> Restoration {
        let mut order = pin!(self.runtime.capture(channel, true));
        let ordered = self.change(|core| {
            let restore = &mut core.sound.test.restore;
            let place = restore.iter().position(|kept| *kept == channel)?;
            restore.remove(place);
            Some(order.as_mut().poll(&mut Context::from_waker(Waker::noop())))
        });
        let state = match ordered {
            None => return Restoration::Skipped,
            Some(Poll::Ready(state)) => state,
            Some(Poll::Pending) => order.await,
        };
        let returned = state.phase == Phase::On;
        self.change(|core| {
            core.sound.set(channel, state);
            core.events.publish(Happened::Capture { channel });
        });
        if returned {
            Restoration::Restored
        } else {
            Restoration::Failed
        }
    }

    pub fn order_capture(&self, channel: Channel, on: bool) {
        let order = pin!(self.runtime.capture(channel, on));
        let _ = order.poll(&mut Context::from_waker(Waker::noop()));
    }

    pub fn measure_wanted(&self, core: &mut Core<R>) {
        for channel in CHANNELS {
            let mut clients = core.sessions.iter().map(|(_, client)| client);
            let wanted = core.sound.test.channel(channel).state != TestState::Off
                || !core.sound.diagnosing && clients.any(|client| client.watches(feed(channel)));
            let measured = &mut core.sound.measured[side(channel)];
            if *measured != wanted {
                *measured = wanted;
                self.runtime.measure(channel, wanted);
            }
        }
    }

    pub fn measured(self: &Arc<Self>, channel: Channel, reading: &Reading) {
        let testing = self.look(|core| {
            let level = core.sound.level(channel, reading);
            for (_, client) in &core.sessions {
                client.level(channel, &level);
            }
            core.sound.test.channel(channel).state != TestState::Off
        });
        if testing {
            self.change(|core| core.sound.heard(&self.failures, channel, reading));
        }
    }

    pub fn end_test(self: &Arc<Self>, without: Option<Channel>) {
        self.change(|core| {
            if !core.sound.testing() {
                return;
            }
            let ended = std::mem::take(&mut core.sound.test);
            self.measure_wanted(core);
            for channel in ended.restore {
                if Some(channel) != without {
                    self.order_capture(channel, true);
                }
            }
        });
    }

    async fn pause_captures(self: &Arc<Self>) -> bool {
        for channel in CHANNELS {
            let runs = self.change(|core| {
                let runs = core.sound.of(channel).wanted;
                if runs {
                    core.sound.test.restore.push(channel);
                }
                runs
            });
            if !runs {
                continue;
            }
            let state = self.runtime.capture(channel, false).await;
            let stopped = state.settled();
            self.change(|core| core.sound.set(channel, state));
            if !stopped {
                return false;
            }
        }
        true
    }

    async fn outputs_and_programs(self: &Arc<Self>) -> Result<(), Failure> {
        let (outputs, programs) = tokio::join!(self.runtime.outputs(), self.runtime.programs());
        let (outputs, failure) = match outputs {
            Ok(outputs) => (Some(outputs), None),
            Err(failure) => (None, Some(failure)),
        };
        self.change(|core| {
            core.sound.outputs = outputs.unwrap_or_default();
            core.sound.programs = programs;
            core.list_loopback();
        });
        failure.map_or(Ok(()), Err)
    }

    pub async fn look_for_devices(self: &Arc<Self>) {
        if let Err(failure) = self.outputs_and_programs().await {
            self.failures.report(&failure);
        }
    }

    pub fn stop_listening(self: &Arc<Self>) {
        self.change(|core| {
            let paused = !core.sound.test.restore.is_empty();
            core.sound.test.restore.clear();
            if paused
                || CHANNELS
                    .into_iter()
                    .any(|channel| core.sound.of(channel).wanted || core.starts(channel))
            {
                core.alerts.add(
                    Message::new("operation.window_closed"),
                    puripuly_messages::AlertTone::Info,
                    None,
                );
            }
            for channel in CHANNELS {
                core.submit_own("capture.set", stop_capture(channel));
            }
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum By {
    Person,
    Program,
    Voice,
}

pub(crate) fn stop_capture<R: Runtime>(channel: Channel) -> Plan<R> {
    Plan::act(
        capture_lane(channel, false),
        move |shared: Arc<Shared<R>>| async move {
            shared.change(|core| core.sound.never_restore(channel));
            Ok(shared.captured(channel, false).await.into())
        },
    )
}

pub(crate) fn capture<R: Runtime>(
    channel: Channel,
    enabled: bool,
    accept_terms: bool,
    by: By,
) -> Plan<R> {
    if !enabled {
        return stop_capture(channel);
    }
    let consented = Arc::new(AtomicBool::new(false));
    let consenting = consented.clone();
    Plan::change(move |held| {
        let blocked = held
            .survey
            .blocked
            .recognition_blocks(held.settings, channel);
        if by == By::Person
            && let Some(answer) = key_rejected(blocked, &held.evidence.keys)
        {
            return Edited::Answer(answer);
        }
        let mut settings = held.settings.clone();
        if channel == Channel::Own || settings.state.peer_translation.eula_accepted {
            return Edited::save(settings);
        }
        if !accept_terms {
            return Edited::Answer(Outcome::accept_peer_terms().into());
        }
        consenting.store(true, Ordering::Relaxed);
        settings.state.peer_translation.eula_accepted = true;
        Edited::shaped(settings, |answer| {
            if answer.saved() {
                answer
            } else {
                answer.with("consent_accepted", false)
            }
        })
    })
    .verifying(move |shared: Arc<Shared<R>>| async move {
        shared.end_test(Some(channel));
        let captions = async {
            let shows = channel == Channel::Peer && by != By::Voice;
            if shows && shared.look(|core| core.captions_rest()) {
                let status = shared.runtime.show_captions(true).await;
                shared.change(|core| core.captions = status);
            }
        };
        let (outcome, ()) = tokio::join!(shared.captured(channel, true), captions);
        let outcome = if consented.load(Ordering::Relaxed) {
            let saved = Outcome::committed(Commit::Applied);
            let mut outcome = outcome;
            outcome.details.extend(saved.details);
            outcome
        } else {
            outcome
        };
        Err(outcome.into())
    })
    .on(capture_lane(channel, true))
}

impl<R> Core<R> {
    fn captions_rest(&self) -> bool {
        !matches!(
            self.captions.lifecycle,
            captions::Lifecycle::Starting
                | captions::Lifecycle::Recovering
                | captions::Lifecycle::Connected
        )
    }
}

pub(crate) fn retry_capture<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Free, |shared: Arc<Shared<R>>| async move {
        if !shared.look(|core| core.sound.listen.can_retry()) {
            return Ok(Outcome::nothing_to_retry().into());
        }
        let state = shared.runtime.retry_capture().await;
        Ok(shared
            .change(|core| {
                core.sound.set(Channel::Peer, state);
                shared.capture_outcome(core, Channel::Peer)
            })
            .into())
    })
}

pub(crate) fn test_sound<R: Runtime>(on: bool) -> Plan<R> {
    let lane = Lane::Switch {
        resource: Resource::AudioTest,
        on,
    };
    if !on {
        return Plan::act(lane, |shared: Arc<Shared<R>>| async move {
            shared.end_test(None);
            Ok(Outcome::audio_test_stopped(&AudioTest::default()).into())
        });
    }
    Plan::act(lane, |shared: Arc<Shared<R>>| async move {
        if shared.look(|core| core.sound.test.state() == "failed") {
            shared.end_test(None);
        }
        if !shared.look(|core| core.sound.testing()) {
            shared.change(|core| {
                for channel in CHANNELS {
                    core.sound.test.channel(channel).state = TestState::Pending;
                }
            });
            shared.runtime.reserve_microphone(true).await;
            if !shared.pause_captures().await {
                let failure = Failure::new(
                    "audio_test",
                    "audio.test",
                    "capture_pause_failed",
                    FailureCategory::Internal,
                );
                let recorded = Diagnostic(shared.failures.report(&failure));
                let test = shared.change(|core| {
                    for channel in CHANNELS {
                        let tested = core.sound.test.channel(channel);
                        tested.state = TestState::Failed;
                        tested.failure_reason = Some("capture_pause_failed");
                        tested.failure = Some(recorded.clone());
                    }
                    core.sound.tested()
                });
                shared.end_test(None);
                return Ok(Outcome::audio_test_started(&test).into());
            }
            shared.change(|core| shared.measure_wanted(core));
        }
        let mut waits = shared.waits_for_test.subscribe();
        let _ = waits.wait_for(|waits| !waits).await;
        let test = shared.look(|core| core.sound.tested());
        Ok(Outcome::audio_test_started(&test).into())
    })
    .telling(|answer, core| {
        if answer.outcome.status == puripuly_catalog::Status::Cancelled
            && !answer.outcome.details.contains_key("audio_test")
        {
            return answer.with("audio_test", core.sound.tested().to_json());
        }
        answer
    })
}

struct Restoring<R: Runtime> {
    shared: Arc<Shared<R>>,
    done: bool,
}

impl<R: Runtime> Drop for Restoring<R> {
    fn drop(&mut self) {
        self.shared.change(|core| {
            core.sound.diagnosing = false;
            self.shared.measure_wanted(core);
            if self.done {
                return;
            }
            for channel in std::mem::take(&mut core.sound.test.restore) {
                self.shared.order_capture(channel, true);
            }
        });
    }
}

fn current_microphone(listing: &Listing, settings: &Settings) -> Option<usize> {
    let audio = &settings.intent.audio;
    let found = Some(&audio.input_device)
        .filter(|name| !name.is_empty())
        .and_then(|name| listing.find(name))
        .or_else(|| listing.default_device())?;
    let host_api = Choice::saved(&audio.input_host_api, "").ways[0].host_api();
    let host_api = if host_api == puripuly_settings::WASAPI_COMPATIBILITY {
        Way::Wasapi.host_api()
    } else {
        host_api
    };
    let shown = listing.shown();
    let is = |shown: &microphone::Shown| {
        found.name == shown.name || (shown.name.len() >= 28 && found.name.starts_with(&*shown.name))
    };
    shown
        .iter()
        .position(|shown| shown.host_api == host_api && is(shown))
        .or_else(|| shown.iter().position(is))
}

fn route(candidate: &Candidate, settings: &Settings) -> Choice {
    let audio = &settings.intent.audio;
    if candidate.current {
        return Choice::saved(&audio.input_host_api, &audio.input_device);
    }
    let way = if candidate.host_api == Way::Mme.host_api() {
        Way::Mme
    } else if candidate.host_api == Way::Wasapi.host_api() {
        Way::Wasapi
    } else {
        Way::Converted
    };
    Choice::saved(&candidate.host_api, &candidate.device)
        .only(way)
        .without_fallback()
}

pub(crate) fn diagnose<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Line, |shared: Arc<Shared<R>>| async move {
        let (settings, routes, busy) = shared.change(|core| {
            let settings = core.settings.clone();
            let audio = &settings.intent.audio;
            let current = current_microphone(&core.sound.microphones, &settings);
            let found: Vec<Candidate> = core
                .sound
                .microphones
                .shown()
                .into_iter()
                .enumerate()
                .map(|(index, shown)| Candidate {
                    host_api: shown.host_api.to_owned(),
                    device: shown.name.to_string(),
                    index,
                    current: current == Some(index),
                })
                .collect();
            let routes = candidates(found, &audio.input_host_api, &audio.input_device);
            let known = routes.iter().any(|candidate| candidate.current);
            core.sound.diagnosis = Diagnosis {
                host_api: audio.input_host_api.clone(),
                device: audio.input_device.clone(),
                failure_code: (!known).then_some("input_route_unavailable"),
                ..Diagnosis::default()
            };
            (settings.clone(), routes, core.sound.testing())
        });
        let refused = if busy {
            Some("audio_test_busy")
        } else {
            routes.is_empty().then_some("no_input_candidates")
        };
        if let Some(code) = refused {
            return Ok(shared.diagnosed(|diagnosis| diagnosis.failure_code = Some(code)));
        }
        let mut restoring = Restoring {
            shared: shared.clone(),
            done: false,
        };
        shared.change(|core| {
            core.sound.diagnosing = true;
            shared.measure_wanted(core);
        });
        shared.runtime.reserve_microphone(true).await;
        let paused = shared.pause_captures().await;
        let restore = shared.look(|core| core.sound.test.restore.clone());
        if paused {
            for candidate in routes {
                let choice = route(&candidate, &settings);
                let began = Instant::now();
                let trial = shared.runtime.try_microphone(choice, CANDIDATE_LIMIT).await;
                let tried = shared.tried(candidate, trial, began.elapsed(), &settings);
                log::info!("{}", tried.line());
                shared.change(|core| core.sound.diagnosis.tried.push(tried));
            }
        }
        let mut ended = [Restoration::NotNeeded; 2];
        for channel in restore {
            ended[side(channel)] = shared.restored(channel).await;
        }
        restoring.done = true;
        Ok(shared.diagnosed(|diagnosis| {
            [diagnosis.own, diagnosis.peer] = ended;
            if !paused {
                diagnosis.failure_code = Some("capture_pause_failed");
            }
        }))
    })
    .telling(|answer, core| {
        if answer.outcome.status != puripuly_catalog::Status::Cancelled {
            return answer;
        }
        let mut diagnosis = std::mem::take(&mut core.sound.diagnosis);
        diagnosis.cancelled = true;
        diagnosis.failure_code = Some("cancelled");
        log::info!("{}", diagnosis.line());
        Outcome::from(&diagnosis).into()
    })
    .cancellable()
}

impl<R: Runtime> Shared<R> {
    fn diagnosed(self: &Arc<Self>, end: impl FnOnce(&mut Diagnosis)) -> Answer {
        let diagnosis = self.change(|core| {
            let mut diagnosis = std::mem::take(&mut core.sound.diagnosis);
            end(&mut diagnosis);
            diagnosis
        });
        log::info!("{}", diagnosis.line());
        Outcome::from(&diagnosis).into()
    }

    fn tried(
        &self,
        candidate: Candidate,
        trial: Trial,
        took: Duration,
        settings: &Settings,
    ) -> Tried {
        let timeout = || {
            Failure::new(
                "audio_diagnosis",
                "audio.diagnose",
                "candidate_timeout",
                FailureCategory::Timeout,
            )
        };
        let failure_code = match &trial.microphone.failure {
            Some(failure) => Some(test_reason(Channel::Own, failure)),
            None => (trial.frames == 0).then_some("candidate_timeout"),
        };
        let failure = match trial.microphone.failure.as_deref() {
            Some(failure) => Some(self.failures.report(failure)),
            None => failure_code.map(|_| self.failures.report(&timeout())),
        };
        Tried {
            opened: trial.opened,
            frames: trial.frames,
            threshold: Some(settings.intent.stt.vad_speech_threshold),
            samples: trial
                .samples
                .iter()
                .map(|heard| TriedSample {
                    level: heard.level,
                    probability: heard.probability,
                    speech: heard.speech,
                })
                .collect(),
            elapsed_ms: u64::try_from(took.as_millis()).unwrap_or(u64::MAX),
            failure_code,
            failure: failure.map(Diagnostic),
            device: microphone_in_use(&trial.microphone),
            ..Tried::new(candidate)
        }
    }
}

fn recognition_sample() -> Arc<[f32]> {
    RECOGNITION_SAMPLE[SAMPLE_HEADER..]
        .as_chunks()
        .0
        .iter()
        .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32_768.0)
        .collect()
}

pub(crate) fn probe_recognition<R: Runtime>(channel: Channel) -> Plan<R> {
    let cancelled = move |answer: Answer, core: &mut Core<R>| {
        if answer.outcome.status != puripuly_catalog::Status::Cancelled {
            return answer;
        }
        let revision = core.schedule.revision();
        Outcome::recognition_probe(
            &core.settings,
            channel,
            (revision, revision),
            RecognitionProbe::Cancelled,
        )
        .into()
    };
    Plan::act(Lane::Free, move |shared: Arc<Shared<R>>| async move {
        let (settings, revision) =
            shared.look(|core| (core.settings.clone(), core.schedule.revision()));
        let recognized = shared
            .runtime
            .probe_recognition(channel, recognition_sample(), SAMPLE_RATE)
            .await;
        let recorded = |failure: &Failure| Diagnostic(shared.failures.report(failure));
        let probe = match recognized {
            Err(failure) => RecognitionProbe::Failed(recorded(&failure)),
            Ok(recognized) => RecognitionProbe::Heard {
                provider: recognized.provider.to_string(),
                samples: recognized.samples,
                rate: recognized.rate,
                result: match &recognized.text_found {
                    Ok(true) => Probed::Succeeded,
                    Ok(false) => Probed::Empty(recorded(&Failure::new(
                        "recognition_probe",
                        "recognition_probe",
                        "recognition_probe_no_final_result",
                        FailureCategory::Provider,
                    ))),
                    Err(failure) => Probed::Failed(recorded(failure)),
                },
            },
        };
        let now = shared.look(|core| core.schedule.revision());
        Ok(Outcome::recognition_probe(&settings, channel, (revision, now), probe).into())
    })
    .telling(cancelled)
    .cancellable()
}

pub(crate) fn refresh_devices<R: Runtime>() -> Plan<R> {
    Plan::act(Lane::Free, |shared: Arc<Shared<R>>| async move {
        shared.look_for_devices().await;
        Ok(Answer::applied())
    })
    .quiet()
}

pub(crate) fn listens_to_program(settings: &Settings) -> bool {
    matches!(
        settings.intent.desktop_audio.capture_target,
        CaptureTarget::Process(_)
    )
}
