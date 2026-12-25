use std::sync::Arc;

use puripuly_base::speech::{
    BLOCK, Block, Boundary, Heard, Position, RATE, Recognized, Recognizer, SegmentId, SpeechId,
};
use puripuly_base::{Channel, Clock, Failure, Time};
use puripuly_conversation::{Conversation, Effect, Event};
use puripuly_listening::{EarFiles, FreeTiers, Hearer, ear, recognizer, service};
use puripuly_local::{Local, Model, Place, Programs};
use puripuly_network::HttpClients;
use puripuly_recognition::{self as recognition, News, Phase, Recognition, Service, Session, Stop};
use puripuly_settings::Settings;
use puripuly_speech::{
    self as speech, Cutting, Mute, Numbers, Presence, Replay, Runtime, Setup, Silero, SmartTurn,
    SmartTurnModel, Timeline,
};
use serde_json::json;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::task::JoinSet;
use tokio::time::sleep_until;

use crate::arguments::Arguments;
use crate::folder::Folder;
use crate::lines::say;
use crate::show::{Shown, name, rules, seconds, tell, turn};
use crate::sound::{Spoken, read};
use crate::{Asked, defect, setup};

pub struct Player {
    listeners: Vec<Arc<Listener>>,
    whole: bool,
    real_time: bool,
}

struct Listener {
    channel: Channel,
    settings: Arc<Settings>,
    cut: Option<Cut>,
    hearer: Option<Known>,
    clock: Clock,
}

struct Cut {
    settings: speech::Settings,
    tools: Arc<Tools>,
}

struct Tools {
    files: EarFiles,
    runtime: Runtime,
    smart_turn: SmartTurn,
}

struct Known {
    recognizer: Arc<Recognizer>,
    service: Arc<dyn Service>,
    _loaded: Option<Session>,
}

struct Hearing {
    recognition: Recognition,
    recognized: UnboundedReceiver<Recognized>,
    conversation: Option<Conversation>,
    clock: Clock,
}

impl Player {
    pub async fn prepare(arguments: Arguments, clock: Clock) -> Result<Self, Failure> {
        let settings = Arc::new(setup::settings(&arguments)?);
        let installed = Programs::from_environment();
        let programs = Programs {
            speech: arguments.worker.unwrap_or(installed.speech),
            kanaria: arguments.kanaria_worker.unwrap_or(installed.kanaria),
        };
        let folder = Arc::new(Folder::new(arguments.models, arguments.model_file));
        let local = puripuly_local::start(folder, programs, clock);
        let tools = match arguments.whole {
            true => None,
            false => Some(Arc::new(Tools::load(clock)?)),
        };
        let mut listeners = Vec::new();
        let mut real_time = arguments.real_time;
        for channel in arguments.channels.into_iter().map(Channel::from) {
            let hearer = Hearer::new(&settings, channel);
            let mut listener = Listener {
                channel,
                settings: settings.clone(),
                cut: tools
                    .clone()
                    .map(|tools| tools.cut(ear(&settings, channel, &hearer))),
                hearer: None,
                clock,
            };
            if let Some(cut) = &listener.cut {
                rules(channel, &cut.settings);
            }
            if !arguments.segments {
                real_time |= !hearer.loads();
                listener.hearer = Some(listener.open(&hearer, &local).await?);
            }
            listeners.push(Arc::new(listener));
        }
        Ok(Self {
            listeners,
            whole: arguments.whole,
            real_time,
        })
    }

    pub async fn play(&self, asked: &Asked) -> Result<(), Failure> {
        let sound: Arc<[f32]> = read(&asked.file)?.into();
        let whole = self.whole || asked.whole;
        let real_time = self.real_time || asked.real_time;
        say(json!({
            "event": "file",
            "file": asked.file,
            "seconds": seconds(sound.len() as u64),
            "real_time": real_time,
        }));
        let mut playing = JoinSet::new();
        for listener in &self.listeners {
            let listener = listener.clone();
            let sound = sound.clone();
            playing.spawn(async move { listener.play(sound, whole, real_time).await });
        }
        let mut result = Ok(());
        while let Some(played) = playing.join_next().await {
            let played = played.map_err(|error| defect("recognize.playing_failed", &error))?;
            result = result.and(played);
        }
        result
    }
}

impl Listener {
    async fn open(&self, hearer: &Hearer, local: &Local) -> Result<Known, Failure> {
        if let Some(defect) = hearer.defect(self.channel) {
            return Err(defect);
        }
        let Hearer::Recognizer(description) = hearer else {
            return Err(hearer.unusable("provider_not_ready"));
        };
        let keys = setup::keys(hearer)?;
        let (http, free) = (HttpClients::new(), FreeTiers::default());
        let service = service(self.channel, description, &keys, &http, local, &free);
        let recognizer = Arc::new(recognizer(description, 1));
        let loaded = if hearer.loads() {
            Some(self.load(&*service, &recognizer, local).await?)
        } else {
            say(json!({
                "event": "ready",
                "channel": name(self.channel),
                "provider": recognizer.provider,
            }));
            None
        };
        Ok(Known {
            recognizer,
            service,
            _loaded: loaded,
        })
    }

    async fn load(
        &self,
        service: &dyn Service,
        recognizer: &Arc<Recognizer>,
        local: &Local,
    ) -> Result<Session, Failure> {
        let mut session = service.open(self.channel, recognizer.clone(), self.clock);
        loop {
            match session.news.recv().await {
                Some(News::Ready(_)) => break,
                Some(News::Lost(refusal)) => return Err(refusal.failure),
                Some(News::Released) | None => {
                    return Err(defect("recognize.model_not_loaded", &recognizer.provider));
                }
                Some(_) => {}
            }
        }
        let processor = local.processor(self.channel).borrow().clone();
        let gpu = local.gpu().borrow().clone();
        let status = [processor, gpu]
            .into_iter()
            .find(|status| status.model.is_some());
        let model = status.as_ref().and_then(|status| status.model);
        say(json!({
            "event": "ready",
            "channel": name(self.channel),
            "provider": recognizer.provider,
            "model": model.map(Model::id),
            "place": model.map(|model| match model.place() {
                Place::Cpu => "cpu",
                Place::Gpu => "gpu",
            }),
            "backend": status.as_ref().and_then(|status| status.backend.clone()),
            "device": status.as_ref().and_then(|status| status.device.clone()),
        }));
        Ok(session)
    }

    async fn play(&self, sound: Arc<[f32]>, whole: bool, real_time: bool) -> Result<(), Failure> {
        let mut hearing = match &self.hearer {
            Some(known) => Some(Hearing::start(self, known, real_time).await),
            None => None,
        };
        let result = match self.cut.as_ref().filter(|_| !whole) {
            None => {
                self.whole(&sound, real_time, hearing.as_ref()).await;
                Ok(())
            }
            Some(cut) if real_time => self.live(cut, sound, &mut hearing).await,
            Some(cut) => self.at_once(cut, &sound, &mut hearing).await,
        };
        if let Some(hearing) = hearing {
            hearing.finish().await;
        }
        result
    }

    async fn whole(&self, sound: &[f32], real_time: bool, hearing: Option<&Hearing>) {
        let segment = SegmentId {
            channel: self.channel,
            number: 1,
        };
        let began = self.clock.now();
        let mut shown = Shown::default();
        let first = Heard::Began {
            segment,
            onset: true,
            ends_after_ms: 0,
            from: Position(0),
            lead: Vec::new(),
        };
        hear(first, &mut shown, hearing);
        for (index, samples) in sound.chunks(BLOCK).enumerate() {
            let at = index * BLOCK;
            let end = at + samples.len();
            if real_time {
                let due = began.after((end * 1_000 / RATE) as u64);
                reached(self.clock, Some(due)).await;
            }
            let block = Block {
                at: Position(at as u64),
                heard: self.clock.now(),
                samples: samples.into(),
                likeness: 1.0,
                voiced: true,
            };
            let heard = Heard::Sound {
                segment: Some(segment),
                block,
            };
            hear(heard, &mut shown, hearing);
        }
        let last = Heard::Ended {
            segment,
            boundary: Boundary::SourceEnded,
            silence_ms: 0,
            unfinished: false,
            at: self.clock.now(),
        };
        hear(last, &mut shown, hearing);
    }

    async fn at_once(
        &self,
        cut: &Cut,
        sound: &[f32],
        hearing: &mut Option<Hearing>,
    ) -> Result<(), Failure> {
        let silero = cut.silero(self.channel)?;
        let smart_turn = match self.channel {
            Channel::Own => None,
            Channel::Peer => Some(SmartTurnModel::load(
                &cut.tools.runtime,
                &cut.tools.files.smart_turn,
            )?),
        };
        let heard = Replay::new(self.channel, cut.settings, silero, smart_turn).play(sound)?;
        let mut shown = Shown::default();
        for mut heard in heard {
            let now = self.clock.now();
            let mut ended = None;
            match &mut heard {
                Heard::Sound { block, .. } => block.heard = now,
                Heard::Ended { segment, at, .. } => {
                    *at = now;
                    ended = Some(*segment);
                }
                Heard::Began { .. } | Heard::Interrupted(_) => {}
            }
            hear(heard, &mut shown, hearing.as_ref());
            if let (Some(segment), Some(hearing)) = (ended, hearing.as_mut()) {
                hearing.closed(segment).await;
            }
        }
        Ok(())
    }

    async fn live(
        &self,
        cut: &Cut,
        sound: Arc<[f32]>,
        hearing: &mut Option<Hearing>,
    ) -> Result<(), Failure> {
        let timeline = Timeline::new(self.channel, Numbers::default(), self.clock);
        let (ear, mut heard) = timeline
            .listen(Setup {
                source: Box::new(Spoken {
                    sound,
                    at: 0,
                    began: self.clock.now(),
                    clock: self.clock,
                }),
                settings: cut.settings,
                mute: Mute::Open,
                silero: cut.silero(self.channel)?,
                smart_turn: (self.channel == Channel::Peer).then(|| cut.tools.smart_turn.clone()),
            })
            .map_err(|error| defect("recognize.ear_failed", &error))?;
        let mut shown = Shown::default();
        loop {
            let hears = async {
                match hearing.as_mut() {
                    Some(hearing) => hearing.step().await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                _ = hears => {}
                heard = heard.recv() => match heard {
                    Some(heard) => hear(heard, &mut shown, hearing.as_ref()),
                    None => break,
                },
            }
        }
        let presence = ear.state().borrow().presence.clone();
        ear.stop().await;
        match presence {
            Presence::Ended(Some(failure)) => Err(failure),
            _ => Ok(()),
        }
    }
}

fn hear(heard: Heard, shown: &mut Shown, hearing: Option<&Hearing>) {
    shown.hear(&heard);
    if let Some(hearing) = hearing {
        hearing.recognition.heard(heard);
    }
}

impl Tools {
    fn load(clock: Clock) -> Result<Self, Failure> {
        let files = EarFiles::from_environment();
        let runtime = Runtime::load(&files.library)?;
        let smart_turn = SmartTurn::new(runtime.clone(), files.smart_turn.clone(), clock);
        Ok(Self {
            files,
            runtime,
            smart_turn,
        })
    }

    fn cut(self: Arc<Self>, settings: speech::Settings) -> Cut {
        let judges = Cutting::ForDelivery {
            cloud: false,
            smart_turn: true,
        };
        if settings.cutting == judges {
            self.smart_turn.prepare();
        }
        Cut {
            settings,
            tools: self,
        }
    }
}

impl Cut {
    fn silero(&self, channel: Channel) -> Result<Silero, Failure> {
        Silero::load(&self.tools.runtime, &self.tools.files.silero, channel)
    }
}

impl Hearing {
    async fn start(listener: &Listener, known: &Known, real_time: bool) -> Self {
        let (recognition, recognized) = recognition::start(listener.channel, listener.clock);
        let mut status = recognition.watch();
        recognition.choose(known.recognizer.clone(), known.service.clone());
        recognition.start();
        let _ = status.wait_for(|status| status.phase != Phase::Off).await;
        Self {
            recognition,
            recognized,
            conversation: real_time.then(|| setup::conversation(&listener.settings)),
            clock: listener.clock,
        }
    }

    async fn step(&mut self) -> Option<SpeechId> {
        let wake = self.wake();
        tokio::select! {
            Some(recognized) = self.recognized.recv() => self.heard(recognized),
            () = reached(self.clock, wake) => {
                self.converse(Event::Tick);
                None
            }
        }
    }

    fn wake(&self) -> Option<Time> {
        self.conversation.as_ref().and_then(Conversation::next_wake)
    }

    fn heard(&mut self, recognized: Recognized) -> Option<SpeechId> {
        tell(&recognized);
        let closed = match &recognized {
            Recognized::Closed { speech, .. } => Some(*speech),
            _ => None,
        };
        self.converse(Event::Recognized(recognized));
        closed
    }

    fn converse(&mut self, event: Event) {
        let Some(conversation) = &mut self.conversation else {
            return;
        };
        for effect in conversation.on_event(self.clock.now(), event) {
            match effect {
                Effect::Turn(told) if told.settled() => turn(&told),
                Effect::Holding(segments) => self.recognition.holding(segments),
                _ => {}
            }
        }
    }

    async fn closed(&mut self, segment: SegmentId) {
        while self.step().await != Some(SpeechId::Segment(segment)) {}
    }

    async fn finish(mut self) {
        let mut status = self.recognition.watch();
        self.recognition.stop(Stop::WhenFinished);
        let off = async {
            let _ = status.wait_for(|status| status.phase == Phase::Off).await;
        };
        tokio::pin!(off);
        loop {
            tokio::select! {
                _ = self.step() => {}
                () = &mut off => break,
            }
        }
        while let Ok(recognized) = self.recognized.try_recv() {
            self.heard(recognized);
        }
        while let Some(wake) = self.wake() {
            reached(self.clock, Some(wake)).await;
            self.converse(Event::Tick);
        }
        self.recognition.close().await;
    }
}

async fn reached(clock: Clock, wake: Option<Time>) {
    match wake {
        Some(wake) => sleep_until(clock.instant(wake).into()).await,
        None => std::future::pending().await,
    }
}
