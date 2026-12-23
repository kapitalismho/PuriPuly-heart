use std::sync::{Arc, Mutex, PoisonError};

use puripuly_base::{Clock, Failure, FailureCategory, paths};
use puripuly_captions::{
    self as captions, CaptionsHandle, Command, Guide, GuideRequest, Guides, ReadingScheme,
    ReadingSpan,
};
use puripuly_control::runtime::{
    Configuration, DictionaryAction, Notice, Part, Runtime, Submission,
};
use puripuly_host::{self as host, Circumstances, Failures, Log, Severity};
use puripuly_readings::{self as readings, Annotation, Language, ReadingsHandle};
use puripuly_translation::{
    Answer, Disposition, HttpClients, KeyCheck, Reporter, Request, Secret, ServiceConfig,
    Translator,
};
use puripuly_vrchat::{self as vrchat, VrchatEvent, VrchatHandle};
use tokio::sync::{Semaphore, mpsc};

use crate::convert;
use crate::journal::Journal;
use crate::turns::{Listeners, Turns};

pub struct Parts {
    captions: CaptionsHandle,
    vrchat: VrchatHandle,
    readings: ReadingsHandle,
    turns: Turns,
    http: HttpClients,
    service: Mutex<Service>,
    report: Reporter,
}

struct Service {
    translator: Option<Translator>,
    concurrency: usize,
}

struct ReadingGuides(ReadingsHandle);

impl Guides for ReadingGuides {
    fn guide(&self, request: &GuideRequest) -> Guide {
        match self.0.annotate(&request.text, &request.language, &[]) {
            readings::Answer::Unreadable => Guide::None,
            readings::Answer::Later => Guide::Pending,
            readings::Answer::Now(annotation) => Guide::Ready(spans(&annotation)),
        }
    }
}

fn spans(annotation: &Annotation) -> Arc<[ReadingSpan]> {
    let span = |span: &readings::Span| ReadingSpan {
        start: span.start,
        end: span.end,
        text: span.text.to_string(),
        reading: span
            .reading
            .as_ref()
            .map(|reading| reading.text.to_string()),
        language: span
            .reading
            .as_ref()
            .map(|reading| reading.language.as_str().to_owned()),
        scheme: span.reading.as_ref().map(|reading| match reading.language {
            Language::Japanese => ReadingScheme::Furigana,
            Language::Chinese => ReadingScheme::Pinyin,
            Language::Korean => ReadingScheme::RevisedRomanization,
        }),
    };
    annotation.spans().iter().map(span).collect()
}

fn reporter(failures: Failures) -> Reporter {
    Arc::new(move |failure, disposition| {
        let disposition = match disposition {
            Disposition::Recovered => host::Disposition::Recovered,
            Disposition::Degraded => host::Disposition::Degraded,
        };
        failures.report_as(
            &failure,
            &Circumstances {
                severity: Severity::Warning,
                disposition,
                stage: Some("translate"),
                ..Circumstances::default()
            },
        );
    })
}

fn concurrency(configuration: &Configuration) -> usize {
    let limit = configuration
        .settings
        .intent
        .translation
        .concurrency_limit
        .max(1);
    usize::try_from(limit).map_or(Semaphore::MAX_PERMITS, |limit| {
        limit.min(Semaphore::MAX_PERMITS)
    })
}

impl Parts {
    pub fn start(
        configuration: &Configuration,
        failures: Failures,
        log: Log,
    ) -> (Self, mpsc::UnboundedReceiver<Notice>) {
        let settings = &*configuration.settings;
        let clock = Clock::default();
        let (notices, outbox) = mpsc::unbounded_channel();
        let http = HttpClients::new();
        let readings = ReadingsHandle::start(
            &paths::user_data().join("models"),
            http.outside().cloned().map_err(Failure::from),
        );
        readings.configure(convert::readings(settings), &settings.intent.ui.locale);
        let (captions, reports) = captions::start(captions::Setup::new(
            convert::captions(settings, configuration.translating),
            Arc::new(ReadingGuides(readings.clone())),
            clock,
        ));
        let (vrchat, events) =
            VrchatHandle::start(convert::connection(settings), convert::chatbox(settings));
        let turns = Turns::start(
            convert::speaking(settings, configuration.translating),
            clock,
            Listeners {
                journal: Journal::new(log),
                captions: captions.clone(),
                vrchat: vrchat.clone(),
                control: notices.clone(),
            },
        );
        tokio::spawn(tell_captions(captions.clone(), reports, notices.clone()));
        tokio::spawn(tell_vrchat(events, failures.clone(), notices.clone()));
        tokio::spawn(tell_readings(readings.clone(), captions.clone(), notices));
        let service = Mutex::new(Service {
            translator: None,
            concurrency: concurrency(configuration),
        });
        let report = reporter(failures);
        (
            Self {
                captions,
                vrchat,
                readings,
                turns,
                http,
                service,
                report,
            },
            outbox,
        )
    }

    fn service<T>(&self, change: impl FnOnce(&mut Service) -> T) -> T {
        change(&mut self.service.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

async fn tell_captions(
    captions: CaptionsHandle,
    mut reports: mpsc::UnboundedReceiver<captions::Report>,
    notices: mpsc::UnboundedSender<Notice>,
) {
    let mut status = captions.watch();
    loop {
        let notice = tokio::select! {
            report = reports.recv() => match report {
                Some(report) => Notice::CaptionsReport(report),
                None => return,
            },
            Ok(()) = status.changed() => Notice::Captions(status.borrow_and_update().clone()),
        };
        if notices.send(notice).is_err() {
            return;
        }
    }
}

async fn tell_vrchat(
    mut events: mpsc::UnboundedReceiver<VrchatEvent>,
    failures: Failures,
    notices: mpsc::UnboundedSender<Notice>,
) {
    while let Some(event) = events.recv().await {
        let notice = match event {
            VrchatEvent::Status(status) => Notice::Vrchat(*status),
            VrchatEvent::OscDisabled(disabled) => Notice::OscDisabled(disabled),
            VrchatEvent::Sent(turn) => Notice::ChatboxSent(Some(turn)),
            VrchatEvent::Failed(incident) => {
                failures.report_as(
                    &incident.failure,
                    &Circumstances {
                        severity: incident.severity,
                        disposition: incident.disposition,
                        stage: incident.stage,
                        ..Circumstances::default()
                    },
                );
                continue;
            }
            VrchatEvent::Control(_) | VrchatEvent::Muted(_) => continue,
        };
        if notices.send(notice).is_err() {
            return;
        }
    }
}

async fn tell_readings(
    readings: ReadingsHandle,
    captions: CaptionsHandle,
    notices: mpsc::UnboundedSender<Notice>,
) {
    let (mut changes, mut dictionary) = (readings.changes(), readings.dictionary());
    dictionary.mark_changed();
    loop {
        let notice = tokio::select! {
            changed = changes.changed() => match changed {
                Ok(()) => {
                    captions.guides_changed();
                    Notice::ReadingsChanged
                }
                Err(_) => return,
            },
            Ok(()) = dictionary.changed() => {
                Notice::Dictionary(dictionary.borrow_and_update().clone())
            }
        };
        if notices.send(notice).is_err() {
            return;
        }
    }
}

impl Runtime for Parts {
    async fn configure(&self, configuration: Configuration) -> Vec<Failure> {
        let settings = &*configuration.settings;
        let replaced = self.service(|service| {
            let limit = concurrency(&configuration);
            if std::mem::replace(&mut service.concurrency, limit) == limit {
                return None;
            }
            let translator = service.translator.take()?.with_concurrency(limit);
            Some(service.translator.insert(translator).clone())
        });
        if let Some(translator) = replaced {
            self.turns.limit(translator);
        }
        self.readings
            .configure(convert::readings(settings), &settings.intent.ui.locale);
        let captions = convert::captions(settings, configuration.translating);
        let _ = self.captions.command(Command::Configure(captions)).await;
        self.vrchat.configure_chatbox(convert::chatbox(settings));
        self.vrchat.connect(convert::connection(settings));
        self.turns
            .configure(convert::speaking(settings, configuration.translating));
        Vec::new()
    }

    async fn use_service(&self, service: Option<ServiceConfig>) -> Result<(), Failure> {
        let translator = self.service(|current| {
            current.translator = service.map(|service| {
                Translator::new(service, self.http.clone(), self.report.clone())
                    .with_concurrency(current.concurrency)
            });
            current.translator.clone()
        });
        self.turns.serve(translator).await;
        Ok(())
    }

    async fn probe(&self, request: Request) -> Result<Answer, Failure> {
        match self.service(|service| service.translator.clone()) {
            Some(translator) => translator.translate(request).await,
            None => Err(Failure::new(
                "translation",
                "probe",
                "translation_unavailable",
                FailureCategory::Unavailable,
            )),
        }
    }

    async fn verify(&self, check: KeyCheck, key: Secret) -> Result<(), Failure> {
        check.run(&key, &self.http).await
    }

    async fn submit_line(&self, text: &str) -> Submission {
        self.turns.submit(text).await
    }

    fn composing(&self, active: bool) {
        self.turns.composing(active);
    }

    async fn show_captions(&self, on: bool) -> captions::Status {
        let _ = self.captions.command(Command::Set(on)).await;
        self.captions.settled().await
    }

    async fn lock_captions(&self, locked: bool) -> Result<captions::Status, captions::Unavailable> {
        self.captions.command(Command::Lock(locked)).await
    }

    async fn recentre_captions(&self) {
        let _ = self.captions.command(Command::ResetWindow).await;
    }

    async fn calibrate(
        &self,
        edit: captions::CalibrationEdit,
    ) -> Result<captions::Status, captions::Unavailable> {
        self.captions.command(Command::Calibrate(edit)).await
    }

    fn annotate(&self, text: &Arc<str>, language: &str) -> readings::Answer {
        self.readings.annotate(text, language, &[])
    }

    async fn rediscover(&self) -> vrchat::Rediscovery {
        self.vrchat.rediscover().await
    }

    fn show_avatar(&self, state: vrchat::AvatarState) {
        self.vrchat.publish(state);
    }

    async fn dictionary(&self, action: DictionaryAction) -> Result<(), Failure> {
        match action {
            DictionaryAction::Download => self.readings.download().await,
            DictionaryAction::Delete => self.readings.delete().await,
        }
    }

    fn cancel_dictionary(&self) -> bool {
        self.readings.cancel()
    }

    fn check_dictionary(&self) {
        self.readings.refresh();
    }

    async fn close(&self, part: Part) -> Result<(), Failure> {
        match part {
            Part::Typing => self.vrchat.stop_typing(),
            Part::Captions => self.captions.close().await,
            Part::Readings => self.readings.close().await,
            Part::Conversation => self.turns.close().await,
            Part::Translation => self.service(|service| service.translator = None),
            Part::Vrchat => self.vrchat.close().await,
        }
        Ok(())
    }
}
