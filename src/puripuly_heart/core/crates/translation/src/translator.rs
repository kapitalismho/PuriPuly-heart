use std::sync::Arc;
use std::time::Duration;

use puripuly_base::{Channel, ContextEntry, Failure, Text};
use puripuly_gemma::{Gemma, Prefix, Selection};
use tokio::sync::Semaphore;

use crate::answer::Read;
use crate::body::Prepared;
use crate::chatgpt::pool::Readiness;
use crate::chatgpt::{AccessTokens, Asked, ChatGpt, RESPONSES, wire};
use crate::http::exchange;
use crate::race::{self, Check, Outcome, Racing, RouteOwner, Routes};
use crate::service::{Provider, ServiceConfig};
use crate::{answer, body, failure, language};
use puripuly_network::HttpClients;

const DEFAULT_CONCURRENCY: usize = 10;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Final,
    Preview,
    Repair,
    Continuation,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Neighbours {
    pub parts: Arc<[Text]>,
    pub index: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub channel: Channel,
    pub kind: Kind,
    pub neighbours: Neighbours,
    pub source: Text,
    pub target_language: Arc<str>,
    pub context: Vec<ContextEntry>,
    pub speaker: Option<Arc<str>>,
    pub prompt: Option<Arc<str>>,
    pub participants: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    pub text: Arc<str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disposition {
    Recovered,
    Degraded,
}

pub type Reporter = Arc<dyn Fn(Failure, Disposition) + Send + Sync>;

#[derive(Clone)]
pub struct Translator {
    shared: Arc<Shared>,
    permits: Arc<Semaphore>,
}

struct Shared {
    service: ServiceConfig,
    way: Way,
    report: Reporter,
    routes: Arc<RouteOwner>,
}

enum Way {
    Web(HttpClients),
    Gemma(Gemma),
    ChatGpt(ChatGpt),
}

impl Translator {
    pub fn new(service: ServiceConfig, http: HttpClients, report: Reporter) -> Self {
        Self::over(Way::Web(http), service, report)
    }

    pub fn on_gemma(gemma: Gemma, report: Reporter) -> Self {
        let service = ServiceConfig::Gemma(gemma.selection().clone());
        Self::over(Way::Gemma(gemma), service, report)
    }

    pub fn on_chatgpt(http: HttpClients, tokens: Arc<dyn AccessTokens>, report: Reporter) -> Self {
        Self::on_chatgpt_at(RESPONSES, http, tokens, report)
    }

    pub(crate) fn on_chatgpt_at(
        url: &str,
        http: HttpClients,
        tokens: Arc<dyn AccessTokens>,
        report: Reporter,
    ) -> Self {
        let chatgpt = ChatGpt::new(url, http, tokens, Arc::clone(&report));
        Self::over(Way::ChatGpt(chatgpt), ServiceConfig::ChatGpt, report)
    }

    pub fn keep_ready(&self, readiness: Readiness) {
        if let Way::ChatGpt(chatgpt) = &self.shared.way {
            chatgpt.keep(readiness);
        } else if readiness == Readiness::Active
            && let Some(check) = self.shared.routes.change(Routes::begin_check)
        {
            let shared = Arc::clone(&self.shared);
            tokio::spawn(async move { shared.check_first_route(check).await });
        }
    }

    fn over(way: Way, service: ServiceConfig, report: Reporter) -> Self {
        let routes = Arc::new(RouteOwner::new(service.plan()));
        Self {
            shared: Arc::new(Shared {
                service,
                way,
                report,
                routes,
            }),
            permits: Arc::new(Semaphore::new(DEFAULT_CONCURRENCY)),
        }
    }

    pub fn insists(&self) -> bool {
        self.shared.service.provider() == Provider::IndexTranslate
    }

    pub fn preview_slots(&self) -> Option<usize> {
        match &self.shared.service {
            ServiceConfig::Gemma(selection) => Some(selection.slots()),
            _ => None,
        }
    }

    pub fn with_concurrency(self, limit: usize) -> Self {
        Self {
            permits: Arc::new(Semaphore::new(limit)),
            ..self
        }
    }

    pub async fn translate(&self, request: Request) -> Result<Answer, Failure> {
        let prepared = Arc::new(Prepared::new(&self.shared.service, request)?);
        let queued = tokio::time::Instant::now();
        let permit = Arc::clone(&self.permits)
            .acquire_owned()
            .await
            .expect("the semaphore is never closed");
        let started = tokio::time::Instant::now();
        let shared = Arc::clone(&self.shared);
        let mut routes = Arc::clone(&self.shared.routes);
        let mut asked = None;
        if let (Way::ChatGpt(chatgpt), Prepared::Chat { system, user }) = (&shared.way, &*prepared)
        {
            let exchanges = chatgpt.ask(wire::question(system, user)).await?;
            if !exchanges.twice {
                routes = Arc::new(RouteOwner::new(race::IN_TURN));
            }
            asked = Some(Arc::new(exchanges));
        }
        let attempt = move |endpoint| {
            let shared = Arc::clone(&shared);
            let prepared = Arc::clone(&prepared);
            let asked = asked.clone();
            async move { shared.attempt(endpoint, &prepared, asked.as_deref()).await }
        };
        let report = Arc::clone(&self.shared.report);
        let outcome = Racing::start(routes, permit, report, attempt)
            .finish()
            .await;
        log::info!(
            "[LlmLatency] request_end provider={} status={} request_ms={} queue_ms={} attempts={}",
            self.shared.service.provider().label(),
            if matches!(outcome, Outcome::Won { .. }) {
                "success"
            } else {
                "error"
            },
            started.elapsed().as_millis(),
            (started - queued).as_millis(),
            outcome.attempts(),
        );
        match outcome {
            Outcome::Won {
                text, first_route, ..
            } => {
                if self.shared.service.provider() == Provider::IndexTranslate {
                    let model = self.shared.service.model(usize::from(!first_route));
                    log::info!("[Index] winner={model} fallback={}", !first_route);
                    if !first_route {
                        log::warn!("[Index] 35B fallback to {model}");
                    }
                }
                Ok(Answer { text: text.into() })
            }
            Outcome::Lost { failures, .. } if self.shared.service.plan().races() => {
                Err(failure::compound(failures))
            }
            Outcome::Lost { mut failures, .. } => Err(failures.remove(0)),
        }
    }
}

impl Shared {
    async fn check_first_route(&self, check: Check) {
        let window = Duration::from_millis(self.service.plan().trial_window());
        let asked = tokio::time::timeout(window, self.attempt(0, &Prepared::Check, None)).await;
        let answered = matches!(asked, Ok(Ok(_)));
        log::info!("[LLM] first route checked answered={answered}");
        self.routes
            .change(|routes, now| routes.check_ended(now, check, answered));
    }

    async fn over_the_web(
        &self,
        http: &HttpClients,
        endpoint: usize,
        prepared: &Prepared,
    ) -> Result<Read, Failure> {
        let outgoing = body::outgoing(&self.service, endpoint, prepared)?;
        let incoming = exchange(http, outgoing)
            .await
            .map_err(|error| failure::transport(self.service.provider(), "translate", &error))?;
        answer::read(&self.service, &incoming)
    }

    async fn attempt(
        &self,
        endpoint: usize,
        prepared: &Prepared,
        asked: Option<&Asked>,
    ) -> Result<String, Failure> {
        let provider = self.service.provider();
        let started = tokio::time::Instant::now();
        let result = match (&self.way, prepared) {
            (
                Way::Gemma(gemma),
                Prepared::Gemma {
                    prefix,
                    user,
                    completion,
                },
            ) => gemma
                .translate(prefix.clone(), user.clone(), *completion)
                .await
                .map(|reply| Read::from(&*reply)),
            (Way::Web(http), prepared) => self.over_the_web(http, endpoint, prepared).await,
            (Way::ChatGpt(chatgpt), _) => {
                chatgpt
                    .answer(asked.expect("the question was asked before the race"))
                    .await
            }
            (Way::Gemma(_), _) => unreachable!("prepared for another service"),
        };
        let (status, usage) = match &result {
            Ok(answer) => ("success", answer.usage.as_str()),
            Err(failure) => (failure.code.as_str(), ""),
        };
        log::info!(
            "[LlmLatency] attempt_end endpoint={endpoint} provider={} model={} status={status} attempt_ms={}{usage}",
            provider.label(),
            self.service.model(endpoint),
            started.elapsed().as_millis(),
        );
        result
            .map(|answer| answer.text)
            .map_err(|failure| failure.with("credential_source", self.service.credential_source()))
    }
}

pub fn gemma_prefix(request: &Request) -> Result<Arc<Prefix>, Failure> {
    let service = ServiceConfig::Gemma(Selection::cpu());
    match Prepared::new(&service, request.clone())? {
        Prepared::Gemma { prefix, .. } => Ok(prefix),
        _ => unreachable!("prepared for another service"),
    }
}

impl Request {
    pub fn probe(source_language: &str, target_language: &str) -> Option<Self> {
        let (code, source) = language::supported(source_language)?;
        let sample = SAMPLES.iter().find(|(language, _)| *language == code)?.1;
        let prompt = format!(
            "Translate from {source} to {}. Return only the translation.",
            language::name(target_language)
        );
        Some(Self {
            channel: Channel::Own,
            kind: Kind::Final,
            neighbours: Neighbours::default(),
            source: Text {
                text: sample.into(),
                language: source_language.into(),
            },
            target_language: target_language.into(),
            context: Vec::new(),
            speaker: None,
            prompt: Some(prompt.into()),
            participants: None,
        })
    }
}

const SAMPLES: [(&str, &str); 35] = [
    ("ar", "لحظة واحدة، سأحضر كوبًا من الماء."),
    ("bg", "Един момент, ще донеса чаша вода."),
    ("ca", "Un moment, aniré a buscar un got d'aigua."),
    ("cs", "Moment, přinesu si sklenici vody."),
    ("da", "Et øjeblik, jeg henter et glas vand."),
    ("de", "Einen Moment, ich hole ein Glas Wasser."),
    ("el", "Μια στιγμή, θα φέρω ένα ποτήρι νερό."),
    ("en", "One moment, I'll get a glass of water."),
    ("es", "Un momento, voy a buscar un vaso de agua."),
    ("et", "Üks hetk, toon klaasi vett."),
    ("fi", "Hetkinen, haen lasin vettä."),
    ("fr", "Un instant, je vais chercher un verre d'eau."),
    ("hi", "एक पल, मैं एक गिलास पानी लेकर आता हूँ।"),
    ("hu", "Egy pillanat, hozok egy pohár vizet."),
    ("id", "Sebentar, saya akan mengambil segelas air."),
    ("it", "Un momento, vado a prendere un bicchiere d'acqua."),
    ("ja", "ちょっと待って、水を一杯取ってきます。"),
    ("ko", "잠깐만요, 물 한 잔 가져올게요."),
    ("lt", "Akimirką, atsinešiu stiklinę vandens."),
    ("lv", "Vienu mirkli, atnesīšu glāzi ūdens."),
    ("ms", "Sebentar, saya akan mengambil segelas air."),
    ("nl", "Een moment, ik haal een glas water."),
    ("no", "Et øyeblikk, jeg henter et glass vann."),
    ("pl", "Chwileczkę, przyniosę szklankę wody."),
    ("pt", "Um momento, vou buscar um copo de água."),
    ("ro", "O clipă, aduc un pahar cu apă."),
    ("ru", "Подождите, я принесу стакан воды."),
    ("sk", "Moment, prinesiem si pohár vody."),
    ("sv", "Ett ögonblick, jag hämtar ett glas vatten."),
    ("th", "รอสักครู่ ฉันจะไปเอาน้ำมาสักแก้ว"),
    ("tr", "Bir dakika, bir bardak su alacağım."),
    ("uk", "Зачекайте, я принесу склянку води."),
    ("vi", "Chờ một chút, tôi sẽ lấy một cốc nước."),
    ("zh-CN", "等一下，我去拿杯水。"),
    ("zh-TW", "等一下，我去拿杯水。"),
];
