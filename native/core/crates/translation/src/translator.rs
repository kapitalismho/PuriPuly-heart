use std::sync::Arc;

use puripuly_base::{Channel, ContextEntry, Failure, Text};
use tokio::sync::Semaphore;

use crate::body::Prepared;
use crate::http::HttpClients;
use crate::race::{Outcome, Racing, RouteOwner};
use crate::service::ServiceConfig;
use crate::{answer, body, failure, language};

const DEFAULT_CONCURRENCY: usize = 10;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub channel: Channel,
    pub source: Text,
    pub target_language: Arc<str>,
    pub context: Vec<ContextEntry>,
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
    http: HttpClients,
    report: Reporter,
    routes: Arc<RouteOwner>,
}

impl Translator {
    pub fn new(service: ServiceConfig, http: HttpClients, report: Reporter) -> Self {
        let routes = Arc::new(RouteOwner::new(service.plan()));
        Self {
            shared: Arc::new(Shared {
                service,
                http,
                report,
                routes,
            }),
            permits: Arc::new(Semaphore::new(DEFAULT_CONCURRENCY)),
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
        let attempt = move |endpoint| {
            let shared = Arc::clone(&shared);
            let prepared = Arc::clone(&prepared);
            async move { shared.attempt(endpoint, &prepared).await }
        };
        let routes = Arc::clone(&self.shared.routes);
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
            Outcome::Won { text, .. } => Ok(Answer { text: text.into() }),
            Outcome::Lost { failures, .. } if self.shared.service.plan().races() => {
                Err(failure::compound(failures))
            }
            Outcome::Lost { mut failures, .. } => Err(failures.remove(0)),
        }
    }
}

impl Shared {
    async fn attempt(&self, endpoint: usize, prepared: &Prepared) -> Result<String, Failure> {
        let provider = self.service.provider();
        let started = tokio::time::Instant::now();
        let result = async {
            let outgoing = body::outgoing(&self.service, endpoint, prepared)?;
            let incoming = self
                .http
                .exchange(outgoing)
                .await
                .map_err(|error| failure::transport(provider, "translate", &error))?;
            answer::read(&self.service, &incoming)
        }
        .await;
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
            source: Text {
                text: sample.into(),
                language: source_language.into(),
            },
            target_language: target_language.into(),
            context: Vec::new(),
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
