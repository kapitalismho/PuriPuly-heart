use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use puripuly_base::{Channel, ContextEntry, Failure, FailureCategory, Text, Time};
use puripuly_messages::Message;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::{Map, Value, json};
use tokio::sync::Semaphore;

use crate::alibaba::{self, Region};
use crate::body::{self, Prepared};
use crate::extension::{Extension, Extensions, secret_key};
use crate::failure::{self, category_text};
use crate::http::Outgoing;
use crate::race::{self, Effect, Outcome, Racing, RouteOwner, Routes, Runner};
use crate::service::{
    CompatibleServer, IndexModel, OpenRouterKey, OpenRouterModel, Provider, ServiceConfig,
};
use crate::translator::{Disposition, Kind, Neighbours, Reporter, Request, gemma_prefix};
use crate::verify::{KeyCheck, verification_message};
use crate::{answer, context, language, prompt};
use puripuly_network::{Answer, Secret, TransportError};

mod chatgpt;

const KEY: &str = "test-key";
const TRANSPORT_ERRORS: [TransportError; 5] = [
    TransportError::Timeout,
    TransportError::Network,
    TransportError::Tls,
    TransportError::Proxy,
    TransportError::Misconfigured("invalid_proxy_configuration"),
];

fn values(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/translation")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn list(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}

fn text(value: &Value) -> &str {
    value.as_str().unwrap()
}

fn key() -> Secret {
    Secret::new(KEY)
}

fn service(name: &str) -> ServiceConfig {
    let own = |model| ServiceConfig::OpenRouter {
        key: OpenRouterKey::Own(key()),
        model,
    };
    let managed = |model| ServiceConfig::OpenRouter {
        key: OpenRouterKey::Managed {
            key: key(),
            user: Some("installation-user".into()),
        },
        model,
    };
    match name {
        "index" => ServiceConfig::IndexTranslate(IndexModel::Large),
        "index_small" => ServiceConfig::IndexTranslate(IndexModel::Small),
        "gemma_managed" => managed(OpenRouterModel::Gemma),
        "gemma" => own(OpenRouterModel::Gemma),
        "gemma_korea" => own(OpenRouterModel::GemmaKorea),
        "deepseek_managed" | "deepseek_managed_china" => managed(OpenRouterModel::DeepSeek),
        "deepseek_openrouter" => own(OpenRouterModel::DeepSeek),
        "deepseek" => ServiceConfig::DeepSeek {
            api_key: key(),
            model: "deepseek-flash".into(),
        },
        "luna_openrouter" => own(OpenRouterModel::Gpt6Luna),
        "luna" => ServiceConfig::OpenAi { api_key: key() },
        "qwen" => ServiceConfig::Qwen {
            api_key: key(),
            model: "qwen3.8-flash".into(),
            base_url: alibaba::shared_base_url(Region::Beijing),
        },
        "compatible" => ServiceConfig::Compatible(
            CompatibleServer::new(
                "http://127.0.0.1:11434/v1",
                "llama3.1:8b",
                Some("  "),
                Map::from_iter([
                    ("reasoning_effort".to_owned(), json!("none")),
                    ("temperature".to_owned(), json!(0.6)),
                ]),
            )
            .unwrap(),
        ),
        "compatible_with_key" => {
            let Value::Object(extra_body) = json!({
                "reasoning_effort": "none",
                "temperature": 0.6,
                "top_k": 40,
                "min_p": 1e-05,
                "options": {"num_ctx": 4096, "stop": ["\n", "끝"], "draft": null, "scale": 1e16},
            }) else {
                unreachable!()
            };
            ServiceConfig::Compatible(
                CompatibleServer::new(
                    "http://192.168.0.2:8000/v1/",
                    "사용자 모델",
                    Some(KEY),
                    extra_body,
                )
                .unwrap(),
            )
        }
        other => panic!("{other}"),
    }
}

fn endpoints(name: &str) -> &'static [usize] {
    match name {
        "gemma_managed" | "gemma" | "gemma_korea" => &[0, 1, 2],
        "deepseek_managed" | "deepseek_managed_china" | "deepseek_openrouter" => &[0, 0, 1, 2],
        "index" => &[0, 1, 1],
        "luna_openrouter" => &[0, 0, 1],
        "compatible" | "compatible_with_key" => &[0],
        _ => &[0, 0],
    }
}

fn channel(value: &Value) -> Channel {
    if value == "peer" {
        Channel::Peer
    } else {
        Channel::Own
    }
}

fn kind(name: &str) -> Kind {
    match name {
        "final" => Kind::Final,
        "preview" => Kind::Preview,
        "repair" => Kind::Repair,
        "continuation" => Kind::Continuation,
        other => panic!("{other}"),
    }
}

fn request(value: &Value) -> Request {
    let line = |value: &Value| Text {
        text: text(&value["text"]).into(),
        language: text(&value["language"]).into(),
    };
    Request {
        channel: channel(&value["channel"]),
        kind: value["kind"].as_str().map_or(Kind::Final, kind),
        neighbours: Neighbours {
            parts: value["neighbours"]
                .as_array()
                .into_iter()
                .flatten()
                .map(line)
                .collect(),
            index: value["segment"].as_u64().unwrap_or_default() as usize,
        },
        source: Text {
            text: text(&value["text"]).into(),
            language: text(&value["source"]).into(),
        },
        target_language: text(&value["target"]).into(),
        context: list(&value["context"])
            .iter()
            .map(|entry| ContextEntry {
                channel: channel(&entry["channel"]),
                origin: text(&entry["origin"]).into(),
                source: line(entry),
                translations: list(&entry["translations"]).iter().map(line).collect(),
                at: Time(0),
            })
            .collect(),
        speaker: None,
        prompt: value["prompt"].as_str().map(Into::into),
        participants: value["participants"].as_u64().map(|people| people as u32),
    }
}

fn seen(outgoing: &Outgoing) -> Value {
    let mut headers: Vec<(String, String)> = outgoing
        .headers
        .iter()
        .filter(|(name, _)| *name != "user-agent")
        .map(|(name, value)| (name.to_string(), value.to_str().unwrap().to_owned()))
        .collect();
    headers.sort();
    json!({
        "method": outgoing.method.as_str(),
        "url": outgoing.url.as_str(),
        "headers": headers,
        "body": String::from_utf8(outgoing.body.clone()).unwrap(),
    })
}

fn expected(sent: &Value) -> Value {
    let mut sent = sent.clone();
    let headers = sent["headers"].as_array_mut().unwrap();
    headers.retain(|header| header[0] != "accept");
    let fragment = text(&sent["url"]).to_owned();
    sent["url"] = fragment.split('#').next().unwrap().into();
    sent
}

#[test]
fn every_service_is_asked_exactly_as_python_asks_it() {
    let values = values("requests.json");
    let mut compared = 0;
    for case in list(&values["sent"]) {
        let (name, input) = (text(&case["service"]), text(&case["case"]));
        let service = service(name);
        let prepared = Prepared::new(&service, request(&values["requests"][input])).unwrap();
        let agent = body::outgoing(&service, 0, &prepared)
            .unwrap()
            .headers
            .get("user-agent")
            .cloned();
        assert_eq!(
            agent.is_some_and(|agent| agent == "PuriPulyHeart"),
            name.starts_with("index")
        );
        let mut ours: Vec<Value> = endpoints(name)
            .iter()
            .map(|endpoint| seen(&body::outgoing(&service, *endpoint, &prepared).unwrap()))
            .collect();
        ours.sort_by(|left, right| text(&left["body"]).cmp(text(&right["body"])));
        let theirs: Vec<Value> = list(&case["sent"]).iter().map(expected).collect();
        assert_eq!(ours.len(), theirs.len(), "{name}: {input}");
        for (ours, theirs) in ours.iter().zip(&theirs) {
            assert_eq!(ours, theirs, "{name}: {input}");
            compared += 1;
        }
    }
    assert!(compared > 150, "{compared}");
}

#[test]
fn the_large_index_model_is_checked_as_python_checks_it() {
    let asked = body::outgoing(&service("index"), 0, &Prepared::Check).unwrap();
    assert_eq!(seen(&asked), expected(&values("requests.json")["check"]));
}

#[test]
fn prompts_are_rendered_as_python_renders_them() {
    for case in list(&values("prompts.json")) {
        let rendered = prompt::render(
            case["prompt"].as_str(),
            case["luna"] == true,
            &prompt::Asked {
                channel: channel(&case["channel"]),
                kind: kind(text(&case["kind"])),
                neighbours: case["neighbours"] == true,
                source: text(&case["source"]),
                target: text(&case["target"]),
            },
        );
        assert_eq!(rendered.unwrap(), text(&case["rendered"]), "{case:#}");
    }
}

#[test]
fn gemma_gets_the_prompt_python_gives_it() {
    for case in list(&values("../gemma/prompts.json")) {
        let prefix = gemma_prefix(&Request {
            channel: channel(&case["channel"]),
            kind: Kind::Final,
            neighbours: Neighbours::default(),
            source: Text {
                text: "".into(),
                language: text(&case["source"]).into(),
            },
            target_language: text(&case["target"]).into(),
            context: Vec::new(),
            speaker: None,
            prompt: case["prompt"].as_str().map(Arc::from),
            participants: None,
        });
        let system = prefix.ok().map(|prefix| prefix.system.clone());
        assert_eq!(system.as_deref(), case["system"].as_str(), "{case:#}");
    }
}

#[test]
fn a_probe_asks_what_python_asks() {
    for case in list(&values("requests.json")["probes"]) {
        let probe = Request::probe(text(&case["source"]), text(&case["target"]));
        assert_eq!(
            probe.as_ref().map(|probe| &*probe.source.text),
            case["text"].as_str(),
            "{case}"
        );
        assert_eq!(
            probe.and_then(|probe| probe.prompt).as_deref(),
            case["prompt"].as_str(),
            "{case}"
        );
    }
}

fn incoming(answer: &Value) -> Answer {
    let headers = answer["headers"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(name, value)| {
            let value = HeaderValue::from_str(text(value)).unwrap();
            (HeaderName::try_from(name.as_str()).unwrap(), value)
        });
    let body = match &answer["body"] {
        Value::String(body) => body.clone().into_bytes(),
        body => serde_json::from_value(body.clone()).unwrap(),
    };
    Answer {
        status: answer["status"].as_u64().unwrap() as u16,
        headers: HeaderMap::from_iter(headers),
        body,
    }
}

fn facts(failure: &Failure) -> Value {
    json!({
        "code": failure.code,
        "category": category_text(failure.category),
        "status": failure.status,
        "retry_after_ms": failure.retry_after_ms,
    })
}

fn told(failure: &Failure) -> Value {
    let Message { id, values, .. } = failure::message(failure);
    let mut told = facts(failure);
    told["message"] = json!({"id": id, "values": values});
    told["causes"] = failure.causes.iter().map(facts).collect();
    told
}

fn end(name: &str, results: Vec<Result<String, Failure>>) -> Value {
    let mut failures = Vec::new();
    for result in results {
        match result {
            Ok(text) => return json!({"text": text}),
            Err(failure) => failures.push(failure),
        }
    }
    match endpoints(name).len() {
        1 => told(&failures[0]),
        _ => told(&failure::compound(failures)),
    }
}

#[test]
fn answers_and_refusals_mean_what_they_mean_in_python() {
    let values = values("responses.json");
    for case in list(&values["answers"]) {
        let (name, answers) = (text(&case["service"]), list(&case["answers"]));
        let service = service(name);
        let results = (0..case["requests"].as_u64().unwrap() as usize)
            .map(|index| {
                let incoming = incoming(&answers[index.min(answers.len() - 1)]);
                answer::read(&service, &incoming).map(|answer| answer.text)
            })
            .collect();
        assert_eq!(end(name, results), case["result"], "{case:#}");
    }
    for case in list(&values["errors"]) {
        let name = text(&case["service"]);
        let error = TRANSPORT_ERRORS
            .into_iter()
            .find(|error| error.reason() == case["error"])
            .unwrap();
        let failure = failure::transport(service(name).provider(), "translate", &error);
        let count = case["requests"].as_u64().unwrap() as usize;
        assert_eq!(
            end(name, vec![Err(failure); count]),
            case["result"],
            "{case:#}"
        );
    }
}

const HOUR: Duration = Duration::from_millis(race::OTHER_ROUTE_STAYS);

async fn on_the_other_route() -> (Arc<RouteOwner>, Arc<Semaphore>) {
    let owner = Arc::new(RouteOwner::new(race::TWO_ROUTES));
    owner.change(|routes, now| routes.moved_to(now, 1));
    tokio::time::sleep(HOUR).await;
    (owner, Arc::new(Semaphore::new(1)))
}

fn route(owner: &RouteOwner) -> usize {
    owner.change(|routes, _| routes.current())
}

fn nobody_hears() -> Reporter {
    Arc::new(|failure, disposition| panic!("{disposition:?} {failure}"))
}

async fn usual_is_slower(endpoint: usize) -> Result<String, Failure> {
    let (after, text) = if endpoint == 0 {
        (500, "usual")
    } else {
        (100, "other")
    };
    tokio::time::sleep(Duration::from_millis(after)).await;
    Ok(text.to_owned())
}

#[tokio::test(start_paused = true)]
async fn a_trial_goes_on_after_the_answer_and_brings_the_usual_route_back() {
    let (owner, permits) = on_the_other_route().await;
    let permit = Arc::clone(&permits).acquire_owned().await.unwrap();
    let racing = Racing::start(Arc::clone(&owner), permit, nobody_hears(), usual_is_slower);
    let Outcome::Won { text, .. } = racing.finish().await else {
        panic!("somebody answers")
    };
    assert_eq!(text, "other");
    assert_eq!((route(&owner), permits.available_permits()), (1, 0));
    tokio::time::sleep(Duration::from_millis(450)).await;
    assert_eq!((route(&owner), permits.available_permits()), (0, 1));
}

#[tokio::test(start_paused = true)]
async fn a_caller_that_leaves_ends_the_trial_and_lets_the_next_line_try_again() {
    let (owner, permits) = on_the_other_route().await;
    let permit = Arc::clone(&permits).acquire_owned().await.unwrap();
    let racing =
        Racing::start(Arc::clone(&owner), permit, nobody_hears(), usual_is_slower).finish();
    assert!(
        tokio::time::timeout(Duration::from_millis(50), racing)
            .await
            .is_err()
    );
    assert_eq!((route(&owner), permits.available_permits()), (1, 1));
    let effects = owner.change(Routes::begin).1;
    assert!(effects.contains(&Effect::Start {
        runner: Runner::Trial,
        endpoint: 0
    }));
}

type Told = Vec<(String, Disposition)>;

async fn race_of(requests: &'static [(u64, &str)], leaves_after: u64) -> (Value, Told) {
    let (owner, permits) = on_the_other_route().await;
    let permit = Arc::clone(&permits).acquire_owned().await.unwrap();
    let told = Arc::new(Mutex::new(Told::new()));
    let report: Reporter = Arc::new({
        let told = Arc::clone(&told);
        move |failure, disposition| told.lock().unwrap().push((failure.code, disposition))
    });
    let started = AtomicUsize::new(0);
    let attempt = move |_| {
        let (after, result) = requests[started.fetch_add(1, Ordering::Relaxed)];
        async move {
            tokio::time::sleep(Duration::from_millis(after)).await;
            match result {
                "ok" => Ok(result.to_owned()),
                code => Err(Failure::new(
                    "test",
                    "translate",
                    code,
                    FailureCategory::Unavailable,
                )),
            }
        }
    };
    let racing = Racing::start(owner, permit, report, attempt).finish();
    let end = match tokio::time::timeout(Duration::from_millis(leaves_after), racing).await {
        Ok(Outcome::Won { text, .. }) => json!(text),
        Ok(Outcome::Lost { failures, .. }) => {
            failures.into_iter().map(|failure| failure.code).collect()
        }
        Err(_) => Value::Null,
    };
    tokio::time::sleep(Duration::from_secs(60)).await;
    let told = std::mem::take(&mut *told.lock().unwrap());
    (end, told)
}

#[tokio::test(start_paused = true)]
async fn every_failure_is_either_the_result_or_told_once() {
    const STAYS: u64 = 10_000;
    type Case = (
        &'static [(u64, &'static str)],
        u64,
        Value,
        &'static [&'static str],
        Disposition,
    );
    let cases: [Case; 7] = [
        (
            &[(STAYS, "ok"), (2_000, "ok"), (2_000, "ok")],
            STAYS,
            json!("ok"),
            &[],
            Disposition::Recovered,
        ),
        (
            &[(STAYS, "ok"), (2_000, "first"), (2_000, "second")],
            STAYS,
            json!(["provider.timeout", "first", "second"]),
            &[],
            Disposition::Recovered,
        ),
        (
            &[(20, "trial"), (10, "first"), (90, "ok")],
            STAYS,
            json!("ok"),
            &["trial", "first"],
            Disposition::Recovered,
        ),
        (
            &[(500, "trial"), (100, "ok")],
            STAYS,
            json!("ok"),
            &["trial"],
            Disposition::Recovered,
        ),
        (
            &[(20, "trial"), (1_420, "first"), (100, "ok")],
            STAYS,
            json!("ok"),
            &["trial", "first"],
            Disposition::Recovered,
        ),
        (
            &[(20, "trial"), (1_600, "first"), (100, "ok")],
            STAYS,
            json!("ok"),
            &["trial"],
            Disposition::Recovered,
        ),
        (
            &[(20, "trial"), (10, "first"), (900, "ok")],
            50,
            Value::Null,
            &["trial", "first"],
            Disposition::Degraded,
        ),
    ];
    for (requests, leaves_after, end, told, disposition) in cases {
        let told = told
            .iter()
            .map(|code| ((*code).to_owned(), disposition))
            .collect();
        assert_eq!(
            race_of(requests, leaves_after).await,
            (end, told),
            "{requests:?}"
        );
    }
}

fn exchange(extension: Extension, secrets: BTreeMap<String, Secret>) -> Result<Outgoing, Failure> {
    let service = ServiceConfig::Extension {
        extension: Arc::new(extension),
        secrets,
    };
    let input = request(&json!({
        "channel": "self",
        "text": "안녕 \"x\" & ~*",
        "source": "ko",
        "target": "en",
        "context": [],
        "prompt": null,
        "participants": null,
    }));
    body::outgoing(&service, 0, &Prepared::new(&service, input)?)
}

#[test]
fn extensions_are_read_asked_and_heard_as_in_python() {
    let values = values("extensions.json");
    let secrets = BTreeMap::from([("api".to_owned(), key())]);
    let documents = list(&values["documents"]);
    for case in documents {
        match Extension::parse(&case["document"]) {
            Err(reason) => assert_eq!(reason, case["refused"], "{case:#}"),
            Ok(extension) => {
                assert_eq!(case["refused"], Value::Null, "{case:#}");
                assert_eq!(extension.fingerprint(), case["fingerprint"], "{case:#}");
                let outgoing = exchange(extension, secrets.clone()).unwrap();
                assert_eq!(seen(&outgoing), expected(&case["sent"]), "{case:#}");
            }
        }
    }
    let extension = |index: usize| Extension::parse(&documents[index]["document"]).unwrap();
    for case in list(&values["answers"]) {
        let service = ServiceConfig::Extension {
            extension: Arc::new(extension(case["document"].as_u64().unwrap() as usize)),
            secrets: secrets.clone(),
        };
        let result = match answer::read(&service, &incoming(case)) {
            Ok(answer) => json!({"text": answer.text}),
            Err(failure) => told(&failure),
        };
        assert_eq!(result, case["result"], "{case:#}");
    }
    for (name, result) in values["errors"].as_object().unwrap() {
        let error = TRANSPORT_ERRORS
            .into_iter()
            .find(|error| error.reason() == name)
            .unwrap();
        let failure = failure::transport(Provider::Extension, "translate", &error);
        assert_eq!(&told(&failure), result, "{name}");
    }
    let missing = exchange(extension(0), BTreeMap::new()).unwrap_err();
    assert_eq!(
        told(&missing)["category"],
        values["missing_secret"]["category"]
    );
    assert_eq!(
        told(&missing)["message"],
        values["missing_secret"]["message"]
    );
    assert_eq!(
        secret_key("sample.one", "a%b"),
        "http_extension.sample%2Eone.a%25b"
    );
}

#[test]
fn the_example_of_an_extension_works() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../docs/http-extensions/examples/mymemory.json");
    let document = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let extension = Extension::parse(&document).unwrap();
    assert_eq!(extension.id, "mymemory");
    let outgoing = exchange(extension.clone(), BTreeMap::new()).unwrap();
    assert_eq!(outgoing.method.as_str(), "POST");
    assert_eq!(
        outgoing.url.as_str(),
        "https://api.mymemory.translated.net/get"
    );
    assert_eq!(
        outgoing.headers["content-type"],
        "application/x-www-form-urlencoded"
    );
    let fields: BTreeMap<_, _> = url::form_urlencoded::parse(&outgoing.body)
        .into_owned()
        .collect();
    let expected = [("q", "안녕 \"x\" & ~*"), ("langpair", "ko|en"), ("mt", "1")];
    let expected = expected.map(|(name, value)| (name.to_owned(), value.to_owned()));
    assert_eq!(fields, BTreeMap::from(expected));
    let service = ServiceConfig::Extension {
        extension: Arc::new(extension),
        secrets: BTreeMap::new(),
    };
    let body = json!({"responseData": {"translatedText": "Hello"}});
    let said = json!({"status": 200, "headers": {}, "body": body.to_string()});
    let answer = answer::read(&service, &incoming(&said)).unwrap();
    assert_eq!(answer.text, "Hello");
}

#[test]
fn an_extension_folder_is_read_as_in_python() {
    let case = &values("extensions.json")["folder"];
    let directory =
        std::env::temp_dir().join(format!("puripuly-extensions-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    for (name, document) in case["files"].as_object().unwrap() {
        std::fs::write(directory.join(name), document.to_string()).unwrap();
    }
    let extensions = Extensions::load(&directory);
    std::fs::remove_dir_all(&directory).unwrap();
    let extensions = extensions.unwrap();
    let loaded: Vec<&str> = extensions
        .loaded
        .iter()
        .map(|extension| extension.id.as_str())
        .collect();
    let folder = format!("{}{}", directory.display(), std::path::MAIN_SEPARATOR);
    let refused: Vec<Value> = extensions
        .refused
        .iter()
        .map(|refused| {
            json!({
                "file": refused.path.file_name().unwrap().to_str(),
                "reason": refused.reason.replace(&folder, ""),
            })
        })
        .collect();
    assert_eq!(json!(loaded), case["loaded"]);
    assert_eq!(json!(refused), case["refused"]);
}

#[test]
fn keys_are_checked_as_python_checks_them() {
    for case in list(&values("verifications.json")) {
        let qwen = |region| KeyCheck::Qwen {
            base_url: alibaba::shared_base_url(region),
            model: "qwen3.8-flash".into(),
        };
        let check = match text(&case["provider"]) {
            "openrouter" => KeyCheck::OpenRouter,
            "openai" => KeyCheck::OpenAi,
            "deepseek" => KeyCheck::DeepSeek,
            "alibaba_beijing" => qwen(Region::Beijing),
            _ => qwen(Region::Singapore),
        };
        let told = |result: Result<(), Failure>| match result {
            Ok(()) => json!({"verified": true}),
            Err(failure) => json!({
                "verified": false,
                "message": verification_message(&failure).id,
                "category": category_text(failure.category),
                "code": failure.code,
                "status": failure.status,
            }),
        };
        assert_eq!(
            seen(&check.outgoing(&key()).unwrap()),
            expected(&case["sent"][0]),
            "{case:#}"
        );
        for answer in list(&case["answers"]) {
            let incoming = Answer {
                status: answer["status"].as_u64().unwrap() as u16,
                headers: HeaderMap::new(),
                body: b"{\"data\":{}}".to_vec(),
            };
            assert_eq!(
                told(check.read(&incoming)),
                answer["result"],
                "{check:?} {answer}"
            );
        }
        for error in list(&case["errors"]) {
            let kind = TRANSPORT_ERRORS
                .into_iter()
                .find(|kind| kind.reason() == error["error"])
                .unwrap();
            assert_eq!(
                told(Err(check.unreachable(kind))),
                error["result"],
                "{check:?} {error}"
            );
        }
    }
}

#[test]
fn addresses_and_languages_are_read_as_in_python() {
    let values = values("connections.json");
    for case in list(&values["base_urls"]) {
        let url = CompatibleServer::normalize_base_url(text(&case[0])).ok();
        assert_eq!(json!(url), case[1], "{case}");
    }
    for case in list(&values["api_hosts"]) {
        for (name, region) in [
            ("beijing", Region::Beijing),
            ("singapore", Region::Singapore),
        ] {
            let host = alibaba::normalize_api_host(text(&case[0]), region).ok();
            assert_eq!(json!(host), case[1][name], "{case} {name}");
        }
    }
    for case in list(&values["extra_fields"]) {
        let extra = Map::from_iter([(text(&case[0]).to_owned(), json!(1))]);
        let server = CompatibleServer::new("http://host", "model", None, extra);
        assert_eq!(json!(server.is_ok()), case[1], "{case}");
    }
    for (code, name) in values["languages"].as_object().unwrap() {
        assert_eq!(language::name(code), name, "{code}");
    }
}

#[test]
fn the_context_names_who_speaks_now() {
    let entry = ContextEntry {
        channel: Channel::Peer,
        origin: "peer 1".into(),
        source: Text {
            text: "same words".into(),
            language: "en".into(),
        },
        translations: Vec::new(),
        at: Time::ZERO,
    };
    let with = |entries: &[ContextEntry], speaker| {
        let mut context = context::render(entries, "ko");
        context::add_speaker(&mut context, speaker);
        context
    };
    assert_eq!(with(&[], Some("peer 1")), "Current speaker: peer 1");
    assert_eq!(
        with(std::slice::from_ref(&entry), Some("peer 2")),
        "- [peer 1] \"same words\"\nCurrent speaker: peer 2"
    );
    assert_eq!(with(&[entry], None), "- [peer 1] \"same words\"");
}
