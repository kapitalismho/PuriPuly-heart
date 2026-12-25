use std::sync::PoisonError;

use futures_util::{SinkExt, StreamExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, watch};
use tokio_tungstenite::accept_hdr_async;
use tokio_tungstenite::tungstenite::Message as Frame;
use tokio_tungstenite::tungstenite::handshake::server;

use super::*;
use crate::HttpClients;
use crate::chatgpt::pool::Readiness;
use crate::chatgpt::{Access, AccessToken, AccessTokens, NoToken, RESPONSES};
use crate::translator::Translator;

struct Tokens {
    generation: watch::Sender<u64>,
    refusal: Option<NoToken>,
}

#[derive(Default)]
struct Heard {
    tokens: Vec<String>,
    messages: Vec<(usize, String)>,
    echoed: usize,
    open: usize,
    ready: usize,
}

struct Service {
    scripts: Vec<Value>,
    heard: Mutex<Heard>,
    go_on: Notify,
}

impl Tokens {
    fn new(refusal: Option<NoToken>) -> Arc<Self> {
        Arc::new(Self {
            generation: watch::Sender::new(1),
            refusal,
        })
    }
}

impl AccessTokens for Tokens {
    fn access(&self) -> Access<'_> {
        let generation = *self.generation.borrow();
        let token = match &self.refusal {
            Some(refusal) => Err(refusal.clone()),
            None => Ok(AccessToken {
                secret: Secret::new(format!("token {generation}")),
                generation,
            }),
        };
        Box::pin(std::future::ready(token))
    }

    fn refused(&self, generation: u64) {
        self.generation.send_if_modified(|current| {
            let same = *current == generation;
            *current += u64::from(same);
            same
        });
    }

    fn generation(&self) -> watch::Receiver<u64> {
        self.generation.subscribe()
    }
}

impl Service {
    async fn start(scripts: Vec<Value>) -> (Arc<Self>, String) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}/v1/responses", listener.local_addr().unwrap());
        let service = Arc::new(Self {
            scripts,
            heard: Mutex::default(),
            go_on: Notify::new(),
        });
        let serving = Arc::clone(&service);
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(Arc::clone(&serving).serve(stream));
            }
        });
        (service, url)
    }

    fn heard<T>(&self, look: impl FnOnce(&mut Heard) -> T) -> T {
        look(&mut self.heard.lock().unwrap_or_else(PoisonError::into_inner))
    }

    async fn serve(self: Arc<Self>, stream: TcpStream) {
        let mut number = 0;
        let greeting = |request: &server::Request, response: server::Response| {
            let token = request.headers()["authorization"].to_str().unwrap();
            number = self.heard(|heard| {
                heard.tokens.push(token.to_owned());
                heard.tokens.len() - 1
            });
            let script = &self.scripts[number.min(self.scripts.len() - 1)];
            match script["refused"].as_u64() {
                None => Ok(response),
                Some(status) => {
                    let mut refusal = server::ErrorResponse::new(None);
                    *refusal.status_mut() = (status as u16).try_into().unwrap();
                    Err(refusal)
                }
            }
        };
        let Ok(mut socket) = accept_hdr_async(stream, greeting).await else {
            return;
        };
        self.heard(|heard| heard.open += 1);
        let _ = socket.send(Frame::Ping(Default::default())).await;
        while let Some(Ok(frame)) = socket.next().await {
            let message = match frame {
                Frame::Text(message) => message,
                Frame::Ping(_) => continue,
                Frame::Pong(_) => {
                    self.heard(|heard| heard.ready += 1);
                    continue;
                }
                _ => break,
            };
            self.heard(|heard| heard.messages.push((number, message.to_string())));
            let script = &self.scripts[number.min(self.scripts.len() - 1)];
            if script["silent"] == true {
                std::future::pending::<()>().await;
            }
            if script["slow"] == true {
                let echoing = async { while socket.next().await.is_some() {} };
                let _ = tokio::time::timeout(Duration::from_millis(50), echoing).await;
                self.heard(|heard| heard.echoed += 1);
                self.go_on.notified().await;
            }
            let frames = list(&script["frames"]);
            for frame in frames {
                let _ = socket.send(Frame::text(text(frame))).await;
            }
            if !frames.iter().any(|frame| text(frame).contains("completed")) {
                break;
            }
        }
        self.heard(|heard| heard.open -= 1);
    }

    async fn until(&self, what: &str, reached: impl Fn(&Heard) -> bool) {
        for _ in 0..3000 {
            if self.heard(|heard| reached(heard)) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!(
            "{what}: {:?}",
            self.heard(|heard| (heard.open, heard.tokens.len()))
        );
    }
}

fn plain() -> Request {
    request(&values("requests.json")["requests"]["plain"])
}

fn session_failure(name: &Value) -> Option<NoToken> {
    let values = values("chatgpt.json");
    let case = list(&values["session"])
        .iter()
        .find(|case| case["name"] == *name)?;
    let category = match text(&case["category"]) {
        "auth" => FailureCategory::Authentication,
        "network" => FailureCategory::Connectivity,
        other => panic!("{other}"),
    };
    let code = format!("chatgpt_{}", text(&case["code"]));
    let mut failure = Failure::new("chatgpt_session", "refresh_request", &code, category);
    failure.status = case["status"].as_u64().map(|status| status as u16);
    Some(if case["sign_in"] == true {
        NoToken::SignInRequired(failure)
    } else {
        NoToken::Unavailable(failure)
    })
}

#[test]
fn the_chatgpt_plan_is_asked_exactly_as_python_asks_it() {
    let requests = &values("requests.json")["requests"];
    let values = values("chatgpt.json");
    for case in list(&values["sent"]) {
        let input = text(&case["case"]);
        let prepared = Prepared::new(&ServiceConfig::ChatGpt, request(&requests[input])).unwrap();
        let Prepared::Chat { system, user } = &prepared else {
            panic!("a chat service")
        };
        let ours = crate::chatgpt::wire::question(system, user);
        assert_eq!(ours, text(&case["messages"][0]), "{input}");
        assert_eq!(RESPONSES, text(&case["opened"][0]["url"]));
    }
}

#[tokio::test]
async fn the_chatgpt_plan_answers_and_refuses_as_in_python() {
    let values = values("chatgpt.json");
    for case in list(&values["answers"]) {
        let scripts = list(&case["connections"]).to_vec();
        let refusal = session_failure(&scripts[0]["session"]);
        let sign_in = matches!(refusal, Some(NoToken::SignInRequired(_)));
        let (service, url) = Service::start(scripts).await;
        let translator = Translator::on_chatgpt_at(
            &url,
            HttpClients::new(),
            Tokens::new(refusal),
            Arc::new(|_, _| ()),
        );
        let result = match translator.translate(plain()).await {
            Ok(answer) => json!({"text": &*answer.text}),
            Err(failure) => told(&failure),
        };
        if sign_in {
            assert_eq!(result["message"]["id"], "provider.chatgpt.reauth_required");
            assert_eq!(result["code"], case["result"]["code"]);
            continue;
        }
        assert_eq!(result, case["result"], "{case:#}");
        let seen = service.heard(|heard| json!([heard.tokens, heard.messages.len()]));
        assert_eq!(seen, json!([case["tokens"], case["asked"]]), "{case:#}");
    }
}

#[tokio::test]
async fn warm_connections_are_asked_together_and_follow_the_readiness_and_the_sign_in() {
    let answered = values("chatgpt.json")["answers"][0]["connections"][0].clone();
    let (service, url) = Service::start(vec![answered]).await;
    let tokens = Tokens::new(None);
    let translator = Translator::on_chatgpt_at(
        &url,
        HttpClients::new(),
        Arc::clone(&tokens) as Arc<dyn AccessTokens>,
        nobody_hears(),
    );
    translator.keep_ready(Readiness::Active);
    service
        .until("six are ready", |heard| heard.ready == 6)
        .await;
    translator.translate(plain()).await.unwrap();
    service
        .until("two were asked", |heard| heard.messages.len() == 2)
        .await;
    service.heard(|heard| {
        let numbers: Vec<usize> = heard.messages.iter().map(|(number, _)| *number).collect();
        assert_ne!(numbers[0], numbers[1]);
        assert_eq!(heard.tokens.len(), 6);
    });
    translator.keep_ready(Readiness::Standby);
    service.until("one is left", |heard| heard.open == 1).await;
    tokens.refused(1);
    service
        .until("the new token is used", |heard| {
            heard.open == 1
                && heard
                    .tokens
                    .last()
                    .is_some_and(|token| token == "Bearer token 2")
        })
        .await;
    translator.translate(plain()).await.unwrap();
    translator.keep_ready(Readiness::Resting);
    service
        .until("nothing is left", |heard| heard.open == 0)
        .await;
    assert_eq!(service.heard(|heard| heard.tokens.len()), 7);
}

async fn six_warm(scripts: Vec<Value>) -> (Arc<Service>, Translator) {
    let (service, url) = Service::start(scripts).await;
    let translator =
        Translator::on_chatgpt_at(&url, HttpClients::new(), Tokens::new(None), nobody_hears());
    translator.keep_ready(Readiness::Active);
    service
        .until("six are ready", |heard| heard.ready == 6)
        .await;
    (service, translator)
}

async fn let_time_pass(seconds: u64) {
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(seconds)).await;
    tokio::time::resume();
}

#[tokio::test]
async fn a_line_that_meets_silence_is_asked_again_on_new_connections() {
    let answered = values("chatgpt.json")["answers"][0]["connections"][0].clone();
    let mut scripts = vec![json!({"silent": true}); 6];
    scripts.push(answered);
    let (service, translator) = six_warm(scripts).await;
    let asking = async {
        service
            .until("two were asked", |heard| heard.messages.len() == 2)
            .await;
        let_time_pass(11).await;
    };
    let (answer, ()) = tokio::join!(translator.translate(plain()), asking);
    answer.unwrap();
    translator.translate(plain()).await.unwrap();
    service.heard(|heard| {
        let later = heard.messages.iter().skip(2);
        let numbers: Vec<usize> = later.map(|(number, _)| *number).collect();
        assert!(numbers.iter().all(|number| *number >= 6), "{numbers:?}");
    });
}

#[tokio::test]
async fn a_slow_answer_on_a_living_connection_is_waited_for() {
    let mut slow = values("chatgpt.json")["answers"][0]["connections"][0].clone();
    slow["slow"] = json!(true);
    let (service, translator) = six_warm(vec![slow]).await;
    let asking = async {
        service.until("both live", |heard| heard.echoed == 2).await;
        let_time_pass(11).await;
        service.go_on.notify_one();
        service.go_on.notify_waiters();
    };
    let (answer, ()) = tokio::join!(translator.translate(plain()), asking);
    answer.unwrap();
    assert_eq!(service.heard(|heard| heard.messages.len()), 2);
}

#[tokio::test]
async fn idle_connections_are_replaced_after_the_computer_slept() {
    let answered = values("chatgpt.json")["answers"][0]["connections"][0].clone();
    let (service, _translator) = six_warm(vec![answered]).await;
    let_time_pass(31).await;
    service
        .until("six new ones", |heard| {
            heard.tokens.len() == 12 && heard.open == 6
        })
        .await;
}

#[tokio::test]
async fn a_line_right_after_a_sleep_is_asked_on_new_connections() {
    let answered = values("chatgpt.json")["answers"][0]["connections"][0].clone();
    let (service, translator) = six_warm(vec![answered]).await;
    let ((), answer) = tokio::join!(let_time_pass(31), translator.translate(plain()));
    answer.unwrap();
    service.heard(|heard| {
        let numbers: Vec<usize> = heard.messages.iter().map(|(number, _)| *number).collect();
        assert!(!numbers.is_empty());
        assert!(numbers.iter().all(|number| *number >= 6), "{numbers:?}");
    });
}
