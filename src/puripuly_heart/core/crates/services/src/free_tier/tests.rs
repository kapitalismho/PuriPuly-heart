use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use puripuly_base::speech::Transcript;
use puripuly_base::{Failure, FailureCategory};
use puripuly_recognition::{Refusal, Speech};
use serde_json::json;
use tokio::sync::mpsc::unbounded_channel;

use super::*;
use crate::failure::failure;
use crate::samples::segment;
use crate::stand_in::Talk;

type Plan = Arc<Mutex<BTreeMap<&'static str, Option<Failure>>>>;
type Opened = Arc<Mutex<Vec<(&'static str, Secret)>>>;

struct Member {
    name: &'static str,
    key: Secret,
    plan: Plan,
    opened: Opened,
    commands: Arc<AtomicUsize>,
    told: UnboundedSender<UnboundedSender<News>>,
}

impl Service for Member {
    fn provider(&self) -> &str {
        self.name
    }

    fn terms(&self, _channel: Channel) -> Terms {
        Terms::default()
    }

    fn open(&self, _channel: Channel, _recognizer: Arc<Recognizer>, _clock: Clock) -> Session {
        self.opened
            .lock()
            .unwrap()
            .push((self.name, self.key.clone()));
        let planned = self.plan.lock().unwrap().get(self.name).cloned();
        let told = self.told.clone();
        Session::start(async move |mut orders, news| {
            match planned {
                Some(Some(failure)) => {
                    let _ = news.send(News::Lost(refusal(failure)));
                    return;
                }
                Some(None) => {
                    let _ = news.send(News::Ready(Manners::default()));
                }
                None => {}
            }
            let _ = told.send(news);
            while !matches!(orders.recv().await, None | Some(Order::Close)) {}
        })
    }

    fn open_command(
        &self,
        channel: Channel,
        recognizer: Arc<Recognizer>,
        clock: Clock,
        _words: Arc<[String]>,
    ) -> Session {
        self.commands.fetch_add(1, Ordering::SeqCst);
        self.open(channel, recognizer, clock)
    }
}

fn refusal(failure: Failure) -> Refusal {
    Refusal {
        failure,
        again: false,
        rest: None,
    }
}

fn failed(kind: &str) -> Failure {
    let (category, status) = match kind {
        "auth" => (FailureCategory::Authentication, Some(401)),
        "quota" => (FailureCategory::Quota, None),
        "busy" => (FailureCategory::RateLimit, Some(429)),
        "unpaid" => (FailureCategory::Unknown, Some(402)),
        _ => (FailureCategory::Connectivity, None),
    };
    let mut failure = failure("member", "receive", "failed", category);
    failure.id = kind.into();
    failure.status = status;
    failure
}

fn provider(name: &str) -> SttProvider {
    serde_json::from_value(json!(name)).unwrap()
}

struct House {
    tier: FreeTier,
    plan: Plan,
    opened: Opened,
    commands: Arc<AtomicUsize>,
    serving: UnboundedReceiver<UnboundedSender<News>>,
}

impl House {
    fn new(chosen: &[&str]) -> Self {
        let plan = Plan::default();
        let opened = Opened::default();
        let commands: Arc<AtomicUsize> = Arc::default();
        let (told, serving) = unbounded_channel();
        let build = |name: Name| -> Build {
            let (plan, opened, told) = (plan.clone(), opened.clone(), told.clone());
            let commands = commands.clone();
            Box::new(move |key| {
                Arc::new(Member {
                    name: name.provider(),
                    key,
                    plan: plan.clone(),
                    opened: opened.clone(),
                    commands: commands.clone(),
                    told: told.clone(),
                })
            })
        };
        let builds = Builds {
            scribe: build(Name::Scribe),
            gemini: build(Name::Gemini),
            deepgram: build(Name::Deepgram),
        };
        let chosen: Vec<_> = chosen.iter().map(|name| provider(name)).collect();
        Self {
            tier: FreeTier::new(&chosen, builds),
            plan,
            opened,
            commands,
            serving,
        }
    }

    fn key(&self, name: &str, key: &str) {
        self.tier.set_key(&provider(name), Some(Secret::new(key)));
    }

    fn plans(&self, name: &'static str, failure: Option<Failure>) {
        self.plan.lock().unwrap().insert(name, failure);
    }

    fn opened(&self) -> Vec<&'static str> {
        let opened = std::mem::take(&mut *self.opened.lock().unwrap());
        opened.into_iter().map(|(name, _)| name).collect()
    }

    fn out(&self) -> Vec<&'static str> {
        let inner = &self.tier.inner;
        let state = inner.state();
        let out = |name: &&Name| state.standing.is_out(**name);
        inner
            .chosen
            .iter()
            .filter(out)
            .map(|name| name.provider())
            .collect()
    }
}

#[tokio::test]
async fn a_key_refused_after_it_was_replaced_does_not_leave_the_new_one_out() {
    let mut house = House::new(&["elevenlabs_scribe"]);
    house.key("elevenlabs_scribe", "old");
    let mut talk = Talk::open(&house.tier, Channel::Peer);
    let member = house.serving.recv().await.unwrap();
    house.key("elevenlabs_scribe", " new ");
    member.send(News::Lost(refusal(failed("auth")))).unwrap();
    let _ = member.send(News::Released);
    let News::Lost(refusal) = talk.news().await else {
        panic!("the loss was not told");
    };
    assert!(refusal.again);
    assert!(house.out().is_empty());
    house.plans("elevenlabs_scribe", None);
    Talk::open(&house.tier, Channel::Peer).is_ready().await;
    let opened = house.opened.lock().unwrap();
    assert_eq!(opened.last().unwrap().1, Secret::new("new"));
}

#[tokio::test]
async fn talk_and_a_command_learn_from_each_other() {
    let house = House::new(&["elevenlabs_scribe", "gemini_transcribe"]);
    house.key("elevenlabs_scribe", "key");
    house.key("gemini_transcribe", "key");
    house.plans("elevenlabs_scribe", Some(failed("auth")));
    house.plans("gemini_transcribe", None);
    let News::Ready(manners) = Talk::open_command(&house.tier).news().await else {
        panic!("the second service is there");
    };
    assert_eq!(manners.member.as_deref(), Some("gemini_transcribe"));
    assert_eq!(house.opened(), ["elevenlabs_scribe", "gemini_transcribe"]);
    house.key("elevenlabs_scribe", "key");
    Talk::open(&house.tier, Channel::Own).is_ready().await;
    assert_eq!(house.opened(), ["gemini_transcribe"]);
    assert_eq!(house.commands.load(Ordering::SeqCst), 2);
    Talk::open_command(&house.tier).is_ready().await;
    assert_eq!(house.opened(), ["gemini_transcribe"]);
    assert_eq!(house.commands.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn an_unwanted_opening_does_not_go_on_to_the_next_service() {
    for order in [Order::Close, Order::Finish] {
        let mut house = House::new(&["elevenlabs_scribe", "gemini_transcribe"]);
        house.key("elevenlabs_scribe", "key");
        house.key("gemini_transcribe", "key");
        let mut talk = Talk::open(&house.tier, Channel::Peer);
        let member = house.serving.recv().await.unwrap();
        talk.order(order);
        tokio::task::yield_now().await;
        let _ = member.send(News::Lost(refusal(failed("network"))));
        let _ = member.send(News::Released);
        assert_eq!(talk.news().await, News::Released);
        assert_eq!(house.opened(), ["elevenlabs_scribe"]);
    }
}

#[tokio::test]
async fn a_segment_refused_for_its_key_leaves_the_service_out_before_the_session_ends() {
    for name in ["elevenlabs_scribe", "gemini_transcribe"] {
        let mut house = House::new(&[name, "deepgram"]);
        house.key(name, "key");
        house.key("deepgram", "key");
        house.plans(name, None);
        let mut talk = Talk::open(&house.tier, Channel::Peer);
        talk.is_ready().await;
        let member = house.serving.recv().await.unwrap();
        let closed = |outcome| News::Closed {
            speech: Speech::Segment(segment(1)),
            outcome,
            joined: Vec::new(),
        };
        let told = closed(Outcome::Final(Transcript::default()));
        member.send(told.clone()).unwrap();
        assert_eq!(talk.news().await, told);
        assert!(house.out().is_empty());
        let told = closed(Outcome::Failed(failed("quota")));
        member.send(told.clone()).unwrap();
        assert_eq!(talk.news().await, told);
        assert_eq!(house.out(), [name]);
        member.send(News::Lost(refusal(failed("quota")))).unwrap();
        let News::Lost(refusal) = talk.news().await else {
            panic!("the loss was not told");
        };
        assert!(refusal.again);
    }
}

#[tokio::test]
async fn the_last_word_names_every_service_that_failed() {
    let house = House::new(&["elevenlabs_scribe", "deepgram"]);
    house.key("gemini_transcribe", "key");
    house.plans("gemini_transcribe", None);
    house.key("elevenlabs_scribe", "key");
    house.key("elevenlabs_scribe", " ");
    let mut talk = Talk::open(&house.tier, Channel::Peer);
    let News::Lost(refusal) = talk.news().await else {
        panic!("no chosen service has a key");
    };
    assert_eq!(refusal.failure.category, FailureCategory::Configuration);
    house.key("elevenlabs_scribe", "key");
    house.key("deepgram", "key");
    house.plans("elevenlabs_scribe", Some(failed("auth")));
    house.plans("deepgram", Some(failed("busy")));
    let mut talk = Talk::open(&house.tier, Channel::Peer);
    let News::Lost(refusal) = talk.news().await else {
        panic!("both services refuse");
    };
    assert!(!refusal.again);
    assert_eq!(house.out(), ["elevenlabs_scribe"]);
    assert_eq!(refusal.failure.causes, [failed("auth"), failed("busy")]);
    let fields = &refusal.failure.fields;
    assert_eq!(fields["provider"], "rolling_free");
    assert_eq!(fields["recognition_cause"], "provider_not_ready");
    house.key("elevenlabs_scribe", "");
    let mut talk = Talk::open(&house.tier, Channel::Peer);
    let News::Lost(refusal) = talk.news().await else {
        panic!("the service left refuses");
    };
    assert_eq!(refusal.failure.causes, [failed("busy")]);
}

#[derive(Clone, Debug)]
struct World {
    standing: Standing,
    walk: Option<Walk>,
    trying: Option<Ticket>,
    serving: Option<Ticket>,
    keys: [u64; 3],
    keyed: [bool; 3],
    out: [bool; 3],
    tried: Vec<(Ticket, bool, bool)>,
}

const KINDS: [(&str, bool); 4] = [
    ("network", true),
    ("auth", false),
    ("unpaid", false),
    ("invalid", false),
];

impl World {
    fn refused(&mut self, ticket: Ticket, kind: &str) {
        let at = ticket.name as usize;
        self.out[at] |= kind == "auth" && self.keys[at] == ticket.key;
    }

    fn may(&self, name: Name) -> bool {
        self.keyed[name as usize] && !self.out[name as usize]
    }

    fn moves_on(&mut self) {
        let Some(walk) = &mut self.walk else { return };
        match self.standing.next(walk) {
            Step::Open(ticket) => {
                assert!(self.may(ticket.name), "{self:?}");
                assert_eq!(ticket.key, self.keys[ticket.name as usize]);
                let mut tried = self.tried.iter();
                assert!(
                    tried.all(|(tried, ..)| tried.name < ticket.name),
                    "{self:?}"
                );
                self.trying = Some(ticket);
            }
            Step::Stop(refusal) => {
                self.trying = None;
                let (mut hope, mut rests) = (false, false);
                for (ticket, again, unpaid) in &self.tried {
                    let current = self.keys[ticket.name as usize] == ticket.key;
                    let may = self.may(ticket.name);
                    hope |= may && (*again || *unpaid || !current);
                    rests |= may && *unpaid && current;
                }
                assert_eq!(refusal.again, hope, "{self:?}");
                assert_eq!(refusal.rest.is_some(), rests, "{self:?}");
                self.walk = None;
            }
        }
    }

    fn after(&self) -> Vec<Self> {
        let mut worlds = Vec::new();
        let mut one = |change: &dyn Fn(&mut Self)| {
            let mut world = self.clone();
            change(&mut world);
            for name in Name::IN_ORDER {
                assert_eq!(world.standing.is_out(name), world.out[name as usize]);
            }
            worlds.push(world);
        };
        for name in Name::IN_ORDER {
            let at = name as usize;
            if self.keys[at] < 2 {
                for configured in [true, false] {
                    one(&|world| {
                        world.standing.rekey(name, configured);
                        world.keys[at] += 1;
                        world.keyed[at] = configured;
                        world.out[at] = false;
                    });
                }
            }
        }
        if let Some(ticket) = self.trying {
            one(&|world| {
                world.trying = None;
                world.walk = None;
                world.serving = Some(ticket);
            });
            for (kind, again) in KINDS {
                one(&|world| {
                    world.refused(ticket, kind);
                    let told = Refusal {
                        again,
                        ..refusal(failed(kind))
                    };
                    let walk = world.walk.as_mut().unwrap();
                    world.standing.not_opened(walk, ticket, told);
                    let unpaid = kind == "unpaid" && ticket.name != Name::Scribe;
                    world.tried.push((ticket, again, unpaid));
                    world.moves_on();
                });
            }
        } else if let Some(ticket) = self.serving {
            for (kind, again) in KINDS {
                one(&|world| {
                    world.refused(ticket, kind);
                    let walk = Walk::among(&Name::IN_ORDER, true);
                    let told = Refusal {
                        again,
                        ..refusal(failed(kind))
                    };
                    let told = world.standing.lost(&walk, ticket, told);
                    let current = world.keys[ticket.name as usize] == ticket.key;
                    let moves = kind == "auth"
                        || !current
                        || kind == "unpaid" && ticket.name != Name::Scribe;
                    let another = Name::IN_ORDER.iter().any(|name| world.may(*name));
                    let out = world.out[ticket.name as usize];
                    let expected = again || (moves || out) && another;
                    assert_eq!(told.again, expected, "{world:?}");
                    world.serving = None;
                });
            }
        } else {
            one(&|world| {
                world.walk = Some(Walk::among(&Name::IN_ORDER, true));
                world.tried.clear();
                world.moves_on();
            });
        }
        worlds
    }
}

#[test]
fn no_order_of_refusals_and_new_keys_breaks_the_choice() {
    let mut known = HashSet::new();
    let mut ahead = std::collections::VecDeque::from([World {
        standing: Standing::default(),
        walk: None,
        trying: None,
        serving: None,
        keys: [0; 3],
        keyed: [false; 3],
        out: [false; 3],
        tried: Vec::new(),
    }]);
    let mut served = 0;
    while let Some(world) = ahead.pop_front() {
        served += usize::from(world.serving.is_some());
        for next in world.after() {
            if known.len() < 60_000 && known.insert(format!("{next:?}")) {
                ahead.push_back(next);
            }
        }
    }
    assert!(served > 1_000, "{served}");
}

#[test]
fn a_changing_language_leaves_deepgram_out() {
    let mut standing = Standing::default();
    for name in Name::IN_ORDER {
        standing.rekey(name, true);
    }
    for (chosen, known, first) in [
        (&[Name::Deepgram][..], true, Name::Deepgram),
        (&[Name::Deepgram], false, Name::Scribe),
        (&[Name::Gemini, Name::Deepgram], false, Name::Gemini),
    ] {
        let mut walk = Walk::among(chosen, known);
        let Step::Open(ticket) = standing.next(&mut walk) else {
            panic!("a service is there");
        };
        assert_eq!(ticket.name, first);
        let told = refusal(failed("network"));
        standing.not_opened(&mut walk, ticket, told);
        assert!(matches!(standing.next(&mut walk), Step::Stop(_)));
        let told = refusal(failed("auth"));
        assert!(!standing.lost(&walk, ticket, told).again);
    }
}
