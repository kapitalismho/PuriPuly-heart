use puripuly_control::schedule::{
    Author, Base, Effect, End, Event, KeepId, KeyId, KeyStore, Lane, OpId, Resource, Save,
    Schedule, SessionId, Submission, Verdict, Work,
};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
struct Op {
    kind: String,
    stage: String,
    asked: bool,
    saved: i64,
    verdict: String,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Visible {
    ops: Vec<Op>,
    revision: i64,
    writer: i64,
}

#[derive(Default)]
struct World {
    schedule: Schedule,
    looked: [u64; 2],
    ops: Vec<Op>,
    writer: i64,
    keeps: u64,
}

impl State<World> for Visible {
    fn from_driver(world: &World) -> Result<Self> {
        Ok(Self {
            ops: world.ops.clone(),
            revision: world.schedule.revision() as i64,
            writer: world.writer,
        })
    }
}

fn verdict(verdict: Verdict) -> &'static str {
    match verdict {
        Verdict::Ran => "ran",
        Verdict::Applied => "applied",
        Verdict::Degraded => "degraded",
        Verdict::Unverified => "unverified",
        Verdict::Declined => "declined",
        Verdict::Conflict => "conflict",
        Verdict::KeyRefused => "refused",
        Verdict::Overtaken => "replaced",
        Verdict::KeyNotStored => "key not stored",
        Verdict::NotSaved { key_lost: false } => "not saved",
        Verdict::NotSaved { key_lost: true } => "key lost",
        Verdict::Cancelled => "cancelled",
        Verdict::Interrupted => "interrupted",
    }
}

impl World {
    fn send(&mut self, event: Event) {
        let before = self.schedule.revision();
        if matches!(event, Event::Saved { .. } | Event::Kept { .. }) {
            self.writer = 0;
        }
        for effect in self.schedule.on_event(event) {
            let (id, stage) = match effect {
                Effect::Run(id) => (id, "run"),
                Effect::StoreKey(id) => (id, "key"),
                Effect::CheckKey(id) => (id, "prove"),
                Effect::Save(id) => {
                    self.writer = id.0 as i64;
                    (id, "save")
                }
                Effect::Keep(keep) => {
                    self.writer = -(keep.0 as i64);
                    continue;
                }
                Effect::RestoreKey(id) => (id, "restore"),
                Effect::Activate(id) => (id, "start"),
                Effect::Verify(id) => (id, "check"),
                Effect::Stop(id) => {
                    self.ops[id.0 as usize - 1].asked = true;
                    continue;
                }
                Effect::Settle {
                    op: id,
                    verdict: end,
                    saved,
                } => {
                    let op = &mut self.ops[id.0 as usize - 1];
                    op.stage = if op.stage == "done" {
                        "answered twice"
                    } else {
                        "done"
                    }
                    .to_owned();
                    op.asked = false;
                    op.saved = saved.unwrap_or(0) as i64;
                    op.verdict = verdict(end).to_owned();
                    continue;
                }
            };
            let op = &mut self.ops[id.0 as usize - 1];
            let revision = self.schedule.revision();
            if stage == "start" && revision > before {
                op.saved = revision as i64;
            }
            op.stage = stage.to_owned();
            op.asked = false;
        }
        for (index, op) in self.ops.iter_mut().enumerate() {
            if self.schedule.waits_to_save(OpId(index as u64 + 1)) {
                op.stage = "file".to_owned();
                op.asked = false;
            }
        }
    }

    fn keep(&mut self) {
        self.keeps += 1;
        self.send(Event::KeepAsked(KeepId(self.keeps)));
    }

    fn keep_answered(&mut self, ok: bool) {
        let keep = KeepId(self.writer.unsigned_abs());
        let visible = false;
        let save = if ok {
            Save::Done { visible }
        } else {
            Save::Failed
        };
        self.send(Event::Kept { keep, save });
    }

    fn submit(&mut self, by: u64, kind: String) {
        let change = |key: bool, settings| Work::Change {
            key: key.then_some(KeyId(0)),
            settings,
        };
        let translation = |on| Lane::Switch {
            resource: Resource::Translation,
            on,
        };
        let (lane, work) = match kind.as_str() {
            "edit" => (Lane::Ordered, change(false, true)),
            "key" => (Lane::Ordered, change(true, true)),
            "bare" => (Lane::Ordered, change(true, false)),
            "line" => (Lane::Line, Work::Run),
            "on" => (translation(true), Work::Run),
            "off" => (translation(false), Work::Run),
            "locale" => (Lane::Aside, change(false, true)),
            "listen" => (
                Lane::Switch {
                    resource: Resource::Listen,
                    on: true,
                },
                change(false, true),
            ),
            "hush" => (
                Lane::Switch {
                    resource: Resource::Listen,
                    on: false,
                },
                Work::Run,
            ),
            _ => (Lane::Free, Work::Run),
        };
        let base = if kind == "edit" {
            Base::Seen(self.looked[by as usize - 1])
        } else {
            Base::Any
        };
        self.ops.push(Op {
            kind,
            stage: "waiting".to_owned(),
            asked: false,
            saved: 0,
            verdict: String::new(),
        });
        let op = OpId(self.ops.len() as u64);
        let author = Author::Session(SessionId(by));
        self.send(Event::Submitted(Submission {
            op,
            lane,
            base,
            author,
            work,
        }));
    }

    fn key_kept(&mut self, id: u64, key: KeyStore) {
        self.send(Event::KeyStored { op: OpId(id), key });
    }

    fn unchanged(&mut self, id: u64) {
        let op = OpId(id);
        self.send(if self.ops[id as usize - 1].stage == "key" {
            let key = KeyStore::Unchanged;
            Event::KeyStored { op, key }
        } else {
            let save = Save::Unchanged;
            Event::Saved { op, save }
        });
    }

    fn answer(&mut self, id: u64, ok: bool) {
        let op = OpId(id);
        let asked = &mut self.ops[id as usize - 1];
        let event = match asked.stage.as_str() {
            "prove" if ok => {
                asked.stage = "proven".to_owned();
                let end = End::Completed;
                Event::Ended { op, end }
            }
            "key" if ok => {
                let key = KeyStore::Changed;
                Event::KeyStored { op, key }
            }
            "key" => {
                let key = KeyStore::Failed;
                Event::KeyStored { op, key }
            }
            "save" if ok => Event::Saved {
                op,
                save: Save::Done {
                    visible: asked.kind != "key",
                },
            },
            "save" => Event::Saved {
                op,
                save: Save::Failed,
            },
            "restore" => Event::KeyRestored { op, ok },
            _ => Event::Ended {
                op,
                end: match asked.kind.as_str() {
                    _ if ok => End::Completed,
                    "key" | "listen" if ["prove", "check"].contains(&&*asked.stage) => End::Failed,
                    _ => End::Degraded,
                },
            },
        };
        self.send(event);
    }

    fn look(&mut self, by: u64) {
        self.looked[by as usize - 1] = self.schedule.ledger().revision();
    }
}

impl Driver for World {
    type State = Visible;

    fn config() -> Config {
        Config {
            state: &["c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init => {
                *self = Self::default();
                self.look(1);
                self.look(2);
            },
            submitOf(by: u64, kind: String) => self.submit(by, kind),
            answer(id: u64, ok: bool) => self.answer(id, ok),
            unchanged(id: u64) => self.unchanged(id),
            anotherKeyIsKept(id: u64) => self.key_kept(id, KeyStore::AnotherKept),
            keyChangedOutside(id: u64) => self.key_kept(id, KeyStore::Overtaken),
            giveUp(id: u64) => self.send(Event::Ended { op: OpId(id), end: End::Stopped }),
            cancel(id: u64) => self.send(Event::CancelAsked(OpId(id))),
            look(by: u64) => self.look(by),
            keepAsked => self.keep(),
            keepAnswered(ok: bool) => self.keep_answered(ok),
            changeElsewhere => self.send(Event::Changed { author: Author::Core, visible: true }),
            shutDown => self.send(Event::Frozen),
        })
    }
}

#[quint_run(spec = "spec/commands.qnt", max_samples = 400, max_steps = 30)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec() -> impl Driver {
    World::default()
}

#[quint_run(
    spec = "spec/commands.qnt",
    step = "crowdedStep",
    max_samples = 400,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec_when_commands_meet() -> impl Driver {
    World::default()
}

#[quint_run(
    spec = "spec/commands.qnt",
    step = "keyStep",
    max_samples = 400,
    max_steps = 30
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec_when_keys_replace_each_other() -> impl Driver {
    World::default()
}
