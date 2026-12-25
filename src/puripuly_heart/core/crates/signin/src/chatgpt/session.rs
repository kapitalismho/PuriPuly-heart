use puripuly_base::Failure;
use puripuly_secrets::Secret;
use puripuly_translation::chatgpt::{AccessToken, NoToken};

use super::failure::{self, Phase};
use super::{ACCOUNT, CLIENT_ID, REFRESH_TOKEN};

const RENEWED_BEFORE_END: u64 = 300_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Account {
    pub client_id: Secret,
    pub refresh: Secret,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tokens {
    pub access: Secret,
    pub refresh: Secret,
    pub ends_at: u64,
}

pub struct Grant {
    pub client_id: Secret,
    pub account: Secret,
    pub tokens: Tokens,
}

#[derive(Debug)]
pub enum Renewal {
    Granted(Tokens),
    Ended(Failure),
    ScopeMissing(Failure),
    Failed(Failure),
}

#[derive(Debug)]
pub enum Event {
    Wanted { now: u64 },
    Found(Option<Account>),
    Unreadable(Failure),
    Renewed(Renewal),
    Kept,
    NotKept(Failure),
    SignedIn(Tokens),
    SignOut,
    Refused { generation: u64 },
}

#[derive(Debug)]
pub enum Effect {
    Read,
    Renew(Account),
    StopRenewing,
    Keep(Secret),
    Remove { unstored: Option<Secret> },
    Report(Failure),
    Answer(Result<AccessToken, NoToken>),
}

#[derive(Clone, Debug, Default, PartialEq)]
enum Step {
    #[default]
    Idle,
    Reading {
        now: u64,
    },
    Renewing {
        refresh: Secret,
    },
    Keeping {
        tokens: Tokens,
        before: Secret,
    },
    KeepingAgain {
        account: Account,
        now: u64,
    },
    Checking {
        refused: Secret,
        failure: Failure,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Unstored {
    refresh: Secret,
    stored: Secret,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Session {
    tokens: Option<Tokens>,
    unstored: Option<Unstored>,
    generation: u64,
    signed_out: bool,
    step: Step,
}

impl Grant {
    pub fn parts(&self) -> [(&'static str, Option<Secret>); 4] {
        [
            (REFRESH_TOKEN, None),
            (CLIENT_ID, Some(self.client_id.clone())),
            (ACCOUNT, Some(self.account.clone())),
            (REFRESH_TOKEN, Some(self.tokens.refresh.clone())),
        ]
    }
}

impl Session {
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn on_event(&mut self, event: Event) -> Vec<Effect> {
        match event {
            Event::Wanted { now } => self.wanted(now),
            Event::Found(account) => self.found(account),
            Event::Unreadable(failure) => match std::mem::take(&mut self.step) {
                Step::Reading { now } if self.is_fresh(now) => self.hand_out(),
                _ => self.answer(Err(NoToken::Unavailable(failure))),
            },
            Event::Renewed(renewal) => self.renewed(renewal),
            Event::Kept => {
                self.unstored = None;
                self.after_keeping()
            }
            Event::NotKept(failure) => self.not_kept(failure),
            Event::SignedIn(tokens) => {
                self.signed_out = false;
                self.unstored = None;
                let mut effects = self.stop();
                effects.extend(self.hold(tokens));
                effects
            }
            Event::SignOut => {
                let mut effects = self.stop();
                effects.push(Effect::Remove {
                    unstored: self.unstored.take().map(|unstored| unstored.refresh),
                });
                self.forget();
                effects.extend(self.answer(Err(signed_out())));
                effects
            }
            Event::Refused { generation } => {
                if generation == self.generation {
                    self.tokens = None;
                }
                Vec::new()
            }
        }
    }

    fn wanted(&mut self, now: u64) -> Vec<Effect> {
        if self.signed_out {
            return self.answer(Err(signed_out()));
        }
        if self.step != Step::Idle {
            return Vec::new();
        }
        if self.unstored.is_none() && self.is_fresh(now) {
            return self.hand_out();
        }
        self.step = Step::Reading { now };
        vec![Effect::Read]
    }

    fn found(&mut self, account: Option<Account>) -> Vec<Effect> {
        match (std::mem::take(&mut self.step), account) {
            (Step::Reading { now }, Some(account)) => match self.unstored.take() {
                Some(unstored) if unstored.stored == account.refresh => {
                    let refresh = unstored.refresh.clone();
                    self.step = Step::KeepingAgain {
                        account: Account {
                            refresh: refresh.clone(),
                            ..account
                        },
                        now,
                    };
                    self.unstored = Some(unstored);
                    vec![Effect::Keep(refresh)]
                }
                _ => self.use_or_renew(account, now),
            },
            (Step::Reading { .. }, None) => {
                self.unstored = None;
                self.answer(Err(signed_out()))
            }
            (Step::Checking { refused, .. }, Some(account)) if account.refresh != refused => {
                self.renew(account)
            }
            (Step::Checking { failure, .. }, _) => {
                self.forget();
                let mut effects = vec![Effect::Remove { unstored: None }];
                effects.extend(self.answer(Err(NoToken::SignInRequired(failure))));
                effects
            }
            _ => Vec::new(),
        }
    }

    fn renewed(&mut self, renewal: Renewal) -> Vec<Effect> {
        let Step::Renewing { refresh } = std::mem::take(&mut self.step) else {
            return Vec::new();
        };
        match renewal {
            Renewal::Granted(tokens) if tokens.refresh == refresh => self.hold(tokens),
            Renewal::Granted(tokens) => {
                let keep = Effect::Keep(tokens.refresh.clone());
                self.step = Step::Keeping {
                    tokens,
                    before: refresh,
                };
                vec![keep]
            }
            Renewal::Ended(failure) => {
                self.unstored = None;
                self.step = Step::Checking {
                    refused: refresh,
                    failure,
                };
                vec![Effect::Read]
            }
            Renewal::ScopeMissing(failure) => self.answer(Err(NoToken::SignInRequired(failure))),
            Renewal::Failed(failure) => self.answer(Err(NoToken::Unavailable(failure))),
        }
    }

    fn not_kept(&mut self, failure: Failure) -> Vec<Effect> {
        let mut effects = Vec::new();
        if let Step::Keeping { tokens, before } = &self.step {
            let refresh = tokens.refresh.clone();
            let stored = match self.unstored.take() {
                Some(earlier) => earlier.stored,
                None => {
                    effects.push(Effect::Report(failure));
                    before.clone()
                }
            };
            self.unstored = Some(Unstored { refresh, stored });
        }
        effects.extend(self.after_keeping());
        effects
    }

    fn after_keeping(&mut self) -> Vec<Effect> {
        match std::mem::take(&mut self.step) {
            Step::Keeping { tokens, .. } => self.hold(tokens),
            Step::KeepingAgain { account, now } => self.use_or_renew(account, now),
            _ => Vec::new(),
        }
    }

    fn use_or_renew(&mut self, account: Account, now: u64) -> Vec<Effect> {
        if self.is_fresh(now) {
            self.hand_out()
        } else {
            self.renew(account)
        }
    }

    fn renew(&mut self, account: Account) -> Vec<Effect> {
        self.step = Step::Renewing {
            refresh: account.refresh.clone(),
        };
        vec![Effect::Renew(account)]
    }

    fn is_fresh(&self, now: u64) -> bool {
        let tokens = self.tokens.as_ref();
        tokens.is_some_and(|tokens| tokens.ends_at > now + RENEWED_BEFORE_END)
    }

    fn hold(&mut self, tokens: Tokens) -> Vec<Effect> {
        self.generation += 1;
        self.tokens = Some(tokens);
        self.hand_out()
    }

    fn hand_out(&mut self) -> Vec<Effect> {
        let token = self.tokens.as_ref().map(|tokens| AccessToken {
            secret: puripuly_network::Secret::new(tokens.access.expose()),
            generation: self.generation,
        });
        self.answer(token.ok_or_else(signed_out))
    }

    fn forget(&mut self) {
        self.tokens = None;
        self.signed_out = true;
        self.generation += 1;
    }

    fn stop(&mut self) -> Vec<Effect> {
        match std::mem::take(&mut self.step) {
            Step::Renewing { .. } => vec![Effect::StopRenewing],
            _ => Vec::new(),
        }
    }

    fn answer(&mut self, answer: Result<AccessToken, NoToken>) -> Vec<Effect> {
        self.step = Step::Idle;
        vec![Effect::Answer(answer)]
    }
}

fn signed_out() -> NoToken {
    NoToken::SignInRequired(failure::session(Phase::SecretRead, "signed_out"))
}
