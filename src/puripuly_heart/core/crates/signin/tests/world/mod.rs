use std::collections::BTreeMap;

use puripuly_base::{Failure, FailureCategory};
use puripuly_secrets::Secret;
use puripuly_signin::chatgpt::session::{Account, Effect, Event, Grant, Renewal, Session, Tokens};
use puripuly_signin::chatgpt::{CLIENT_ID, REFRESH_TOKEN};
use puripuly_translation::chatgpt::NoToken;

const LIFE: u64 = 3_600_000;

pub type Stored = BTreeMap<&'static str, String>;

#[derive(Clone, PartialEq)]
pub struct World {
    pub session: Session,
    pub stored: Stored,
    pub storing: usize,
    before: Stored,
    pub sign_ins: i64,
    pub renewing: Option<i64>,
    pub live: i64,
    pub closing: bool,
    pub reported: i64,
    pub revoked: i64,
    pub waiting: bool,
    pub told: &'static str,
    pub handed: i64,
    now: u64,
    pub ages: u8,
}

pub fn number(text: Option<&String>) -> i64 {
    text.map_or(0, |text| text.parse().unwrap())
}

fn secret(number: i64) -> Secret {
    Secret::from(number.to_string())
}

fn failure() -> Failure {
    Failure::new("test", "test", "test", FailureCategory::Unknown)
}

impl World {
    pub fn new() -> Self {
        Self {
            session: Session::default(),
            stored: Stored::new(),
            storing: 0,
            before: Stored::new(),
            sign_ins: 0,
            renewing: None,
            live: 0,
            closing: false,
            reported: 0,
            revoked: 0,
            waiting: false,
            told: "nothing",
            handed: 0,
            now: 0,
            ages: 0,
        }
    }

    fn tokens(&self, token: i64) -> Tokens {
        Tokens {
            access: secret(token),
            refresh: secret(token),
            ends_at: self.now + LIFE,
        }
    }

    fn grant(&self) -> Grant {
        Grant {
            client_id: secret(self.sign_ins),
            account: Secret::from("{}".to_owned()),
            tokens: self.tokens(self.sign_ins * 10),
        }
    }

    fn store_part(&mut self) {
        let (name, value) = self.grant().parts()[self.storing].clone();
        self.put(name, value);
        self.storing += 1;
    }

    fn put(&mut self, name: &'static str, value: Option<Secret>) {
        match value {
            Some(value) => self.stored.insert(name, value.expose().to_owned()),
            None => self.stored.remove(name),
        };
    }

    pub fn sign_in(&mut self) {
        self.sign_ins += 1;
        self.before = self.stored.clone();
        self.next_part();
    }

    pub fn next_part(&mut self) {
        self.quiet();
        self.store_part();
        if self.storing == self.grant().parts().len() {
            self.storing = 0;
            let tokens = self.grant().tokens;
            self.live = self.sign_ins * 10;
            self.send(Event::SignedIn(tokens), true, true);
        }
    }

    pub fn part_fails(&mut self) {
        self.quiet();
        self.storing = 0;
        self.stored = self.before.clone();
    }

    pub fn die(&mut self, unheard: bool) {
        if unheard {
            self.live += 1;
        }
        let world = Self {
            stored: self.stored.clone(),
            sign_ins: self.sign_ins,
            live: self.live,
            ..Self::new()
        };
        *self = world;
    }

    pub fn close(&mut self) {
        self.quiet();
        self.closing = true;
        if self.renewing.is_none() {
            self.die(false);
        }
    }

    pub fn other_process_renews(&mut self) {
        self.quiet();
        self.live += 1;
        self.put(REFRESH_TOKEN, Some(secret(self.live)));
    }

    pub fn age(&mut self) {
        self.quiet();
        self.now += LIFE;
        self.ages += 1;
    }

    pub fn sign_out(&mut self, deleted: bool) {
        self.send(Event::SignOut, true, deleted);
        if self.revoked == self.live {
            self.live = 0;
        }
    }

    pub fn ask(&mut self, readable: bool, writable: bool) {
        self.waiting = true;
        let now = self.now;
        self.send(Event::Wanted { now }, readable, writable);
    }

    pub fn refuse(&mut self, current: bool) {
        let generation = self.session.generation() - u64::from(!current);
        self.send(Event::Refused { generation }, true, true);
    }

    pub fn answer(&mut self, how: &str, readable: bool, writable: bool) {
        let token = self.renewing.unwrap();
        match how {
            "rotated" => self.live = token + 1,
            "ended" if self.live == token => self.live = 0,
            _ => {}
        }
        let renewal = match how {
            "same" => Renewal::Granted(self.tokens(token)),
            "rotated" => Renewal::Granted(self.tokens(token + 1)),
            "ended" => Renewal::Ended(failure()),
            "scope" => Renewal::ScopeMissing(failure()),
            "away" => Renewal::Failed(failure()),
            other => panic!("{other}"),
        };
        self.renewing = None;
        self.send(Event::Renewed(renewal), readable, writable);
        self.revoked = 0;
        if self.closing {
            self.die(false);
        }
    }

    fn quiet(&mut self) {
        self.told = "nothing";
        self.handed = 0;
        self.revoked = 0;
    }

    fn send(&mut self, event: Event, readable: bool, writable: bool) {
        self.quiet();
        let mut next = Some(event);
        while let Some(event) = next.take() {
            for effect in self.session.on_event(event) {
                match effect {
                    Effect::Read if !readable => next = Some(Event::Unreadable(failure())),
                    Effect::Read => next = Some(Event::Found(self.account())),
                    Effect::Renew(_) if self.closing => {
                        next = Some(Event::Renewed(Renewal::Failed(failure())));
                    }
                    Effect::Renew(account) => {
                        let token = account.refresh.expose().parse().unwrap();
                        assert_eq!(self.renewing.replace(token), None, "two renewals at once");
                    }
                    Effect::StopRenewing => {
                        assert!(self.renewing.take().is_some(), "nothing to stop");
                    }
                    Effect::Keep(_) if !writable => next = Some(Event::NotKept(failure())),
                    Effect::Keep(refresh) => {
                        self.put(REFRESH_TOKEN, Some(refresh));
                        next = Some(Event::Kept);
                    }
                    Effect::Remove { unstored } => {
                        let stored = number(self.stored.get(REFRESH_TOKEN));
                        self.revoked =
                            unstored.map_or(stored, |token| token.expose().parse().unwrap());
                        if writable {
                            self.put(REFRESH_TOKEN, None);
                        }
                    }
                    Effect::Report(_) => self.reported += 1,
                    Effect::Answer(answer) => {
                        if !std::mem::take(&mut self.waiting) {
                            continue;
                        }
                        self.told = match answer {
                            Ok(token) => {
                                assert_eq!(token.generation, self.session.generation());
                                self.handed = token.secret.expose().parse().unwrap();
                                "token"
                            }
                            Err(NoToken::SignInRequired(_)) => "sign in",
                            Err(NoToken::Unavailable(_)) => "not now",
                        };
                    }
                }
            }
        }
    }

    fn account(&self) -> Option<Account> {
        Some(Account {
            refresh: Secret::from(self.stored.get(REFRESH_TOKEN)?.clone()),
            client_id: Secret::from(self.stored.get(CLIENT_ID)?.clone()),
        })
    }
}
