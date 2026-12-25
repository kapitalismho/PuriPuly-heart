mod world;

use puripuly_signin::chatgpt::{CLIENT_ID, REFRESH_TOKEN};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

use world::{World, number};

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Seen {
    refresh: i64,
    client: i64,
    storing: i64,
    generation: i64,
    renewing: i64,
    live: i64,
    closing: bool,
    reported: i64,
    revoked: i64,
    waiting: bool,
    told: String,
    handed: i64,
}

struct Replay(World);

impl State<Replay> for Seen {
    fn from_driver(Replay(world): &Replay) -> Result<Self> {
        Ok(Self {
            refresh: number(world.stored.get(REFRESH_TOKEN)),
            client: number(world.stored.get(CLIENT_ID)),
            storing: world.storing as i64,
            generation: world.session.generation() as i64,
            renewing: world.renewing.unwrap_or(0),
            live: world.live,
            closing: world.closing,
            reported: world.reported,
            revoked: world.revoked,
            waiting: world.waiting,
            told: world.told.to_owned(),
            handed: world.handed,
        })
    }
}

impl Driver for Replay {
    type State = Seen;

    fn config() -> Config {
        Config {
            state: &["c"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        let Self(world) = self;
        switch!(step {
            init => *world = World::new(),
            userSignsIn => world.sign_in(),
            partIsStored => world.next_part(),
            signInIsStored => world.next_part(),
            partCannotBeStored => world.part_fails(),
            userSignsOut(deleted: bool) => world.sign_out(deleted),
            translatorAsks(readable: bool, kept: bool) => world.ask(readable, kept),
            serverRenews => world.answer("same", true, true),
            serverRotates(kept: bool) => world.answer("rotated", true, kept),
            serverEndsTheSession(readable: bool) => world.answer("ended", readable, readable),
            planIsMissing => world.answer("scope", true, true),
            serverIsAway => world.answer("away", true, true),
            otherProcessRenews => world.other_process_renews(),
            tokenAges => world.age(),
            serviceRefusesTheToken(current: bool) => world.refuse(current),
            appCloses => world.close(),
            processDies(unheard: bool) => world.die(unheard),
        })
    }
}

#[quint_run(spec = "spec/session.qnt", max_samples = 1000, max_steps = 40)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn the_session_follows_the_model() -> impl Driver {
    Replay(World::new())
}
