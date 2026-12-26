use std::collections::BTreeMap;

use puripuly_base::Time;
use puripuly_translation::race::{
    Effect, Event, OTHER_ROUTE_STAYS, Race, Routes, Runner, TWO_ROUTES,
};
use quint_connect::{Config, Driver, Result, State, Step, quint_run, switch};
use serde::Deserialize;

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Seen {
    other_route_preferred: bool,
    time_to_next_trial: u64,
    trial_under_way: bool,
    lines: BTreeMap<i64, Line>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
struct Line {
    phase: String,
    asked: BTreeMap<i64, String>,
    winner: i64,
}

impl Default for Line {
    fn default() -> Self {
        let asked = (-1..=2).map(|who| (who, "no".to_owned())).collect();
        Self {
            phase: "idle".to_owned(),
            asked,
            winner: 9,
        }
    }
}

struct World {
    now: Time,
    routes: Routes,
    races: BTreeMap<i64, Race>,
    lines: BTreeMap<i64, Line>,
}

impl State<World> for Seen {
    fn from_driver(world: &World) -> Result<Self> {
        let left = world
            .routes
            .earlier_route_due()
            .map_or(0, |at| at.0.saturating_sub(world.now.0));
        let trial_under_way = world
            .lines
            .values()
            .any(|line| line.asked[&-1] == "running");
        Ok(Self {
            other_route_preferred: world.routes.current() == 1,
            time_to_next_trial: left,
            trial_under_way,
            lines: world.lines.clone(),
        })
    }
}

fn who(runner: Runner) -> i64 {
    match runner {
        Runner::Trial => -1,
        Runner::Step(index) => index as i64,
    }
}

fn runner(who: i64) -> Runner {
    usize::try_from(who).map_or(Runner::Trial, Runner::Step)
}

impl World {
    fn new() -> Self {
        Self {
            now: Time(0),
            routes: Routes::new(TWO_ROUTES),
            races: BTreeMap::new(),
            lines: BTreeMap::from([(0, Line::default()), (1, Line::default())]),
        }
    }

    fn carry_out(&mut self, id: i64, effects: Vec<Effect>) {
        let line = self.lines.get_mut(&id).unwrap();
        for effect in effects {
            let mut becomes = |runner, how: &str| {
                line.asked.insert(who(runner), how.to_owned());
            };
            match effect {
                Effect::Start { runner, .. } => becomes(runner, "running"),
                Effect::Stop(runner) => becomes(runner, "stopped"),
                Effect::MovedTo(route) => self.routes.moved_to(self.now, route),
                Effect::TrialEnded { route, how } => {
                    self.routes.trial_ended(self.now, route, how);
                }
                Effect::AnsweredAsUsual | Effect::OtherRouteAnswered(_) | Effect::FirstRouteWon => {
                    unreachable!("only Index asks for it")
                }
                Effect::Won(runner) => {
                    assert_eq!(line.phase, "asking");
                    line.phase = "answered".to_owned();
                    line.winner = who(runner);
                }
                Effect::Lost => {
                    assert_eq!(line.phase, "asking");
                    line.phase = "failed".to_owned();
                }
            }
        }
    }

    fn send(&mut self, id: i64, event: Event) {
        if let Some(race) = self.races.get_mut(&id) {
            let effects = race.on_event(self.now, event);
            self.carry_out(id, effects);
        }
    }

    fn mark(&mut self, id: i64, who: i64, how: &str) {
        self.lines
            .get_mut(&id)
            .unwrap()
            .asked
            .insert(who, how.to_owned());
    }
}

impl Driver for World {
    type State = Seen;

    fn config() -> Config {
        Config {
            state: &["real::race::current"],
            ..Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init(preferred: bool) => {
                *self = World::new();
                if preferred {
                    self.routes.moved_to(self.now, 1);
                    self.now = self.now.after(OTHER_ROUTE_STAYS);
                }
            },
            begin(id: i64) => {
                let (race, effects) = self.routes.begin(self.now);
                self.races.insert(id, race);
                self.lines.get_mut(&id).unwrap().phase = "asking".to_owned();
                self.carry_out(id, effects);
            },
            clear(id: i64) => {
                let over = self.races.remove(&id).is_none_or(|race| race.is_over());
                assert!(over, "a settled line has nothing under way");
                self.lines.insert(id, Line::default());
            },
            answers(id: i64, who: i64) => {
                self.mark(id, who, "answered");
                self.send(id, Event::Answered(runner(who)));
            },
            fails(id: i64, who: i64, how: String) => {
                self.mark(id, who, &how);
                self.send(id, Event::Failed { runner: runner(who), retryable: how == "failed" });
            },
            leave(id: i64) => {
                let effects = self.races.remove(&id).unwrap().abandon();
                self.lines.get_mut(&id).unwrap().phase = "left".to_owned();
                self.carry_out(id, effects);
            },
            wait(by: u64) => {
                let until = self.now.after(by);
                for race in self.races.values() {
                    assert!(race.next_wake().is_none_or(|wake| wake >= until), "a timer was slept over");
                }
                self.now = until;
                for id in [0, 1] {
                    self.send(id, Event::Tick);
                }
            },
        })
    }
}

#[quint_run(
    spec = "spec/race.qnt",
    main = "real",
    max_samples = 200,
    max_steps = 40
)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec() -> impl Driver {
    World::new()
}
