use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use puripuly_base::Time;
use puripuly_translation::race::{
    self, Check, Effect, Event, HEDGED, HEDGED_WITH_LAST_RESORT, LARGE_THEN_SMALL_INDEX, PATIENT,
    Plan, Race, Routes, Runner, SINGLE, THREE_ROUTES, TWO_ROUTES, Trialled,
};
use serde_json::{Value, json};

const MOST_STATES: usize = 1_000_000;
const CHECKS_IN_A_ROW: u8 = 1;
const LINES_IN_A_ROW: u8 = 3;
const FIRST_CHECK: usize = 100;

struct Call {
    begins: u64,
    script: BTreeMap<String, (u64, String)>,
    cancelled: Option<u64>,
}

#[derive(Default)]
struct World {
    races: Vec<Option<Race>>,
    running: Vec<(u64, usize, Runner)>,
    seen: Vec<(u64, usize, &'static str, String)>,
    cancels: Vec<(u64, usize)>,
    recorded_plan: Option<Plan>,
}

fn name(runner: Runner) -> String {
    match runner {
        Runner::Trial => "trial".to_owned(),
        Runner::Step(index) => format!("step {index}"),
    }
}

impl World {
    fn carry_out(
        &mut self,
        now: u64,
        at: usize,
        calls: &[Call],
        routes: &mut Routes,
        effects: Vec<Effect>,
    ) {
        for effect in effects {
            match effect {
                Effect::Start { runner, endpoint } => {
                    if matches!(runner, Runner::Step(2..)) {
                        match self.recorded_plan {
                            Some(TWO_ROUTES) => routes.moved_to(Time(now), 1),
                            Some(THREE_ROUTES) => routes.moved_to(Time(now), endpoint),
                            _ => {}
                        }
                    }
                    let runs = calls[at]
                        .script
                        .get(&name(runner))
                        .map_or(1_000_000, |(runs, _)| *runs);
                    self.running.push((now + runs, at, runner));
                    self.seen.push((now, at, "start", name(runner)));
                }
                Effect::Stop(runner) => {
                    self.running
                        .retain(|(_, call, running)| (*call, *running) != (at, runner));
                    self.seen.push((now, at, "stop", name(runner)));
                }
                Effect::MovedTo(route) => {
                    if !matches!(self.recorded_plan, Some(TWO_ROUTES | THREE_ROUTES)) {
                        routes.moved_to(Time(now), route);
                    }
                }
                Effect::TrialEnded { route, how } => routes.trial_ended(Time(now), route, how),
                Effect::AnsweredAsUsual => routes.answered_as_usual(Time(now)),
                Effect::OtherRouteAnswered(answered) => routes.other_route_answered(answered),
                Effect::FirstRouteWon => routes.first_route_won(),
                Effect::Won(runner) => {
                    self.cancels.retain(|(_, call)| *call != at);
                    self.seen.push((now, at, "won", name(runner)));
                }
                Effect::Lost => {
                    self.cancels.retain(|(_, call)| *call != at);
                    self.seen.push((now, at, "lost", String::new()));
                }
            }
        }
    }
}

fn play(plan: Plan, calls: &[Call], checks: &[(u64, u64, String)]) -> (Vec<Value>, Value) {
    let mut routes = Routes::new(plan);
    let mut world = World {
        races: calls.iter().map(|_| None).collect(),
        recorded_plan: Some(plan),
        ..World::default()
    };
    let mut begun = 0;
    let mut checked = 0;
    let mut checking: Option<(u64, Check, bool)> = None;
    let mut last = None;
    loop {
        for race in world.races.iter().flatten() {
            assert!(
                race.next_wake().is_none_or(|wake| Some(wake.0) > last),
                "a timer never goes off twice"
            );
        }
        let begins = calls.get(begun).map(|call| call.begins);
        let ends = world.running.iter().map(|(at, ..)| *at).min();
        let cancels = world.cancels.iter().map(|(at, _)| *at).min();
        let wakes = world
            .races
            .iter()
            .flatten()
            .filter_map(Race::next_wake)
            .map(|at| at.0)
            .min();
        let check_begins = checks.get(checked).map(|check| check.0);
        let check_ends = checking.map(|(at, ..)| at);
        let Some(now) = [begins, ends, cancels, wakes, check_begins, check_ends]
            .into_iter()
            .flatten()
            .min()
        else {
            break;
        };
        last = Some(now);
        if let Some((_, check, answered)) = checking.filter(|(at, ..)| *at == now) {
            checking = None;
            routes.check_ended(Time(now), check, answered);
        } else if check_begins == Some(now) {
            let (_, runs, result) = &checks[checked];
            let call = FIRST_CHECK + checked;
            checked += 1;
            if let Some(check) = routes.begin_check(Time(now)) {
                let window = plan.trial_window();
                checking = Some((
                    now + runs.min(&window),
                    check,
                    *runs < window && result == "answer",
                ));
                world.seen.push((now, call, "start", "check".to_owned()));
                if *runs > window {
                    let stops = now + window;
                    world.seen.push((stops, call, "stop", "check".to_owned()));
                }
            }
        } else if begins == Some(now) {
            let (race, effects) = routes.begin(Time(now));
            world.races[begun] = Some(race);
            world
                .cancels
                .extend(calls[begun].cancelled.map(|after| (now + after, begun)));
            world.carry_out(now, begun, calls, &mut routes, effects);
            begun += 1;
        } else if let Some(at) = world.running.iter().position(|(at, ..)| *at == now) {
            let (_, call, runner) = world.running.remove(at);
            let event = match calls[call].script[&name(runner)].1.as_str() {
                "answer" => Event::Answered(runner),
                result => Event::Failed {
                    runner,
                    retryable: result == "retryable",
                },
            };
            let effects = world.races[call]
                .as_mut()
                .unwrap()
                .on_event(Time(now), event);
            world.carry_out(now, call, calls, &mut routes, effects);
        } else if let Some(at) = world.cancels.iter().position(|(at, _)| *at == now) {
            let (_, call) = world.cancels.remove(at);
            let effects = world.races[call].take().unwrap().abandon();
            world.carry_out(now, call, calls, &mut routes, effects);
            world.seen.push((now, call, "cancelled", String::new()));
        } else {
            for call in 0..world.races.len() {
                let Some(race) = &mut world.races[call] else {
                    continue;
                };
                if race.next_wake() == Some(Time(now)) {
                    let effects = race.on_event(Time(now), Event::Tick);
                    world.carry_out(now, call, calls, &mut routes, effects);
                }
            }
        }
    }
    world.seen.sort();
    let seen = world
        .seen
        .into_iter()
        .map(|(at, call, kind, who)| json!([at, call, kind, (!who.is_empty()).then_some(who)]))
        .collect();
    let due = routes.earlier_route_due().map(|at| at.0);
    (seen, json!({"route": routes.current(), "trial_due": due}))
}

#[test]
fn recorded_attempts_run_with_the_route_selection_used_to_record_them() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../../protocol/values/translation/races.json");
    let races: Vec<Value> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert!(!races.is_empty());
    for case in races {
        let plan = match case["service"].as_str().unwrap() {
            "index" => LARGE_THEN_SMALL_INDEX,
            "index_small" => PATIENT,
            "luna" => HEDGED,
            "luna_openrouter" => HEDGED_WITH_LAST_RESORT,
            "gemma" => TWO_ROUTES,
            _ => THREE_ROUTES,
        };
        let calls: Vec<Call> = case["calls"]
            .as_array()
            .unwrap()
            .iter()
            .map(|call| Call {
                begins: call["begins"].as_u64().unwrap(),
                script: serde_json::from_value(call["script"].clone()).unwrap(),
                cancelled: call["cancelled"].as_u64(),
            })
            .collect();
        let checks: Vec<_> = serde_json::from_value(case["checks"].clone()).unwrap();
        let (seen, end) = play(plan, &calls, &checks);
        assert_eq!(
            json!(seen),
            case["seen"],
            "{} {}",
            case["service"],
            case["calls"]
        );
        assert_eq!(end, case["end"], "{} {}", case["service"], case["calls"]);
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Order {
    plan: Plan,
    now: Time,
    routes: Routes,
    race: Option<Race>,
    running: Vec<Runner>,
    answered: bool,
    ended: bool,
    asked: Vec<Runner>,
    first_failed: bool,
    refused: bool,
    trials: u8,
    calls: u8,
    check: Option<Check>,
    overtaken: bool,
    checks: u8,
}

#[derive(Default)]
struct Reached {
    lost: bool,
    won_by: HashSet<Runner>,
    routes: HashSet<usize>,
    came_back: bool,
    late_answers: bool,
    held: bool,
    waited_past_trial: bool,
    checked: HashSet<bool>,
    overtaken: bool,
}

impl Order {
    fn carry_out(&mut self, effects: Vec<Effect>, reached: &mut Reached) {
        if [TWO_ROUTES, THREE_ROUTES].contains(&self.plan) {
            let win = effects.iter().find_map(|effect| match effect {
                Effect::Won(Runner::Step(index @ 2..)) => Some(*index),
                _ => None,
            });
            let moved = effects.iter().find_map(|effect| match effect {
                Effect::MovedTo(route) => Some(*route),
                _ => None,
            });
            assert_eq!(moved, win.map(|step| self.routes.current() + step - 1));
        }
        for effect in effects {
            match effect {
                Effect::Start { runner, endpoint } => {
                    assert!(!self.ended, "nothing starts after the result");
                    assert!(!self.asked.contains(&runner), "nobody is asked twice");
                    let has_other_routes =
                        [TWO_ROUTES, THREE_ROUTES, LARGE_THEN_SMALL_INDEX].contains(&self.plan);
                    let other =
                        has_other_routes && endpoint > 0 && matches!(runner, Runner::Step(2..));
                    assert!(
                        !other || !self.refused,
                        "another route is not asked what was refused"
                    );
                    self.asked.push(runner);
                    self.asked.sort();
                    self.running.push(runner);
                    self.running.sort();
                    if runner == Runner::Trial {
                        assert_eq!(self.trials, 0, "one trial at a time");
                        self.trials += 1;
                        self.overtaken = self.check.is_some();
                    }
                }
                Effect::Stop(runner) => {
                    assert!(self.running.contains(&runner));
                    self.running.retain(|running| *running != runner);
                }
                Effect::MovedTo(route) => {
                    self.routes.moved_to(self.now, route);
                    reached.routes.insert(self.routes.current());
                }
                Effect::TrialEnded { route, how } => {
                    self.trials -= 1;
                    let before = self.routes.current();
                    self.routes.trial_ended(self.now, route, how);
                    assert!(self.routes.current() == before || how == Trialled::Answered);
                    let due = self.routes.earlier_route_due();
                    match how {
                        Trialled::Answered => {}
                        Trialled::Left => assert_eq!(due, Some(self.now), "the next line tries"),
                        Trialled::Failed if self.plan == LARGE_THEN_SMALL_INDEX => {
                            let later = self.now.after(race::SMALL_INDEX_STAYS);
                            assert!(due == Some(self.now) || due == Some(later));
                        }
                        Trialled::Failed => {
                            let hour = self.now.after(race::OTHER_ROUTE_STAYS);
                            assert_eq!(due, Some(hour), "another hour");
                        }
                    }
                    reached.came_back |= self.routes.current() < before;
                }
                Effect::AnsweredAsUsual => {
                    assert_eq!(self.plan, LARGE_THEN_SMALL_INDEX);
                    self.routes.answered_as_usual(self.now);
                }
                Effect::OtherRouteAnswered(answered) => {
                    assert_eq!(self.plan, LARGE_THEN_SMALL_INDEX);
                    self.routes.other_route_answered(answered);
                }
                Effect::FirstRouteWon => {
                    assert_eq!(self.plan, LARGE_THEN_SMALL_INDEX);
                    self.routes.first_route_won();
                }
                Effect::Won(runner) => {
                    assert!(!self.ended, "one result");
                    assert!(self.answered, "only an answer wins");
                    self.ended = true;
                    reached.won_by.insert(runner);
                }
                Effect::Lost => {
                    assert!(!self.ended, "one result");
                    assert!(!self.answered, "an answer is never lost");
                    assert!(self.running.is_empty(), "nothing is given up while it runs");
                    self.ended = true;
                    reached.lost = true;
                    if self.plan == LARGE_THEN_SMALL_INDEX && self.routes.current() > 0 {
                        let (_, asked) = self.routes.clone().begin(self.now);
                        assert_eq!(asked.len(), 2, "the next line asks both models");
                    }
                }
            }
        }
        if self.answered && !self.ended {
            assert_eq!(self.plan, LARGE_THEN_SMALL_INDEX);
            assert!(
                self.running.contains(&Runner::Trial),
                "an answer waits only for the preferred one"
            );
            reached.held = true;
        }
        if self.first_failed
            && !self.ended
            && ![PATIENT, LARGE_THEN_SMALL_INDEX].contains(&self.plan)
        {
            assert!(
                self.asked.contains(&Runner::Step(1)),
                "a failure brings the second request forward"
            );
        }
        let current = self.routes.current();
        assert_eq!(self.routes.earlier_route_due().is_some(), current > 0);
        if let Some(race) = &self.race {
            assert_eq!(race.is_over(), self.ended && self.running.is_empty());
            assert!(race.is_over() || race.next_wake().is_some() || !self.running.is_empty());
            if race.is_over() {
                assert_eq!(race.next_wake(), None);
                assert_eq!(self.trials, 0);
            }
        }
    }

    fn event(&self, event: Event, reached: &mut Reached) -> Self {
        let mut next = self.clone();
        if let Event::Answered(runner) | Event::Failed { runner, .. } = event {
            next.running.retain(|running| *running != runner);
        }
        if let Event::Answered(_) = event {
            reached.late_answers |= next.ended;
            reached.waited_past_trial |=
                event == Event::Answered(Runner::Trial) && !next.ended && next.trials == 0;
            next.answered = true;
        }
        if let Event::Failed {
            runner: runner @ Runner::Step(_),
            retryable,
        } = event
        {
            next.first_failed |= runner == Runner::Step(0);
            next.refused |= !retryable;
        }
        let effects = next.race.as_mut().unwrap().on_event(next.now, event);
        next.carry_out(effects, reached);
        next
    }

    fn with_check(&self, reached: &mut Reached) -> Vec<Self> {
        let mut nexts = Vec::new();
        if let Some(check) = self.check {
            for answered in [true, false] {
                let mut next = self.clone();
                (next.check, next.overtaken) = (None, false);
                next.routes.check_ended(self.now, check, answered);
                if self.overtaken {
                    assert!(
                        next.routes == self.routes,
                        "a trial knows better than a check"
                    );
                    reached.overtaken = true;
                } else {
                    reached.checked.insert(answered);
                    reached.routes.insert(next.routes.current());
                }
                nexts.push(next);
            }
        } else if self.checks < CHECKS_IN_A_ROW {
            let mut next = self.clone();
            if let Some(check) = next.routes.begin_check(self.now) {
                assert_eq!(self.trials, 0, "a check never runs beside a trial");
                next.check = Some(check);
                next.checks += 1;
                nexts.push(next);
            }
        }
        nexts
    }

    fn nexts(&self, reached: &mut Reached) -> Vec<Self> {
        let mut nexts = self.with_check(reached);
        let Some(race) = &self.race else {
            if self.calls < LINES_IN_A_ROW {
                let due = self
                    .routes
                    .earlier_route_due()
                    .map_or(self.now, |at| at.max(self.now));
                for now in HashSet::from([self.now, due]) {
                    let mut next = self.clone();
                    let (race, effects) = {
                        next.now = now;
                        next.routes.begin(now)
                    };
                    next.race = Some(race);
                    next.calls += 1;
                    (next.answered, next.ended) = (false, false);
                    (next.first_failed, next.refused) = (false, false);
                    next.asked.clear();
                    next.carry_out(effects, reached);
                    nexts.push(next);
                }
            }
            return nexts;
        };
        if race.is_over() {
            nexts.push(Self {
                race: None,
                ..self.clone()
            });
            return nexts;
        }
        for &runner in &self.running {
            nexts.push(self.event(Event::Answered(runner), reached));
            for retryable in [true, false] {
                nexts.push(self.event(Event::Failed { runner, retryable }, reached));
            }
        }
        let same = self.event(Event::Tick, reached);
        assert!(same == *self, "a tick before its time changes nothing");
        if let Some(wake) = race.next_wake() {
            assert!(wake > self.now, "a wake is never in the past");
            let mut later = self.clone();
            later.now = wake;
            nexts.push(later.event(Event::Tick, reached));
        }
        if !self.ended {
            let mut next = self.clone();
            next.ended = true;
            let effects = next.race.as_mut().unwrap().abandon();
            next.carry_out(effects, reached);
            next.race = None;
            nexts.push(next);
        }
        nexts
    }
}

fn every_order(plan: Plan) -> Reached {
    let mut reached = Reached::default();
    let first = Order {
        plan,
        now: Time(0),
        routes: Routes::new(plan),
        race: None,
        running: Vec::new(),
        answered: false,
        ended: false,
        asked: Vec::new(),
        first_failed: false,
        refused: false,
        trials: 0,
        calls: 0,
        check: None,
        overtaken: false,
        checks: 0,
    };
    let mut known = HashSet::from([first.clone()]);
    let mut open = vec![first];
    while let Some(order) = open.pop() {
        for next in order.nexts(&mut reached) {
            if known.insert(next.clone()) {
                open.push(next);
            }
        }
        assert!(known.len() <= MOST_STATES, "more than {MOST_STATES} states");
    }
    reached
}

#[test]
fn every_order_of_three_lines_on_two_routes_ends_well() {
    let reached = every_order(TWO_ROUTES);
    assert!(reached.lost && reached.came_back && reached.late_answers);
    assert_eq!(reached.routes, HashSet::from([1]));
    assert_eq!(
        reached.won_by,
        HashSet::from([
            Runner::Trial,
            Runner::Step(0),
            Runner::Step(1),
            Runner::Step(2)
        ])
    );
}

#[test]
fn every_order_of_three_lines_on_three_routes_ends_well() {
    let reached = every_order(THREE_ROUTES);
    assert!(reached.lost && reached.came_back && reached.late_answers);
    assert_eq!(reached.routes, HashSet::from([1, 2]));
    assert_eq!(
        reached.won_by,
        HashSet::from([
            Runner::Trial,
            Runner::Step(0),
            Runner::Step(1),
            Runner::Step(2),
            Runner::Step(3)
        ])
    );
}

#[test]
fn every_order_of_lines_and_checks_on_both_index_models_ends_well() {
    let reached = every_order(LARGE_THEN_SMALL_INDEX);
    assert!(reached.lost && reached.came_back && reached.late_answers);
    assert!(reached.held && reached.overtaken && reached.waited_past_trial);
    assert_eq!(reached.checked, HashSet::from([true, false]));
    assert_eq!(reached.routes, HashSet::from([0, 1]));
    assert_eq!(
        reached.won_by,
        HashSet::from([
            Runner::Trial,
            Runner::Step(0),
            Runner::Step(1),
            Runner::Step(2)
        ])
    );
}

#[test]
fn every_order_of_three_lines_on_one_route_ends_well() {
    for (plan, steps) in [
        (SINGLE, 1),
        (HEDGED, 2),
        (PATIENT, 2),
        (HEDGED_WITH_LAST_RESORT, 3),
    ] {
        let reached = every_order(plan);
        assert!(reached.lost && reached.routes.is_empty());
        assert_eq!(reached.won_by, (0..steps).map(Runner::Step).collect());
        assert_eq!(reached.late_answers, steps > 1);
    }
}
