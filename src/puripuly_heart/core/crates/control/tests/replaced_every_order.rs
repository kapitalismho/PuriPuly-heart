use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use puripuly_base::speech::SourceLanguage;
use puripuly_base::{Channel, Failure, FailureCategory, Time};
use puripuly_control::replaced::Replaced;
use puripuly_listening::machine::{Effect, Event, Machine, Standing};
use puripuly_listening::{Hearer, Plan, Source, State, ear};
use puripuly_models::Package;
use puripuly_settings::{Settings, SttProvider};
use quint_connect::{Driver, Result, Step, quint_run, switch};
use serde::Deserialize;

const LIMIT: usize = 400_000;
const WITHOUT_FILES: &str = "local_tinyasr";

#[derive(Clone, Debug)]
enum Change {
    Recognizer(SttProvider, &'static str),
    Language(&'static str),
    Silence(i64),
}

use Change::{Language, Recognizer, Silence};

fn changed(settings: &Settings, channel: Channel, change: &Change) -> Settings {
    let mut settings = settings.clone();
    let intent = &mut settings.intent;
    match (change, channel) {
        (Recognizer(provider, gpu), _) => {
            match channel {
                Channel::Own => intent.stt.provider = provider.clone(),
                Channel::Peer => intent.peer_stt.provider = provider.clone(),
            }
            intent.stt.gpu_device_id = (*gpu).to_owned();
        }
        (Language(language), Channel::Own) => {
            intent.languages.source_language = (*language).to_owned();
        }
        (Language(language), Channel::Peer) => {
            intent.languages.peer_source_language = (*language).to_owned();
        }
        (Silence(silence), Channel::Own) => intent.stt.low_latency_vad_hangover_ms = *silence,
        (Silence(silence), Channel::Peer) => intent.desktop_audio.vad_hangover_ms = *silence,
    }
    settings
}

fn plan(settings: &Settings, channel: Channel) -> Arc<Plan> {
    let hearer = Hearer::new(settings, channel);
    Arc::new(Plan {
        keys: Ok(Vec::new()),
        ear: ear(settings, channel, &hearer),
        source: Source::new(settings, channel),
        hearer,
    })
}

fn failure() -> Arc<Failure> {
    let mut failure = Failure::new("trial", "listen", "refused", FailureCategory::Unavailable);
    failure.id = String::new();
    Arc::new(failure)
}

#[derive(Clone)]
struct Line {
    number: u64,
    plan: Arc<Plan>,
    ready: bool,
}

#[derive(Clone)]
struct World {
    machine: Machine,
    replaced: Replaced,
    settings: Arc<Settings>,
    expected: Settings,
    left: u32,
    last: usize,
    configures: bool,
    line: Option<Line>,
    obtains: Option<Vec<Package>>,
    told: VecDeque<State>,
    shown: State,
    asked: VecDeque<Arc<Plan>>,
}

#[derive(Clone, Copy, Debug)]
enum Input {
    Change(usize),
    Configure,
    PutBack,
    Obtained,
    Loaded,
    Notice,
}

struct Trial {
    channel: Channel,
    changes: Vec<Change>,
    fails: fn(&Settings, Channel) -> bool,
    refused: Vec<Hearer>,
}

impl Trial {
    fn new(channel: Channel, changes: &[Change], fails: fn(&Settings, Channel) -> bool) -> Self {
        let mut known = vec![first(channel)];
        for change in changes {
            for settings in known.clone() {
                known.push(changed(&settings, channel, change));
            }
        }
        known.retain(|settings| fails(settings, channel));
        Self {
            channel,
            changes: changes.to_vec(),
            fails,
            refused: known
                .iter()
                .map(|settings| Hearer::new(settings, channel))
                .collect(),
        }
    }

    fn refuses(&self, plan: &Plan) -> bool {
        self.refused.contains(&plan.hearer)
    }

    fn tell(&self, world: &mut World, event: Event) {
        let mut events = VecDeque::from([event]);
        while let Some(event) = events.pop_front() {
            for effect in world.machine.on_event(Time(0), event) {
                match effect {
                    Effect::Obtain(packages) => world.obtains = Some(packages),
                    Effect::LeaveModels => world.obtains = None,
                    Effect::Serve { number, plan } => {
                        let ready = !plan.hearer.loads();
                        world.line = Some(Line {
                            number,
                            plan,
                            ready,
                        });
                    }
                    Effect::Release(_) => world.line = None,
                    Effect::Open(_) => events.push_back(Event::Opened(Ok(()))),
                    Effect::StopEar => events.push_back(Event::EarEnded(None)),
                    _ => {}
                }
            }
        }
        let State {
            wanted,
            serving,
            refused,
            ..
        } = world.machine.state();
        let state = State {
            wanted,
            serving,
            refused,
            ..State::default()
        };
        if world.told.back().unwrap_or(&world.shown) != &state {
            world.told.push_back(state);
        }
    }

    fn after(&self, world: &World, input: Input) -> Option<World> {
        let mut world = world.clone();
        match input {
            Input::Change(index) => {
                let taken = world.left & (1 << index) == 0;
                if taken || world.configures || !world.machine.state().wanted {
                    return None;
                }
                world.left &= !(1 << index);
                world.last = index;
                let change = &self.changes[index];
                let wish = changed(&world.expected, self.channel, change);
                if !(self.fails)(&wish, self.channel) {
                    world.expected = wish;
                }
                let next = Arc::new(changed(&world.settings, self.channel, change));
                if next != world.settings {
                    if world.shown.wanted {
                        world.replaced.saved(self.channel, &world.settings, &next);
                    }
                    world.settings = next;
                    world.configures = true;
                }
            }
            Input::Configure => {
                if !std::mem::take(&mut world.configures) {
                    return None;
                }
                let plan = plan(&world.settings, self.channel);
                self.tell(&mut world, Event::Planned(plan));
            }
            Input::PutBack => {
                if world.configures {
                    return None;
                }
                let refused = world.asked.pop_front()?;
                let before = world
                    .replaced
                    .before(self.channel, &refused.hearer, &world.settings);
                if let Some(settings) = before {
                    world.replaced.put_back(self.channel);
                    world.settings = Arc::new(settings);
                    world.configures = true;
                }
            }
            Input::Obtained => {
                let missing = matches!(world.obtains.take()?[..], [Package::TinyAsr(_)]);
                let result = if missing { Err(failure()) } else { Ok(()) };
                self.tell(&mut world, Event::Obtained(result));
            }
            Input::Loaded => {
                let line = world.line.as_mut().filter(|line| !line.ready)?;
                let refused = self.refuses(&line.plan);
                line.ready = !refused;
                let number = line.number;
                let (standing, failure) = match refused {
                    true => (Standing::GivenUp, Some(failure())),
                    false => (Standing::Ready, None),
                };
                let event = Event::Service {
                    number,
                    standing,
                    failure,
                };
                self.tell(&mut world, event);
            }
            Input::Notice => {
                let state = world.told.pop_front()?;
                let asks = world.replaced.moved(self.channel, &state, &world.settings);
                if asks {
                    world.asked.extend(state.refused.clone());
                }
                world.shown = state;
            }
        }
        Some(world)
    }

    fn start(&self) -> World {
        let settings = Arc::new(first(self.channel));
        let mut world = World {
            machine: Machine::new(self.channel),
            replaced: Replaced::default(),
            expected: settings.as_ref().clone(),
            settings: settings.clone(),
            left: (1 << self.changes.len()) - 1,
            last: 0,
            configures: false,
            line: None,
            obtains: None,
            told: VecDeque::new(),
            shown: State::default(),
            asked: VecDeque::new(),
        };
        self.tell(&mut world, Event::Planned(plan(&settings, self.channel)));
        self.tell(&mut world, Event::Switch(true));
        for input in [Input::Obtained, Input::Loaded] {
            world = self.after(&world, input).unwrap();
        }
        while let Some(next) = self.after(&world, Input::Notice) {
            world = next;
        }
        world
    }

    fn explore(&self, ends: impl Fn(&World)) {
        let mut inputs = vec![
            Input::Configure,
            Input::PutBack,
            Input::Obtained,
            Input::Loaded,
            Input::Notice,
        ];
        let first = self.start();
        inputs.extend((0..self.changes.len()).map(Input::Change));
        let mut known: HashMap<u64, Vec<Replaced>> = HashMap::new();
        let mut queue = VecDeque::from([(first, Vec::new())]);
        let (mut states, mut ended) = (0, 0);
        while let Some((world, path)) = queue.pop_front() {
            let mut rests = true;
            for input in &inputs {
                let Some(next) = self.after(&world, *input) else {
                    continue;
                };
                rests &= matches!(input, Input::Change(_));
                let same = known.entry(key(&next)).or_default();
                if same.contains(&next.replaced) {
                    continue;
                }
                same.push(next.replaced.clone());
                states += 1;
                assert!(states < LIMIT, "it goes on for ever: {path:?}");
                let mut path = path.clone();
                path.push(*input);
                queue.push_back((next, path));
            }
            if rests {
                ended += 1;
                let told = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ends(&world)));
                assert!(told.is_ok(), "after {path:?}");
            }
        }
        println!("{:?}: {states} states, {ended} ends", self.changes);
    }
}

fn first(channel: Channel) -> Settings {
    let base = Recognizer(SttProvider::LocalCohereNano, "Vulkan0");
    let settings = changed(&Settings::default(), channel, &base);
    let settings = changed(&settings, channel, &Language("ko")).to_json();
    Settings::from_json(settings.as_object().unwrap()).unwrap()
}

fn key(world: &World) -> u64 {
    let mut hasher = DefaultHasher::new();
    let brief = |settings: &Settings| {
        let intent = &settings.intent;
        format!(
            "{:?}{}{:?}{}{:?}{}",
            intent.stt.provider,
            intent.stt.gpu_device_id,
            intent.peer_stt.provider,
            intent.stt.low_latency_vad_hangover_ms,
            intent.languages,
            intent.desktop_audio.vad_hangover_ms,
        )
    };
    let line = world.line.as_ref().map(|line| (line.number, line.ready));
    format!(
        "{:?}{:?}{:?}{:?}",
        world.machine, world.told, world.shown, world.asked
    )
    .hash(&mut hasher);
    (brief(&world.settings), brief(&world.expected)).hash(&mut hasher);
    (world.left, world.configures, line, &world.obtains).hash(&mut hasher);
    hasher.finish()
}

fn uses(settings: &Settings, channel: Channel) -> &str {
    match channel {
        Channel::Own => settings.intent.stt.provider.as_str(),
        Channel::Peer => settings.intent.peer_stt.provider.as_str(),
    }
}

fn neither_works(settings: &Settings, channel: Channel) -> bool {
    ["local_qwen_gpu", WITHOUT_FILES].contains(&uses(settings, channel))
}

fn only_korean_works(settings: &Settings, channel: Channel) -> bool {
    let languages = &settings.intent.languages;
    let language = match channel {
        Channel::Own => &languages.source_language,
        Channel::Peer => &languages.peer_source_language,
    };
    neither_works(settings, channel) || language != "ko"
}

fn is_as_expected(world: &World) {
    let [has, expects] = [&*world.settings, &world.expected].map(|settings| {
        let intent = &settings.intent;
        (
            intent.stt.clone(),
            intent.peer_stt.clone(),
            intent.languages.clone(),
        )
    });
    assert_eq!(has, expects);
    assert_eq!(*world.settings, world.expected);
}

fn goes_on_as_expected(channel: Channel) -> impl Fn(&World) {
    move |world| {
        is_as_expected(world);
        serves_as_set(world, channel);
    }
}

fn serves_as_set(world: &World, channel: Channel) {
    let state = world.machine.state();
    let serving = state.serving.expect("nothing serves");
    assert_eq!(serving.hearer, Hearer::new(&world.settings, channel));
    assert_eq!(state.refused, None);
}

fn explore(changes: &[Change], fails: fn(&Settings, Channel) -> bool) {
    for channel in [Channel::Own, Channel::Peer] {
        let trial = Trial::new(channel, changes, fails);
        trial.explore(goes_on_as_expected(channel));
    }
}

#[test]
fn a_language_chosen_while_a_recognizer_loads_outlives_its_failure() {
    explore(
        &[
            Recognizer(SttProvider::LocalQwenGpu, "Vulkan1"),
            Language("vi"),
            Silence(900),
        ],
        neither_works,
    );
}

#[test]
fn two_recognizers_that_fail_give_way_to_the_one_that_served() {
    explore(
        &[
            Recognizer(SttProvider::LocalQwenGpu, "Vulkan1"),
            Recognizer(SttProvider::LocalTinyAsr, "Vulkan2"),
            Language("vi"),
        ],
        neither_works,
    );
}

#[test]
fn a_recognizer_that_works_is_never_taken_back_for_one_that_failed_before_it() {
    let works = SttProvider::LocalCohereGpu;
    for channel in [Channel::Own, Channel::Peer] {
        let changes = [
            Recognizer(works.clone(), "Vulkan2"),
            Recognizer(SttProvider::LocalQwenGpu, "Vulkan1"),
            Recognizer(SttProvider::LocalTinyAsr, "Vulkan1"),
        ];
        let trial = Trial::new(channel, &changes, neither_works);
        trial.explore(|world| {
            serves_as_set(world, channel);
            if world.left & 1 == 0 && world.last == 0 {
                assert_eq!(uses(&world.settings, channel), works.as_str());
            }
        });
    }
}

#[test]
fn going_back_oneself_leaves_nothing_to_put_back() {
    explore(
        &[
            Recognizer(SttProvider::LocalTinyAsr, "Vulkan1"),
            Recognizer(SttProvider::LocalCohereNano, "Vulkan0"),
            Recognizer(SttProvider::LocalQwenGpu, "Vulkan2"),
        ],
        neither_works,
    );
}

#[test]
fn a_put_back_that_fails_goes_back_once_more_and_ends() {
    explore(
        &[
            Recognizer(SttProvider::LocalQwenGpu, "Vulkan1"),
            Language("vi"),
        ],
        only_korean_works,
    );
}

#[test]
fn a_recognizer_put_back_without_the_new_language_ends_the_channel() {
    for channel in [Channel::Own, Channel::Peer] {
        let changes = [
            Recognizer(SttProvider::LocalQwenGpu, "Vulkan1"),
            Language("ru"),
        ];
        let trial = Trial::new(channel, &changes, neither_works);
        trial.explore(|world| {
            is_as_expected(world);
            let state = world.machine.state();
            if world.left & 2 == 0 {
                assert!(!state.wanted);
                let trouble = state.trouble.expect("nobody is told");
                assert_eq!(trouble.failure.code, "stt.language_unsupported");
            }
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
struct Chosen {
    recognizer: usize,
    language: usize,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Told {
    serving: Chosen,
    refused: Chosen,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
struct Visible {
    settings: Chosen,
    configures: bool,
    asked: Vec<Chosen>,
    told: Vec<Told>,
    shown: Told,
}

struct Replay {
    trial: Trial,
    world: World,
}

const RECOGNIZERS: [SttProvider; 3] = [
    SttProvider::LocalCohereNano,
    SttProvider::LocalQwenGpu,
    SttProvider::LocalTinyAsr,
];
const LANGUAGES: [&str; 2] = ["ko", "vi"];

impl Default for Replay {
    fn default() -> Self {
        let [works, no_load, no_files] = RECOGNIZERS;
        let changes = [
            Recognizer(works, "Vulkan0"),
            Recognizer(no_load, "Vulkan1"),
            Recognizer(no_files, "Vulkan2"),
            Language(LANGUAGES[0]),
            Language(LANGUAGES[1]),
        ];
        let trial = Trial::new(Channel::Own, &changes, neither_works);
        let world = trial.start();
        Self { trial, world }
    }
}

impl Replay {
    fn go_on(&mut self, input: Input) {
        self.world.left = u32::MAX;
        let after = self.trial.after(&self.world, input);
        self.world = after.unwrap_or_else(|| panic!("{input:?} is not possible"));
    }
}

fn chosen(plan: Option<&Arc<Plan>>) -> Chosen {
    let Some(Hearer::Recognizer(hearer)) = plan.map(|plan| &plan.hearer) else {
        return Chosen {
            recognizer: 0,
            language: 0,
        };
    };
    let place = |known: Option<usize>| known.expect("known") + 1;
    let SourceLanguage::Fixed(language) = &hearer.source else {
        unreachable!("one language is chosen");
    };
    Chosen {
        recognizer: place(
            RECOGNIZERS
                .iter()
                .position(|known| *known == hearer.provider),
        ),
        language: place(LANGUAGES.iter().position(|known| *known == &**language)),
    }
}

fn told(state: &State) -> Told {
    Told {
        serving: chosen(state.serving.as_ref()),
        refused: chosen(state.refused.as_ref()),
    }
}

impl quint_connect::State<Replay> for Visible {
    fn from_driver(replay: &Replay) -> Result<Self> {
        let world = &replay.world;
        Ok(Self {
            settings: chosen(Some(&plan(&world.settings, Channel::Own))),
            configures: world.configures,
            asked: world.asked.iter().map(|plan| chosen(Some(plan))).collect(),
            told: world.told.iter().map(told).collect(),
            shown: told(&world.shown),
        })
    }
}

impl Driver for Replay {
    type State = Visible;

    fn config() -> quint_connect::Config {
        quint_connect::Config {
            state: &["c"],
            ..quint_connect::Config::default()
        }
    }

    fn step(&mut self, step: &Step) -> Result {
        switch!(step {
            init => *self = Self::default(),
            chooseRecognizer(recognizer: usize) => self.go_on(Input::Change(recognizer - 1)),
            chooseLanguage(language: usize) => self.go_on(Input::Change(language + 2)),
            configure => self.go_on(Input::Configure),
            obtain => self.go_on(Input::Obtained),
            load => self.go_on(Input::Loaded),
            notice => self.go_on(Input::Notice),
            takeBack => self.go_on(Input::PutBack),
        })
    }
}

#[quint_run(spec = "spec/replaced.qnt", max_samples = 400, max_steps = 40)]
#[cfg_attr(not(quint), ignore = "quint is not on PATH")]
fn code_follows_the_spec() -> impl Driver {
    Replay::default()
}
