use std::collections::{HashSet, VecDeque};

use puripuly_base::Time;
use puripuly_vrchat::machine::{ControlEvent, Controls, PATIENCE_MS};
use puripuly_vrchat::{
    AvatarState, Control, LanguageId, Parameter, PresetSlot, RecognizerId, Ticket, TranslatorId,
    Value,
};

const RECEIVED: usize = 4;
const LANGUAGES: [&str; 2] = ["ar", "bg"];
const WATCHED: [Parameter; 3] = [Parameter::Talk, Parameter::OwnSource, Parameter::Preset];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Act {
    Receive(Parameter, Value),
    Settle(usize, bool),
    Window(Parameter, Value),
    Avatar,
    Ready,
    Wait(u64),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct World {
    now: Time,
    controls: Controls,
    ours: AvatarState,
    avatar_since: Option<Time>,
    ready: bool,
    published: Vec<(Parameter, Value)>,
    matched: Vec<Parameter>,
    open: Vec<(Ticket, Control)>,
    waiting: Vec<Control>,
    received: usize,
    changes: usize,
    windows: usize,
}

fn first() -> AvatarState {
    let language = LanguageId::from_code(LANGUAGES[0]).unwrap();
    let recognizer = RecognizerId::from_name("soniox").unwrap();
    AvatarState {
        talk: false,
        listen: false,
        translation: false,
        captions: false,
        peer_source_auto: false,
        mute_sync: false,
        chatbox_source: false,
        own_source: language,
        own_second_source: None,
        own_target: language,
        own_second_target: None,
        peer_source: language,
        peer_target: language,
        own_recognizer: recognizer,
        peer_recognizer: recognizer,
        translator: TranslatorId::from_selection("local_llm", "local").unwrap(),
        preset: None,
    }
}

fn values() -> [(Parameter, Value); 6] {
    [
        (Parameter::Talk, Value::Bool(false)),
        (Parameter::Talk, Value::Bool(true)),
        (Parameter::OwnSource, Value::Int(0)),
        (Parameter::OwnSource, Value::Int(1)),
        (Parameter::Preset, Value::Int(0)),
        (Parameter::Preset, Value::Int(1)),
    ]
}

impl World {
    fn new() -> Self {
        let mut world = Self {
            now: Time::ZERO,
            controls: Controls::default(),
            ours: first(),
            avatar_since: None,
            ready: true,
            published: Vec::new(),
            matched: Vec::new(),
            open: Vec::new(),
            waiting: Vec::new(),
            received: 0,
            changes: 0,
            windows: 0,
        };
        world.happens(ControlEvent::State(world.ours));
        world.happens(ControlEvent::Announced);
        world
    }

    fn acts(&self) -> Vec<Act> {
        let mut acts = Vec::new();
        for (parameter, value) in values() {
            if self.received < RECEIVED {
                acts.push(Act::Receive(parameter, value));
            }
            if self.windows == 0 && self.ours.value(parameter) != value {
                acts.push(Act::Window(parameter, value));
            }
        }
        for place in 0..self.open.len() {
            acts.extend([Act::Settle(place, true), Act::Settle(place, false)]);
        }
        if self.changes == 0 {
            acts.push(Act::Avatar);
        }
        if !self.ready {
            acts.push(Act::Ready);
        }
        if self.avatar_since.is_some() {
            acts.extend([Act::Wait(PATIENCE_MS - 1), Act::Wait(1)]);
        }
        acts
    }

    fn act(&mut self, act: Act) {
        match act {
            Act::Receive(parameter, value) => self.receive(parameter, value),
            Act::Settle(place, applied) => {
                let (ticket, control) = self.open.remove(place);
                if applied {
                    self.set(control.parameter(), control.value());
                    self.happens(ControlEvent::State(self.ours));
                }
                self.happens(ControlEvent::Decided { ticket, applied });
            }
            Act::Window(parameter, value) => {
                self.windows += 1;
                self.set(parameter, value);
                self.happens(ControlEvent::State(self.ours));
            }
            Act::Avatar => {
                self.changes += 1;
                self.avatar_since = Some(self.now);
                self.ready = false;
                self.published.clear();
                self.matched.clear();
                self.happens(ControlEvent::AvatarChanged);
            }
            Act::Ready => {
                self.ready = true;
                self.published.clear();
                self.happens(ControlEvent::Announced);
            }
            Act::Wait(milliseconds) => {
                self.now = self.now.after(milliseconds);
                if self
                    .avatar_since
                    .is_some_and(|since| self.now.since(since) >= PATIENCE_MS)
                {
                    self.avatar_since = None;
                }
            }
        }
    }

    fn receive(&mut self, parameter: Parameter, value: Value) {
        self.received += 1;
        let control = Control::new(parameter, value).unwrap();
        let ours = self.ours.value(parameter) == value;
        let ignored = self.avatar_since.is_some() && !self.matched.contains(&parameter);
        let echo = ours
            && self.published.contains(&(parameter, value))
            && self
                .pending()
                .all(|open| open.parameter() != parameter || open == control);
        if ignored && ours && self.published.contains(&(parameter, value)) {
            self.matched.push(parameter);
        }
        if !ignored && !echo && parameter != Parameter::Talk {
            self.waiting
                .retain(|waiting| waiting.parameter() != parameter);
            self.waiting.push(control);
        }
        self.published
            .retain(|(known, _)| *known != parameter || ignored);
        if !ignored {
            self.published.push((parameter, value));
        }
        let asked = self.happens(ControlEvent::Received(control));
        assert!(
            !ignored || asked == 0,
            "the new avatar set {control:?}: {self:?}"
        );
        let tries_again = parameter == Parameter::Talk && ours;
        assert!(
            !echo || asked == 0 || tries_again,
            "our own {control:?} came back as a wish: {self:?}"
        );
        if !ignored && !echo && parameter == Parameter::Talk {
            assert_eq!(asked, 1, "{control:?} had to wait: {self:?}");
        }
    }

    fn pending(&self) -> impl Iterator<Item = Control> {
        let open = self.open.iter().map(|(_, control)| *control);
        open.chain(self.waiting.iter().copied())
    }

    fn set(&mut self, parameter: Parameter, value: Value) {
        match (parameter, value) {
            (Parameter::Talk, Value::Bool(on)) => self.ours.talk = on,
            (Parameter::OwnSource, Value::Int(id)) => {
                self.ours.own_source = LanguageId::from_code(LANGUAGES[id as usize]).unwrap();
            }
            (_, Value::Int(id)) => self.ours.preset = PresetSlot::from_number(id as u8),
            _ => unreachable!(),
        }
    }

    fn happens(&mut self, event: ControlEvent) -> usize {
        let wishes = self.controls.on_event(self.now, event);
        let serial = |world: &Self| {
            let mut open = world.open.iter();
            open.any(|(_, open)| open.parameter() != Parameter::Talk)
        };
        if !serial(self) {
            let nothing = Control::new(Parameter::Preset, Value::Int(0)).unwrap();
            if self.waiting.first() == Some(&nothing) {
                self.waiting.remove(0);
            }
        }
        for (ticket, wish) in &wishes {
            let control = values()
                .into_iter()
                .filter_map(|(parameter, value)| Control::new(parameter, value))
                .find(|control| control.wish() == Some(*wish))
                .unwrap();
            assert!(
                self.open.iter().all(|(open, _)| open != ticket),
                "{ticket:?} twice: {self:?}"
            );
            if control.parameter() != Parameter::Talk {
                assert_eq!(self.waiting.first(), Some(&control), "{self:?}");
                self.waiting.remove(0);
                assert!(!serial(self), "two at once: {self:?}");
            }
            self.open.push((*ticket, control));
        }
        for (parameter, value) in self.controls.unpublished() {
            assert!(
                self.ready && self.pending().all(|open| open.parameter() != parameter),
                "{parameter:?} published too early: {self:?}"
            );
            assert_eq!(self.ours.value(parameter), value);
            self.controls.published(parameter, value);
            self.published.retain(|(known, _)| *known != parameter);
            self.published.push((parameter, value));
        }
        wishes.len()
    }

    fn check(&self) {
        let serial = self
            .open
            .iter()
            .any(|(_, open)| open.parameter() != Parameter::Talk);
        assert!(
            self.waiting.is_empty() || serial,
            "nobody runs what waits: {self:?}"
        );
        for parameter in WATCHED {
            let settled = self.ready && self.pending().all(|open| open.parameter() != parameter);
            assert!(
                !settled
                    || self
                        .published
                        .contains(&(parameter, self.ours.value(parameter))),
                "VRChat shows another {parameter:?}: {self:?}"
            );
        }
    }
}

#[test]
fn vrchat_and_the_app_agree_after_every_order_of_seven_events() {
    let mut seen = HashSet::new();
    let mut open = VecDeque::from([(World::new(), 0)]);
    while let Some((world, depth)) = open.pop_front() {
        world.check();
        if depth == 7 {
            continue;
        }
        for act in world.acts() {
            let mut next = world.clone();
            next.act(act);
            if seen.insert(next.clone()) {
                open.push_back((next, depth + 1));
            }
        }
    }
}
