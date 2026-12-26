use common::{Hears, failure, plan};
use puripuly_base::{Channel, Time};
use puripuly_listening::Phase;
use puripuly_listening::machine::{Effect, Event, Machine, Standing};

mod common;

struct Switch {
    channel: Channel,
    machine: Machine,
    number: u64,
    reported: usize,
    alerts: usize,
}

impl Switch {
    fn turned_on(channel: Channel, hears: Hears) -> Self {
        let mut switch = Self {
            channel,
            machine: Machine::new(channel),
            number: 0,
            reported: 0,
            alerts: 0,
        };
        switch.choose(hears);
        switch.send(Event::Switch(true));
        switch
    }

    fn running(channel: Channel) -> Self {
        let mut switch = Self::turned_on(channel, Hears::Cloud);
        switch.send(Event::Opened(Ok(())));
        assert_eq!(switch.machine.state().phase, Phase::On);
        switch
    }

    fn choose(&mut self, hears: Hears) {
        self.send(Event::Planned(plan(self.channel, hears, 0.5, "A")));
    }

    fn gives_up(&mut self) {
        self.send(Event::Service {
            number: self.number,
            standing: Standing::GivenUp,
            failure: Some(failure("stt.failed")),
        });
    }

    fn send(&mut self, event: Event) {
        for effect in self.machine.on_event(Time::ZERO, event) {
            match effect {
                Effect::Serve { number, .. } => self.number = number,
                Effect::Report(_) => self.reported += 1,
                Effect::Alert(_) => self.alerts += 1,
                _ => {}
            }
        }
    }

    fn told(&self) -> (usize, usize) {
        (self.reported, self.alerts)
    }
}

#[test]
fn a_start_that_fails_raises_no_alert() {
    let keyless = Switch::turned_on(Channel::Own, Hears::Keyless);
    assert_eq!(keyless.told(), (1, 0));
    let mut refused = Switch::turned_on(Channel::Own, Hears::Cloud);
    refused.send(Event::Opened(Err(failure("capture.refused"))));
    assert_eq!(refused.told(), (1, 0));
    let mut broken = Switch::turned_on(Channel::Own, Hears::Cloud);
    broken.gives_up();
    assert_eq!(broken.told(), (1, 0));
}

#[test]
fn recognition_that_gives_up_while_talk_is_on_raises_one_alert() {
    let mut talk = Switch::running(Channel::Own);
    talk.gives_up();
    assert_eq!(talk.told(), (1, 1));
    talk.choose(Hears::Cloud);
    talk.send(Event::Switch(false));
    assert_eq!(talk.told(), (1, 1));
    let mut listen = Switch::running(Channel::Peer);
    listen.gives_up();
    assert_eq!(listen.told(), (1, 0));
    let mut lost = Switch::running(Channel::Own);
    lost.send(Event::EarEnded(Some(failure("source_lost"))));
    assert_eq!(lost.told(), (1, 0));
}

#[test]
fn a_choice_that_fails_while_the_earlier_one_goes_on_raises_no_alert() {
    let mut keyless = Switch::running(Channel::Own);
    keyless.choose(Hears::Keyless);
    assert_eq!(keyless.told(), (1, 0));
    assert_eq!(keyless.machine.state().phase, Phase::On);
    let mut broken = Switch::running(Channel::Own);
    broken.choose(Hears::Local);
    broken.send(Event::Obtained(Ok(())));
    broken.gives_up();
    assert_eq!(broken.told(), (1, 0));
    assert_eq!(broken.machine.state().phase, Phase::On);
}
