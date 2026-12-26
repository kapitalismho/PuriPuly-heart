use puripuly_audio::Format;
use puripuly_audio::microphone::opener::{Call, Effect, Event, Opener};
use puripuly_audio::microphone::{Choice, Ending, Endpoint, Listing, Step, Way};
use puripuly_base::Time;

const FORMAT: Format = Format {
    rate: 48_000,
    channels: 1,
};
const ENDING: Ending = Ending {
    step: Step::Read,
    code: 1,
};

#[derive(Clone, Copy, PartialEq)]
enum Saved {
    Refuses,
    DiesSoon,
    StaysSilent,
    Works,
}

struct Talk {
    now: Time,
    opener: Opener,
    present: Vec<&'static str>,
    saved: Saved,
    answers: bool,
    asked_after: Vec<u64>,
    heard: Time,
    playing: Option<&'static str>,
}

impl Talk {
    fn new(saved: Saved) -> Self {
        let mut talk = Self {
            now: Time::ZERO,
            opener: Opener::default(),
            present: vec!["saved", "windows"],
            saved,
            answers: true,
            asked_after: Vec::new(),
            heard: Time::ZERO,
            playing: None,
        };
        let choice = Choice {
            ways: [Way::Wasapi].into(),
            ..Choice::saved("Windows WASAPI", "saved")
        };
        talk.tell(Event::Wanted(Some(choice)));
        talk
    }

    fn listing(&self) -> Listing {
        let endpoint = |name: &&str| Endpoint {
            id: (*name).into(),
            name: (*name).into(),
            label: "".into(),
            adapter: "".into(),
            own: Some(FORMAT),
        };
        Listing {
            endpoints: self.present.iter().map(endpoint).collect(),
            default: Some("windows".into()),
            ..Listing::default()
        }
    }

    fn sounds(&mut self, name: &'static str) {
        self.tell(Event::Opened(FORMAT));
        self.tell(Event::Sound);
        self.heard = self.now;
        self.playing = Some(name);
    }

    fn tell(&mut self, event: Event) {
        for effect in self.opener.on_event(self.now, event) {
            match effect {
                Effect::Look => self.tell(Event::Listed(Some(self.listing()))),
                Effect::Open { device, .. } if &*device.name == "windows" => self.sounds("windows"),
                Effect::Open { .. } => match self.saved {
                    Saved::Refuses => self.tell(Event::Ended(ENDING)),
                    Saved::StaysSilent => self.tell(Event::Opened(FORMAT)),
                    Saved::Works => self.sounds("saved"),
                    Saved::DiesSoon => {
                        self.sounds("saved");
                        self.playing = None;
                        self.tell(Event::Ended(ENDING));
                    }
                },
                Effect::Close => {
                    self.playing = None;
                    self.tell(Event::Ended(ENDING));
                }
                Effect::Probe { device, way } => {
                    self.asked_after.push(self.now.since(self.heard));
                    assert!(self.asked_after.len() < 100, "asked again and again");
                    let call = Call::new(&device, way);
                    let works = self.saved != Saved::Refuses;
                    if self.answers {
                        self.tell(Event::Returned { call, works });
                    }
                }
                _ => {}
            }
        }
    }

    fn runs(&mut self, seconds: u64) {
        let until = self.now.after(seconds * 1_000);
        while let Some(wake) = self.opener.next_wake().filter(|wake| *wake <= until) {
            self.now = wake;
            if self.playing.is_some() {
                self.tell(Event::HeardUntil(wake));
            }
            self.tell(Event::Tick);
        }
    }
}

#[test]
fn a_microphone_that_dies_every_time_is_returned_to_ever_more_rarely() {
    let mut talk = Talk::new(Saved::Refuses);
    talk.saved = Saved::DiesSoon;
    talk.runs(200);
    assert_eq!(talk.asked_after, [2_000, 10_000, 60_000, 60_000, 60_000]);
}

#[test]
fn refusing_every_probe_also_backs_off() {
    let mut talk = Talk::new(Saved::Refuses);
    talk.runs(135);
    assert_eq!(talk.asked_after, [2_000, 12_000, 72_000, 132_000]);
    assert_eq!(talk.playing, Some("windows"));
}

#[test]
fn a_microphone_that_is_always_silent_costs_three_returns_until_the_devices_change() {
    let mut talk = Talk::new(Saved::StaysSilent);
    talk.runs(3_600);
    assert_eq!(talk.asked_after, [60_000; 3]);
    assert_eq!(talk.playing, Some("windows"));

    talk.present.push("another");
    talk.saved = Saved::Works;
    talk.tell(Event::DevicesChanged);
    assert_eq!(talk.playing, Some("saved"));
}

#[test]
fn a_saved_microphone_that_worked_is_asked_soon_whoever_notices_its_loss() {
    for list_first in [true, false] {
        let mut talk = Talk::new(Saved::Refuses);
        talk.saved = Saved::Works;
        talk.runs(20);
        assert_eq!(talk.playing, Some("saved"));

        talk.saved = Saved::Refuses;
        talk.answers = false;
        talk.asked_after.clear();
        if !list_first {
            talk.playing = None;
            talk.tell(Event::Ended(ENDING));
        }
        talk.present = vec!["windows"];
        talk.tell(Event::DevicesChanged);
        talk.present = vec!["saved", "windows"];
        talk.tell(Event::DevicesChanged);
        talk.runs(10);
        assert_eq!(talk.asked_after.first(), Some(&2_000));
    }
}

#[test]
fn a_hung_call_that_returns_lets_the_saved_microphone_be_asked() {
    let mut talk = Talk::new(Saved::Refuses);
    talk.answers = false;
    talk.runs(30);
    assert_eq!(talk.asked_after, [2_000]);

    talk.answers = true;
    talk.saved = Saved::Works;
    let call = Call {
        device: "saved".into(),
        way: Way::Wasapi,
    };
    talk.tell(Event::Returned { call, works: false });
    talk.runs(5);
    assert_eq!(talk.playing, Some("saved"));
}
