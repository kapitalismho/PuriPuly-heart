mod wired;

use puripuly_base::Time;
use puripuly_base::speech::Outcome;
use puripuly_network::{HttpClients, Secret};

use super::*;
use crate::samples::{self, told_at, values};
use crate::session::{Event, Machine};
use crate::wire::WireEvent;

#[test]
fn requests_are_those_of_python() {
    for case in values("deepgram/requests.json") {
        let service = Deepgram::new(
            serde_json::from_value(case["settings"].clone()).unwrap(),
            samples::vocabulary(&case),
            Secret::new("test-key"),
            HttpClients::new(),
        );
        let url = service.url(samples::channel(&case), &samples::source(&case));
        assert_eq!(url.as_str(), case["sent"]["url"], "{case}");
        let headers = headers(&service.key).unwrap();
        let sent = case["sent"]["headers"]["authorization"].as_str().unwrap();
        assert_eq!(headers["authorization"], *sent);
    }
}

#[test]
fn answers_become_the_text_python_makes_of_them() {
    for case in values("deepgram/text.json") {
        let mut machine = machine::Deepgram::new(samples::channel(&case));
        machine.on_event(Time::ZERO, Event::Wire(WireEvent::Opened));
        let mut last = String::new();
        told_at(&mut machine, &case, |place, expected, told| {
            let place = format!("case {} {} step {place}", case["case"], case["channel"]);
            if let Some((transcript, settled)) = &told.guess {
                last = transcript.text[..*settled].to_owned();
            }
            if !expected["ended"].is_null() {
                let lost = told.lost.as_ref().expect(&place);
                assert_eq!(lost.again, expected["ended"]["again"], "{place}");
                if let Some(text) = expected["closed"]["text"].as_str() {
                    assert_eq!(last, text, "{place}");
                }
                return;
            }
            match &told.closed {
                Some(Outcome::Final(transcript)) => {
                    assert_eq!(
                        *transcript.text,
                        *expected["closed"]["text"].as_str().unwrap()
                    );
                }
                Some(Outcome::Empty) => assert_eq!(expected["closed"]["outcome"], "empty"),
                Some(_) => assert!(told.lost.is_some(), "{place}"),
                None => assert_eq!(told.guess.is_none(), expected["guess"].is_null(), "{place}"),
            }
            if let (Some((transcript, settled)), None) = (&told.guess, &told.closed) {
                let without_gaps = |text: &str| text.replace(' ', "");
                let expected = &expected["guess"];
                let shown = expected["shown"].as_str().unwrap();
                assert_eq!(
                    without_gaps(&transcript.text),
                    without_gaps(shown),
                    "{place}"
                );
                assert_eq!(
                    transcript.text[..*settled],
                    *expected["settled"]["text"].as_str().unwrap()
                );
            }
        });
    }
}
