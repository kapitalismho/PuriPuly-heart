mod times;
mod wired;

use puripuly_base::Time;
use puripuly_base::speech::Outcome;
use puripuly_network::{HttpClients, Secret};
use serde_json::{Value, json};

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
        let words = &service.vocabulary;
        let url = service.url(samples::channel(&case), words, &samples::source(&case));
        assert_eq!(url.as_str(), case["sent"]["url"], "{case}");
        let headers = headers(&service.key).unwrap();
        let sent = case["sent"]["headers"]["authorization"].as_str().unwrap();
        assert_eq!(headers["authorization"], *sent);
    }
}

const GLUED_IN_PYTHON: [(&str, &str); 2] = [
    ("hello worldhow are you", "hello world how are you"),
    ("ab", "a b"),
];

fn spaced(text: &Value) -> &str {
    let text = text.as_str().unwrap();
    GLUED_IN_PYTHON
        .iter()
        .find_map(|(glued, spaced)| (*glued == text).then_some(*spaced))
        .unwrap_or(text)
}

#[test]
fn answers_become_the_text_python_makes_of_them() {
    for case in values("deepgram/text.json") {
        let mut machine = machine::Deepgram::new(samples::channel(&case), false);
        machine.on_event(Time::ZERO, Event::Wire(WireEvent::Opened));
        let mut last = String::new();
        told_at(&mut machine, &case, |step, expected, told| {
            let place = format!("case {} {} step {step}", case["case"], case["channel"]);
            if let Some((transcript, settled)) = &told.guess {
                last = transcript.text[..*settled].to_owned();
            }
            if !expected["ended"].is_null() {
                let idle = expected["ended"]["cause"] == "deepgram_idle_result";
                if idle && told.lost.is_none() {
                    let text = &case["steps"][step]["channel"]["alternatives"][0]["transcript"];
                    assert_eq!(text, "", "{place}");
                    return;
                }
                let lost = told.lost.as_ref().expect(&place);
                let again = idle || expected["ended"]["again"] == true;
                assert_eq!(lost.again, again, "{place}");
                if expected["ended"]["cause"] == "deepgram_service_error" {
                    let category = failure::category_text(lost.failure.category);
                    assert_eq!(category, expected["ended"]["category"], "{place}");
                    assert_eq!(json!(lost.failure.status), expected["ended"]["status"]);
                }
                if expected["closed"]["text"].is_string() {
                    assert_eq!(last, spaced(&expected["closed"]["text"]), "{place}");
                }
                return;
            }
            match &told.closed {
                Some(Outcome::Final(transcript)) => {
                    assert_eq!(*transcript.text, *spaced(&expected["closed"]["text"]));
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
                    *spaced(&expected["settled"]["text"])
                );
            }
        });
    }
}
