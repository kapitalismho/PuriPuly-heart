use puripuly_translation::message;

use super::*;
use crate::exported::{list, text, values};

#[test]
fn openrouter_is_asked_and_understood_as_in_python() {
    let values = values("openrouter.json");
    let ours = &values["authorization"];
    let authorization = Authorization::of(
        text(&ours["verifier"]).to_owned(),
        text(&ours["state"]).to_owned(),
    );
    assert_eq!(authorization.url, text(&ours["url"]));
    let asked = &values["asked"][0];
    let body = question("a code", &authorization.verifier);
    let sent: Value = serde_json::from_str(&body).unwrap();
    let theirs: Value = serde_json::from_str(text(&asked["body"])).unwrap();
    assert_eq!((sent, KEYS), (theirs, text(&asked["url"])));
    for case in list(&values["answers"]) {
        let answer = Answer {
            status: case["status"].as_u64().unwrap() as u16,
            headers: Default::default(),
            body: text(&case["body"]).as_bytes().to_vec(),
        };
        let result = match key(&answer) {
            Ok(key) => json!({"key": key.expose()}),
            Err(failure) => json!({
                "reason": failure.code.strip_prefix("openrouter.auth."),
                "stage": failure.operation,
                "status": failure.status,
                "message": message(&failure).id,
            }),
        };
        assert_eq!(result, case["result"], "{case}");
    }
}
