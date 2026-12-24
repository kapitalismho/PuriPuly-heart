use serde_json::json;

use super::super::{StoredAccount, email};
use super::*;
use crate::exported::{list, text, values};

const REDIRECT: &str = "http://127.0.0.1:1455/auth/callback";
const HOST: &str = "urn:uuid:00000000-0000-4000-8000-000000000001";

fn account() -> Account {
    Account {
        client_id: Secret::from("app_client".to_owned()),
        refresh: Secret::from("old/refresh+".to_owned()),
    }
}

fn answer(case: &Value) -> Answer {
    Answer {
        status: case["status"].as_u64().unwrap() as u16,
        headers: Default::default(),
        body: text(&case["body"]).as_bytes().to_vec(),
    }
}

fn granted(tokens: &Tokens) -> Value {
    json!({
        "access": tokens.access.expose(),
        "refresh": tokens.refresh.expose(),
        "lives": tokens.ends_at as f64 / 1_000.0,
    })
}

fn failed(failure: &Failure, ends_session: bool) -> Value {
    json!({
        "failure": failure.code.strip_prefix("chatgpt_"),
        "status": failure.status,
        "ends_session": ends_session,
    })
}

#[test]
fn openai_is_asked_exactly_as_python_asks_it() {
    let values = values("chatgpt.json");
    for case in list(&values["authorizations"]) {
        let authorization = Authorization {
            state: text(&case["state"]).to_owned(),
            nonce: text(&case["nonce"]).to_owned(),
            verifier: text(&case["verifier"]).to_owned(),
        };
        let (client, hint) = (case["client_id"].as_str(), case["login_hint"].as_str());
        let url = authorization.url(REDIRECT, HOST, client, hint);
        assert_eq!(url, text(&case["url"]));
    }
    let verifier = text(&values["authorizations"][0]["verifier"]);
    let ours = [
        (
            TOKEN,
            exchange_form("app_client", "a/code+with &signs=", verifier, REDIRECT),
        ),
        (TOKEN, renewal_form(&account())),
        (REVOKE, revocation_form(&account())),
    ];
    for ((url, form), theirs) in ours.iter().zip(list(&values["asked"])) {
        assert_eq!(*url, text(&theirs["url"]));
        assert_eq!(form, text(&theirs["body"]));
    }
}

#[test]
fn token_answers_mean_what_they_mean_in_python() {
    let values = values("chatgpt.json");
    for case in list(&values["exchanges"]) {
        let ours = match exchanged(&answer(case), 0) {
            Ok(issued) => {
                let mut ours = granted(&issued.tokens);
                ours["plan"] = issued.plan_usage.into();
                ours["id_token"] = issued.id_token.into();
                ours
            }
            Err(failure) => failed(&failure, false),
        };
        assert_eq!(ours, case["result"], "{case}");
    }
    for case in list(&values["refreshes"]) {
        let result = &case["result"];
        match renewal(&answer(case), &account().refresh, 0) {
            Renewal::Granted(tokens) => {
                let mut ours = granted(&tokens);
                ours["plan"] = true.into();
                ours["id_token"] = result["id_token"].clone();
                assert_eq!(ours, *result, "{case}");
            }
            Renewal::ScopeMissing(_) => assert_eq!(result["plan"], false, "{case}"),
            Renewal::Ended(failure) => assert_eq!(failed(&failure, true), *result, "{case}"),
            Renewal::Failed(failure) => assert_eq!(failed(&failure, false), *result, "{case}"),
        }
    }
}

#[test]
fn only_an_identity_meant_for_this_sign_in_is_accepted() {
    let values = values("id_tokens.json");
    for case in list(&values["tokens"]) {
        let keys = list(&values["keys"]);
        let ours = match verified(text(&case["token"]), keys, "app_client", "nonce") {
            Some(identity) => json!({"subject": identity.subject, "email": identity.email}),
            None => json!({"failure": "invalid_id_token"}),
        };
        assert_eq!(ours, case["result"], "{}", case["name"]);
    }
}

#[test]
fn the_stored_account_is_the_one_python_stores() {
    for case in list(&values("chatgpt.json")["stored"]) {
        let grant = super::super::session::Grant {
            client_id: account().client_id,
            account: StoredAccount {
                subject: text(&case["subject"]).to_owned(),
                email: case["email"].as_str().map(str::to_owned),
            }
            .to_secret(),
            tokens: Tokens {
                access: Secret::from("access".to_owned()),
                refresh: Secret::from("refresh".to_owned()),
                ends_at: 0,
            },
        };
        let mut stored = serde_json::Map::new();
        for (name, value) in grant.parts() {
            match value {
                Some(value) => stored.insert(name.to_owned(), value.expose().into()),
                None => stored.remove(name),
            };
        }
        let mut theirs = case["secrets"].clone();
        let shown = email(&Secret::from(text(&theirs["chatgpt_account"]).to_owned()));
        assert_eq!(shown.as_deref(), case["shown"].as_str());
        for account in [
            &mut stored["chatgpt_account"],
            &mut theirs["chatgpt_account"],
        ] {
            *account = serde_json::from_str(text(account)).unwrap();
        }
        assert_eq!(Value::Object(stored), theirs);
    }
}
