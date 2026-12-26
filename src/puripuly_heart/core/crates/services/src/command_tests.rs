use std::sync::Arc;

use puripuly_base::Channel;
use puripuly_network::{HttpClients, Secret};
use puripuly_recognition::Service;
use puripuly_settings::{DeepgramStt, GEMINI_TRANSCRIBE_MODEL, SonioxStt, SttProvider};

use crate::stand_in::{COMMAND_WORD, StandIn, Talk};
use crate::{Builds, Deepgram, FreeTier, GeminiTranscribe, Qwen, Scribe, Soniox};

const OWN_WORD: &str = "ordinary";

fn key() -> Secret {
    Secret::new("key")
}

fn words() -> Vec<String> {
    vec![OWN_WORD.to_owned()]
}

fn scribe(address: &str) -> Scribe {
    Scribe::at(
        HttpClients::new(),
        address.to_owned(),
        key(),
        words(),
        false,
    )
}

enum Told {
    InAddress,
    AtOnce,
    WithSegment,
}

async fn told(server: &StandIn, mut talk: Talk, when: &Told) -> String {
    let mut caller = server.answer().await;
    let told = match when {
        Told::InAddress => caller.asked.uri().to_string(),
        Told::AtOnce => caller.read().await.to_string(),
        Told::WithSegment => {
            talk.is_ready().await;
            talk.begin(1);
            talk.sound(1);
            caller.read().await.to_string()
        }
    };
    drop(talk);
    told
}

async fn hears_other_words_in_a_command(
    when: Told,
    service: impl FnOnce(&str) -> Arc<dyn Service>,
) {
    let server = StandIn::new().await;
    let service = service(&format!("ws://127.0.0.1:{}", server.port));
    let ordinary = told(&server, Talk::open(&*service, Channel::Own), &when).await;
    let command = told(&server, Talk::open_command(&*service), &when).await;
    let has = |told: &str| (told.contains(OWN_WORD), told.contains(COMMAND_WORD));
    assert_eq!(has(&ordinary), (true, false), "{ordinary}");
    assert_eq!(has(&command), (false, true), "{command}");
}

#[tokio::test]
async fn a_command_is_heard_with_its_own_words() {
    hears_other_words_in_a_command(Told::AtOnce, |address| {
        let settings = SonioxStt {
            endpoint: address.to_owned(),
            ..SonioxStt::default()
        };
        Arc::new(Soniox::new(settings, words(), key(), HttpClients::new()))
    })
    .await;
    hears_other_words_in_a_command(Told::InAddress, |address| {
        let settings = DeepgramStt::default();
        let service = Deepgram::new(settings, words(), key(), HttpClients::new());
        Arc::new(service.at(address.parse().unwrap()))
    })
    .await;
    hears_other_words_in_a_command(Told::AtOnce, |address| {
        let http = HttpClients::new();
        let service = GeminiTranscribe::new(&http, key(), GEMINI_TRANSCRIBE_MODEL, words());
        Arc::new(service.at(address))
    })
    .await;
    hears_other_words_in_a_command(Told::WithSegment, |address| {
        let http = HttpClients::new();
        Arc::new(Qwen::at(http, address.to_owned(), key(), words()))
    })
    .await;
    hears_other_words_in_a_command(Told::InAddress, |address| Arc::new(scribe(address))).await;
    hears_other_words_in_a_command(Told::InAddress, |address| {
        let address = address.to_owned();
        let unused = || -> crate::Build { Box::new(|_| unreachable!("it has no key")) };
        let builds = Builds {
            scribe: Box::new(move |_| Arc::new(scribe(&address))),
            gemini: unused(),
            deepgram: unused(),
        };
        let tier = FreeTier::new(&[SttProvider::ElevenlabsScribe], builds);
        tier.set_key(&SttProvider::ElevenlabsScribe, Some(key()));
        Arc::new(tier)
    })
    .await;
}
