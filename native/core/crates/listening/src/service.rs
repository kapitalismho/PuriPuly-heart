use std::sync::Arc;

use puripuly_base::speech::Recognizer;
use puripuly_local::Local;
use puripuly_network::{HttpClients, Secret};
use puripuly_recognition as recognition;
use puripuly_services::{
    Build, Builds, Custom, Deepgram, FreeTier, GeminiTranscribe, Qwen, QwenHost, Scribe, Soniox,
};
use puripuly_settings::SttProvider;

use crate::plan::{Description, Keys, Service, member_key};

pub fn recognizer(description: &Description, revision: u64) -> Recognizer {
    Recognizer {
        provider: description.provider.as_str().into(),
        revision,
        source: description.source.clone(),
    }
}

pub fn service(
    description: &Description,
    keys: &Keys,
    http: &HttpClients,
    local: &Local,
) -> Arc<dyn recognition::Service> {
    let words = description.vocabulary.clone();
    let key = || {
        let given = keys.first().and_then(|(_, key)| key.as_ref());
        Secret::new(given.map_or("", |key| key.expose()))
    };
    match &description.service {
        Service::Local { device, .. } => {
            let words = words.into_iter().map(Arc::from).collect();
            local.service(description.provider.as_str(), device, words)
        }
        Service::Soniox(settings) => {
            Arc::new(Soniox::new(settings.clone(), words, key(), http.clone()))
        }
        Service::Deepgram(settings) => {
            Arc::new(Deepgram::new(settings.clone(), words, key(), http.clone()))
        }
        Service::Gemini { model } => Arc::new(GeminiTranscribe::new(http, key(), model, words)),
        Service::Scribe { tells_speakers } => {
            Arc::new(Scribe::new(http.clone(), key(), words, *tells_speakers))
        }
        Service::Qwen { host, .. } => {
            let host = QwenHost::Workspace(host.as_deref().unwrap_or_default());
            Arc::new(Qwen::new(http.clone(), host, key(), words))
        }
        Service::FreeTier { .. } => {
            let service = free_tier(description, http);
            hand_keys(&service, keys);
            Arc::new(service)
        }
        Service::Custom(settings) => Arc::new(Custom::new(
            description.provider.clone(),
            settings.clone(),
            key(),
            http.clone(),
        )),
        Service::Unknown => unreachable!("an unknown service is refused before it is made"),
    }
}

pub(crate) fn free_tier(description: &Description, http: &HttpClients) -> FreeTier {
    let Service::FreeTier {
        members,
        gemini_model,
        deepgram,
    } = &description.service
    else {
        unreachable!("only the free tier has members");
    };
    let tools = || (http.clone(), description.vocabulary.clone());
    let scribe: Build = {
        let (http, words) = tools();
        Box::new(move |key| Arc::new(Scribe::new(http.clone(), key, words.clone(), false)))
    };
    let gemini: Build = {
        let ((http, words), model) = (tools(), gemini_model.clone());
        Box::new(move |key| Arc::new(GeminiTranscribe::new(&http, key, &model, words.clone())))
    };
    let deepgram: Build = {
        let ((http, words), settings) = (tools(), deepgram.clone());
        Box::new(move |key| {
            let (settings, words) = (settings.clone(), words.clone());
            Arc::new(Deepgram::new(settings, words, key, http.clone()))
        })
    };
    let builds = Builds {
        scribe,
        gemini,
        deepgram,
    };
    FreeTier::new(members, builds)
}

pub(crate) fn hand_keys(service: &FreeTier, keys: &Keys) {
    for provider in [
        SttProvider::ElevenlabsScribe,
        SttProvider::GeminiTranscribe,
        SttProvider::Deepgram,
    ] {
        let named = keys
            .iter()
            .find(|(name, _)| member_key(&provider) == Some(*name));
        let key = named.and_then(|(_, key)| key.as_ref());
        service.set_key(&provider, key.map(|key| Secret::new(key.expose())));
    }
}
