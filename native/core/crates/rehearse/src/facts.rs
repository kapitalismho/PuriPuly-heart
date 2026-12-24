use puripuly_catalog::SECRETS;
use puripuly_messages::Map;
use puripuly_puri::contract;
use puripuly_relay::PROTOCOL;
use puripuly_settings::{
    LANGUAGES, Settings, SttProvider, TranslationModel, llm_provider, secondary_source_languages,
};
use serde_json::{Value, json};

pub fn facts() -> Value {
    let recognizers: Map = SttProvider::ALL
        .iter()
        .map(|provider| {
            let second: Vec<_> = secondary_source_languages(provider, &[]).collect();
            (
                provider.as_str().to_owned(),
                json!({ "secondary_sources": second }),
            )
        })
        .collect();
    let routes = TranslationModel::ALL.iter().flat_map(|model| {
        let connections = model.connections().iter();
        connections.map(move |connection| {
            json!({
                "model": model,
                "connection": connection,
                "provider": llm_provider(model, connection),
            })
        })
    });
    let paths: Map = contract::setting_paths()
        .map(|(name, path)| (name.to_owned(), path.into()))
        .collect();
    json!({
        "app_version": env!("CARGO_PKG_VERSION"),
        "agent_protocol": PROTOCOL,
        "settings": Settings::default().to_json(),
        "setting_paths": paths,
        "secrets": SECRETS,
        "languages": LANGUAGES.iter().map(|language| language.code).collect::<Vec<_>>(),
        "recognizers": recognizers,
        "translation_routes": routes.collect::<Vec<_>>(),
        "actions": contract::actions(),
        "decision_seconds": contract::DECIDES_WITHIN.as_secs(),
    })
}
