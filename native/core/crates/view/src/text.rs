use std::collections::HashMap;
use std::sync::LazyLock;

use puripuly_messages::text::{Message, Value};

type Texts = HashMap<String, String>;

macro_rules! catalog {
    ($locale:literal) => {
        (
            $locale,
            LazyLock::new(|| {
                serde_json::from_str(include_str!(concat!(
                    "../../../../../src/puripuly_heart/data/i18n/",
                    $locale,
                    ".json"
                )))
                .expect("bundled texts are a JSON object of strings")
            }),
        )
    };
}

static CATALOGS: [(&str, LazyLock<Texts>); 5] = [
    catalog!("en"),
    catalog!("ko"),
    catalog!("zh-CN"),
    catalog!("ja"),
    catalog!("ru"),
];

pub const LOCALES: [&str; 5] = ["en", "ko", "zh-CN", "ja", "ru"];

pub fn resolve_locale(locale: &str) -> &'static str {
    let base = locale.split('-').next().unwrap_or_default();
    [locale, base]
        .into_iter()
        .find_map(|wanted| LOCALES.into_iter().find(|known| *known == wanted))
        .unwrap_or("en")
}

pub fn known(id: &str) -> bool {
    CATALOGS[0].1.contains_key(id)
}

pub fn template(locale: &str, id: &str) -> Option<&'static str> {
    let resolved = resolve_locale(locale);
    CATALOGS
        .iter()
        .find(|(name, _)| *name == resolved)
        .and_then(|(_, texts)| texts.get(id))
        .or_else(|| CATALOGS[0].1.get(id))
        .map(String::as_str)
}

pub fn render(locale: &str, message: &Message) -> String {
    let template = template(locale, &message.id).unwrap_or(&message.id);
    if message.values.is_empty() {
        return template.to_owned();
    }
    fill(template, |name| {
        message.values.get(name).map(|value| plain(locale, value))
    })
    .unwrap_or_else(|| template.to_owned())
}

fn plain(locale: &str, value: &Value) -> String {
    match value {
        Value::Flag(true) => "True".to_owned(),
        Value::Flag(false) => "False".to_owned(),
        Value::Number(number) => number.to_string(),
        Value::Text(text) => text.clone(),
        Value::Message(message) => render(locale, message),
    }
}

fn fill(template: &str, value: impl Fn(&str) -> Option<String>) -> Option<String> {
    let mut text = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        text.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let close = after.find('}')?;
        text.push_str(&value(&after[..close])?);
        rest = &after[close + 1..];
    }
    text.push_str(rest);
    Some(text)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    #[test]
    fn locales_fall_back_to_the_base_language_and_then_to_english() {
        assert_eq!(resolve_locale("zh-CN"), "zh-CN");
        assert_eq!(resolve_locale("ko-KR"), "ko");
        assert_eq!(resolve_locale("zh-TW"), "en");
        assert_eq!(resolve_locale(""), "en");
    }

    #[test]
    fn every_language_has_the_same_texts_with_the_same_places() {
        let shape = |texts: &'static Texts| -> BTreeMap<_, _> {
            let places = |text: &'static str| -> BTreeSet<_> {
                let opened = text.split('{').skip(1);
                opened
                    .filter_map(|rest| rest.split_once('}'))
                    .map(|(name, _)| name)
                    .collect()
            };
            texts.iter().map(|(id, text)| (id, places(text))).collect()
        };
        let english = shape(&CATALOGS[0].1);
        for (locale, texts) in &CATALOGS[1..] {
            let shape = shape(texts);
            let differs = |id: &&String| shape.get(*id) != english.get(*id);
            let differing: BTreeSet<_> = english.keys().chain(shape.keys()).copied().collect();
            let differing: Vec<_> = differing.into_iter().filter(differs).collect();
            assert!(differing.is_empty(), "{locale}: {differing:?}");
        }
    }

    #[test]
    fn a_missing_value_leaves_the_sentence_unfilled() {
        let filled = Message::new("settings.gpu_device.unavailable").with("device", "gpu:7");
        let unfilled = Message::new("settings.gpu_device.unavailable").with("other", "gpu:7");
        assert!(render("en", &filled).contains("gpu:7"));
        assert!(render("en", &unfilled).contains("{device}"));
    }

    #[test]
    fn a_message_inside_a_message_is_written_in_the_same_language() {
        let message = Message::new("availability.credential_missing")
            .with("scope", Message::new("availability.scope.self"))
            .with("provider", Message::new("provider.deepgram"));
        let text = render("ko", &message);
        assert!(text.contains(template("ko", "availability.scope.self").unwrap()));
        assert!(text.contains(template("ko", "provider.deepgram").unwrap()));
        assert_eq!(render("ko", &Message::new("no.such.text")), "no.such.text");
    }
}
