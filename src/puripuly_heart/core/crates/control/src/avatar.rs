use std::sync::Arc;

use puripuly_base::Channel;
use puripuly_catalog::{Command, Selector, Status};
use puripuly_settings::{Connection, PeerSourceMode, Settings, SttProvider, TranslationModel};
use puripuly_vrchat::{Ticket, Wish};

use crate::answer::Answer;
use crate::core::{Edited, Plan, Shared};
use crate::runtime::Runtime;
use crate::work;

fn command<R: Runtime>(wish: Wish) -> (&'static str, Plan<R>) {
    let capture = |channel, enabled| Command::SetCapture {
        channel,
        enabled,
        accept_terms: false,
    };
    match wish {
        Wish::Talk(on) => ("capture.set", work::run_command(capture(Channel::Own, on))),
        Wish::Listen(on) => ("capture.set", work::run_command(capture(Channel::Peer, on))),
        Wish::Translation(enabled) => (
            "translation.set",
            work::run_command(Command::SetTranslation { enabled }),
        ),
        Wish::Captions(enabled) => (
            "overlay.set",
            work::run_command(Command::SetOverlay { enabled }),
        ),
        Wish::Preset(slot) => ("presets.apply", preset(slot.number())),
        wish => ("settings.apply", change(wish)),
    }
}

fn preset<R: Runtime>(slot: u8) -> Plan<R> {
    Plan::change(move |held| {
        if held.settings.active_preset() == Some(slot) {
            return Edited::Answer(Answer::noop());
        }
        crate::edits::apply_preset(held, &Selector::Slot(slot), None)
    })
}

fn change<R: Runtime>(wish: Wish) -> Plan<R> {
    Plan::change(move |held| {
        let mut settings = held.settings.clone();
        obey(&mut settings, wish);
        if settings == *held.settings {
            Edited::Answer(Answer::noop())
        } else {
            Edited::save(settings)
        }
    })
}

fn obey(settings: &mut Settings, wish: Wish) {
    let intent = &mut settings.intent;
    let languages = &mut intent.languages;
    let second = |code: Option<&str>| code.unwrap_or_default().to_owned();
    match wish {
        Wish::PeerSourceAuto(auto) => {
            languages.peer_source_mode = if auto {
                PeerSourceMode::Auto
            } else {
                PeerSourceMode::Manual
            };
        }
        Wish::OwnSource(code) => languages.source_language = code.to_owned(),
        Wish::OwnSecondSource(code) => languages.secondary_source_language = second(code),
        Wish::OwnTarget(code) => languages.target_language = code.to_owned(),
        Wish::OwnSecondTarget(code) => languages.secondary_target_language = second(code),
        Wish::PeerSource(code) => languages.peer_source_language = code.to_owned(),
        Wish::PeerTarget(code) => languages.peer_target_language = code.to_owned(),
        Wish::MuteSync(on) => intent.osc.vrc_mic_intercept = on,
        Wish::ChatboxSource(on) => intent.osc.chatbox_include_source = on,
        Wish::OwnRecognizer(name) => intent.stt.provider = SttProvider::from(name),
        Wish::PeerRecognizer(name) => intent.peer_stt.provider = SttProvider::from(name),
        Wish::Translator { model, connection } => {
            let connection = connection.map(Connection::from);
            translate_with(settings, TranslationModel::from(model), connection);
        }
        Wish::Talk(_)
        | Wish::Listen(_)
        | Wish::Translation(_)
        | Wish::Captions(_)
        | Wish::Preset(_) => {}
    }
    settings.settle();
}

fn translate_with(settings: &mut Settings, model: TranslationModel, wanted: Option<Connection>) {
    let translation = &mut settings.intent.translation;
    let supported = model.connections();
    if translation.model == model
        && wanted
            .as_ref()
            .is_none_or(|wanted| translation.connection == *wanted)
        && supported.contains(&translation.connection)
    {
        return;
    }
    if translation.model != model || supported.contains(&translation.connection) {
        translation
            .connection_history
            .insert(translation.model.clone(), translation.connection.clone());
    }
    let connection = wanted.or_else(|| translation.saved_connection(&model));
    let Some(connection) = connection else { return };
    if model == TranslationModel::CustomHttp && translation.model != model {
        translation.previous_llm_model = Some(translation.model.clone());
    }
    translation.choose(model, connection);
}

impl<R: Runtime> Shared<R> {
    pub fn avatar_wants(self: &Arc<Self>, ticket: Ticket, wish: Wish) {
        let (name, plan) = command(wish);
        let plan = plan.noted("by", "avatar").telling(move |answer, core| {
            let kept = matches!(answer.outcome.status, Status::Applied | Status::Noop);
            core.decided.push((ticket, kept));
            answer
        });
        self.change(|core| {
            if core.submit_own(name, plan).is_none() {
                core.decided.push((ticket, false));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    fn read(name: &str) -> Value {
        let values = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../../protocol/values/view"
        );
        serde_json::from_slice(&std::fs::read(format!("{values}/{name}.json")).unwrap()).unwrap()
    }

    fn patched(mut document: Value, changes: &Value) -> Value {
        for (path, value) in changes.as_object().unwrap() {
            let mut held = &mut document;
            for name in path.split('/') {
                let object = held.as_object_mut().unwrap();
                held = object.entry(name).or_insert(Value::Null);
            }
            *held = value.clone();
        }
        document
    }

    fn settings(document: &Value) -> Settings {
        Settings::from_json(document.as_object().unwrap()).unwrap()
    }

    fn wish(name: &str, value: &Value) -> Wish {
        let text = |value: &Value| value.as_str().map(|text| &*text.to_owned().leak());
        let code = text(value).unwrap_or_default();
        let second = Some(code).filter(|code| !code.is_empty());
        let on = value.as_bool().unwrap_or_default();
        match name {
            "peer_source_auto" => Wish::PeerSourceAuto(on),
            "mute_sync" => Wish::MuteSync(on),
            "chatbox_source" => Wish::ChatboxSource(on),
            "own_source" => Wish::OwnSource(code),
            "own_target" => Wish::OwnTarget(code),
            "peer_source" => Wish::PeerSource(code),
            "peer_target" => Wish::PeerTarget(code),
            "own_second_source" => Wish::OwnSecondSource(second),
            "own_second_target" => Wish::OwnSecondTarget(second),
            "own_recognizer" => Wish::OwnRecognizer(code),
            "peer_recognizer" => Wish::PeerRecognizer(code),
            "translator" => Wish::Translator {
                model: text(&value[0]).unwrap(),
                connection: text(&value[1]),
            },
            name => panic!("{name}"),
        }
    }

    #[test]
    fn an_avatar_changes_settings_as_in_python() {
        let base = &read("base")["settings"];
        let values = read("avatar");
        let cases = values["cases"].as_array().unwrap();
        assert!(cases.len() > 150);
        for case in cases {
            let mut after = settings(&patched(base.clone(), &case["settings"]));
            let mut expected = settings(&patched(after.to_json(), &case["stored"]));
            if case["stored"]
                .get("intent/translation/connection")
                .is_some()
            {
                expected.materialize_translation();
            }
            let name = case["wish"].as_str().unwrap();
            obey(&mut after, wish(name, &case["value"]));
            assert_eq!(after, expected, "{case}");
        }
    }
}
