use std::collections::BTreeSet;
use std::sync::{Arc, LazyLock};

use puripuly_base::{Channel, Time};
use puripuly_listening::machine::{Effect, Event, Machine};
use puripuly_listening::{Hearer, Phase, Plan, Reason, Trouble};
use puripuly_models::CPU_AUTO;
use puripuly_secrets::{Backend, Secret, SecretStore};
use puripuly_settings::{LANGUAGES, Settings, SttProvider};

static WITHOUT_KEYS: LazyLock<()> = LazyLock::new(|| {
    let names = std::env::vars().map(|(name, _)| name);
    for name in names.filter(|name| name.ends_with("_API_KEY")) {
        unsafe { std::env::remove_var(name) };
    }
});

struct Switch {
    channel: Channel,
    secrets: SecretStore,
    settings: Settings,
    machine: Machine,
    _folder: tempfile::TempDir,
}

impl Switch {
    async fn turned_on(channel: Channel, provider: SttProvider) -> (Self, Vec<Trouble>) {
        LazyLock::force(&WITHOUT_KEYS);
        let folder = tempfile::tempdir().unwrap();
        let mut settings = Settings::default();
        settings.intent.stt.provider = provider.clone();
        settings.intent.peer_stt.provider = provider;
        let mut switch = Self {
            channel,
            secrets: SecretStore::with_backend(Backend::EncryptedFile {
                path: folder.path().join("secrets.json"),
                passphrase: Secret::from("trial".to_owned()),
            }),
            settings,
            machine: Machine::new(channel),
            _folder: folder,
        };
        assert_eq!(switch.plan().await, []);
        let reported = switch.send(Event::Switch(true));
        (switch, reported)
    }

    async fn plan(&mut self) -> Vec<Trouble> {
        let plan = Plan::new(&self.settings, self.channel, &self.secrets).await;
        self.send(Event::Planned(Arc::new(plan)))
    }

    fn send(&mut self, event: Event) -> Vec<Trouble> {
        self.machine
            .on_event(Time::ZERO, event)
            .into_iter()
            .filter_map(|effect| match effect {
                Effect::Report(trouble) => Some(trouble),
                _ => None,
            })
            .collect()
    }
}

#[tokio::test]
async fn a_missing_key_is_reported_once_and_only_listen_stays_wanted() {
    for (channel, wanted) in [(Channel::Own, false), (Channel::Peer, true)] {
        let (mut switch, reported) = Switch::turned_on(channel, SttProvider::Soniox).await;
        assert_eq!(reported.len(), 1);
        assert_eq!(reported[0].reason, Reason::ProviderFailed);
        assert_eq!(reported[0].failure.code, "stt.credential_missing");
        let state = switch.machine.state();
        assert_eq!((state.wanted, &state.phase), (wanted, &Phase::Failed));
        switch.settings.intent.stt.vad_speech_threshold = 0.7;
        switch.settings.intent.desktop_audio.vad_speech_threshold = 0.7;
        assert_eq!(switch.plan().await, []);
        assert_eq!(switch.machine.state(), state);
    }
}

#[tokio::test]
async fn another_recognizer_after_a_failed_start_does_not_open_the_microphone() {
    let (mut talk, _) = Switch::turned_on(Channel::Own, SttProvider::Soniox).await;
    talk.settings.intent.stt.provider = SttProvider::Deepgram;
    talk.plan().await;
    let state = talk.machine.state();
    assert_eq!((state.wanted, &state.phase), (false, &Phase::Failed));
    talk.settings.intent.stt.provider = SttProvider::LocalCpuAuto;
    let plan = Plan::new(&talk.settings, Channel::Own, &talk.secrets).await;
    let effects = talk
        .machine
        .on_event(Time::ZERO, Event::Planned(Arc::new(plan)));
    assert_eq!(effects, []);
    let state = talk.machine.state();
    assert_eq!((state.wanted, state.phase), (false, Phase::Off));
    assert_eq!(state.trouble, None);
}

#[test]
fn automatic_cpu_recognition_obtains_one_model_for_each_side() {
    let mut settings = Settings::default();
    settings.intent.stt.provider = SttProvider::LocalCpuAuto;
    settings.intent.peer_stt.provider = SttProvider::LocalCpuAuto;
    for (own, peer, models) in [
        (
            "ja",
            "zh-CN",
            [
                "kanaria-v1.0-ja-q8",
                "fun-asr-nano-2512-q8-0-transcribe-cpu",
            ],
        ),
        (
            "vi",
            "ru",
            ["tinyasr-vi", "gigaam-v4-e2e-rnnt-q8-0-transcribe-cpu"],
        ),
        (
            "en",
            "ko",
            [
                "cohere-transcribe-2.0-nano-q8-0-transcribe-cpu",
                "tinyasr-ko",
            ],
        ),
        ("th", "ms", ["tinyasr-th-lo", "tinyasr-id-ms"]),
    ] {
        settings.intent.languages.source_language = own.into();
        settings.intent.languages.peer_source_language = peer.into();
        for (channel, model) in [Channel::Own, Channel::Peer].into_iter().zip(models) {
            let packages = Hearer::new(&settings, channel).packages();
            let ids: Vec<_> = packages.iter().map(|package| package.id()).collect();
            assert_eq!(ids, [model], "{own} {peer}");
        }
    }
}

#[test]
fn setup_provides_every_automatic_cpu_model() {
    let mut settings = Settings::default();
    settings.intent.stt.provider = SttProvider::LocalCpuAuto;
    let mut needed = BTreeSet::new();
    for language in LANGUAGES {
        settings.intent.languages.source_language = language.code.into();
        needed.extend(Hearer::new(&settings, Channel::Own).packages());
    }
    assert_eq!(needed, BTreeSet::from(CPU_AUTO));
}

#[tokio::test]
async fn automatic_cpu_recognition_refuses_a_language_without_a_model() {
    for channel in [Channel::Own, Channel::Peer] {
        let (mut switch, _) = Switch::turned_on(channel, SttProvider::LocalCpuAuto).await;
        switch.settings.intent.languages.source_language = "sv".into();
        switch.settings.intent.languages.peer_source_language = "sv".into();
        let reported = switch.plan().await;
        assert_eq!(reported.len(), 1);
        assert_eq!(reported[0].failure.code, "stt.language_unsupported");
        let state = switch.machine.state();
        assert_eq!((state.wanted, state.phase), (false, Phase::Failed));
        assert_eq!(Hearer::new(&switch.settings, channel).packages(), []);
    }
}

#[tokio::test]
async fn the_free_services_without_any_key_are_refused_to_talk_only() {
    let (talk, reported) = Switch::turned_on(Channel::Own, SttProvider::RollingFree).await;
    assert_eq!(reported.len(), 1);
    assert_eq!(talk.machine.state().phase, Phase::Failed);
    let (listen, reported) = Switch::turned_on(Channel::Peer, SttProvider::RollingFree).await;
    assert_eq!(reported, []);
    assert!(matches!(listen.machine.state().phase, Phase::Starting(_)));
}
