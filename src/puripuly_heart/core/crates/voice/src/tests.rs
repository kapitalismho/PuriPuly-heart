use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use puripuly_accounts::Source;
use puripuly_base::{Channel, Failure, Time};
use puripuly_messages::{Message, Phrase, VoiceOutcome};
use puripuly_network::HttpClients;
use puripuly_secrets::{Backend, Secret, SecretStore, names};
use puripuly_settings::{
    self as settings, CheckOutcome, Connection, Evidence, LANGUAGES, Settings, TranslationModel,
    Verification,
};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio::time::Instant;
use uuid::Uuid;

use crate::decide::{Addresses, Decider, TrialKey, TrialKeys, TrialKeysRead};
use crate::feedback::{self, End, KNOWN_REASONS, Text};
use crate::hints::command_words;
use crate::journal::{self, Entry, Journal};
use crate::local::{Slot, confirm_preset, interpret};
use crate::machine::{Effect, Event, Machine, Microphone};
use crate::plan::{
    Control, Decision, Done, Goal, GoalReceipt, Observed, Omission, Receipt, Said, SwitchReceipt,
    Switches, Turn, Verdict, Wanted,
};
use crate::status::{Happened, LastCommand, LastDecision};
use crate::wire::{Frame, Kind};
use crate::{questions, wire};

fn values(name: &str) -> Value {
    let path = format!(
        "{}/../../../../../protocol/values/voice/{name}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn text(value: &Value) -> &str {
    value.as_str().unwrap()
}

fn rows(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}

fn catalogs(values: &Value) -> Vec<Vec<Slot>> {
    rows(&values["catalogs"])
        .iter()
        .map(|catalog| {
            rows(catalog)
                .iter()
                .zip(1..)
                .map(|(entry, slot)| Slot {
                    slot,
                    alias: text(&entry[0]).to_owned(),
                    revision: entry[1].as_i64().unwrap(),
                    language: None,
                })
                .collect()
        })
        .collect()
}

fn meant(result: Result<Option<Wanted>, &'static str>) -> Value {
    match result {
        Err(reason) => reason.into(),
        Ok(None) => Value::Null,
        Ok(Some(wanted)) => {
            let goals = wanted.goals.iter();
            let goals: Vec<_> = goals
                .map(|goal| json!([goal.intent(), goal.argument()]))
                .collect();
            let omissions: Vec<_> = wanted.omissions.iter().map(|part| part.as_str()).collect();
            json!({"goals": goals, "omissions": omissions})
        }
    }
}

fn differences(cases: usize, different: &[String]) {
    assert!(
        different.is_empty(),
        "{} of {cases} differ:\n{}",
        different.len(),
        different[..different.len().min(12)].join("\n")
    );
}

#[test]
fn a_sentence_means_what_is_recorded() {
    let values = values("phrases");
    let catalogs = catalogs(&values);
    let cases = rows(&values["cases"]);
    assert!(cases.len() > 1_500);
    let mut different = Vec::new();
    for case in cases {
        let (said, slots) = (
            text(&case[0]),
            &catalogs[case[1].as_u64().unwrap() as usize],
        );
        let found = meant(interpret(said, slots));
        let named: Vec<_> = (1..=3)
            .filter(|slot| confirm_preset(said, slots, *slot).is_ok())
            .collect();
        if found != case[2] || json!(named) != case[3] {
            different.push(format!("{case}\n  found {found} {named:?}"));
        }
    }
    differences(cases.len(), &different);
}

#[test]
fn an_answer_means_what_is_recorded() {
    let values = values("answers");
    let catalogs = catalogs(&values);
    let cases = rows(&values["cases"]);
    let mut different = Vec::new();
    for case in cases {
        let mut answers = values["usual"].clone();
        for (name, answer) in case[2].as_object().unwrap() {
            answers[name] = answer.clone();
        }
        let answers = answers.as_object().unwrap().iter();
        let answers = answers
            .map(|(name, answer)| (name.clone(), text(answer).to_owned()))
            .collect();
        let slots = &catalogs[case[1].as_u64().unwrap() as usize];
        let found = meant(questions::decode(text(&case[0]), slots, &answers).map(Some));
        if found != case[3] {
            different.push(format!("{case}\n  found {found}"));
        }
    }
    differences(cases.len(), &different);
}

fn spoken_slots() -> Vec<Slot> {
    [("중국어", None), ("일본어", None), ("", Some("en"))]
        .into_iter()
        .zip(1..)
        .map(|((alias, language), slot)| Slot {
            slot,
            alias: alias.to_owned(),
            revision: 1,
            language,
        })
        .collect()
}

fn local(said: &str) -> Option<Vec<Goal>> {
    interpret(said, &spoken_slots())
        .unwrap()
        .map(|wanted| wanted.goals)
}

const EVERYTHING_ON: Goal = Goal::All(Switches {
    talk: Some(true),
    listen: Some(true),
    translation: Some(true),
    captions: Some(true),
});
const EVERYTHING_OFF: Goal = Goal::All(Switches {
    talk: Some(false),
    listen: Some(false),
    translation: Some(false),
    captions: Some(false),
});
const THIRD: Goal = Goal::Preset {
    slot: 3,
    revision: 1,
};

#[test]
fn buttons_features_and_switches_mean_the_four_switches() {
    for said in [
        "버튼 다 켜 줘.",
        "버튼 4개 다 켜 줘.",
        "4개 버튼 켜줘.",
        "기능 다 켜져.",
        "버튼 4개 다 켜져.",
        "모든 스위치 켜 줘",
        "버튼 전부 활성화해 줘",
        "일단 버튼들 싹 다 켜 봐",
        "여기 버튼들도 다 켜 줄래?",
        "enable every single feature",
        "okay, activate all these buttons for me",
        "ボタンぜんぶ入れて",
        "機能を四つとも有効にして",
        "四个功能全部启用",
        "активируй все эти кнопки",
        "turn on all the buttons",
        "switch every button on",
        "turn on all four features",
        "ボタンを全部オンにして",
        "機能を全部オンにして",
        "4つのボタンをオンにして",
        "把按钮全部打开",
        "把功能全部打开",
        "所有开关都打开",
        "把按鈕全部打開",
        "включи все кнопки",
        "включи все переключатели",
    ] {
        assert_eq!(local(said), Some(vec![EVERYTHING_ON]), "{said}");
    }
    for said in [
        "버튼 다 꺼줘.",
        "기능 다 꺼져.",
        "버튼 싹 다 꺼 버려",
        "기능 전부 비활성화해 줘",
        "shut off all the buttons",
        "機能を全部無効にして",
        "把按钮统统关掉",
        "деактивируй все функции",
        "turn off all the buttons",
        "ボタンを全部オフにして",
        "把按钮全部关掉",
        "關閉所有功能",
        "выключи все кнопки",
    ] {
        assert_eq!(local(said), Some(vec![EVERYTHING_OFF]), "{said}");
    }
    for said in [
        "버튼 켜 줘",
        "기능 다 켜져?",
        "버튼 다 켜져 있어?",
        "위에 2개 버튼 꺼 줘.",
        "자막은 빼고 꺼 줘",
        "turn on the button",
        "ボタンをオンにして",
        "打开按钮",
        "включи кнопку",
    ] {
        assert_eq!(local(said), None, "{said}");
    }
    let but_captions = Goal::All(Switches::all(true).with(Control::Captions, None));
    for said in [
        "자막은 빼고 버튼 다 켜 줘",
        "turn on all the buttons except captions",
        "字幕以外ボタンを全部オンにして",
        "除了字幕以外，所有按钮都打开",
        "включи все кнопки кроме субтитров",
        "자막만 놔두고 나머지 버튼은 다 켜 줘",
        "turn on every button but leave captions alone",
        "字幕はそのままで他のボタンは全部つけて",
        "字幕别动，其他按钮都打开",
        "субтитры не трогай, остальные кнопки включи",
    ] {
        assert_eq!(local(said), Some(vec![but_captions]), "{said}");
    }
    let voices = vec![
        Goal::Switch(Control::Talk, false),
        Goal::Switch(Control::Listen, false),
    ];
    for said in [
        "내 말이랑 상대방 말 꺼줘.",
        "토크랑 리슨 꺼줘.",
        "turn off my voice and the other person",
        "自分の声と相手の声をオフにして",
        "把我的声音和对方的声音关掉",
        "выключи мой голос и голос собеседника",
    ] {
        assert_eq!(local(said), Some(voices.clone()), "{said}");
    }
}

#[test]
fn a_switch_answers_to_every_name_the_app_shows() {
    for (locale, before, after) in [
        ("ko", "", " 꺼 줘"),
        ("en", "turn off ", ""),
        ("ja", "", "をオフにして"),
        ("zh-CN", "关闭", ""),
        ("ru", "выключи ", ""),
    ] {
        for (control, label) in [
            (Control::Talk, "stt"),
            (Control::Listen, "peer"),
            (Control::Translation, "trans"),
            (Control::Captions, "overlay"),
        ] {
            for id in [
                format!("dashboard.{label}_label"),
                format!("voice.feedback.item.{}", control.as_str()),
            ] {
                let name = puripuly_view::render(locale, &Message::new(id));
                let said = format!("{before}{name}{after}");
                assert_eq!(
                    local(&said),
                    Some(vec![Goal::Switch(control, false)]),
                    "{said}"
                );
            }
        }
    }
}

#[test]
fn a_switch_may_be_called_a_button_or_a_feature() {
    for (said, control, on) in [
        ("말하기 버튼 켜 줘", Control::Talk, true),
        ("토크 버튼은 꺼 줘", Control::Talk, false),
        ("리슨 기능 좀 켜 줄래", Control::Listen, true),
        ("번역 스위치 끄자", Control::Translation, false),
        ("자막 버튼도 켜 줘", Control::Captions, true),
        ("turn the talk button on", Control::Talk, true),
        ("enable the listen feature", Control::Listen, true),
        (
            "switch off the translation button",
            Control::Translation,
            false,
        ),
        ("turn the captions button off", Control::Captions, false),
        ("トークボタンをオンにして", Control::Talk, true),
        ("リッスン機能をつけて", Control::Listen, true),
        ("翻訳のボタンを切って", Control::Translation, false),
        ("字幕スイッチをオフにして", Control::Captions, false),
        ("把说话按钮打开", Control::Talk, true),
        ("打开聆听功能", Control::Listen, true),
        ("关掉翻译按钮", Control::Translation, false),
        ("字幕开关关掉", Control::Captions, false),
        ("把字幕按鈕打開", Control::Captions, true),
        ("включи кнопку речь", Control::Talk, true),
        ("включи функцию слушание", Control::Listen, true),
        ("выключи кнопку перевод", Control::Translation, false),
        ("выключи кнопку субтитры", Control::Captions, false),
    ] {
        assert_eq!(local(said), Some(vec![Goal::Switch(control, on)]), "{said}");
    }
    let with_captions = vec![THIRD, Goal::Switch(Control::Captions, true)];
    for said in [
        "3번 프리셋 쓰고 자막 버튼도 켜 줘",
        "use preset 3 and turn the captions button on",
        "プリセット3を使って字幕ボタンもつけて",
        "用预设3，字幕按钮也打开",
        "поставь пресет 3 и включи кнопку субтитры",
    ] {
        assert_eq!(local(said), Some(with_captions.clone()), "{said}");
    }
    let but_captions = Goal::All(Switches::all(true).with(Control::Captions, None));
    for said in [
        "자막 버튼 빼고 전부 켜 줘",
        "turn on everything except the captions button",
        "字幕ボタン以外は全部オンにして",
        "除了字幕按钮，全部打开",
        "включи всё, кроме кнопки субтитров",
    ] {
        assert_eq!(local(said), Some(vec![but_captions]), "{said}");
    }
    for said in [
        "말하기 버튼 켜지 마",
        "don't turn on the talk button",
        "トークボタンをオンにしないで",
        "不要打开说话按钮",
        "не включай кнопку речь",
    ] {
        assert_eq!(
            interpret(said, &spoken_slots()),
            Err("prohibition"),
            "{said}"
        );
    }
    for said in [
        "말하기 버튼이 어디야?",
        "where is the talk button",
        "トークボタンはどこ？",
        "说话按钮在哪里",
        "где кнопка речь?",
    ] {
        assert_eq!(local(said), None, "{said}");
    }
}

#[test]
fn an_unnamed_preset_answers_to_the_only_language_it_translates_into() {
    for said in [
        "영어 프리셋으로 바꿔 줘.",
        "프리셋 영어로.",
        "영어 프리셋으로",
        "switch to the English preset",
        "英語プリセットに切り替えて",
        "切换到英语预设",
        "切換到英語預設",
        "переключись на английский пресет",
        "영어 프리셋 좀 불러 줘",
        "프리셋 3 켜 줘",
        "load up the English preset",
        "英語のプリセットを呼び出して",
        "调出英语预设",
        "открой английский пресет",
    ] {
        assert_eq!(local(said), Some(vec![THIRD]), "{said}");
    }
    assert_eq!(
        local("기능 다 켜 주고 프리셋 영어로."),
        Some(vec![EVERYTHING_ON, THIRD])
    );
    assert_eq!(
        local("프리셋 3로 바꿔 주고 버튼 다 켜 줘."),
        Some(vec![THIRD, EVERYTHING_ON])
    );
    assert_eq!(local("영어로 바꿔 줘."), None);

    let mut settings = Settings::default();
    let saved = |target: &str| {
        let mut settings = Settings::default();
        target.clone_into(&mut settings.intent.languages.target_language);
        settings.snapshot().ok()
    };
    for (slot, target) in [(0, "ja"), (1, "en"), (2, "en")] {
        settings.intent.presets.slots[slot].configuration = saved(target);
    }
    settings.intent.presets.slots[1].alias = "Lab".to_owned();
    let languages = |settings: &Settings| {
        let slots = crate::decide::slots(settings);
        slots.iter().map(|slot| slot.language).collect::<Vec<_>>()
    };
    assert_eq!(languages(&settings), [Some("ja"), None, None]);
    settings.intent.presets.slots[1].configuration = saved("ko");
    assert_eq!(languages(&settings), [Some("ja"), None, Some("en")]);
}

fn answered(said: &str, told: &[(&str, &str)]) -> Result<(Vec<Goal>, bool), &'static str> {
    let mut answers = values("answers")["usual"].clone();
    for (name, answer) in told {
        answers[name] = (*answer).into();
    }
    let answers = answers.as_object().unwrap().iter();
    let answers = answers
        .map(|(name, answer)| (name.clone(), text(answer).to_owned()))
        .collect();
    let wanted = questions::decode(said, &spoken_slots(), &answers)?;
    let unclear = wanted.omissions.contains(&Omission::Unclear);
    Ok((wanted.goals, unclear))
}

#[test]
fn a_model_answer_is_dropped_only_where_the_words_contradict_it() {
    let (talk, listen) = (Control::Talk, Control::Listen);
    let mic_on = [("talk", "on"), ("capture", "talk")];
    for said in [
        "토크 살려 줘",
        "bring my headset input alive",
        "喋るやつを起こして",
        "让我能说话",
        "пусть меня слышат",
    ] {
        let on = vec![Goal::Switch(talk, true)];
        assert_eq!(answered(said, &mic_on), Ok((on, false)), "{said}");
    }
    for said in [
        "귀 닫아 줘",
        "silence that",
        "そっちは要らない",
        "那个不要了",
        "убери это",
    ] {
        let off = vec![Goal::Switch(listen, false)];
        assert_eq!(
            answered(said, &[("listen", "off")]),
            Ok((off, false)),
            "{said}"
        );
    }
    for said in [
        "버튼들 다 켜 봐",
        "every button on please",
        "ボタン全部オンで頼む",
        "按钮都给我打开",
        "все кнопки включи быстро",
    ] {
        let on = vec![EVERYTHING_ON];
        assert_eq!(answered(said, &[("all", "on")]), Ok((on, false)), "{said}");
    }

    for said in [
        "화면에 뜨는 글자 좀 숨겨줘",
        "Could you hide the captions over my view?",
        "字幕を表示して",
        "把屏幕上的文字隐藏起来",
        "убери текст с экрана",
    ] {
        let all_on = [("all", "on"), ("capture", "both")];
        assert_eq!(answered(said, &all_on), Err("unbound_all"), "{said}");
        assert_eq!(answered(said, &mic_on), Err("unbound_microphone"), "{said}");
    }

    for said in [
        "내 마이크로 내 목소리만 들어 줄래?",
        "start my mic",
        "相手の声を聞き取って",
        "打开我的麦克风",
        "включи мой микрофон",
    ] {
        let all_on = [("all", "on"), ("capture", "both")];
        assert_eq!(answered(said, &all_on), Err("unbound_all"), "{said}");
    }

    let both_on = [("talk", "on"), ("listen", "on"), ("capture", "both")];
    for said in [
        "내 마이크로 듣기 시작해 줘",
        "start my mic",
        "自分のマイクをオンにして",
        "打开我的麦克风",
        "включи мой микрофон",
    ] {
        let mine = vec![Goal::Switch(talk, true)];
        assert_eq!(answered(said, &both_on), Ok((mine, true)), "{said}");
    }
    for said in [
        "상대방 목소리 인식 켜 줘",
        "turn on partner recognition",
        "相手の声をオンにして",
        "打开对方的声音",
        "включи речь собеседника",
    ] {
        let theirs = vec![Goal::Switch(listen, true)];
        assert_eq!(answered(said, &both_on), Ok((theirs, true)), "{said}");
    }
    for said in [
        "토크랑 리슨 켜 줘",
        "turn on talk and listen",
        "トークとリッスンをオンにして",
        "打开说话和聆听",
        "включи речь и слушание",
    ] {
        let two = vec![Goal::Switch(talk, true), Goal::Switch(listen, true)];
        assert_eq!(answered(said, &both_on), Ok((two, false)), "{said}");
    }

    let preset_and_mic = [("preset", "3"), ("talk", "on"), ("capture", "none")];
    assert_eq!(
        answered("프리셋 3로 바꾸고 마이크도 어떻게 좀", &preset_and_mic),
        Ok((vec![THIRD], true))
    );
    assert_eq!(answered("버튼 켜 줘", &[("all", "on")]), Err("unbound_all"));
    assert_eq!(
        answered(
            "换到预设3，再把按钮全部打开",
            &[("preset", "3"), ("all", "on")]
        ),
        Ok((vec![THIRD, EVERYTHING_ON], false))
    );
    for said in [
        "프리셋 3가 되면 마이크 켜 줘",
        "if preset 3 works turn on my mic",
        "プリセット3にできたらマイクをオンにして",
        "如果预设3可以就打开麦克风",
        "если пресет 3 готов, включи микрофон",
    ] {
        let told = [("preset", "3"), ("talk", "on"), ("capture", "talk")];
        assert_eq!(answered(said, &told), Err("uncertain_capture"), "{said}");
    }
    assert_eq!(
        answered(
            "영어로 말해",
            &[
                ("directions", "both"),
                ("primary_value", "en"),
                ("talk", "on"),
                ("capture", "talk")
            ]
        ),
        Ok((vec![Goal::BothLanguages("en")], true))
    );
}

struct NoTrial;

impl TrialKeys for NoTrial {
    fn read(&self, _: &Settings, _: Source) -> TrialKeysRead {
        Box::pin(async { Ok(None) })
    }
}

struct Trial(Source, Result<TrialKey, ()>);

impl TrialKeys for Trial {
    fn read(&self, _: &Settings, account: Source) -> TrialKeysRead {
        let found = match &self.1 {
            Ok(key) => Ok((account == self.0).then(|| key.clone())),
            Err(()) => Err(Failure::new(
                "secrets",
                "read",
                "unreadable",
                puripuly_base::FailureCategory::Unavailable,
            )),
        };
        Box::pin(async { found })
    }
}

fn verified(provider: &str, name: &str, key: &str) -> Verification {
    Verification::Checked(Box::new(Evidence {
        outcome: CheckOutcome::Verified,
        provider: provider.to_owned(),
        secret_key: name.to_owned(),
        secret_revision: None,
        secret_fingerprint: Some(Secret::from(key.to_owned()).fingerprint()),
        verifier_context: Map::from_iter([("flow".to_owned(), "test".into())]),
        verifier_evidence: Map::new(),
    }))
}

fn settings_with(slots: &[Slot]) -> Settings {
    let mut settings = Settings::default();
    for (known, slot) in settings.intent.presets.slots.iter_mut().zip(slots) {
        (known.slot, known.revision) = (slot.slot, slot.revision);
        known.alias = slot.alias.clone();
    }
    settings
}

struct Bench {
    decider: Decider,
    listener: TcpListener,
    settings: watch::Sender<Arc<Settings>>,
    _folder: tempfile::TempDir,
}

async fn bench(settings: Settings, held: &[(&str, &str)], trial: Arc<dyn TrialKeys>) -> Bench {
    let folder = tempfile::tempdir().unwrap();
    let secrets = SecretStore::with_backend(Backend::EncryptedFile {
        path: folder.path().join("secrets.json"),
        passphrase: Secret::from("test".to_owned()),
    });
    for (name, key) in held {
        secrets
            .set(name, Secret::from((*key).to_owned()))
            .await
            .unwrap();
    }
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = |path| {
        let port = listener.local_addr().unwrap().port();
        reqwest::Url::parse(&format!("http://127.0.0.1:{port}/{path}")).unwrap()
    };
    let addresses = Addresses {
        openrouter: address("openrouter_decider"),
        gemini: address("gemini_decision"),
    };
    let (settings, watched) = watch::channel(Arc::new(settings));
    Bench {
        decider: Decider {
            settings: watched,
            secrets,
            trial_keys: trial,
            http: HttpClients::new(),
            addresses,
        },
        listener,
        settings,
        _folder: folder,
    }
}

struct Received {
    path: String,
    headers: Vec<(String, String)>,
    body: String,
}

impl Received {
    fn header(&self, name: &str) -> Option<&str> {
        let mut headers = self.headers.iter();
        headers
            .find(|(known, _)| known == name)
            .map(|(_, value)| value.as_str())
    }
}

async fn next_question(listener: &TcpListener) -> (Received, TcpStream) {
    let patience = Duration::from_secs(5);
    let (mut stream, _) = tokio::time::timeout(patience, listener.accept())
        .await
        .expect("no question came")
        .unwrap();
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        head.push(stream.read_u8().await.unwrap());
    }
    let head = String::from_utf8(head).unwrap();
    let mut lines = head.lines();
    let path = lines.next().unwrap().split(' ').nth(1).unwrap()[1..].to_owned();
    let headers: Vec<_> = lines
        .filter_map(|line| line.split_once(": "))
        .map(|(name, value)| (name.to_lowercase(), value.to_owned()))
        .collect();
    let mut received = Received {
        path,
        headers,
        body: String::new(),
    };
    let length = received.header("content-length").unwrap().parse().unwrap();
    let mut asked = vec![0; length];
    stream.read_exact(&mut asked).await.unwrap();
    received.body = String::from_utf8(asked).unwrap();
    (received, stream)
}

async fn reply(mut stream: TcpStream, status: u64, body: &str) {
    let head = format!(
        "HTTP/1.1 {status} Answer\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.write_all(body.as_bytes()).await.unwrap();
    stream.shutdown().await.unwrap();
}

async fn answer_next(listener: &TcpListener, status: u64, body: &str) -> Received {
    let (received, stream) = next_question(listener).await;
    reply(stream, status, body).await;
    received
}

fn asks_only(service: &str, slots: &[Slot]) -> (Settings, [(&'static str, &'static str); 1]) {
    let mut settings = settings_with(slots);
    let verification = &mut settings.state.provider_verification;
    let name = if service == "gemini_decision" {
        verification.gemini = verified("gemini", names::GEMINI, "synthetic");
        names::GEMINI
    } else {
        verification.openrouter = verified("openrouter", names::OPENROUTER, "synthetic");
        settings.intent.translation.model = TranslationModel::Gemma4;
        settings.intent.translation.connection = Connection::Openrouter;
        names::OPENROUTER
    };
    (settings, [(name, "synthetic")])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_service_is_asked_byte_for_byte_as_recorded() {
    let catalogs = catalogs(&values("phrases"));
    for case in rows(&values("requests")) {
        let service = text(&case["service"]);
        let slots = &catalogs[case["catalog"].as_u64().unwrap() as usize];
        let asked = questions::ask(
            if service == "gemini_decision" {
                questions::Service::Gemini
            } else {
                questions::Service::OpenRouter
            },
            text(&case["text"]),
            slots,
        );
        let user = (service != "gemini_decision").then_some("someone");
        let body = match user {
            Some(user) => {
                crate::decide::openrouter_body(&asked.state, &asked.questions, Some(user))
            }
            None => crate::decide::gemini_body(&asked.state, &asked.questions),
        };
        assert_eq!(body.to_string(), text(&case["body"]));

        let (settings, held) = asks_only(service, slots);
        let bench = bench(settings, &held, Arc::new(NoTrial)).await;
        let deciding = bench.decider.decide(text(&case["text"]).into(), &|_| {});
        let (decision, received) = tokio::join!(deciding, answer_next(&bench.listener, 501, "{}"));
        assert_eq!(received.path, service);
        for (name, expected) in case["headers"].as_object().unwrap() {
            assert_eq!(received.header(name), expected.as_str(), "{service} {name}");
        }
        let without_user = text(&case["body"]).replace(",\"user\":\"someone\"", "");
        assert_eq!(received.body, without_user);
        let refused = Verdict::Unavailable("check_classifier_access".into());
        assert_eq!(decision.verdict, refused);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_service_answer_ends_as_in_python() {
    let values = values("answers");
    let slots = &catalogs(&values)[0];
    let mut different = Vec::new();
    let cases = rows(&values["responses"]);
    let mut benches = Vec::new();
    for service in ["openrouter_decider", "gemini_decision"] {
        let (settings, held) = asks_only(service, slots);
        benches.push((service, bench(settings, &held, Arc::new(NoTrial)).await));
    }
    for case in cases {
        let service = text(&case["service"]);
        let mut known = benches.iter();
        let (_, bench) = known.find(|(name, _)| *name == service).unwrap();
        let tries = Mutex::new(Vec::new());
        let tried = |trial| tries.lock().unwrap().push(trial);
        let deciding = bench
            .decider
            .decide("Make those words on the page vanish".into(), &tried);
        let answering = answer_next(
            &bench.listener,
            case["status"].as_u64().unwrap(),
            text(&case["body"]),
        );
        let (decision, _) = tokio::join!(deciding, answering);
        assert_eq!(decision.route.unwrap(), service);
        let status = decision.verdict.as_str();
        let outcome = decision.verdict.reason().map_or(status, |reason| reason);
        assert_eq!(routes(&tries).pop(), Some((service, outcome)));
        let found = match decision.verdict {
            Verdict::Accepted(wanted) => json!([status, meant(Ok(Some(wanted)))]),
            verdict => json!([status, verdict.reason()]),
        };
        if found != case["result"] {
            different.push(format!("{case}\n  found {found}"));
        }
    }
    differences(cases.len(), &different);
}

fn routes(tries: &Mutex<Vec<journal::Trial>>) -> Vec<(&'static str, &'static str)> {
    let tries = tries.lock().unwrap();
    tries
        .iter()
        .map(|trial| (trial.route, trial.outcome))
        .collect()
}

async fn asked_with(bench: &Bench, status: u64, body: &str) -> (Decision, Received) {
    let deciding = bench.decider.decide("Do the usual thing".into(), &|_| {});
    tokio::join!(deciding, answer_next(&bench.listener, status, body))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_openrouter_key_is_the_one_translation_uses_or_the_only_verified_one() {
    let trial = |account| {
        let key = TrialKey {
            key: Secret::from("trial".to_owned()),
            user: Some("someone".to_owned()),
        };
        Arc::new(Trial(account, Ok(key)))
    };
    let own = [(names::OPENROUTER, "synthetic")];
    let (own_only, _) = asks_only("openrouter_decider", &[]);

    let mut elsewhere = own_only.clone();
    elsewhere.intent.translation.model = TranslationModel::ManagedGemma;
    let ambiguous = bench(elsewhere.clone(), &own, trial(Source::Qq)).await;
    let decision = ambiguous
        .decider
        .decide("Do the usual thing".into(), &|_| {})
        .await;
    let expected = Verdict::Unavailable("ambiguous_openrouter_account".into());
    assert_eq!(decision.verdict, expected);

    let mut managed = own_only.clone();
    managed.intent.translation.connection = Connection::Managed;
    let used = bench(managed.clone(), &own, trial(Source::Discord)).await;
    let (_, received) = asked_with(&used, 500, "").await;
    assert_eq!(received.header("authorization"), Some("Bearer trial"));
    assert!(received.body.ends_with(",\"user\":\"someone\"}"));

    let used = bench(own_only.clone(), &own, trial(Source::Discord)).await;
    let (_, received) = asked_with(&used, 500, "").await;
    assert_eq!(received.header("authorization"), Some("Bearer synthetic"));

    let no_key = Verdict::Unavailable("connect_voice_classifier".into());
    let connection = &mut managed.state.managed_connection;
    connection.active_managed_expires_at = Some("2026-01-01T00:00:00Z".to_owned());
    let expired = managed.clone();
    let connection = &mut managed.state.managed_connection;
    connection.active_managed_expires_at = None;
    connection.pending_delivery_ack_source = Some("discord".to_owned());
    let changed_key = [(names::OPENROUTER, "another")];
    for (settings, held, keys) in [
        (expired, own, trial(Source::Discord)),
        (managed, own, trial(Source::Discord)),
        (own_only.clone(), changed_key, trial(Source::Discord)),
        (Settings::default(), own, trial(Source::Discord)),
    ] {
        let mut settings = settings;
        if settings == Settings::default() {
            settings.intent.translation.model = TranslationModel::Gemma4;
            settings.intent.translation.connection = Connection::Openrouter;
        }
        let bench = bench(settings, &held, keys).await;
        let decision = bench
            .decider
            .decide("Do the usual thing".into(), &|_| {})
            .await;
        assert_eq!(decision.verdict, no_key);
    }

    let mut managed = own_only;
    managed.intent.translation.connection = Connection::Managed;
    let unreadable = bench(managed, &own, Arc::new(Trial(Source::Discord, Err(())))).await;
    let decision = unreadable
        .decider
        .decide("Do the usual thing".into(), &|_| {})
        .await;
    let expected = Verdict::Unavailable("check_credential_storage".into());
    assert_eq!(decision.verdict, expected);
}

fn hold_clock() -> mpsc::Sender<()> {
    let (held, dropped) = mpsc::channel();
    let longest = Duration::from_secs(20);
    tokio::task::spawn_blocking(move || dropped.recv_timeout(longest));
    held
}

#[tokio::test(start_paused = true)]
async fn a_slow_service_leaves_time_for_the_next_and_a_changed_setting_ends_the_question() {
    let held = Mutex::new(Some(hold_clock()));
    let (mut settings, _) = asks_only("openrouter_decider", &[]);
    settings.intent.translation.connection = Connection::Managed;
    settings.state.provider_verification.gemini = verified("gemini", names::GEMINI, "second");
    let trial = TrialKey {
        key: Secret::from("trial".to_owned()),
        user: None,
    };
    let trial = Arc::new(Trial(Source::Discord, Ok(trial)));
    let bench = bench(settings.clone(), &[(names::GEMINI, "second")], trial).await;
    let began = Instant::now();
    let silent_then_refused = async {
        let (first, kept) = next_question(&bench.listener).await;
        assert_eq!(first.path, "openrouter_decider");
        held.lock().unwrap().take();
        let received = answer_next(&bench.listener, 401, "").await;
        drop(kept);
        received
    };
    let tries = Mutex::new(Vec::new());
    let tried = |trial: journal::Trial| {
        held.lock().unwrap().replace(hold_clock());
        tries.lock().unwrap().push(trial);
    };
    let took = || -> Vec<_> {
        let tries = tries.lock().unwrap();
        tries.iter().map(|trial| trial.took_ms).collect()
    };
    let deciding = bench.decider.decide("Do the usual thing".into(), &tried);
    let (decision, received) = tokio::join!(deciding, silent_then_refused);
    assert_eq!(received.path, "gemini_decision");
    assert_eq!(decision.route, Some("gemini_decision"));
    let expected = [
        ("openrouter_decider", "route_timeout"),
        ("gemini_decision", "check_classifier_access"),
    ];
    assert_eq!(routes(&tries), expected);
    assert_eq!(took(), [2_200, 0]);
    assert_eq!(began.elapsed(), Duration::from_millis(2_200));

    let never = async {
        let (_, kept) = next_question(&bench.listener).await;
        held.lock().unwrap().take();
        kept
    };
    let with_gemini = settings.clone();
    settings.state.provider_verification.gemini = Verification::Unknown;
    bench.settings.send_replace(Arc::new(settings.clone()));
    tries.lock().unwrap().clear();
    let began = Instant::now();
    let deciding = bench.decider.decide("Do the usual thing".into(), &tried);
    let (decision, _kept) = tokio::join!(deciding, never);
    assert_eq!(decision.verdict, Verdict::Unavailable("deadline".into()));
    assert_eq!(routes(&tries), [("openrouter_decider", "route_timeout")]);
    assert_eq!(took(), [3_500]);
    assert_eq!(began.elapsed(), Duration::from_millis(3_500));

    let answers = values("answers");
    let good = text(&rows(&answers["responses"])[0]["body"]).to_owned();
    let mut elsewhere = settings.clone();
    let connection = &mut elsewhere.state.managed_connection;
    connection.founder_letter_seen_credential_ref = Some("seen".to_owned());
    elsewhere.intent.ui.locale = "ko".to_owned();
    let mut other_preset = elsewhere.clone();
    other_preset.intent.presets.slots[0].alias = "Lab".to_owned();
    for (changed, matters) in [
        (elsewhere, false),
        (other_preset, true),
        (with_gemini, true),
    ] {
        bench.settings.send_replace(Arc::new(settings.clone()));
        let changing = async {
            let (_, stream) = next_question(&bench.listener).await;
            bench.settings.send_replace(Arc::new(changed));
            reply(stream, 200, &good).await;
        };
        let deciding = bench.decider.decide("Do the usual thing".into(), &|_| {});
        let (decision, _) = tokio::join!(deciding, changing);
        let ended = decision.verdict == Verdict::Unavailable("settings_changed".into());
        assert_eq!(ended, matters, "{decision:?}");
    }
}

fn code(value: &Value) -> &'static str {
    LANGUAGES
        .iter()
        .find(|language| *value == language.code)
        .unwrap()
        .code
}

fn done(value: &Value) -> Done {
    [
        Done::Unattempted,
        Done::Applied,
        Done::Noop,
        Done::Skipped,
        Done::Rejected,
        Done::Partial,
        Done::Degraded,
        Done::Failed,
        Done::Cancelled,
    ]
    .into_iter()
    .find(|done| *value == done.as_str())
    .unwrap()
}

fn control(name: &str) -> Control {
    Control::ALL
        .into_iter()
        .find(|control| control.as_str() == name)
        .unwrap()
}

fn goal(intent: &str, argument: &Value) -> Goal {
    match intent {
        "apply_preset" => Goal::Preset {
            slot: argument["slot"].as_u64().unwrap() as u8,
            revision: argument["revision"].as_i64().unwrap(),
        },
        "set_lang_both" => Goal::BothLanguages(code(argument)),
        "set_self_target" => Goal::OwnTarget(code(argument)),
        "set_peer_source" => Goal::PeerSource(code(argument)),
        "set_peer_auto" => Goal::PeerAuto,
        "set_self_dst2" => Goal::SecondTarget((!argument.is_null()).then(|| code(argument))),
        "toggle_all" => Goal::All(
            Control::ALL
                .into_iter()
                .fold(Switches::default(), |all, control| {
                    all.with(control, argument[control.as_str()].as_bool())
                }),
        ),
        "status" => Goal::Status,
        toggle => Goal::Switch(
            control(toggle.strip_prefix("toggle_").unwrap()),
            argument.as_bool().unwrap(),
        ),
    }
}

fn reason(value: &Value) -> Option<crate::plan::Reason> {
    value.as_str().map(|reason| reason.to_owned().into())
}

fn receipt(value: &Value) -> Receipt {
    let goals = rows(&value["goals"]).iter().map(|row| {
        let switches = row["controls"].as_object().into_iter().flatten();
        let observed = row["observation"].as_object().map(|observed| Observed {
            preset: rows(&observed["presets"])
                .iter()
                .find(|preset| preset["active"] == true)
                .map(|preset| preset["slot"].as_u64().unwrap() as u8),
            source: text(&observed["languages"]["self_source"]).to_owned(),
            target: text(&observed["languages"]["self_target"]).to_owned(),
            controls: observed["controls"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(name, state)| (control(name), state["effective"] == true))
                .collect(),
        });
        GoalReceipt {
            goal: goal(text(&row["intent"]), &row["argument"]),
            status: done(&row["status"]),
            reason: reason(&row["reason"]),
            switches: switches
                .map(|(name, fact)| SwitchReceipt {
                    control: control(name),
                    on: fact["requested"] == true,
                    status: done(&fact["status"]),
                    reason: reason(&fact["reason"]),
                })
                .collect(),
            observed,
        }
    });
    Receipt {
        status: done(&value["status"]),
        reason: reason(&value["reason"]),
        goals: goals.collect(),
    }
}

fn written(text: Option<&Text>) -> Value {
    text.map_or_else(Vec::new, |text| text.lines("en")).into()
}

fn shown(end: &End) -> Value {
    json!([
        end.cue.map(|cue| cue.as_str()),
        written(end.status.as_ref()),
        written(end.status.as_ref().or(end.failure.as_ref())),
        left(end.result.clone()),
    ])
}

fn plain(phrase: &Phrase) -> String {
    match phrase {
        Phrase::Text(text) => text.clone(),
        Phrase::Message(message) => puripuly_view::render("en", message),
    }
}

fn left(outcome: Option<VoiceOutcome>) -> Value {
    outcome.map_or(Value::Null, |outcome| {
        let lines = outcome.lines.iter();
        let lines: Vec<_> = lines
            .map(|line| {
                json!([
                    plain(&line.text),
                    line.kind,
                    line.reason.as_ref().map(plain)
                ])
            })
            .collect();
        json!([lines, outcome.note.as_ref().map(plain)])
    })
}

const TURN: Turn = Turn {
    session: Uuid::nil(),
    epoch: 1,
    number: 1,
};

#[test]
fn a_finished_command_is_answered_as_in_python() {
    let values = values("feedback");
    let mut different = Vec::new();
    let (receipts, ends) = (rows(&values["receipts"]), rows(&values["ends"]));
    for case in receipts {
        let found = shown(&feedback::executed(TURN, &receipt(&case["receipt"])));
        if found != case["answer"] {
            different.push(format!("{case}\n  found {found}"));
        }
    }
    for case in ends {
        let reason = reason(&case["reason"]).unwrap();
        let end = match case["status"].as_str() {
            Some("rejected") => feedback::undecided(TURN, &Verdict::Rejected(reason)),
            Some("unavailable") => feedback::undecided(TURN, &Verdict::Unavailable(reason)),
            Some(_) => feedback::undecided(TURN, &Verdict::Cancelled(reason)),
            None => feedback::ended(TURN, &reason),
        };
        let found = shown(&end);
        if found != case["answer"] {
            different.push(format!("{case}\n  found {found}"));
        }
    }
    differences(receipts.len() + ends.len(), &different);
}

struct Hand {
    now: Time,
    machine: Machine,
    journal: Journal,
    session: Uuid,
    seq: u64,
    turn: u64,
    said: Vec<Value>,
    entries: Vec<Entry>,
}

impl Hand {
    fn new() -> Self {
        let mut hand = Self {
            now: Time(1_000),
            machine: Machine::new(Uuid::nil()),
            journal: Journal::default(),
            session: Uuid::nil(),
            seq: 0,
            turn: 0,
            said: Vec::new(),
            entries: Vec::new(),
        };
        hand.sends(Event::Wanted(Some(settings::Hand::Left)));
        hand.session = hand.machine.status().session.unwrap();
        hand.moves(Kind::Started { clock_ms: 1_000 });
        hand
    }

    fn turn(&self) -> Turn {
        Turn {
            session: self.session,
            epoch: 1,
            number: self.turn,
        }
    }

    fn sends(&mut self, event: Event) {
        for effect in self.machine.on_event(self.now, event) {
            match effect {
                Effect::Sound(cue) => self.said.push(cue.as_str().into()),
                Effect::Write(text) => self.said.push(written(text.as_ref())),
                Effect::Decide(turn, said) => self.journal.heard(turn, &said),
                Effect::Happened(happened) => {
                    self.entries.extend(match &happened {
                        Happened::Command(last) => self.journal.command(self.now, last),
                        Happened::Decision(last) => self.journal.decision(self.now, last),
                    });
                }
                Effect::Run(plan) => self.journal.runs(plan.turn, &plan.wanted.omissions),
                _ => {}
            }
        }
    }

    fn moves(&mut self, kind: Kind) {
        self.seq += 1;
        let epoch = u64::from(!matches!(kind, Kind::Started { .. }));
        self.sends(Event::Input(Ok(Frame {
            seq: self.seq,
            ms: self.now.0 - 1_000,
            epoch,
            turn: self.turn,
            kind,
        })));
    }

    fn holds(&mut self) {
        self.moves(Kind::Rearmed);
        self.turn += 1;
        self.moves(Kind::Candidate);
        self.sends(Event::Microphone(self.turn(), Microphone::Open));
        self.moves(Kind::Admitted);
    }

    fn speaks(&mut self) {
        self.holds();
        let turn = self.turn();
        self.journal.recognizer(turn, "soniox");
        self.now = self.now.after(1_500);
        self.moves(Kind::Released);
        self.now = self.now.after(300);
        self.sends(Event::Recognized(turn, Ok(Said("번역 껴 줘".into()))));
        self.now = self.now.after(100);
    }

    fn decides(&mut self, verdict: Verdict) {
        let route = Some("local");
        self.sends(Event::Decided(self.turn(), Decision { verdict, route }));
        self.now = self.now.after(200);
    }

    fn runs(&mut self) -> Turn {
        self.speaks();
        self.decides(Verdict::Accepted(Wanted {
            goals: vec![Goal::Switch(Control::Talk, true)],
            omissions: Vec::new(),
        }));
        self.turn()
    }

    fn carried_out(&mut self, turn: Turn, receipt: Receipt) {
        let entry = self.journal.carried_out(self.now, turn, &receipt);
        self.entries.push(entry);
        self.sends(Event::CarriedOut(turn, receipt));
    }

    fn told(&mut self) -> Vec<Value> {
        std::mem::take(&mut self.said)
    }

    fn results(&self) -> Vec<String> {
        let facts = self.entries.iter().map(|entry| entry.facts.split(' '));
        facts
            .map(|facts| facts.skip(1).take(2).collect::<Vec<_>>().join(" "))
            .collect()
    }
}

fn ending(status: Done, reason: Option<&'static str>, on: bool) -> Receipt {
    let reason = reason.map(Into::into);
    let goal = Goal::Switch(Control::Talk, on);
    let switch = SwitchReceipt {
        control: Control::Talk,
        on,
        status,
        reason: reason.clone(),
    };
    Receipt {
        status,
        reason: reason.clone(),
        goals: vec![GoalReceipt {
            goal,
            status,
            reason,
            switches: vec![switch],
            observed: None,
        }],
    }
}

fn stopped(reason: &'static str) -> Receipt {
    ending(Done::Cancelled, Some(reason), true)
}

#[test]
fn a_command_is_answered_by_a_sound_and_repeated_failures_by_words() {
    let mut hand = Hand::new();
    let turn = hand.runs();
    hand.carried_out(turn, ending(Done::Applied, None, true));
    assert_eq!(hand.told(), ["ready", "applied"]);
    let turn = hand.runs();
    hand.carried_out(turn, ending(Done::Noop, None, false));
    assert_eq!(hand.told(), ["ready", "turned_off"]);

    let turn = hand.runs();
    let consent = Some("desktop_peer_consent_required");
    hand.carried_out(turn, ending(Done::Failed, consent, true));
    assert_eq!(hand.told(), ["ready", "check"]);
    hand.speaks();
    hand.decides(Verdict::Rejected("no_intent".into()));
    let not_understood = json!([words("not_understood")]);
    assert_eq!(
        hand.told(),
        [json!("ready"), json!("check"), not_understood]
    );

    hand.speaks();
    assert_eq!(hand.told(), [json!("ready"), json!([])]);
    let observed = Observed {
        preset: None,
        source: "ko".to_owned(),
        target: "ja".to_owned(),
        controls: vec![(Control::Talk, true), (Control::Listen, false)],
    };
    hand.decides(Verdict::Accepted(Wanted {
        goals: vec![Goal::Status],
        omissions: Vec::new(),
    }));
    let status = Receipt {
        status: Done::Applied,
        reason: None,
        goals: vec![GoalReceipt {
            goal: Goal::Status,
            status: Done::Applied,
            reason: None,
            switches: Vec::new(),
            observed: Some(observed),
        }],
    };
    let turn = hand.turn();
    hand.carried_out(turn, status.clone());
    let shown = written(feedback::executed(TURN, &status).status.as_ref());
    assert_eq!(rows(&shown).len(), 2);
    assert_eq!(hand.told(), [json!("applied"), shown]);
    hand.holds();
    hand.sends(Event::MicrophoneReserved(true));
    assert_eq!(hand.told(), [json!("ready"), json!([]), json!("check")]);
}

#[test]
fn a_lost_controller_ends_a_command_aloud_and_a_deliberate_end_is_silent() {
    let lost = Kind::Lost(wire::Lack::Tracking);

    let mut hand = Hand::new();
    hand.speaks();
    hand.told();
    hand.turn = 0;
    hand.moves(lost);
    assert_eq!(hand.told(), ["check"]);
    let status = hand.machine.status();
    let last = status.last_decision.unwrap();
    assert_eq!(
        (last.status, last.reason),
        ("cancelled", Some("input_lost".into()))
    );
    let shown = left(status.result.map(|shown| shown.outcome));
    assert_eq!(shown[0][0][0], words("reason.input_lost"));
    assert_eq!(hand.results(), ["result=cancelled reason=input_lost"]);

    let mut hand = Hand::new();
    let turn = hand.runs();
    hand.told();
    hand.turn = 0;
    hand.moves(lost);
    assert_eq!(hand.told(), [""; 0]);
    hand.carried_out(turn, stopped("input_lost"));
    assert_eq!(hand.told(), ["check"]);
    assert!(hand.machine.status().result.is_some());

    for (event, reason) in [
        (Event::Wanted(None), "input_retired"),
        (Event::Wanted(Some(settings::Hand::Right)), "input_retired"),
        (Event::Close, "host_stopping"),
    ] {
        let mut hand = Hand::new();
        hand.speaks();
        hand.told();
        hand.sends(event.clone());
        let last = hand.machine.status().last_decision.unwrap();
        assert_eq!(last.reason.as_deref(), Some(reason));
        assert_eq!(hand.told(), [""; 0]);
        assert!(hand.machine.status().result.is_none());

        let mut hand = Hand::new();
        let turn = hand.runs();
        hand.told();
        hand.sends(event);
        hand.carried_out(turn, stopped(reason));
        assert_eq!(hand.told(), [""; 0]);
        assert!(hand.machine.status().result.is_none());
    }
}

#[test]
fn a_brushed_button_does_not_hide_the_end_of_the_command_before_it() {
    let mut hand = Hand::new();
    let turn = hand.runs();
    hand.told();
    hand.moves(Kind::Rearmed);
    hand.turn += 1;
    hand.moves(Kind::Candidate);
    hand.moves(Kind::Cancelled(wire::Undone::Brush));
    assert_eq!(hand.told(), [""; 0]);
    hand.carried_out(turn, ending(Done::Applied, None, true));
    assert_eq!(hand.told(), ["applied"]);
    assert_eq!(hand.results(), ["result=applied decided_by=local"]);

    let older = hand.runs();
    let newer = hand.runs();
    hand.told();
    hand.carried_out(older, stopped("superseded"));
    assert_eq!(hand.told(), [""; 0]);
    hand.carried_out(newer, ending(Done::Applied, None, true));
    assert_eq!(hand.told(), ["applied"]);
    let expected = [
        "result=applied decided_by=local",
        "result=cancelled reason=superseded",
        "result=applied decided_by=local",
    ];
    assert_eq!(hand.results(), expected);
}

fn words(id: &str) -> String {
    puripuly_view::render("en", &Message::new(format!("voice.feedback.{id}")))
}

#[test]
fn a_command_is_written_down_as_in_python() {
    for case in rows(&values("log")) {
        let mut journal = Journal::default();
        let mut entries = Vec::new();
        for step in rows(&case["steps"]) {
            let now = Time(step["at_ms"].as_u64().unwrap());
            let turn = Turn {
                session: Uuid::nil(),
                epoch: 1,
                number: step["turn"].as_u64().unwrap(),
            };
            let reason = reason(&step["reason"]);
            match text(&step["kind"]) {
                "decision" => {
                    for trial in rows(&step["trials"]) {
                        let leaked = |value: &Value| &*text(value).to_owned().leak();
                        journal.tried(
                            turn,
                            journal::Trial {
                                route: leaked(&trial[0]),
                                outcome: leaked(&trial[1]),
                                took_ms: trial[2].as_u64().unwrap(),
                                answers: String::new(),
                            },
                        );
                    }
                    let last = LastDecision {
                        turn,
                        status: text(&step["status"]).to_owned().leak(),
                        route: step["route"]
                            .as_str()
                            .map(|route| &*route.to_owned().leak()),
                        reason,
                    };
                    entries.extend(journal.decision(now, &last));
                }
                "execution" => {
                    let omissions = rows(&step["omissions"]).iter();
                    let omissions: Vec<_> = omissions
                        .map(|name| {
                            Omission::ALL
                                .into_iter()
                                .find(|kind| *name == kind.as_str())
                        })
                        .map(Option::unwrap)
                        .collect();
                    journal.runs(turn, &omissions);
                    entries.push(journal.carried_out(now, turn, &receipt(step)));
                }
                kind => {
                    if let Some(said) = step["text"].as_str() {
                        journal.heard(turn, &Said(said.into()));
                    }
                    if let Some(name) = step["recognizer"].as_str() {
                        journal.recognizer(turn, name);
                        for piece in rows(&step["sound"]) {
                            let (length, level) = (piece[0].as_u64().unwrap(), &piece[1]);
                            let level = level.as_f64().unwrap() as f32;
                            journal.sound(turn, &vec![level; length as usize]);
                        }
                    }
                    let last = LastCommand {
                        kind: kind.to_owned().leak(),
                        reason,
                        turn,
                    };
                    entries.extend(journal.command(now, &last));
                }
            }
        }
        let entries = entries.iter();
        let found: Vec<_> = entries
            .map(|entry| json!([entry.heard.as_ref().map(|said| &*said.0), entry.facts]))
            .collect();
        assert_eq!(json!(found), case["written"], "{case}");
    }
}

#[test]
fn a_refused_command_is_written_down_with_what_the_model_answered() {
    let mut journal = Journal::default();
    let decided = |turn, status, reason: Option<&'static str>| LastDecision {
        turn,
        status,
        route: Some("openrouter_decider"),
        reason: reason.map(Into::into),
    };
    journal.heard(TURN, &Said("버튼 켜 줘".into()));
    journal.tried(
        TURN,
        journal::Trial {
            route: "openrouter_decider",
            outcome: "unbound_all",
            took_ms: 300,
            answers: "scope:apply,all:on".to_owned(),
        },
    );
    let entry = journal.decision(Time(5), &decided(TURN, "rejected", Some("unbound_all")));
    assert!(
        entry
            .unwrap()
            .facts
            .contains("models=openrouter_decider:unbound_all:300ms answers=scope:apply,all:on")
    );
}

#[test]
fn a_command_is_heard_with_the_recorded_words() {
    let cases = values("hints");
    let mut languages = std::collections::BTreeSet::new();
    for case in rows(&cases) {
        let uses = |settings: &Settings, saved: &Value| {
            let mut settings = settings.clone();
            let languages = &mut settings.intent.languages;
            for (name, code) in [
                ("target_language", &mut languages.target_language),
                (
                    "secondary_target_language",
                    &mut languages.secondary_target_language,
                ),
                ("peer_source_language", &mut languages.peer_source_language),
            ] {
                text(&saved[name]).clone_into(code);
            }
            settings
        };
        let source = text(&case["source"]);
        let mut settings = uses(&Settings::default(), &case["languages"]);
        settings.intent.languages.source_language = source.to_owned();
        let slots = rows(&case["presets"]).iter().map(|slot| {
            let saved = slot[1].is_object().then(|| uses(&settings, &slot[1]));
            let configuration = saved.map(|saved| saved.snapshot().unwrap());
            (text(&slot[0]).to_owned(), configuration)
        });
        let slots: Vec<_> = slots.collect();
        for (slot, (alias, configuration)) in settings.intent.presets.slots.iter_mut().zip(slots) {
            (slot.alias, slot.configuration) = (alias, configuration);
        }
        let stt = &mut settings.intent.stt;
        stt.provider = serde_json::from_value(case["provider"].clone()).unwrap();
        if let Some(own) = case["own"].as_array() {
            stt.custom_vocabulary_enabled = true;
            let own = own.iter().map(|word| text(word).to_owned()).collect();
            stt.custom_terms.insert(source.to_owned(), own);
        }
        let description = puripuly_listening::Description::new(&settings, Channel::Own);
        let words = command_words(&settings, &description.vocabulary);
        assert_eq!(json!(words), case["words"], "{case}");
        languages.insert(source.to_owned());
    }
    assert!(languages.len() >= 7, "{languages:?}");
}

#[test]
fn every_reason_with_a_text_is_known() {
    let texts = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../data/i18n/en.json");
    let texts: Map<String, Value> = serde_json::from_slice(&std::fs::read(texts).unwrap()).unwrap();
    let mut written: Vec<_> = texts
        .keys()
        .filter_map(|id| id.strip_prefix("voice.feedback.reason."))
        .collect();
    let mut known = KNOWN_REASONS.to_vec();
    written.sort_unstable();
    known.sort_unstable();
    assert_eq!(known, written);
    for language in LANGUAGES {
        let id = Message::new(format!("language.{}", language.code)).id;
        assert!(texts.contains_key(&id), "{id}");
    }
}

#[test]
fn the_controller_lines_are_read_as_in_python() {
    for (number, case) in rows(&values("gestures")).iter().enumerate() {
        let mut machine = Machine::new(Uuid::nil());
        let steps = rows(&case["steps"]);
        let began = Time(steps[0]["now"].as_u64().unwrap() - 1_000);
        machine.on_event(began, Event::Wanted(Some(settings::Hand::Left)));
        let session = machine.status().session.unwrap();
        for (index, (step, seen)) in steps.iter().zip(rows(&case["seen"])).enumerate() {
            let now = Time(step["now"].as_u64().unwrap());
            let sealed = machine.status().last_terminal;
            let event = match step["line"].as_str() {
                Some(line) => {
                    let line = line.replace("\"$\"", &format!("\"{session}\""));
                    Event::Input(wire::read(&line, session))
                }
                None => {
                    let status = machine.status();
                    let turn = Turn {
                        session,
                        epoch: status.epoch,
                        number: status.turn,
                    };
                    let news = if step["microphone"] == true {
                        Microphone::Open
                    } else {
                        Microphone::Failed
                    };
                    Event::Microphone(turn, news)
                }
            };
            machine.on_event(now, event);
            let status = machine.status();
            let released = status
                .last_terminal
                .filter(|last| Some(last) != sealed.as_ref() && last.kind == "released");
            let found = json!([
                status.state,
                status.reason,
                status.epoch,
                status.turn,
                status.available,
                status.capture_available,
                status.ready,
                released.map(|released| released.can_seal),
            ]);
            assert_eq!(found, *seen, "session {number} step {index}: {step}");
        }
    }
}
