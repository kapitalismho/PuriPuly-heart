use puripuly_settings::Settings;

struct Speech {
    language: &'static str,
    app_words: &'static [&'static str],
    names: [(&'static str, &'static str); 5],
}

const SPOKEN: [Speech; 6] = [
    Speech {
        language: "ko",
        app_words: &[
            "프리셋",
            "번역",
            "자막",
            "말하기",
            "듣기",
            "토크",
            "리슨",
            "기능",
            "버튼",
            "마이크",
            "상태",
        ],
        names: [
            ("ko", "한국어"),
            ("en", "영어"),
            ("ja", "일본어"),
            ("zh", "중국어"),
            ("ru", "러시아어"),
        ],
    },
    Speech {
        language: "en",
        app_words: &[
            "preset",
            "translation",
            "captions",
            "talk",
            "listen",
            "button",
            "microphone",
            "status",
        ],
        names: [
            ("ko", "Korean"),
            ("en", "English"),
            ("ja", "Japanese"),
            ("zh", "Chinese"),
            ("ru", "Russian"),
        ],
    },
    Speech {
        language: "ja",
        app_words: &[
            "プリセット",
            "翻訳",
            "字幕",
            "トーク",
            "リッスン",
            "ボタン",
            "マイク",
            "状態",
        ],
        names: [
            ("ko", "韓国語"),
            ("en", "英語"),
            ("ja", "日本語"),
            ("zh", "中国語"),
            ("ru", "ロシア語"),
        ],
    },
    Speech {
        language: "zh-CN",
        app_words: &[
            "预设",
            "翻译",
            "字幕",
            "说话",
            "聆听",
            "按钮",
            "收听",
            "麦克风",
            "状态",
        ],
        names: [
            ("ko", "韩语"),
            ("en", "英语"),
            ("ja", "日语"),
            ("zh", "中文"),
            ("ru", "俄语"),
        ],
    },
    Speech {
        language: "zh-TW",
        app_words: &[
            "預設",
            "翻譯",
            "字幕",
            "說話",
            "聆聽",
            "按鈕",
            "收聽",
            "麥克風",
            "狀態",
        ],
        names: [
            ("ko", "韓語"),
            ("en", "英語"),
            ("ja", "日語"),
            ("zh", "中文"),
            ("ru", "俄語"),
        ],
    },
    Speech {
        language: "ru",
        app_words: &[
            "пресет",
            "перевод",
            "субтитры",
            "речь",
            "слушание",
            "кнопки",
            "прослушивание",
            "микрофон",
            "статус",
        ],
        names: [
            ("ko", "корейский"),
            ("en", "английский"),
            ("ja", "японский"),
            ("zh", "китайский"),
            ("ru", "русский"),
        ],
    },
];

pub fn command_words(settings: &Settings, own: &[String]) -> Vec<String> {
    let intent = &settings.intent;
    let slots = &intent.presets.slots;
    let spoken = &intent.languages.source_language;
    let speech = SPOKEN.iter().find(|speech| speech.language == spoken);
    let saved = slots.iter().filter_map(|slot| slot.configuration.as_ref());
    let used = [&intent.languages]
        .into_iter()
        .chain(saved.map(|configuration| configuration.languages()))
        .flat_map(|languages| {
            [
                &languages.target_language,
                &languages.secondary_target_language,
                &languages.peer_source_language,
            ]
        })
        .map(|code| base(code));
    let names = used
        .filter(|code| *code != base(spoken))
        .filter_map(|code| {
            let mut names = speech?.names.iter();
            names.find(|(known, _)| *known == code)
        });
    let app_words = speech.map_or(&[][..], |speech| speech.app_words);
    let words = slots
        .iter()
        .map(|slot| slot.alias.trim())
        .chain(app_words.iter().copied())
        .chain(names.map(|(_, name)| *name))
        .chain(own.iter().map(String::as_str));
    let mut hints: Vec<String> = Vec::new();
    for word in words {
        if !word.is_empty() && !hints.iter().any(|known| known == word) {
            hints.push(word.to_owned());
        }
    }
    hints
}

fn base(code: &str) -> &str {
    code.split('-').next().unwrap_or_default()
}
