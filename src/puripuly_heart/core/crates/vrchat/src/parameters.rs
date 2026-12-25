pub const ADDRESS_PREFIX: &str = "/avatar/parameters/";
pub const MUTE_ADDRESS: &str = "/avatar/parameters/MuteSelf";
pub const AVATAR_CHANGE_ADDRESS: &str = "/avatar/change";

const NO_LANGUAGE: i32 = 255;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Parameter {
    Talk,
    Listen,
    Translation,
    Captions,
    PeerSourceAuto,
    MuteSync,
    ChatboxSource,
    OwnSource,
    OwnTarget,
    OwnSecondTarget,
    PeerSource,
    PeerTarget,
    OwnRecognizer,
    PeerRecognizer,
    Translator,
    OwnSecondSource,
    Preset,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Value {
    Bool(bool),
    Int(i32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Control {
    parameter: Parameter,
    value: Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wish {
    Talk(bool),
    Listen(bool),
    Translation(bool),
    Captions(bool),
    PeerSourceAuto(bool),
    MuteSync(bool),
    ChatboxSource(bool),
    OwnSource(&'static str),
    OwnSecondSource(Option<&'static str>),
    OwnTarget(&'static str),
    OwnSecondTarget(Option<&'static str>),
    PeerSource(&'static str),
    PeerTarget(&'static str),
    OwnRecognizer(&'static str),
    PeerRecognizer(&'static str),
    Translator {
        model: &'static str,
        connection: Option<&'static str>,
    },
    Preset(PresetSlot),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LanguageId(i32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecognizerId(i32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TranslatorId(i32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PresetSlot {
    One,
    Two,
    Three,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AvatarState {
    pub talk: bool,
    pub listen: bool,
    pub translation: bool,
    pub captions: bool,
    pub peer_source_auto: bool,
    pub mute_sync: bool,
    pub chatbox_source: bool,
    pub own_source: LanguageId,
    pub own_second_source: Option<LanguageId>,
    pub own_target: LanguageId,
    pub own_second_target: Option<LanguageId>,
    pub peer_source: LanguageId,
    pub peer_target: LanguageId,
    pub own_recognizer: RecognizerId,
    pub peer_recognizer: RecognizerId,
    pub translator: TranslatorId,
    pub preset: Option<PresetSlot>,
}

const LANGUAGES: [&str; 35] = [
    "ar", "bg", "ca", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hi", "hu", "id", "it",
    "ja", "ko", "lt", "lv", "ms", "nl", "no", "pl", "pt", "ro", "ru", "sk", "sv", "th", "tr", "uk",
    "vi", "zh-CN", "zh-TW",
];

const RECOGNIZERS: [(i32, &str); 17] = [
    (0, "local_cpu_auto"),
    (1, "local_cpu_auto"),
    (2, "local_kanaria_ja"),
    (3, "local_cpu_auto"),
    (4, "local_qwen_gpu"),
    (5, "deepgram"),
    (7, "soniox"),
    (8, "custom_offline"),
    (9, "custom_realtime"),
    (10, "gemini_transcribe"),
    (11, "elevenlabs_scribe"),
    (12, "qwen_audio"),
    (13, "rolling_free"),
    (14, "local_fun_asr_nano"),
    (17, "local_gigaam"),
    (18, "local_cohere_gpu"),
    (19, "local_cohere_nano"),
];

const TRANSLATORS: [(i32, &str, Option<&str>); 13] = [
    (0, "gemma4_26b_31b", None),
    (1, "gemma4_26b_31b", None),
    (2, "gemma4_26b_31b", None),
    (7, "qwen38_flash", None),
    (8, "local_llm", None),
    (9, "custom_http", None),
    (10, "managed_gemma", Some("cpu")),
    (11, "managed_gemma", Some("gpu")),
    (13, "deepseek_v4_flash_41", None),
    (14, "gpt_6_luna", None),
    (15, "managed_gemma_26b", Some("gpu")),
    (16, "index_translate_35b", Some("public_api")),
    (17, "index_translate_9b", Some("public_api")),
];

impl LanguageId {
    pub fn from_code(code: &str) -> Option<Self> {
        (0..)
            .zip(LANGUAGES)
            .find(|(_, known)| *known == code)
            .map(|(id, _)| Self(id))
    }
}

impl RecognizerId {
    pub fn from_name(name: &str) -> Option<Self> {
        RECOGNIZERS
            .iter()
            .find(|(_, known)| *known == name)
            .map(|(id, _)| Self(*id))
    }
}

impl TranslatorId {
    pub fn from_selection(model: &str, connection: &str) -> Option<Self> {
        TRANSLATORS
            .iter()
            .find(|(_, known, needs)| {
                *known == model
                    && (!model.starts_with("managed_gemma") || *needs == Some(connection))
            })
            .map(|(id, _, _)| Self(*id))
    }
}

impl PresetSlot {
    pub fn from_number(number: u8) -> Option<Self> {
        [Self::One, Self::Two, Self::Three]
            .into_iter()
            .find(|slot| slot.number() == number)
    }

    pub fn number(self) -> u8 {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Three => 3,
        }
    }
}

impl Parameter {
    pub const ALL: [Self; 17] = [
        Self::Talk,
        Self::Listen,
        Self::Translation,
        Self::Captions,
        Self::PeerSourceAuto,
        Self::MuteSync,
        Self::ChatboxSource,
        Self::OwnSource,
        Self::OwnTarget,
        Self::OwnSecondTarget,
        Self::PeerSource,
        Self::PeerTarget,
        Self::OwnRecognizer,
        Self::PeerRecognizer,
        Self::Translator,
        Self::OwnSecondSource,
        Self::Preset,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Talk => "PuriPuly_Talk",
            Self::Listen => "PuriPuly_Listen",
            Self::Translation => "PuriPuly_Trans",
            Self::Captions => "PuriPuly_Captions",
            Self::PeerSourceAuto => "PuriPuly_PeerAuto",
            Self::MuteSync => "PuriPuly_MuteSync",
            Self::ChatboxSource => "PuriPuly_ChatboxSource",
            Self::OwnSource => "PuriPuly_SelfSrcLang",
            Self::OwnTarget => "PuriPuly_SelfDstLang",
            Self::OwnSecondTarget => "PuriPuly_SelfDstLang2",
            Self::PeerSource => "PuriPuly_PeerSrcLang",
            Self::PeerTarget => "PuriPuly_PeerDstLang",
            Self::OwnRecognizer => "PuriPuly_SelfASR",
            Self::PeerRecognizer => "PuriPuly_PeerASR",
            Self::Translator => "PuriPuly_Translator",
            Self::OwnSecondSource => "PuriPuly_SelfSrcLang2",
            Self::Preset => "PuriPuly_Preset",
        }
    }

    pub fn address(self) -> String {
        format!("{ADDRESS_PREFIX}{}", self.name())
    }

    pub fn is_bool(self) -> bool {
        self <= Self::ChatboxSource
    }

    pub(crate) fn at_once(self) -> bool {
        matches!(
            self,
            Self::Talk | Self::Listen | Self::Translation | Self::Captions
        )
    }

    pub(crate) fn last_only(self) -> bool {
        !self.is_bool()
    }

    pub fn from_address(address: &str) -> Option<Self> {
        let name = address.strip_prefix(ADDRESS_PREFIX)?;
        Self::ALL
            .into_iter()
            .find(|parameter| parameter.name() == name)
    }

    fn accepts(self, value: Value) -> bool {
        match (self, value) {
            (_, Value::Bool(_)) => self.is_bool(),
            (Self::OwnSource | Self::OwnTarget | Self::PeerSource | Self::PeerTarget, value) => {
                language(value).is_some()
            }
            (Self::OwnSecondSource | Self::OwnSecondTarget, value) => {
                value == Value::Int(NO_LANGUAGE) || language(value).is_some()
            }
            (Self::OwnRecognizer | Self::PeerRecognizer, Value::Int(id)) => {
                RECOGNIZERS.iter().any(|(known, _)| *known == id)
            }
            (Self::Translator, Value::Int(id)) => {
                TRANSLATORS.iter().any(|(known, _, _)| *known == id)
            }
            (Self::Preset, Value::Int(id)) => (0..=3).contains(&id),
            (_, Value::Int(_)) => false,
        }
    }
}

fn language(value: Value) -> Option<&'static str> {
    let Value::Int(id) = value else { return None };
    LANGUAGES.get(usize::try_from(id).ok()?).copied()
}

fn recognizer(id: i32) -> Option<&'static str> {
    RECOGNIZERS
        .iter()
        .find(|(known, _)| *known == id)
        .map(|(_, name)| *name)
}

impl Control {
    pub fn new(parameter: Parameter, value: Value) -> Option<Self> {
        parameter
            .accepts(value)
            .then_some(Self { parameter, value })
    }

    pub fn parameter(self) -> Parameter {
        self.parameter
    }

    pub fn value(self) -> Value {
        self.value
    }

    pub fn wish(self) -> Option<Wish> {
        Some(match self.value {
            Value::Bool(on) => match self.parameter {
                Parameter::Talk => Wish::Talk(on),
                Parameter::Listen => Wish::Listen(on),
                Parameter::Translation => Wish::Translation(on),
                Parameter::Captions => Wish::Captions(on),
                Parameter::PeerSourceAuto => Wish::PeerSourceAuto(on),
                Parameter::MuteSync => Wish::MuteSync(on),
                Parameter::ChatboxSource => Wish::ChatboxSource(on),
                _ => return None,
            },
            Value::Int(id) => match self.parameter {
                Parameter::OwnSource => Wish::OwnSource(language(self.value)?),
                Parameter::OwnSecondSource => Wish::OwnSecondSource(language(self.value)),
                Parameter::OwnTarget => Wish::OwnTarget(language(self.value)?),
                Parameter::OwnSecondTarget => Wish::OwnSecondTarget(language(self.value)),
                Parameter::PeerSource => Wish::PeerSource(language(self.value)?),
                Parameter::PeerTarget => Wish::PeerTarget(language(self.value)?),
                Parameter::OwnRecognizer => Wish::OwnRecognizer(recognizer(id)?),
                Parameter::PeerRecognizer => Wish::PeerRecognizer(recognizer(id)?),
                Parameter::Translator => {
                    let (_, model, connection) =
                        TRANSLATORS.iter().find(|(known, _, _)| *known == id)?;
                    Wish::Translator {
                        model,
                        connection: *connection,
                    }
                }
                Parameter::Preset => Wish::Preset(PresetSlot::from_number(id.try_into().ok()?)?),
                _ => return None,
            },
        })
    }
}

impl AvatarState {
    pub fn value(&self, parameter: Parameter) -> Value {
        let second = |language: Option<LanguageId>| {
            Value::Int(language.map_or(NO_LANGUAGE, |language| language.0))
        };
        match parameter {
            Parameter::Talk => Value::Bool(self.talk),
            Parameter::Listen => Value::Bool(self.listen),
            Parameter::Translation => Value::Bool(self.translation),
            Parameter::Captions => Value::Bool(self.captions),
            Parameter::PeerSourceAuto => Value::Bool(self.peer_source_auto),
            Parameter::MuteSync => Value::Bool(self.mute_sync),
            Parameter::ChatboxSource => Value::Bool(self.chatbox_source),
            Parameter::OwnSource => Value::Int(self.own_source.0),
            Parameter::OwnTarget => Value::Int(self.own_target.0),
            Parameter::OwnSecondTarget => second(self.own_second_target),
            Parameter::PeerSource => Value::Int(self.peer_source.0),
            Parameter::PeerTarget => Value::Int(self.peer_target.0),
            Parameter::OwnRecognizer => Value::Int(self.own_recognizer.0),
            Parameter::PeerRecognizer => Value::Int(self.peer_recognizer.0),
            Parameter::Translator => Value::Int(self.translator.0),
            Parameter::OwnSecondSource => second(self.own_second_source),
            Parameter::Preset => Value::Int(self.preset.map_or(0, |slot| slot.number().into())),
        }
    }
}
