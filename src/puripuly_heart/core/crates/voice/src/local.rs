use std::collections::{BTreeSet, HashMap};
use std::sync::LazyLock;
use std::sync::mpsc::{Sender, channel};
use std::thread;

use puripuly_settings::{LANGUAGES, alias_key};
use regex::{Captures, Match, Regex};
use tokio::sync::oneshot;

use crate::phrases::{
    EN_MIC, EN_TEXT, JA_END, JA_MIC, JA_TEXT, KO_END, KO_MIC, KO_TEXT, PLAIN_NAMES, RU_MIC,
    RU_TEXT, ZH_MIC, ZH_TEXT, part, predicate, start, whole,
};
use crate::plan::{Control, Goal, Switches, Wanted};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub slot: u8,
    pub alias: String,
    pub revision: i64,
    pub language: Option<&'static str>,
}

type Rejected = &'static str;
type Goals = Result<Option<Vec<Goal>>, Rejected>;

const WORD: &str = r"[\p{L}\p{N}_]";
const KO_PRESET: &str = r"프리 ?(?:셋|세트|셋트)";
const JA_PRESET: &str = r"[プフ]リ ?セット";
const EN_PRESET: &str = r"(?:pre[ -]?set|slot|setup)";
const EN_SELECT: &str = r"(?:(?:switch|change)(?: over)? to|use|choose|select|pick|activate|apply|load(?: up)?|open|turn on|go (?:with|to)) (?:(?:the|my) )?(?:saved )?";
const RU_SELECT: &str = r"(?:включи|выбери|поставь|загрузи|открой|запусти|переключи на|переключись на|перейди на|активируй|выберите|включите|переключитесь на)";
const ZH_SELECT: &str = "(?:切换到|切換到|切到|换成|換成|换到|換到|改成|选择|選擇|使用|用|启用|啟用|加载|載入|载入|调出|調出|打开|打開)";
const PRESET_SUFFIX: &str = r"(?:프리 ?(?:셋|세트|셋트)|の?[プフ]リ ?セット|预设|預設|으?로|을|를|말고|번|に|で|の設定|を|じゃなくて|吧|然后|并|再|和)";

static KO_CHANGE: LazyLock<String> = LazyLock::new(|| {
    format!(
        "(?:좀 ?)?(?:바꿔|변경해|전환해|적용해|설정해|선택해|불러(?: ?와)?|가져와|골라|켜|써|해){KO_END}"
    )
});

const NUMBERS: [&str; 3] = [
    "1 1st one first один первый первого 일 한 하나 첫 一 いち ひと",
    "2 2nd two second два второй второго 이 두 둘 二 两 兩 に ふた",
    "3 3rd three third три третий третьего 삼 세 셋 三 さん みっ",
];

static NUMBER_WORDS: LazyLock<Vec<(&str, u8)>> = LazyLock::new(|| {
    let mut words: Vec<_> = NUMBERS
        .into_iter()
        .zip(1..)
        .flat_map(|(words, slot)| words.split(' ').map(move |word| (word, slot)))
        .collect();
    words.sort_by_key(|(word, _)| std::cmp::Reverse(word.chars().count()));
    words
});

static NUMBER_RULE: LazyLock<String> = LazyLock::new(|| {
    let words: Vec<_> = NUMBER_WORDS.iter().map(|(word, _)| *word).collect();
    format!(
        "(?:第 ?)?({})(?: ?(?:번(?: ?째)?|番目?|つ目|号|號|个|個))?",
        words.join("|")
    )
});
static NUMBER: LazyLock<Regex> = LazyLock::new(|| part(&NUMBER_RULE));
static WHOLE_NUMBER: LazyLock<Regex> = LazyLock::new(|| whole(&NUMBER_RULE));

static PRESETS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    let change = &*KO_CHANGE;
    [
        format!("(?:저장된 ?)?{KO_PRESET} ?(.+?)(?: ?(?:으?로|을|를))? ?{change}"),
        format!("(.+?) ?(?:{KO_PRESET}|저장된 ?설정)(?:으?로|을|를)? ?{change}"),
        format!("저장(?:해 ?둔|한|된) ?설정 ?(?:중에 ?)?(.+?)(?: ?거)?(?:으?로|을|를)? ?{change}"),
        format!("(?:保存した設定|(?:保存した)?{JA_PRESET})(?:を|の|は)? ?(.+?) ?(?:に(?:して|変えて|切り替えて)|を(?:選んで|読み込んで|呼び出して|使って|有効にして)|でお願い){JA_END}"),
        format!("(?:保存し(?:た|といた))?(.+?) ?の?(?:{JA_PRESET}|の設定)(?:に(?:して|変えて|切り替えて)|を(?:選んで|読み込んで|呼び出して|使って|有効にして)|でお願い){JA_END}"),
        format!("{ZH_SELECT}(?:已保存的)?(?:预 ?设|預 ?設) ?(.+?)(?:吧)?"),
        format!("{ZH_SELECT} ?(.+?) ?(?:的)?(?:预 ?设|預 ?設)(?:吧)?"),
        "(?:就)?(?:用|加载|載入|切换到|切換到)(?:(?:我|之前)?存的|保存的)?(第?[一二三123])套(?:设置|設定|配置)吧?".to_owned(),
        format!("{RU_SELECT} (?:сохран[её]нный )?пре ?сет (.+)"),
        format!("{RU_SELECT} (.+?) (?:сохран[её]нный )?(?:пре ?сет|профиль)"),
        format!("{EN_SELECT}{EN_PRESET} (.+)"),
        format!("{EN_SELECT}(.+?) (?:saved )?{EN_PRESET}"),
        format!("(?:{KO_PRESET}|{JA_PRESET}(?:の)?|预 ?设|預 ?設) ?(.+)"),
        format!("(?:{EN_PRESET}|пре ?сет) (.+)"),
        format!("{KO_PRESET} ?(.+?)으?로"),
        format!("(.+?) ?{KO_PRESET}으?로"),
    ]
    .iter()
    .map(|rule| whole(rule))
    .collect()
});

static MARKED: LazyLock<Regex> = LazyLock::new(|| start("number |номер |# ?"));

fn selector(name: &str, slots: &[Slot]) -> Result<Option<u8>, Rejected> {
    let unmarked = MARKED.replace(name, "");
    let mut chosen = WHOLE_NUMBER.captures(&unmarked).and_then(|number| {
        let word = &number[1];
        let known = NUMBER_WORDS.iter().find(|(known, _)| *known == word);
        known.map(|(_, slot)| *slot)
    });
    for entry in slots.iter().filter(|entry| !entry.alias.is_empty()) {
        let key = alias_key(&entry.alias);
        if key == name || key == unmarked {
            if chosen.is_some_and(|slot| slot != entry.slot) {
                return Err("ambiguous_preset");
            }
            chosen = Some(entry.slot);
        }
    }
    if chosen.is_none() {
        let means = |entry: &&Slot| entry.language.is_some_and(|code| names(name, code));
        let mut meant = slots.iter().filter(means);
        if let (Some(entry), None) = (meant.next(), meant.next()) {
            chosen = Some(entry.slot);
        }
    }
    Ok(chosen)
}

fn names(name: &str, code: &str) -> bool {
    const CHINESE: [&str; 8] = [
        "중국어",
        "中国語",
        "中國語",
        "中文",
        "汉语",
        "漢語",
        "китайский",
        "chinese",
    ];
    LANGUAGE_NAMES.get(name) == Some(&code)
        || LANGUAGE_NAMES.get(&*name.replace(' ', "")) == Some(&code)
        || code.starts_with("zh") && CHINESE.contains(&name)
}

macro_rules! rules {
    ($($name:ident = $rule:expr;)+) => {
        $(static $name: LazyLock<Regex> = LazyLock::new(|| $rule);)+
    };
}

rules! {
    PRESET_BEFORE = part(&format!(
        "(?:{KO_PRESET}|{JA_PRESET}[をのは]?|预设|預設|切换到|使用|选择|叫做?|いつもの|じゃなくて|아니|말고|改成|换成|用|第) ?$"
    ));
    PRESET_AFTER = start(PRESET_SUFFIX);
    PRESET_NOUN = part(&format!(
        r"(?:\b(?:{EN_PRESET}|пре ?сет)(?: (?:number|номер|called|named))? |# ?|(?:{KO_PRESET}|{JA_PRESET}[をのは]?|预 ?设|預 ?設) ?)$"
    ));
    CORRECTION = part(
        r"\b(?:no|sorry|actually|i mean|instead use|нет|точнее)\b|아니|말고|じゃなくて|いや|やっぱり|不对|改用|而是",
    );
    EXCLUDED = part(
        r"\b(?:rather than|instead of|not|except|не|вместо) (?:the )?(?:(?:preset|slot|setup|пресет) )?$",
    );
    NEGATED_PRESET = part(&format!(
        r"\b(?:don't|don’t|do not|never|не) (?:{WORD}+ ){{0,3}}(?:use|select|switch|load|apply|activate|choose|выбирай|включай)\b|(?:바꾸|변경하|전환하|적용하|선택하)지 ?(?:마|말)|(?:にし|選ば)ないで|(?:不要|别|別)(?:用|选择|切换)"
    ));
    JOINED_BEFORE = part(r"[\p{L}\p{N}_'’-]$");
    JOINED_AFTER = start(r"[\p{L}\p{N}_'’-]");
    DECIMAL_AFTER = start(r"[.,][\p{Latin}\p{Cyrillic}\p{N}_]");
    NAME_TAIL = start(&format!(
        r" (?:and|but|then|please|now|for|instead|rather|this|right|as|with|to|и|а|но|пожалуйста|preset|setup|slot|пресет)\b| {PRESET_SUFFIX}"
    ));
    WORD_AFTER = start(&format!(" {WORD}"));
    WORD_BEFORE = part(&format!("{WORD} $"));
    CHOOSING_BEFORE = part(
        r"\b(?:use|select|try|choose|apply|activate|load|to|with|want|like|the|на|выбери|включи|instead|actually|than|of) $",
    );
    KOREAN_BEFORE = part("[가-힣] $");
    KOREAN_PARTICLE = start("으?로|을|를");
    JAPANESE_ORDINAL = whole(r"\d番");
    DIGIT_BEFORE = part(r"\d$");
    KO_PRESET_AFTER = start(&format!(" ?{KO_PRESET}"));
    NOUN_AFTER = start(&format!(
        r" ?(?:{EN_PRESET}\b|пре ?сет\b|{KO_PRESET}|の?{JA_PRESET}|预 ?设|預 ?設)"
    ));
    CORRECTED_BEFORE = part(
        r"(?:\bnumber|\bномер|\bno|\bactually|\bi mean|\bнет|아니|말고|いや|じゃなくて|不对)[,、 ]*$",
    );
    CHOSEN_BEFORE = part(r"\b(?:use|switch to|select|load|activate|choose) (?:the )?$");
    CHOSEN_AFTER = start(
        r" (?:saved )?(?:one|configuration|profile|setup|preset|slot)\b| (?:сохран[её]нный )?профиль\b",
    );
    ALTERNATIVE_BEFORE = part(r"(?:\bor|\bили|또는|혹은|이나|か|或者) ?$");
}

fn bounded(before: &str, after: &str) -> bool {
    (!JOINED_BEFORE.is_match(before) || PRESET_BEFORE.is_match(before))
        && (!JOINED_AFTER.is_match(after) || PRESET_AFTER.is_match(after))
        && !DECIMAL_AFTER.is_match(after)
}

fn corrects_at(text: &str, at: usize) -> bool {
    CORRECTION
        .find_at(text, at)
        .is_some_and(|found| found.start() == at)
}

fn alias_stands_alone(before: &str, after: &str) -> bool {
    if !bounded(before, after) {
        return false;
    }
    if WORD_AFTER.is_match(after) && !(NAME_TAIL.is_match(after) || corrects_at(after, 1)) {
        return false;
    }
    if WORD_BEFORE.is_match(before) && !PRESET_NOUN.is_match(before) {
        return CHOOSING_BEFORE.is_match(before)
            || PRESET_BEFORE.is_match(before)
            || KOREAN_BEFORE.is_match(before) && KOREAN_PARTICLE.is_match(after);
    }
    true
}

fn evidence(text: &str, slots: &[Slot]) -> Result<Option<u8>, Rejected> {
    let mut spans = BTreeSet::new();
    for entry in slots.iter().filter(|entry| !entry.alias.is_empty()) {
        let name = alias_key(&entry.alias);
        for (at, _) in text.match_indices(&name) {
            let end = at + name.len();
            if alias_stands_alone(&text[..at], &text[end..]) {
                spans.insert((at, std::cmp::Reverse(end)));
            }
        }
    }
    for number in NUMBER.captures_iter(text) {
        let (Some(all), word) = (number.get(0), &number[1]) else {
            continue;
        };
        let (before, after) = (&text[..all.start()], &text[all.end()..]);
        let ordinal = JAPANESE_ORDINAL.is_match(all.as_str())
            && after.starts_with("の設定")
            && !DIGIT_BEFORE.is_match(before)
            || all.as_str().starts_with('第')
                && (after.starts_with("套设置") || after.starts_with("套設定"));
        if !bounded(before, after) && !ordinal {
            continue;
        }
        if all.as_str() == "이" && KO_PRESET_AFTER.is_match(after) {
            continue;
        }
        if PRESET_NOUN.is_match(before)
            || NOUN_AFTER.is_match(after)
            || all.as_str() != word
            || CORRECTED_BEFORE.is_match(before)
            || CHOSEN_BEFORE.is_match(before)
            || CHOSEN_AFTER.is_match(after)
            || !spans.is_empty() && ALTERNATIVE_BEFORE.is_match(before)
        {
            spans.insert((all.start(), std::cmp::Reverse(all.end())));
        }
    }
    let mut chosen: Option<Option<u8>> = None;
    let mut previous = 0;
    for (at, std::cmp::Reverse(end)) in spans {
        if end <= previous || EXCLUDED.is_match(&text[..at]) {
            continue;
        }
        let slot = selector(&text[at..end], slots)?;
        let differs = matches!(chosen, Some(Some(chosen)) if slot != Some(chosen));
        if differs && (previous > at || CORRECTION.find_at(&text[..at], previous).is_none()) {
            return Err("ambiguous_preset");
        }
        previous = end;
        chosen = Some(slot);
    }
    Ok(chosen.flatten())
}

pub fn confirm_preset(text: &str, slots: &[Slot], slot: u8) -> Result<(), Rejected> {
    let normalized = alias_key(text);
    if NEGATED_PRESET.is_match(&normalized) || evidence(&normalized, slots)? != Some(slot) {
        return Err("unconfirmed_preset");
    }
    Ok(())
}

const KO_ALL: &str = "(?:전체|전부|다|모두|모든(?:기능|버튼|스위치)들?|(?:이?앱)?(?:기능|버튼|스위치)들?[은는을를이도]?(?:전부다|싹다|전부|전체|다|모두)|싹다|전부다|(?:기능|버튼|스위치)?(?:네|4)(?:개|가지)(?:기능|버튼|스위치)?[은는을를]?(?:한꺼번에)?(?:다|모두|전부)|(?:기능|버튼|스위치)(?:네|4)(?:개|가지)|(?:네|4)(?:개|가지)(?:기능|버튼|스위치))";
const JA_ALL: &str = "(?:(?:(?:(?:この)?アプリの)?(?:機能|ボタン|スイッチ)[をはも、,]?(?:いったん)?)?(?:全部|ぜんぶ|すべて|全て)|全(?:機能|ボタン|スイッチ)|(?:全部|全て|すべて)の(?:機能|ボタン|スイッチ)|(?:(?:機能|ボタン|スイッチ)[をはも、,]?)?[4四]つ(?:の(?:機能|ボタン|スイッチ))?[を、,]?(?:とも|まとめて|全部)|[4四]つの(?:機能|ボタン|スイッチ))";
const ZH_ALL: &str = "(?:全部|(?:所有|全部)的?(?:功能|按钮|按鈕|开关|開關)|(?:这些|這些)?(?:功能|按钮|按鈕|开关|開關)(?:全部|全都|统统|通通|都)|(?:这|這)?[4四](?:[个個](?:功能|按钮|按鈕|开关|開關)|项|項)(?:全部|全都)?|(?:这个|這個)?(?:应用|應用)(?:里|裡)?的功能)";
const RU_ALL: &str = "(?:(?:вообще )?вс[её](?: в приложении)?|все (?:эти )?(?:(?:четыре|4) )?(?:функции|кнопки|переключатели)(?: приложения)?)";
const EN_ALL: &str = "(?:everything(?: in the app)?|all(?: (?:four|4))?|(?:all(?: of)?(?: (?:the|my|these|those))?(?: (?:four|4))?|(?:the )?(?:four|4)) (?:features|functions|controls|buttons|switches|toggles)|every (?:single )?(?:feature|function|control|button|switch|toggle))";
const ZH_ACTION: &str = "(打开|打開|开启|開啟|启用|啟用|关闭|關閉|关掉|關掉|停用|禁用|开|開|关|關)";
const RU_ACTION: &str = "(включи|выключи|отключи|активируй|деактивируй|включите|выключите|отключите|активируйте|деактивируйте)(?: пока|, пожалуйста,)?";

static KO_ACTION: LazyLock<String> = LazyLock::new(|| {
    format!("(켜|키|꺼|켜기|키기|끄기|키어|켜져|꺼져|켜자|끄자|활성화해|비활성화해){KO_END}")
});
static JA_ACTION: LazyLock<String> = LazyLock::new(|| {
    format!(
        "(?:(オン|オフ|有効|無効)(?:にして|でお願い|で)|(つけて|付けて|入れて|切って|消して)){JA_END}"
    )
});

const ON: &[&str] = &[
    "활성화해",
    "有効",
    "入れて",
    "启用",
    "啟用",
    "активируй",
    "активируйте",
    "activate",
    "켜",
    "켜져",
    "켜자",
    "키",
    "키어",
    "켜기",
    "키기",
    "オン",
    "つけて",
    "付けて",
    "打开",
    "打開",
    "开启",
    "開啟",
    "开",
    "開",
    "включи",
    "включите",
    "включим",
    "on",
    "enable",
];

fn turns_on(captures: &Captures) -> bool {
    captures
        .iter()
        .skip(1)
        .flatten()
        .any(|word| ON.contains(&word.as_str()))
}

type Targets = [&'static str; 5];

const KO_TARGETS: Targets = [
    KO_MIC,
    "듣기|상대(?:방)?(?:목소리|음성)인식",
    "(?:자동)?번역(?:기|기능)?",
    KO_TEXT,
    KO_ALL,
];
const JA_TARGETS: Targets = [
    JA_MIC,
    "聞き取り|リッスン|相手の音声認識",
    "(?:自動)?翻訳(?:機能)?",
    JA_TEXT,
    JA_ALL,
];
const ZH_TARGETS: Targets = [
    ZH_MIC,
    "收听|收聽|对方的?语音识别|對方的?語音識別",
    "(?:自动|自動)?(?:翻译|翻譯)(?:功能)?",
    ZH_TEXT,
    ZH_ALL,
];
const RU_TARGETS: Targets = [
    RU_MIC,
    "прослушивание|распознавание речи собеседника",
    "(?:автоматический )?перевод(?:чик)?",
    RU_TEXT,
    RU_ALL,
];
const EN_TARGETS: Targets = [
    EN_MIC,
    "listen|partner recognition",
    "(?:the )?(?:automatic )?(?:translation|translator)",
    EN_TEXT,
    EN_ALL,
];
const RU_EXCEPTED: Targets = [
    "(?:моего )?микрофона|речи",
    "прослушивания|слушания",
    "перевода",
    "субтитр(?:ов|ы)",
    RU_ALL,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Aim {
    One(Control),
    All,
}

const AIMS: [Aim; 5] = [
    Aim::One(Control::Talk),
    Aim::One(Control::Listen),
    Aim::One(Control::Translation),
    Aim::One(Control::Captions),
    Aim::All,
];

struct SwitchRule {
    targets: [Regex; 5],
    rule: Regex,
}

const CALLED_BEFORE: &str = "(?:кнопк[уи] |функци[юи] |переключател[ья] |the )?";
const CALLED_AFTER: &str = "(?:(?:버튼|기능|스위치)|の?(?:ボタン|機能|スイッチ)|的?(?:按钮|按鈕|功能|开关|開關)| (?:button|feature|function|switch))?";

fn with_plain_names(targets: Targets) -> [String; 5] {
    let mut targets = targets.map(str::to_owned);
    for (target, names) in targets.iter_mut().zip(PLAIN_NAMES) {
        *target = format!("{CALLED_BEFORE}(?:{target}|{names}){CALLED_AFTER}");
    }
    targets
}

fn switch_rule(targets: Targets, rule: impl FnOnce(&str, &str) -> String) -> SwitchRule {
    let targets = with_plain_names(targets);
    let group = targets.join("|");
    let rule = rule(
        &format!("(?P<a>(?:{group}))"),
        &format!("(?P<b>(?:{group}))"),
    );
    SwitchRule {
        targets: targets.map(|target| whole(&target)),
        rule: whole(&rule),
    }
}

static SWITCHES: LazyLock<Vec<SwitchRule>> = LazyLock::new(|| {
    let (ko, ja) = (&*KO_ACTION, &*JA_ACTION);
    vec![
        switch_rule(KO_TARGETS, |a, b| {
            format!(
                "{a}(?:(?:이?랑|과|와|하고){b})?(?:을|를|는|은|도|만)?(?:이제)?(?:둘다|모두|한꺼번에|좀|잠깐)?{ko}"
            )
        }),
        switch_rule(JA_TARGETS, |a, b| {
            format!("{a}(?:と{b})?(?:[をはも]?(?:両方)?|の両方を){ja}")
        }),
        switch_rule(ZH_TARGETS, |a, b| {
            format!("(?:同时)?{ZH_ACTION}(?:一下)?{a}(?:和{b})?吧?")
        }),
        switch_rule(ZH_TARGETS, |a, b| {
            format!("把?{a}(?:和{b})?(?:都|全|一起|也){ZH_ACTION}(?:一下|了)?吧?")
        }),
        switch_rule(ZH_TARGETS, |a, b| {
            format!("把?{a}(?:和{b})?{ZH_ACTION}(?:一下)?吧?")
        }),
        switch_rule(RU_TARGETS, |a, b| {
            format!("{RU_ACTION} {a}(?: и {b})?(?: сразу| вместе)?")
        }),
        switch_rule(RU_TARGETS, |a, b| format!("{a}(?: и {b})? {RU_ACTION}")),
        switch_rule(RU_TARGETS, |a, b| {
            format!("давай (включим|выключим|отключим) {a}(?: и {b})?(?: сразу| вместе)?")
        }),
        switch_rule(EN_TARGETS, |a, b| {
            format!(
                "(?:(?:turn |switch |shut )(on|off)|(enable|disable|activate|deactivate)) (?:both )?{a}(?: and {b})?"
            )
        }),
        switch_rule(EN_TARGETS, |a, b| {
            format!("(?:turn|switch) (?:both )?{a}(?: and {b})? (on|off)(?: at once)?")
        }),
    ]
});

rules! {
    BOTH = part(r"\bboth\b|둘다|両方");
}

fn switch(text: &str) -> Option<(Vec<Aim>, bool)> {
    let (rule, found) = SWITCHES
        .iter()
        .find_map(|rule| Some((rule, rule.rule.captures(text)?)))?;
    let mut aims = Vec::new();
    for target in ["a", "b"].iter().filter_map(|name| found.name(name)) {
        let known = rule.targets.iter().zip(AIMS);
        aims.extend(
            known
                .filter(|(pattern, _)| pattern.is_match(target.as_str()))
                .map(|(_, aim)| aim),
        );
    }
    if let [first, second] = aims[..]
        && first == second
    {
        aims.pop();
    }
    let refused = match aims[..] {
        [_] => BOTH.is_match(text),
        _ => aims.len() > 1 && aims.contains(&Aim::All),
    };
    (!refused).then(|| (aims, turns_on(&found)))
}

fn switch_goals((aims, on): (Vec<Aim>, bool)) -> Vec<Goal> {
    aims.into_iter()
        .map(|aim| match aim {
            Aim::One(control) => Goal::Switch(control, on),
            Aim::All => Goal::All(Switches::all(on)),
        })
        .collect()
}

const RU_OTHERS: &str =
    "(?:(?:вс[её] )?остальное|(?:все )?остальные(?: (?:функции|кнопки|переключатели))?)";

struct KeepRule {
    targets: [Regex; 5],
    rule: Regex,
    others: Option<Regex>,
}

fn keep_rule(
    targets: Targets,
    rule: impl FnOnce(&str) -> String,
    others: Option<String>,
) -> KeepRule {
    let targets = with_plain_names(targets);
    let target = format!("(?P<target>{})", targets[..4].join("|"));
    KeepRule {
        targets: targets.map(|target| whole(&target)),
        rule: whole(&rule(&target)),
        others: others.map(|others| whole(&others)),
    }
}

static KEEPS: LazyLock<Vec<KeepRule>> = LazyLock::new(|| {
    let (ko, ja) = (&*KO_ACTION, &*JA_ACTION);
    let zh_others = || {
        Some(format!(
            "(?:其他|其余|其餘|其它)(?:[三3]?[个個项項])?(?:功能|按钮|按鈕|开关|開關)?(?:全部|都)?{ZH_ACTION}(?:了)?吧?"
        ))
    };
    vec![
        keep_rule(
            KO_TARGETS,
            |target| {
                format!("{target}[는은를을만]?(?:그대로두고|놔두고|냅두고|건드리지말고|빼고|제외하고),?(?P<rest>.+)")
            },
            Some(format!(
                "(?:나머지(?:스위치|기능|버튼)?[는은]?|전체|전부|다)(?:다|전부|모두)?{ko}"
            )),
        ),
        keep_rule(
            JA_TARGETS,
            |target| format!("{target}(?:はそのままで|以外(?:は|を)?)[、,]?(?P<rest>.+)"),
            Some(format!("(?:(?:ほか|他|それ以外)[はの]?)?{JA_ALL}を?{ja}")),
        ),
        keep_rule(
            ZH_TARGETS,
            |target| format!("除了?{target}(?:以外)?,?(?P<rest>.+)"),
            zh_others(),
        ),
        keep_rule(
            ZH_TARGETS,
            |target| format!("{target}(?:以外|别动|別動|保持不变|保持不變),?(?P<rest>.+)"),
            zh_others(),
        ),
        keep_rule(
            RU_TARGETS,
            |target| format!("{target} (?:не трогай|оставь как есть),? (?:а )?(?P<rest>.+)"),
            Some(format!(
                "(?:{RU_OTHERS} {RU_ACTION}|{RU_ACTION} {RU_OTHERS})"
            )),
        ),
        keep_rule(
            RU_EXCEPTED,
            |target| format!("(?P<rest>{RU_ACTION} {RU_ALL}),? кроме {target}"),
            None,
        ),
        keep_rule(
            EN_TARGETS,
            |target| {
                format!("(?:leave|keep) {target} (?:alone|as (?:it )?is),? (?:and|but) (?P<rest>.+)")
            },
            Some("(?:turn|switch) (?:everything else|the other three) (on|off)|(?:(?:turn|switch) (on|off)|(enable|disable)) (?:everything else|the other three)".to_owned()),
        ),
        keep_rule(
            EN_TARGETS,
            |target| {
                format!("(?P<rest>(?:turn|switch) {EN_ALL} (?:on|off)|(?:(?:turn|switch) (?:on|off)|enable|disable) {EN_ALL}) (?:except|except for|but) {target}")
            },
            None,
        ),
        keep_rule(
            EN_TARGETS,
            |target| {
                format!("(?P<rest>(?:turn|switch|enable|disable) .+?),? (?:but|and) (?:leave|keep) {target} (?:alone|as (?:it )?is)")
            },
            None,
        ),
    ]
});

static KO_NAMES: LazyLock<[Regex; 5]> =
    LazyLock::new(|| with_plain_names(KO_TARGETS).map(|target| whole(&target)));

rules! {
    OVERRIDE = whole(&format!(
        "{KO_ALL}(?:를|을)?(켜|끄)(?:고|되),?({})[는은만]?(켜|꺼|켜져|꺼져){KO_END}",
        with_plain_names(KO_TARGETS)[..4].join("|")
    ));
    CONTRAST = part(",? (?:but|но|а) |、|,?(?:但是|但|不过)");
}

fn control(targets: &[Regex; 5], name: &str) -> Option<Control> {
    targets
        .iter()
        .zip(Control::ALL)
        .find(|(pattern, _)| pattern.is_match(name))
        .map(|(_, control)| control)
}

fn exception(text: &str) -> Option<Vec<Goal>> {
    for keep in &*KEEPS {
        let Some(found) = keep.rule.captures(text) else {
            continue;
        };
        let Some(kept) = control(&keep.targets, &found["target"]) else {
            continue;
        };
        let but = |on| vec![Goal::All(Switches::all(on).with(kept, None))];
        let rest = &found["rest"];
        if let Some(others) = &keep.others
            && let Some(action) = others.captures(rest)
        {
            return Some(but(turns_on(&action)));
        }
        if let Some((aims, on)) = switch(rest) {
            if aims == [Aim::All] {
                return Some(but(on));
            }
            if !aims.contains(&Aim::One(kept)) {
                return Some(switch_goals((aims, on)));
            }
        }
    }
    if let Some(found) = OVERRIDE.captures(text) {
        let on = |action: &str| ON.contains(&action);
        let changed = control(&KO_NAMES, &found[2])?;
        let switches = Switches::all(on(&found[1])).with(changed, Some(on(&found[3])));
        return Some(vec![Goal::All(switches)]);
    }
    let contrast = CONTRAST.find(text)?;
    let (aims, on) = switch(&text[..contrast.start()])?;
    if aims != [Aim::All] {
        return None;
    }
    let (excepted, wanted) = switch(&text[contrast.end()..])?;
    match excepted[..] {
        [Aim::One(control)] => Some(vec![Goal::All(
            Switches::all(on).with(control, Some(wanted)),
        )]),
        _ => None,
    }
}

struct CaptureRule {
    rule: Regex,
    starts: &'static str,
    controls: &'static [Control],
}

static CAPTURES: LazyLock<Vec<CaptureRule>> = LazyLock::new(|| {
    const TALK: &[Control] = &[Control::Talk];
    const LISTEN: &[Control] = &[Control::Listen];
    const TWO: &[Control] = &[Control::Talk, Control::Listen];
    let korean = |who: &str| format!("{who}(?:인식|듣기)(시작해|해|중지해|정지해){KO_END}");
    [
        (format!("{KO_MIC}로(?:듣기|음성인식)(시작|중지|정지)해{KO_END}"), "시작", TALK),
        (format!("{JA_MIC}で声を拾い(始めて|終えて){JA_END}"), "始めて", TALK),
        (format!("(开始|停止)用{ZH_MIC}(?:听|识别我的声音)"), "开始", TALK),
        (format!("(начни|перестань) слушать через {RU_MIC}"), "начни", TALK),
        (format!("(start|stop) listening (?:through|on|via|with) {EN_MIC}"), "start", TALK),
        (format!("(unmute|mute) {EN_MIC}"), "unmute", TALK),
        ("(start|stop) (?:listening to|recognizing) both me and my partner".to_owned(), "start", TWO),
        (korean("(?:내|제)(?:목소리|음성)[를을만]?"), "시작해", TALK),
        (korean("상대(?:방)?의?(?:목소리|음성)[를을만]?"), "시작해", LISTEN),
        (korean("(?:내|제)(?:목소리|음성)?(?:와|과|이?랑|하고)상대(?:방)?의?(?:목소리|음성)[를을]?(?:둘다|모두)?"), "시작해", TWO),
    ]
    .map(|(rule, starts, controls)| CaptureRule {
        rule: whole(&rule),
        starts,
        controls,
    })
    .into()
});

rules! {
    PROHIBITION = whole(&format!(
        "(?:{ko})[을를은는]?(?:켜|키|끄)지(?:는)?(?:마|마세요|말아줘)|(?:{ja})[をは]?(?:オン|オフ)にしないで(?:ください)?|(?:不要|别|別){ZH_ACTION}(?:{zh})|не (?:включай|выключай|отключай)(?:те)? (?:{ru})|(?:do not|don['’]t) (?:enable|disable|(?:turn|switch) (?:on|off)) (?:{en})|(?:do not|don['’]t) (?:turn|switch) (?:{en}) (?:on|off)",
        ko = with_plain_names(KO_TARGETS).join("|"),
        ja = with_plain_names(JA_TARGETS).join("|"),
        zh = with_plain_names(ZH_TARGETS).join("|"),
        ru = with_plain_names(RU_TARGETS).join("|"),
        en = with_plain_names(EN_TARGETS).join("|"),
    ));
    STATUS = whole(&format!(
        "(?:현재|지금)?(?:상태|설정)(?:를|을)?(?:알려|보여){KO_END}|현재상태|상태|(?:今の|現在の)?(?:設定|状態)を(?:教えて|見せて){JA_END}|現在の状態|当前状态|目前状态|现在的设置是什么|显示当前状态|现在什么状态|(?:сообщи|покажи|скажи) (?:текущий )?статус|текущий статус|какой сейчас статус|(?:(?:report|show|tell me) (?:my |the )?|what(?:'s| is) (?:my |the )?)?(?:current )?status"
    ));
}

static LANGUAGE_NAMES: LazyLock<HashMap<String, &'static str>> = LazyLock::new(|| {
    const WORDS: [(&str, &str); 6] = [
        ("ko", "한국어 韓国語 韩语 韓語 корейский корейском"),
        ("ja", "일본어 日本語 日语 日語 японский японском"),
        ("en", "영어 英語 英语 английский английском"),
        ("ru", "러시아어 ロシア語 俄语 俄語 русский русском"),
        (
            "zh-CN",
            "중국어간체 간체중국어 簡体字中国語 中国語簡体字 简体中文 簡體中文",
        ),
        (
            "zh-TW",
            "중국어번체 번체중국어 繁体字中国語 中国語繁体字 繁体中文 繁體中文",
        ),
    ];
    const PHRASES: [(&str, &str); 4] = [
        ("zh-CN", "simplified chinese"),
        ("zh-TW", "traditional chinese"),
        ("zh-CN", "упрощённый китайский"),
        ("zh-TW", "традиционный китайский"),
    ];
    let names = LANGUAGES
        .iter()
        .map(|language| (language.name.to_lowercase(), language.code));
    let words = WORDS
        .into_iter()
        .flat_map(|(code, words)| words.split(' ').map(move |word| (word.to_owned(), code)));
    let phrases = PHRASES.map(|(code, phrase)| (phrase.to_owned(), code));
    names.chain(words).chain(phrases).collect()
});

#[derive(Clone, Copy)]
enum Direction {
    Both,
    Own,
    Peer,
    Second,
}

const KO_SECOND: &str = "(?:내)?(?:두번째|보조)(?:출력|번역)(?:언어)?";
const JA_SECOND: &str = "(?:第二|2番目の|二つ目の)(?:出力|翻訳)(?:言語)?";
const ZH_SECOND: &str = "第二(?:种)?输出|第二輸出";

static LANGUAGE_RULES: LazyLock<Vec<(Direction, Regex)>> = LazyLock::new(|| {
    let change = &*KO_CHANGE;
    let directions = [
        (
            Direction::Both,
            [
                "대화언어",
                "会話の?言語|会話",
                "对话语言|對話語言",
                "язык разговора",
                "conversation language",
            ],
        ),
        (
            Direction::Own,
            [
                "내(?:출력|번역)(?:언어)?",
                "(?:自分|私)の出力(?:言語)?",
                "我的输出|我的輸出",
                "мой язык перевода",
                "my (?:primary )?output",
            ],
        ),
        (
            Direction::Peer,
            [
                "상대(?:방)?(?:입력)?언어",
                "相手の(?:言語|言葉)",
                "对方语言|對方語言",
                "язык собеседника",
                "partner(?:'s)? (?:input|language)",
            ],
        ),
        (
            Direction::Second,
            [
                KO_SECOND,
                JA_SECOND,
                ZH_SECOND,
                "второй язык перевода",
                "(?:my )?secondary output",
            ],
        ),
    ];
    directions
        .iter()
        .flat_map(|(direction, [ko, ja, zh, ru, en])| {
            [
                format!("(?:{ko})[은는을를]?(.+?)(?:으?로){change}"),
                format!("(?:{ja})[をは](.+?)に(?:して|変えて|設定して){JA_END}"),
                format!("(?:把)?(?:{zh})(?:设为|设置为|设成|改成|改为|設為|設成)(.+)"),
                format!("(?:установи|поменяй|измени|переключи|поставь) {ru} на (.+)"),
                format!("(?:поставь|установи|выбери) (.+?) (?:как|в качестве) {ru}"),
                format!("(?:(?:set|change|switch) (?:the )?)?{en}(?: to|:) (.+)"),
            ]
            .map(|rule| (*direction, whole(&rule)))
        })
        .collect()
});

static CONVERSATIONS: LazyLock<[Regex; 6]> = LazyLock::new(|| {
    [
        format!("(.+?)으?로대화(?:해|하자){KO_END}"),
        format!("(.+?)で(?:会話して|話そう|話して){JA_END}"),
        format!("会話(?:の言語)?は(.+?)でお願い{JA_END}"),
        "(?:用|换成|換成)(.+?)(?:聊天|对话|對話)吧?".to_owned(),
        "(?:давай )?(?:поговорим|общаться) на (.+)".to_owned(),
        "(?:speak|talk|chat|converse) in (.+)".to_owned(),
    ]
    .map(|rule| whole(&rule))
});

const AUTOMATIC: [&str; 11] = [
    "automatic",
    "auto",
    "자동",
    "자동감지",
    "自動",
    "自動判定",
    "自動検出",
    "自动",
    "自动检测",
    "авто",
    "автоматический",
];

const REPAIR: &str = "(?:으?로)?[,]? *아니,? *| *말고 *|[、,]?(?:いや|じゃなくて)[、,]?(?:やっぱり)?|,?(?:不对|不對|改用),?|,? (?:no|sorry|actually|i mean|нет|точнее),? ";
const KO_STEMS: [(&str, &str); 24] = [
    ("쓰", "써"),
    ("켜주", "켜"),
    ("켜 주", "켜"),
    ("꺼주", "꺼"),
    ("꺼 주", "꺼"),
    ("바꿔주", "바꿔"),
    ("바꿔 주", "바꿔"),
    ("해주", "해"),
    ("해 주", "해"),
    ("숨겨주", "숨겨"),
    ("숨겨 주", "숨겨"),
    ("없애주", "없애"),
    ("없애 주", "없애"),
    ("띄워주", "띄워"),
    ("띄워 주", "띄워"),
    ("켜", "켜"),
    ("키", "키"),
    ("끄", "꺼"),
    ("바꾸", "바꿔"),
    ("하", "해"),
    ("숨기", "숨겨"),
    ("없애", "없애"),
    ("띄우", "띄워"),
    ("보여주", "보여"),
];

rules! {
    SECOND_OFF = whole(&format!(
        "{KO_SECOND}[을를]?꺼{KO_END}|{JA_SECOND}をオフにして{JA_END}|关闭(?:{ZH_SECOND})|(?:отключи|выключи) второй язык перевода|(?:disable|turn off) (?:my )?secondary output|turn (?:my )?secondary output off"
    ));
    POLITENESS = part(
        "^(?:(?:could|can|would) (?:you|we) (?:please )?|please,? |let['’]s |пожалуйста,? |请|請|帮我|幫我|좀 )|,? (?:please|for me|for now|right now|now|пожалуйста|(?:прямо )?сейчас)$",
    );
    ADVERB = start(
        "(?:음|어|저기|자),|여기|일단|우선|지금부터|지금잠깐|지금|이제|잠깐|(?:えっと|えーと|あの|じゃあ),|とりあえず|今から|今は|いったん|(?:嗯|呃|那),|现在|現在|теперь |просто |ну,? |just |okay,? |ok,? |um,? |uh,? |now ",
    );
    REPAIRED = part(REPAIR);
    REPAIR_FIRST = start(REPAIR);
    REVISED_ACTION = whole(&format!(
        "{}|{}|{ZH_ACTION}|{RU_ACTION}|(?:turn it )?(on|off)",
        *KO_ACTION, *JA_ACTION
    ));
    CJK = part("[가-힣ぁ-ヿ一-鿿]");
    JOIN = part(&{
        let stems = KO_STEMS.map(|(stem, _)| stem).join("|");
        let shared = |stem: &str| {
            format!("(?P<{stem}>{stems})고,? *(?:그리고 *)?|,? (?:and|but|и|а) |,? *그리고 *")
        };
        format!(
            "て(?P<te>{}|[、,]? *(?:それと|そして)?)|{}|[、,] *(?:同时|同時|并且|並且|并|並|それと|そして)?|并且|並且|并|並",
            shared("after_te"),
            shared("stem"),
        )
    });
}

fn switch_correction(phrase: &str) -> Option<(Vec<Aim>, bool)> {
    let repair = REPAIRED.find(phrase)?;
    let (aims, _) = switch(&phrase[..repair.start()])?;
    if aims.len() != 1 {
        return None;
    }
    let revision = &phrase[repair.end()..];
    if let Some(revised) = switch(revision) {
        return (revised.0 == aims).then_some(revised);
    }
    let action = REVISED_ACTION.captures(revision)?;
    Some((aims, turns_on(&action)))
}

fn preset(phrase: &str, slots: &[Slot]) -> Result<Option<u8>, Rejected> {
    for rule in &*PRESETS {
        let Some(found) = rule.captures(phrase) else {
            continue;
        };
        let name = found[1].trim();
        if matches!(name, "이" | "이번") && phrase.starts_with(name) {
            continue;
        }
        let slot = selector(name, slots)?;
        if let Some(correction) = REPAIRED.find(name) {
            let first = selector(name[..correction.start()].trim(), slots)?;
            let last = selector(name[correction.end()..].trim(), slots)?;
            if first.is_some() && last.is_some() {
                if slot.is_some() && slot != last {
                    return Err("ambiguous_preset");
                }
                return Ok(last);
            }
        }
        if slot.is_some() {
            return Ok(slot);
        }
    }
    Ok(None)
}

fn language(mut value: &str) -> Option<&'static str> {
    if let Some(correction) = REPAIRED.find(value) {
        LANGUAGE_NAMES.get(&value[..correction.start()])?;
        value = &value[correction.end()..];
    }
    LANGUAGE_NAMES.get(value).copied()
}

fn compact(phrase: &str) -> String {
    let phrase = if CJK.is_match(phrase) {
        phrase.replace(' ', "")
    } else {
        phrase.to_owned()
    };
    ADVERB.replace(&phrase, "").into_owned()
}

pub(crate) fn choose_preset(slot: u8, slots: &[Slot]) -> Result<Goal, Rejected> {
    slots
        .iter()
        .find(|entry| entry.slot == slot)
        .map(|entry| Goal::Preset {
            slot,
            revision: entry.revision,
        })
        .ok_or("invalid_operand")
}

fn clause(phrase: &str, slots: &[Slot]) -> Goals {
    if let Some(slot) = preset(phrase, slots)? {
        return Ok(Some(vec![choose_preset(slot, slots)?]));
    }
    Ok(setting(&compact(phrase)))
}

fn setting(phrase: &str) -> Option<Vec<Goal>> {
    if let Some(found) = switch(phrase).or_else(|| switch_correction(phrase)) {
        return Some(switch_goals(found));
    }
    if let Some((control, on)) = predicate(phrase) {
        return Some(vec![Goal::Switch(control, on)]);
    }
    for capture in &*CAPTURES {
        if let Some(found) = capture.rule.captures(phrase) {
            let on = &found[1] == capture.starts || &found[1] == "해";
            let goals = capture.controls.iter();
            return Some(goals.map(|control| Goal::Switch(*control, on)).collect());
        }
    }
    if SECOND_OFF.is_match(phrase) {
        return Some(vec![Goal::SecondTarget(None)]);
    }
    let both = CONVERSATIONS
        .iter()
        .find_map(|rule| language(&rule.captures(phrase)?[1]));
    if let Some(language) = both {
        return Some(vec![Goal::BothLanguages(language)]);
    }
    LANGUAGE_RULES.iter().find_map(|(direction, rule)| {
        let found = rule.captures(phrase)?;
        let value = &found[1];
        let goal = match direction {
            Direction::Peer if AUTOMATIC.contains(&value) => Goal::PeerAuto,
            Direction::Second if value == "off" => Goal::SecondTarget(None),
            Direction::Both => Goal::BothLanguages(language(value)?),
            Direction::Own => Goal::OwnTarget(language(value)?),
            Direction::Peer => Goal::PeerSource(language(value)?),
            Direction::Second => Goal::SecondTarget(Some(language(value)?)),
        };
        Some(vec![goal])
    })
}

fn compound(phrase: &str, slots: &[Slot]) -> Result<Option<Wanted>, Rejected> {
    if JOIN.is_match(phrase) {
        for entry in slots {
            let alias = alias_key(&entry.alias);
            if !alias.is_empty() && phrase.contains(&alias) && JOIN.is_match(&alias) {
                return Ok(None);
            }
        }
    }
    let mut goals = Vec::new();
    let mut from = 0;
    for found in JOIN.captures_iter(phrase) {
        let Some(join) = found.name("te").or_else(|| found.get(0)) else {
            continue;
        };
        if REPAIR_FIRST.is_match(&phrase[join.start()..]) {
            continue;
        }
        let mut left = phrase[from..join.start()].trim().to_owned();
        if left.is_empty() {
            continue;
        }
        let stem = found.name("after_te").or_else(|| found.name("stem"));
        left.push_str(stem.and_then(ending).unwrap_or_default());
        let Some(clause_goals) = clause(&left, slots)? else {
            continue;
        };
        goals.extend(clause_goals);
        from = join.end();
        if let Some(rest) = clause(phrase[from..].trim(), slots)? {
            goals.extend(rest);
            let mut distinct = Vec::with_capacity(goals.len());
            for goal in goals {
                if !distinct.contains(&goal) {
                    distinct.push(goal);
                }
            }
            return Wanted::new(distinct, Vec::new()).map(Some);
        }
    }
    Ok(None)
}

fn ending(stem: Match) -> Option<&'static str> {
    KO_STEMS
        .iter()
        .find(|(known, _)| *known == stem.as_str())
        .map(|(_, ending)| *ending)
}

pub fn interpret(text: &str, slots: &[Slot]) -> Result<Option<Wanted>, Rejected> {
    let normalized = alias_key(text);
    let plain = normalized.trim_end_matches(['.', '!', '?', '。']).trim();
    if normalized.ends_with('?') && (plain.ends_with("켜져") || plain.ends_with("꺼져")) {
        return Ok(None);
    }
    let mut phrase = POLITENESS.replace_all(plain, "").into_owned();
    if let Some(asked) = phrase.strip_suffix("주겠어") {
        if !normalized.ends_with('?') {
            return Err("ambiguous_request");
        }
        phrase = format!("{asked}줄래");
    }
    let wanted = |goals| Wanted::new(goals, Vec::new()).map(Some);
    if let Some(slot) = preset(&phrase, slots)? {
        return wanted(vec![choose_preset(slot, slots)?]);
    }
    let compact = compact(&phrase);
    if PROHIBITION.is_match(&compact) {
        return Err("prohibition");
    }
    if STATUS.is_match(&compact) {
        return wanted(vec![Goal::Status]);
    }
    match setting(&compact).or_else(|| exception(&compact)) {
        Some(goals) => wanted(goals),
        None => compound(&phrase, slots),
    }
}

type Work = Box<dyn FnOnce() + Send>;

static RULES: LazyLock<Sender<Work>> = LazyLock::new(|| {
    let (wanted, asked) = channel::<Work>();
    let _ = thread::Builder::new()
        .name("phrase-rules".to_owned())
        .spawn(|| asked.into_iter().for_each(|work| work()));
    wanted
});

pub fn with_rules<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> oneshot::Receiver<T> {
    let (answer, answered) = oneshot::channel();
    let _ = RULES.send(Box::new(|| {
        let _ = answer.send(work());
    }));
    answered
}

pub fn prepare() {
    let _ = interpret("prepare the rules and nothing else", &[]);
    let _ = confirm_preset("prepare 1", &[], 1);
}
