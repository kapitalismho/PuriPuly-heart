use std::sync::LazyLock;

use regex::Regex;

use crate::plan::Control;

pub fn whole(pattern: &str) -> Regex {
    part(&format!("^(?:{pattern})$"))
}

pub fn start(pattern: &str) -> Regex {
    part(&format!("^(?:{pattern})"))
}

pub fn part(pattern: &str) -> Regex {
    Regex::new(pattern).expect("the phrase rules are fixed")
}

pub const KO_END: &str = r"(?: ?(?:줘|줘요|주세요|주실래요|줄래요?|주실래|줄수있어(?:요)?|주실수있나요|주면좋겠어|줬으면좋겠어|줄수있을까(?:요)?|줄수있니|주라|줘봐|봐|봐줘|볼래|버려|버려줘))?";
pub const JA_END: &str = r"(?:ください|くれる|くれますか|もらえる|もらえますか|ほしい(?:な)?|ね)?";
pub const KO_MIC: &str =
    r"(?:(?:내|제)?(?:헤드셋)?(?:마이크|마잌)|말하기|(?:내|제)(?:목소리|음성)인식)";
pub const JA_MIC: &str = r"(?:(?:(?:自分|私|僕|こっち|ヘッドセット)の)?マイク|トーク)";
pub const ZH_MIC: &str =
    r"(?:(?:我(?:自己)?的|我这边的|我這邊的|头显的|頭顯的)?(?:麦克风|麥克風|麦|麥))";
pub const RU_MIC: &str = r"(?:(?:мой |у меня )?микрофон(?: гарнитуры)?)";
pub const EN_MIC: &str = r"(?:(?:my (?:own )?|the )?(?:headset )?(?:mic|microphone)|talk)";

pub const PLAIN_NAMES: [&str; 4] = [
    "talk|토크|말하기|トーク|说话|說話|речь|(?:내|제)(?:목소리|음성|말)|my (?:voice|speech)|(?:自分|私|僕)の(?:声|音声)|我的(?:声音|聲音|语音|語音)|мой голос|мою речь",
    "listen|리슨|듣기|リッスン|聆听|聆聽|слушание|상대(?:방)?(?:의)?(?:목소리|음성|말|소리)|(?:my |the )?partner(?:['’]s)?(?: voice)?|the other (?:person|speaker)(?:['’]s voice)?|相手の(?:声|音声)|(?:对方|對方)的?(?:声音|聲音|语音|語音)|(?:голос |речь )?собеседника",
    "trans|트랜스|トランス",
    "captions|캡션|キャプション",
];

pub const KO_TEXT: &str =
    r"(?:(?:화면(?:에|에서)?|눈앞에)(?:(?:뜨|나오|보이)는)?(?:글씨|글자|텍스트|자막)|자막)";
pub const JA_TEXT: &str = r"(?:(?:画面(?:の|上の|に出ている)?|目の前に(?:浮かんでる|出てる|表示される))?字幕|画面(?:の|上の|に出ている)文字)";
pub const ZH_TEXT: &str = r"(?:(?:屏幕|螢幕|屏幕上|螢幕上|视野里|視野裡|眼前)(?:叠加|疊加|显示|顯示)?的?(?:文字|字幕)|字幕)";
pub const RU_TEXT: &str = r"(?:(?:эти )?субтитры(?: на экране)?|текст на экране)";
pub const EN_TEXT: &str = r"(?:(?:these |those |the )?(?:(?:closed )?captions|subtitles|on[ -]screen text|(?:text|words|writing) (?:on (?:my |the )?screen|across my field of view)))";

const KO_OBJECT: &str = r"[을를은는도만]?(?:이제|좀|잠깐)?";
const KO_VOICE: &str = r"(?:목소리|음성|말)(?:을|를|만|도)?";
const JA_VOICE: &str = r"(?:私|僕|自分)の声(?:を|だけ|も)?";
const ZH_VOICE: &str = r"(?:我的(?:声音|聲音|语音|語音)|我说的话|我說的話)";
const RU_VOICE: &str = r"(?:мой голос|мою речь)";
const EN_PEER: &str = r"(?:my partner|the other (?:speaker|person))";

fn captions_on() -> Vec<String> {
    vec![
        format!("{KO_TEXT}{KO_OBJECT}(?:보이게해|보여|띄워|표시해){KO_END}"),
        format!("{JA_TEXT}[をはも]?(?:表示して|出して){JA_END}"),
        format!("(?:显示|顯示){ZH_TEXT}吧?"),
        format!("(?:покажи|покажите|отобрази) {RU_TEXT}"),
        format!("(?:show|display|bring back) {EN_TEXT}"),
    ]
}

fn captions_off() -> Vec<String> {
    vec![
        format!("{KO_TEXT}{KO_OBJECT}(?:숨겨|없애|지워|안보이게해|안뜨게해|내려){KO_END}"),
        format!("{KO_TEXT}{KO_OBJECT}(?:안떴으면|안보였으면)좋겠어(?:요)?"),
        format!("{JA_TEXT}[はを]?[、,]?(?:もう)?(?:消して|隠して|非表示にして){JA_END}"),
        format!("(?:隐藏|隱藏|移除|去掉){ZH_TEXT}吧?"),
        format!("把{ZH_TEXT}(?:隐藏|隱藏|藏|移除|去掉)(?:起来|起來)?吧?"),
        format!("{ZH_TEXT}(?:就|也)?(?:别|別|不要)再?(?:显示|顯示)了"),
        format!("(?:屏幕上|螢幕上)?(?:就|也)?(?:别|別|不要)再(?:显示|顯示){ZH_TEXT}了"),
        format!(
            "(?:убери|уберите|скрой|скройте|спрячь) (?:{RU_TEXT}(?: с экрана)?|текст с экрана)"
        ),
        format!("{RU_TEXT} (?:убери|скрой|спрячь)"),
        format!(
            "(?:hide|remove|dismiss|get rid of) {EN_TEXT}(?: from (?:my |the )?screen| in my view| floating in front of me)?"
        ),
        format!("get {EN_TEXT} off (?:my |the )?screen"),
    ]
}

fn talk_on() -> Vec<String> {
    vec![
        format!("{KO_MIC}로,?(?:내|제)?{KO_VOICE}(?:좀)?(?:인식해|잡아|들어|받아){KO_END}"),
        format!("(?:내|제)(?:목소리|음성)[를을만]?(?:좀)?(?:인식해|잡아|받아){KO_END}"),
        format!("(?:{JA_MIC}で[、,]?)?{JA_VOICE}(?:拾って|拾い始めて|認識して|聞き取って){JA_END}"),
        format!("(?:开始|開始)?用{ZH_MIC},?(?:只)?(?:识别|識別|听|聽|收|接收){ZH_VOICE}吧?"),
        format!("(?:слушай|распознавай) через {RU_MIC} (?:только )?{RU_VOICE}"),
        format!("use {EN_MIC} to (?:listen to|pick up|recognize) (?:just |only )?(?:me|my voice)"),
        format!(
            "(?:(?:начни|начните) (?:распознавать|слушать)|слушай|распознавай) {RU_VOICE}(?: через {RU_MIC})?"
        ),
        format!(
            "(?:start (?:listening to|recognizing|picking up)|listen to|pick up|recognize) (?:me|my voice) (?:on|via|through|with) {EN_MIC}"
        ),
        "(?:start (?:recognizing|picking up)|pick up|recognize) my voice".to_owned(),
    ]
}

fn talk_off() -> Vec<String> {
    vec![
        format!("(?:{KO_MIC}로)?(?:내|제){KO_VOICE}인식(?:을)?(?:멈춰|중지해|중단해){KO_END}"),
        format!("{KO_MIC}{KO_OBJECT}(?:음소거해|뮤트해){KO_END}"),
        format!("{KO_MIC}로(?:내)?(?:음성|목소리)인식(?:하는건|을)?(?:그만해|중단해|멈춰){KO_END}"),
        format!("{JA_MIC}での(?:音声認識|聞き取り)[をは]?(?:止めて|やめて|停止して){JA_END}"),
        format!("(?:{JA_MIC}で)?{JA_VOICE}(?:拾う|認識する)の(?:を|は)(?:もう)?やめて{JA_END}"),
        format!("{JA_MIC}を?ミュートに?して{JA_END}"),
        format!("(?:停止|结束|結束)(?:用{ZH_MIC})?(?:识别|識別|收|接收){ZH_VOICE}吧?"),
        format!(
            "(?:перестань|прекрати|хватит) (?:распознавать|слушать|ловить) {RU_VOICE}(?: через {RU_MIC})?"
        ),
        format!("(?:перестань|прекрати) использовать {RU_MIC}(?: для распознавания речи)?"),
        format!(
            "stop (?:listening to|recognizing|picking up) (?:my voice|me)(?: (?:through|on|via|with) {EN_MIC})?"
        ),
    ]
}

fn listen_on() -> Vec<String> {
    vec![
        format!("상대(?:방)?(?:이하는|의)?{KO_VOICE}(?:인식해|잡아|들어){KO_END}"),
        format!(
            "相手の(?:声|話|音声)[をも]?(?:聞き取って|聞き取り始めて|拾って|拾い始めて|認識して){JA_END}"
        ),
        "(?:开始|開始)?(?:听|聽|识别|識別)对方(?:的声音|说的话|说什么)吧?".to_owned(),
        "(?:開始)?(?:聽|識別)對方(?:的聲音|說的話|說什麼)吧?".to_owned(),
        "(?:начни (?:слушать|распознавать)|распознавай|слушай),? (?:речь (?:моего )?собеседника|голос собеседника|собеседника|что говорит мой собеседник)(?: прямо сейчас)?".to_owned(),
        format!(
            "(?:start (?:listening to|recognizing|picking up)|pick up|recognize|listen to) (?:{EN_PEER}(?:['’]s voice)?|what they['’]re saying)(?: now)?"
        ),
    ]
}

fn listen_off() -> Vec<String> {
    vec![
        format!("상대(?:방)?의?(?:목소리|음성|말)인식[을은]?(?:멈춰|중지해|중단해){KO_END}"),
        format!("相手の(?:声|音声)を(?:拾う|認識する)のをやめて{JA_END}"),
        "停止(?:听|聽|识别|識別)(?:对方|對方)(?:的声音|的聲音|说的话|說的話)吧?".to_owned(),
        "(?:перестань|прекрати) (?:слушать|распознавать) (?:речь собеседника|голос собеседника|собеседника)".to_owned(),
        format!("stop (?:listening to|recognizing|picking up) {EN_PEER}(?:['’]s voice)?"),
    ]
}

fn translation_on() -> Vec<String> {
    vec![
        format!("(?:자동)?번역[을은도]?시작해{KO_END}"),
        format!("翻訳[をも]?始めて{JA_END}"),
        "(?:开始翻译|開始翻譯)吧?".to_owned(),
        "начни переводить".to_owned(),
        "(?:start|begin) translating".to_owned(),
    ]
}

fn translation_off() -> Vec<String> {
    vec![
        format!("(?:자동)?번역[을은]?(?:멈춰|중지해|중단해|그만해){KO_END}"),
        format!("翻訳[をは]?(?:止めて|やめて){JA_END}"),
        "(?:停止翻译|停止翻譯)吧?".to_owned(),
        "перестань переводить".to_owned(),
        "stop translating".to_owned(),
    ]
}

static PREDICATES: LazyLock<[(Control, bool, Regex); 8]> = LazyLock::new(|| {
    [
        (Control::Captions, true, captions_on()),
        (Control::Captions, false, captions_off()),
        (Control::Translation, true, translation_on()),
        (Control::Translation, false, translation_off()),
        (Control::Talk, true, talk_on()),
        (Control::Talk, false, talk_off()),
        (Control::Listen, true, listen_on()),
        (Control::Listen, false, listen_off()),
    ]
    .map(|(control, on, rules)| (control, on, whole(&rules.join("|"))))
});

pub fn predicate(phrase: &str) -> Option<(Control, bool)> {
    PREDICATES
        .iter()
        .find(|(_, _, rule)| rule.is_match(phrase))
        .map(|(control, on, _)| (*control, *on))
}
