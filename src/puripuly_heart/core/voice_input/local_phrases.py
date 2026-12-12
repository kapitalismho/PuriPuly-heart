from __future__ import annotations

import re

from puripuly_heart.core.voice_input.decision import Intent

KO_END = r"(?: ?(?:줘|줘요|주세요|주실래요|줄래요?|주실래|줄수있어(?:요)?|주실수있나요|주면좋겠어|줬으면좋겠어))?"
JA_END = r"(?:ください|くれる|くれますか|もらえる|もらえますか|ほしい(?:な)?|ね)?"
KO_MIC = r"(?:(?:내|제)?(?:헤드셋)?(?:마이크|마잌)|말하기|(?:내|제)(?:목소리|음성)인식)"
JA_MIC = r"(?:(?:(?:自分|私|僕|こっち|ヘッドセット)の)?マイク|トーク)"
ZH_MIC = r"(?:(?:我(?:自己)?的|我这边的|我這邊的|头显的|頭顯的)?(?:麦克风|麥克風|麦|麥))"
RU_MIC = r"(?:(?:мой |у меня )?микрофон(?: гарнитуры)?)"
EN_MIC = r"(?:(?:my (?:own )?|the )?(?:headset )?(?:mic|microphone)|talk)"

KO_TEXT = r"(?:(?:화면(?:에|에서)?|눈앞에)(?:(?:뜨|나오|보이)는)?(?:글씨|글자|텍스트|자막)|자막)"
JA_TEXT = r"(?:(?:画面(?:の|上の|に出ている)?|目の前に(?:浮かんでる|出てる|表示される))?字幕|画面(?:の|上の|に出ている)文字)"
ZH_TEXT = r"(?:(?:屏幕|螢幕|屏幕上|螢幕上|视野里|視野裡|眼前)(?:叠加|疊加|显示|顯示)?的?(?:文字|字幕)|字幕)"
RU_TEXT = r"(?:(?:эти )?субтитры(?: на экране)?|текст на экране)"
EN_TEXT = r"(?:(?:these |those |the )?(?:(?:closed )?captions|subtitles|on[ -]screen text|(?:text|words|writing) (?:on (?:my |the )?screen|across my field of view)))"

_KO_OBJ = r"[을를은는도만]?(?:이제|좀|잠깐)?"
_KO_VOICE = r"(?:목소리|음성|말)(?:을|를|만|도)?"
_JA_VOICE = r"(?:私|僕|自分)の声(?:を|だけ|も)?"
_ZH_VOICE = r"(?:我的(?:声音|聲音|语音|語音)|我说的话|我說的話)"
_EN_PEER = r"(?:my partner|the other (?:speaker|person))"
_RU_VOICE = r"(?:мой голос|мою речь)"

_CAPTIONS_ON = (
    KO_TEXT + _KO_OBJ + r"(?:보이게해|보여|띄워|표시해)" + KO_END,
    JA_TEXT + r"[をはも]?(?:表示して|出して)" + JA_END,
    rf"(?:显示|顯示){ZH_TEXT}吧?",
    rf"(?:покажи|покажите|отобрази) {RU_TEXT}",
    rf"(?:show|display|bring back) {EN_TEXT}",
)
_CAPTIONS_OFF = (
    KO_TEXT + _KO_OBJ + r"(?:숨겨|없애|지워|안보이게해|안뜨게해|내려)" + KO_END,
    KO_TEXT + _KO_OBJ + r"(?:안떴으면|안보였으면)좋겠어(?:요)?",
    JA_TEXT + r"[はを]?[、,]?(?:もう)?(?:消して|隠して|非表示にして)" + JA_END,
    rf"(?:隐藏|隱藏|移除|去掉){ZH_TEXT}吧?",
    rf"把{ZH_TEXT}(?:隐藏|隱藏|藏|移除|去掉)(?:起来|起來)?吧?",
    rf"{ZH_TEXT}(?:就|也)?(?:别|別|不要)再?(?:显示|顯示)了",
    rf"(?:屏幕上|螢幕上)?(?:就|也)?(?:别|別|不要)再(?:显示|顯示){ZH_TEXT}了",
    rf"(?:убери|уберите|скрой|скройте|спрячь) (?:{RU_TEXT}(?: с экрана)?|текст с экрана)",
    rf"{RU_TEXT} (?:убери|скрой|спрячь)",
    rf"(?:hide|remove|dismiss|get rid of) {EN_TEXT}(?: from (?:my |the )?screen| in my view| floating in front of me)?",
    rf"get {EN_TEXT} off (?:my |the )?screen",
)
_SELF_ON = (
    rf"{KO_MIC}로,?(?:내|제)?{_KO_VOICE}(?:좀)?(?:인식해|잡아|들어|받아)" + KO_END,
    r"(?:내|제)(?:목소리|음성)[를을만]?(?:좀)?(?:인식해|잡아|받아)" + KO_END,
    rf"(?:{JA_MIC}で[、,]?)?{_JA_VOICE}(?:拾って|拾い始めて|認識して|聞き取って)" + JA_END,
    rf"(?:开始|開始)?用{ZH_MIC},?(?:只)?(?:识别|識別|听|聽|收|接收){_ZH_VOICE}吧?",
    rf"(?:слушай|распознавай) через {RU_MIC} (?:только )?{_RU_VOICE}",
    rf"use {EN_MIC} to (?:listen to|pick up|recognize) (?:just |only )?(?:me|my voice)",
    rf"(?:(?:начни|начните) (?:распознавать|слушать)|слушай|распознавай) {_RU_VOICE}(?: через {RU_MIC})?",
    rf"(?:start (?:listening to|recognizing|picking up)|listen to|pick up|recognize) (?:me|my voice) (?:on|via|through|with) {EN_MIC}",
    r"(?:start (?:recognizing|picking up)|pick up|recognize) my voice",
)
_SELF_OFF = (
    rf"(?:{KO_MIC}로)?(?:내|제){_KO_VOICE}인식(?:을)?(?:멈춰|중지해|중단해)" + KO_END,
    KO_MIC + _KO_OBJ + r"(?:음소거해|뮤트해)" + KO_END,
    KO_MIC + r"로(?:내)?(?:음성|목소리)인식(?:하는건|을)?(?:그만해|중단해|멈춰)" + KO_END,
    JA_MIC + r"での(?:音声認識|聞き取り)[をは]?(?:止めて|やめて|停止して)" + JA_END,
    rf"(?:{JA_MIC}で)?{_JA_VOICE}(?:拾う|認識する)の(?:を|は)(?:もう)?やめて" + JA_END,
    JA_MIC + r"を?ミュートに?して" + JA_END,
    rf"(?:停止|结束|結束)(?:用{ZH_MIC})?(?:识别|識別|收|接收){_ZH_VOICE}吧?",
    rf"(?:перестань|прекрати|хватит) (?:распознавать|слушать|ловить) {_RU_VOICE}(?: через {RU_MIC})?",
    rf"(?:перестань|прекрати) использовать {RU_MIC}(?: для распознавания речи)?",
    rf"stop (?:listening to|recognizing|picking up) (?:my voice|me)(?: (?:through|on|via|with) {EN_MIC})?",
)
_PEER_ON = (
    r"상대(?:방)?(?:이하는|의)?" + _KO_VOICE + r"(?:인식해|잡아|들어)" + KO_END,
    r"相手の(?:声|話|音声)[をも]?(?:聞き取って|聞き取り始めて|拾って|拾い始めて|認識して)" + JA_END,
    r"(?:开始|開始)?(?:听|聽|识别|識別)对方(?:的声音|说的话|说什么)吧?",
    r"(?:開始)?(?:聽|識別)對方(?:的聲音|說的話|說什麼)吧?",
    r"(?:начни (?:слушать|распознавать)|распознавай|слушай),? (?:речь (?:моего )?собеседника|голос собеседника|собеседника|что говорит мой собеседник)(?: прямо сейчас)?",
    rf"(?:start (?:listening to|recognizing|picking up)|pick up|recognize|listen to) (?:{_EN_PEER}(?:['’]s voice)?|what they['’]re saying)(?: now)?",
)
_PEER_OFF = (
    r"상대(?:방)?의?(?:목소리|음성|말)인식[을은]?(?:멈춰|중지해|중단해)" + KO_END,
    r"相手の(?:声|音声)を(?:拾う|認識する)のをやめて" + JA_END,
    r"停止(?:听|聽|识别|識別)(?:对方|對方)(?:的声音|的聲音|说的话|說的話)吧?",
    r"(?:перестань|прекрати) (?:слушать|распознавать) (?:речь собеседника|голос собеседника|собеседника)",
    rf"stop (?:listening to|recognizing|picking up) {_EN_PEER}(?:['’]s voice)?",
)

_TRANSLATION_ON = (
    r"(?:자동)?번역[을은도]?시작해" + KO_END,
    r"翻訳[をも]?始めて" + JA_END,
    r"(?:开始翻译|開始翻譯)吧?",
    r"начни переводить",
    r"(?:start|begin) translating",
)
_TRANSLATION_OFF = (
    r"(?:자동)?번역[을은]?(?:멈춰|중지해|중단해|그만해)" + KO_END,
    r"翻訳[をは]?(?:止めて|やめて)" + JA_END,
    r"(?:停止翻译|停止翻譯)吧?",
    r"перестань переводить",
    r"stop translating",
)

_PREDICATES = tuple(
    (intent, enabled, re.compile("|".join(patterns)))
    for intent, positive, negative in (
        (Intent.TOGGLE_CAPTIONS, _CAPTIONS_ON, _CAPTIONS_OFF),
        (Intent.TOGGLE_TRANSLATION, _TRANSLATION_ON, _TRANSLATION_OFF),
        (Intent.TOGGLE_TALK, _SELF_ON, _SELF_OFF),
        (Intent.TOGGLE_LISTEN, _PEER_ON, _PEER_OFF),
    )
    for enabled, patterns in ((True, positive), (False, negative))
)


def match_predicate(phrase: str) -> tuple[Intent, bool] | None:
    for intent, enabled, rule in _PREDICATES:
        if rule.fullmatch(phrase):
            return intent, enabled
    return None
