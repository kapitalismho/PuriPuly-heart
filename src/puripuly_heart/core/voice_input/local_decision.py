from __future__ import annotations

import re

from puripuly_heart.config.settings_vnext.preset_schema import normalize_preset_alias
from puripuly_heart.core.language import SUPPORTED_LANGUAGES
from puripuly_heart.core.voice_input import local_phrases as words
from puripuly_heart.core.voice_input.decision import (
    CONTROLS,
    DecisionContext,
    DesiredSettings,
    Intent,
    Operation,
    RejectedDecision,
    bind_operation,
    make_settings,
)

_NUMBERS = {
    word: slot
    for slot, words in enumerate(
        (
            "1 1st one first один первый первого 일 한 하나 첫 一 いち ひと",
            "2 2nd two second два второй второго 이 두 둘 二 两 兩 に ふた",
            "3 3rd three third три третий третьего 삼 세 셋 三 さん みっ",
        ),
        1,
    )
    for word in words.split()
}
_NUMBER = re.compile(
    r"(?:第 ?)?("
    + "|".join(sorted(_NUMBERS, key=len, reverse=True))
    + r")(?: ?(?:번(?: ?째)?|番目?|つ目|号|號|个|個))?"
)
_KO_PRESET = r"프리 ?(?:셋|세트|셋트)"
_JA_PRESET = r"[プフ]リ ?セット"
_EN_PRESET = r"(?:pre[ -]?set|slot|setup)"
_KO_CHANGE = r"(?:바꿔|변경해|전환해|적용해|설정해|선택해|불러 ?와|써|해)" + words.KO_END
_EN_SELECT = r"(?:switch to|change to|use|choose|select|activate|apply|load|go with) (?:(?:the|my) )?(?:saved )?"
_RU_SELECT = r"(?:включи|выбери|поставь|загрузи|переключи на|переключись на|активируй|выберите|включите|переключитесь на)"
_PRESETS = tuple(
    re.compile(rule)
    for rule in (
        rf"(?:저장된 ?)?{_KO_PRESET} ?(.+?)(?: ?(?:으?로|을|를))? ?{_KO_CHANGE}",
        rf"(.+?) ?(?:{_KO_PRESET}|저장된 ?설정)(?:으?로|을|를)? ?{_KO_CHANGE}",
        rf"저장(?:해 ?둔|한|된) ?설정 ?(?:중에 ?)?(.+?)(?: ?거)?(?:으?로|을|를)? ?{_KO_CHANGE}",
        rf"(?:保存した設定|(?:保存した)?{_JA_PRESET})(?:を|の|は)? ?(.+?) ?(?:に(?:して|変えて|切り替えて)|を(?:選んで|読み込んで|有効にして)|でお願い){words.JA_END}",
        rf"(?:保存し(?:た|といた))?(.+?) ?の?(?:{_JA_PRESET}|の設定)(?:に(?:して|切り替えて)|を有効にして|でお願い){words.JA_END}",
        r"(?:切换到|切換到|换成|选择|選擇|使用|用|启用)(?:已保存的)?(?:预 ?设|預 ?設) ?(.+?)(?:吧)?",
        r"(?:选择|選擇|使用|用|启用|切换到) ?(.+?) ?(?:的)?(?:预 ?设|預 ?設)",
        r"(?:就)?(?:用|加载|載入|切换到|切換到)(?:(?:我|之前)?存的|保存的)?(第?[一二三123])套(?:设置|設定|配置)吧?",
        _RU_SELECT + r" (?:сохран[её]нный )?пре ?сет (.+)",
        _RU_SELECT + r" (.+?) (?:сохран[её]нный )?(?:пре ?сет|профиль)",
        _EN_SELECT + _EN_PRESET + r" (.+)",
        _EN_SELECT + r"(.+?) (?:saved )?" + _EN_PRESET,
        rf"(?:{_KO_PRESET}|{_JA_PRESET}(?:の)?|预 ?设|預 ?設) ?(.+)",
        rf"(?:{_EN_PRESET}|пре ?сет) (.+)",
    )
)


def _selector(name: str, context: DecisionContext) -> int | None:
    unmarked = re.sub(r"^(?:number |номер |# ?)", "", name)
    number = _NUMBER.fullmatch(unmarked)
    slot = _NUMBERS[number[1]] if number else None
    for entry in context.slots:
        if entry.alias and normalize_preset_alias(entry.alias) in (name, unmarked):
            if slot is not None and entry.slot != slot:
                raise RejectedDecision("ambiguous_preset")
            slot = entry.slot
    return slot


_PRESET_PREFIX = re.compile(
    rf"(?:{_KO_PRESET}|{_JA_PRESET}[をのは]?|预设|預設|切换到|使用|选择|叫做?|いつもの|じゃなくて|아니|말고|改成|换成|用|第) ?$"
)
_PRESET_SUFFIX = re.compile(
    rf"(?:{_KO_PRESET}|の?{_JA_PRESET}|预设|預設|으?로|을|를|말고|번|に|で|の設定|を|じゃなくて|吧|然后|并|再|和)"
)
_PRESET_NOUN = re.compile(
    rf"(?:\b(?:{_EN_PRESET}|пре ?сет)(?: (?:number|номер|called|named))? |# ?|(?:{_KO_PRESET}|{_JA_PRESET}[をのは]?|预 ?设|預 ?設) ?)$"
)
_CORRECTION = re.compile(
    r"\b(?:no|sorry|actually|i mean|instead use|нет|точнее)\b|아니|말고|じゃなくて|いや|やっぱり|不对|改用|而是"
)
_EXCLUDED = re.compile(
    r"\b(?:rather than|instead of|not|except|не|вместо) (?:the )?(?:(?:preset|slot|setup|пресет) )?$"
)
_NEGATED_PRESET = re.compile(
    r"\b(?:don't|don’t|do not|never|не) (?:\w+ ){0,3}(?:use|select|switch|load|apply|activate|choose|выбирай|включай)\b"
    r"|(?:바꾸|변경하|전환하|적용하|선택하)지 ?(?:마|말)|(?:にし|選ば)ないで|(?:不要|别|別)(?:用|选择|切换)"
)


def _bounded(before: str, after: str) -> bool:
    if before and (before[-1].isalnum() or before[-1] in "_-'’"):
        if not _PRESET_PREFIX.search(before):
            return False
    if after and (after[0].isalnum() or after[0] in "_-'’"):
        if not _PRESET_SUFFIX.match(after):
            return False
    return not re.match(r"[.,]\w", after)


_NAME_TAIL = re.compile(
    r" (?:and|but|then|please|now|for|instead|rather|this|right|as|with|to|и|а|но|пожалуйста|preset|setup|slot|пресет)\b| "
    + _PRESET_SUFFIX.pattern
)


def _alias_boundaries(before: str, after: str) -> bool:
    if not _bounded(before, after):
        return False
    if re.match(r" \w", after) and not (_NAME_TAIL.match(after) or _CORRECTION.match(after, 1)):
        return False
    if re.search(r"\w $", before) and not _PRESET_NOUN.search(before):
        return bool(
            re.search(
                r"\b(?:use|select|try|choose|apply|activate|load|to|with|want|like|the|на|выбери|включи|instead|actually|than|of) $",
                before,
            )
            or _PRESET_PREFIX.search(before)
            or re.search(r"[가-힣] $", before)
            and re.match(r"으?로|을|를", after)
        )
    return True


def _evidence(text: str, context: DecisionContext) -> int | None:
    spans: set[tuple[int, int]] = set()
    for entry in context.slots:
        if not entry.alias:
            continue
        name = normalize_preset_alias(entry.alias)
        start = text.find(name)
        while start != -1:
            end = start + len(name)
            if _alias_boundaries(text[:start], text[end:]):
                spans.add((start, end))
            start = text.find(name, end)
    for match in _NUMBER.finditer(text):
        start, end = match.span()
        before, after = text[:start], text[end:]
        if not _bounded(before, after) and not (
            re.fullmatch(r"\d番", match[0])
            and after.startswith("の設定")
            and not before[-1:].isdigit()
            or match[0].startswith("第")
            and after.startswith(("套设置", "套設定"))
        ):
            continue
        if match[0] == "이" and re.match(rf" ?{_KO_PRESET}", after):
            continue
        if (
            _PRESET_NOUN.search(before)
            or re.match(
                rf" ?(?:{_EN_PRESET}\b|пре ?сет\b|{_KO_PRESET}|の?{_JA_PRESET}|预 ?设|預 ?設)",
                after,
            )
            or match[0] != match[1]
            or re.search(
                r"(?:\bnumber|\bномер|\bno|\bactually|\bi mean|\bнет|아니|말고|いや|じゃなくて|不对)[,、 ]*$",
                before,
            )
            or re.search(r"\b(?:use|switch to|select|load|activate|choose) (?:the )?$", before)
            or re.match(
                r" (?:saved )?(?:one|configuration|profile|setup|preset|slot)\b| (?:сохран[её]нный )?профиль\b",
                after,
            )
            or (spans and re.search(r"(?:\bor|\bили|또는|혹은|이나|か|或者) ?$", before))
        ):
            spans.add((start, end))
    selected = None
    previous = 0
    for start, end in sorted(spans, key=lambda span: (span[0], -span[1])):
        if end <= previous or _EXCLUDED.search(text, 0, start):
            continue
        slot = _selector(text[start:end], context)
        if (
            selected is not None
            and slot != selected
            and not _CORRECTION.search(text, previous, start)
        ):
            raise RejectedDecision("ambiguous_preset")
        previous, selected = end, slot
    return selected


def validate_preset(text: str, context: DecisionContext, slot: int) -> None:
    normalized = normalize_preset_alias(text)
    if _NEGATED_PRESET.search(normalized) or _evidence(normalized, context) != slot:
        raise RejectedDecision("unconfirmed_preset")


_KO_ALL = r"(?:전체|전부|다|모든기능|(?:이앱)?기능은?(?:전부|다|모두)|(?:기능)?(?:네|4)(?:개|가지)(?:기능)?(?:한꺼번에)?(?:다|모두|전부))"
_JA_ALL = r"(?:(?:(?:この)?アプリの機能[をは、,]?(?:いったん)?)?(?:全部|すべて|全て)|全機能|全部の機能|[4四]つ(?:の機能)?[を、,]?(?:とも|まとめて|全部))"
_ZH_ALL = r"(?:全部|所有功能|全部功能|(?:这|這)?[4四](?:个功能|個功能|项|項)|(?:这个|這個)?(?:应用|應用)(?:里|裡)?的功能)"
_RU_ALL = r"(?:(?:вообще )?вс[её](?: в приложении)?|все (?:(?:четыре|4) )?функции(?: приложения)?)"
_EN_ALL = r"(?:everything(?: in the app)?|all(?: (?:four|4))?(?: features| controls)?)"
_KO_ACTION = r"(켜|키|꺼|켜기|키기|끄기|키어)" + words.KO_END
_JA_ACTION = rf"(?:(オン|オフ)(?:にして|でお願い|で)|(つけて|付けて|切って|消して)){words.JA_END}"
_ZH_ACTION = r"(打开|打開|开启|開啟|关闭|關閉|关掉|關掉|开|開|关|關)"
_RU_ACTION = r"(включи|выключи|отключи|включите|выключите|отключите)(?: пока|, пожалуйста,)?"
_ON = frozenset(
    "켜 키 키어 켜기 키기 オン つけて 付けて 打开 打開 开启 開啟 开 開 включи включите включим on enable".split()
)
_KO_TARGETS = (
    words.KO_MIC,
    r"듣기|상대(?:방)?(?:목소리|음성)인식",
    r"(?:자동)?번역(?:기|기능)?",
    words.KO_TEXT,
    _KO_ALL,
)
_JA_TARGETS = (
    words.JA_MIC,
    r"聞き取り|リッスン|相手の音声認識",
    r"(?:自動)?翻訳(?:機能)?",
    words.JA_TEXT,
    _JA_ALL,
)
_ZH_TARGETS = (
    words.ZH_MIC,
    r"收听|收聽|对方的?语音识别|對方的?語音識別",
    r"(?:自动|自動)?(?:翻译|翻譯)(?:功能)?",
    words.ZH_TEXT,
    _ZH_ALL,
)
_RU_TARGETS = (
    words.RU_MIC,
    r"прослушивание|распознавание речи собеседника",
    r"(?:автоматический )?перевод(?:чик)?",
    words.RU_TEXT,
    _RU_ALL,
)
_EN_TARGETS = (
    words.EN_MIC,
    r"listen|partner recognition",
    r"(?:the )?(?:automatic )?(?:translation|translator)",
    words.EN_TEXT,
    _EN_ALL,
)
_TARGET_KEYS = (*CONTROLS, "all")


def _switch_rule(targets: tuple[str, ...], template: str) -> re.Pattern[str]:
    group = "(?:" + "|".join(targets) + ")"
    return re.compile(template.format(a=f"(?P<a>{group})", b=f"(?P<b>{group})"))


_SWITCHES = tuple(
    (tuple(map(re.compile, targets)), _switch_rule(targets, template))
    for targets, template in (
        (
            _KO_TARGETS,
            r"{a}(?:(?:이?랑|과|와|하고){b})?(?:을|를|는|은|도|만)?(?:둘다|모두|한꺼번에|좀|잠깐)?"
            + _KO_ACTION,
        ),
        (
            _JA_TARGETS,
            r"{a}(?:と{b})?(?:[をはも]?(?:両方)?|の両方を)" + _JA_ACTION,
        ),
        (
            _ZH_TARGETS,
            "(?:同时)?" + _ZH_ACTION + r"(?:一下)?{a}(?:和{b})?吧?",
        ),
        (
            _ZH_TARGETS,
            r"把?{a}(?:和{b})?(?:都|全|一起|也)" + _ZH_ACTION + "(?:一下|了)?吧?",
        ),
        (
            _ZH_TARGETS,
            r"把{a}(?:和{b})?" + _ZH_ACTION + "吧?",
        ),
        (
            _RU_TARGETS,
            _RU_ACTION + r" {a}(?: и {b})?(?: сразу| вместе)?",
        ),
        (
            _RU_TARGETS,
            r"{a}(?: и {b})? " + _RU_ACTION,
        ),
        (
            _RU_TARGETS,
            r"давай (включим|выключим|отключим) {a}(?: и {b})?(?: сразу| вместе)?",
        ),
        (
            _EN_TARGETS,
            r"(?:(?:turn |switch )(on|off)|(enable|disable)) (?:both )?{a}(?: and {b})?",
        ),
        (
            _EN_TARGETS,
            r"(?:turn|switch) (?:both )?{a}(?: and {b})? (on|off)(?: at once)?",
        ),
    )
)


def _switch(text: str) -> tuple[tuple[str, ...], bool] | None:
    for targets, rule in _SWITCHES:
        if match := rule.fullmatch(text):
            names = tuple(
                key
                for target in (match["a"], match["b"])
                if target
                for key, pattern in zip(_TARGET_KEYS, targets, strict=True)
                if pattern.fullmatch(target)
            )
            if len(names) == 2 and names[0] == names[1]:
                names = names[:1]
            if len(names) == 1 and re.search(r"\bboth\b|둘다|両方", text):
                return None
            if len(names) > 1 and "all" in names:
                return None
            return names, any(word in _ON for word in match.groups())
    return None


_KEEP = tuple(
    (
        targets,
        re.compile(template.replace("{target}", "(?P<target>" + "|".join(targets[:-1]) + ")")),
        re.compile(rest) if rest else None,
    )
    for targets, template, rest in (
        (
            _KO_TARGETS,
            r"{target}[는은를을]?(?:그대로두고|건드리지말고|빼고|제외하고),?(?P<rest>.+)",
            rf"(?:나머지(?:스위치|기능)?[는은]?|전체|전부|다)(?:다|전부|모두)?{_KO_ACTION}",
        ),
        (
            _JA_TARGETS,
            r"{target}(?:はそのままで|以外(?:は|を)?)[、,]?(?P<rest>.+)",
            rf"(?:(?:ほか|他|それ以外)は?)?{_JA_ALL}を?{_JA_ACTION}",
        ),
        (
            _ZH_TARGETS,
            r"(?P<except>除了?)?{target}(?(except)(?:以外)?|(?:以外|别动|別動|保持不变|保持不變)),?(?P<rest>.+)",
            rf"(?:其他|其余|其它)(?:[三3]?[个個项項])?(?:功能)?(?:全部|都)?{_ZH_ACTION}(?:了)?吧?",
        ),
        (
            _RU_TARGETS,
            r"{target} (?:не трогай|оставь как есть),? (?:а )?(?P<rest>.+)",
            rf"(?:(?:вс[её] )?остальное {_RU_ACTION}|{_RU_ACTION} (?:вс[её] )?остальное)",
        ),
        (
            (r"(?:моего )?микрофона", r"прослушивания", r"перевода", r"субтитров", _RU_ALL),
            rf"(?P<rest>{_RU_ACTION} {_RU_ALL}),? кроме {{target}}",
            None,
        ),
        (
            _EN_TARGETS,
            r"(?:leave|keep) {target} (?:alone|as (?:it )?is),? (?:and|but) (?P<rest>.+)",
            r"(?:turn|switch) (?:everything else|the other three) (on|off)|(?:(?:turn|switch) (on|off)|(enable|disable)) (?:everything else|the other three)",
        ),
        (
            _EN_TARGETS,
            rf"(?P<rest>(?:turn|switch) {_EN_ALL} (?:on|off)|(?:(?:turn|switch) (?:on|off)|enable|disable) {_EN_ALL}) (?:except|except for|but) {{target}}",
            None,
        ),
    )
)
_OVERRIDE = re.compile(
    rf"{_KO_ALL}(?:를|을)?(켜|끄)(?:고|되),?({'|'.join(_KO_TARGETS[:-1])})[는은만]?(켜|꺼){words.KO_END}"
)
_CONTRAST = re.compile(r",? (?:but|но|а) |、|,?(?:但是|但|不过)")


def _target(targets: tuple[str, ...], name: str) -> str:
    return next(key for key, pattern in zip(CONTROLS, targets) if re.fullmatch(pattern, name))


def _exception(text: str, context: DecisionContext) -> tuple[Operation, ...] | None:
    for targets, rule, rest in _KEEP:
        if not (match := rule.fullmatch(text)):
            continue
        keep = _target(targets, match["target"])
        if rest and (action := rest.fullmatch(match["rest"])):
            patch = dict.fromkeys(CONTROLS, any(word in _ON for word in action.groups()))
            return (bind_operation(Intent.TOGGLE_ALL, patch | {keep: "keep"}, context),)
        if switch := _switch(match["rest"]):
            names, enabled = switch
            if names == ("all",):
                patch = dict.fromkeys(CONTROLS, enabled) | {keep: "keep"}
                return (bind_operation(Intent.TOGGLE_ALL, patch, context),)
            if keep not in names:
                return tuple(bind_operation("toggle_" + key, enabled, context) for key in names)
    if match := _OVERRIDE.fullmatch(text):
        patch = dict.fromkeys(CONTROLS, match[1] in _ON)
        patch[_target(_KO_TARGETS, match[2])] = match[3] in _ON
        return (bind_operation(Intent.TOGGLE_ALL, patch, context),)
    if contrast := _CONTRAST.search(text):
        base = _switch(text[: contrast.start()])
        if base and base[0] == ("all",):
            exception = _switch(text[contrast.end() :])
            if exception and len(exception[0]) == 1 and exception[0] != ("all",):
                patch = dict.fromkeys(CONTROLS, base[1]) | {exception[0][0]: exception[1]}
                return (bind_operation(Intent.TOGGLE_ALL, patch, context),)
    return None


_CAPTURE = (
    (rf"{words.KO_MIC}로(?:듣기|음성인식)(시작|중지|정지)해" + words.KO_END, "시작", ("talk",)),
    (rf"{words.JA_MIC}で声を拾い(始めて|終えて){words.JA_END}", "始めて", ("talk",)),
    (rf"(开始|停止)用{words.ZH_MIC}(?:听|识别我的声音)", "开始", ("talk",)),
    (rf"(начни|перестань) слушать через {words.RU_MIC}", "начни", ("talk",)),
    (rf"(start|stop) listening (?:through|on|via|with) {words.EN_MIC}", "start", ("talk",)),
    (rf"(unmute|mute) {words.EN_MIC}", "unmute", ("talk",)),
    (
        r"(start|stop) (?:listening to|recognizing) both me and my partner",
        "start",
        ("talk", "listen"),
    ),
    *(
        (who + r"(?:인식|듣기)(시작해|해|중지해|정지해)" + words.KO_END, "시작해", controls)
        for who, controls in (
            (r"(?:내|제)(?:목소리|음성)[를을만]?", ("talk",)),
            (r"상대(?:방)?의?(?:목소리|음성)[를을만]?", ("listen",)),
            (
                r"(?:내|제)(?:목소리|음성)?(?:와|과|이?랑|하고)상대(?:방)?의?"
                r"(?:목소리|음성)[를을]?(?:둘다|모두)?",
                ("talk", "listen"),
            ),
        )
    ),
)
_PROHIBITION = re.compile(
    rf"(?:{'|'.join(_KO_TARGETS)})[을를은는]?(?:켜|키|끄)지(?:는)?(?:마|마세요|말아줘)"
    rf"|(?:{'|'.join(_JA_TARGETS)})[をは]?(?:オン|オフ)にしないで(?:ください)?"
    rf"|(?:不要|别|別){_ZH_ACTION}(?:{'|'.join(_ZH_TARGETS)})"
    rf"|не (?:включай|выключай|отключай)(?:те)? (?:{'|'.join(_RU_TARGETS)})"
    rf"|(?:do not|don['’]t) (?:enable|disable|(?:turn|switch) (?:on|off)) (?:{'|'.join(_EN_TARGETS)})"
    rf"|(?:do not|don['’]t) (?:turn|switch) (?:{'|'.join(_EN_TARGETS)}) (?:on|off)"
)
_STATUS = re.compile(
    rf"(?:현재|지금)?(?:상태|설정)(?:를|을)?(?:알려|보여){words.KO_END}|현재상태|상태"
    rf"|(?:今の|現在の)?(?:設定|状態)を(?:教えて|見せて){words.JA_END}|現在の状態"
    r"|当前状态|目前状态|现在的设置是什么|显示当前状态|现在什么状态"
    r"|(?:сообщи|покажи|скажи) (?:текущий )?статус|текущий статус|какой сейчас статус"
    r"|(?:(?:report|show|tell me) (?:my |the )?|what(?:'s| is) (?:my |the )?)?(?:current )?status"
)

_LANGUAGES = (
    {info.name.casefold(): code for code, info in SUPPORTED_LANGUAGES.items()}
    | {
        word: code
        for code, words in (
            ("ko", "한국어 韓国語 韩语 韓語 корейский корейском"),
            ("ja", "일본어 日本語 日语 日語 японский японском"),
            ("en", "영어 英語 英语 английский английском"),
            ("ru", "러시아어 ロシア語 俄语 俄語 русский русском"),
            ("zh-CN", "중국어간체 간체중국어 簡体字中国語 中国語簡体字 简体中文 簡體中文"),
            ("zh-TW", "중국어번체 번체중국어 繁体字中国語 中国語繁体字 繁体中文 繁體中文"),
        )
        for word in words.split()
    }
    | {
        "simplified chinese": "zh-CN",
        "traditional chinese": "zh-TW",
        "упрощённый китайский": "zh-CN",
        "традиционный китайский": "zh-TW",
    }
)
_DIRECTIONS = (
    (
        Intent.SET_LANG_BOTH,
        r"대화언어",
        r"会話の?言語|会話",
        r"对话语言|對話語言",
        "язык разговора",
        "conversation language",
    ),
    (
        Intent.SET_SELF_TARGET,
        r"내(?:출력|번역)(?:언어)?",
        r"(?:自分|私)の出力(?:言語)?",
        r"我的输出|我的輸出",
        "мой язык перевода",
        "my (?:primary )?output",
    ),
    (
        Intent.SET_PEER_SOURCE,
        r"상대(?:방)?(?:입력)?언어",
        r"相手の(?:言語|言葉)",
        r"对方语言|對方語言",
        "язык собеседника",
        "partner(?:'s)? (?:input|language)",
    ),
    (
        Intent.SET_SELF_DST2,
        r"(?:내)?(?:두번째|보조)(?:출력|번역)(?:언어)?",
        r"(?:第二|2番目の|二つ目の)(?:出力|翻訳)(?:言語)?",
        r"第二(?:种)?输出|第二輸出",
        "второй язык перевода",
        "(?:my )?secondary output",
    ),
)
_LANGUAGE_RULES = tuple(
    (intent, re.compile(rule))
    for intent, ko, ja, zh, ru, en in _DIRECTIONS
    for rule in (
        rf"(?:{ko})[은는을를]?(.+?)(?:으?로){_KO_CHANGE}",
        rf"(?:{ja})[をは](.+?)に(?:して|変えて|設定して){words.JA_END}",
        rf"(?:把)?(?:{zh})(?:设为|设置为|设成|改成|改为|設為|設成)(.+)",
        rf"(?:установи|поменяй|измени|переключи|поставь) {ru} на (.+)",
        rf"(?:поставь|установи|выбери) (.+?) (?:как|в качестве) {ru}",
        rf"(?:(?:set|change|switch) (?:the )?)?{en}(?: to|:) (.+)",
    )
)
_SECONDARY_OFF = re.compile(
    rf"{_DIRECTIONS[-1][1]}[을를]?꺼{words.KO_END}|{_DIRECTIONS[-1][2]}をオフにして{words.JA_END}"
    rf"|关闭(?:{_DIRECTIONS[-1][3]})|(?:отключи|выключи) второй язык перевода"
    r"|(?:disable|turn off) (?:my )?secondary output|turn (?:my )?secondary output off"
)
_CONVERSATION = tuple(
    re.compile(pattern)
    for pattern in (
        rf"(.+?)으?로대화(?:해|하자){words.KO_END}",
        rf"(.+?)で(?:会話して|話そう|話して){words.JA_END}",
        rf"会話(?:の言語)?は(.+?)でお願い{words.JA_END}",
        r"(?:用|换成|換成)(.+?)(?:聊天|对话|對話)吧?",
        r"(?:давай )?(?:поговорим|общаться) на (.+)",
        r"(?:speak|talk|chat|converse) in (.+)",
    )
)
_AUTO = {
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
}


_POLITENESS = re.compile(
    r"^(?:(?:could|can|would) (?:you|we) (?:please )?|please,? |let['’]s |пожалуйста,? |请|請|帮我|幫我|좀 )"
    r"|,? (?:please|пожалуйста)$"
)
_ADVERB = re.compile(
    r"^(?:지금부터|지금잠깐|지금|이제|잠깐|今から|今は|いったん|现在|現在|теперь |just )"
)
_REPAIR = re.compile(
    r"(?:으?로)?[,]? *아니,? *| *말고 *|[、,]?(?:いや|じゃなくて)[、,]?(?:やっぱり)?"
    r"|,?(?:不对|不對|改用),?|,? (?:no|sorry|actually|i mean|нет|точнее),? "
)
_REVISED_ACTION = re.compile(
    rf"{_KO_ACTION}|{_JA_ACTION}|{_ZH_ACTION}|{_RU_ACTION}|(?:turn it )?(on|off)"
)


def _switch_correction(phrase: str) -> tuple[tuple[str, ...], bool] | None:
    if not (repair := _REPAIR.search(phrase)):
        return None
    original = _switch(phrase[: repair.start()])
    if not original or len(original[0]) != 1:
        return None
    revision = phrase[repair.end() :]
    if revised := _switch(revision):
        return revised if revised[0] == original[0] else None
    if action := _REVISED_ACTION.fullmatch(revision):
        return original[0], any(word in _ON for word in action.groups())
    return None


_KO_ENDINGS = {
    "켜": "켜",
    "키": "키",
    "끄": "꺼",
    "바꾸": "바꿔",
    "하": "해",
    "숨기": "숨겨",
    "없애": "없애",
    "띄우": "띄워",
    "보여주": "보여",
}
_JOIN = re.compile(
    r"(?P<stem>켜|키|끄|바꾸|하|숨기|없애|띄우|보여주)고,? *(?:그리고 *)?"
    r"|,? (?:and|but|и|а) |,? *그리고 *|(?<=て)[、,]? *(?:それと|そして)?"
    r"|[、,] *(?:同时|同時|并且|並且|并|並|それと|そして)?|并且|並且|并|並"
)
_CJK = re.compile(r"[가-힣ぁ-ヿ一-鿿]")


def _preset(phrase: str, context: DecisionContext) -> int | None:
    for rule in _PRESETS:
        if not (match := rule.fullmatch(phrase)):
            continue
        name = match[1].strip()
        if name in ("이", "이번") and phrase.startswith(name):
            continue
        slot = _selector(name, context)
        if correction := _REPAIR.search(name):
            first = _selector(name[: correction.start()].strip(), context)
            last = _selector(name[correction.end() :].strip(), context)
            if first and last:
                if slot and slot != last:
                    raise RejectedDecision("ambiguous_preset")
                return last
        if slot:
            return slot
    return None


def _language(value: str) -> str | None:
    if correction := _REPAIR.search(value):
        if value[: correction.start()] not in _LANGUAGES:
            return None
        value = value[correction.end() :]
    return _LANGUAGES.get(value)


def _compact(phrase: str) -> str:
    if _CJK.search(phrase):
        phrase = phrase.replace(" ", "")
    return _ADVERB.sub("", phrase, count=1)


def _clause(phrase: str, context: DecisionContext) -> tuple[Operation, ...] | None:
    if slot := _preset(phrase, context):
        return (bind_operation(Intent.APPLY_PRESET, slot, context),)
    return _setting(_compact(phrase), context)


def _setting(phrase: str, context: DecisionContext) -> tuple[Operation, ...] | None:
    if switch := _switch(phrase) or _switch_correction(phrase):
        targets, enabled = switch
        if targets == ("all",):
            patch = dict.fromkeys(CONTROLS, enabled)
            return (bind_operation(Intent.TOGGLE_ALL, patch, context),)
        return tuple(bind_operation("toggle_" + key, enabled, context) for key in targets)
    if predicate := words.match_predicate(phrase):
        return (bind_operation(*predicate, context),)
    for pattern, start, targets in _CAPTURE:
        if match := re.fullmatch(pattern, phrase):
            enabled = match[1] in (start, "해")
            return tuple(bind_operation("toggle_" + key, enabled, context) for key in targets)
    if _SECONDARY_OFF.fullmatch(phrase):
        return (bind_operation(Intent.SET_SELF_DST2, None, context),)
    for rule in _CONVERSATION:
        if match := rule.fullmatch(phrase):
            if language := _language(match[1]):
                return (bind_operation(Intent.SET_LANG_BOTH, language, context),)
    for intent, rule in _LANGUAGE_RULES:
        if match := rule.fullmatch(phrase):
            if intent is Intent.SET_PEER_SOURCE and match[1] in _AUTO:
                return (bind_operation(Intent.SET_PEER_AUTO, None, context),)
            if intent is Intent.SET_SELF_DST2 and match[1] == "off":
                return (bind_operation(intent, None, context),)
            if language := _language(match[1]):
                return (bind_operation(intent, language, context),)
    return None


def _compound(phrase: str, context: DecisionContext) -> DesiredSettings | None:
    goals = []
    start = 0
    for index, join in enumerate(_JOIN.finditer(phrase)):
        if index == 0:
            for entry in context.slots:
                alias = normalize_preset_alias(entry.alias)
                if alias and alias in phrase and _JOIN.search(alias):
                    return None
        if _REPAIR.match(phrase, join.start()):
            continue
        left = phrase[start : join.start()].strip()
        if not left:
            continue
        if stem := join["stem"]:
            left += _KO_ENDINGS[stem]
        if not (part := _clause(left, context)):
            continue
        goals.extend(part)
        start = join.end()
        if tail := _clause(phrase[start:].strip(), context):
            goals.extend(tail)
            return make_settings(tuple(dict.fromkeys(goals)))
    return None


def interpret_local(text: str, context: DecisionContext) -> DesiredSettings | None:
    normalized = normalize_preset_alias(text)
    phrase = _POLITENESS.sub("", normalized.rstrip(".!?。").strip())
    if phrase.endswith("주겠어"):
        if not normalized.endswith("?"):
            raise RejectedDecision("ambiguous_request")
        phrase = phrase.removesuffix("주겠어") + "줄래"
    if slot := _preset(phrase, context):
        return make_settings((bind_operation(Intent.APPLY_PRESET, slot, context),))
    compact = _compact(phrase)
    if _PROHIBITION.fullmatch(compact):
        raise RejectedDecision("prohibition")
    if _STATUS.fullmatch(compact):
        return make_settings((bind_operation(Intent.STATUS, None, context),))
    if goals := _setting(compact, context):
        return make_settings(goals)
    if exception := _exception(compact, context):
        return make_settings(exception)
    return _compound(phrase, context)
