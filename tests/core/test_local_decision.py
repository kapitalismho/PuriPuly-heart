import pytest

from puripuly_heart.core.voice_input.decision import (
    AllPatch,
    CatalogSlot,
    DecisionContext,
    DesiredSettings,
    Intent,
    Operation,
    PresetRef,
    RejectedDecision,
)
from puripuly_heart.core.voice_input.local_decision import interpret_local, validate_preset

_CONTEXT = DecisionContext(
    (CatalogSlot(1, "Harbor", 11), CatalogSlot(2, "별빛", 17), CatalogSlot(3, "Aurora", 21))
)


@pytest.mark.parametrize(
    ("text", "slot", "revision"),
    [
        ("프리셋 2로 바꿔줘", 2, 17),
        ("저장된 프리 셋 ２번으로 바꿔 주세요.", 2, 17),
        ("프리셋 두 번째로 바꿔 주세요", 2, 17),
        ("별빛 프리셋으로 변경해 줘.", 2, 17),
        ("プリセットＡｕｒｏｒａにして", 3, 21),
        ("フリセットを二番に変えて。", 2, 17),
        ("三つ目のプリセットに切り替えてくれる？", 3, 21),
        ("请选择已保存的预设2", 2, 17),
        ("切换到预设三", 3, 21),
        ("Выбери сохранённый пресет номер два", 2, 17),
        ("Включи первый пресет, пожалуйста.", 1, 11),
        ("Please switch to preset three!", 3, 21),
        ("Activate saved preset two", 2, 17),
        ("Could you select the Harbor preset?", 1, 11),
    ],
)
def test_selector_binds_only_the_named_snapshot(text: str, slot: int, revision: int) -> None:
    assert interpret_local(text, _CONTEXT) == DesiredSettings(
        (Operation(Intent.APPLY_PRESET, PresetRef(slot, revision)),)
    )
    validate_preset(text, _CONTEXT, slot)
    with pytest.raises(RejectedDecision):
        validate_preset(text, _CONTEXT, slot % 3 + 1)


@pytest.mark.parametrize(
    ("text", "slot"),
    [
        ("Use saved setup one... no, wait, setup three, please.", 3),
        ("Switch to preset two, actually three, and enable captions.", 3),
        ("프리셋 1번 말고 2번으로 바꾸고 자막도 켜 줘", 2),
        ("이번에는 별빛으로 돌아가고 싶어", 2),
        ("HarborじゃなくてAuroraにして。", 3),
        ("能不能用预设三然后打开字幕？", 3),
        ("Выбери пресет номер два и включи перевод.", 2),
        ("I want to go back to Aurora for this call.", 3),
        ("Use Aurora rather than Harbor and enable captions", 3),
        ("Switch to my second saved setup for today", 2),
    ],
)
def test_model_slot_evidence_survives_free_wording_and_correction(text: str, slot: int) -> None:
    validate_preset(text, _CONTEXT, slot)
    with pytest.raises(RejectedDecision):
        validate_preset(text, _CONTEXT, 1)


@pytest.mark.parametrize(
    ("text", "slot"),
    [
        ("Switch to preset Aurora Bay.", 3),
        ("Switch to preset Winter Aurora.", 3),
        ("Can we go back to Aurora Bay for this call?", 3),
        ("Please go back to Winter Aurora", 3),
        ("Turn captions on, but don't load preset two", 2),
        ("Use Harbor rather than Aurora and enable captions", 3),
        ("Use preset Aurora-Bay", 3),
        ("Switch to preset Harborview", 1),
        ("Use preset StarHarbor", 1),
        ("Load preset Aurorra", 3),
        ("프리셋 별빛바다로 바꿔 줘", 2),
        ("Switch to preset 12", 1),
        ("Select slot 2.5", 2),
        ("프리셋 20번으로 바꿔줘", 2),
        ("Use preset one or preset two", 1),
        ("Use preset one or two", 1),
        ("이 프리셋으로 바꿔 줘", 2),
        ("Enable the second output", 2),
        ("이 프리셋 말고 다른 설정으로 바꿔 줘", 2),
    ],
)
def test_model_cannot_invent_or_partially_match_a_selector(text: str, slot: int) -> None:
    assert interpret_local(text, _CONTEXT) is None
    with pytest.raises(RejectedDecision):
        validate_preset(text, _CONTEXT, slot)


def test_longer_alias_is_not_evidence_for_the_shorter_slot() -> None:
    context = DecisionContext((CatalogSlot(1, "Blue", 4), CatalogSlot(2, "Blue Sky", 8)))
    assert interpret_local("Switch to preset BLUE   SKY", context) == DesiredSettings(
        (Operation(Intent.APPLY_PRESET, PresetRef(2, 8)),)
    )
    text = "Use Blue Sky and show captions"
    validate_preset(text, context, 2)
    with pytest.raises(RejectedDecision):
        validate_preset(text, context, 1)


@pytest.mark.parametrize(
    ("first", "second", "text"),
    [
        ("Night", "ＮＩＧＨＴ", "Select preset Night"),
        ("Harbor", "Number One", "Use preset Number One"),
        ("Harbor", "Номер один", "Выбери пресет номер один"),
        ("두 번째", "Home", "프리셋 두 번째로 바꿔 줘"),
    ],
)
def test_name_collisions_cannot_be_resolved_by_the_model(
    first: str, second: str, text: str
) -> None:
    context = DecisionContext((CatalogSlot(1, first, 1), CatalogSlot(2, second, 1)))
    with pytest.raises(RejectedDecision):
        interpret_local(text, context)
    for slot in (1, 2):
        with pytest.raises(RejectedDecision):
            validate_preset(text, context, slot)


@pytest.mark.parametrize(
    ("all_on", "all_off", "mic_on", "mic_off"),
    [
        ("전체 켜 줘", "전체 꺼 줘", "마이크 켜 줘", "마이크 꺼 줘"),
        ("全部をオンにして", "全部をオフにして", "マイクをオンにして", "マイクをオフにして"),
        ("打开全部", "关闭全部", "打开麦克风", "关闭麦克风"),
        ("Включи всё", "Выключи всё", "Включи микрофон", "Выключи микрофон"),
        ("Turn everything on", "Turn everything off", "Turn my mic on", "Turn Talk off"),
    ],
)
def test_all_and_mic_are_different_scopes(
    all_on: str, all_off: str, mic_on: str, mic_off: str
) -> None:
    for text, enabled in ((all_on, True), (all_off, False)):
        assert interpret_local(text, _CONTEXT) == DesiredSettings(
            (Operation(Intent.TOGGLE_ALL, AllPatch(enabled, enabled, enabled, enabled)),)
        )
    for text, enabled in ((mic_on, True), (mic_off, False)):
        assert interpret_local(text, _CONTEXT) == DesiredSettings(
            (Operation(Intent.TOGGLE_TALK, enabled),)
        )


@pytest.mark.parametrize(
    ("text", "intent", "value"),
    [
        ("내 마이크로 듣기 시작해 줘", Intent.TOGGLE_TALK, True),
        ("내 목소리 인식해 줘", Intent.TOGGLE_TALK, True),
        ("상대방 목소리 인식 시작해 줘", Intent.TOGGLE_LISTEN, True),
        ("Start listening through my mic.", Intent.TOGGLE_TALK, True),
        ("Start listening to my partner.", Intent.TOGGLE_LISTEN, True),
        ("Please mute my microphone", Intent.TOGGLE_TALK, False),
        ("こっちのマイクを切ってくれる？", Intent.TOGGLE_TALK, False),
        ("把我这边的麦克风打开吧。", Intent.TOGGLE_TALK, True),
        ("Включите микрофон, пожалуйста.", Intent.TOGGLE_TALK, True),
        ("자막 꺼 주세요", Intent.TOGGLE_CAPTIONS, False),
        ("字幕を消して", Intent.TOGGLE_CAPTIONS, False),
        ("关闭字幕", Intent.TOGGLE_CAPTIONS, False),
        ("Please turn Talk off.", Intent.TOGGLE_TALK, False),
        ("일본어로 대화하자", Intent.SET_LANG_BOTH, "ja"),
        ("会話の言語を英語にして。", Intent.SET_LANG_BOTH, "en"),
        ("Set my output to Japanese", Intent.SET_SELF_TARGET, "ja"),
        ("把对方语言设为繁体中文", Intent.SET_PEER_SOURCE, "zh-TW"),
        ("상대방 언어를 자동으로 바꿔 줘", Intent.SET_PEER_AUTO, None),
        ("相手の言語を自動判定にしてください", Intent.SET_PEER_AUTO, None),
        ("Set partner input to auto", Intent.SET_PEER_AUTO, None),
        ("Set secondary output to simplified Chinese", Intent.SET_SELF_DST2, "zh-CN"),
        ("Отключи второй язык перевода.", Intent.SET_SELF_DST2, None),
        ("보조 출력 꺼 줘", Intent.SET_SELF_DST2, None),
        ("상태 알려 줘", Intent.STATUS, None),
        ("今の設定を教えて", Intent.STATUS, None),
        ("当前状态", Intent.STATUS, None),
        ("Сообщи статус", Intent.STATUS, None),
        ("Report my status", Intent.STATUS, None),
    ],
)
def test_complete_request_does_not_change_unmentioned_fields(
    text: str, intent: Intent, value: str | bool | None
) -> None:
    assert interpret_local(text, _CONTEXT) == DesiredSettings((Operation(intent, value),))


@pytest.mark.parametrize(
    ("text", "first", "second"),
    [
        ("자막과 번역 둘 다 켜 줘", Intent.TOGGLE_CAPTIONS, Intent.TOGGLE_TRANSLATION),
        ("字幕と翻訳を両方オンにして", Intent.TOGGLE_CAPTIONS, Intent.TOGGLE_TRANSLATION),
        ("请开启收听和翻译", Intent.TOGGLE_LISTEN, Intent.TOGGLE_TRANSLATION),
        ("Включи перевод и субтитры.", Intent.TOGGLE_TRANSLATION, Intent.TOGGLE_CAPTIONS),
        (
            "Turn on both captions and translation",
            Intent.TOGGLE_CAPTIONS,
            Intent.TOGGLE_TRANSLATION,
        ),
        ("내 목소리와 상대방 목소리 둘 다 인식해 줘", Intent.TOGGLE_TALK, Intent.TOGGLE_LISTEN),
        ("Turn Talk and Listen on", Intent.TOGGLE_TALK, Intent.TOGGLE_LISTEN),
    ],
)
def test_shared_predicate_applies_to_both_named_targets(
    text: str, first: Intent, second: Intent
) -> None:
    assert interpret_local(text, _CONTEXT) == DesiredSettings(
        (Operation(first, True), Operation(second, True))
    )


def test_conversation_language_and_captions_are_independent_goals() -> None:
    assert interpret_local("일본어로 대화하고 자막도 켜 줘", _CONTEXT) == DesiredSettings(
        (Operation(Intent.SET_LANG_BOTH, "ja"), Operation(Intent.TOGGLE_CAPTIONS, True))
    )


@pytest.mark.parametrize(
    ("text", "mic"),
    [
        ("Leave my microphone alone and turn everything else on", "keep"),
        ("Could you keep the mic as is but enable everything else?", "keep"),
        ("Turn everything on but switch my microphone off", False),
        ("마이크는 건드리지 말고 나머지 스위치는 다 켜 줘", "keep"),
        ("전체 켜고 마이크는 꺼 줘", False),
        ("マイク以外は全部オンにして", "keep"),
        ("除了麦克风，其他功能都打开", "keep"),
        ("Включи всё, кроме микрофона.", "keep"),
    ],
)
def test_all_exceptions_distinguish_unchanged_from_off(text: str, mic: str | bool) -> None:
    assert interpret_local(text, _CONTEXT) == DesiredSettings(
        (Operation(Intent.TOGGLE_ALL, AllPatch(mic, True, True, True)),)
    )


@pytest.mark.parametrize(
    "text",
    [
        "자막 켜지 마",
        "전체 켜 주겠어.",
        "マイクをオンにしないで。",
        "不要打开麦克风",
        "Не включай микрофон.",
        "Don't turn on Talk",
    ],
)
def test_prohibition_never_implies_the_inverse(text: str) -> None:
    with pytest.raises(RejectedDecision):
        interpret_local(text, _CONTEXT)


@pytest.mark.parametrize(
    "text",
    [
        "Turn captions on, tell me the status, then turn them off.",
        "Turn Talk on only if preset two is already active.",
        "Turn on both Talk",
        "프리셋 2로 바꿔줘, 아니 3번이랑 둘 다 동시에.",
        "자막 켜고 앱 종료해",
        "전체 켜 줘, 아니 잠깐만",
        "마이크 켜 줘, 라고 친구가 말했어.",
        "Start listening",
        "マイクと字幕、どっちかだけオンにして。",
        "请把对话语言改成中文。",
        "Set my output to Chinese",
        "打开麦克风，同时关掉麦克风，不对我还没想好。",
        "Мне сказали: «Отключи все функции».",
        "Please hide the words on my screen if my microphone is off",
        "字幕，打开麦克风",
        "打开翻译，字幕就别显示了，除非我说可以。",
        "他说打开翻译，字幕就别显示了。",
        "打开翻译，别打开字幕。",
        "别显示字幕。",
        "字幕不显示了。",
        "打开翻译，字幕不再显示了。",
        "Turn on both Talk and my mic",
        "Выключи микрофон, выключи микрофон, если можно",
        "マイクはオン",
        "Show captions and start my microphone only if translation starts",
        "키워 줘",
        "마이크 키워 줘",
        "마잌 볼륨 키워 줘",
        "화면에 뜨는 글자 좀 숨겨 달라고 했어",
        "맘에 들면 마이크 켜고 번역해 줘",
        "이번 프리셋으로 바꿔 줘",
        "내 말 들어 줘",
        "프리셋 ２번으로 바꾸고 자막 켜지 마",
        "자막 켜고 앱 종료하고 마이크 켜 줘",
        "If possible, turn off translation and unmute my mic",
        "Hide the captions and don't start listening",
        "Turn on translation and hide my microphone",
        "Select pre-set Aurora Bay and enable captions",
        "Select pre set 21 and enable captions",
        "Switch to preset 1 or 2 and turn Talk on",
        "Turn on my mic but captions",
        "I told her to pick up my voice through my mic",
        "把屏幕上的文字隐藏起来的话会怎样",
        "マイクをオンにして、という話を聞いた。",
        "Сказали включить перевод и убрать субтитры.",
    ],
)
def test_no_prefix_or_inferred_capture_on_deferral(text: str) -> None:
    assert interpret_local(text, _CONTEXT) is None


@pytest.mark.parametrize(
    "text",
    [
        "화면에 뜨는 글자 좀 숨겨줘.",
        "화면 글씨 안 보이게 해 주세요",
        "눈앞에 뜨는 자막 좀 없애 줄래?",
        "자막 좀 꺼 줄 수 있어?",
        "Hide the subtitles.",
        "Please hide the words on my screen",
        "Could you remove the on-screen text?",
        "画面の文字を消して。",
        "字幕を非表示にしてくれる？",
        "把屏幕上的文字隐藏起来。",
        "屏幕上别再显示字幕了。",
        "螢幕上別再顯示字幕了。",
        "隱藏螢幕上的文字",
        "Скрой текст на экране.",
        "Убери субтитры с экрана.",
    ],
)
def test_visible_text_is_not_translation(text):
    assert interpret_local(text, _CONTEXT) == DesiredSettings(
        (Operation(Intent.TOGGLE_CAPTIONS, False),)
    )


@pytest.mark.parametrize(
    "text",
    [
        "번역은 켜고 자막은 꺼 줘.",
        "번역기 켜고 화면 글씨 숨겨 줘",
        "번역 시작하고 화면에 나오는 글자를 없애 주세요",
        "Start translating, but hide the captions.",
        "翻訳を始めて、目の前に出てる字幕を消して。",
        "开始翻译，并把眼前的字幕藏起来",
        "Включи перевод, а субтитры скрой.",
        "Turn on translation and turn off captions.",
        "Could you enable the translator and hide the subtitles?",
        "翻訳をオンにして、字幕をオフにして。",
        "翻訳機能をオンにして画面の文字を消して。",
        "打开翻译，关闭字幕。",
        "打开翻译，字幕就别显示了。",
        "開啟翻譯，字幕就別顯示了。",
        "字幕不要再显示了，打开翻译。",
        "开启翻译并隐藏字幕",
        "Включи перевод и скрой субтитры.",
    ],
)
def test_distinct_predicates_bind_only_their_own_targets(text):
    result = interpret_local(text, _CONTEXT)
    assert result is not None and not result.omissions
    assert sorted(result.goals, key=lambda goal: goal.intent) == [
        Operation(Intent.TOGGLE_CAPTIONS, False),
        Operation(Intent.TOGGLE_TRANSLATION, True),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "대화 언어를 영어로, 아니 일본어로 바꾸고 자막도 켜 줘",
        "Set conversation language to English, actually Japanese and show subtitles",
        "会話は英語、いや、やっぱり日本語にして、字幕を表示して",
        "把对话语言改成英语，不对日语，并打开字幕",
        "Поменяй язык разговора на английский, точнее японский и включи субтитры",
    ],
)
def test_correction_only_replaces_the_language_operand(text):
    assert interpret_local(text, _CONTEXT) == DesiredSettings(
        (Operation(Intent.SET_LANG_BOTH, "ja"), Operation(Intent.TOGGLE_CAPTIONS, True))
    )


@pytest.mark.parametrize(
    "text",
    [
        "프리셋 1번 말고 2번으로 바꾸고 자막도 켜 줘",
        "Switch to preset one, actually two, and enable captions.",
        "フリ セットを二番にして、字幕を表示して",
        "切换到预 设二并打开字幕",
        "Выбери пре сет номер два и включи субтитры.",
    ],
)
def test_compound_preset_keeps_revision_and_never_infers_capture(text):
    assert interpret_local(text, _CONTEXT) == DesiredSettings(
        (Operation(Intent.APPLY_PRESET, PresetRef(2, 17)), Operation(Intent.TOGGLE_CAPTIONS, True))
    )


@pytest.mark.parametrize(
    "text",
    [
        "打开麦克风，同时关掉麦克风。",
        "显示字幕，字幕就别显示了。",
        "Выключи микрофон, выключи микрофон, включи микрофон.",
        "마이크 켜고 마이크 꺼 줘",
        "Turn everything on and turn my mic off",
        "Start listening to my partner and disable Listen",
        "Talk in Japanese and set my output to English",
    ],
)
def test_unresolved_overlapping_goals_never_use_last_write_wins(text):
    with pytest.raises(RejectedDecision, match="conflicting_targets"):
        interpret_local(text, _CONTEXT)


@pytest.mark.parametrize(
    "text",
    [
        "Хватит ловить мой голос, выключи микрофон.",
        "마이크 꺼 줘, 말하기도 꺼 줘",
        "Turn my mic off and mute my microphone",
        "Turn off Talk and my mic",
        "マイクを切って、トークをオフにして。",
        "关闭麦克风，关掉我的麦。",
    ],
)
def test_repeated_microphone_stop_has_one_effect(text):
    assert interpret_local(text, _CONTEXT) == DesiredSettings(
        (Operation(Intent.TOGGLE_TALK, False),)
    )


def test_repeated_goal_preserves_independent_settings():
    assert interpret_local("Hide captions, start translating and hide subtitles", _CONTEXT) == (
        DesiredSettings(
            (Operation(Intent.TOGGLE_CAPTIONS, False), Operation(Intent.TOGGLE_TRANSLATION, True))
        )
    )


@pytest.mark.parametrize(
    "text",
    [
        "지금 잠깐 마이크 좀 꺼 줄래?",
        "마이크 켜 줘, 아니 꺼 줘",
        "Turn on my mic, actually turn it off.",
        "マイクをオンにして、いや、オフにして。",
        "打开麦克风，不对，关闭麦克风",
        "Включи микрофон, нет, выключи микрофон",
    ],
)
def test_corrected_microphone_does_not_start_either_source(text):
    assert interpret_local(text, _CONTEXT) == DesiredSettings(
        (Operation(Intent.TOGGLE_TALK, False),)
    )


@pytest.mark.parametrize(
    "text",
    ["프리 셋 이 번으로 바꿔 줘", "Use pre set two", "Select pre-set ２", "Load pre-set two"],
)
def test_transcript_variants_are_scoped_to_the_preset_noun(text):
    assert interpret_local(text, _CONTEXT) == DesiredSettings(
        (Operation(Intent.APPLY_PRESET, PresetRef(2, 17)),)
    )
    validate_preset(text, _CONTEXT, 2)


def test_exact_alias_survives_asr_spelling_and_connectors():
    context = DecisionContext((CatalogSlot(1, "Pre Set", 4), CatalogSlot(2, "Pre-Set", 8)))
    assert interpret_local("Use preset Pre-Set", context) == DesiredSettings(
        (Operation(Intent.APPLY_PRESET, PresetRef(2, 8)),)
    )
    context = DecisionContext(
        (CatalogSlot(1, "Sky", 4), CatalogSlot(2, "Sky and unmute my mic", 8))
    )
    assert interpret_local("Use preset Sky and unmute my mic and enable captions", context) is None


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("마잌 키어 줘", Intent.TOGGLE_TALK),
        ("내 마이크로 내 목소리만 들어 줄래?", Intent.TOGGLE_TALK),
        ("ヘッドセットのマイクで私の声を拾って。", Intent.TOGGLE_TALK),
        ("用我的麦克风识别我说的话吧", Intent.TOGGLE_TALK),
        ("Can you pick up my voice through my headset mic?", Intent.TOGGLE_TALK),
        ("Слушай мой голос через микрофон гарнитуры.", Intent.TOGGLE_TALK),
        ("상대방이 하는 말도 인식해 줘", Intent.TOGGLE_LISTEN),
        ("相手の話も聞き取ってくれる？", Intent.TOGGLE_LISTEN),
        ("现在开始识别对方说的话吧。", Intent.TOGGLE_LISTEN),
        ("Start recognizing the other person’s voice now.", Intent.TOGGLE_LISTEN),
        ("Начни распознавать речь собеседника прямо сейчас.", Intent.TOGGLE_LISTEN),
    ],
)
def test_capture_paraphrases_do_not_start_an_extra_source(text, intent):
    assert interpret_local(text, _CONTEXT) == DesiredSettings((Operation(intent, True),))


@pytest.mark.parametrize(
    "text",
    [
        "除了我的麦克风，其他三项都打开",
        "我的麦克风别动，其他功能都打开",
        "Мой микрофон не трогай, остальное включи.",
        "Включи всё, кроме моего микрофона.",
        "Leave the microphone alone and turn the other three on",
    ],
)
def test_explicit_unchanged_microphone_is_not_an_implicit_start(text):
    assert interpret_local(text, _CONTEXT) == DesiredSettings(
        (Operation(Intent.TOGGLE_ALL, AllPatch("keep", True, True, True)),)
    )


def test_keep_is_not_off_or_a_global_exception():
    assert interpret_local("자막은 그대로 두고 번역만 켜", _CONTEXT) == DesiredSettings(
        (Operation(Intent.TOGGLE_TRANSLATION, True),)
    )
    assert interpret_local("Turn everything off except captions", _CONTEXT) == DesiredSettings(
        (Operation(Intent.TOGGLE_ALL, AllPatch(False, False, False, "keep")),)
    )
    assert interpret_local("자막 빼고 전부 켜 줘", _CONTEXT) == DesiredSettings(
        (Operation(Intent.TOGGLE_ALL, AllPatch(True, True, True, "keep")),)
    )
