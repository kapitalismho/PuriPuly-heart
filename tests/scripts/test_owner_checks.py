from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from scripts.owner_checks import judge, record

START = 1_800_000_000.0


def facts(*given: tuple[float, str, dict[str, Any]], end: float = 7200.0) -> judge.Facts:
    begun = [(0.0, "started", {}), *given, (end, "stopped", {})]
    return judge.Facts({"at": START + at, "kind": kind, **more} for at, kind, more in begun)


def answer(found: judge.Facts, key: str, **answers: str) -> judge.Row:
    row = next(row for row in judge.rows(found) if row.key == key)
    return judge.settled(row, found, answers)


def link(active: bool, route: str, people: int = 1, linked: int = 1) -> dict[str, Any]:
    return {"active": active, "route": route, "people": people, "linked": linked}


VRCHAT = (1.0, "program", {"name": "vrchat", "runs": True})
CAPTIONS = (2.0, "switch", {"name": "captions", "on": True})
HEADSET = (2.0, "captions", {"target": "steamvr", "wanted": "steamvr"})


def peer(at: float, number: int, *, drawn: bool = True) -> list[tuple[float, str, dict[str, Any]]]:
    line = {"line": number, "channel": "peer"}
    told = [(at, "line", line), (at + 1, "translated", line)]
    return told + ([(at + 1.1, "caption", {**line, "target": "steamvr"})] if drawn else [])


def test_a_link_that_drops_and_returns_answers_the_two_home_checks() -> None:
    found = facts(
        VRCHAT,
        (10, "direct_link", link(True, "waiting", linked=0)),
        (14, "direct_link", link(True, "direct")),
        (20, "direct_line", {}),
        *peer(20, 1),
        (60, "direct_link", link(True, "game_audio", linked=0)),
        *peer(70, 2),
        (90, "direct_link", link(True, "direct")),
        (120, "direct_link", link(False, "off", people=0, linked=0)),
    )
    for key in ("link_discovery", "link_delivery", "link_fallback", "link_recovery"):
        assert answer(found, key).answer == judge.WORKED, key
    assert "4 s after" in answer(found, "link_discovery").seen[0]
    assert answer(found, "link_stop").answer == judge.YOURS
    assert answer(found, "link_stop", link_stopped="no").answer == judge.FAILED
    assert answer(found, "link_once").answer == judge.YOURS


def test_a_link_that_never_comes_back_is_not_called_recovered() -> None:
    found = facts(
        VRCHAT,
        (14, "direct_link", link(True, "direct")),
        (20, "direct_line", {}),
        *peer(20, 1, drawn=False),
        (60, "direct_link", link(True, "waiting", linked=0)),
        (70, "line", {"line": 2, "channel": "peer"}),
    )
    assert answer(found, "link_delivery").answer == judge.FAILED
    assert answer(found, "link_fallback").answer == judge.FAILED
    assert answer(found, "link_recovery").answer == judge.NOT_TRIED


def test_a_setting_that_follows_an_avatar_change_is_a_question() -> None:
    changed = {"command": "settings.apply", "status": "applied", "by": "avatar"}
    alone = facts((10, "avatar_changed", {}))
    assert answer(alone, "avatar_swap").answer == judge.WORKED
    assert answer(alone, "avatar_menu").answer == judge.NOT_TRIED
    followed = facts((10, "avatar_changed", {}), (12, "command", changed))
    assert answer(followed, "avatar_swap").answer == judge.YOURS
    assert answer(followed, "avatar_swap", touched_menu="no").answer == judge.FAILED
    assert answer(followed, "avatar_swap", touched_menu="yes").answer == judge.WORKED
    later = facts((10, "avatar_changed", {}), (60, "command", changed))
    assert answer(later, "avatar_swap").answer == judge.WORKED
    assert answer(later, "avatar_menu").answer == judge.WORKED


def test_what_was_hidden_is_never_called_not_tried_or_working() -> None:
    blind = {"since": START + 5, "until": START + 9, "why": "not_connected_to_the_app"}
    assert answer(facts(), "photo").answer == judge.NOT_TRIED
    assert answer(facts((9, "blind", blind)), "photo").answer == judge.YOURS
    assert answer(facts((9, "blind", blind)), "photo", tried_photo="no").answer == judge.NOT_TRIED
    assert answer(facts(), "photo", tried_photo="yes").answer == judge.FAILED
    assert answer(facts((9, "blind", blind)), "photo", tried_photo="yes").answer == judge.YOURS
    trouble = facts((9, "recorder_trouble", {"what": "log.OSError.1"}))
    assert answer(trouble, "photo").answer == judge.YOURS
    cut_off = judge.Facts([{"at": START, "kind": "started"}])
    assert answer(cut_off, "photo").answer == judge.YOURS
    assert "without being stopped" in judge.report(cut_off, {})


def test_a_check_only_the_owner_can_finish_stays_open_without_an_answer() -> None:
    found = facts(VRCHAT, STEAMVR, CAPTIONS, HEADSET, *peer(20, 1))
    assert answer(found, "others_captions").answer == judge.YOURS
    seen = {"captions_readable": "yes", "translation_sense": "yes"}
    assert answer(found, "others_captions", **seen).answer == judge.WORKED
    seen["captions_readable"] = "no"
    assert answer(found, "others_captions", **seen).answer == judge.FAILED


def test_most_lines_missing_is_a_failure_with_its_cause_and_time() -> None:
    failure = {"component": "captions", "code": "renderer_silent"}
    found = facts(
        VRCHAT,
        STEAMVR,
        CAPTIONS,
        HEADSET,
        *peer(20, 1),
        *peer(40, 2, drawn=False),
        (40.5, "failure", failure),
    )
    row = answer(found, "others_captions", captions_readable="yes", translation_sense="yes")
    assert row.answer == judge.FAILED
    told = "; ".join(row.seen)
    assert f"missing at {judge.clock(START + 40)} (captions: renderer_silent)" in told


APP = (1.0, "app", {"version": "3.0.9", "again": False, "ran_before": False})
STEAMVR = (1.0, "program", {"name": "steamvr", "runs": True})


@pytest.mark.parametrize(
    ("used", "expected"),
    [
        (lambda minute: 200 + minute / 10, judge.WORKED),
        (lambda minute: 200 if minute < 60 else 900, judge.WORKED),
        (lambda minute: 200 + minute * 6, judge.FAILED),
    ],
    ids=["steady", "one jump", "endless"],
)
def test_an_evening_fails_when_memory_keeps_growing(used: Any, expected: str) -> None:
    measured = [
        (minute * 60.0 + 5, "memory", {"megabytes": {"puripulyheartcore.exe": used(minute)}})
        for minute in range(120)
    ]
    found = facts(VRCHAT, APP, *measured)
    assert answer(found, "evening", evening_fine="yes").answer == expected
    assert ("kept growing" in judge.report(found, {})) == (expected == judge.FAILED)


def test_an_evening_needs_the_app_and_someone_watching() -> None:
    fine = {"evening_fine": "yes"}
    assert answer(facts(VRCHAT), "evening", **fine).answer == judge.NOT_TRIED
    closed = facts(
        VRCHAT, APP, (300, "app_stopping", {"reason": "WindowClosed"}), (301, "app_gone", {})
    )
    assert answer(closed, "evening", **fine).answer == judge.NOT_TRIED
    blind = {"since": START + 60, "until": START + 5000, "why": "not_connected_to_the_app"}
    assert (
        answer(facts(VRCHAT, APP, (5000, "blind", blind)), "evening", **fine).answer == judge.YOURS
    )


def test_closing_and_reopening_the_app_is_no_breakdown() -> None:
    again = (400, "app", {"version": "3.0.9", "again": False, "ran_before": False})
    stop = (299, "app_stopping", {"reason": "WindowClosed"})
    fine = facts(VRCHAT, APP, stop, (300, "app_gone", {}), again)
    assert answer(fine, "evening", evening_fine="yes").answer == judge.WORKED
    crashed = facts(VRCHAT, APP, (300, "app_gone", {}), again)
    assert answer(crashed, "evening", evening_fine="yes").answer == judge.FAILED


def test_captions_that_fell_back_to_the_desktop_miss_the_headset() -> None:
    line = {"line": 1, "channel": "peer"}
    said = [
        (20, "line", line),
        (21, "translated", line),
        (21.1, "caption", {**line, "target": "desktop"}),
    ]
    fell_back = (2.0, "captions", {"target": "desktop", "wanted": "steamvr"})
    in_headset = facts(VRCHAT, STEAMVR, CAPTIONS, fell_back, *said)
    row = answer(in_headset, "others_captions")
    assert row.answer == judge.FAILED
    assert "drawn on the desktop instead" in row.seen[-1]
    assert answer(in_headset, "desktop_captions").answer == judge.NOT_TRIED
    on_a_screen = facts(VRCHAT, CAPTIONS, fell_back, *said)
    assert answer(on_a_screen, "others_captions").answer == judge.NOT_TRIED
    assert answer(on_a_screen, "desktop_captions", desktop_place="yes").answer == judge.WORKED


def test_lost_controllers_alone_are_no_failed_command() -> None:
    lost = (50, "hand", {"state": "lost", "reason": "steamvr_quit"})
    assert answer(facts(VRCHAT, STEAMVR, lost), "voice_command").answer == judge.NOT_TRIED


def test_puri_needs_a_card_for_her_change() -> None:
    by_puri = {"command": "osc.discovery.retry", "status": "applied", "by": "puri"}
    card = {"command": "chat.confirm", "status": "applied"}
    assert answer(facts((30, "command", by_puri)), "puri").answer == judge.NOT_TRIED
    pressed = facts((29, "asked", card), (30, "command", {**by_puri, "command": "settings.apply"}))
    assert answer(pressed, "puri").answer == judge.WORKED
    assert answer(facts((29, "asked", card)), "puri").answer == judge.FAILED


def test_a_look_of_puris_own_does_not_hide_a_change_that_failed() -> None:
    card = (29, "asked", {"command": "chat.confirm", "status": "applied"})
    failed = {"command": "settings.apply", "status": "persistence_failed", "by": "puri"}
    look = {"command": "osc.discovery.retry", "status": "applied", "by": "puri"}
    found = facts(card, (30, "command", failed), (40, "command", look))
    assert answer(found, "puri").answer == judge.FAILED


def test_a_photo_without_text_is_not_a_broken_photo() -> None:
    stages = [("connection", {}), ("accepted", {}), ("result", {"outcome": "no_text"})]
    seen = [
        (20.0 + at, "photo", {"stage": stage, "photo": "a", **more})
        for at, (stage, more) in enumerate(stages)
    ]
    assert answer(facts(*seen), "photo").answer == judge.YOURS
    assert answer(facts(*seen[:2]), "photo").answer == judge.FAILED
    assert answer(facts(*seen[:2], end=60), "photo").answer == judge.YOURS


def test_lines_that_were_never_meant_to_arrive_are_not_missing() -> None:
    off = (1.0, "switch", {"name": "translation", "on": False})
    typed = {"line": 1, "channel": "self", "origin": "you"}
    assert answer(facts(off, (20, "line", typed)), "typing").answer == judge.NOT_TRIED
    on = (1.0, "switch", {"name": "translation", "on": True})
    assert answer(facts(on, (20, "line", typed)), "typing").answer == judge.FAILED
    peers = [*peer(20, 1), (40, "line", {"line": 2, "channel": "peer"})]
    taken_back = (41, "withdrawn", {"line": 2, "channel": "peer"})
    seen = {"captions_readable": "yes", "translation_sense": "yes"}
    found = facts(VRCHAT, STEAMVR, CAPTIONS, HEADSET, *peers, taken_back)
    assert answer(found, "others_captions", **seen).answer == judge.WORKED
    forgotten = (6000, "withdrawn", {"line": 2, "channel": "peer"})
    found = facts(VRCHAT, STEAMVR, CAPTIONS, HEADSET, *peers, forgotten)
    assert answer(found, "others_captions", **seen).answer == judge.FAILED


def test_own_speech_that_is_never_sent_fails_the_chatbox() -> None:
    line = {"line": 1, "channel": "self"}
    said = [(20, "line", {**line, "origin": "mic"}), (21, "translated", line)]
    row = answer(facts(VRCHAT, *said), "own_chatbox")
    assert row.answer == judge.FAILED
    assert judge.clock(START + 20) in "; ".join(row.seen)


def test_captions_that_failed_earlier_name_their_cause() -> None:
    failed = (5.0, "captions", {"wanted": "steamvr", "failure": "device_lost"})
    found = facts(VRCHAT, STEAMVR, CAPTIONS, failed, *peer(600, 1, drawn=False))
    assert "captions: device_lost" in "; ".join(answer(found, "others_captions").seen)


def test_rows_nobody_is_asked_about_can_be_closed_after_a_gap() -> None:
    blind = {"since": START + 5, "until": START + 9, "why": "not_connected_to_the_app"}
    asked: list[str] = []

    def say(text: str) -> str:
        asked.append(text)
        return "n"

    found = facts((9, "blind", blind))
    answers = judge.ask(found, say)
    assert sum("Direct Link" in text for text in asked) == 1
    left = {row.answer for row in judge.rows(found) if judge.settled(row, found, answers)}
    assert left == {judge.NOT_TRIED}
    judge.ask(facts(), say)
    assert sum("Direct Link" in text for text in asked) == 1


def test_a_friend_who_leaves_is_no_dropped_link() -> None:
    found = facts(
        VRCHAT,
        APP,
        (14, "direct_link", link(True, "direct")),
        (60, "direct_link", link(True, "waiting", people=0, linked=0)),
        (90, "direct_link", link(True, "direct")),
    )
    assert answer(found, "link_fallback").answer == judge.NOT_TRIED
    assert answer(found, "link_recovery").answer == judge.NOT_TRIED


def test_switching_listen_off_is_no_dropped_link() -> None:
    def listen(on: bool) -> dict[str, Any]:
        return {"name": "listen", "on": on, "state": "on" if on else "off"}

    found = facts(
        VRCHAT,
        APP,
        (10, "switch", listen(True)),
        (14, "direct_link", link(True, "direct")),
        (60, "switch", listen(False)),
        (60, "direct_link", link(True, "off")),
        (90, "switch", listen(True)),
        (90, "direct_link", link(True, "direct")),
    )
    assert answer(found, "link_fallback").answer == judge.NOT_TRIED
    assert answer(found, "link_recovery").answer == judge.NOT_TRIED


def test_a_link_counts_as_fallen_back_only_for_lines_heard_meanwhile() -> None:
    found = facts(
        VRCHAT,
        APP,
        (14, "direct_link", link(True, "direct")),
        (60, "direct_link", link(True, "off", people=1, linked=0)),
        (90, "direct_link", link(True, "direct")),
        *peer(100, 1),
    )
    assert answer(found, "link_fallback").answer == judge.NOT_TRIED
    assert answer(found, "link_recovery").answer == judge.WORKED


def test_questions_take_only_fixed_answers() -> None:
    said = iter(["my friend's name", "y", "about 12", "12"])
    yes_no = judge.yes_no("a", "?")
    assert judge.one(yes_no, lambda _: next(said)) == "yes"
    assert judge.one(judge.Question("b", "?"), lambda _: next(said)) == "12"
    assert judge.one(yes_no, lambda _: " ") is None


def test_lines_of_the_log_lose_what_was_said_and_who_is_who() -> None:
    texts = [
        '[Conversation] Self · Manual · Original (Korean) · Original "secret words"',
        '[VoiceCommand] heard="secret turn=9 result=applied reason=secret" turn=1.2 '
        "result=unavailable reason=connect_voice_classifier models=secret:1ms speak_ms=3024",
        "[Photo] accepted photo_id=0123456789abcdef attempt_id=1 path=C:\\Users\\secret\\a.png",
        '[Failure] {"component": "provider.llm", "code": "secret words here", "detail": "secret"}',
        "captions.renderer: steamvr_not_running [8aa7141c1ef24548b8473674dcb36c0d] "
        '{"detail":"secret"}',
        "[SignIn] return refused service=openrouter reason=no_state",
        "something went wrong with secret@example.test",
        "[Update] could not reach https://secret.example",
    ]
    told = [fact for text in texts for fact in record.read_line("WARNING", text)]
    assert "secret" not in json.dumps(told)
    kinds = [kind for kind, _ in told]
    assert kinds == ["voice_command", "photo", "failure", "failure", "return_refused"] + [
        "warning",
        "warning",
    ]
    assert told[0][1]["result"] == "unavailable"
    assert told[0][1]["reason"] == "connect_voice_classifier"
    assert told[2][1]["code"] == "unlisted"
    assert told[3][1]["code"] == "steamvr_not_running"


def stamped(text: str) -> bytes:
    at = datetime.fromtimestamp(time.time()).isoformat(" ", "milliseconds")
    return f"{at} [INFO] pid=1 target: {text}\r\n".encode()


def kept(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (folder / judge.RECORD).read_text("utf-8").splitlines()]


def test_a_log_that_starts_over_loses_no_line(tmp_path: Path) -> None:
    log, older = tmp_path / record.LOG, tmp_path / record.OLDER_LOG
    log.write_bytes(
        b"2020-01-01 00:00:00.000 [INFO] pid=1 target: [Control] text.submit applied\r\n"
    )
    writer = record.Record(tmp_path / "record")
    writer.began -= 1
    follower = record.LogFile(writer)
    follower.found(tmp_path)
    with log.open("ab") as file:
        file.write(stamped("[Control] first.command applied"))
    follower.read()
    with log.open("ab") as file:
        file.write(stamped("[Control] second.command applied"))
    log.rename(older)
    log.write_bytes(stamped("[Control] third.command applied")[:-6])
    follower.read()
    with log.open("ab") as file:
        file.write(b"plied\r\n")
    follower.read()
    writer.close()
    told = kept(tmp_path / "record")
    assert [fact["command"] for fact in told] == [
        "first.command",
        "second.command",
        "third.command",
    ]


def test_a_log_replaced_twice_is_told_as_missing(tmp_path: Path) -> None:
    log = tmp_path / record.LOG
    log.write_bytes(stamped("[Control] first.command applied"))
    writer = record.Record(tmp_path / "record")
    writer.began -= 1
    follower = record.LogFile(writer)
    follower.found(tmp_path)
    follower.read()
    log.rename(tmp_path / "gone.log")
    log.write_bytes(stamped("[Control] third.command applied"))
    follower.read()
    writer.close()
    told = [fact["kind"] for fact in kept(tmp_path / "record")]
    assert told == ["command", "blind", "command"]
