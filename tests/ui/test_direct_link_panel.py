from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from puripuly_heart.app.ports.peer_sharing import PeerSharingParticipant, PeerSharingPresentation
from puripuly_heart.ui.components.settings import direct_link_panel
from puripuly_heart.ui.components.settings.direct_link_panel import DirectLinkPanel, people_view


def presentation(*people, route="direct", mode="auto", reason=None):
    return PeerSharingPresentation(True, None, True, mode, route, True, people, reason)


def person(number, state="connected", name="Haru"):
    return PeerSharingParticipant(number, name, state, None if state == "absent" else number)


@pytest.fixture(autouse=True)
def translation_keys(monkeypatch):
    monkeypatch.setattr(
        direct_link_panel, "t", lambda key, **values: " ".join((key, *map(str, values.values())))
    )


def test_reasons_name_the_person_they_concern_or_speak_for_the_room():
    one_missing = people_view(
        presentation(person(1), person(2, "absent"), person(3, "preparing"), route="connecting")
    )
    assert [(p.link, p.note) for p in one_missing.people] == [
        ("linked", ""),
        ("none", "direct_link.waiting"),
        ("linked", "direct_link.preparing"),
    ]
    assert one_missing.say == ""

    nobody_yet = people_view(presentation(person(1, "absent"), route="waiting"))
    assert nobody_yet.say == "direct_link.waiting"
    assert nobody_yet.people[0].note == ""

    listen_off = people_view(
        presentation(person(1), person(2, "preparing"), route="off", reason="listen_off")
    )
    assert listen_off.say == "direct_link.say.listen_off"
    assert [(p.link, p.note) for p in listen_off.people] == [("linked", ""), ("linked", "")]


def test_unusable_rooms_replace_the_names_and_the_invitation():
    for reason in ("fifth_participant", "room_ineligible", "roster_unknown"):
        view = people_view(presentation(route="off", reason=reason))
        assert view.big and not view.people and not view.can_invite


def test_invitations_fit_the_group_and_unknown_people_are_numbered():
    assert people_view(presentation(route="waiting")).can_invite
    assert not people_view(presentation(person(1))).can_invite
    group = people_view(presentation(person(1), person(2, name=None), mode="manual"))
    assert group.can_invite and group.can_leave
    assert [p.name for p in group.people] == ["Haru", "direct_link.person 2"]
    full = people_view(presentation(person(1), person(2), person(3), mode="manual"))
    assert not full.can_invite and full.can_leave


async def test_the_tile_starts_nothing_until_the_notice_is_accepted(monkeypatch):
    calls = []
    notices = []

    class Actions:
        notice_accepted = False

        def presentation(self):
            return PeerSharingPresentation(True, None, False, "off", "off", False, (), None)

        def observe(self, _callback):
            return lambda: None

        observe_speech = observe

        async def accept_notice(self):
            calls.append("accept")
            self.notice_accepted = True

        async def start(self):
            calls.append("start")

    def notice(_page, *, on_accept):
        notices.append(on_accept)
        return SimpleNamespace(open=lambda: None, dialog=SimpleNamespace(open=False))

    monkeypatch.setattr(direct_link_panel, "DirectLinkNotice", notice)
    actions = Actions()
    panel = DirectLinkPanel(
        SimpleNamespace(page=lambda: object(), show_snackbar=lambda *_: None),
        sharing=lambda: actions,
        run_task=lambda task, *args: asyncio.ensure_future(task(*args)),
    )
    panel.on_visible()
    panel._tile.on_click(None)
    await asyncio.sleep(0)
    assert calls == [] and len(notices) == 1
    notices[0]()
    await asyncio.sleep(0.01)
    assert calls == ["accept", "start"]
    panel._tile.on_click(None)
    await asyncio.sleep(0.01)
    assert calls == ["accept", "start", "start"] and len(notices) == 1
