from __future__ import annotations

import shutil
import struct
import types
from pathlib import Path

import pytest

ft = pytest.importorskip("flet")

from puripuly_heart.ui import i18n as i18n_module
from puripuly_heart.ui.views import about as about_module
from puripuly_heart.ui.views.about import AboutView
from tests.helpers.paths import SOURCE_ROOT
from tests.ui.test_motion import LoopPage, Mount


def _collect_click_handlers(control) -> list:
    handlers = []
    on_click = getattr(control, "on_click", None)
    if callable(on_click):
        handlers.append(on_click)
    content = getattr(control, "content", None)
    if content is not None:
        handlers.extend(_collect_click_handlers(content))
    controls = getattr(control, "controls", None)
    if controls:
        for child in controls:
            handlers.extend(_collect_click_handlers(child))
    return handlers


def _collect_text_values(control) -> list[str]:
    values = []
    value = getattr(control, "value", None)
    if isinstance(value, str):
        values.append(value)
    content = getattr(control, "content", None)
    if content is not None:
        values.extend(_collect_text_values(content))
    controls = getattr(control, "controls", None)
    if controls:
        for child in controls:
            values.extend(_collect_text_values(child))
    return values


def _row_cards(container) -> list:
    return [child.content for child in container.content.controls]


def test_about_view_uses_shared_card_wrapper_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    from puripuly_heart.ui.components.shared_card_wrapper import SharedCardWrapper

    monkeypatch.setattr(about_module, "_get_profile_image_path", lambda: "")
    monkeypatch.setattr(about_module, "_load_third_party_notices", lambda: "licenses")

    view = AboutView()

    controls = view.content.controls
    default_cards = [*_row_cards(controls[0]), *_row_cards(controls[1])]
    full_width_cards = [controls[2], controls[3]]

    assert len(default_cards) == 4
    assert all(isinstance(card, SharedCardWrapper) for card in default_cards)
    assert {card.height for card in default_cards} == {300}
    assert all(card.expand is True for card in default_cards)
    assert all(isinstance(card, SharedCardWrapper) for card in full_width_cards)
    assert all(card.height is None for card in full_width_cards)
    assert all(card.expand is False for card in full_width_cards)
    assert all(card.content.expand is False for card in full_width_cards)


def test_about_view_link_actions_handle_missing_page_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(about_module, "_get_profile_image_path", lambda: "")
    monkeypatch.setattr(about_module, "_load_third_party_notices", lambda: "licenses")
    monkeypatch.setattr(about_module.webbrowser, "open", lambda url: opened.append(url))

    view = AboutView()
    click_handlers = []
    for control in view.content.controls:
        click_handlers.extend(_collect_click_handlers(control))

    for handler in click_handlers:
        handler(None)

    assert "https://github.com/kapitalismho/PuriPuly-heart" in opened
    assert "https://x.com/kapitalismho" in opened
    assert "https://github.com/misyaguziya/VRCT" in opened
    assert "https://github.com/naeruru/mimiuchi" in opened
    assert "https://github.com/febilly/Yakutan" in opened
    assert "https://x.com/SUI32C" in opened
    assert "https://www.nagikokoro.best/" in opened
    assert "https://github.com/kascr" in opened
    assert "https://vrchat.com/home/user/usr_250dc79b-edbe-4d1d-be71-c7f2cd207ea6" in opened
    assert "https://discord.com/users/859837257917136918" in opened
    assert "https://x.com/NUN1EL" in opened
    assert "https://x.com/39eri_vr" in opened
    assert "https://github.com/fzcfweasdferttgg-png" in opened
    assert "https://vrchat.com/home/user/usr_7d77c22e-bc62-472f-acf3-33a3ab71ec57" in opened
    assert "https://x.com/nunu2991" in opened
    assert "https://www.instagram.com/moena1213?fqnt=MWNnMnJzemRsZ3o2MQ%3D%3D" in opened
    assert "https://vrchat.com/home/user/usr_39788233-af01-47a4-92da-c5ee39b20e06" in opened
    assert "https://github.com/KOZ39" in opened
    assert "https://space.bilibili.com/15157346" in opened


def test_about_view_special_thanks_names_render_from_i18n(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(about_module, "_get_profile_image_path", lambda: "")
    monkeypatch.setattr(about_module, "_load_third_party_notices", lambda: "licenses")

    localized_names = {
        "about.special_thanks.name.sui_32c": "localized:SUI_32C",
        "about.special_thanks.name.nagikokoro": "localized:Nagikokoro",
        "about.special_thanks.name.motoka96": "localized:motoka96",
        "about.special_thanks.name.ykol": "localized:_Ykol魚",
        "about.special_thanks.name.kascr": "localized:kascr_",
        "about.special_thanks.name.just_monika_v": "localized:Just Monika V",
        "about.special_thanks.name.fluvia": "localized:FLUVIA",
        "about.special_thanks.name.han_chole": "localized:Han โชเล่ย์",
        "about.special_thanks.name.ea_pe": "localized:EA_PE",
        "about.special_thanks.name.ephedrine": "localized:Ephedrine",
        "about.special_thanks.name.eri": "localized:~ eri ~",
        "about.special_thanks.name.tsuyu_shiro": "localized:梅雨Shiro",
        "about.special_thanks.name.xxxxxshiro": "localized:xxxxxShiro",
        "about.special_thanks.name.koz39": "localized:KOZ39",
        "about.special_thanks.name.cornerfish": "localized:Cornerfish",
    }

    monkeypatch.setattr(
        about_module,
        "t",
        lambda key, **_params: localized_names.get(key, key),
    )

    view = AboutView()

    rendered_names = [
        value
        for value in _collect_text_values(view.content.controls[2])
        if value.startswith("localized:")
    ]
    assert rendered_names == list(localized_names.values())


@pytest.mark.parametrize("locale", ["en", "ko", "zh-CN", "ja", "ru"])
def test_about_view_special_thanks_name_keys_exist_in_locale_bundles(locale: str) -> None:
    expected_names = {
        "about.special_thanks.name.sui_32c": "SUI_32C",
        "about.special_thanks.name.nagikokoro": "Nagikokoro",
        "about.special_thanks.name.motoka96": "motoka96",
        "about.special_thanks.name.ykol": "_Ykol魚",
        "about.special_thanks.name.kascr": "kascr_",
        "about.special_thanks.name.just_monika_v": "Just Monika V",
        "about.special_thanks.name.fluvia": "FLUVIA",
        "about.special_thanks.name.han_chole": "Han โชเล่ย์",
        "about.special_thanks.name.ea_pe": "EA_PE",
        "about.special_thanks.name.ephedrine": "Ephedrine",
        "about.special_thanks.name.eri": "~ eri ~",
        "about.special_thanks.name.fzcfweasdferttgg_png": "fzcfweasdferttgg-png",
        "about.special_thanks.name.tsuyu_shiro": "梅雨Shiro",
        "about.special_thanks.name.xxxxxshiro": "xxxxxShiro",
        "about.special_thanks.name.koz39": "KOZ39",
        "about.special_thanks.name.cornerfish": "Cornerfish",
    }

    bundle = i18n_module._load_bundle(locale)

    for key, expected_name in expected_names.items():
        assert bundle.get(key) == expected_name


def test_about_view_version_developer_and_inspired_motion_and_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(about_module, "_get_profile_image_path", lambda: "")
    monkeypatch.setattr(about_module, "_load_third_party_notices", lambda: "licenses")
    monkeypatch.setattr(AboutView, "update", lambda self: setattr(self, "_updated", True))
    view = AboutView()

    _, version_card = _row_cards(view.content.controls[0])
    developer_card, inspired_card = _row_cards(view.content.controls[1])
    version_label = version_card.content.content.controls[1].content
    developer_row = developer_card.content.content.controls[1].content
    developer_avatar = developer_row.controls[0]
    developer_label = developer_row.controls[2]
    inspired_links = inspired_card.content.content.controls[1].content.controls

    page = LoopPage()
    try:
        for control in (
            version_card,
            version_label,
            developer_card,
            developer_avatar,
            developer_label,
            inspired_card,
            *inspired_links,
            *(link.content for link in inspired_links),
        ):
            Mount(monkeypatch, control, page)

        version_card.on_hover(types.SimpleNamespace(control=version_card, data="true"))
        assert version_card.scale == 1.01
        assert version_label.color == about_module.COLOR_PRIMARY
        version_card.on_tap_down(types.SimpleNamespace(control=version_card))
        assert version_card.scale == 0.97
        page.drain(0.12)
        assert version_card.scale == 1.01

        developer_card.on_hover(types.SimpleNamespace(control=developer_card, data="true"))
        assert developer_card.scale == 1.01
        assert developer_avatar.scale == 1.03
        assert developer_avatar.animate_scale == ft.Animation(200, ft.AnimationCurve.EASE_OUT_BACK)
        assert developer_label.color == about_module.COLOR_PRIMARY
        developer_card.on_tap_down(types.SimpleNamespace(control=developer_card))
        assert developer_card.scale == 0.97
        page.drain(0.12)
        assert developer_card.scale == 1.01

        inspired_card.on_hover(types.SimpleNamespace(control=inspired_card, data="true"))
        assert inspired_card.scale == 1.01
        link = inspired_links[0]
        assert link.width == float("inf")
        link.on_hover(types.SimpleNamespace(control=link, data="true"))
        assert link.content.color == about_module.COLOR_PRIMARY
        assert link.content.scale is None
        link.on_tap_down(types.SimpleNamespace(control=link))
        assert link.scale == 0.97

        view.will_unmount()
        page.drain(0.20)
        assert version_card.scale == 1.0
        assert version_label.color == about_module.COLOR_ON_BACKGROUND
        assert developer_card.scale == 1.0
        assert developer_avatar.scale == 1.0
        assert developer_label.color == about_module.COLOR_ON_BACKGROUND
        assert inspired_card.scale == 1.0
        assert link.scale == 1.0
        assert link.content.color == about_module.COLOR_ON_BACKGROUND

        developer_card.on_hover(types.SimpleNamespace(control=developer_card, data="true"))
        developer_card.on_tap_down(types.SimpleNamespace(control=developer_card))
        inspired_card.on_hover(types.SimpleNamespace(control=inspired_card, data="true"))
        link.on_hover(types.SimpleNamespace(control=link, data="true"))
        view.apply_locale()
        page.drain(0.20)
        assert getattr(view, "_updated", False) is True
        assert developer_card.scale == 1.0
        assert developer_avatar.scale == 1.0
        assert developer_label.color == about_module.COLOR_ON_BACKGROUND
        assert inspired_card.scale == 1.0
        assert link.content.color == about_module.COLOR_ON_BACKGROUND
    finally:
        page.loop.close()


def _walk_controls(control) -> list:
    found = [control]
    content = getattr(control, "content", None)
    if content is not None:
        found.extend(_walk_controls(content))
    for child in getattr(control, "controls", None) or []:
        found.extend(_walk_controls(child))
    return found


def _special_thanks_grid_rows(view: AboutView) -> list:
    return [
        control
        for control in _walk_controls(view.content.controls[2])
        if isinstance(control, ft.Row) and control.spacing == 24
    ]


def _special_thanks_people(view: AboutView) -> list:
    cells = [cell.content for row in _special_thanks_grid_rows(view) for cell in row.controls]
    return [cell for cell in cells if isinstance(cell.content, ft.Row)]


def test_about_view_special_thanks_lays_out_people_three_per_row_in_one_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from puripuly_heart.ui.components.shared_card_wrapper import SharedCardWrapper

    monkeypatch.setattr(about_module, "_get_profile_image_path", lambda: "")
    monkeypatch.setattr(about_module, "_load_third_party_notices", lambda: "licenses")

    view = AboutView()

    section = view.content.controls[2]
    rows = _special_thanks_grid_rows(view)
    people = _special_thanks_people(view)

    assert isinstance(section, SharedCardWrapper)
    assert not any(
        isinstance(control, SharedCardWrapper) for control in _walk_controls(section)[1:]
    )
    assert len(people) == len(about_module.SPECIAL_THANKS_ENTRIES)
    assert all(len(row.controls) == about_module.SPECIAL_THANKS_COLUMNS for row in rows)
    assert all(cell.expand is True for row in rows for cell in row.controls)


def test_about_view_special_thanks_person_highlights_name_and_opens_url_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(about_module, "_get_profile_image_path", lambda: "")
    monkeypatch.setattr(about_module, "_load_third_party_notices", lambda: "licenses")
    monkeypatch.setattr(about_module.webbrowser, "open", lambda url: opened.append(url))
    monkeypatch.setattr(
        about_module,
        "SPECIAL_THANKS_ENTRIES",
        (
            about_module.SpecialThanksEntry(
                "thanks.linked", "linked.png", "https://example.test/a"
            ),
            about_module.SpecialThanksEntry("thanks.unlinked", "unlinked.png"),
        ),
    )
    monkeypatch.setattr(about_module, "t", lambda key, **_params: key)

    view = AboutView()
    linked, unlinked = _special_thanks_people(view)

    assert _collect_click_handlers(unlinked) == []
    for handler in _collect_click_handlers(linked):
        handler(None)
    assert opened == ["https://example.test/a"]

    for person in (linked, unlinked):
        name = person.data
        avatar = person.content.controls[0]
        person.update = lambda: None
        person.on_hover(types.SimpleNamespace(control=person, data="true"))
        assert name.color == about_module.COLOR_PRIMARY
        assert avatar.scale == 1.08
        person.on_hover(types.SimpleNamespace(control=person, data="false"))
        assert name.color == about_module.COLOR_ON_BACKGROUND
        assert avatar.scale == 1.0
        assert avatar.animate_scale == ft.Animation(200, ft.AnimationCurve.EASE_OUT_BACK)


def test_about_view_unmount_clears_special_thanks_hover_without_a_pointer_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(about_module, "_get_profile_image_path", lambda: "")
    monkeypatch.setattr(about_module, "_load_third_party_notices", lambda: "licenses")
    view = AboutView()
    person = _special_thanks_people(view)[0]
    avatar = person.content.controls[0]
    person.update = lambda: None
    person.on_hover(types.SimpleNamespace(control=person, data="true"))
    assert person.data.color == about_module.COLOR_PRIMARY
    assert avatar.scale == 1.08

    view.will_unmount()

    assert person.data.color == about_module.COLOR_ON_BACKGROUND
    assert avatar.scale == 1.0


def test_about_view_special_thanks_avatar_uses_bundled_image_or_initial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(about_module, "_get_profile_image_path", lambda: "")
    monkeypatch.setattr(about_module, "_load_third_party_notices", lambda: "licenses")
    monkeypatch.setattr(
        about_module,
        "SPECIAL_THANKS_ENTRIES",
        (
            about_module.SpecialThanksEntry("thanks.with_image", "with.png"),
            about_module.SpecialThanksEntry("thanks.without_image", "without.png"),
        ),
    )
    monkeypatch.setattr(
        about_module,
        "t",
        lambda key, **_params: {"thanks.without_image": "~ eri ~"}.get(key, key),
    )
    monkeypatch.setattr(
        about_module,
        "_get_special_thanks_image_path",
        lambda image_file: "C:/avatars/with.png" if image_file == "with.png" else "",
    )

    view = AboutView()
    with_image, without_image = _special_thanks_people(view)

    def avatar_of(person):
        return person.content.controls[0].content

    assert isinstance(avatar_of(with_image), ft.Image)
    assert avatar_of(with_image).src == "C:/avatars/with.png"
    assert isinstance(avatar_of(without_image), ft.Text)
    assert avatar_of(without_image).value == "E"


def test_about_view_special_thanks_bundled_entries_use_avatars_and_https_links(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(about_module, "_get_profile_image_path", lambda: "")
    monkeypatch.setattr(about_module, "_load_third_party_notices", lambda: "licenses")
    monkeypatch.setattr(about_module.webbrowser, "open", lambda url: opened.append(url))

    expected_bundled = {
        "SUI_32C": ("sui_32c.png", "https://x.com/SUI32C"),
        "Nagikokoro": ("nagikokoro.png", "https://www.nagikokoro.best/"),
        "motoka96": ("motoka96.png", None),
        "_Ykol魚": ("ykol.png", None),
        "kascr_": ("kascr.png", "https://github.com/kascr"),
        "Just Monika V": ("just_monika_v.png", None),
        "FLUVIA": (
            "fluvia.png",
            "https://vrchat.com/home/user/usr_250dc79b-edbe-4d1d-be71-c7f2cd207ea6",
        ),
        "Han โชเล่ย์": ("han_chole.png", None),
        "EA_PE": ("ea_pe.png", "https://discord.com/users/859837257917136918"),
        "Ephedrine": ("ephedrine.png", "https://x.com/NUN1EL"),
        "~ eri ~": ("eri.png", "https://x.com/39eri_vr"),
        "fzcfweasdferttgg-png": (
            "fzcfweasdferttgg_png.png",
            "https://github.com/fzcfweasdferttgg-png",
        ),
        "Welcius": (
            "welcius.png",
            "https://vrchat.com/home/user/usr_7d77c22e-bc62-472f-acf3-33a3ab71ec57",
        ),
        "nunu299": ("nunu299.png", "https://x.com/nunu2991"),
        "梅雨Shiro": (
            "tsuyu_shiro.png",
            "https://www.instagram.com/moena1213?fqnt=MWNnMnJzemRsZ3o2MQ%3D%3D",
        ),
        "xxxxxShiro": (
            "xxxxxshiro.png",
            "https://vrchat.com/home/user/usr_39788233-af01-47a4-92da-c5ee39b20e06",
        ),
        "KOZ39": ("koz39.png", "https://github.com/KOZ39"),
        "Cornerfish": ("cornerfish.png", "https://space.bilibili.com/15157346"),
    }

    view = AboutView()
    people_by_name = {person.data.value: person for person in _special_thanks_people(view)}

    for display_name, (image_file, expected_url) in expected_bundled.items():
        person = people_by_name[display_name]
        avatar = person.content.controls[0].content
        assert isinstance(avatar, ft.Image)
        assert Path(avatar.src) == SOURCE_ROOT / "data" / "pictures" / "special_thanks" / image_file
        assert Path(avatar.src).is_file()

        opened.clear()
        handlers = _collect_click_handlers(person)
        if expected_url is None:
            assert handlers == []
        else:
            assert expected_url.startswith("https://")
            assert len(handlers) == 1
            handlers[0](None)
            assert opened == [expected_url]


def test_special_thanks_bundled_avatars_are_pngs_within_size_limit() -> None:
    avatar_dir = SOURCE_ROOT / "data" / "pictures" / "special_thanks"
    bundled = sorted(path for path in avatar_dir.iterdir() if path.is_file())
    known_files = {entry.image_file for entry in about_module.SPECIAL_THANKS_ENTRIES}

    assert bundled
    for path in bundled:
        assert path.suffix == ".png"
        assert path.name in known_files
        header = path.read_bytes()[:24]
        assert header[:8] == b"\x89PNG\r\n\x1a\n"
        assert header[12:16] == b"IHDR"
        width, height = struct.unpack(">II", header[16:24])
        assert 0 < width <= 256
        assert 0 < height <= 256


def test_special_thanks_image_path_requires_a_bundled_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    avatar_dir = tmp_path / "data" / "pictures" / "special_thanks"
    avatar_dir.mkdir(parents=True)
    (avatar_dir / "present.png").write_bytes(b"png")
    layout = types.SimpleNamespace(package_resource=lambda *parts: tmp_path.joinpath(*parts))
    monkeypatch.setattr(about_module, "current_runtime_layout", lambda: layout)

    assert about_module._get_special_thanks_image_path("present.png") == str(
        avatar_dir / "present.png"
    )
    assert about_module._get_special_thanks_image_path("missing.png") == ""


def test_about_helper_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_layout():
        raise RuntimeError("missing")

    monkeypatch.setattr(about_module, "current_runtime_layout", broken_layout)

    assert about_module._load_third_party_notices() == "Could not load license information."
    assert about_module._get_profile_image_path() == ""
    assert about_module._get_special_thanks_image_path("anyone.png") == ""


def test_about_resources_resolve_real_files_outside_module_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resource_root = tmp_path / "relocated app 한글"
    data_root = resource_root / "puripuly_heart" / "data"
    for relative_path in ("THIRD_PARTY_NOTICES.txt", "pictures/salee_pic.png"):
        destination = data_root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE_ROOT / "data" / relative_path, destination)
    monkeypatch.setattr(
        about_module,
        "__file__",
        str(resource_root / "python.zip" / "puripuly_heart" / "ui" / "views" / "about.pyc"),
    )
    monkeypatch.setenv("PURIPULY_HEART_NATIVE_RESOURCE_ROOT", str(resource_root))

    assert about_module._load_third_party_notices() == (
        SOURCE_ROOT / "data" / "THIRD_PARTY_NOTICES.txt"
    ).read_text(encoding="utf-8")
    image_path = Path(about_module._get_profile_image_path())
    assert image_path == data_root / "pictures" / "salee_pic.png"
    assert (
        image_path.read_bytes()
        == (SOURCE_ROOT / "data" / "pictures" / "salee_pic.png").read_bytes()
    )
