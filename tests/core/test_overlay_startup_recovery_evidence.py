from __future__ import annotations

from puripuly_heart.core.overlay.child_diagnostics import project_child_failure
from puripuly_heart.core.overlay.process import OverlayProcessManager


def _manager(
    instance_id: str = "overlay-test", target: str | None = "desktop"
) -> OverlayProcessManager:
    manager = OverlayProcessManager()
    manager.overlay_instance_id = instance_id
    manager.selected_target = target
    return manager


def _reveal_lost_evidence(instance_id: str = "overlay-test") -> dict[str, object]:
    return {
        "failure_reason": "window_reveal_lost",
        "startup_phase": "bounds_confirmed",
        "target": "desktop",
        "desktop_target": True,
        "generation": 1,
        "canonical_bounds": [320.0, 720.0, 1344.0, 320.0],
        "overlay_instance_id": instance_id,
    }


def test_recovery_eligible_defaults_to_false() -> None:
    manager = _manager()
    assert manager.startup_failure_evidence is None
    assert manager.startup_recovery_eligible is False


def test_classic_reveal_loss_is_eligible() -> None:
    manager = _manager()
    assert manager._startup_recovery_eligible(_reveal_lost_evidence()) is True  # noqa: SLF001


def test_malformed_and_incomplete_evidence_rejected() -> None:
    manager = _manager()
    eligible = manager._startup_recovery_eligible  # noqa: SLF001
    assert eligible(None) is False
    assert eligible({}) is False
    assert eligible("window_reveal_lost") is False
    incomplete = _reveal_lost_evidence()
    del incomplete["overlay_instance_id"]
    assert eligible(incomplete) is False


def test_cross_instance_evidence_rejected() -> None:
    manager = _manager()
    assert (
        manager._startup_recovery_eligible(_reveal_lost_evidence("other")) is False
    )  # noqa: SLF001


def test_non_desktop_target_rejected() -> None:
    assert (
        _manager(target="steamvr")._startup_recovery_eligible(_reveal_lost_evidence()) is False
    )  # noqa: SLF001
    assert (
        _manager(target=None)._startup_recovery_eligible(_reveal_lost_evidence()) is False
    )  # noqa: SLF001


def test_terminal_reasons_rejected() -> None:
    manager = _manager()
    eligible = manager._startup_recovery_eligible  # noqa: SLF001
    for reason in (
        "missing_executable",
        "spawn_failed",
        "manifest_invalid",
        "bridge_auth_failed",
        "renderer_init_failed",
        "unknown",
        "window_configuration_failed",
    ):
        evidence = _reveal_lost_evidence()
        evidence["failure_reason"] = reason
        assert eligible(evidence) is False


def test_failure_evidence_extraction() -> None:
    manager = OverlayProcessManager()
    assert manager._extract_failure_evidence({"type": "startup_error"}) is None  # noqa: SLF001
    assert manager._extract_failure_evidence({"evidence": "nope"}) is None  # noqa: SLF001
    assert manager._extract_failure_evidence({"evidence": {"a": 1}}) is None  # noqa: SLF001
    evidence = manager._extract_failure_evidence(  # noqa: SLF001
        {
            "overlay_instance_id": "overlay-test",
            "failure_reason": "window_reveal_lost",
            "evidence": {"a": 1},
        }
    )
    assert evidence == {
        "a": 1,
        "failure_reason": "window_reveal_lost",
        "overlay_instance_id": "overlay-test",
    }
    assert (
        manager._extract_failure_evidence(  # noqa: SLF001
            {"overlay_instance_id": "", "evidence": {"a": 1}},
        )
        is None
    )
    assert (
        manager._extract_failure_evidence(  # noqa: SLF001
            {
                "overlay_instance_id": "overlay-test",
                "evidence": {"a": 1, "overlay_instance_id": "overlay-other"},
            },
        )
        is None
    )


def _client_reveal_lost_message(instance_id: str) -> dict[str, object]:
    return project_child_failure(
        {
            "type": "startup_error",
            "overlay_instance_id": instance_id,
            "failure_reason": "window_reveal_lost",
            "startup_phase": "bounds_confirmed",
            "evidence": {
                "startup_phase": "bounds_confirmed",
                "target": "desktop",
                "desktop_target": True,
                "generation": 1,
                "canonical_bounds": [0.0, 0.0, 1344.0, 336.0],
            },
        }
    )


def test_client_reveal_lost_message_is_eligible_for_the_restart() -> None:
    manager = _manager()
    stored = manager._extract_failure_evidence(  # noqa: SLF001
        _client_reveal_lost_message("overlay-test")
    )
    assert manager._startup_recovery_eligible(stored) is True  # noqa: SLF001


def test_reveal_lost_message_from_another_instance_is_rejected() -> None:
    manager = _manager()
    stored = manager._extract_failure_evidence(  # noqa: SLF001
        _client_reveal_lost_message("overlay-stale")
    )
    assert stored is not None
    assert manager._startup_recovery_eligible(stored) is False  # noqa: SLF001
