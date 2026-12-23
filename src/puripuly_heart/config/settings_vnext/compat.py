from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from puripuly_heart.config.settings_vnext import defaults, migration, serialization
from puripuly_heart.config.settings_vnext.schema import AppSettingsVNext
from puripuly_heart.core.diagnostics import emit_failure, safe_exception_fields
from puripuly_heart.core.messages import ErrorDiagnostics

logger = logging.getLogger(__name__)


class SettingsPersistenceStatus(str, Enum):
    SUCCESS = "success"
    READ_FAILED = "read_failed"
    PARSE_FAILED = "parse_failed"
    MIGRATION_FAILED = "migration_failed"
    BACKUP_FAILED = "backup_failed"
    SAVE_FAILED = "save_failed"


@dataclass(frozen=True, slots=True)
class SettingsPersistenceError:
    stage: SettingsPersistenceStatus
    message: str
    diagnostics: ErrorDiagnostics | None = None
    secondary_diagnostics: tuple[ErrorDiagnostics, ...] = ()
    secondary_omitted_count: int = 0

    def __post_init__(self) -> None:
        excess = max(0, len(self.secondary_diagnostics) - 4)
        if excess:
            object.__setattr__(self, "secondary_diagnostics", self.secondary_diagnostics[:4])
            object.__setattr__(
                self, "secondary_omitted_count", self.secondary_omitted_count + excess
            )
        if self.diagnostics is None:
            object.__setattr__(
                self,
                "diagnostics",
                ErrorDiagnostics(
                    component="settings_repository",
                    operation=(
                        "save" if self.stage == SettingsPersistenceStatus.SAVE_FAILED else "load"
                    ),
                    code=(
                        "settings_save_failed"
                        if self.stage == SettingsPersistenceStatus.SAVE_FAILED
                        else f"settings_{self.stage.value}"
                    ),
                    category="transaction",
                    visibility="basic",
                    content_policy="metadata_only",
                    status_code=None,
                    retry_after_ms=None,
                    fields={
                        "phase": (
                            "settings_save"
                            if self.stage == SettingsPersistenceStatus.SAVE_FAILED
                            else self.stage.value
                        ),
                    },
                ),
            )


@dataclass(frozen=True, slots=True)
class VNextSettingsLoadResult:
    status: SettingsPersistenceStatus
    settings: AppSettingsVNext | None = None
    migrated: bool = False
    backup_path: Path | None = None
    error: SettingsPersistenceError | None = None

    @property
    def ok(self) -> bool:
        return self.status == SettingsPersistenceStatus.SUCCESS


@dataclass(frozen=True, slots=True)
class VNextSettingsSaveResult:
    status: SettingsPersistenceStatus
    error: SettingsPersistenceError | None = None

    @property
    def ok(self) -> bool:
        return self.status == SettingsPersistenceStatus.SUCCESS


class BackupCreationError(OSError):
    pass


class _SettingsWriteFailure(Exception):
    def __init__(self, error: SettingsPersistenceError) -> None:
        self.error = error
        super().__init__("Settings disk operation failed")


def load_vnext_settings(
    path: Path,
    *,
    now: datetime | None = None,
    max_backup_attempts: int = 100,
) -> VNextSettingsLoadResult:
    try:
        original_bytes = path.read_bytes()
    except OSError as exc:
        return _failed_load(_error(SettingsPersistenceStatus.READ_FAILED, exc))
    try:
        source_text = original_bytes.decode("utf-8")
        raw = json.loads(source_text)
    except ValueError as exc:
        return _failed_load(_error(SettingsPersistenceStatus.PARSE_FAILED, exc))
    if not isinstance(raw, dict):
        return _failed_load(
            SettingsPersistenceError(
                SettingsPersistenceStatus.PARSE_FAILED,
                "settings file must contain a JSON object",
            )
        )

    source_shape = "canonical" if migration.is_vnext_settings_dict(raw) else "pre_vnext"
    if source_shape == "canonical":
        try:
            raw = json.loads(
                source_text,
                parse_constant=_reject_nonstandard_json_constant,
            )
        except (json.JSONDecodeError, ValueError) as exc:
            return _failed_load(_error(SettingsPersistenceStatus.PARSE_FAILED, exc))

    try:
        settings = (
            migration.from_dict(raw)
            if source_shape == "canonical"
            else defaults.new_settings_for_reset()
        )
    except Exception as exc:
        return _failed_load(_error(SettingsPersistenceStatus.MIGRATION_FAILED, exc))

    if not _requires_canonical_save(raw, settings):
        return VNextSettingsLoadResult(
            status=SettingsPersistenceStatus.SUCCESS,
            settings=settings,
            migrated=False,
        )

    previous_schema_version = previous_schema_version_label(raw)
    try:
        prompt_backup_text = migration.system_prompt_backup_text(raw)
        if prompt_backup_text is not None:
            create_system_prompt_backup(
                path.parent,
                prompt_backup_text,
                previous_schema_version=previous_schema_version,
                now=now,
                max_attempts=max_backup_attempts,
            )
        backup_path = create_pre_migration_backup(
            path,
            original_bytes,
            previous_schema_version=previous_schema_version,
            now=now,
            max_attempts=max_backup_attempts,
        )
    except Exception as exc:
        return _failed_load(_error(SettingsPersistenceStatus.BACKUP_FAILED, exc))

    save_result = save_vnext_settings(path, settings)
    if not save_result.ok:
        restore_error = _restore_original_bytes(path, original_bytes)
        error = save_result.error or SettingsPersistenceError(
            SettingsPersistenceStatus.SAVE_FAILED,
            "save_failed:unknown",
        )
        if restore_error is not None:
            error = _combined_restore_error(error, restore_error)
        return _failed_load(error, backup_path=backup_path)

    try:
        _validate_persisted_settings(path, settings)
    except Exception as exc:
        error = safe_persistence_error(
            SettingsPersistenceStatus.SAVE_FAILED, exc, phase="settings_validate"
        )
        restore_error = _restore_original_bytes(path, original_bytes)
        if restore_error is not None:
            error = _combined_restore_error(error, restore_error)
        return _failed_load(error, backup_path=backup_path)

    return VNextSettingsLoadResult(
        status=SettingsPersistenceStatus.SUCCESS,
        settings=settings,
        migrated=True,
        backup_path=backup_path,
    )


def save_vnext_settings(path: Path, settings: AppSettingsVNext) -> VNextSettingsSaveResult:
    try:
        _save_vnext_settings_or_raise(path, settings)
    except Exception as exc:
        return VNextSettingsSaveResult(
            status=SettingsPersistenceStatus.SAVE_FAILED,
            error=_error(SettingsPersistenceStatus.SAVE_FAILED, exc),
        )
    return VNextSettingsSaveResult(status=SettingsPersistenceStatus.SUCCESS)


def _save_vnext_settings_or_raise(path: Path, settings: AppSettingsVNext) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = serialization.to_json_text(settings)
    _validate_canonical_text(content, settings)
    _atomic_write_text(path, content, encoding="utf-8")


def _requires_canonical_save(raw: dict[str, Any], settings: AppSettingsVNext) -> bool:
    canonical = json.loads(serialization.to_json_text(settings))
    normalized_raw = serialization.normalize_persisted_dict(raw)
    return normalized_raw != canonical


def create_system_prompt_backup(
    directory: Path,
    prompt_text: str,
    *,
    previous_schema_version: str,
    now: datetime | None = None,
    max_attempts: int = 100,
) -> Path:
    if max_attempts < 1:
        raise BackupCreationError("max backup attempts must be at least 1")
    timestamp = backup_timestamp(now)
    encoded = prompt_text.encode("utf-8")
    for collision_index in range(max_attempts):
        candidate = system_prompt_backup_candidate_path(
            directory,
            previous_schema_version=previous_schema_version,
            timestamp=timestamp,
            collision_index=collision_index,
        )
        try:
            with candidate.open("xb") as handle:
                try:
                    handle.write(encoded)
                except Exception as exc:
                    error = safe_persistence_error(SettingsPersistenceStatus.BACKUP_FAILED, exc)
                    try:
                        candidate.unlink(missing_ok=True)
                    except Exception as cleanup_exc:
                        secondary = safe_persistence_error(
                            SettingsPersistenceStatus.BACKUP_FAILED, cleanup_exc
                        ).diagnostics
                        error = replace(
                            error,
                            secondary_diagnostics=(
                                replace(secondary, cause_id=error.diagnostics.diagnostic_id),
                            ),
                        )
                    raise _SettingsWriteFailure(error) from exc
            return candidate
        except FileExistsError:
            continue
    raise BackupCreationError(
        f"could not create exclusive system prompt backup after {max_attempts} attempts"
    )


def system_prompt_backup_candidate_path(
    directory: Path,
    *,
    previous_schema_version: str,
    timestamp: str,
    collision_index: int,
) -> Path:
    suffix = "" if collision_index == 0 else f".{collision_index}"
    return directory / (f"system_prompt.pre-v{previous_schema_version}.{timestamp}{suffix}.txt")


def create_pre_migration_backup(
    path: Path,
    original_bytes: bytes,
    *,
    previous_schema_version: str,
    now: datetime | None = None,
    max_attempts: int = 100,
) -> Path:
    if max_attempts < 1:
        raise BackupCreationError("max backup attempts must be at least 1")
    timestamp = backup_timestamp(now)
    for collision_index in range(max_attempts):
        candidate = backup_candidate_path(
            path,
            previous_schema_version=previous_schema_version,
            timestamp=timestamp,
            collision_index=collision_index,
        )
        try:
            with candidate.open("xb") as handle:
                try:
                    handle.write(original_bytes)
                except Exception as exc:
                    error = safe_persistence_error(SettingsPersistenceStatus.BACKUP_FAILED, exc)
                    try:
                        candidate.unlink(missing_ok=True)
                    except Exception as cleanup_exc:
                        secondary = safe_persistence_error(
                            SettingsPersistenceStatus.BACKUP_FAILED, cleanup_exc
                        ).diagnostics
                        error = replace(
                            error,
                            secondary_diagnostics=(
                                replace(secondary, cause_id=error.diagnostics.diagnostic_id),
                            ),
                        )
                    raise _SettingsWriteFailure(error) from exc
            return candidate
        except FileExistsError:
            continue
    raise BackupCreationError(
        f"could not create exclusive pre-migration backup after {max_attempts} attempts"
    )


def backup_candidate_path(
    path: Path,
    *,
    previous_schema_version: str,
    timestamp: str,
    collision_index: int,
) -> Path:
    suffix = "" if collision_index == 0 else f".{collision_index}"
    return path.with_name(f"{path.name}.pre-v{previous_schema_version}.{timestamp}{suffix}.bak")


def backup_timestamp(now: datetime | None = None) -> str:
    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)
    return now.strftime("%Y%m%dT%H%M%SZ")


def previous_schema_version_label(raw: dict[str, Any]) -> str:
    value = raw.get("settings_version", "unknown")
    if isinstance(value, bool):
        return "unknown"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str) and value.strip().isdigit():
        return str(int(value.strip()))
    return "unknown"


def _atomic_write_text(path: Path, content: str, *, encoding: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(temporary_name)
    phase = "settings_write"
    try:
        with os.fdopen(descriptor, "w", encoding=encoding) as handle:
            handle.write(content)
        phase = "settings_validate"
        _validate_canonical_text(tmp_path.read_text(encoding=encoding), None)
        phase = "settings_replace"
        tmp_path.replace(path)
    except Exception as exc:
        error = safe_persistence_error(SettingsPersistenceStatus.SAVE_FAILED, exc, phase=phase)
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception as cleanup_exc:
            secondary = safe_persistence_error(
                SettingsPersistenceStatus.SAVE_FAILED, cleanup_exc, phase="temporary_cleanup"
            ).diagnostics
            error = replace(
                error,
                secondary_diagnostics=(
                    replace(
                        secondary,
                        cause_id=error.diagnostics.diagnostic_id,
                    ),
                ),
            )
        raise _SettingsWriteFailure(error) from exc


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".restore.tmp",
    )
    tmp_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
        if tmp_path.read_bytes() != content:
            raise OSError("restored settings bytes failed validation")
        tmp_path.replace(path)
    except Exception as exc:
        error = safe_persistence_error(
            SettingsPersistenceStatus.SAVE_FAILED, exc, phase="settings_restore"
        )
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception as cleanup_exc:
            secondary = safe_persistence_error(
                SettingsPersistenceStatus.SAVE_FAILED, cleanup_exc, phase="temporary_cleanup"
            ).diagnostics
            error = replace(
                error,
                secondary_diagnostics=(
                    replace(
                        secondary,
                        cause_id=error.diagnostics.diagnostic_id,
                    ),
                ),
            )
        raise _SettingsWriteFailure(error) from exc


def _restore_original_bytes(path: Path, original_bytes: bytes) -> Exception | None:
    try:
        _atomic_write_bytes(path, original_bytes)
    except Exception as exc:
        return exc
    return None


def _combined_restore_error(
    save_error: SettingsPersistenceError | None,
    restore_error: Exception,
) -> SettingsPersistenceError:
    primary = save_error or SettingsPersistenceError(
        SettingsPersistenceStatus.SAVE_FAILED, "save_failed:unknown"
    )
    restored = _error(SettingsPersistenceStatus.SAVE_FAILED, restore_error)
    secondary = tuple(
        replace(cause, cause_id=primary.diagnostics.diagnostic_id if primary.diagnostics else None)
        for cause in (restored.diagnostics, *restored.secondary_diagnostics)
        if cause is not None
    )
    return replace(
        primary,
        secondary_diagnostics=(*primary.secondary_diagnostics, *secondary),
        secondary_omitted_count=primary.secondary_omitted_count + restored.secondary_omitted_count,
    )


def _validate_canonical_text(content: str, expected: AppSettingsVNext | None) -> None:
    raw = json.loads(content, parse_constant=_reject_nonstandard_json_constant)
    if not isinstance(raw, dict) or not migration.is_vnext_settings_dict(raw):
        raise ValueError("persisted canonical settings must contain intent and state")
    restored = migration.from_dict(raw)
    if expected is not None and serialization.to_dict(restored) != serialization.to_dict(expected):
        raise ValueError("persisted canonical settings failed semantic validation")


def _validate_persisted_settings(path: Path, expected: AppSettingsVNext) -> None:
    _validate_canonical_text(path.read_text(encoding="utf-8"), expected)


def _reject_nonstandard_json_constant(value: str) -> object:
    raise ValueError(f"non-standard JSON constant: {value}")


def _failed_load(
    error: SettingsPersistenceError, *, backup_path: Path | None = None
) -> VNextSettingsLoadResult:
    result = VNextSettingsLoadResult(status=error.stage, backup_path=backup_path, error=error)
    if error.diagnostics is not None:
        emit_failure(logger, error.diagnostics, severity="warning")
    for secondary in error.secondary_diagnostics:
        emit_failure(logger, secondary, severity="warning", disposition="degraded")
    return result


def safe_persistence_error(
    status: SettingsPersistenceStatus,
    exc: Exception,
    *,
    phase: str | None = None,
) -> SettingsPersistenceError:
    if isinstance(exc, _SettingsWriteFailure):
        return exc.error
    fields = safe_exception_fields(exc)
    return SettingsPersistenceError(
        status,
        f"{status.value}:{fields['exception_class']}",
        diagnostics=ErrorDiagnostics(
            component="settings_repository",
            operation="save" if status == SettingsPersistenceStatus.SAVE_FAILED else "load",
            code=(
                "settings_save_failed"
                if status == SettingsPersistenceStatus.SAVE_FAILED
                else f"settings_{status.value}"
            ),
            category="transaction",
            visibility="basic",
            content_policy="metadata_only",
            status_code=None,
            retry_after_ms=None,
            fields={
                "phase": (
                    phase or "settings_save"
                    if status == SettingsPersistenceStatus.SAVE_FAILED
                    else status.value
                ),
                **fields,
            },
        ),
    )


def _error(status: SettingsPersistenceStatus, exc: Exception) -> SettingsPersistenceError:
    return safe_persistence_error(status, exc)


__all__ = [
    "SettingsPersistenceError",
    "SettingsPersistenceStatus",
    "VNextSettingsLoadResult",
    "VNextSettingsSaveResult",
    "backup_candidate_path",
    "backup_timestamp",
    "create_pre_migration_backup",
    "load_vnext_settings",
    "previous_schema_version_label",
    "save_vnext_settings",
]
