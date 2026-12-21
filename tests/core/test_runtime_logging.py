from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import queue
import re
import threading
import time
from collections.abc import Awaitable
from concurrent.futures import ThreadPoolExecutor
from logging.handlers import QueueHandler, RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from puripuly_heart.app.services.application_runtime_logging import ApplicationRuntimeLoggingOwner
from puripuly_heart.app.services.local_asr.local_asr_diagnostics import LocalASRDiagnosticsOwner
from puripuly_heart.app.wiring.wiring_capture_runtime import CaptureDiagnosticsAdapter
from puripuly_heart.core import runtime_logging as runtime_logging_module
from puripuly_heart.core.local_asr.local_asr_provider_runtime import ProviderRuntimeDiagnostic
from puripuly_heart.core.messages import (
    CONTENT_POLICY_METADATA_ONLY,
    CONTENT_POLICY_RAW_USER_TEXT_ALLOWED,
    DIAGNOSTIC_CATEGORY_NETWORK,
    DIAGNOSTIC_CATEGORY_UNKNOWN,
    DIAGNOSTIC_VISIBILITY_BASIC,
    DIAGNOSTIC_VISIBILITY_DIAGNOSTIC_ONLY,
    SEVERITY_ERROR,
    SEVERITY_INFO,
    ErrorDiagnostics,
)
from puripuly_heart.core.observability import (
    ConversationRecord,
    DiagnosticEvent,
    PersistedDiagnosticRecord,
    ProviderObservationEvent,
    RuntimeLogEvent,
)
from puripuly_heart.core.runtime.logging import (
    LIVE_AUDIENCE_BASIC,
    LIVE_AUDIENCE_RECORD_ATTRIBUTE,
    RuntimeLoggingService,
)
from puripuly_heart.core.runtime_logging import (
    RuntimeLoggingSinks,
    SessionRuntimeLoggingService,
    configure_main_logging,
)
from puripuly_heart.core.self_capture import (
    SelfCaptureDiagnostic,
    SelfCaptureDiagnosticEvent,
    SelfCaptureFailureReason,
    SelfCaptureSessionState,
)


class _ObservabilityRunner:
    def __init__(self) -> None:
        self.awaitables: list[Awaitable[None]] = []

    def __call__(self, awaitable: Awaitable[None]) -> None:
        self.awaitables.append(awaitable)

    async def drain(self) -> None:
        while self.awaitables:
            await self.awaitables.pop(0)


class _StructuredObservabilitySink:
    def __init__(self) -> None:
        self.runtime_events: list[RuntimeLogEvent] = []
        self.diagnostic_events: list[DiagnosticEvent] = []
        self.provider_events: list[ProviderObservationEvent] = []
        self.conversation_records: list[ConversationRecord] = []
        self.persisted_records: list[PersistedDiagnosticRecord] = []

    async def emit_runtime_log(self, event: RuntimeLogEvent) -> None:
        self.runtime_events.append(event)

    async def emit_diagnostic(self, event: DiagnosticEvent) -> None:
        self.diagnostic_events.append(event)

    async def emit_provider_observation(self, event: ProviderObservationEvent) -> None:
        self.provider_events.append(event)

    async def record_conversation(self, record: ConversationRecord) -> None:
        self.conversation_records.append(record)

    async def persist_diagnostic(self, record: PersistedDiagnosticRecord) -> None:
        self.persisted_records.append(record)


class _SynchronousFailingProviderObservationSink:
    def emit_provider_observation(self, _event: ProviderObservationEvent) -> Awaitable[None]:
        raise RuntimeError("synchronous provider-observation sink failure")


class _CloseRaisingAwaitable:
    def __init__(self) -> None:
        self.closed = False

    def __await__(self):
        if False:
            yield None
        return None

    def close(self) -> None:
        self.closed = True
        raise RuntimeError("awaitable close failure")


class _CloseRaisingProviderObservationSink:
    def __init__(self) -> None:
        self.awaitable = _CloseRaisingAwaitable()

    def emit_provider_observation(self, _event: ProviderObservationEvent) -> Awaitable[None]:
        return self.awaitable


class _RaisingObservabilityRunner:
    def __init__(self) -> None:
        self.awaitables: list[Awaitable[None]] = []

    def __call__(self, awaitable: Awaitable[None]) -> None:
        self.awaitables.append(awaitable)
        raise RuntimeError("observability runner failure")


class _BlockingForwardingHandler(logging.Handler):
    def __init__(
        self,
        target: logging.Handler,
        *,
        blocked_message: str,
    ) -> None:
        super().__init__()
        self._target = target
        self._blocked_message = blocked_message
        self.started = threading.Event()
        self.release = threading.Event()

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage() == self._blocked_message:
            self.started.set()
            assert self.release.wait(timeout=5.0)
        self._target.handle(record)


class _RaisingHandler(logging.Handler):
    def emit(self, _record: logging.LogRecord) -> None:
        raise RuntimeError("synthetic handler failure")


class _BlockingStream:
    def __init__(self, target) -> None:
        self._target = target
        self.started = threading.Event()
        self.release = threading.Event()
        self.write_finished = threading.Event()

    def write(self, text: str) -> int:
        self.started.set()
        self.release.wait()
        written = self._target.write(text)
        self.write_finished.set()
        return written

    def __getattr__(self, name: str):
        return getattr(self._target, name)


def _wait_for_log_text(log_file, text: str) -> None:
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if log_file.exists() and text in log_file.read_text(encoding="utf-8"):
            return
        time.sleep(0.01)
    assert text in log_file.read_text(encoding="utf-8")


def _wait_until(condition) -> None:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.01)
    assert condition()


def _make_runtime_logging_capture() -> tuple[SessionRuntimeLoggingService, io.StringIO]:
    stream = io.StringIO()
    stream_handler = logging.StreamHandler(stream)

    root_logger = logging.getLogger(f"test.runtime_logging.root.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False

    session_logger = logging.getLogger(f"test.runtime_logging.session.{uuid4()}")
    session_logger.handlers.clear()
    session_logger.propagate = False

    runtime_logging = SessionRuntimeLoggingService(
        root_logger=root_logger,
        session_logger=session_logger,
        sinks=RuntimeLoggingSinks(
            stream_handler=stream_handler,
            file_handler=logging.NullHandler(),
            log_file=Path("runtime.log"),
        ),
    )
    return runtime_logging, stream


@pytest.mark.parametrize("reuse", [False, True])
def test_persisted_records_identify_date_and_process_without_changing_live_output(
    tmp_path, reuse: bool
) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.correlation.{uuid4()}")
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    reused_sinks = None
    stream = io.StringIO()
    sinks.stream_handler.setStream(stream)
    if reuse:
        reused_sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    record = root_logger.makeRecord(
        root_logger.name,
        logging.INFO,
        __file__,
        1,
        "[Lifecycle] boundary",
        (),
        None,
        extra={LIVE_AUDIENCE_RECORD_ATTRIBUTE: LIVE_AUDIENCE_BASIC},
    )
    record.created = time.mktime((2026, 9, 29, 12, 34, 56, 0, 0, -1))
    record.msecs = 123.0
    try:
        root_logger.handle(record)
        root_logger.warning("[Lifecycle] boundary phase=readiness")
    finally:
        if reused_sinks is not None:
            reused_sinks.close()
        sinks.close()
    persisted = sinks.log_file.read_text(encoding="utf-8")
    assert "2026-09-29 12:34:56.123" in persisted
    assert f"pid={os.getpid()}" in persisted
    assert "12:34:56.123" in stream.getvalue()
    assert "2026-09-29" not in stream.getvalue()
    assert "pid=" not in stream.getvalue()


def test_configure_main_logging_routes_file_writes_through_queue(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.queue.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False

    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)

    try:
        assert isinstance(sinks.file_queue_handler, QueueHandler)
        assert isinstance(sinks.file_handler, RotatingFileHandler)
        assert sinks.file_queue_handler in root_logger.handlers
        assert sinks.file_handler not in root_logger.handlers

        root_logger.info("[Lifecycle] boundary phase=enqueue")
        root_logger.warning("[Lifecycle] boundary phase=readiness")
        _wait_for_log_text(sinks.log_file, "phase=enqueue")
    finally:
        sinks.close()


def test_configured_main_logging_redacts_direct_logger_records_before_live_and_file(
    tmp_path,
) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.direct_redaction.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    stream = io.StringIO()
    root_logger.addHandler(logging.StreamHandler(stream))
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    unsafe = "provider_response_body={'token':'direct-log-secret'}"

    try:
        root_logger.error(unsafe)
        _wait_for_log_text(sinks.log_file, "untrusted_record_redacted")

        combined = stream.getvalue() + sinks.log_file.read_text(encoding="utf-8")
        assert "direct-log-secret" not in combined
        assert "provider_response_body" not in combined
        assert "untrusted_record_redacted" in combined
    finally:
        sinks.close()


def test_configured_main_logging_drops_exception_and_stack_details_before_live_and_file(
    tmp_path,
) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.exception_redaction.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    stream = io.StringIO()
    root_logger.addHandler(logging.StreamHandler(stream))
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    owner = SessionRuntimeLoggingService(root_logger=root_logger, sinks=sinks)

    try:
        root_logger.info("ordinary safe exception-neighbor message")
        try:
            raise RuntimeError(
                "provider_response_body={'token':'exception-provider-secret'} "
                "authorization=Bearer exception-token-secret"
            )
        except RuntimeError:
            root_logger.exception("provider call failed safely")
        root_logger.error("stack-only failure breadcrumb", stack_info=True)
    finally:
        owner.close_terminal_owner()

    health = owner.diagnostic_health()["file"]
    assert health["enqueued_records"] == 3
    assert health["written_records"] == 3
    assert health["queue_pending"] == 0
    assert health["dropped_records"] == 0
    assert health["delivery_failures"] == 0
    assert health["oversized_rejected"] == 0
    assert health["cleanup_failures"] == 0
    assert health["shutdown_complete"] is True
    live = stream.getvalue()
    persisted = sinks.log_file.read_text(encoding="utf-8")
    combined = live + persisted
    assert live == ""
    assert len(persisted.splitlines()) == 3
    assert "ordinary safe exception-neighbor message" not in persisted
    assert "provider call failed safely" not in persisted
    assert "stack-only failure breadcrumb" not in persisted
    assert "exception-provider-secret" not in combined
    assert "exception-token-secret" not in combined
    assert "provider_response_body" not in combined
    assert "Traceback" not in combined
    assert "Stack (most recent call last)" not in combined
    assert 'File "' not in combined
    assert "RuntimeError" not in combined
    assert str(Path(__file__).resolve()) not in combined


def test_terminal_close_settles_untrusted_records_before_privacy_snapshot(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.privacy_settlement.{uuid4()}")
    root_logger.propagate = False
    stream = io.StringIO()
    root_logger.addHandler(logging.StreamHandler(stream))
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    owner = SessionRuntimeLoggingService(root_logger=root_logger, sinks=sinks)
    sinks.file_handler.stream = sinks.file_handler._open()
    blocked_stream = _BlockingStream(sinks.file_handler.stream)
    sinks.file_handler.stream = blocked_stream
    visible_message = "[Lifecycle] boundary phase=readiness"
    private_messages = (
        "synthetic-private-ordinary-text",
        "synthetic-private-provider-failure",
        "synthetic-private-stack-failure",
    )

    def close_and_capture() -> str:
        sinks.close()
        assert blocked_stream.write_finished.is_set()
        return sinks.log_file.read_text(encoding="utf-8")

    try:
        owner.emit_basic(visible_message)
        root_logger.info(private_messages[0])
        try:
            raise RuntimeError(
                "provider_response_body={'token':'synthetic-private-provider-secret'} "
                "authorization=Bearer synthetic-private-token-secret "
                "C:/synthetic-private-user/provider.py"
            )
        except RuntimeError:
            root_logger.exception(private_messages[1])
        root_logger.error(private_messages[2], stack_info=True)
        assert blocked_stream.started.wait(timeout=1.0)
        pending_health = owner.diagnostic_health()["file"]
        assert pending_health["enqueued_records"] == 4
        assert pending_health["written_records"] == 0
        assert pending_health["queue_pending"] == 4

        with ThreadPoolExecutor(max_workers=1) as executor:
            snapshot = executor.submit(close_and_capture)
            try:
                _wait_until(lambda: owner.diagnostic_health()["file"]["availability"] == "closing")
                assert not snapshot.done()
                assert not blocked_stream.write_finished.is_set()
            finally:
                blocked_stream.release.set()
            persisted = snapshot.result(timeout=2.0)

        health = owner.diagnostic_health()["file"]
        assert health["enqueued_records"] == 4
        assert health["written_records"] == 4
        assert health["queue_pending"] == 0
        assert health["dropped_records"] == 0
        assert health["delivery_failures"] == 0
        assert health["oversized_rejected"] == 0
        assert health["cleanup_failures"] == 0
        assert health["shutdown_complete"] is True
        live = stream.getvalue()
        assert len(live.splitlines()) == 1
        assert visible_message in live
        assert len(persisted.splitlines()) == 4
        assert visible_message in persisted
        combined = live + persisted
        for private_text in (
            *private_messages,
            "synthetic-private-provider-secret",
            "synthetic-private-token-secret",
            "C:/synthetic-private-user",
            "provider_response_body",
            "Traceback",
            "Stack (most recent call last)",
            'File "',
            "RuntimeError",
        ):
            assert private_text not in combined
    finally:
        blocked_stream.release.set()
        owner.close()
        sinks.close(force=True)


def test_session_runtime_logging_redacts_direct_records_with_injected_sinks(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.injected.root.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    session_logger = logging.getLogger(f"test.runtime_logging.injected.session.{uuid4()}")
    session_logger.handlers.clear()
    session_logger.propagate = False
    stream = io.StringIO()
    stream_handler = logging.StreamHandler(stream)
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    log_file = tmp_path / "injected-direct.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    runtime_logging = SessionRuntimeLoggingService(
        root_logger=root_logger,
        session_logger=session_logger,
        sinks=RuntimeLoggingSinks(
            stream_handler=stream_handler,
            file_handler=file_handler,
            log_file=log_file,
        ),
    )

    try:
        root_logger.info("ordinary safe injected direct record")
        root_logger.error("provider_response_body={'token':'injected-root-secret'}")
        try:
            raise RuntimeError("raw_exception=token=injected-exception-secret")
        except RuntimeError:
            session_logger.exception("session exception breadcrumb")
        session_logger.error("session stack breadcrumb", stack_info=True)
        file_handler.flush()

        live = stream.getvalue()
        persisted = log_file.read_text(encoding="utf-8")
        combined = live + persisted
        assert live == ""
        assert persisted.count("untrusted_record_redacted") == 4
        assert "ordinary safe injected direct record" not in persisted
        assert "session exception breadcrumb" not in persisted
        assert "session stack breadcrumb" not in persisted
        assert "injected-root-secret" not in combined
        assert "injected-exception-secret" not in combined
        assert "provider_response_body" not in combined
        assert "raw_exception" not in combined
        assert "Traceback" not in combined
        assert "Stack (most recent call last)" not in combined
        assert 'File "' not in combined
        assert "RuntimeError" not in combined
    finally:
        runtime_logging.close()
        file_handler.close()


def test_configure_main_logging_uses_bounded_rotation_policy(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.rotation_policy.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False

    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)

    try:
        assert isinstance(sinks.file_handler, RotatingFileHandler)
        assert sinks.file_handler.maxBytes == 20 * 1024 * 1024
        assert sinks.file_handler.backupCount == 1
    finally:
        sinks.close()


def test_configure_main_logging_names_single_backup_with_log_extension(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.rotation_name.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False

    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)

    try:
        default_backup_name = str(sinks.log_file) + ".1"
        assert sinks.file_handler.rotation_filename(default_backup_name) == str(
            tmp_path / "puripuly_heart.backup.log"
        )

        sinks.file_handler.stream = sinks.file_handler._open()
        sinks.file_handler.stream.write("old log line\n")
        sinks.file_handler.flush()
        sinks.file_handler.doRollover()

        assert (tmp_path / "puripuly_heart.backup.log").exists()
        assert not (tmp_path / "puripuly_heart.log.1").exists()
    finally:
        sinks.close()


def test_support_log_snapshot_flushes_exact_current_bytes_without_backup(tmp_path) -> None:
    root = logging.getLogger(f"test.runtime_logging.snapshot.{uuid4()}")
    root.propagate = False
    sinks = configure_main_logging(root_logger=root, log_dir=tmp_path)
    try:
        (tmp_path / "puripuly_heart.backup.log").write_bytes(b"backup-only\n")
        sinks.file_handler.stream = sinks.file_handler._open()
        sinks.file_handler.stream.write("current 한글\n")
        snapshot = sinks.support_log_snapshot()
        assert snapshot == sinks.log_file.read_bytes()
        assert snapshot.decode("utf-8").splitlines() == ["current 한글"]
        assert b"backup-only" not in snapshot
    finally:
        sinks.close()


@pytest.mark.parametrize("failure", [FileNotFoundError, PermissionError])
def test_support_log_snapshot_propagates_current_file_failure(
    tmp_path, monkeypatch, failure
) -> None:
    root = logging.getLogger(f"test.runtime_logging.snapshot.failure.{uuid4()}")
    root.propagate = False
    sinks = configure_main_logging(root_logger=root, log_dir=tmp_path)
    try:
        (tmp_path / "puripuly_heart.backup.log").write_bytes(b"not-a-fallback\n")
        if failure is PermissionError:

            def unreadable(_path):
                raise PermissionError("synthetic unreadable current log")

            monkeypatch.setattr(Path, "read_bytes", unreadable)
        with pytest.raises(failure):
            sinks.support_log_snapshot()
        assert sinks.file_handler.stream is None
        assert not sinks.log_file.exists()
    finally:
        sinks.close()


def test_support_log_snapshot_excludes_concurrent_batch_rotation(tmp_path, monkeypatch) -> None:
    root = logging.getLogger(f"test.runtime_logging.snapshot.rotation.{uuid4()}")
    root.propagate = False
    sinks = configure_main_logging(root_logger=root, log_dir=tmp_path)
    handler = sinks.file_handler
    handler.filters.clear()
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler.maxBytes = 12
    handler.emit_batch([root.makeRecord(root.name, logging.INFO, "", 0, "old-current", (), None)])
    reading = threading.Event()
    release = threading.Event()
    writing = threading.Event()
    read_bytes = Path.read_bytes

    def blocked_read(path):
        if path == sinks.log_file:
            reading.set()
            assert release.wait(5.0)
        return read_bytes(path)

    def rotate():
        writing.set()
        handler.emit_batch(
            [root.makeRecord(root.name, logging.INFO, "", 0, "new-current", (), None)]
        )

    monkeypatch.setattr(Path, "read_bytes", blocked_read)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            snapshot = pool.submit(sinks.support_log_snapshot)
            try:
                assert reading.wait(2.0)
                rotation = pool.submit(rotate)
                assert writing.wait(2.0)
                with pytest.raises(TimeoutError):
                    rotation.result(timeout=0.05)
            finally:
                release.set()
            assert snapshot.result(timeout=2.0) == f"old-current{os.linesep}".encode()
            rotation.result(timeout=2.0)
        assert sinks.support_log_snapshot() == f"new-current{os.linesep}".encode()
        assert read_bytes(tmp_path / "puripuly_heart.backup.log") == (
            f"old-current{os.linesep}".encode()
        )
    finally:
        release.set()
        sinks.close()


def test_support_log_snapshot_real_service_smoke_preserves_masked_conversation(tmp_path) -> None:
    root = logging.getLogger(f"test.runtime_logging.snapshot.smoke.{uuid4()}")
    root.propagate = False
    root.addHandler(logging.StreamHandler(io.StringIO()))
    sinks = configure_main_logging(root_logger=root, log_dir=tmp_path)
    session = SessionRuntimeLoggingService(
        root_logger=root,
        session_logger=logging.getLogger(f"test.runtime_logging.snapshot.session.{uuid4()}"),
        sinks=sinks,
    )
    service = RuntimeLoggingService(session_service=session)
    owner = ApplicationRuntimeLoggingOwner(
        presentation=SimpleNamespace(bind_conversation_history=lambda _service: None),
        service_factory=lambda: service,
        fallback_logger=root,
    )
    try:
        (tmp_path / "puripuly_heart.backup.log").write_bytes(b"backup-only-sentinel\n")
        for utterance, source, translation in (
            ("speech", "synthetic spoken sentence", None),
            ("translation", None, "synthetic translated sentence"),
            ("masked-speech", "api_key=synthetic-secret-speech", None),
            ("masked-translation", None, "token=synthetic-secret-translation"),
        ):
            service.record_conversation_observation(
                utterance_id=utterance,
                speaker_channel="self",
                transcript_text=source,
                translation_text=translation,
                source_language="en",
                target_language="ko",
            )
        _wait_for_log_text(sinks.log_file, "synthetic translated sentence")
        _wait_for_log_text(sinks.log_file, "Content redacted")
        snapshot = owner.support_log_snapshot()
        assert snapshot == sinks.log_file.read_bytes()
        assert b"synthetic spoken sentence" in snapshot
        assert b"synthetic translated sentence" in snapshot
        assert snapshot.count(b"Content redacted") == 2
        assert b"synthetic-secret" not in snapshot
        assert b"backup-only-sentinel" not in snapshot
        sinks.file_handler.maxBytes = len(snapshot)
        service.record_conversation_observation(
            utterance_id="post-rotation",
            speaker_channel="self",
            transcript_text="post-rotation spoken sentence",
            translation_text=None,
            source_language="en",
            target_language="ko",
        )
        _wait_for_log_text(sinks.log_file, "post-rotation spoken sentence")
        rotated_snapshot = owner.support_log_snapshot()
        assert rotated_snapshot == sinks.log_file.read_bytes()
        assert b"post-rotation spoken sentence" in rotated_snapshot
        assert b"synthetic spoken sentence" not in rotated_snapshot
        assert b"synthetic translated sentence" not in rotated_snapshot
        assert (tmp_path / "puripuly_heart.backup.log").read_bytes() == snapshot
        assert not service.is_closed
        assert sinks.file_queue_listener._thread.is_alive()
    finally:
        service.close()
        sinks.close()


def test_support_log_snapshot_does_not_wait_for_queued_records(tmp_path) -> None:
    root = logging.getLogger(f"test.runtime_logging.snapshot.queued.{uuid4()}")
    root.propagate = False
    root.addHandler(logging.StreamHandler(io.StringIO()))
    sinks = configure_main_logging(root_logger=root, log_dir=tmp_path)
    session = SessionRuntimeLoggingService(root_logger=root, sinks=sinks)
    blocking = _BlockingForwardingHandler(
        sinks.file_handler,
        blocked_message="queued-only-sentinel",
    )
    try:
        session.emit_basic("already-written-sentinel")
        _wait_for_log_text(sinks.log_file, "already-written-sentinel")
        sinks.file_queue_listener.handlers = (blocking,)
        session.emit_basic("queued-only-sentinel")
        assert blocking.started.wait(2.0)
        with ThreadPoolExecutor(max_workers=1) as pool:
            snapshot = pool.submit(session.support_log_snapshot).result(timeout=2.0)
        assert b"already-written-sentinel" in snapshot
        assert b"queued-only-sentinel" not in snapshot
        assert sinks.file_queue_listener._thread.is_alive()
        blocking.release.set()
        _wait_for_log_text(sinks.log_file, "queued-only-sentinel")
        assert b"queued-only-sentinel" in session.support_log_snapshot()
    finally:
        blocking.release.set()
        session.close()
        sinks.close()


def test_configure_main_logging_reuses_existing_queue_handler(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.queue.reuse.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False

    first = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    second = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)

    try:
        queue_handlers = [
            handler for handler in root_logger.handlers if isinstance(handler, QueueHandler)
        ]
        assert queue_handlers == [first.file_queue_handler]
        assert second.file_queue_handler is first.file_queue_handler
        assert second.file_handler is first.file_handler
    finally:
        first.close()
        second.close()


def test_configure_main_logging_keeps_shared_queue_alive_until_last_close(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.queue.refcount.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False

    first = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    second = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)

    try:
        assert second.file_queue_handler is first.file_queue_handler

        first.close()
        assert second.file_queue_handler in root_logger.handlers

        root_logger.info("[Lifecycle] boundary phase=send")
        root_logger.warning("[Lifecycle] boundary phase=readiness")
        _wait_for_log_text(second.log_file, "phase=send")

        second.close()
        assert second.file_queue_handler not in root_logger.handlers
    finally:
        first.close()
        second.close()


def test_force_close_shared_queue_releases_even_with_outstanding_refs(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.queue.force_close.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False

    first = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    second = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)

    try:
        assert second.file_queue_handler is first.file_queue_handler

        first.close(force=True)

        assert first.file_queue_handler not in root_logger.handlers
        second.close()
        assert second.file_queue_handler not in root_logger.handlers
    finally:
        first.close()
        second.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows requires log handles to close before rename")
def test_terminal_logging_owner_drains_and_releases_supplied_sinks(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.supplied.terminal.{uuid4()}")
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    session = SessionRuntimeLoggingService(root_logger=root_logger, sinks=sinks)
    owner = RuntimeLoggingService(session_service=session)
    try:
        owner.emit_persisted("[Lifecycle] boundary phase=cleanup")
        owner.close_after_producers_stop()
        released = tmp_path / "released.log"
        sinks.log_file.replace(released)
        assert "phase=cleanup" in released.read_text(encoding="utf-8")
    finally:
        owner.close_after_producers_stop()
        sinks.close(force=True)


def test_default_session_logging_services_share_queue_until_last_close(
    tmp_path, monkeypatch
) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.service.refcount.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    monkeypatch.setattr("puripuly_heart.core.runtime_logging.user_config_dir", lambda: tmp_path)

    first = SessionRuntimeLoggingService(root_logger=root_logger)
    second = SessionRuntimeLoggingService(root_logger=root_logger)

    try:
        assert second.log_file == first.log_file

        first.close()
        second.emit_basic("[Lifecycle] boundary phase=readiness")
        root_logger.warning("[Lifecycle] boundary phase=cleanup")
        _wait_for_log_text(second.log_file, "[Lifecycle] boundary phase=readiness")

        second.close()
        queue_handlers = [
            handler for handler in root_logger.handlers if isinstance(handler, QueueHandler)
        ]
        assert queue_handlers == []
    finally:
        first.close()
        second.close()


def test_configure_main_logging_removes_stale_queue_when_log_dir_changes(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.queue.stale.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    first = configure_main_logging(root_logger=root_logger, log_dir=first_dir)
    root_logger.info("[Lifecycle] boundary phase=begin")
    root_logger.warning("[Lifecycle] boundary phase=readiness")
    _wait_for_log_text(first.log_file, "phase=begin")

    second = configure_main_logging(root_logger=root_logger, log_dir=second_dir)

    try:
        assert first.file_queue_handler not in root_logger.handlers
        assert second.file_queue_handler in root_logger.handlers

        root_logger.info("[Lifecycle] boundary phase=seal")
        root_logger.warning("[Lifecycle] boundary phase=readiness")
        _wait_for_log_text(second.log_file, "phase=seal")
        assert "phase=seal" not in first.log_file.read_text(encoding="utf-8")
    finally:
        first.close()
        second.close()


def test_bounded_file_queue_drops_under_pressure_without_blocking_producers(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.queue.pressure.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    sinks.stream_handler.setLevel(logging.CRITICAL)
    assert sinks.file_queue_listener is not None
    assert sinks.file_queue_handler is not None
    blocking_handler = _BlockingForwardingHandler(
        sinks.file_handler,
        blocked_message="[Lifecycle] boundary phase=source_read",
    )
    sinks.file_queue_listener.handlers = (blocking_handler,)

    try:
        root_logger.info("[Lifecycle] boundary phase=source_read")
        assert blocking_handler.started.wait(timeout=2.0)
        started = time.monotonic()
        for index in range(3000):
            root_logger.info("[Lifecycle] boundary attempts=%s", index)
        elapsed = time.monotonic() - started

        assert elapsed < 1.0
        assert sinks.file_queue_handler.dropped_records > 0
    finally:
        blocking_handler.release.set()
        sinks.close()


def test_file_queue_reserves_capacity_and_evicts_info_before_error(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.queue.priority.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    assert sinks.file_queue_listener is not None
    assert sinks.file_queue_handler is not None
    blocking_handler = _BlockingForwardingHandler(
        sinks.file_handler,
        blocked_message="[Lifecycle] boundary phase=provider_warmup",
    )
    sinks.file_queue_listener.handlers = (blocking_handler,)

    try:
        root_logger.info("[Lifecycle] boundary phase=provider_warmup")
        assert blocking_handler.started.wait(timeout=2.0)
        for index in range(3000):
            root_logger.info("[Lifecycle] boundary attempts=%s", index)
        root_logger.error("[Provider] provider.network")

        assert sinks.file_queue is not None
        with sinks.file_queue.mutex:
            retained = [record.getMessage() for record in sinks.file_queue.queue]
        assert retained[-1] == "[Provider] provider.network"
        retained_indexes = [
            int(message.rpartition("=")[2])
            for message in retained[:-1]
            if message.startswith("[Lifecycle] boundary attempts=")
        ]
        assert retained_indexes == sorted(retained_indexes)
        assert sinks.file_queue_handler.dropped_records > 0
        blocking_handler.release.set()
        _wait_for_log_text(sinks.log_file, "provider.network")
    finally:
        blocking_handler.release.set()
        sinks.close()


def test_timed_out_close_leaves_listener_owned_cleanup_and_prevents_second_writer(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime_logging_module, "_FILE_CLOSE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(runtime_logging_module, "_TERMINAL_ENQUEUE_TIMEOUT_S", 0.05)
    root_logger = logging.getLogger(f"test.runtime_logging.queue.blocked_close.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    listener = sinks.file_queue_listener
    assert listener is not None
    sinks.file_handler.stream = sinks.file_handler._open()
    original_stream = sinks.file_handler.stream
    assert original_stream is not None
    blocked_stream = _BlockingStream(original_stream)
    sinks.file_handler.stream = blocked_stream

    for index in range(1100):
        root_logger.info("%s-%d", "あ" * 6000, index)
    assert blocked_stream.started.wait(timeout=1.0)

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="cleanup remains listener-owned"):
        sinks.close(force=True)
    assert time.monotonic() - started < 0.5
    assert sinks.file_queue_handler in root_logger.handlers

    with pytest.raises(TimeoutError, match="cleanup remains listener-owned"):
        configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    assert sinks.file_queue_handler in root_logger.handlers

    blocked_stream.release.set()
    _wait_until(lambda: listener.cleanup_complete)
    assert sinks.file_handler.stream is None

    sinks.close(force=True)
    assert sinks.file_queue_handler not in root_logger.handlers
    replacement = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    try:
        assert replacement.file_queue_handler is not sinks.file_queue_handler
    finally:
        replacement.close(force=True)


def test_terminal_file_record_survives_queue_pressure_and_later_reports_loss(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.queue.terminal.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    sinks.stream_handler.setLevel(logging.CRITICAL)
    assert sinks.file_queue_listener is not None
    assert sinks.file_queue_handler is not None
    blocking_handler = _BlockingForwardingHandler(
        sinks.file_handler,
        blocked_message="[Lifecycle] boundary phase=source_open",
    )
    sinks.file_queue_listener.handlers = (blocking_handler,)
    runtime_logging = SessionRuntimeLoggingService(
        root_logger=root_logger,
        sinks=sinks,
    )

    try:
        root_logger.info("[Lifecycle] boundary phase=source_open")
        assert blocking_handler.started.wait(timeout=2.0)
        assert sinks.file_queue is not None
        for _ in range(3000):
            root_logger.info("[Lifecycle] boundary phase=event_loop")

        runtime_logging.emit_persisted("[Lifecycle] boundary phase=abort")
        blocking_handler.release.set()
        _wait_for_log_text(sinks.log_file, "[Lifecycle] boundary phase=abort")
        runtime_logging.emit_persisted("[Lifecycle] boundary phase=seal")
        _wait_for_log_text(sinks.log_file, "[Lifecycle] boundary phase=seal")

        terminal_two = next(
            line
            for line in sinks.log_file.read_text(encoding="utf-8").splitlines()
            if "[Lifecycle] boundary phase=seal" in line
        )
        assert re.search(r"logging_delivery_dropped=[1-9]\d*", terminal_two)
        assert "logging_delivery_failures=0" in terminal_two
    finally:
        blocking_handler.release.set()
        runtime_logging.close()
        sinks.close()


def test_file_listener_survives_handler_exceptions(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.queue.failure.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    sinks.stream_handler.setLevel(logging.CRITICAL)
    assert sinks.file_queue_listener is not None
    sinks.file_queue_listener.handlers = (_RaisingHandler(),)

    try:
        root_logger.info("first failure")
        root_logger.info("second failure")
        _wait_until(lambda: sinks.file_queue_listener.delivery_failures == 2)
        assert sinks.file_queue_listener._thread is not None
        assert sinks.file_queue_listener._thread.is_alive()
    finally:
        sinks.close()


def test_failed_batched_write_is_accounted_and_close_reports_failure(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.write.failure.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    file_handler = sinks.file_handler
    original_write = file_handler._write_pending

    def fail_write(_pending: list[str]) -> None:
        raise OSError("injected stream failure")

    monkeypatch.setattr(file_handler, "_write_pending", fail_write)
    root_logger.warning("persisted sentinel")
    _wait_until(lambda: file_handler.delivery_failures == 1)
    monkeypatch.setattr(file_handler, "_write_pending", original_write)

    with pytest.raises(RuntimeError, match="Runtime logging file delivery failed"):
        sinks.close(force=True)

    persisted = sinks.log_file.read_text(encoding="utf-8")
    assert "persisted sentinel" not in persisted
    assert "delivery_failures=1" in persisted


def test_emit_persisted_delivers_through_file_queue(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.persisted.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    runtime_logging = SessionRuntimeLoggingService(root_logger=root_logger, sinks=sinks)

    try:
        runtime_logging.emit_persisted("[Lifecycle] boundary phase=cleanup")
        _wait_for_log_text(sinks.log_file, "phase=cleanup")
    finally:
        runtime_logging.close()
        sinks.close()


def test_emit_persisted_preserves_queued_record_order_before_direct_write(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.persisted.order.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    runtime_logging = SessionRuntimeLoggingService(root_logger=root_logger, sinks=sinks)
    blocking_handler = _BlockingForwardingHandler(
        sinks.file_handler,
        blocked_message="basic before persisted",
    )
    assert sinks.file_queue_listener is not None
    sinks.file_queue_listener.handlers = (blocking_handler,)

    try:
        runtime_logging.emit_basic("basic before persisted")
        assert blocking_handler.started.wait(timeout=2.0)

        runtime_logging.emit_persisted("[Lifecycle] boundary phase=enqueue")
        blocking_handler.release.set()

        _wait_for_log_text(sinks.log_file, "basic before persisted")
        _wait_for_log_text(sinks.log_file, "phase=enqueue")
        log_lines = sinks.log_file.read_text(encoding="utf-8").splitlines()
        basic_index = next(
            index for index, line in enumerate(log_lines) if "basic before persisted" in line
        )
        persisted_index = next(
            index for index, line in enumerate(log_lines) if "phase=enqueue" in line
        )
        assert basic_index < persisted_index
    finally:
        blocking_handler.release.set()
        runtime_logging.close()
        sinks.close()


def test_arbitrary_child_error_is_file_only_while_explicit_basic_is_live(tmp_path) -> None:
    stream = io.StringIO()
    root_logger = logging.getLogger(f"test.runtime_logging.audience.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    root_logger.addHandler(logging.StreamHandler(stream))
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    runtime_logging = SessionRuntimeLoggingService(root_logger=root_logger, sinks=sinks)
    child_logger = logging.getLogger(f"{root_logger.name}.provider")
    child_logger.handlers.clear()
    child_logger.propagate = True
    child_logger.setLevel(logging.INFO)

    try:
        child_logger.error("provider_response_body=private-child-body")
        child_logger.error(r"cache_path=C:\Users\Alice\private\model.bin")
        child_logger.error("provider failed: provider secret body")
        runtime_logging.emit_basic("[Translation] The service request failed.", level=logging.ERROR)
        _wait_for_log_text(sinks.log_file, "service request failed")

        live = stream.getvalue()
        persisted = sinks.log_file.read_text(encoding="utf-8")
        assert "private-child-body" not in live
        assert "provider_response_body" not in live
        assert "service request failed" in live
        assert "private-child-body" not in persisted
        assert "Alice" not in persisted
        assert "private\\model.bin" not in persisted
        assert "provider secret body" not in persisted
        assert persisted.count("untrusted_record_redacted") >= 3
        assert "service request failed" in persisted
    finally:
        runtime_logging.close()
        sinks.close()


def test_oversized_record_is_rejected_with_bounded_accounting(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.oversized.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)

    root_logger.info("x" * (20 * 1024 * 1024 + 1))
    started = time.monotonic()
    sinks.close(force=True)
    elapsed = time.monotonic() - started

    persisted = sinks.log_file.read_text(encoding="utf-8")
    assert elapsed < 2.0
    assert "oversized_rejected=1" in persisted
    assert "xxxxxxxxxxxxxxxx" not in persisted


def test_session_runtime_logging_redacts_unsafe_legacy_text_before_live_and_persisted_sinks(
    tmp_path,
) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.redaction.root.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    session_logger = logging.getLogger(f"test.runtime_logging.redaction.session.{uuid4()}")
    session_logger.handlers.clear()
    session_logger.propagate = False
    stream = io.StringIO()
    stream_handler = logging.StreamHandler(stream)
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    log_file = tmp_path / "runtime-redaction.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    runtime_logging = SessionRuntimeLoggingService(
        root_logger=root_logger,
        session_logger=session_logger,
        sinks=RuntimeLoggingSinks(
            stream_handler=stream_handler,
            file_handler=file_handler,
            log_file=log_file,
        ),
    )
    unsafe_text = (
        "Provider failure provider_response_body="
        "{'error':'bad','token':'provider-secret-live-123'}\n"
        "Traceback (most recent call last):\n"
        '  File "provider.py", line 42, in translate\n'
        "RuntimeError: authorization=Bearer provider-token-live-456"
    )

    try:
        runtime_logging.emit_basic("ordinary safe line")
        runtime_logging.emit_basic(unsafe_text, level=logging.ERROR)
        runtime_logging.emit_diagnostic(unsafe_text, level=logging.WARNING)
        runtime_logging.emit_persisted(unsafe_text, level=logging.ERROR)
        file_handler.flush()

        live_text = stream.getvalue()
        persisted_text = log_file.read_text(encoding="utf-8")
        combined = live_text + persisted_text
        assert "ordinary safe line" in combined
        assert "provider-secret-live-123" not in combined
        assert "provider-token-live-456" not in combined
        assert "provider_response_body" not in combined
        assert "Traceback" not in combined
        assert 'File "provider.py"' not in combined
        assert "[provider-response-body-redacted]" in combined or "[redacted]" in combined
    finally:
        runtime_logging.close()
        file_handler.close()


def test_session_runtime_logging_redacts_unsafe_text_assignment_keys_before_sinks(
    tmp_path,
) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.assignment_keys.root.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    session_logger = logging.getLogger(f"test.runtime_logging.assignment_keys.session.{uuid4()}")
    session_logger.handlers.clear()
    session_logger.propagate = False
    stream = io.StringIO()
    stream_handler = logging.StreamHandler(stream)
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    log_file = tmp_path / "unsafe-assignment-keys.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    runtime_logging = SessionRuntimeLoggingService(
        root_logger=root_logger,
        session_logger=session_logger,
        sinks=RuntimeLoggingSinks(
            stream_handler=stream_handler,
            file_handler=file_handler,
            log_file=log_file,
        ),
    )
    unsafe_text = (
        "file_contents=user document text must not persist\n"
        "raw_exception=ValueError('raw provider exception text')\n"
        'stack_trace=File "provider.py", line 42, in translate'
    )

    try:
        runtime_logging.emit_basic(unsafe_text, level=logging.ERROR)
        runtime_logging.emit_persisted(unsafe_text, level=logging.ERROR)
        file_handler.flush()

        combined = stream.getvalue() + log_file.read_text(encoding="utf-8")
        assert "file_contents" not in combined
        assert "user document text" not in combined
        assert "raw_exception" not in combined
        assert "raw provider exception text" not in combined
        assert "stack_trace" not in combined
        assert 'File "provider.py"' not in combined
        assert "[redacted]" in combined
    finally:
        runtime_logging.close()
        file_handler.close()


def test_session_runtime_logging_redacts_token_assignment_variants_before_sinks(
    tmp_path,
) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.token_variants.root.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    session_logger = logging.getLogger(f"test.runtime_logging.token_variants.session.{uuid4()}")
    session_logger.handlers.clear()
    session_logger.propagate = False
    stream = io.StringIO()
    stream_handler = logging.StreamHandler(stream)
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    log_file = tmp_path / "token-variant-redaction.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    runtime_logging = SessionRuntimeLoggingService(
        root_logger=root_logger,
        session_logger=session_logger,
        sinks=RuntimeLoggingSinks(
            stream_handler=stream_handler,
            file_handler=file_handler,
            log_file=log_file,
        ),
    )
    unsafe_text = (
        "provider failed access_token=runtime-access-secret "
        "refreshToken=runtime-refresh-secret "
        "idToken=runtime-id-secret"
    )

    try:
        runtime_logging.emit_basic(unsafe_text, level=logging.ERROR)
        runtime_logging.emit_diagnostic(unsafe_text, level=logging.WARNING)
        runtime_logging.emit_persisted(unsafe_text, level=logging.ERROR)
        file_handler.flush()

        combined = stream.getvalue() + log_file.read_text(encoding="utf-8")
        assert "runtime-access-secret" not in combined
        assert "runtime-refresh-secret" not in combined
        assert "runtime-id-secret" not in combined
        assert "[redacted]" in combined
    finally:
        runtime_logging.close()
        file_handler.close()


def test_configure_main_logging_reconfigures_after_close(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.queue.close_reconfigure.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False

    first = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    first.close()

    second = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)

    try:
        assert second.file_queue_handler is not first.file_queue_handler
        assert second.file_queue_handler in root_logger.handlers
        root_logger.info("[Lifecycle] boundary phase=receive")
        root_logger.warning("[Lifecycle] boundary phase=readiness")
        _wait_for_log_text(second.log_file, "phase=receive")
    finally:
        second.close()


def test_emit_diagnostic_lazy_formats_for_file_audience_only() -> None:
    runtime_logging, stream = _make_runtime_logging_capture()
    builder_calls = 0

    def builder() -> str:
        nonlocal builder_calls
        builder_calls += 1
        return "lazy diagnostic"

    try:
        assert runtime_logging.emit_diagnostic_lazy(builder) is True
        assert builder_calls == 1
        assert stream.getvalue() == ""
    finally:
        runtime_logging.close()


def test_plain_runtime_text_does_not_mint_unknown_diagnostic_events() -> None:
    runtime_logging, stream = _make_runtime_logging_capture()
    events: list[dict] = []
    runtime_logging.configure_diagnostics(instance_id=uuid4().hex, event_sink=events.append)
    try:
        runtime_logging.emit_basic("legacy basic text", level=logging.WARNING)
        assert runtime_logging.emit_diagnostic("first diagnostic text") is True
        runtime_logging.emit_persisted("legacy persisted text", level=logging.ERROR)
        assert stream.getvalue().splitlines() == ["legacy basic text"]
        assert events == []
        assert runtime_logging.diagnostic_history({})["records"] == []
    finally:
        runtime_logging.close()


@pytest.mark.asyncio
async def test_session_runtime_logging_dispatches_provider_and_conversation_events() -> None:
    runner = _ObservabilityRunner()
    sink = _StructuredObservabilitySink()
    runtime_logging, _stream = _make_runtime_logging_capture()
    runtime_logging.configure_structured_observability(
        provider_observation_sink=sink,
        conversation_record_sink=sink,
        observability_runner=runner,
    )
    diagnostics = ErrorDiagnostics(
        component="provider.openrouter",
        operation="translate",
        code="provider.network",
        category=DIAGNOSTIC_CATEGORY_NETWORK,
        visibility=DIAGNOSTIC_VISIBILITY_BASIC,
        content_policy=CONTENT_POLICY_METADATA_ONLY,
        status_code=503,
        retry_after_ms=None,
        fields={"status_code": 503},
    )

    try:
        runtime_logging.observe_provider_operation(
            provider="openrouter",
            operation="translate",
            outcome="failure",
            severity=SEVERITY_ERROR,
            diagnostics=diagnostics,
            fields={"status_code": 503},
        )
        runtime_logging.record_conversation_observation(
            utterance_id="utt-1",
            speaker_channel="self",
            transcript_text="hello",
            translation_text="bonjour",
            source_language="en",
            target_language="fr",
            metadata={"segment_index": 0, "transcript_len": 5, "translation_len": 7},
        )
        runtime_logging.record_conversation_observation(
            utterance_id="utt-1",
            speaker_channel="self",
            transcript_text="duplicate source",
            translation_text="duplicate translation",
            source_language="en",
            target_language="fr",
            metadata={"segment_index": 0, "transcript_len": 16, "translation_len": 21},
        )
        runtime_logging.record_conversation_observation(
            utterance_id="utt-1",
            speaker_channel="self",
            transcript_text="second segment",
            translation_text="deuxième",
            source_language="en",
            target_language="fr",
            metadata={"segment_index": 1},
        )
        await runner.drain()

        provider_event = sink.provider_events[-1]
        assert provider_event.provider == "openrouter"
        assert provider_event.operation == "translate"
        assert provider_event.outcome == "failure"
        assert provider_event.category == DIAGNOSTIC_CATEGORY_NETWORK
        assert provider_event.severity == SEVERITY_ERROR
        assert provider_event.visibility == DIAGNOSTIC_VISIBILITY_BASIC
        assert provider_event.content_policy == CONTENT_POLICY_METADATA_ONLY
        assert isinstance(provider_event.correlation_id, str)
        assert provider_event.diagnostics is diagnostics
        assert dict(provider_event.fields) == {"status_code": 503}
        assert len(sink.conversation_records) == 2

        conversation = sink.conversation_records[0]
        assert conversation.utterance_id == "utt-1"
        assert conversation.speaker_channel == "self"
        assert conversation.transcript_text == "hello"
        assert conversation.translation_text == "bonjour"
        assert conversation.category == DIAGNOSTIC_CATEGORY_UNKNOWN
        assert conversation.severity == SEVERITY_INFO
        assert conversation.visibility == DIAGNOSTIC_VISIBILITY_BASIC
        assert conversation.content_policy == CONTENT_POLICY_RAW_USER_TEXT_ALLOWED
        assert isinstance(conversation.correlation_id, str)
        assert dict(conversation.metadata) == {
            "segment_index": 0,
            "transcript_len": 5,
            "translation_len": 7,
        }
        assert sink.conversation_records[1].transcript_text == "second segment"
        assert sink.conversation_records[1].translation_text == "deuxième"
    finally:
        runtime_logging.close()


@pytest.mark.asyncio
async def test_session_runtime_logging_redacts_diagnostics_before_structured_sinks() -> None:
    runner = _ObservabilityRunner()
    sink = _StructuredObservabilitySink()
    runtime_logging, _stream = _make_runtime_logging_capture()
    runtime_logging.configure_structured_observability(
        provider_observation_sink=sink,
        observability_runner=runner,
    )
    diagnostics = ErrorDiagnostics(
        component="provider.openrouter",
        operation="translate",
        code="provider.invalid_response",
        category=DIAGNOSTIC_CATEGORY_NETWORK,
        visibility=DIAGNOSTIC_VISIBILITY_DIAGNOSTIC_ONLY,
        content_policy="redacted",
        status_code=502,
        retry_after_ms=None,
        fields={
            "raw_response_body": "{'error':'bad','token':'provider-secret-structured'}",
            "provider": "openrouter",
        },
    )

    try:
        runtime_logging.observe_provider_operation(
            provider="openrouter",
            operation="translate",
            outcome="failure",
            severity=SEVERITY_ERROR,
            diagnostics=diagnostics,
            fields={"provider_response_body": "token=provider-secret-field"},
        )
        await runner.drain()

        assert len(sink.provider_events) == 1
        event = sink.provider_events[0]
        rendered = repr(event)
        assert "provider-secret-structured" not in rendered
        assert "provider-secret-field" not in rendered
        assert event.diagnostics is not None
        assert event.diagnostics.fields["raw_response_body"] == "[provider-response-body-redacted]"
        assert event.fields["provider_response_body"] == "[provider-response-body-redacted]"
    finally:
        runtime_logging.close()


def test_session_runtime_logging_ignores_provider_and_conversation_after_close() -> None:
    runner = _ObservabilityRunner()
    sink = _StructuredObservabilitySink()
    runtime_logging, _stream = _make_runtime_logging_capture()
    runtime_logging.configure_structured_observability(
        provider_observation_sink=sink,
        conversation_record_sink=sink,
        observability_runner=runner,
    )
    runtime_logging.close()

    runtime_logging.observe_provider_operation(
        provider="openrouter",
        operation="translate",
        outcome="success",
    )
    runtime_logging.record_conversation_observation(
        utterance_id="utt-after-close",
        speaker_channel="self",
        transcript_text="hello",
        translation_text=None,
        source_language="en",
        target_language=None,
    )

    assert runner.awaitables == []
    assert sink.provider_events == []
    assert sink.conversation_records == []


def test_session_runtime_logging_preserves_text_when_observability_construction_fails() -> None:
    runner = _ObservabilityRunner()
    runtime_logging, stream = _make_runtime_logging_capture()
    runtime_logging.configure_structured_observability(
        provider_observation_sink=_SynchronousFailingProviderObservationSink(),
        observability_runner=runner,
    )

    try:
        runtime_logging.emit_basic("legacy text survives construction failure")
        runtime_logging.observe_provider_operation(
            provider="openrouter", operation="translate", outcome="success"
        )

        assert stream.getvalue().splitlines() == ["legacy text survives construction failure"]
        assert runner.awaitables == []
    finally:
        runtime_logging.close()


def test_session_runtime_logging_preserves_text_when_observability_cleanup_fails() -> None:
    runner = _RaisingObservabilityRunner()
    sink = _CloseRaisingProviderObservationSink()
    runtime_logging, stream = _make_runtime_logging_capture()
    runtime_logging.configure_structured_observability(
        provider_observation_sink=sink,
        observability_runner=runner,
    )

    try:
        runtime_logging.emit_basic("legacy text survives cleanup failure")
        runtime_logging.observe_provider_operation(
            provider="openrouter", operation="translate", outcome="success"
        )

        assert stream.getvalue().splitlines() == ["legacy text survives cleanup failure"]
        assert runner.awaitables == [sink.awaitable]
        assert sink.awaitable.closed is True
    finally:
        runtime_logging.close()


def test_close_after_producers_stop_preserves_safe_first_cleanup_cause() -> None:
    runtime_logging, stream = _make_runtime_logging_capture()

    runtime_logging.close_after_producers_stop(
        cleanup_failures=(RuntimeError("secret cleanup detail"), ValueError("later")),
    )

    log_text = stream.getvalue()
    assert "[Lifecycle][Shutdown] logging_close" in log_text
    assert "cleanup_failure_count=2" in log_text
    assert "first_cleanup_exception_type=RuntimeError" in log_text
    assert "secret cleanup detail" not in log_text


def test_record_request_context_is_file_only_and_keeps_original_texts(tmp_path) -> None:
    stream = io.StringIO()
    stream_handler = logging.StreamHandler(stream)
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    log_file = tmp_path / "request-context.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    root_logger = logging.getLogger(f"test.runtime_logging.context.root.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    session_logger = logging.getLogger(f"test.runtime_logging.context.session.{uuid4()}")
    session_logger.handlers.clear()
    session_logger.propagate = False
    runtime_logging = SessionRuntimeLoggingService(
        root_logger=root_logger,
        session_logger=session_logger,
        sinks=RuntimeLoggingSinks(
            stream_handler=stream_handler,
            file_handler=file_handler,
            log_file=log_file,
        ),
    )

    try:
        runtime_logging.record_conversation_observation(
            utterance_id="utt-1",
            speaker_channel="self",
            transcript_text="오늘 뭐 해",
            translation_text=None,
            source_language="ko",
            target_language=None,
        )
        runtime_logging.record_request_context(
            utterance_id="utt-1",
            context_texts=("어제 뭐 했어", "응 그냥 있었어"),
            segment_index=0,
        )
        runtime_logging.record_request_context(
            utterance_id="utt-1",
            context_texts=("duplicate should not persist",),
            segment_index=0,
        )
        runtime_logging.record_request_context(
            utterance_id="utt-2",
            context_texts=(),
            segment_index=0,
        )
        file_handler.flush()

        live = stream.getvalue()
        persisted = log_file.read_text(encoding="utf-8")
        assert '"오늘 뭐 해"' in live
        assert "[Context]" not in live
        assert "어제 뭐 했어" not in live
        assert "[Context] utterance_id=utt-1 context_count=2" in persisted
        assert '"어제 뭐 했어"' in persisted
        assert '"응 그냥 있었어"' in persisted
        assert "duplicate should not persist" not in persisted
        assert "[Context] utterance_id=utt-2 context_count=0" in persisted
        assert "texts=" not in persisted.split("utt-2 context_count=0")[-1].splitlines()[0]
    finally:
        runtime_logging.close()
        file_handler.close()


def test_record_request_context_redacts_secret_shaped_text(tmp_path) -> None:
    log_file = tmp_path / "request-context-redaction.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    root_logger = logging.getLogger(f"test.runtime_logging.context.redact.root.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    session_logger = logging.getLogger(f"test.runtime_logging.context.redact.session.{uuid4()}")
    session_logger.handlers.clear()
    session_logger.propagate = False
    runtime_logging = SessionRuntimeLoggingService(
        root_logger=root_logger,
        session_logger=session_logger,
        sinks=RuntimeLoggingSinks(
            stream_handler=logging.StreamHandler(io.StringIO()),
            file_handler=file_handler,
            log_file=log_file,
        ),
    )

    try:
        runtime_logging.record_request_context(
            utterance_id="utt-secret",
            context_texts=("api_key=super-secret-value",),
        )
        file_handler.flush()
        persisted = log_file.read_text(encoding="utf-8")
        assert "[Context]" in persisted
        assert "super-secret-value" not in persisted
        assert "Content redacted" in persisted
    finally:
        runtime_logging.close()
        file_handler.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            {"error_code": 503},
            {
                "trigger": "provider_error",
                "reason": "soniox_request_failed",
                "server_error_code": "503",
            },
        ),
        (
            {"error_code": True},
            {
                "trigger": "provider_error",
                "reason": "soniox_request_failed",
                "server_error_code": "unclassified",
            },
        ),
        (
            {"error_code": "private-response-body"},
            {
                "trigger": "provider_error",
                "reason": "soniox_request_failed",
                "server_error_code": "unclassified",
            },
        ),
        (
            "private-response-body",
            {
                "trigger": "protocol_error",
                "reason": "soniox_protocol_ambiguity",
                "protocol_detail": "invalid_json",
            },
        ),
        (None, {"trigger": "transport_error", "reason": "soniox_connection_ended"}),
        (
            {"tokens": [{"text": "<fin>", "is_final": True}]},
            {"trigger": "fin", "reason": "none", "fin_accepted": "true"},
        ),
    ],
)
async def test_soniox_turn_metadata_survives_file_sink_without_external_content(
    tmp_path, reply: object, expected: dict[str, str]
) -> None:
    from websockets.asyncio.server import serve

    from puripuly_heart.core.audio.ownership import (
        AudioSegmentIdentity,
        AudioSegmentSettingsSnapshot,
    )
    from puripuly_heart.core.stt.backend import (
        STTProviderTurnIdentity,
        STTProviderTurnRequest,
        STTProviderTurnTerminal,
        STTSessionProjection,
    )
    from puripuly_heart.providers.stt.soniox import SonioxRealtimeSTTBackend

    private = "private-response-body"

    async def handler(ws) -> None:
        await ws.recv()
        await ws.recv()
        if reply is None:
            return
        if isinstance(reply, dict) and "error_code" in reply:
            await ws.send(
                json.dumps(
                    {
                        **reply,
                        "error": f"{private} fake_key=secret",
                        "tokens": [{"text": private, "is_final": True}],
                    }
                )
            )
        elif isinstance(reply, dict):
            async for message in ws:
                if isinstance(message, str) and "finalize" in message:
                    await ws.send(json.dumps(reply))
                    break
        else:
            await ws.send(reply)
        await ws.wait_closed()

    provider_logger = logging.getLogger("puripuly_heart.providers.stt.soniox")
    previous_level = provider_logger.level
    sinks = configure_main_logging(root_logger=provider_logger, log_dir=tmp_path)
    live = io.StringIO()
    sinks.stream_handler.setStream(live)
    epoch = uuid4().hex
    identity = STTProviderTurnIdentity(
        segment=AudioSegmentIdentity(1, 1, uuid4(), 1),
        provider_epoch_id=epoch,
        provider_turn_id=uuid4().hex,
    )
    settings = AudioSegmentSettingsSnapshot(
        provider_id="soniox",
        provider_signature=("soniox",),
        runtime_signature=("soniox",),
        source_mode="desktop",
        source_language="en",
        expected_languages=("en",),
        target_sample_rate_hz=16000,
        vad_speech_threshold=0.4,
        vad_hangover_ms=800,
        vad_pre_roll_ms=500,
    )
    try:
        async with serve(handler, "127.0.0.1", 0) as server:
            backend = SonioxRealtimeSTTBackend(
                api_key="synthetic-key",
                language_hints=["en"],
                endpoint=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}",
            )
            session = await backend.open_session(projection=STTSessionProjection("scoped", epoch))
            try:
                await session.begin_turn(STTProviderTurnRequest(identity, settings, "self"))
                await session.send_turn_audio(
                    identity,
                    bytes(320),
                    payload_sequence=1,
                    source_ranges=(),
                    context_only=False,
                )
                if expected["trigger"] == "fin":
                    await session.seal_turn(
                        identity,
                        sealed_content_ranges=(),
                        seal_reason="silence",
                        observed_trailing_silence_ms=None,
                    )
                async with asyncio.timeout(2):
                    async for event in session.turn_events():
                        if isinstance(event, STTProviderTurnTerminal):
                            assert (event.failure_reason or "none") == expected["reason"]
                            break
            finally:
                await session.close()
        provider_logger.warning("[Lifecycle] boundary phase=readiness")
    finally:
        sinks.close()
        provider_logger.removeHandler(sinks.stream_handler)
        provider_logger.setLevel(previous_level)
    persisted = sinks.log_file.read_text(encoding="utf-8")
    summaries = [line for line in persisted.splitlines() if "[Soniox] turn_end " in line]
    assert len(summaries) == 1
    fields = dict(token.split("=", 1) for token in summaries[0].split() if "=" in token)
    assert fields["epoch"] == epoch
    assert fields["turn"] == identity.provider_turn_id
    assert {key: fields[key] for key in expected} == expected
    assert private not in persisted + live.getvalue()
    assert "fake_key" not in persisted + live.getvalue()
    assert "synthetic-key" not in persisted + live.getvalue()
    assert "untrusted_record_redacted" not in summaries[0]


@pytest.mark.parametrize(
    ("stage", "code", "exception_class"),
    [
        ("readiness", "provider_readiness_unavailable", "ProviderReadinessError"),
        ("provider_build", "worker_process_exited", "ASRWorkerClosedError"),
        ("provider_warmup", "heartbeat_timeout", "ASRWorkerRequestError"),
        ("provider_warmup", "model_missing", "GpuASRManualRetryRequired"),
        ("ingress", "gpu_not_ready", "SelfCaptureIngressError"),
        ("ingress", "self_channel_inactive", "SelfCaptureIngressError"),
        ("ingress", "provider_unavailable", "SelfCaptureIngressError"),
        ("private_stage_token", "private_cause_token", "PrivateExceptionToken"),
        (
            "provider_warmup token=private-secret",
            "C:/private/model.gguf",
            "transcript=private-secret",
        ),
    ],
)
def test_stt_startup_failure_identity_survives_persisted_redaction_without_external_tokens(
    tmp_path,
    stage: str,
    code: str,
    exception_class: str,
) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.stt_startup.{uuid4()}")
    root_logger.propagate = False
    session_logger = logging.getLogger(f"test.runtime_logging.stt_startup.session.{uuid4()}")
    session_logger.propagate = False
    stream = io.StringIO()
    stream_handler = logging.StreamHandler(stream)
    log_file = tmp_path / "stt-startup.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    runtime_logging = SessionRuntimeLoggingService(
        root_logger=root_logger,
        session_logger=session_logger,
        sinks=RuntimeLoggingSinks(
            stream_handler=stream_handler,
            file_handler=file_handler,
            log_file=log_file,
        ),
    )
    capture = CaptureDiagnosticsAdapter(
        debug_allowed=lambda: False,
        capture_fault_profile=lambda: "none",
        log_diagnostic=runtime_logging.emit_diagnostic,
        log_basic=runtime_logging.emit_basic,
    )
    local_asr = LocalASRDiagnosticsOwner(
        basic_log_sink=lambda message, level: runtime_logging.emit_basic(message, level=level),
        diagnostic_log_sink=runtime_logging.emit_diagnostic,
        gpu_effect_sink=lambda _effect: None,
        gpu_discovery_origin_provider=lambda: "settings",
    )
    try:
        capture.self_capture(
            SelfCaptureDiagnostic(
                event=SelfCaptureDiagnosticEvent.FAILURE,
                generation=1,
                state=SelfCaptureSessionState.STARTING,
                provider_id="local_qwen_gpu",
                reason=SelfCaptureFailureReason.PROVIDER_FAILED,
                failure_stage=stage,
                failure_code=code,
                failure_type=exception_class,
            )
        )
        local_asr.provider_runtime_diagnostic(
            ProviderRuntimeDiagnostic(
                event=stage if stage in {"provider_build", "provider_warmup"} else "provider_build",
                outcome="failed",
                channel="self",
                provider_id="private_provider_token",
                model_id="C:/private/model.gguf",
                device_id="private_device_token",
                failure_code=code,
                failure_type=exception_class,
            )
        )
        file_handler.flush()
        persisted = log_file.read_text(encoding="utf-8")
        records = persisted.splitlines()
        assert len(records) == 2
        assert records[0].startswith("[SelfCapture] failed ")
        assert records[1].startswith("[LocalASR] failed ")
        assert "cause=provider_failed" in records[0]
        if stage.startswith("private") or "private-secret" in stage:
            assert "failure_stage=unclassified" in records[0]
            assert all("failure_code=unclassified" in record for record in records)
            assert all("failure_type=unclassified" in record for record in records)
        else:
            assert f"failure_stage={stage}" in records[0]
            assert all(f"failure_code={code}" in record for record in records)
            assert all(f"failure_type={exception_class}" in record for record in records)
        if stage in {"provider_build", "provider_warmup"}:
            assert f"failure_stage={stage}" in records[1]
        assert "private" not in persisted.casefold()
        assert "PrivateExceptionToken" not in persisted
        assert "C:/" not in persisted
        assert "untrusted_record_redacted" not in persisted
        assert "[LocalASR]" not in stream.getvalue()
    finally:
        runtime_logging.close()
        file_handler.close()


@pytest.mark.parametrize("finalizer_error", [False, True])
def test_terminal_file_cleanup_uses_close_budget_and_preserves_finalizer_failure(
    tmp_path, monkeypatch, finalizer_error
) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.finalizer_budget.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    original_close = runtime_logging_module._close_file_handler
    finalizer_threads = []

    def delayed_close(handler):
        finalizer_threads.append(threading.get_ident())
        time.sleep(0.4)
        original_close(handler)
        if finalizer_error:
            raise OSError("synthetic file finalizer failure")

    monkeypatch.setattr(runtime_logging_module, "_close_file_handler", delayed_close)
    root_logger.warning("[Lifecycle] boundary phase=cleanup")
    try:
        if finalizer_error:
            with pytest.raises(OSError, match="synthetic file finalizer failure"):
                sinks.close(force=True)
        else:
            sinks.close(force=True)
        assert sinks.file_queue_handler not in root_logger.handlers
        assert sinks.file_queue_listener.cleanup_complete
        assert finalizer_threads and all(
            thread != threading.get_ident() for thread in finalizer_threads
        )
        released = tmp_path / "released.log"
        sinks.log_file.replace(released)
        assert "phase=cleanup" in released.read_text(encoding="utf-8")
    finally:
        sinks.close(force=True)


def test_file_close_shares_absolute_budget_and_retry_cannot_extend_listener_ownership(
    tmp_path, monkeypatch
) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.shared_close_budget.{uuid4()}")
    root_logger.handlers.clear()
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    listener = sinks.file_queue_listener
    writer_entered = threading.Event()
    release_writer = threading.Event()
    finalizer_entered = threading.Event()
    release_finalizer = threading.Event()
    finalizer_finished = threading.Event()
    close_finished = threading.Event()
    budget_started = threading.Event()
    failures = []
    finalizer_threads = []
    closer_id = None

    class Clock:
        value = 0.0
        sleep = staticmethod(time.sleep)

        def monotonic(self):
            value = self.value
            if threading.get_ident() == closer_id:
                budget_started.set()
            return value

    clock = Clock()
    original_write = sinks.file_handler._write_pending
    original_close = runtime_logging_module._close_file_handler

    def write(pending):
        writer_entered.set()
        assert release_writer.wait(5)
        original_write(pending)

    def finalize(handler):
        finalizer_threads.append(threading.get_ident())
        finalizer_entered.set()
        try:
            assert release_finalizer.wait(5)
            original_close(handler)
        finally:
            finalizer_finished.set()

    def close():
        nonlocal closer_id
        closer_id = threading.get_ident()
        try:
            sinks.close(force=True)
        except BaseException as exc:
            failures.append(exc)
        finally:
            close_finished.set()

    monkeypatch.setattr(runtime_logging_module, "time", clock)
    monkeypatch.setattr(sinks.file_handler, "_write_pending", write)
    monkeypatch.setattr(runtime_logging_module, "_close_file_handler", finalize)
    closer = threading.Thread(target=close)
    try:
        root_logger.warning("[Lifecycle] boundary phase=cleanup")
        assert writer_entered.wait(2)
        closer.start()
        assert budget_started.wait(2)
        clock.value = 1.5
        release_writer.set()
        assert finalizer_entered.wait(2)
        clock.value = 2.5
        assert close_finished.wait(1.5)
        assert len(failures) == 1
        assert isinstance(failures[0], TimeoutError)
        assert not finalizer_finished.is_set()
        assert sinks.file_handler.stream is not None
        assert sinks.file_queue_handler in root_logger.handlers
        assert finalizer_threads == [listener._thread.ident]

        for retry in (
            lambda: sinks.close(force=True),
            lambda: configure_main_logging(root_logger=root_logger, log_dir=tmp_path),
        ):
            started = time.monotonic()
            with pytest.raises(TimeoutError, match="cleanup remains listener-owned"):
                retry()
            assert time.monotonic() - started < 1
        assert not finalizer_finished.is_set()
        assert len(finalizer_threads) == 1

        release_finalizer.set()
        assert finalizer_finished.wait(2)
        _wait_until(lambda: listener.cleanup_complete)
        sinks.close(force=True)
        assert sinks.file_queue_handler not in root_logger.handlers
        released = tmp_path / "released.log"
        sinks.log_file.replace(released)
        assert "phase=cleanup" in released.read_text(encoding="utf-8")
    finally:
        release_writer.set()
        release_finalizer.set()
        if closer.ident is not None:
            closer.join(3)
        _wait_until(lambda: listener.cleanup_complete)
        sinks.close(force=True)


@pytest.mark.parametrize("kind", ["terminal-info", "warning", "ordinary-info"])
def test_file_delivery_flushes_priority_records_before_ordinary_batch_expiry(
    tmp_path, monkeypatch, kind
) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.terminal_flush.{uuid4()}")
    root_logger.propagate = False
    sinks = configure_main_logging(root_logger=root_logger, log_dir=tmp_path)
    session = SessionRuntimeLoggingService(root_logger=root_logger, sinks=sinks)
    writer_entered = threading.Event()
    release_writer = threading.Event()
    release_batch_expiry = threading.Event()
    delivery_decided = threading.Event()
    record_visible = threading.Event()
    original_emit_batch = sinks.file_handler.emit_batch
    original_get = sinks.file_queue.get

    def emit_batch(records):
        if not writer_entered.is_set():
            writer_entered.set()
            assert release_writer.wait(5)
        original_emit_batch(records)
        if any("phase=seal" in record.getMessage() for record in records):
            record_visible.set()
            delivery_decided.set()

    def wait_for_batch_expiry(block=True, timeout=None):
        if timeout is not None:
            delivery_decided.set()
            assert release_batch_expiry.wait(5)
            raise queue.Empty
        return original_get(block=block)

    monkeypatch.setattr(sinks.file_handler, "emit_batch", emit_batch)
    monkeypatch.setattr(sinks.file_queue, "get", wait_for_batch_expiry)
    try:
        session.emit_basic("[Lifecycle] boundary phase=source_open", level=logging.WARNING)
        assert writer_entered.wait(5)
        if kind == "terminal-info":
            session.emit_persisted("[Lifecycle] boundary phase=seal", level=logging.INFO)
        else:
            level = logging.WARNING if kind == "warning" else logging.INFO
            session.emit_basic("[Lifecycle] boundary phase=seal", level=level)
        release_writer.set()

        assert delivery_decided.wait(5)
        if kind == "ordinary-info":
            assert not record_visible.is_set()
            release_batch_expiry.set()
            assert record_visible.wait(5)
        else:
            assert record_visible.is_set(), "priority record waited for ordinary batch expiry"
        content = sinks.log_file.read_text(encoding="utf-8")
        assert "phase=source_open" in content
        terminal_line = next(line for line in content.splitlines() if "phase=seal" in line)
        assert ("[WARNING]" if kind == "warning" else "[INFO]") in terminal_line
    finally:
        release_writer.set()
        release_batch_expiry.set()
        session.close_terminal_owner()


def test_photo_stage_timings_and_failures_survive_without_content_or_live_ui(tmp_path) -> None:
    root_logger = logging.getLogger(f"test.runtime_logging.photo.{uuid4()}")
    root_logger.propagate = False
    session_logger = logging.getLogger(f"test.runtime_logging.photo.session.{uuid4()}")
    session_logger.propagate = False
    live = io.StringIO()
    log_file = tmp_path / "photo.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    service = SessionRuntimeLoggingService(
        root_logger=root_logger,
        session_logger=session_logger,
        sinks=RuntimeLoggingSinks(
            stream_handler=logging.StreamHandler(live),
            file_handler=file_handler,
            log_file=log_file,
        ),
    )
    identity = f"photo_id={uuid4()} attempt_id=1"
    accepted = [
        f"[Photo] decode {identity} duration_ms=10.250",
        f"[Photo] source_ready {identity} block_id=0 duration_ms=1400.125",
        f"[Photo] total {identity} duration_ms=2000.000 model=gemini-helium",
        f"[Photo] request_sent {identity} model=gemini-3.5-flash-lite",
        f"[Photo] failed {identity} model=gpt-6-luna failure_code=photo_allowance_exhausted",
        f"[Photo] failed {identity} failure_code=photo_authentication_failed",
        f"[Photo] cleanup_failed {identity} failure_code=photo_connection_close_failed",
        "[Photo] process_failed generation=2 failure_code=photo_child_exited",
        "[Photo] process_failed generation=2 failure_code=photo_child_termination_unconfirmed",
        f"[Photo] interaction {identity} distance_m=0.131 facing_deg=12.500 forward_deg=30.000"
        " interaction=grip_ignored reason=out_of_range",
        f"[Photo] interaction {identity} hand=right interaction=photo_regrab",
        f"[Photo] result {identity} request_elapsed_ms=5300.250 outcome=completed"
        " output_blocks=12 corrected_blocks=0 excluded_blocks=1",
        f"[Photo] preparation {identity} duration_ms=12.000 image_base64_bytes=180224",
    ]
    accepted.extend(
        f"[Photo] image_{stage} {identity} block_id=0 duration_ms=1.250"
        for stage in ("mask", "erase", "typeset", "roi_upload", "compose_gpu")
    )
    rejected = [
        f"[Photo] failed {identity} failure_code=photo_private_secret",
        f"[Photo] total {identity} duration_ms=nan",
        f"[Photo] total {identity} duration_ms=-1",
        f"[Photo] total {identity} model=private-model-name",
        f"[Photo] source_ready {identity} source=private-source-text",
        f"[Photo] preparation {identity} path=C:/private/photo.png",
        f"[Photo] private-stage {identity}",
        f"[Photo] image_unrecognized {identity} duration_ms=1",
        f"[Photo] total {identity} duration_ms=1 duration_ms=2",
        f"[Photo] interaction {identity} interaction=private_gesture",
        f"[Photo] interaction {identity} interaction=grab distance_m=-0.100",
        f"[Photo] interaction {identity} interaction=grab hand=both",
        f"[Photo] result {identity} outcome=private-outcome",
    ]
    try:
        for message in accepted + rejected:
            service.emit_diagnostic(message)
        file_handler.flush()
        persisted = log_file.read_text(encoding="utf-8")
        records = persisted.splitlines()
        assert records[: len(accepted)] == accepted
        assert all("untrusted_record_redacted" in record for record in records[len(accepted) :])
        assert "private" not in persisted
        assert live.getvalue() == ""
    finally:
        service.close()
        file_handler.close()


@pytest.mark.asyncio
async def test_peer_conversation_revisions_share_monotonic_parent_identity() -> None:
    session, stream = _make_runtime_logging_capture()
    runtime = RuntimeLoggingService(session_service=session)
    runner = _ObservabilityRunner()
    sink = _StructuredObservabilitySink()
    session.configure_structured_observability(
        conversation_record_sink=sink, observability_runner=runner
    )
    try:
        for revision, translated in ((1, False), (1, True), (3, False), (2, True), (3, True)):
            runtime.record_conversation_observation(
                utterance_id="child" if translated else "parent",
                speaker_channel="peer",
                transcript_text=None if translated else f"source revision {revision}",
                translation_text=f"translation revision {revision}" if translated else None,
                source_language="en",
                target_language="ko" if translated else None,
                metadata={
                    "parent_utterance_id": "parent",
                    "segment_index": 0,
                    "target_index": 0 if translated else None,
                    "peer_caption_revision": revision,
                },
            )
        await runner.drain()
        assert [
            record.metadata["peer_caption_revision"] for record in sink.conversation_records
        ] == [1, 1, 3, 3]
        assert {
            record.metadata["peer_caption_unit_id"] for record in sink.conversation_records
        } == {"parent"}
        assert [
            record.metadata["peer_caption_history_action"] for record in sink.conversation_records
        ] == ["commit", "commit", "replace", "replace"]
        assert "translation revision 2" not in stream.getvalue()
        assert 'Caption replace unit="parent" revision=3' in stream.getvalue()
    finally:
        runtime.close()


def test_peer_revision_retention_is_bounded_and_legacy_logging_is_unchanged() -> None:
    session, stream = _make_runtime_logging_capture()
    try:
        for revision in range(1, 100):
            session.record_conversation_observation(
                utterance_id="same-unit",
                speaker_channel="peer",
                transcript_text=f"source {revision}",
                translation_text=None,
                source_language="en",
                target_language=None,
                metadata={"peer_caption_revision": revision},
            )
        assert len(session._peer_conversation_revisions) == 1
        for index in range(4100):
            session.record_conversation_observation(
                utterance_id=f"unit-{index}",
                speaker_channel="peer",
                transcript_text="genuine repetition",
                translation_text=None,
                source_language="en",
                target_language=None,
                metadata={"peer_caption_revision": 1},
            )
        assert len(session._peer_conversation_revisions) == 4096
        for channel in ("self", "peer"):
            for revision in (0, 0):
                session.record_conversation_observation(
                    utterance_id="legacy-unit",
                    speaker_channel=channel,
                    transcript_text=f"legacy {channel}",
                    translation_text=None,
                    source_language="en",
                    target_language=None,
                    metadata={"peer_caption_revision": revision},
                )
        for channel in ("self", "peer"):
            lines = [line for line in stream.getvalue().splitlines() if f"legacy {channel}" in line]
            assert len(lines) == 1
            assert "Caption" not in lines[0]
        assert len(session._conversation_record_keys) == 2
    finally:
        session.close()


def test_recognition_turn_metadata_survives_file_sink_without_content(tmp_path) -> None:
    from puripuly_heart.providers.stt.soniox import _SAFE_EXCEPTION_TYPES

    recognition_logger = logging.getLogger(f"test.runtime_logging.recognition.{uuid4()}")
    recognition_logger.propagate = False
    previous_level = recognition_logger.level
    sinks = configure_main_logging(root_logger=recognition_logger, log_dir=tmp_path)
    utterance = str(uuid4())
    epoch = uuid4().hex
    turn = uuid4().hex
    accepted = [
        f"[Recognition] terminal channel=peer utterance_id={utterance} provider=qwen_audio "
        f"epoch={epoch} turn={turn} outcome=empty cause=none text_authority=authoritative "
        "successful_payloads=4 successful_samples=64000 successful_bytes=128000 "
        "content_bytes=128000 context_bytes=0 activation_generation=16 final_wait_ms=812 "
        "final_timeout_ms=5000 failure_retryable=0 recovery_pending=0",
        f"[Recognition] terminal channel=peer utterance_id={utterance} generation=3 "
        "provider=soniox epoch=none turn=none outcome=expired cause=provider_final_timeout "
        "text_authority=none successful_payloads=0 successful_samples=0 successful_bytes=0 "
        "content_bytes=0 context_bytes=0 sealed_wait_ms=1200 ttl_ms=8000",
        f"[Recognition] payload_received channel=peer utterance_id={utterance} "
        f"provider=qwen_audio epoch={epoch} turn={turn} successful_payloads=1 "
        "successful_samples=1600 successful_bytes=3200 context_only=0",
        f"[Recognition] session_retired channel=peer provider=qwen_audio epoch={epoch} "
        "cause=provider_final_timeout recovery=none",
        "[QwenAudio] task_failed channel=peer reason=qwen_final_timeout cause_class=TimeoutError",
        f"[Recognition] terminal channel=peer utterance_id={utterance} "
        f"provider=gemini_transcribe epoch={epoch} turn={turn} outcome=submitted cause=none "
        "text_authority=none successful_payloads=4 successful_samples=6400 "
        "successful_bytes=12800 content_bytes=12800 context_bytes=0 activation_generation=1 "
        "final_wait_ms=none final_timeout_ms=12000 failure_retryable=0 recovery_pending=0 "
        "unit_partials=7 unit_finals=0 open_unit_ms=184000 open_unit_receipts=10",
        f"[Recognition] unit_final channel=peer provider=gemini_transcribe epoch={epoch} "
        "seal_reason=delivery_pause after_seal_ms=420 unit_ms=2900 unit_receipts=6",
        "[VAD] window channel=peer reason=interval generation=3 observed_audio_ms=1000 "
        "input_rms=0.01234 max_probability=0.9123 threshold_min=0.4000 threshold_max=unknown "
        "threshold_hits=12 candidate_discarded=0 candidate_max_run_ms=64.0 "
        "candidate_pending_chunks=0 committed=1 rollovers=0 onset_threshold=0.5 "
        "continuation_threshold=0.35 start_debounce_chunks=2 start_commit_chunks=3",
        f"[VAD] committed channel=peer utterance_id={utterance} kind=onset "
        "applied_threshold=0.5000 onset_threshold=0.5 continuation_threshold=0.35 "
        "start_commit_chunks=3",
        f"[Diagnostic][UIEventBridge] dashboard_translation_applied utterance_id={utterance} "
        'channel=self source_label="Mic" dashboard_target_language=en '
        "translation_target_language=zh-CN text_len=12",
        f"[Diagnostic][UIEventBridge] dashboard_translation_applied utterance_id={utterance} "
        'channel=peer source_label="Peer" dashboard_target_language=None '
        "translation_target_language=None text_len=0",
        *(
            "[Soniox] session_fault channel=none utterance_id=none turn=none "
            f"trigger=transport_error reason=soniox_connection_ended exception_type={name}"
            for name in sorted(_SAFE_EXCEPTION_TYPES | {"none", "unclassified"})
        ),
    ]
    rejected = [
        f"[Recognition] terminal channel=peer utterance_id={utterance} cause=private_reason",
        f"[Recognition] terminal channel=peer utterance_id={utterance} text=private-transcript",
        "[Recognition] terminal channel=peer provider=private-provider outcome=final",
        "[Recognition] terminal channel=peer final_wait_ms=-1 outcome=private",
        "[Recognition] All configured speech recognition services are unavailable private.",
        "[QwenAudio] task_failed channel=peer reason=private_reason cause_class=TimeoutError",
        "[QwenAudio] task_failed channel=peer reason=qwen_final_timeout cause_class=private-detail",
        "[Recognition] unit_final channel=peer seal_reason=private after_seal_ms=1",
        "[Recognition] unit_final channel=peer text=private-transcript",
        "[VAD] window channel=peer reason=private input_rms=0.1",
        "[VAD] committed channel=peer kind=onset kind=rollover private=1",
        f"[Diagnostic][UIEventBridge] dashboard_translation_applied utterance_id={utterance} "
        'channel=self source_label="private words" dashboard_target_language=en '
        "translation_target_language=en text_len=12",
        f"[Diagnostic][UIEventBridge] dashboard_translation_applied utterance_id={utterance} "
        'channel=self source_label="Mic" dashboard_target_language=en '
        "translation_target_language=private text_len=12",
        f"[Diagnostic][UIEventBridge] dashboard_translation_applied utterance_id={utterance} "
        'channel=self source_label="Mic" dashboard_target_language=en '
        "translation_target_language=en text_len=12 text=private",
        f"[Soniox] turn_end channel=peer utterance_id={utterance} trigger=private",
        f"[Soniox] turn_end channel=peer utterance_id={utterance} trigger=fin reason=private",
        f"[Soniox] turn_end channel=peer utterance_id={utterance} protocol_detail=private",
        f"[Soniox] turn_end channel=peer utterance_id={utterance} exception_type=PrivateName",
    ]
    try:
        recognition_logger.setLevel(logging.INFO)
        for message in accepted + rejected:
            recognition_logger.info(message)
    finally:
        sinks.close()
        recognition_logger.setLevel(previous_level)
    records = sinks.log_file.read_text(encoding="utf-8").splitlines()
    assert len(records) == len(accepted) + len(rejected)
    for record, message in zip(records, accepted, strict=False):
        assert record.endswith(f": {message}")
    assert all("untrusted_record_redacted" in record for record in records[len(accepted) :])
    assert "private" not in "\n".join(records)
