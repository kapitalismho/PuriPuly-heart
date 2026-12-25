from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import httpx
import pytest

from puripuly_heart.app.services.llm_connection_readiness import apply_llm_connection_mode
from puripuly_heart.app.wiring.wiring_llm_factory import create_llm_provider_from_resolved_config
from puripuly_heart.config.runtime_resolution import (
    RuntimeResolutionInput,
    TranslationRuntimeIntent,
    resolve_llm_config,
)
from puripuly_heart.core.llm.fallback_racing import FallbackRacingLLMProvider, LLMProviderRaceError
from puripuly_heart.core.llm.index_translate import IndexServiceUnavailableError
from puripuly_heart.providers.llm import index_translate

MODEL_35B = "Index-Translate-35B-A3B"
MODEL_9B = "Index-Translate-9B"


class ForbiddenSecrets:
    def get(self, key):
        raise AssertionError("Public Index requests must not read credentials")


class ManualDelay:
    def __init__(self):
        self.now = 0.0
        self.scheduled = asyncio.Event()
        self.waiters = []

    async def sleep(self, delay):
        future = asyncio.get_running_loop().create_future()
        self.waiters.append((self.now + delay, future))
        self.scheduled.set()
        await future

    async def advance_to(self, now):
        self.now = now
        for deadline, future in self.waiters:
            if deadline <= now and not future.done():
                future.set_result(None)
        for _ in range(20):
            await asyncio.sleep(0)


@pytest.fixture
def build_provider(monkeypatch):
    original = index_translate.network_clients.external_async_client
    monkeypatch.setattr(index_translate, "select_tls", lambda: object())
    monkeypatch.setattr(index_translate, "ProxyPolicy", lambda: object())
    clients = []

    def build(handler, *, verified=True):
        def external(**kwargs):
            client = original(**kwargs, transport=httpx.MockTransport(handler))
            clients.append(client)
            return client

        monkeypatch.setattr(index_translate.network_clients, "external_async_client", external)
        config = resolve_llm_config(
            RuntimeResolutionInput(
                translation=TranslationRuntimeIntent(
                    model="index_translate_35b", connection="public_api"
                )
            )
        )
        assert [attempt.start_after_ms for attempt in config.attempts] == [0, 1300, 2000]
        provider = create_llm_provider_from_resolved_config(config, secrets=ForbiddenSecrets())
        race = provider.inner
        assert isinstance(race, FallbackRacingLLMProvider)
        if verified:
            race._route_state.verified_at = 0.0
        delay = ManualDelay()
        race.sleeper = delay.sleep
        race.clock = lambda: delay.now
        return provider, delay, clients

    return build


def _kwargs():
    return {
        "utterance_id": uuid4(),
        "text": "Synthetic hello.",
        "system_prompt": "Unchanged rendered prompt",
        "source_language": "en",
        "target_language": "es",
    }


def _model(request):
    return json.loads(request.content)["model"]


async def _until(condition):
    async with asyncio.timeout(1):
        while not condition():
            await asyncio.sleep(0.001)


def _success(text="Hola."):
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": text},
                }
            ]
        },
    )


async def test_35b_wins_the_race_when_it_answers_shortly_after_9b(build_provider):
    release_35b = asyncio.Event()
    answered_9b = asyncio.Event()

    async def handler(request):
        if _model(request) == MODEL_35B:
            await release_35b.wait()
        else:
            answered_9b.set()
        return _success(_model(request))

    provider, delay, clients = build_provider(handler, verified=False)
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await asyncio.wait_for(answered_9b.wait(), 1)
        await delay.advance_to(0.79)
        assert not task.done()
        release_35b.set()
        assert (await asyncio.wait_for(task, 1)).text == MODEL_35B
        assert provider.inner.active_route_name == "index_35b"
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_35b_error_during_the_race_releases_the_9b_answer(build_provider):
    async def handler(request):
        return httpx.Response(504) if _model(request) == MODEL_35B else _success("From 9B")

    provider, delay, clients = build_provider(handler, verified=False)
    try:
        result = await asyncio.wait_for(provider.translate(**_kwargs()), 1)
        assert result.text == "From 9B"
        assert delay.now == 0.0
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_one_slow_answer_does_not_move_later_requests_off_35b(build_provider):
    sent = []
    stalled = True

    async def handler(request):
        model = _model(request)
        sent.append(model)
        if model == MODEL_35B and stalled:
            await asyncio.Event().wait()
        return _success(model)

    provider, delay, clients = build_provider(handler)
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await asyncio.wait_for(delay.scheduled.wait(), 1)
        await delay.advance_to(1.3)
        await _until(lambda: len(sent) == 2)
        await delay.advance_to(2.0)
        assert (await asyncio.wait_for(task, 1)).text == MODEL_9B

        stalled = False
        sent.clear()
        assert (await asyncio.wait_for(provider.translate(**_kwargs()), 1)).text == MODEL_35B
        await asyncio.sleep(0.05)
        sent.clear()
        assert (await asyncio.wait_for(provider.translate(**_kwargs()), 1)).text == MODEL_35B
        assert sent == [MODEL_35B]
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_healthy_check_sends_the_first_request_to_35b_alone(build_provider):
    sent = []

    async def handler(request):
        sent.append(_model(request))
        return _success(_model(request))

    provider, delay, clients = build_provider(handler, verified=False)
    race = provider.inner
    try:
        await apply_llm_connection_mode(provider, "standby")
        assert sent == []
        await apply_llm_connection_mode(provider, "active")
        await _until(lambda: race._route_state.verified_at is not None)
        assert sent == [MODEL_35B]
        assert (await asyncio.wait_for(provider.translate(**_kwargs()), 1)).text == MODEL_35B
        await apply_llm_connection_mode(provider, "active")
        await asyncio.sleep(0.02)
        assert sent == [MODEL_35B, MODEL_35B]
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


@pytest.mark.parametrize("check_ended", [True, False])
async def test_failed_or_pending_check_asks_both_models(build_provider, check_ended):
    sent = []

    async def handler(request):
        model = _model(request)
        sent.append(model)
        if model == MODEL_35B:
            await asyncio.Event().wait()
        return _success(model)

    provider, delay, clients = build_provider(handler, verified=False)
    race = provider.inner
    try:
        await apply_llm_connection_mode(provider, "active")
        await _until(lambda: sent == [MODEL_35B])
        if check_ended:
            await delay.advance_to(2.0)
            await _until(lambda: not race._route_state.checking)
        task = asyncio.create_task(provider.translate(**_kwargs()))
        await _until(lambda: len(sent) == 3)
        assert sorted(sent) == [MODEL_35B, MODEL_35B, MODEL_9B]
        await delay.advance_to(delay.now + 0.8)
        assert (await asyncio.wait_for(task, 1)).text == MODEL_9B
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_an_old_35b_verdict_is_not_trusted_after_ten_minutes(build_provider):
    sent = []

    async def handler(request):
        sent.append(_model(request))
        return _success(_model(request))

    provider, delay, clients = build_provider(handler)
    try:
        await delay.advance_to(599)
        await asyncio.wait_for(provider.translate(**_kwargs()), 1)
        await delay.advance_to(1198)
        await asyncio.wait_for(provider.translate(**_kwargs()), 1)
        assert sent == [MODEL_35B, MODEL_35B]
        sent.clear()
        await delay.advance_to(1798)
        await asyncio.wait_for(provider.translate(**_kwargs()), 1)
        await _until(lambda: len(sent) == 2)
        assert sorted(sent) == [MODEL_35B, MODEL_9B]
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_cancelled_first_request_leaves_the_check_to_the_next_one(build_provider):
    sent = []
    release = asyncio.Event()

    async def handler(request):
        sent.append(_model(request))
        await release.wait()
        return _success(_model(request))

    provider, delay, clients = build_provider(handler, verified=False)
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await _until(lambda: len(sent) == 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        sent.clear()
        release.set()
        await asyncio.wait_for(provider.translate(**_kwargs()), 1)
        await _until(lambda: provider.inner.active_route_name == "index_35b")
        assert sorted(sent) == [MODEL_35B, MODEL_9B]
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_35b_error_is_answered_by_9b_at_once(build_provider):
    sent = []

    async def handler(request):
        sent.append((delay.now, _model(request)))
        return httpx.Response(504) if _model(request) == MODEL_35B else _success("From 9B")

    provider, delay, clients = build_provider(handler)
    try:
        result = await asyncio.wait_for(provider.translate(**_kwargs()), 1)
        assert result.text == "From 9B"
        await delay.advance_to(50)
        assert sent == [(0.0, MODEL_35B), (0.0, MODEL_9B)]
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_both_models_failing_reports_every_attempt(build_provider):
    sent = []
    backup_sent = asyncio.Event()

    async def handler(request):
        sent.append((delay.now, _model(request)))
        if _model(request) == MODEL_9B:
            backup_sent.set()
        return httpx.Response(503)

    provider, delay, clients = build_provider(handler)
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await asyncio.wait_for(backup_sent.wait(), 1)
        await delay.advance_to(1.3)
        with pytest.raises(LLMProviderRaceError) as failure:
            await asyncio.wait_for(task, 1)
        assert len(failure.value.errors) == 3
        for error in failure.value.errors:
            assert isinstance(error, IndexServiceUnavailableError)
            assert error.reason == "http_status"
            assert error.status_code == 503
        await delay.advance_to(50)
        assert sent == [(0.0, MODEL_35B), (0.0, MODEL_9B), (1.3, MODEL_35B)]
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_rejected_input_is_not_sent_to_9b(build_provider):
    sent = []
    primary_sent = asyncio.Event()

    async def handler(request):
        sent.append(_model(request))
        primary_sent.set()
        return httpx.Response(413)

    provider, delay, clients = build_provider(handler)
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await asyncio.wait_for(primary_sent.wait(), 1)
        await asyncio.wait_for(delay.scheduled.wait(), 1)
        await delay.advance_to(1.3)
        with pytest.raises(LLMProviderRaceError):
            await asyncio.wait_for(task, 1)
        await delay.advance_to(50)
        assert sent == [MODEL_35B, MODEL_35B]
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


@pytest.mark.parametrize("recovered", [True, False])
async def test_second_failure_moves_to_9b_until_a_live_request_finds_35b_answering(
    build_provider, recovered
):
    sent = []
    stalled = True

    async def handler(request):
        model = _model(request)
        sent.append((delay.now, model))
        if model == MODEL_35B and stalled:
            await asyncio.Event().wait()
        return _success(model)

    async def translate():
        return (await asyncio.wait_for(provider.translate(**_kwargs()), 1)).text

    provider, delay, clients = build_provider(handler)
    race = provider.inner
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await asyncio.wait_for(delay.scheduled.wait(), 1)
        await delay.advance_to(1.3)
        await _until(lambda: len(sent) == 2)
        await delay.advance_to(1.999)
        assert not task.done()
        await delay.advance_to(2.0)
        assert (await asyncio.wait_for(task, 1)).text == MODEL_9B
        assert sent == [(0.0, MODEL_35B), (1.3, MODEL_35B), (2.0, MODEL_9B)]

        sent.clear()
        task = asyncio.create_task(provider.translate(**_kwargs()))
        await _until(lambda: len(sent) == 2)
        assert sorted(sent) == [(2.0, MODEL_35B), (2.0, MODEL_9B)]
        await delay.advance_to(2.8)
        assert (await asyncio.wait_for(task, 1)).text == MODEL_9B
        await delay.advance_to(4.0)
        await _until(lambda: not race._route_state.probe_in_flight)

        sent.clear()
        await delay.advance_to(603.9)
        assert await translate() == MODEL_9B
        assert sent == [(603.9, MODEL_9B)]

        sent.clear()
        stalled = not recovered
        await delay.advance_to(604.1)
        task = asyncio.create_task(provider.translate(**_kwargs()))
        await _until(lambda: len(sent) == 2)
        assert sorted(sent) == [(604.1, MODEL_35B), (604.1, MODEL_9B)]
        expected = MODEL_35B if recovered else MODEL_9B
        if not recovered:
            await delay.advance_to(605.0)
        assert (await asyncio.wait_for(task, 1)).text == expected
        await delay.advance_to(606.2)
        await _until(lambda: not race._route_state.probe_in_flight)

        sent.clear()
        assert await translate() == expected
        assert sent == [(606.2, expected)]
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


def _on_9b_only(provider):
    state = provider.inner._route_state
    state.active_index = 1
    state.failures = 2
    state.backup_answered = True
    state.next_probe_at = 600.0


async def test_35b_is_asked_again_at_once_when_9b_never_answered(build_provider):
    sent = []
    down = {MODEL_35B, MODEL_9B}

    async def handler(request):
        model = _model(request)
        sent.append(model)
        return httpx.Response(503) if model in down else _success(model)

    provider, delay, clients = build_provider(handler)
    try:
        for start in (0.0, 10.0, 20.0):
            await delay.advance_to(start)
            sent.clear()
            task = asyncio.create_task(provider.translate(**_kwargs()))
            await _until(lambda: set(sent) == {MODEL_35B, MODEL_9B})
            await asyncio.sleep(0.05)
            await delay.advance_to(start + 1.3)
            await delay.advance_to(start + 2.0)
            with pytest.raises(LLMProviderRaceError):
                await asyncio.wait_for(task, 1)

        down.remove(MODEL_35B)
        assert (await asyncio.wait_for(provider.translate(**_kwargs()), 1)).text == MODEL_35B
        assert provider.inner.active_route_name == "index_35b"
        sent.clear()
        assert (await asyncio.wait_for(provider.translate(**_kwargs()), 1)).text == MODEL_35B
        assert sent == [MODEL_35B]
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


@pytest.mark.parametrize("status_code", [503, 404])
async def test_9b_failing_after_the_move_hands_the_request_back_to_35b(build_provider, status_code):
    sent = []

    async def handler(request):
        model = _model(request)
        sent.append(model)
        return httpx.Response(status_code) if model == MODEL_9B else _success(model)

    provider, delay, clients = build_provider(handler)
    _on_9b_only(provider)
    try:
        assert (await asyncio.wait_for(provider.translate(**_kwargs()), 1)).text == MODEL_35B
        assert sent == [MODEL_9B, MODEL_35B]
        assert (await asyncio.wait_for(provider.translate(**_kwargs()), 1)).text == MODEL_35B
        assert provider.inner.active_route_name == "index_35b"
        assert delay.now == 0.0
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_9b_stalling_after_the_move_brings_35b_in_after_two_seconds(build_provider):
    sent = []

    async def handler(request):
        model = _model(request)
        sent.append((delay.now, model))
        if model == MODEL_9B:
            await asyncio.Event().wait()
        return _success(model)

    provider, delay, clients = build_provider(handler)
    _on_9b_only(provider)
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await _until(lambda: len(sent) == 1)
        await delay.advance_to(1.3)
        await _until(lambda: len(sent) == 2)
        await delay.advance_to(2.0)
        assert (await asyncio.wait_for(task, 1)).text == MODEL_35B
        assert sent == [(0.0, MODEL_9B), (1.3, MODEL_9B), (2.0, MODEL_35B)]
        assert (await asyncio.wait_for(provider.translate(**_kwargs()), 1)).text == MODEL_35B
        assert delay.now == 2.0
        assert provider.inner.active_route_name == "index_35b"
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


@pytest.mark.parametrize("backup_stalls", [False, True])
async def test_slow_35b_answer_is_kept_while_9b_has_none(build_provider, backup_stalls):
    release = asyncio.Event()
    sent = []

    async def handler(request):
        model = _model(request)
        sent.append(model)
        if model == MODEL_35B:
            await release.wait()
            return _success(model)
        if backup_stalls:
            await asyncio.Event().wait()
        return httpx.Response(503)

    provider, delay, clients = build_provider(handler, verified=False)
    provider.inner._route_state.failures = 1
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await _until(lambda: len(sent) == 2)
        await delay.advance_to(1.3)
        await _until(lambda: len(sent) == 3)
        await delay.advance_to(2.0)
        await asyncio.sleep(0.05)
        assert not task.done()
        release.set()
        assert (await asyncio.wait_for(task, 1)).text == MODEL_35B
        assert sent.count(MODEL_35B) == 1
        assert (await asyncio.wait_for(provider.translate(**_kwargs()), 1)).text == MODEL_35B
        assert provider.inner.active_route_name == "index_35b"
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_late_9b_answer_is_used_while_35b_is_still_silent(build_provider):
    release_9b = asyncio.Event()
    sent = []

    async def handler(request):
        model = _model(request)
        sent.append(model)
        if model == MODEL_35B:
            await asyncio.Event().wait()
        await release_9b.wait()
        return _success(model)

    provider, delay, clients = build_provider(handler, verified=False)
    provider.inner._route_state.failures = 1
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await _until(lambda: len(sent) == 2)
        await delay.advance_to(2.0)
        assert not task.done()
        release_9b.set()
        assert (await asyncio.wait_for(task, 1)).text == MODEL_9B
        sent.clear()
        assert (await asyncio.wait_for(provider.translate(**_kwargs()), 1)).text == MODEL_9B
        assert sent == [MODEL_9B]
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_35b_is_retried_when_both_models_fail_the_race(build_provider):
    sent = []

    async def handler(request):
        model = _model(request)
        sent.append((delay.now, model))
        if model == MODEL_35B and delay.now >= 2.0:
            return _success(model)
        return httpx.Response(503)

    provider, delay, clients = build_provider(handler, verified=False)
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await _until(lambda: len(sent) == 2)
        await asyncio.sleep(0.05)
        await delay.advance_to(1.3)
        await _until(lambda: len(sent) == 3)
        await delay.advance_to(2.0)
        assert (await asyncio.wait_for(task, 1)).text == MODEL_35B
        assert sorted(sent) == [
            (0.0, MODEL_35B),
            (0.0, MODEL_9B),
            (1.3, MODEL_9B),
            (2.0, MODEL_35B),
        ]
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_primary_success_prevents_delayed_duplicate(build_provider):
    sent = []

    async def handler(request):
        sent.append(delay.now)
        return _success()

    provider, delay, clients = build_provider(handler)
    try:
        assert (await provider.translate(**_kwargs())).text == "Hola."
        await delay.advance_to(100)
        assert sent == [0.0]
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


@pytest.mark.parametrize("winning_branch", [0, 1])
async def test_one_invalid_branch_cannot_defeat_the_other_valid_winner(
    build_provider, winning_branch
):
    started = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]
    count = 0

    async def handler(request):
        nonlocal count
        if _model(request) == MODEL_9B:
            return httpx.Response(503)
        branch = count
        count += 1
        started[branch].set()
        await release[branch].wait()
        return _success("Valid winner") if branch == winning_branch else httpx.Response(503)

    provider, delay, clients = build_provider(handler)
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await asyncio.wait_for(started[0].wait(), 1)
        await asyncio.wait_for(delay.scheduled.wait(), 1)
        await delay.advance_to(1.3)
        await asyncio.wait_for(started[1].wait(), 1)
        release[1 - winning_branch].set()
        await delay.advance_to(1.4)
        assert not task.done()
        release[winning_branch].set()
        assert (await asyncio.wait_for(task, 1)).text == "Valid winner"
        assert count == 2
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)


async def test_duplicate_winner_cancels_owned_primary_and_client_cleanup(build_provider):
    primary_started = asyncio.Event()
    primary_cancelled = asyncio.Event()
    count = 0

    async def handler(request):
        nonlocal count
        count += 1
        if count == 1:
            primary_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                primary_cancelled.set()
                raise
        return _success()

    provider, delay, clients = build_provider(handler)
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await asyncio.wait_for(primary_started.wait(), 1)
        await asyncio.wait_for(delay.scheduled.wait(), 1)
        await delay.advance_to(1.3)
        assert (await asyncio.wait_for(task, 1)).text == "Hola."
    finally:
        await provider.close()
    assert primary_cancelled.is_set()
    assert count == 2
    assert all(client.is_closed for client in clients)


async def test_cancellation_before_delay_never_sends_duplicate(build_provider):
    started = asyncio.Event()
    count = 0

    async def handler(request):
        nonlocal count
        count += 1
        started.set()
        await asyncio.Event().wait()

    provider, delay, clients = build_provider(handler)
    task = asyncio.create_task(provider.translate(**_kwargs()))
    try:
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await delay.advance_to(100)
        assert count == 1
    finally:
        await provider.close()
    assert all(client.is_closed for client in clients)
