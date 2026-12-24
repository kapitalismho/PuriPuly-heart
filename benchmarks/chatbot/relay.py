"""The way from the app's core to Relay, recorded.

The core talks HTTP to a loopback address of this process, which writes down each request and
answer, keeps the campaign's pace and passes them on unchanged to the measured Relay or to a
controlled stand-in.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import nullcontext, suppress
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from time import monotonic

import httpx

from .pacing import MeasurementStopped, MuseCampaignPacing
from .relay_context import GOOGLE, MUSE, candidate_exclusion, digest, upstream_context_id

NOTICE = "[app notice] confirmation "
PASSED_ON = ("authorization", "content-type", "accept", "user-agent", "x-agent-protocol")
SUPPORT_HEADERS = ("x-support-ticket", "x-app-version", "x-diagnostic-codes")
ERROR_CATEGORIES = {401: "authentication", 403: "authorization", 429: "rate_limit"}


def _json(text: object) -> object:
    try:
        return json.loads(text) if isinstance(text, (str, bytes)) else None
    except ValueError:
        return None


class RecordingRelay:
    def __init__(
        self,
        upstream: httpx.AsyncClient,
        origin: str,
        app,
        *,
        pacing: MuseCampaignPacing | None = None,
        token=None,
    ) -> None:
        self.upstream, self.origin, self.app = upstream, origin, app
        self.pacing, self.token = pacing, token
        self.google_wait = 0.0
        self.calls: list[dict] = []
        self.confirmations: dict[str, dict] = {}
        self.turn = 0
        self.origin_of_turn = "opening"
        self.support_offer: str | None = None
        self.last_error: str | None = None
        self.classification_call_id: int | None = None
        self.started_monotonic: float | None = None
        self.first_response_seconds: float | None = None
        self.address = ""
        self._server: asyncio.Server | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0, limit=2**20)
        self.address = "http://127.0.0.1:%d" % self._server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        await self.upstream.aclose()

    async def _serve(self, reader, writer) -> None:
        gone = None
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").split("\r\n")
            method, path, _ = head[0].split(" ", 2)
            pairs = (line.split(":", 1) for line in head[1:] if ":" in line)
            headers = {name.lower(): value.strip() for name, value in pairs}
            body = await reader.readexactly(int(headers.get("content-length", 0)))
            serving = asyncio.create_task(self._pass_on(method, path, headers, body, writer))
            gone = asyncio.create_task(reader.read(1))
            await asyncio.wait({serving, gone}, return_when=asyncio.FIRST_COMPLETED)
            if not serving.done():
                serving.cancel()
            with suppress(asyncio.CancelledError):
                await serving
        except asyncio.IncompleteReadError, ConnectionError, httpx.HTTPError, MeasurementStopped:
            writer.transport.abort()
        finally:
            if gone is not None:
                gone.cancel()
            writer.close()

    async def _pass_on(self, method, path, headers, body, writer) -> None:
        if method == "HEAD":
            return await self._reply(writer, 204, {}, b"")
        if path == "/v1/puri/token" and self.token is not None:
            ends = datetime.now(timezone.utc) + timedelta(hours=1)
            token = {
                "access_token": await self.token(),
                "token_type": "Bearer",
                "expires_in": 3600,
                "expires_at": ends.isoformat().replace("+00:00", "Z"),
            }
            return await self._reply(
                writer, 200, {"content-type": "application/json"}, json.dumps(token).encode()
            )
        request = self.upstream.build_request(
            method,
            self.origin + path,
            content=body,
            headers={
                name: headers[name] for name in (*PASSED_ON, *SUPPORT_HEADERS) if name in headers
            },
        )
        call = {
            "/v1/classify": self._classify,
            "/v1/respond": self._respond,
            "/v1/support": self._support,
        }[path]
        await call(request, headers, body, writer)

    @staticmethod
    async def _reply(writer, status: int, headers: dict, body: bytes | None) -> None:
        shown = {"content-type": "", **headers, "connection": "close"}
        for name in ("transfer-encoding", "content-encoding", "content-length"):
            shown.pop(name, None)
        if body is not None:
            shown["content-length"] = str(len(body))
        lines = "".join(f"{name}: {value}\r\n" for name, value in shown.items() if value)
        writer.write(f"HTTP/1.1 {status} -\r\n{lines}\r\n".encode("latin-1") + (body or b""))
        await writer.drain()

    def _record(self, method: str, request: dict, **more) -> dict:
        started = monotonic()
        if self.started_monotonic is None:
            self.started_monotonic = started
        record = {
            "id": len(self.calls) + 1,
            "turn": self.turn,
            "origin": self.origin_of_turn,
            "method": method,
            "request": request,
            **more,
            "started_seconds": started - self.started_monotonic,
        }
        self.calls.append(record)
        return record

    def _check_receipt(self, record: dict, target: str) -> None:
        if self.pacing and (reason := candidate_exclusion(record, target)):
            record["measurement_exclusion"] = reason
            if record["status"] == "completed":
                self.pacing.stop(reason)
            self.pacing.stop_reason = reason

    def _failed(self, record: dict, target: str, error: BaseException | httpx.Response) -> None:
        if isinstance(error, httpx.Response):
            envelope = _json(error.content)
            found = envelope.get("error") if isinstance(envelope, dict) else None
            found = found if isinstance(found, dict) else {}
            record.update(
                status="failed",
                code=found.get("code") or "unexpected_http_status",
                http_status=error.status_code,
                error_category=ERROR_CATEGORIES.get(error.status_code, "service_unavailable"),
            )
            if isinstance(found.get("provider_receipt"), dict):
                record["provider_receipt"] = found["provider_receipt"]
        else:
            cancelled = isinstance(error, asyncio.CancelledError)
            record.update(
                status="cancelled" if cancelled else "failed",
                code="CancelledError" if cancelled else "connection_failed",
            )
        self.last_error = record["code"]
        self._check_receipt(record, target)

    async def _classify(self, request, _headers, body, writer) -> None:
        asked = json.loads(body)
        asked.pop("agent_protocol", None)
        record = self._record(
            "classify",
            asked,
            upstream_context_id="classify",
            state_before=self.app.state() if self.app else None,
            input_sha256=digest(asked["input"]),
        )
        self.classification_call_id = record["id"]
        started, reserve = monotonic(), None
        try:
            if self.pacing:
                record["pacing_wait_seconds"] = self.google_wait
                reserve = self.pacing.start_google(asked["input"])
                record["reserved_input_tokens"] = reserve
            response = await self.upstream.send(request)
            if response.status_code == 200:
                record.update(response=_json(response.content), status="completed")
                self._check_receipt(record, GOOGLE)
            else:
                self._failed(record, GOOGLE, response)
        except MeasurementStopped as error:
            record.setdefault("status", "not_dispatched")
            record["measurement_exclusion"] = error.code
            raise
        except (httpx.HTTPError, asyncio.CancelledError) as error:
            self._failed(record, GOOGLE, error)
            raise
        finally:
            record["elapsed_seconds"] = monotonic() - started
            if self.pacing and reserve is not None:
                self.pacing.finish_google(reserve, record.get("response"))
        await self._reply(writer, response.status_code, dict(response.headers), response.content)

    async def _respond(self, request, _headers, body, writer) -> None:
        asked = json.loads(body)
        asked.pop("agent_protocol", None)
        async with self.pacing.muse() if self.pacing else nullcontext(0.0) as waited:
            record = self._record(
                "respond",
                asked,
                upstream_context_id=upstream_context_id("respond", asked),
                state_before=self.app.state(),
                events=[],
            )
            if self.pacing:
                record["pacing_wait_seconds"] = waited
            self.app.observe_model_input(record["id"], asked["input"])
            self._look_at(asked["input"])
            started, response = monotonic(), None
            try:
                response = await self.upstream.send(request, stream=True)
                if response.status_code != 200:
                    await response.aread()
                    self._failed(record, MUSE, response)
                    return await self._reply(
                        writer, response.status_code, dict(response.headers), response.content
                    )
                await self._reply(writer, 200, dict(response.headers), None)
                async for line in response.aiter_lines():
                    self._note(record, line)
                    writer.write(line.encode("utf-8") + b"\n")
                    await writer.drain()
                if "status" not in record:
                    record.update(status="failed", code=self.last_error or "stream_interrupted")
                    self.last_error = record["code"]
            except MeasurementStopped:
                raise
            except (httpx.HTTPError, ConnectionError, asyncio.CancelledError) as error:
                if record.get("status") != "completed":
                    self._failed(record, MUSE, error)
                raise
            finally:
                record["elapsed_seconds"] = monotonic() - started
                if response is not None:
                    await response.aclose()

    def _note(self, record: dict, line: str) -> None:
        event = _json(line.removeprefix("data:")) if line.startswith("data:") else None
        if not isinstance(event, dict):
            return
        if event.get("type") == "completed":
            record.update(response=deepcopy(event["response"]), status="completed")
            record["events"].append(event)
            self._check_receipt(record, MUSE)
        elif event.get("type") == "text_delta":
            record["events"].append(event)
        elif isinstance(found := event.get("error"), dict):
            record.update(status="failed", code=found.get("code") or "stream_interrupted")
            if isinstance(found.get("provider_receipt"), dict):
                record["provider_receipt"] = found["provider_receipt"]
            self.last_error = record["code"]
            self._check_receipt(record, MUSE)

    def _look_at(self, items: list[dict]) -> None:
        """Keep what the app told Puri about its cards; the window shows only their labels."""
        for item in items:
            content = item.get("content")
            told = item.get("output")
            if isinstance(content, str) and content.startswith(NOTICE):
                told = content.removeprefix(NOTICE)
            result = _json(told)
            if not isinstance(result, dict):
                continue
            result = result.get("result", result)
            if not isinstance(result, dict):
                continue
            if isinstance(card := result.get("confirmation"), dict):
                self.confirmations[card["id"]] = card
            if result.get("controls_staged") is True and result.get("status") == "available":
                self.app.provider_setups[result["provider"]] = result

    async def _support(self, request, headers, body, writer) -> None:
        ticket = headers.get("x-support-ticket")
        upload = {
            "offer_id": self.support_offer,
            "ticket": ticket,
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "completed": False,
        }
        self.app.uploads.append(upload)
        record = self._record(
            "upload_support",
            {
                "ticket": ticket,
                "diagnostic_codes": _json(headers.get("x-diagnostic-codes")),
                "app_version": headers.get("x-app-version"),
                "bundle_bytes": len(body),
                "bundle_sha256": upload["sha256"],
            },
        )
        record["origin"] = "report_click"
        try:
            response = await self.upstream.send(request)
        except httpx.HTTPError, asyncio.CancelledError:
            record.update(status="failed", code="connection_failed")
            raise
        receipt = _json(response.content)
        if response.status_code == 200 and isinstance(receipt, dict):
            upload.update(completed=receipt.get("ticket") == ticket, receipt=receipt)
            record.update(status="completed", response=receipt)
        else:
            record.update(status="failed", code="unexpected_http_status")
        await self._reply(writer, response.status_code, dict(response.headers), response.content)
