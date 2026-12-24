"""This repository's own Broker and Relay on the Workers runtime, and the models behind Relay.

Relay checks every request of the core against its contract, so a core that sends anything else is
refused here as it would be in production. Only the companies behind Relay are played: the model
that sorts a question, the one that answers as Puri, and the one that reads a photo. The last two
give the answers of the recording one after another, whatever they are asked:

"puri"     a text, or {"calls": [{"name": tool, "arguments": {...}}]}
"photos"   {"blocks": [...]} in the coordinates the model is asked for, or {"error": status};
           "after" is seconds or a condition as in replay.py

Needs the Workers packages once: pnpm install --frozen-lockfile
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import http.server
import io
import json
import shutil
import subprocess
import threading
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

PHOTO_MODEL = "gpt-6-luna"
NOTICE = "[app notice] "


@dataclass
class Workers:
    process: subprocess.Popen[bytes]
    broker: int
    relay: int | None

    async def lapse(self) -> None:
        """The time runs out in which an issued key can still be received."""
        self.process.stdin.write(b"lapse\n")
        self.process.stdin.flush()
        await asyncio.to_thread(self.process.stdout.readline)


@asynccontextmanager
async def workers(vendors: int, *, relay: bool = False) -> AsyncIterator[Workers]:
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("node is not installed")
    script = Path(__file__).with_name("stand_in_broker.mjs")
    process = subprocess.Popen(
        [node, str(script), f"http://127.0.0.1:{vendors}", *(["relay"] if relay else [])],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        line = await asyncio.to_thread(process.stdout.readline)
        if not line:
            raise RuntimeError("the broker did not start; run pnpm install --frozen-lockfile")
        ports = json.loads(line)
        yield Workers(process, ports["port"], ports.get("relay"))
    finally:
        process.stdin.close()
        await asyncio.to_thread(process.wait, 20)


@dataclass
class Cloud:
    puri: list[Any]
    photos: list[Any]
    wait: Callable[[Any], None]
    sorted: list[dict[str, Any]] = field(default_factory=list)
    asked: list[dict[str, Any]] = field(default_factory=list)
    photographed: list[dict[str, Any]] = field(default_factory=list)
    own_server: str = ""
    broker: str = ""
    relay: str = ""

    async def __aenter__(self) -> Cloud:
        self._web = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        threading.Thread(target=self._web.serve_forever, daemon=True).start()
        self._workers = workers(self._web.server_port, relay=True)
        running = await self._workers.__aenter__()
        self.own_server = f"http://127.0.0.1:{self._web.server_port}/v1"
        self.broker = f"http://127.0.0.1:{running.broker}"
        self.relay = f"http://127.0.0.1:{running.relay}/v1/respond"
        return self

    async def __aexit__(self, *exc: Any) -> None:
        try:
            await self._workers.__aexit__(*exc)
        finally:
            await asyncio.to_thread(self._web.shutdown)
            self._web.server_close()

    def _handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        cloud = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                pass

            def do_POST(self) -> None:
                request = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
                if self.path.endswith("/decisions"):
                    self._answer(200, "application/json", json.dumps(cloud.sort(request)))
                    return
                own_server = self.path.endswith("/chat/completions")
                photo = own_server or request["model"] == PHOTO_MODEL
                seen, answers = (
                    (cloud.photographed, cloud.photos) if photo else (cloud.asked, cloud.puri)
                )
                seen.append(request)
                answer = answers[len(seen) - 1] if len(seen) <= len(answers) else {"error": 500}
                if isinstance(answer, Mapping):
                    cloud.wait(answer.get("after", 0.0))
                if isinstance(answer, Mapping) and "error" in answer:
                    error = json.dumps({"error": {"message": "stand-in failure"}})
                    self._answer(answer["error"], "application/json", error)
                    return
                events = completion_events if own_server else response_events
                body = "".join(
                    f"data: {json.dumps(event)}\n\n"
                    for event in events(request["model"], answer, len(seen))
                )
                self._answer(200, "text/event-stream", body)

            def _answer(self, status: int, kind: str, text: str) -> None:
                body = text.encode("utf-8")
                with contextlib.suppress(ConnectionError):
                    self.send_response(status)
                    self.send_header("content-type", kind)
                    self.send_header("content-length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

        return Handler

    def sort(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Every question is work that needs to know about the output and nothing else."""
        self.sorted.append(json.loads(request["state"]))
        answers = {name: "omit" for name in request["questions"]}
        answers.update(
            route="work", effort="medium", context_relation="new", context_output="include"
        )
        return {
            "model": request["model"],
            "answers": {
                name: {"type": "choice", "choice": choice} for name, choice in answers.items()
            },
            "usage": {"input_tokens": 1, "output_tokens": 1, "cost": 0},
        }

    def told(self) -> list[dict[str, Any]]:
        """What each request to Puri's model added to the one before, without ids and times."""
        requests: list[dict[str, Any]] = []
        before: list[Any] = []
        for request in self.asked:
            said = request["input"][1:]
            known = 0
            while known < min(len(before), len(said)) and before[known] == said[known]:
                known += 1
            requests.append(
                {
                    "tools": request["tool_choice"] == "auto",
                    **({"forgot": len(before) - known} if known < len(before) else {}),
                    "said": [told_item(item) for item in said[known:]],
                }
            )
            before = said
        return requests

    def told_photos(self) -> list[dict[str, Any]]:
        photos = []
        for request in self.photographed:
            told: dict[str, Any] = {}
            if "messages" in request:
                system, user = request["messages"]
                image, text = user["content"]
                url = image["image_url"]["url"]
                schema = request["response_format"]["json_schema"]["schema"]
                told["instructions"] = system["content"]
            else:
                image, text = request["input"][0]["content"]
                url = image["image_url"]
                schema = request["text"]["format"]["schema"]
            with Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2]))) as photo:
                told["image"] = list(photo.size)
            told["text"] = text["text"]
            told["wants"] = list(schema["properties"]["blocks"]["items"]["properties"])
            photos.append(told)
        return photos


def told_item(item: Mapping[str, Any]) -> dict[str, Any]:
    match item.get("type"):
        case "configuration_update":
            return {"effort": item["reasoning"]["effort"]}
        case "function_call":
            return {"call": item["name"], "arguments": json.loads(item["arguments"])}
        case "function_call_output":
            return {"result": told_result(json.loads(item["output"]))}
    content = item["content"]
    text = content if isinstance(content, str) else "".join(part["text"] for part in content)
    if text.startswith(NOTICE):
        kind, _, about = text.removeprefix(NOTICE).partition(" ")
        return {"notice": kind, "result": told_result(json.loads(about).get("result", {}))}
    if text.startswith('{"app_context":'):
        return {"app": told_context(json.loads(text)["app_context"])}
    return {item["role"]: text}


def told_result(result: Mapping[str, Any]) -> dict[str, Any]:
    card = result.get("confirmation") or {}
    shown = {name: result[name] for name in ("status", "code", "changes") if name in result}
    if card:
        shown["card"] = {name: card[name] for name in ("changes", "effects")}
    return shown


def told_context(context: Mapping[str, Any]) -> dict[str, Any]:
    settings = {
        name: value
        for module in context["modules"]
        for name, value in context.get(module, {}).get("settings", {}).items()
        if name != "osc.connection"
    }
    actions = context.get("core", {}).get("recent_actions", [])
    return {
        "modules": context["modules"],
        "missing": context["missing"],
        "settings": settings,
        "actions": [
            {name: action.get(name) for name in ("tool", "status", "changes")} for action in actions
        ],
    }


def completion_events(model: str, answer: Any, number: int) -> list[dict[str, Any]]:
    text = json.dumps({"blocks": answer["blocks"]}, ensure_ascii=False)
    chunk = {"id": f"chatcmpl_{number}", "object": "chat.completion.chunk", "model": model}
    return [
        {**chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
        for delta, reason in (({"role": "assistant", "content": text}, None), ({}, "stop"))
    ]


def response_events(model: str, answer: Any, number: int) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if isinstance(answer, Mapping) and "calls" in answer:
        output = [
            {
                "id": f"fc_{number}_{place}",
                "type": "function_call",
                "call_id": f"call_{number}_{place}",
                "name": call["name"],
                "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                "status": "completed",
            }
            for place, call in enumerate(answer["calls"])
        ]
    else:
        text = (
            json.dumps({"blocks": answer["blocks"]}, ensure_ascii=False)
            if isinstance(answer, Mapping)
            else answer
        )
        events.append({"type": "response.output_text.delta", "delta": text})
        output = [
            {
                "id": f"msg_{number}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ]
    response = {
        "id": f"resp_{number}",
        "object": "response",
        "status": "completed",
        "model": model,
        "output": output,
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    return [*events, {"type": "response.completed", "response": response}]
