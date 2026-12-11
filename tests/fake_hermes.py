"""A fake Hermes gateway that replays recorded /v1/runs event streams.

Fixtures (tests/fixtures/hermes/*.jsonl) are real streams recorded with
scripts/record_hermes.py: one ``{"dt", "event"}`` per line. The fake serves
them over an httpx MockTransport as SSE, optionally paced by ``dt`` (scaled by
``speed``). At an ``approval.request`` it waits for POST .../approval; a
"deny" answer continues with ``on_deny`` (the recorded denied run) when given.
POST .../stop ends the stream with ``run.cancelled``.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path

import httpx

FIXTURES = Path(__file__).parent / "fixtures" / "hermes"


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (FIXTURES / f"{name}.jsonl").read_text().splitlines() if line]


@dataclass
class FakeHermes:
    scripts: list[list[dict]]  # one recorded stream per run, in order
    on_deny: list[dict] | None = None
    speed: float = 0.0  # 0 = as fast as possible; 1 = recorded pace
    requests: list[tuple[str, str, dict | None]] = field(default_factory=list)
    approvals: list[str] = field(default_factory=list)
    stopped: list[str] = field(default_factory=list)

    def __post_init__(self):
        self._runs: dict[str, list[dict]] = {}
        self._approval: dict[str, asyncio.Future] = {}
        self._stop: dict[str, asyncio.Event] = {}
        self._n = 0

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def bodies(self, path_suffix: str) -> list[dict]:
        return [b for m, p, b in self.requests if p.endswith(path_suffix) and b is not None]

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, path, body))
        assert request.headers["authorization"] == "Bearer test-key"
        if request.method == "POST" and path == "/v1/runs":
            run_id = f"run_{self._n}"
            self._runs[run_id] = self.scripts[self._n]
            self._stop[run_id] = asyncio.Event()
            self._n += 1
            return httpx.Response(202, json={"run_id": run_id, "status": "started"})
        run_id = path.split("/")[3]
        if path.endswith("/events"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=self._stream(run_id))
        if path.endswith("/stop"):
            self.stopped.append(run_id)
            self._stop[run_id].set()
            return httpx.Response(200, json={"run_id": run_id, "status": "stopping"})
        if path.endswith("/approval"):
            choice = body["choice"]
            self.approvals.append(choice)
            fut = self._approval.get(run_id)
            if fut is None or fut.done():
                return httpx.Response(409, json={"error": "approval_not_pending"})
            fut.set_result(choice)
            return httpx.Response(200, json={"run_id": run_id, "choice": choice, "resolved": 1})
        return httpx.Response(404)

    async def _stream(self, run_id: str):
        events = list(self._runs[run_id])
        stop = self._stop[run_id]
        last_dt = 0.0
        i = 0
        while i < len(events):
            item = events[i]
            if self.speed:
                await asyncio.sleep(max(0.0, (item["dt"] - last_dt) * self.speed))
            last_dt = item["dt"]
            if stop.is_set():
                yield _sse({"event": "run.cancelled", "run_id": run_id})
                return
            ev = dict(item["event"], run_id=run_id)
            if ev["event"] == "approval.responded":
                i += 1
                continue  # emitted below, from the real answer
            if ev["event"] == "approval.request":
                # pending before the client sees the request: it may answer at once
                fut = asyncio.get_running_loop().create_future()
                self._approval[run_id] = fut
            yield _sse(ev)
            if ev["event"] == "approval.request":
                stop_wait = asyncio.create_task(stop.wait())
                done, _ = await asyncio.wait({fut, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
                stop_wait.cancel()
                if fut not in done:
                    yield _sse({"event": "run.cancelled", "run_id": run_id})
                    return
                choice = fut.result()
                yield _sse({"event": "approval.responded", "run_id": run_id, "choice": choice, "resolved": 1})
                if choice == "deny" and self.on_deny is not None:
                    # continue as the recorded denied run did, after its approval
                    k = next(j for j, x in enumerate(self.on_deny) if x["event"]["event"] == "approval.responded")
                    events, i, last_dt = self.on_deny, k + 1, self.on_deny[k]["dt"]
                    continue
            i += 1
        yield b": stream closed\n\n"


def _sse(event: dict) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode()
