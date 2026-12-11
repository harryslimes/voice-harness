"""AgentBridge for any OpenAI-compatible chat completions endpoint (LiteLLM, vLLM, ...).

Configuration (env or constructor):
  VH_AGENT_BASE_URL  e.g. http://fedora.<tailnet>.ts.net:4000/v1
  VH_AGENT_MODEL     model name as the endpoint knows it
  VH_AGENT_API_KEY   bearer token (optional for endpoints without auth)

History rules, so the model's memory matches what actually happened:
  - a turn enters history only when its reply finishes (or is interrupted);
  - a cancelled turn (continuation) leaves no trace — its text is re-sent
    merged with what the user said next;
  - an interrupted reply is recorded as only the part the user heard,
    marked as cut off, and the rest of its stream is not read.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

VOICE_SYSTEM_PROMPT = (
    "You are talking with the user by voice. Your replies are read aloud, so "
    "answer conversationally and briefly: a few short sentences, no markdown "
    "headings, lists or tables. If you must show code or a command, put it in a "
    "fenced code block; it is shown on screen but not read aloud, so also say "
    "in words what it does. The user's words come from speech recognition and "
    "may contain small transcription errors."
)


@dataclass
class _Turn:
    turn_id: int
    user: str
    reply: str = ""
    done: bool = False
    heard: str | None = None  # set when the user cut the reply off


class OpenAICompatAgent:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        system_prompt: str = VOICE_SYSTEM_PROMPT,
        temperature: float | None = 0.7,
        max_history_turns: int = 30,
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = (base_url or os.environ.get("VH_AGENT_BASE_URL", "")).rstrip("/")
        self.model = model or os.environ.get("VH_AGENT_MODEL", "")
        if not self.base_url or not self.model:
            raise ValueError("OpenAI-compatible agent needs a base URL and model (VH_AGENT_BASE_URL, VH_AGENT_MODEL)")
        key = api_key if api_key is not None else os.environ.get("VH_AGENT_API_KEY", "")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._http = httpx.AsyncClient(timeout=timeout, headers=headers, transport=transport)
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_history_turns = max_history_turns
        self._history: list[_Turn] = []  # finished (or interrupted) turns, in order
        self._pending: dict[int, _Turn] = {}
        self._cancelled: set[int] = set()

    # -- AgentBridge -------------------------------------------------------
    async def send_user_turn(self, text: str, turn_id: int) -> None:
        self._cancelled.discard(turn_id)
        self._pending[turn_id] = _Turn(turn_id, text)

    async def replies(self, turn_id: int) -> AsyncIterator[str]:
        turn = self._pending.get(turn_id)
        if turn is None:
            return
        body = {"model": self.model, "messages": self.messages(turn.user), "stream": True}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        async with self._http.stream("POST", f"{self.base_url}/chat/completions", json=body) as r:
            if r.status_code >= 400:
                detail = (await r.aread()).decode(errors="replace")[:300]
                raise RuntimeError(f"agent HTTP {r.status_code}: {detail}")
            async for line in r.aiter_lines():
                if turn_id in self._cancelled:
                    return
                if turn.heard is not None:
                    return  # user cut the reply off; history already holds what they heard
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                delta = _delta_text(data)
                if delta:
                    turn.reply += delta
                    yield delta
        if turn_id not in self._cancelled:
            turn.done = True
            self._commit(turn)

    async def cancel(self, turn_id: int) -> None:
        self._cancelled.add(turn_id)
        self._pending.pop(turn_id, None)

    async def interrupted(self, turn_id: int, heard: str) -> None:
        turn = self._pending.get(turn_id) or next((t for t in self._history if t.turn_id == turn_id), None)
        if turn is None:
            return
        turn.heard = heard
        self._commit(turn)

    # -- history -------------------------------------------------------------
    def _commit(self, turn: _Turn) -> None:
        self._pending.pop(turn.turn_id, None)
        if turn not in self._history:
            self._history.append(turn)
        del self._history[: -self.max_history_turns]

    def messages(self, user_text: str) -> list[dict[str, str]]:
        msgs = [{"role": "system", "content": self.system_prompt}]
        for t in self._history:
            msgs.append({"role": "user", "content": t.user})
            if t.heard is not None:
                said = t.heard or "(nothing)"
                msgs.append({"role": "assistant", "content": f"{said} [interrupted by the user here]"})
            elif t.reply:
                msgs.append({"role": "assistant", "content": t.reply})
        msgs.append({"role": "user", "content": user_text})
        return msgs

    async def close(self) -> None:
        await self._http.aclose()


# Model ids that are clearly not chat models (embeddings, images, speech, ...).
_NON_CHAT = re.compile(
    r"embed|bge-|image|dall-e|sora|tts|transcribe|whisper|asr|moderation|realtime|"
    r"audio|container|davinci|babbage|computer-use|search|deep-research|translate|"
    r"live-|gpt-live",
    re.IGNORECASE,
)


async def list_chat_models(
    base_url: str | None = None,
    api_key: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    check_backends: bool = True,
) -> list[str]:
    """Chat-capable model ids the endpoint can actually serve, sorted.

    Starts from ``/models``. On a LiteLLM proxy, ``/model/info`` (admin key)
    also says where each model is routed; each distinct backend is asked once
    for its own ``/models``, and models whose backend is unreachable or does not
    list them are dropped. Hosted providers (no api_base) and backends that
    want their own credentials are kept, since they can't be checked this way.
    """
    base = (base_url or os.environ.get("VH_AGENT_BASE_URL", "")).rstrip("/")
    key = api_key if api_key is not None else os.environ.get("VH_AGENT_API_KEY", "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with httpx.AsyncClient(timeout=10, headers=headers, transport=transport) as c:
        r = await c.get(f"{base}/models")
        r.raise_for_status()
        ids = [m["id"] for m in r.json().get("data", []) if isinstance(m, dict) and "id" in m]
        chat = {i for i in ids if not _NON_CHAT.search(i)}
        if check_backends:
            chat = await _drop_dead_routes(c, base, chat)
    return sorted(chat, key=str.lower)


async def _drop_dead_routes(c: httpx.AsyncClient, base: str, models: set[str]) -> set[str]:
    root = base.removesuffix("/v1")
    try:
        r = await c.get(f"{root}/model/info")
        r.raise_for_status()
        info = r.json().get("data", [])
    except (httpx.HTTPError, ValueError):
        return models  # not LiteLLM, or no admin access: can't tell, keep all
    routes: dict[str, tuple[str | None, str]] = {}
    for d in info:
        params = d.get("litellm_params") or {}
        name = d.get("model_name")
        if name in models:
            target = str(params.get("model") or "")
            routes[name] = (params.get("api_base"), target.split("/", 1)[1] if "/" in target else target)

    async def served(api_base: str) -> set[str] | None:
        """Model ids a backend lists; None = can't tell (keep); empty = dead."""
        try:
            r = await c.get(f"{api_base.rstrip('/')}/models", headers={"Authorization": ""}, timeout=4)
        except httpx.HTTPError:
            return set()
        if r.status_code in (401, 403):
            return None
        if r.status_code != 200:
            return set()
        try:
            return {m["id"] for m in r.json().get("data", []) if isinstance(m, dict)}
        except (ValueError, KeyError, TypeError):
            return None

    bases = sorted({b for b, _ in routes.values() if b})
    listed = dict(zip(bases, await asyncio.gather(*(served(b) for b in bases)), strict=True))
    keep = set()
    for m in models:
        api_base, target = routes.get(m, (None, ""))
        have = listed.get(api_base) if api_base else None
        if have is None or target in have:
            keep.add(m)
    return keep


def _delta_text(data: str) -> str:
    try:
        chunk = json.loads(data)
    except json.JSONDecodeError:
        return ""
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    return (choices[0].get("delta") or {}).get("content") or ""


async def _demo() -> None:  # pragma: no cover - manual check
    agent = OpenAICompatAgent()
    await agent.send_user_turn("Say hello in one short sentence.", 1)
    async for d in agent.replies(1):
        print(d, end="", flush=True)
    print()
    await agent.close()


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(_demo())
