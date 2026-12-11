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
) -> list[str]:
    """Chat-capable model ids from the endpoint's /models, sorted."""
    base = (base_url or os.environ.get("VH_AGENT_BASE_URL", "")).rstrip("/")
    key = api_key if api_key is not None else os.environ.get("VH_AGENT_API_KEY", "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with httpx.AsyncClient(timeout=10, headers=headers, transport=transport) as c:
        r = await c.get(f"{base}/models")
        r.raise_for_status()
        ids = [m["id"] for m in r.json().get("data", []) if isinstance(m, dict) and "id" in m]
    return sorted({i for i in ids if not _NON_CHAT.search(i)}, key=str.lower)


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
