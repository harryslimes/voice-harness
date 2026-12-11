"""Voice audition: an agent that tries TTS voices on the user and learns what they like.

It speaks in one voice, asks what the user thinks, records the verdict against that
voice (bridges/feedback.py, kept across sessions) and moves on, steering away from
voices and models the user dislikes. It can also run A/B rounds between voices the
user liked. Voice changes happen mid-reply: ``replies`` yields ``VoiceSwitch`` items
between text chunks and the pipeline switches the TTS voice at exactly that point.

Tools the model gets (OpenAI function calling, run in a loop within one turn):
  switch_voice(voice_id)                      speak what follows in that voice
  record_feedback(voice_id, rating, notes)    the user's verdict on a voice
  record_ab(voice_a, voice_b, winner, notes)  the result of an A/B round
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Callable

from voice_harness.bridges.base import VoiceSwitch
from voice_harness.bridges.feedback import FeedbackStore
from voice_harness.bridges.openai_compat import OpenAICompatAgent

MODEL_NAMES = {"kokoro": "Kokoro", "omnivoice": "OmniVoice", "voxcpm2": "VoxCPM2",
               "voxcpm": "VoxCPM 1.5"}
MAX_TOOL_ROUNDS = 6

AUDITION_PROMPT = """\
You are running a voice audition with the user, by voice. Your words are read aloud by a \
text-to-speech voice that you can change with the switch_voice tool. The goal is to find the \
voice the user likes best.

How to run it:
- To try a voice: call switch_voice, then (in that voice) say which voice it is in plain words, \
for example "This is the cloned voice samantha two, on OmniVoice.", then talk naturally for two \
to four sentences about something light and varied (not about voices) so they can hear it, then \
ask what they think. Keep it short.
- Only when the user gives an opinion about a voice they heard, call record_feedback for that voice \
(never before they have said what they think, and never on the opening turn), \
with a rating from 1 (awful) to 5 (love it) that matches their words, and their reasons in a few \
words. Then pick the next voice and try it.
- Choose wisely: use the feedback summary below. Stop offering voices and whole models the user \
has rated badly or keeps criticising; try more voices similar to the ones they liked (same model, \
same clip, step variants). Don't repeat a voice they've already judged unless they ask.
- The user may ask for a particular voice, model or kind of voice; do that.
- A/B round, when the user asks or once they like at least three voices: pick two liked voices \
and say the same short sentence in each, announcing "Voice A" and "Voice B" (switch_voice before \
each). Ask which they prefer, then call record_ab. Use the A/B scores to narrow down to a winner.
- The user can interrupt you at any time; if they say stop or that's enough, stop talking about \
the current voice and ask what they want next.
- Never read voice ids aloud; say the label and model in natural words. No markdown.
- Lines in square brackets in the user role come from the app, not the user.

Current voice: {current}

Voices (id | model | label | feedback):
{catalogue}

Feedback by model (ratings, mean out of 5): {models}
"""

TOOLS = [
    {"type": "function", "function": {
        "name": "switch_voice",
        "description": "Speak everything after this call in another TTS voice.",
        "parameters": {"type": "object", "properties": {
            "voice_id": {"type": "string", "description": "A voice id from the list."}},
            "required": ["voice_id"]}}},
    {"type": "function", "function": {
        "name": "record_feedback",
        "description": "Store the user's verdict on a voice they just heard.",
        "parameters": {"type": "object", "properties": {
            "voice_id": {"type": "string"},
            "rating": {"type": "integer", "minimum": 1, "maximum": 5,
                       "description": "1 awful ... 5 love it, from the user's words."},
            "notes": {"type": "string", "description": "Their reasons, in a few words."}},
            "required": ["voice_id", "rating"]}}},
    {"type": "function", "function": {
        "name": "record_ab",
        "description": "Store the result of an A/B round between two voices.",
        "parameters": {"type": "object", "properties": {
            "voice_a": {"type": "string"}, "voice_b": {"type": "string"},
            "winner": {"type": "string", "enum": ["a", "b", "tie"]},
            "notes": {"type": "string"}},
            "required": ["voice_a", "voice_b", "winner"]}}},
]


def model_name(voice_id: str) -> str:
    backend = voice_id.split("|", 1)[0]
    return MODEL_NAMES.get(backend, backend)


OPENING = ("[The voice audition session has just started and the user is listening; this "
           "line is from the app, not the user. Greet them in one short sentence, say this is a "
           "voice audition where you'll try different voices and they tell you what they think, "
           "then try the current voice first (the one the user picked); call switch_voice with "
           "its id before introducing it.]")


class AuditionAgent(OpenAICompatAgent):
    """``voices`` returns the catalogue (``[{"id", "description"}]``), awaited once per
    session; ``current_voice`` starts as the session's voice and follows the dropdown.
    ``opening`` makes it speak first."""

    opening = OPENING

    def __init__(self, *, voices: Callable, current_voice: str, store: FeedbackStore | None = None,
                 session: str = "", **kwargs):
        super().__init__(**kwargs)
        self._voices_fn = voices
        self._catalogue: dict[str, str] | None = None
        self.current_voice = current_voice
        self.store = store or FeedbackStore()
        self.session = session or time.strftime("%Y%m%d-%H%M%S")

    async def catalogue(self) -> dict[str, str]:
        if self._catalogue is None:
            listed = await self._voices_fn()
            # OmniVoice step variants (@32) are reachable by asking; keep the list short.
            self._catalogue = {v["id"]: v.get("description") or v["id"] for v in listed
                               if "@" not in v["id"]}
        return self._catalogue

    async def system(self) -> str:
        cat = await self.catalogue()
        summ = self.store.summary()
        lines = []
        for vid, label in cat.items():
            s = summ.get(vid)
            fb = ""
            if s is not None:
                bits = []
                if s.ratings:
                    bits.append(f"rated {s.mean:.1f}/5 x{s.ratings}")
                if s.ab_wins or s.ab_losses:
                    bits.append(f"A/B {s.ab_wins}-{s.ab_losses}, elo {s.elo}")
                if s.notes:
                    bits.append("notes: " + "; ".join(s.notes))
                fb = ", ".join(bits)
            lines.append(f"{vid} | {model_name(vid)} | {label} | {fb or 'not heard yet'}")
        models = ", ".join(f"{MODEL_NAMES.get(m, m)} {n} x {mean:.1f}"
                           for m, (n, mean) in self.store.model_summary().items()) or "none yet"
        cur = self.current_voice
        return AUDITION_PROMPT.format(
            current=f"{cur} ({model_name(cur)}, {cat.get(cur, 'unlisted')})",
            catalogue="\n".join(lines), models=models)

    async def replies(self, turn_id: int) -> AsyncIterator[str | VoiceSwitch]:
        turn = self.history.pending(turn_id)
        if turn is None:
            return
        messages = [{"role": "system", "content": await self.system()},
                    *self.history.messages(), {"role": "user", "content": turn.user}]
        for _ in range(MAX_TOOL_ROUNDS):
            calls: dict[int, dict] = {}
            content = ""
            body = {"model": self.model, "messages": messages, "stream": True, "tools": TOOLS}
            if self.temperature is not None:
                body["temperature"] = self.temperature
            async with self._http.stream("POST", f"{self.base_url}/chat/completions", json=body) as r:
                if r.status_code >= 400:
                    detail = (await r.aread()).decode(errors="replace")[:300]
                    raise RuntimeError(f"agent HTTP {r.status_code}: {detail}")
                async for line in r.aiter_lines():
                    if turn_id in self._cancelled or turn.heard is not None:
                        return
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    text, tool_deltas = _parse(data)
                    for d in tool_deltas:
                        c = calls.setdefault(d.get("index", 0), {"id": "", "name": "", "args": ""})
                        c["id"] = d.get("id") or c["id"]
                        fn = d.get("function") or {}
                        c["name"] += fn.get("name") or ""
                        c["args"] += fn.get("arguments") or ""
                    if text:
                        content += text
                        turn.reply += text
                        yield text
            if not calls:
                break
            ordered = [calls[i] for i in sorted(calls)]
            messages.append({"role": "assistant", "content": content or None, "tool_calls": [
                {"id": c["id"] or f"call_{i}", "type": "function",
                 "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                for i, c in enumerate(ordered)]})
            for i, c in enumerate(ordered):
                result, switch = await self._run_tool(c["name"], c["args"])
                if switch is not None:
                    yield switch
                messages.append({"role": "tool", "tool_call_id": c["id"] or f"call_{i}",
                                 "content": json.dumps(result)})
            if content and not content.endswith((" ", "\n")):
                turn.reply += " "
                yield " "  # keep sentences apart in the transcript across the switch
        if turn_id not in self._cancelled and turn.heard is None:
            self.history.commit(turn)

    async def _run_tool(self, name: str, raw: str) -> tuple[dict, VoiceSwitch | None]:
        try:
            args = json.loads(raw or "{}")
        except json.JSONDecodeError:
            return {"error": "arguments were not valid JSON"}, None
        cat = await self.catalogue()
        if name == "switch_voice":
            vid = str(args.get("voice_id", ""))
            base = vid.split("@", 1)[0]
            if vid not in cat and base not in cat:
                return {"error": f"unknown voice {vid!r}; use an id from the list"}, None
            self.current_voice = vid
            label = cat.get(vid) or cat.get(base, vid)
            return {"ok": True, "now_speaking_as": label, "model": model_name(vid)}, VoiceSwitch(vid)
        if name == "record_feedback":
            vid = str(args.get("voice_id") or self.current_voice)
            rating = args.get("rating")
            self.store.rate(vid, int(rating) if rating is not None else None,
                            str(args.get("notes", "")), self.session)
            return {"ok": True, "recorded_for": vid}, None
        if name == "record_ab":
            try:
                self.store.compare(str(args["voice_a"]), str(args["voice_b"]),
                                   str(args["winner"]), str(args.get("notes", "")), self.session)
            except (KeyError, ValueError) as e:
                return {"error": str(e)}, None
            return {"ok": True, "elo": {k: round(v) for k, v in self.store.elo().items()
                                        if k in (args["voice_a"], args["voice_b"])}}, None
        return {"error": f"unknown tool {name!r}"}, None


def _parse(data: str) -> tuple[str, list[dict]]:
    try:
        chunk = json.loads(data)
    except json.JSONDecodeError:
        return "", []
    choices = chunk.get("choices") or []
    if not choices:
        return "", []
    delta = choices[0].get("delta") or {}
    return delta.get("content") or "", delta.get("tool_calls") or []
