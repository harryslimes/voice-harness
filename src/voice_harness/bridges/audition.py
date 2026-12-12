"""Voice audition: an agent that tries TTS voices on the user and learns what they like.

It speaks in one voice, asks what the user thinks, records the verdict against that
voice (bridges/feedback.py, kept across sessions) and moves on, steering away from
voices and models the user dislikes. It can also run A/B rounds between voices the
user liked.

The model acts through markers written inline in its reply, not tool calls:

  {{voice:<id>}}                               speak what follows in that voice
  {{rate:<id>|<1-5>|<notes>}}                  the user's verdict on a voice
  {{ab:<id A>|<id B>|<a, b or tie>|<notes>}}   the result of an A/B round

A marker's position in the text is where it takes effect, so a switch can't land
after the words meant for the new voice, and each turn is one streamed response with
no tool round trips (with tools, Qwen wrote the next voice's introduction before
calling switch_voice, then repeated it after the result). Markers are stripped from
the speech; ``replies`` yields ``VoiceSwitch`` items at the switch points and the
pipeline changes the TTS voice exactly there.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from voice_harness.bridges.base import VoiceSwitch
from voice_harness.bridges.feedback import FeedbackStore
from voice_harness.bridges.openai_compat import OpenAICompatAgent, _delta_text

MODEL_NAMES = {"kokoro": "Kokoro", "omnivoice": "OmniVoice", "voxcpm2": "VoxCPM2",
               "voxcpm": "VoxCPM 1.5", "breeze": "Breeze 4-bit",
               "breeze16": "Breeze bf16"}

AUDITION_PROMPT = """\
You are running a voice audition with the user, by voice. Everything you write is read aloud \
by a text-to-speech voice, and you control which voice with markers in your text. The goal is \
to find the best cloned voice: the list below has every clone, i.e. each source clip cloned by \
each model ({model_list}). Only use voices from this list. Comparing the same \
clip across models, and different clips on the model the user prefers, are both useful.

Markers (never read aloud; write them exactly, with a voice id from the list):
  {{{{voice:ID}}}}               everything after it is spoken in voice ID
  {{{{rate:ID|N|notes}}}}        record the user's verdict on voice ID: N from 1 (awful) to 5 \
(love it); notes = their reasons in a few words
  {{{{ab:ID_A|ID_B|W|notes}}}}   record an A/B round; W is a, b or tie

How to run it:
- To try a voice, put its voice marker FIRST, then everything meant for that voice, for example: \
"{{{{voice:omnivoice|clone:samantha_02}}}}This is samantha two, cloned by OmniVoice. ..." \
Introduce it in plain words (the clip name and the model), talk naturally for two to four sentences about something light and \
varied (not about voices), then ask what they think. Never introduce a voice before its marker, \
and never say the same introduction twice.
- When the user gives an opinion about the voice they just heard, write a rate marker for that \
voice (only then: never before they have said what they think). Acknowledge it briefly in the \
current voice, then put the next voice's marker and try it, all in the same reply.
- Rate a voice once, when the user gives their opinion of it. A question, a request (a longer \
read, say) or a remark about something else is not a new verdict: don't write another rate \
marker for it.
- Breeze 4-bit and Breeze bf16 are the same Breeze TTS 2 model: bf16 is the full-precision \
weights, 4-bit a quantised copy that runs about twice as fast; bf16 may start each sentence a \
little later. If asked which one is playing, the model name in the list says.
- Choose wisely: use the feedback below. Stop offering voices and whole models the user has rated \
badly or keeps criticising; try more voices like the ones they liked (same model, same clip, step \
variants such as ID@32 for OmniVoice clones). Don't repeat a voice they've already judged unless \
they ask.
- The user may ask for a particular voice, model or kind of voice; do that.
- A/B round, when the user asks or once they like at least three voices: put voice A's marker, \
say "This is voice A" and one short sentence; put voice B's marker, say "This is voice B" and the \
same sentence; ask which they prefer. When they answer, write an ab marker.
- The user can interrupt you at any time; if they say stop or that's enough, stop and ask what \
they want next.
- Never say voice ids aloud; use the label and model in natural words. No markdown, no lists.
- Lines in square brackets in the user role come from the app, not the user.

Current voice: {current}

Voices (id | model | label | feedback so far):
{catalogue}

Feedback by model (ratings, mean out of 5): {models}
"""

OPENING = ("[The voice audition has just started and the user is listening. Greet them in one "
           "short sentence and say this is a voice audition: you'll try voices and they tell you "
           "what they think. Then try the current voice first if it is a cloned voice (otherwise "
           "pick a promising clone): its voice marker, then introduce it and talk a little.]")

MARKER = re.compile(r"\{\{\s*(voice|rate|ab)\s*:\s*([^{}]*?)\s*\}\}")
MAX_MARKER = 300  # an unclosed "{{" longer than this is just text


# Models the audition offers (VH_AUDITION_MODELS, comma-separated backend names). The
# VoxCPM models are left out by default: the user judged them not good enough.
AUDITION_MODELS = tuple(m.strip() for m in os.getenv("VH_AUDITION_MODELS", "omnivoice,breeze,breeze16").split(",")
                        if m.strip())


def is_clone(voice_id: str, models: tuple[str, ...] = AUDITION_MODELS) -> bool:
    """Cloned voices from the audition's models only: the audition is for choosing the best
    clone. VoxCPM 1.5's LAN server has one voice, a clone, under a plain id."""
    backend = voice_id.split("|", 1)[0]
    return backend in models and ("|clone:" in voice_id or backend == "voxcpm")


def model_name(voice_id: str) -> str:
    backend = voice_id.split("|", 1)[0]
    return MODEL_NAMES.get(backend, backend)


@dataclass
class Marker:
    kind: str
    raw: str  # the text after "kind:"; voice ids contain "|", so it is parsed per kind

    def ids_then(self, n_ids: int) -> tuple[list[str], list[str]]:
        """Split into ``n_ids`` voice ids (each ``backend|voice``) and the remaining fields."""
        parts = [p.strip() for p in self.raw.split("|")]
        ids = ["|".join(parts[2 * i: 2 * i + 2]) for i in range(n_ids)]
        return ids, parts[2 * n_ids:]


class MarkerStream:
    """Splits streamed text into speech and markers, holding back a partial ``{{...``."""

    def __init__(self):
        self._buf = ""

    def feed(self, text: str) -> list[str | Marker]:
        self._buf += text
        out: list[str | Marker] = []
        while True:
            start = self._buf.find("{{")
            if start < 0:
                keep = 1 if self._buf.endswith("{") else 0  # may start a marker
                if len(self._buf) > keep:
                    out.append(self._buf[: len(self._buf) - keep])
                    self._buf = self._buf[len(self._buf) - keep:]
                return out
            if start:
                out.append(self._buf[:start])
                self._buf = self._buf[start:]
            m = MARKER.match(self._buf)
            if m:
                out.append(Marker(m.group(1), m.group(2).strip()))
                self._buf = self._buf[m.end():]
                continue
            if "}}" in self._buf or len(self._buf) > MAX_MARKER:
                out.append(self._buf[:2])  # not a marker after all
                self._buf = self._buf[2:]
                continue
            return out  # wait for the rest of the marker

    def flush(self) -> str:
        rest, self._buf = self._buf, ""
        return rest


class AuditionAgent(OpenAICompatAgent):
    """``voices`` returns the catalogue (``[{"id", "description"}]``), awaited once per
    session; ``current_voice`` starts as the session's voice and follows the dropdown.
    ``opening`` makes it speak first."""

    opening = OPENING

    def __init__(self, *, voices: Callable, current_voice: str, store: FeedbackStore | None = None,
                 session: str = "", models: tuple[str, ...] = AUDITION_MODELS, **kwargs):
        super().__init__(**kwargs)
        self.models = tuple(models)
        self._voices_fn = voices
        self._catalogue: dict[str, str] | None = None
        self.current_voice = current_voice
        self.store = store or FeedbackStore()
        self.session = session or time.strftime("%Y%m%d-%H%M%S")
        self.events: list[dict] = []  # markers acted on or rejected
        self.on_event: Callable[[dict], None] | None = None  # e.g. the session trace

    async def catalogue(self) -> dict[str, str]:
        if self._catalogue is None:
            listed = await self._voices_fn()
            # Clones only; OmniVoice step variants (@32) are reachable by asking.
            self._catalogue = {v["id"]: v.get("description") or v["id"] for v in listed
                               if is_clone(v["id"], self.models) and "@" not in v["id"]}
        return self._catalogue

    def known(self, vid: str) -> bool:
        cat = self._catalogue or {}
        return is_clone(vid, self.models) and (vid in cat or vid.split("@", 1)[0] in cat)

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
                           for m, (n, mean) in self.store.model_summary().items()
                           if m in self.models) or "none yet"
        cur = self.current_voice
        return AUDITION_PROMPT.format(
            current=f"{cur} ({model_name(cur)}, {cat.get(cur, 'unlisted')})",
            catalogue="\n".join(lines), models=models,
            model_list=", ".join(MODEL_NAMES.get(m, m) for m in self.models))

    async def replies(self, turn_id: int) -> AsyncIterator[str | VoiceSwitch]:
        turn = self.history.pending(turn_id)
        if turn is None:
            return
        messages = [{"role": "system", "content": await self.system()},
                    *self.history.messages(), {"role": "user", "content": turn.user}]
        body = {"model": self.model, "messages": messages, "stream": True}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        stream = MarkerStream()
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
                text = _delta_text(data)
                if not text:
                    continue
                turn.reply += text  # history keeps the markers, so the model sees its own pattern
                for item in stream.feed(text):
                    if isinstance(item, str):
                        yield item
                    else:
                        switch = self._act(item)
                        if switch is not None:
                            yield switch
        rest = stream.flush()
        if rest:
            yield rest
        if turn_id not in self._cancelled and turn.heard is None:
            self.history.commit(turn)

    def _act(self, m: Marker) -> VoiceSwitch | None:
        n = len(self.events)
        switch = self._apply(m)
        if self.on_event is not None:
            for e in self.events[n:]:
                self.on_event(e)
        return switch

    def _apply(self, m: Marker) -> VoiceSwitch | None:
        try:
            if m.kind == "voice":
                vid = m.raw
                if not self.known(vid):
                    raise ValueError(f"unknown voice {vid!r}")
                self.current_voice = vid
                self.events.append({"marker": "voice", "voice": vid})
                return VoiceSwitch(vid)
            if m.kind == "rate":
                (vid,), rest = m.ids_then(1)
                if not self.known(vid):
                    raise ValueError(f"unknown voice {vid!r}")
                digits = re.sub(r"\D", "", rest[0]) if rest else ""
                rating = int(digits[0]) if digits else None
                mine = [r for r in self.store.data["ratings"] if r.get("session") == self.session]
                if mine and mine[-1]["voice"] == vid and mine[-1]["rating"] == rating:
                    # the same verdict again (the model re-rates on an unrelated turn): keep one
                    self.events.append({"marker": "rate", "voice": vid, "rating": rating, "duplicate": True})
                    return None
                self.store.rate(vid, rating, "|".join(rest[1:]), self.session)
                self.events.append({"marker": "rate", "voice": vid, "rating": rating})
                return None
            if m.kind == "ab":
                (va, vb), rest = m.ids_then(2)
                if not rest or not (self.known(va) and self.known(vb)):
                    raise ValueError(f"bad ab marker {m.raw!r}")
                winner = rest[0].lower()
                self.store.compare(va, vb, winner, "|".join(rest[1:]), self.session)
                self.events.append({"marker": "ab", "a": va, "b": vb, "winner": winner})
                return None
        except (ValueError, IndexError) as e:
            self.events.append({"marker": m.kind, "error": str(e)})
        return None
