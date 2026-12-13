"""OpenAI-Realtime-compatible WebSocket: ``/v1/realtime``.

A client that speaks the OpenAI Realtime API (GA event names by default;
``?compat=beta`` for the older ``response.audio.delta`` names) gets the same
session as the browser page: our VAD + Smart Turn, Parakeet, the agent
(LiteLLM model, ``?model=``) and our TTS voices (``?voice=`` or
``session.audio.output.voice``, any id from ``GET /v1/audio/voices``).

Turn detection is always ours (server side), whatever ``turn_detection`` the
client asks for. Audio is PCM16 mono 24 kHz both ways (base64 in JSON events).

Client -> server events handled:
  session.update                  instructions are added to the agent's voice prompt;
                                  a voice id switches the voice. Answers session.updated.
  input_audio_buffer.append       microphone audio
  input_audio_buffer.clear/commit acknowledged; with turn_detection null / {"type": "none"}
      (push to talk) commit ends the user's turn and clear drops the audio since the last commit
  session.update turn_detection: patience per connection, see turn_detection_settings()
  response.cancel, conversation.item.truncate
                                  acknowledged (we detect barge-in ourselves and cut
                                  the agent's turn back to what was played)
External agent (``?agent=external``): we do not call a model. Each finished user
turn reaches the client as conversation.item.input_audio_transcription.completed
(its ``item_id`` names the turn); the client sends the reply and we speak it:
  external.reply.delta {"delta": "text", "item_id"?, "flush"?}   reply text, piece by piece;
      a sentence end followed by 150 ms without more text is spoken at once (an "On it."
      while the agent thinks); "flush": true speaks the text so far immediately
  external.reply.done  {"item_id"?}                   the reply is complete
  conversation.item.create with an assistant message  a whole reply at once
``item_id`` defaults to the turn waiting for a reply. We send back:
  external.turn.cancelled {"item_id"}            the user kept talking: drop that request,
                                                 a new transcription with the full text follows
  external.reply.interrupted {"item_id", "heard"} the user cut in; ``heard`` is what was played

Unprompted speech (no user turn needed), spoken once the session is idle:
  external.say {"text", "id"?}       -> external.say.queued {"id"}, later external.say.started {"id"}
  external.say.delta {"id", "delta"} / external.say.done {"id"}   the same, streamed
  external.say.cancelled {"id"}      the user started talking before it played (not retried)
  external.say.interrupted {"id", "heard"}  the user cut it off
  error code "turn_not_waiting"                   reply text for a turn that is no longer waiting

Speaker filter (core/speaker.py, web/speaker_api.py for enrolment):
  session.update {"speaker_filter": {"profile_id", "enabled": true, "threshold"?}}
      respond only to the enrolled speaker; {"enabled": false} or null turns it off.
      Errors: unknown_speaker_profile, invalid_speaker_filter, speaker_verification_unavailable.
  input_audio_buffer.speaker_rejected {"score", "threshold", "audio_ms"}  per segment of
      someone else's speech: not transcribed, not committed, no barge-in

Server -> client events sent:
  session.created / session.updated, error
  input_audio_buffer.speech_started / speech_stopped / committed
  conversation.item.input_audio_transcription.delta  live partials while the user speaks
      (VH_REALTIME_PARTIAL_MS, 0 = off): append-only, only words two re-transcriptions agree
      on; .completed has the final text, which may differ, so show that once it arrives
  input_audio_buffer.committed  as soon as the user's turn ends (before transcription); then
  conversation.item.created (user), conversation.item.input_audio_transcription.completed,
  or ...input_audio_transcription.failed if the turn had no usable speech (error.code: empty,
      filler, hallucination, echo, too_short, short_near_playback); "interrupted": true on it when that
      speech had already cut a reply off (external.reply.interrupted was sent)
  response.created, response.output_item.added, response.content_part.added,
  response.output_audio.delta, response.output_audio_transcript.delta,
  response.output_audio.done, response.output_audio_transcript.done,
  response.content_part.done, response.output_item.done, response.done
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import uuid
import wave
from collections.abc import Awaitable, Callable
from difflib import SequenceMatcher

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer

from voice_harness.core.stt_models import SwitchableSTT, UnknownSTTModel
from voice_harness.core.turn import LIMITS, TurnParams, describe, turn_settings

WIRE_RATE = 24000
PIPELINE_IN_RATE = 16000

# Trace events the realtime serializer needs (run_session echoes these to it).
REALTIME_EVENTS = {
    "vad_start", "vad_stop", "bridge_send", "tts_text", "bot_started", "bot_stopped",
    "reply_end", "barge_in", "reply_cancelled", "agent_error", "agent_says", "stt_partial", "commit_ignored",
    "turn_end", "stt_final", "interruption_confirmed", "stt_fallback", "speaker_rejected",
}

BETA_NAMES = {
    "response.output_audio.delta": "response.audio.delta",
    "response.output_audio.done": "response.audio.done",
    "response.output_audio_transcript.delta": "response.audio_transcript.delta",
    "response.output_audio_transcript.done": "response.audio_transcript.done",
}


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


EAGERNESS = {"high": "snappy", "medium": "normal", "auto": "normal", "low": "patient"}


def _norm(word: str) -> str:
    return "".join(c for c in word.lower().replace("’", "'") if c.isalnum() or c == "'")


def _after(sent: list[str], words: list[str]) -> int:
    """Index in ``words`` just past the part that corresponds to ``sent`` (which the
    re-transcription may have revised: words changed, added or dropped)."""
    if not sent:
        return 0
    a_norm, b_norm = [_norm(w) for w in sent], [_norm(w) for w in words]
    blocks = [b for b in SequenceMatcher(None, a_norm, b_norm, autojunk=False).get_matching_blocks() if b.size]
    if not blocks:
        return min(len(sent), len(words))
    last = blocks[-1]
    return min(len(words), last.b + last.size + (len(sent) - (last.a + last.size)))


def turn_detection_settings(td) -> dict:
    """OpenAI turn_detection -> core.turn settings.
    None / {"type": "none"}: push to talk (turns end on input_audio_buffer.commit).
    {"type": "server_vad", "silence_duration_ms"}: minimum silence before a turn may end.
    {"type": "semantic_vad", "eagerness": high|medium|auto|low}: snappy|normal|normal|patient.
    Our additions, in either: "patience" (snappy|normal|patient), "min_silence_ms",
    "max_silence_ms", "end_confidence", "max_silence_incomplete_ms", "min_volume",
    "vad_confidence", "start_ms" (core/turn.py LIMITS)."""
    if td is None:
        return {"manual": True}
    if not isinstance(td, dict):
        raise TypeError("turn_detection must be an object or null")
    kind = td.get("type") or "server_vad"
    if kind == "none":
        return {"manual": True}
    if kind not in ("server_vad", "semantic_vad"):
        raise ValueError(f"unsupported turn_detection type {kind!r}")
    out: dict = {"manual": False}
    if kind == "semantic_vad" and td.get("eagerness") is not None:
        if td["eagerness"] not in EAGERNESS:
            raise ValueError("eagerness must be low, medium, high or auto")
        out["patience"] = EAGERNESS[td["eagerness"]]
    if td.get("patience") is not None:
        out["patience"] = td["patience"]
    if td.get("silence_duration_ms") is not None:
        out["min_silence_ms"] = td["silence_duration_ms"]
    for k in LIMITS:
        if td.get(k) is not None:
            out[k] = td[k]
    return out


class RealtimeSerializer(FrameSerializer):
    """Translates between OpenAI Realtime events and the pipeline's frames.

    on_session(session_dict) is called after each session.update so the server can
    apply instructions to the agent."""

    def __init__(self, *, model: str, voice: str, send: Callable[[str], Awaitable[None]],
                 beta: bool = False, on_session: Callable[[dict], None] | None = None,
                 external=None, record_mic=None, turn_params: TurnParams | None = None,
                 stt: SwitchableSTT | None = None, speaker=None):
        super().__init__()
        self._speaker = speaker  # web.speaker_api.SpeakerService: session.update speaker_filter
        self._stt = stt  # the connection's speech-to-text model (session.audio.input.transcription)
        self.turn_params = turn_params or TurnParams()  # patience / push to talk, as in effect
        # The mic as we received it (16 kHz), next to the trace, so a phantom turn can be listened to.
        self._mic: wave.Wave_write | None = None
        if record_mic is not None:
            self._mic = wave.open(str(record_mic), "wb")  # noqa: SIM115 (closed in close())
            self._mic.setnchannels(1)
            self._mic.setsampwidth(2)
            self._mic.setframerate(PIPELINE_IN_RATE)
        self._external = external  # bridges.external.ExternalAgent in ?agent=external mode
        self._item_by_turn: dict[int, str] = {}
        self._turn_by_item: dict[str, int] = {}
        self._rejected: set[str | None] = set()
        self._send = send  # for events beyond the one the transport sends per frame
        self._beta = beta
        self._on_session = on_session
        self._resampler = create_stream_resampler()
        self.session = {
            "id": _id("sess"), "object": "realtime.session", "type": "realtime", "model": model,
            "output_modalities": ["audio"], "instructions": "",
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": WIRE_RATE},
                          "turn_detection": {"type": "server_vad"}},
                "output": {"format": {"type": "audio/pcm", "rate": WIRE_RATE}, "voice": voice},
            },
        }
        self.session["audio"]["input"]["turn_detection"] = self._turn_detection_view()
        if stt is not None:
            self.session["audio"]["input"]["transcription"] = {"model": stt.model}
        self._resp: dict | None = None  # the response being spoken
        self._user_item: str | None = None
        self._reply_done = False  # the agent's text for this turn is complete (often before audio starts)
        self._speaking_user = False
        self._audio_ms = 0  # input audio received, for audio_start_ms / audio_end_ms
        # Live partials for the user item being spoken: words two consecutive
        # partials agree on are sent as transcription.delta, never taken back.
        self._committed: set[str] = set()  # user items already sent input_audio_buffer.committed
        self._interrupting: set[str] = set()  # user items whose speech cut a reply off (confirmed)
        self._partial_item: str | None = None
        self._partial_prev: list[str] = []
        self._partial_sent: list[str] = []

    # ---- helpers -------------------------------------------------------------------------
    def _ev(self, type_: str, **fields) -> str:
        if self._beta:
            type_ = BETA_NAMES.get(type_, type_)
        return json.dumps({"type": type_, "event_id": _id("event"), **fields}, ensure_ascii=False)

    def _turn_detection_view(self) -> dict | None:
        """session.audio.input.turn_detection as in effect: None for push to talk."""
        if self.turn_params.manual:
            return None
        d = describe(self.turn_params)
        d.pop("manual")
        return {"type": "server_vad", **{k: v for k, v in d.items() if v is not None}}

    def close(self) -> None:
        if self._mic is not None:
            self._mic.close()
            self._mic = None

    def session_created(self) -> str:
        return self._ev("session.created", session=self.session)

    def _start_response(self) -> list[str]:
        rid, iid = _id("resp"), _id("item")
        self._resp = {"id": rid, "item": iid, "transcript": ""}
        item = {"id": iid, "object": "realtime.item", "type": "message", "role": "assistant",
                "status": "in_progress", "content": []}
        return [
            self._ev("response.created", response={"id": rid, "object": "realtime.response",
                                                   "status": "in_progress", "output": []}),
            self._ev("response.output_item.added", response_id=rid, output_index=0, item=item),
            self._ev("response.content_part.added", response_id=rid, item_id=iid, output_index=0,
                     content_index=0, part={"type": "audio", "transcript": ""}),
        ]

    def _finish_response(self, status: str) -> list[str]:
        r, self._resp = self._resp, None
        if r is None:
            return []
        ids = {"response_id": r["id"], "item_id": r["item"], "output_index": 0, "content_index": 0}
        part = {"type": "audio", "transcript": r["transcript"].strip()}
        item = {"id": r["item"], "object": "realtime.item", "type": "message", "role": "assistant",
                "status": "completed" if status == "completed" else "incomplete", "content": [part]}
        return [
            self._ev("response.output_audio.done", **ids),
            self._ev("response.output_audio_transcript.done", transcript=part["transcript"], **ids),
            self._ev("response.content_part.done", part=part, **ids),
            self._ev("response.output_item.done", response_id=r["id"], output_index=0, item=item),
            self._ev("response.done", response={"id": r["id"], "object": "realtime.response",
                                                "status": status, "output": [item]}),
        ]

    # ---- server -> client ----------------------------------------------------------------
    async def serialize(self, frame: Frame) -> str | bytes | None:
        out = await self._events_for(frame)
        if not out:
            return None
        for ev in out[:-1]:
            await self._send(ev)
        return out[-1]  # the transport sends the last one, and paces audio after it

    async def _events_for(self, frame: Frame) -> list[str]:
        out: list[str] = []
        if isinstance(frame, OutputAudioRawFrame):
            if self._resp is None:
                out += self._start_response()
            audio = frame.audio
            if frame.sample_rate != WIRE_RATE:
                audio = await self._resampler.resample(audio, frame.sample_rate, WIRE_RATE)
            out.append(self._ev("response.output_audio.delta", response_id=self._resp["id"],
                                item_id=self._resp["item"], output_index=0, content_index=0,
                                delta=base64.b64encode(audio).decode()))
        elif isinstance(frame, InterruptionFrame):
            out += self._cancelled()
        elif isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            msg = frame.message
            if isinstance(msg, dict) and msg.get("type") == "trace":
                out += self._on_trace(msg.get("event") or {})
        return out

    def _cancelled(self) -> list[str]:
        out = []
        if not self._speaking_user:  # the client stops playback on speech_started
            self._speaking_user = True
            out.append(self._ev("input_audio_buffer.speech_started", audio_start_ms=self._audio_ms,
                                item_id=self._next_user_item()))
        return out + self._finish_response("cancelled")

    def _next_user_item(self) -> str:
        self._user_item = self._user_item or _id("item")
        return self._user_item

    def _partial(self, text: str) -> list[str]:
        """Append-only deltas from re-transcriptions that can revise earlier words:
        send the words that this partial and the previous one agree on (local
        agreement), beyond what was already sent. .completed carries the final text.

        Re-transcribing the whole turn often revises words already sent ("Hmm" ->
        "Mm", "though," -> "though"), above all after a pause. Deltas can't take
        those back, so they are not compared again: each partial is lined up with
        what was sent, and only the words after it must agree (ignoring case and
        punctuation)."""
        item = self._next_user_item()
        if item != self._partial_item:
            self._partial_item, self._partial_prev, self._partial_sent = item, [], []
        words = text.split()
        prev, self._partial_prev = self._partial_prev, words
        sent = self._partial_sent
        cur_tail = words[_after(sent, words):]
        prev_tail = prev[_after(sent, prev):]
        new = []
        for a, b in zip(prev_tail, cur_tail):
            if _norm(a) != _norm(b):
                break
            new.append(b)
        if not new:
            return []
        delta = (" " if sent else "") + " ".join(new)
        self._partial_sent = sent + new
        return [self._ev("conversation.item.input_audio_transcription.delta", item_id=item,
                         content_index=0, delta=delta)]

    def _on_trace(self, e: dict) -> list[str]:
        ev = e.get("ev")
        if ev == "vad_start" and self._resp is None and not self._speaking_user:
            self._speaking_user = True
            return [self._ev("input_audio_buffer.speech_started", audio_start_ms=self._audio_ms,
                             item_id=self._next_user_item())]
        if ev == "barge_in":
            return self._cancelled()
        if ev == "speaker_rejected":  # someone else spoke: ignored (speaker_filter)
            return [self._ev("input_audio_buffer.speaker_rejected", score=e.get("score"),
                             threshold=e.get("threshold"), audio_ms=e.get("audio_ms"))]
        if ev == "stt_fallback":  # the chosen model failed: this connection now uses the default
            self.session["audio"]["input"]["transcription"] = {"model": e.get("model")}
            return [self._ev("error", error={
                "type": "server_error", "code": "transcription_model_failed", "param": e.get("failed"),
                "message": f"speech-to-text model {e.get('failed')} failed ({e.get('error')}); "
                           f"this connection now uses {e.get('model')}"}),
                self._ev("session.updated", session=self.session)]
        if ev == "interruption_confirmed":  # external.reply.interrupted goes out for this item's speech
            self._interrupting.add(self._next_user_item())
            return []
        if ev == "agent_says":
            self._reply_done = False
            return [self._ev("external.say.started", id=e.get("say_id"))]
        if ev == "vad_stop" and self._speaking_user:
            self._speaking_user = False
            return [self._ev("input_audio_buffer.speech_stopped", audio_end_ms=self._audio_ms,
                             item_id=self._next_user_item())]
        if ev == "commit_ignored":
            return [self._ev("error", error={
                "type": "invalid_request_error", "code": "input_audio_buffer_commit_empty",
                "message": "nothing to commit" if e.get("reason") == "empty"
                else "a turn is already being answered; commit again after it, or speak to continue it"})]
        if ev == "stt_partial":
            return self._partial(e.get("text") or "")
        if ev == "turn_end":  # the user's turn ended (before transcription): commit it now
            iid = self._next_user_item()
            out = []
            if self._speaking_user:
                self._speaking_user = False
                out.append(self._ev("input_audio_buffer.speech_stopped", audio_end_ms=self._audio_ms, item_id=iid))
            if iid not in self._committed:
                self._committed.add(iid)
                out.append(self._ev("input_audio_buffer.committed", item_id=iid, previous_item_id=None))
            return out
        if ev == "stt_final" and e.get("filtered") and not e.get("stale") and self._user_item in self._committed:
            iid, self._user_item = self._user_item, None  # nothing usable was said: this item ends here
            failed = {"item_id": iid, "content_index": 0,
                      "error": {"type": "transcription_error", "code": e["filtered"],
                                "message": "no usable speech in the turn (empty, filler, a made-up phrase, echo or too short)"}}
            if iid in self._interrupting:  # it already cut a reply off: the client may want to say sorry
                failed["interrupted"] = True
            return [self._ev("conversation.item.input_audio_transcription.failed", **failed)]
        if ev == "bridge_send":
            self._reply_done = False
            iid, self._user_item = self._next_user_item(), None
            if isinstance(e.get("turn"), int):
                self._item_by_turn[e["turn"]] = iid
                self._turn_by_item[iid] = e["turn"]
            text = e.get("text") or ""
            item = {"id": iid, "object": "realtime.item", "type": "message", "role": "user",
                    "status": "completed", "content": [{"type": "input_audio", "transcript": text}]}
            out = []
            if self._speaking_user:
                self._speaking_user = False
                out.append(self._ev("input_audio_buffer.speech_stopped", audio_end_ms=self._audio_ms, item_id=iid))
            if iid not in self._committed:
                self._committed.add(iid)
                out.append(self._ev("input_audio_buffer.committed", item_id=iid, previous_item_id=None))
            return out + [
                self._ev("conversation.item.created", previous_item_id=None, item=item),
                self._ev("conversation.item.input_audio_transcription.completed", item_id=iid,
                         content_index=0, transcript=text),
            ]
        if ev == "tts_text":
            out = [] if self._resp is not None else self._start_response()
            text = (e.get("text") or "").strip()
            if text:
                delta = (" " if self._resp["transcript"] else "") + text
                self._resp["transcript"] += delta
                out.append(self._ev("response.output_audio_transcript.delta", response_id=self._resp["id"],
                                    item_id=self._resp["item"], output_index=0, content_index=0, delta=delta))
            return out
        if ev == "reply_end":
            self._reply_done = True
            return self._finish_response("completed") if e.get("muted") else []
        if ev == "bot_stopped" and self._resp is not None and self._reply_done:
            return self._finish_response("completed")
        if ev == "reply_cancelled":
            return self._finish_response("cancelled")
        if ev == "agent_error":
            return [self._ev("error", error={"type": "server_error", "message": e.get("error", "agent error")})]
        return []

    # ---- client -> server ----------------------------------------------------------------
    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, bytes):
            return None
        try:
            msg = json.loads(data)
        except (json.JSONDecodeError, TypeError):
            await self._send(self._ev("error", error={"type": "invalid_request_error", "message": "invalid JSON"}))
            return None
        kind = msg.get("type") if isinstance(msg, dict) else None
        if kind == "input_audio_buffer.append":
            try:
                pcm = base64.b64decode(msg.get("audio") or "")
            except (ValueError, TypeError):
                return None
            pcm = pcm[: len(pcm) // 2 * 2]
            self._audio_ms += len(pcm) // 2 * 1000 // WIRE_RATE
            audio = await self._resampler.resample(pcm, WIRE_RATE, PIPELINE_IN_RATE)
            if self._mic is not None:
                self._mic.writeframes(audio)
            return InputAudioRawFrame(audio=audio, sample_rate=PIPELINE_IN_RATE, num_channels=1)
        if kind == "session.update":
            s = msg.get("session") or {}
            if isinstance(s.get("instructions"), str):
                self.session["instructions"] = s["instructions"]
            voice = (((s.get("audio") or {}).get("output") or {}).get("voice")) or s.get("voice")
            message: dict = {"type": "session_update"}
            if isinstance(voice, str) and "|" in voice:
                self.session["audio"]["output"]["voice"] = voice
                message = {"type": "set_voice", "voice": voice}
            audio_in = (s.get("audio") or {}).get("input") or {}
            td_given = "turn_detection" in audio_in or "turn_detection" in s
            if td_given:
                td = audio_in["turn_detection"] if "turn_detection" in audio_in else s["turn_detection"]
                try:
                    settings = turn_detection_settings(td)
                    self.turn_params = turn_settings(self.turn_params, settings)
                except (ValueError, TypeError) as e:
                    await self._send(self._ev("error", error={"type": "invalid_request_error",
                                                              "code": "invalid_turn_detection", "message": str(e)}))
                else:
                    message["turn_settings"] = describe(self.turn_params)
                    self.session["audio"]["input"]["turn_detection"] = self._turn_detection_view()
            # transcription model: GA session.audio.input.transcription, beta session.input_audio_transcription
            tr = audio_in["transcription"] if "transcription" in audio_in else s.get("input_audio_transcription")
            if isinstance(tr, dict) and "model" in tr and self._stt is not None:
                try:
                    self._stt.select(tr["model"])
                except UnknownSTTModel as e:
                    await self._send(self._ev("error", error={
                        "type": "invalid_request_error", "code": "unknown_transcription_model",
                        "param": "session.audio.input.transcription.model", "message": str(e)}))
                self.session["audio"]["input"]["transcription"] = {"model": self._stt.model}
            if "speaker_filter" in s:
                await self._speaker_filter(s["speaker_filter"], message)
            if self._on_session is not None:
                self._on_session(self.session)
            await self._send(self._ev("session.updated", session=self.session))
            return InputTransportMessageFrame(message=message) if len(message) > 1 else None
        if kind == "input_audio_buffer.clear":
            await self._send(self._ev("input_audio_buffer.cleared"))
            if self.turn_params.manual:
                return InputTransportMessageFrame(message={"type": "turn_clear"})
        elif kind == "conversation.item.truncate":
            await self._send(self._ev("conversation.item.truncated", item_id=msg.get("item_id"),
                                        content_index=msg.get("content_index", 0),
                                        audio_end_ms=msg.get("audio_end_ms", 0)))
        elif kind == "input_audio_buffer.commit" and self.turn_params.manual:
            return InputTransportMessageFrame(message={"type": "turn_commit"})  # push to talk: end the turn
        elif kind in ("input_audio_buffer.commit", "response.cancel", "response.create"):
            pass  # server_vad: turns are decided by our VAD + Smart Turn; barge-in is detected server side
        elif kind in ("external.reply.delta", "external.reply.done") and self._external is not None:
            await self._external_reply(msg.get("item_id"), str(msg.get("delta") or ""),
                                       done=kind == "external.reply.done", flush=bool(msg.get("flush")))
        elif kind == "conversation.item.create" and self._external is not None:
            item = msg.get("item") or {}
            text = "".join(str(c.get("text") or c.get("transcript") or "") for c in item.get("content") or []
                           if isinstance(c, dict))
            if item.get("role") != "assistant" or not text.strip():
                await self._send(self._ev("error", error={
                    "type": "invalid_request_error", "code": "unsupported",
                    "message": "only assistant text items (the reply to speak) are accepted"}))
            else:
                await self._external_reply(msg.get("item_id") or item.get("reply_to"), text, done=True)
        elif kind in ("external.say", "external.say.delta", "external.say.done") and self._external is not None:
            return await self._external_say(msg, kind)
        elif kind in ("conversation.item.create", "external.reply.delta", "external.reply.done",
                      "external.say", "external.say.delta", "external.say.done"):
            await self._send(self._ev("error", error={
                "type": "invalid_request_error", "code": "unsupported",
                "message": "text replies need ?agent=external; otherwise speak instead"}))
        return None

    async def _speaker_filter(self, spec, message: dict) -> None:
        """session.update ``speaker_filter`` {"profile_id", "enabled", "threshold"?}: respond
        only to the enrolled speaker. Others' speech is not transcribed or committed and is
        no barge-in; each such segment gets input_audio_buffer.speaker_rejected {score}."""
        from voice_harness.web.speaker_api import FilterError

        try:
            if self._speaker is None:
                raise FilterError("speaker verification is unavailable on this server",
                                  "speaker_verification_unavailable")
            flt = self._speaker.filter_for(spec)
        except FilterError as e:
            await self._send(self._ev("error", error={"type": "invalid_request_error", "code": e.code,
                                                      "param": "session.speaker_filter", "message": str(e)}))
            return
        message["speaker_filter"] = flt
        self.session["speaker_filter"] = flt.view() if flt is not None else {
            "profile_id": (spec or {}).get("profile_id") if isinstance(spec, dict) else None, "enabled": False}

    # ---- external agent ------------------------------------------------------------------
    async def _external_say(self, msg: dict, kind: str) -> Frame | None:
        """Unprompted speech: ``external.say {text, id?}`` (whole), or ``external.say.delta
        {id, delta}`` ... ``external.say.done {id}`` (streamed). Spoken once the session is
        idle; ``external.say.queued {id}`` acknowledges it, ``external.say.started {id}``
        marks it beginning (then the usual response.* events)."""
        say_id = str(msg.get("id") or "")[:100] or _id("say")
        text = str(msg.get("text") if kind == "external.say" else msg.get("delta") or "")
        done = kind != "external.say.delta"
        if kind == "external.say" and not text.strip():
            await self._send(self._ev("error", error={"type": "invalid_request_error", "code": "empty_say",
                                                      "message": "external.say needs text"}))
            return None
        created = self._external.say(say_id, text, done)
        if created is None:
            await self._send(self._ev("error", error={
                "type": "invalid_request_error", "code": "say_not_open", "id": say_id,
                "message": "that say is already finished (or was never started)"}))
            return None
        if not created:
            return None
        await self._send(self._ev("external.say.queued", id=say_id))
        return InputTransportMessageFrame(message={"type": "agent_say", "id": say_id})

    async def _external_reply(self, item_id: str | None, text: str, *, done: bool, flush: bool = False) -> None:
        turn = self._turn_by_item.get(item_id) if item_id else None
        if item_id and turn is None:
            ok = False
        else:
            ok = True
            if text or (flush and not done):
                ok = self._external.feed(text, turn, flush=flush)
            if done:
                ok = self._external.finish(turn) or (ok and bool(text))
        if not ok and item_id not in self._rejected:
            self._rejected.add(item_id)  # one error per stale turn, not one per delta
            await self._send(self._ev("error", error={
                "type": "invalid_request_error", "code": "turn_not_waiting", "item_id": item_id,
                "message": "no user turn is waiting for this reply (it was cancelled, interrupted or "
                           "already finished); wait for the next transcription"}))

    async def external_notify(self, event: str, turn_id: int, **fields) -> None:
        """ExternalAgent.notify: tell the client a turn was dropped or cut off."""
        item_id = self._item_by_turn.get(turn_id)
        if say_id := fields.get("say_id"):
            if event == "turn_cancelled":  # the user started talking before it played
                await self._send(self._ev("external.say.cancelled", id=say_id))
            elif event == "interrupted":
                await self._send(self._ev("external.say.interrupted", id=say_id, heard=fields.get("heard", "")))
            return
        if event == "turn_cancelled":
            await self._send(self._ev("external.turn.cancelled", item_id=item_id))
        elif event == "interrupted":
            await self._send(self._ev("external.reply.interrupted", item_id=item_id, heard=fields.get("heard", "")))


# Lead for Realtime output. Pipecat paces websocket audio at exactly real time
# with no head start, so any network jitter starves the client's player and it
# crackles. OpenAI's Realtime sends audio ahead and clients buffer it; we keep
# the client up to LEAD_S ahead and still pace beyond that, so barge-in only
# has that much queued audio for the client to drop (it clears on speech_started).
LEAD_S = float(os.environ.get("VH_REALTIME_LEAD_S", "1.0"))


def add_send_lead(output, lead_s: float = LEAD_S) -> None:
    """Replace a FastAPIWebsocketOutputTransport's real-time sleep with one
    that lets sends run up to `lead_s` ahead of the client's playhead."""
    state = {"play_end": 0.0}

    async def _write_audio_sleep():
        now = time.monotonic()
        state["play_end"] = max(state["play_end"], now) + output._send_interval
        wait = state["play_end"] - now - lead_s
        if wait > 0:
            await asyncio.sleep(wait)

    output._write_audio_sleep = _write_audio_sleep
