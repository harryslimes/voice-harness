"""OpenAI Realtime serializer: event translation both ways."""

import base64
import json

from pipecat.frames.frames import (
    InputAudioRawFrame,
    InputTransportMessageFrame,
    OutputAudioRawFrame,
    OutputTransportMessageUrgentFrame,
)

from voice_harness.web.realtime import RealtimeSerializer


def make(beta=False):
    sent, sessions = [], []

    async def send(text):
        sent.append(json.loads(text))

    s = RealtimeSerializer(model="m", voice="breeze|clone:her", send=send, beta=beta, on_session=sessions.append)
    return s, sent, sessions


def trace(ev, **f):
    return OutputTransportMessageUrgentFrame(message={"type": "trace", "event": {"ev": ev, **f}})


async def emit(s, sent, frame):
    last = await s.serialize(frame)
    if last:
        sent.append(json.loads(last))


async def test_session_update_sets_voice_and_instructions():
    s, sent, sessions = make()
    assert json.loads(s.session_created())["type"] == "session.created"
    frame = await s.deserialize(json.dumps({"type": "session.update", "session": {
        "instructions": "Be brief.", "audio": {"output": {"voice": "omnivoice|clone:x"}}}}))
    assert isinstance(frame, InputTransportMessageFrame) and frame.message["voice"] == "omnivoice|clone:x"
    assert sent[-1]["type"] == "session.updated" and sessions[-1]["instructions"] == "Be brief."


async def test_audio_in_is_resampled_to_16k():
    s, _, _ = make()
    pcm = b"\x00\x01" * 2400  # 100 ms at 24 kHz
    frame = await s.deserialize(json.dumps({"type": "input_audio_buffer.append",
                                            "audio": base64.b64encode(pcm).decode()}))
    assert isinstance(frame, InputAudioRawFrame) and frame.sample_rate == 16000


async def test_a_turn_produces_the_realtime_event_sequence():
    s, sent, _ = make()
    # the agent's text usually finishes (reply_end) before the first audio is out
    for f in (trace("vad_start"), trace("vad_stop"), trace("bridge_send", text="hello"),
              trace("reply_end", text="Hi there."), trace("tts_text", text="Hi there."),
              OutputAudioRawFrame(audio=b"\x00\x00" * 480, sample_rate=24000, num_channels=1),
              trace("bot_stopped")):
        await emit(s, sent, f)
    types = [e["type"] for e in sent]
    assert types[:2] == ["input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped"]
    assert "conversation.item.input_audio_transcription.completed" in types
    i = types.index("response.created")
    assert types[i:i + 4] == ["response.created", "response.output_item.added", "response.content_part.added",
                              "response.output_audio_transcript.delta"]
    assert "response.output_audio.delta" in types and types[-1] == "response.done"
    assert sent[-1]["response"]["status"] == "completed"
    assert sent[-1]["response"]["output"][0]["content"][0]["transcript"] == "Hi there."


async def test_barge_in_cancels_and_beta_names():
    s, sent, _ = make(beta=True)
    await emit(s, sent, OutputAudioRawFrame(audio=b"\x00\x00" * 480, sample_rate=24000, num_channels=1))
    await emit(s, sent, trace("barge_in"))
    types = [e["type"] for e in sent]
    assert "response.audio.delta" in types and "input_audio_buffer.speech_started" in types
    assert sent[-1]["type"] == "response.done" and sent[-1]["response"]["status"] == "cancelled"


async def test_send_lead_runs_ahead_then_paces():
    import time
    from types import SimpleNamespace

    from voice_harness.web.realtime import add_send_lead

    out = SimpleNamespace(_send_interval=0.02)
    add_send_lead(out, lead_s=0.2)
    t0 = time.monotonic()
    for _ in range(10):  # 0.2 s of audio: inside the lead, no waiting
        await out._write_audio_sleep()
    assert time.monotonic() - t0 < 0.05
    for _ in range(10):  # the next 0.2 s is paced at real time
        await out._write_audio_sleep()
    assert 0.15 < time.monotonic() - t0 < 0.35


async def test_mic_is_recorded_for_phantom_turn_forensics(tmp_path):
    import wave

    async def send(text):
        pass

    path = tmp_path / "s.mic.wav"
    s = RealtimeSerializer(model="m", voice="v", send=send, record_mic=path)
    pcm = b"\x00\x01" * 2400  # 100 ms at 24 kHz
    for _ in range(3):
        await s.deserialize(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}))
    s.close()
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and 0.25 < w.getnframes() / 16000 <= 0.3


async def test_partials_become_append_only_deltas_of_agreed_words():
    s, sent, _ = make()
    await emit(s, sent, trace("vad_start"))
    item = sent[-1]["item_id"]
    for text in ["I want", "I want to", "I want to switch the", "I want to switch the model and",
                 "I want to swap the model and do it"]:  # the last one revises "switch"
        await emit(s, sent, trace("stt_partial", text=text))
    deltas = [e for e in sent if e["type"] == "conversation.item.input_audio_transcription.delta"]
    assert all(d["item_id"] == item for d in deltas)
    # "switch" was sent before being revised; "do it" was seen once only
    assert "".join(d["delta"] for d in deltas) == "I want to switch the model and"
    await emit(s, sent, trace("bridge_send", turn=1, text="I want to swap the model and do it"))
    done = [e for e in sent if e["type"] == "conversation.item.input_audio_transcription.completed"]
    assert done[-1]["item_id"] == item and done[-1]["transcript"] == "I want to swap the model and do it"


async def test_partials_keep_coming_after_a_pause_revises_earlier_words():
    # trace 20261212-151205: after a pause the re-transcription changed "Hmm" to "Mm"
    # (and flipped between them, and the commas): deltas stopped for the rest of the turn.
    s, sent, _ = make()
    await emit(s, sent, trace("vad_start"))
    item = sent[-1]["item_id"]
    for text in ["Hmm, so what I do...", "Hmm, so what I did was I", "Hmm, so what I did was I said stop",
                 "Hmm, so what I did was I said stop quick"]:
        await emit(s, sent, trace("stt_partial", text=text))
    await emit(s, sent, trace("vad_stop"))
    await emit(s, sent, trace("vad_start"))  # same turn: speech_stopped / speech_started, same item
    for text in ["Mm, so what I did was I said stop quick question and it did",
                 "Mm, so, what I did was, I said stop quick question, and it did stop you",
                 "Hmm, so what I did was I said stop quick question and it did stop you from talking",
                 "Mm, so, what I did was I said stop quick question, and it did stop you from talking, but"]:
        await emit(s, sent, trace("stt_partial", text=text))
    deltas = [e for e in sent if e["type"] == "conversation.item.input_audio_transcription.delta"]
    assert {d["item_id"] for d in deltas} == {item}
    assert "".join(d["delta"] for d in deltas) == \
        "Hmm, so what I did was I said stop quick question, and it did stop you from talking,"


async def test_turn_detection_in_session_update():
    s, sent, _ = make()
    created = json.loads(s.session_created())["session"]["audio"]["input"]["turn_detection"]
    assert created["type"] == "server_vad"

    async def update(td):
        return await s.deserialize(json.dumps({"type": "session.update",
                                               "session": {"audio": {"input": {"turn_detection": td}}}}))

    frame = await update(None)  # push to talk
    assert frame.message["turn_settings"]["manual"] is True
    assert sent[-1]["type"] == "session.updated" and sent[-1]["session"]["audio"]["input"]["turn_detection"] is None
    commit = await s.deserialize(json.dumps({"type": "input_audio_buffer.commit"}))
    assert commit.message == {"type": "turn_commit"}
    clear = await s.deserialize(json.dumps({"type": "input_audio_buffer.clear"}))
    assert clear.message == {"type": "turn_clear"} and sent[-1]["type"] == "input_audio_buffer.cleared"

    frame = await update({"type": "semantic_vad", "eagerness": "low"})
    td = sent[-1]["session"]["audio"]["input"]["turn_detection"]
    assert frame.message["turn_settings"]["manual"] is False
    assert (td["min_silence_ms"], td["end_confidence"], td["max_silence_ms"]) == (900, 0.8, 3500)
    assert await s.deserialize(json.dumps({"type": "input_audio_buffer.commit"})) is None  # automatic again

    await update({"type": "server_vad", "silence_duration_ms": 700, "end_confidence": 0.7})
    td = sent[-1]["session"]["audio"]["input"]["turn_detection"]
    assert (td["min_silence_ms"], td["end_confidence"]) == (700, 0.7)
    await update({"type": "none"})
    assert sent[-1]["session"]["audio"]["input"]["turn_detection"] is None

    await update({"type": "semantic_vad", "eagerness": "sometimes"})
    assert any(e["type"] == "error" and e["error"]["code"] == "invalid_turn_detection" for e in sent)

    await emit(s, sent, trace("commit_ignored", reason="empty"))
    assert sent[-1]["error"]["code"] == "input_audio_buffer_commit_empty"


def test_detection_settings_in_turn_detection():
    from voice_harness.web.realtime import turn_detection_settings

    out = turn_detection_settings({"type": "server_vad", "min_volume": 0.35, "start_ms": 150,
                                   "max_silence_incomplete_ms": 7000, "vad_confidence": 0.6})
    assert out == {"manual": False, "min_volume": 0.35, "start_ms": 150,
                   "max_silence_incomplete_ms": 7000, "vad_confidence": 0.6}
