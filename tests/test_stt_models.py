"""Per-connection speech-to-text model choice (core/stt_models.py, Realtime session.update)."""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pipecat.frames.frames import OutputTransportMessageUrgentFrame

from voice_harness.core.stt import STTResult
from voice_harness.core.stt_models import STTModels, SwitchableSTT, UnknownSTTModel
from voice_harness.web.realtime import RealtimeSerializer


def test_models_from_env():
    m = STTModels.from_env({})
    assert list(m.models) == ["cohere-2", "parakeet-v2"] and m.default == "cohere-2"
    m = STTModels.from_env({"VH_STT_URL": "http://127.0.0.1:4224"})  # the older setting
    assert m.default == "parakeet-v2"
    m = STTModels.from_env({"VH_STT_MODELS": "cohere-2=http://h:4231, parakeet-v2-coreml=http://h:4233=Fast one",
                            "VH_STT_DEFAULT": "parakeet-v2-coreml"})
    assert m.default == "parakeet-v2-coreml" and m.models["parakeet-v2-coreml"].description == "Fast one"
    assert m.models["cohere-2"].description == "Cohere Transcribe 2 (2B)"
    with pytest.raises(ValueError):
        STTModels.from_env({"VH_STT_MODELS": "a=http://x", "VH_STT_DEFAULT": "b"})


def test_resolve():
    m = STTModels.from_env({})
    assert m.resolve(None) == m.resolve("") == m.resolve("whisper-1") == m.resolve("gpt-4o-transcribe") == "cohere-2"
    assert m.resolve("parakeet-v2") == "parakeet-v2"
    with pytest.raises(UnknownSTTModel, match="available: cohere-2, parakeet-v2"):
        m.resolve("parakeet-v9")


class Fake:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    async def transcribe(self, pcm):
        self.calls += 1
        return STTResult("", 1.0, 0, filtered="error: ConnectError: down") if self.fail else STTResult("hi", 1.0, 0)

    async def close(self):
        pass


class Trace:
    def __init__(self):
        self.events = []

    def emit(self, ev, **f):
        self.events.append({"ev": ev, **f})


async def test_a_failing_model_falls_back_to_the_default():
    tr = Trace()
    stt = SwitchableSTT(STTModels.from_env({}), "parakeet-v2", trace=tr)
    fakes = {"parakeet-v2": Fake(fail=True), "cohere-2": Fake()}
    stt._client = fakes.__getitem__
    r = await stt.transcribe(b"\0\0" * 1600)
    assert r.text == "hi" and stt.model == "cohere-2"  # the same audio, retried on the default
    assert tr.events[-1] == {"ev": "stt_fallback", "failed": "parakeet-v2", "model": "cohere-2",
                             "error": "error: ConnectError: down"}
    await stt.transcribe(b"\0\0" * 1600)
    assert fakes["parakeet-v2"].calls == 1  # stays on the default
    stt = SwitchableSTT(STTModels.from_env({}), trace=tr)  # the default failing: nothing to fall back to
    stt._client = {"cohere-2": Fake(fail=True)}.__getitem__
    assert (await stt.transcribe(b"")).filtered.startswith("error:")


async def test_session_update_chooses_the_model():
    sent = []

    async def send(text):
        sent.append(json.loads(text))

    stt = SwitchableSTT(STTModels.from_env({}), trace=Trace())
    s = RealtimeSerializer(model="m", voice="kokoro|af_heart", send=send, stt=stt)
    assert json.loads(s.session_created())["session"]["audio"]["input"]["transcription"] == {"model": "cohere-2"}
    upd = {"type": "session.update", "session": {"audio": {"input": {"transcription": {"model": "parakeet-v2"}}}}}
    await s.deserialize(json.dumps(upd))
    assert stt.model == "parakeet-v2"
    assert sent[-1]["session"]["audio"]["input"]["transcription"] == {"model": "parakeet-v2"}
    upd["session"]["audio"]["input"]["transcription"]["model"] = "nope"
    await s.deserialize(json.dumps(upd))
    err = next(e for e in sent if e["type"] == "error")
    assert err["error"]["code"] == "unknown_transcription_model" and "available: cohere-2" in err["error"]["message"]
    assert stt.model == "parakeet-v2"  # unchanged, no silent fallback
    beta = {"type": "session.update", "session": {"input_audio_transcription": {"model": "cohere-2"}}}
    await s.deserialize(json.dumps(beta))
    assert stt.model == "cohere-2"
    out = await s.serialize(OutputTransportMessageUrgentFrame(message={"type": "trace", "event": {
        "ev": "stt_fallback", "failed": "parakeet-v2", "model": "cohere-2", "error": "error: down"}}))
    assert json.loads(out)["session"]["audio"]["input"]["transcription"] == {"model": "cohere-2"}
    fail = [e for e in sent if e["type"] == "error"][-1]
    assert fail["error"]["code"] == "transcription_model_failed" and fail["error"]["param"] == "parakeet-v2"


def test_listing_endpoint(monkeypatch):
    from voice_harness.web.speech_api import add_speech_api

    async def listing(self, timeout=1.5):
        return [{"id": m.id, "object": "model", "description": m.description,
                 "default": m.id == self.default, "available": m.id == "cohere-2"} for m in self.models.values()]

    monkeypatch.setattr(STTModels, "listing", listing)
    app = FastAPI()
    add_speech_api(app, {}, "kokoro|af_heart", STTModels.from_env({}))
    body = TestClient(app).get("/v1/audio/transcription-models").json()
    assert body["object"] == "list" and body["default"] == "cohere-2"
    assert body["data"][0] == {"id": "cohere-2", "object": "model", "description": "Cohere Transcribe 2 (2B)",
                               "default": True, "available": True}
    r = TestClient(app).post("/v1/audio/transcriptions", files={"file": ("a.wav", b"x")}, data={"model": "nope"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "unknown_transcription_model"


def test_classify_drops_made_up_whole_turn_phrases_only():
    from voice_harness.core.stt import classify

    for text in ("Thanks for watching.", "Thank you for watching!", "Subscribe.",
                 "Please like and subscribe.", "Subtitles by the Amara.org community"):
        assert classify(text) == "hallucination", text
    for text in ("Thank you.", "Thanks.", "Bye.", "Thanks for watching that video with me, what next?",
                 "Should I subscribe to it?"):
        assert classify(text) is None, text
    assert classify("Um, uh.") == "filler"


def test_tts_backend_env_overrides():
    from voice_harness.core.pipeline import VoiceConfig, tts_backends_from_env

    base = VoiceConfig().tts_backends
    out = tts_backends_from_env(base, {"VH_TTS_URLS": "omnivoice=http://h:1",
                                       "VH_TTS_EXTRA": "omnivoice-torch=omnivoice@http://h:2",
                                       "VH_TTS_TITLES": "omnivoice=OmniVoice (MLX)",
                                       "VH_TTS_PROFILES": "omnivoice=omnivoice/mlx"})
    assert out["omnivoice"].url == "http://h:1" and out["omnivoice"].title == "OmniVoice (MLX)"
    assert out["omnivoice"].text_profile == "omnivoice/mlx" and out["kokoro"].text_profile == "kokoro"
    assert out["omnivoice-torch"].url == "http://h:2"
