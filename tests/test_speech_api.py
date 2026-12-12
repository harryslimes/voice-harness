"""OpenAI-compatible /v1/audio/speech over fake TTS backends."""

import io
import wave

import httpx
import pytest
from fastapi import FastAPI

from voice_harness.core.stt_models import STTModels
from voice_harness.core.tts import TTSBackend
from voice_harness.web import speech_api

PCM = b"\x01\x00" * 2400  # 0.1 s at 24 kHz


def fake_backend(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/synthesize":
        return httpx.Response(200, content=PCM)
    if request.url.path == "/tts_stream":
        return httpx.Response(200, content=PCM * 2, headers={"X-Sample-Rate": "48000"})
    return httpx.Response(404)


@pytest.fixture
def client(monkeypatch):
    real = httpx.AsyncClient
    monkeypatch.setattr(speech_api.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(fake_backend), **kw))
    app = FastAPI()
    backends = {"omnivoice": TTSBackend("omnivoice", "http://omni", "auto"),
                "breeze": TTSBackend("breeze", "http://breeze", "clone:her", kind="voxcpm")}
    speech_api.add_speech_api(app, backends, "omnivoice|auto")
    return real(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_pcm_from_synthesize_backend(client):
    r = await client.post("/v1/audio/speech", json={"input": "Hello **there**.", "voice": "omnivoice|clone:x"})
    assert r.status_code == 200 and r.content == PCM and r.headers["x-voice"] == "omnivoice|clone:x"


async def test_streaming_backend_resampled_to_24k(client):
    r = await client.post("/v1/audio/speech", json={"input": "Hi.", "voice": "breeze|clone:her"})
    assert r.status_code == 200 and len(r.content) == len(PCM)  # 48 kHz halved


async def test_wav_and_validation(client):
    r = await client.post("/v1/audio/speech", json={"input": "Hi.", "response_format": "wav"})
    with wave.open(io.BytesIO(r.content)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (24000, 1, 2)
    assert (await client.post("/v1/audio/speech", json={"input": ""})).status_code == 400
    assert (await client.post("/v1/audio/speech", json={"input": "x", "response_format": "mp3"})).status_code == 400


async def test_api_key(monkeypatch):
    monkeypatch.setenv("VH_SPEECH_API_KEY", "k")
    app = FastAPI()
    speech_api.add_speech_api(app, {"omnivoice": TTSBackend("omnivoice", "http://omni", "auto")}, "omnivoice|auto")
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")
    assert (await c.post("/v1/audio/speech", json={"input": "x"})).status_code == 401


def _webm_opus(seconds=1.0):
    """A webm/opus clip like a phone browser's MediaRecorder makes."""
    import av
    import numpy as np

    buf = io.BytesIO()
    with av.open(buf, "w", format="webm") as c:
        st = c.add_stream("libopus", rate=48000)
        st.layout = "mono"
        t = np.arange(int(48000 * seconds)) / 48000
        pcm = (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
        frame.sample_rate = 48000
        for p in st.encode(frame):
            c.mux(p)
        for p in st.encode(None):
            c.mux(p)
    return buf.getvalue()


async def test_transcription_decodes_webm(monkeypatch):
    seen = []
    real = httpx.AsyncClient

    def stt(request: httpx.Request) -> httpx.Response:
        seen.append(len(request.content))
        return httpx.Response(200, json={"text": "hello world"})

    monkeypatch.setattr(speech_api.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(stt), **kw))
    app = FastAPI()
    speech_api.add_speech_api(app, {"omnivoice": TTSBackend("omnivoice", "http://omni", "auto")}, "omnivoice|auto",
                              STTModels.from_env({"VH_STT_MODELS": "cohere-2=http://stt"}))
    c = real(transport=httpx.ASGITransport(app=app), base_url="http://t")
    r = await c.post("/v1/audio/transcriptions", files={"file": ("a.webm", _webm_opus(), "audio/webm")},
                     data={"model": "whisper-1"})
    assert r.status_code == 200 and r.json() == {"text": "hello world"}
    assert 28000 < seen[0] < 36000  # ~1 s of 16 kHz PCM16
    r = await c.post("/v1/audio/transcriptions", files={"file": ("a.webm", _webm_opus(), "audio/webm")},
                     data={"response_format": "text"})
    assert r.text == "hello world"


def test_split_quiet_cuts_long_audio():
    import numpy as np

    pcm = np.ones(16000 * 70, np.int16) * 1000
    pcm[16000 * 28: 16000 * 28 + 1600] = 0  # a pause at 28 s
    pieces = speech_api.split_quiet(pcm)
    assert len(pieces) == 3 and abs(len(pieces[0]) / 16000 - 28.05) < 0.1 and sum(map(len, pieces)) == len(pcm)


async def test_voices_grouped_by_backend_for_pickers(monkeypatch):
    async def fake_list(backends):
        return [{"id": "omnivoice|clone:samantha_02", "backend": "omnivoice", "description": "Cloned: samantha_02"},
                {"id": "omnivoice|auto", "backend": "omnivoice", "description": "Auto"},
                {"id": "kokoro|af_heart", "backend": "kokoro", "description": "Heart"}]

    monkeypatch.setattr(speech_api, "list_voices", fake_list)
    app = FastAPI()
    speech_api.add_speech_api(app, {
        "kokoro": TTSBackend("kokoro", "http://k", "af_heart", title="Kokoro"),
        "omnivoice": TTSBackend("omnivoice", "http://o", "auto", title="OmniVoice"),
        "breeze": TTSBackend("breeze", "http://b", "clone:her", kind="voxcpm", title="Breeze TTS 2 (4-bit)"),
    }, "kokoro|af_heart")
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")
    body = (await c.get("/v1/audio/voices")).json()
    assert body["default"] == "kokoro|af_heart" and len(body["voices"]) == 3  # unchanged fields
    assert body["backends"] == [
        {"id": "kokoro", "name": "Kokoro", "available": True, "default_voice": "kokoro|af_heart", "voices": 1},
        {"id": "omnivoice", "name": "OmniVoice", "available": True, "default_voice": "omnivoice|auto", "voices": 2},
        {"id": "breeze", "name": "Breeze TTS 2 (4-bit)", "available": False, "default_voice": "breeze|clone:her",
         "voices": 0},
    ]
    only = (await c.get("/v1/audio/voices", params={"backend": "omnivoice"})).json()
    assert {v["backend"] for v in only["voices"]} == {"omnivoice"} and [b["id"] for b in only["backends"]] == ["omnivoice"]
