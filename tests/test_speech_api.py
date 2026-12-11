"""OpenAI-compatible /v1/audio/speech over fake TTS backends."""

import io
import wave

import httpx
import pytest
from fastapi import FastAPI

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
