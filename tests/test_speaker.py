"""Speaker verification: features, profiles, the HTTP API, the realtime gate.

Synthetic: a fake filter scores 220 Hz tone (fakes.tone, the "owner") high and 440 Hz
low, through the real pipeline (EnergyVAD, BurstSTT). Real: the ECAPA model on TTS
clips of three voices (tests/fixtures/speaker, scripts/make_speaker_fixtures.py).
"""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest
from fakes import RATE, run_session
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pipecat.frames.frames import InputTransportMessageFrame

from voice_harness.bridges.fake import FakeAgent
from voice_harness.core import speaker
from voice_harness.core.state import State
from voice_harness.web.speaker_api import SpeakerService, add_speaker_api

FIX = Path(__file__).parent / "fixtures" / "speaker"


def other(seconds: float, amp: float = 0.3) -> bytes:
    """Someone else: a 440 Hz tone."""
    t = np.arange(int(RATE * seconds)) / RATE
    return (np.sin(2 * np.pi * 440 * t) * amp * 32767).astype(np.int16).tobytes()


class ToneFilter:
    """SpeakerFilter stand-in: 220 Hz is the owner (score 0.8), anything else 0.05."""

    def __init__(self, threshold: float = 0.35):
        self.profile_id, self.enabled, self.threshold = "spk_test", True, threshold
        self.calls: list[int] = []

    def view(self) -> dict:
        return {"profile_id": self.profile_id, "enabled": self.enabled, "threshold": self.threshold}

    def score(self, pcm: bytes) -> float:
        self.calls.append(len(pcm) // 32)
        x = np.frombuffer(pcm, np.int16).astype(np.float32)
        spec = np.abs(np.fft.rfft(x))
        f = np.argmax(spec) * RATE / len(x)
        return 0.8 if abs(f - 220) < 30 else 0.05


async def set_filter(s, flt) -> None:
    await s.feed.ready.wait()
    await s.feed.push_frame(InputTransportMessageFrame(message={"type": "session_update", "speaker_filter": flt}))


def sends(agent: FakeAgent) -> list[tuple]:
    return [c for c in agent.calls if c[0] == "send"]


# ---- features / profiles --------------------------------------------------------------------
def test_fbank_matches_kaldi():
    ta = pytest.importorskip("torchaudio.compliance.kaldi")
    import torch

    x = (np.random.default_rng(0).standard_normal(RATE) * 3000).astype(np.float32)
    ref = ta.fbank(torch.from_numpy(x)[None], num_mel_bins=80, frame_length=25, frame_shift=10,
                   dither=0.0, sample_frequency=RATE, window_type="hamming").numpy()
    assert np.abs(speaker.fbank(x) - ref).max() < 1e-3


def test_fbank_shape():
    assert speaker.fbank(np.zeros(RATE, np.float32)).shape == (98, 80)
    assert speaker.fbank(np.zeros(100, np.float32)).shape == (0, 80)


def test_effective_threshold_lower_for_short_audio():
    assert speaker.effective_threshold(0.35, 2.0) == pytest.approx(0.35)
    assert speaker.effective_threshold(0.35, 1.0) == pytest.approx(0.35)
    assert speaker.effective_threshold(0.35, 0.5) == pytest.approx(0.25)
    assert speaker.effective_threshold(0.35, 0.1) == pytest.approx(0.25)


def test_profile_store_roundtrip(tmp_path):
    store = speaker.ProfileStore(tmp_path)
    prof = speaker.Profile("spk_" + "a" * 20, np.ones(192, np.float32), 21.0, "good", "ok")
    store.save(prof)
    got = store.get(prof.profile_id)
    assert got.quality == "good" and got.seconds == 21.0
    assert np.linalg.norm(got.centroid) == pytest.approx(1.0, abs=1e-5)
    assert store.get("../etc/passwd") is None and store.get("spk_nope") is None
    assert store.delete(prof.profile_id) and not store.delete(prof.profile_id)


class FakeEncoder:
    """Embeds by loudness only: enough for the enrolment bookkeeping."""

    def load(self):
        return None

    def embed(self, samples):
        v = np.zeros(192, np.float32)
        v[0], v[1] = 1.0, float(np.std(samples)) / 1e4
        return speaker._unit(v)

    def embed_pcm(self, pcm):
        return self.embed(speaker.pcm16_to_float(pcm))


def speechlike(seconds: float, noise: float = 30.0) -> np.ndarray:
    """Bursts of tone with gaps, over a little noise (int16 scale)."""
    rng = np.random.default_rng(1)
    t = np.arange(int(RATE * seconds)) / RATE
    x = np.sin(2 * np.pi * 180 * t) * 8000 * (np.sin(2 * np.pi * 0.7 * t) > -0.3)
    return (x + rng.standard_normal(len(t)) * noise).astype(np.float32)


def test_enroll_quality():
    enc = FakeEncoder()
    assert speaker.enroll([speechlike(30)], enc).quality == "good"
    short = speaker.enroll([speechlike(8)], enc)
    assert short.quality == "too_short" and 4 < short.seconds < 9
    two = speaker.enroll([speechlike(18), speechlike(18)], enc)  # clips add up (each ~11 s of speech)
    assert two.quality == "good" and two.clips == 2
    assert speaker.enroll([speechlike(30, noise=3000)], enc).quality == "noisy"
    assert speaker.enroll([np.zeros(RATE * 5, np.float32)], enc).seconds == 0


# ---- HTTP API -------------------------------------------------------------------------------
def wav_bytes(x: np.ndarray, rate: int = RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.clip(x, -32768, 32767).astype("<i2").tobytes())
    return buf.getvalue()


def api(tmp_path, enc=None) -> TestClient:
    app = FastAPI()
    add_speaker_api(app, SpeakerService(speaker.ProfileStore(tmp_path), enc or FakeEncoder()))
    return TestClient(app)


def test_api_profiles_and_verify(tmp_path):
    c = api(tmp_path)
    cap = c.get("/v1/capabilities").json()["speaker_verification"]
    assert cap["available"] is True and cap["min_enroll_seconds"] == 20
    r = c.post("/v1/speaker/profiles", files=[("clip", ("a.wav", wav_bytes(speechlike(15)), "audio/wav")),
                                              ("clip", ("b.wav", wav_bytes(speechlike(15)), "audio/wav"))])
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) >= {"profile_id", "seconds", "quality", "message"}
    assert body["quality"] == "good" and body["seconds"] > 20
    pid = body["profile_id"]
    assert c.get(f"/v1/speaker/profiles/{pid}").json()["profile_id"] == pid
    v = c.post("/v1/speaker/verify", data={"profile_id": pid},
               files={"clip": ("t.wav", wav_bytes(speechlike(3)), "audio/wav")}).json()
    assert set(v) == {"match", "score", "threshold"} and v["match"] is True
    assert c.delete(f"/v1/speaker/profiles/{pid}").json()["deleted"] is True
    assert c.get(f"/v1/speaker/profiles/{pid}").status_code == 404
    assert c.delete(f"/v1/speaker/profiles/{pid}").status_code == 404


def test_api_errors(tmp_path):
    c = api(tmp_path)
    assert c.post("/v1/speaker/profiles", data={"x": "1"}).json()["error"]["code"] == "missing_clip"
    bad = c.post("/v1/speaker/profiles", files={"clip": ("a.wav", b"RIFFjunk", "audio/wav")})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "bad_audio"
    silent = c.post("/v1/speaker/profiles", files={"clip": ("a.wav", wav_bytes(np.zeros(RATE * 3)), "audio/wav")})
    assert silent.status_code == 422 and silent.json()["quality"] == "too_short"
    nope = c.post("/v1/speaker/verify", data={"profile_id": "spk_" + "0" * 20},
                  files={"clip": ("t.wav", wav_bytes(speechlike(2)), "audio/wav")})
    assert nope.status_code == 404


def test_api_converts_other_rates(tmp_path):
    c = api(tmp_path)
    x16 = speechlike(25)
    direct = c.post("/v1/speaker/profiles", files={"clip": ("a.wav", wav_bytes(x16), "audio/wav")}).json()
    x48 = np.repeat(x16, 3)  # 48 kHz
    r = c.post("/v1/speaker/profiles", files={"clip": ("a.wav", wav_bytes(x48, 48000), "audio/wav")})
    assert r.status_code == 200 and abs(r.json()["seconds"] - direct["seconds"]) < 0.5


def test_api_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("VH_SPEAKER_VERIFICATION", "0")
    c = api(tmp_path)
    assert c.get("/v1/capabilities").json()["speaker_verification"]["available"] is False
    r = c.post("/v1/speaker/profiles", files={"clip": ("a.wav", wav_bytes(speechlike(25)), "audio/wav")})
    assert r.status_code == 503


# ---- realtime gate (synthetic voices) -------------------------------------------------------
async def test_other_speaker_is_ignored_when_idle():
    flt = ToneFilter()

    async def script(s):
        await set_filter(s, flt)
        await s.pause(0.3)
        await s.feed.feed(other(1.5))
        await s.pause(1.5)

    s = await run_session(script)
    assert not s.agent.calls and not s.trace.of("vad_start") and not s.trace.of("stt_final")
    rej = s.trace.of("speaker_rejected")
    assert len(rej) == 1 and rej[0]["score"] == 0.05
    assert s.tracker.state is State.IDLE


async def test_owner_turn_goes_through():
    flt = ToneFilter()

    async def script(s):
        await set_filter(s, flt)
        await s.pause(0.3)
        await s.say(1.5)
        await s.until(lambda: sends(s.agent))
        await s.until_state(State.IDLE)

    s = await run_session(script)
    assert sends(s.agent) == [("send", 1, "one")]
    acc = s.trace.of("speaker_accepted")
    assert len(acc) == 1 and acc[0]["audio_ms"] <= 1100  # decided at ~1 s, not at the segment's end
    assert not s.trace.of("speaker_rejected")
    # the replayed segment covers the speech from its start
    assert s.stt.calls[-1] >= 1500


async def test_short_owner_segment_is_checked_at_its_end():
    flt = ToneFilter()

    async def script(s):
        await set_filter(s, flt)
        await s.pause(0.3)
        await s.say(0.6)
        await s.until(lambda: sends(s.agent))
        await s.until_state(State.IDLE)

    s = await run_session(script)
    assert sends(s.agent) == [("send", 1, "one")]
    assert s.trace.of("speaker_accepted")[0]["audio_ms"] < 1000


async def test_other_speaker_in_a_pause_does_not_join_the_turn():
    flt = ToneFilter()

    async def script(s):
        await set_filter(s, flt)
        await s.say(1.2)
        await s.pause(0.25)
        await s.feed.feed(other(1.2))  # someone talks over the pause
        await s.until(lambda: sends(s.agent))
        await s.until_state(State.IDLE)

    from fakes import ScriptedSmartTurn

    s = await run_session(script, smart_turn=ScriptedSmartTurn([False]))
    assert sends(s.agent) == [("send", 1, "one")]  # the other voice's burst is not in the turn
    assert len(s.trace.of("speaker_rejected")) == 1


async def test_other_speaker_does_not_barge_in():
    flt = ToneFilter()
    long_reply = "This is a long answer. " * 8

    async def script(s):
        await set_filter(s, flt)
        await s.say(0.8)
        await s.until_state(State.SPEAKING)
        await s.feed.feed(other(1.5))
        await s.until_state(State.IDLE, timeout=20)

    s = await run_session(script, agent=FakeAgent(reply=lambda t: long_reply))
    assert not s.trace.of("barge_in")
    assert len(sends(s.agent)) == 1 and not [c for c in s.agent.calls if c[0] == "interrupted"]
    assert s.trace.of("speaker_rejected")[0]["state"] == "SPEAKING"


async def test_owner_barge_in_decided_within_a_second():
    flt = ToneFilter()
    long_reply = "This is a long answer. " * 8
    t_speech: list[float] = []

    async def script(s):
        await set_filter(s, flt)
        await s.say(0.8)
        await s.until_state(State.SPEAKING)
        t_speech.append(s.trace.now())
        await s.say(1.5)
        await s.until(lambda: len(sends(s.agent)) == 2)
        await s.until_state(State.IDLE, timeout=20)

    s = await run_session(script, agent=FakeAgent(reply=lambda t: long_reply if t == "one" else "Ok."))
    barge = s.trace.of("barge_in")
    assert len(barge) == 1
    assert 0.8 <= barge[0]["t"] - t_speech[0] <= 1.3  # ~1 s of speech, plus a frame or two
    assert sends(s.agent)[1] == ("send", 2, "one")


async def test_filter_off_behaves_as_before():
    flt = ToneFilter()

    async def script(s):
        await set_filter(s, flt)
        await set_filter(s, None)
        await s.feed.feed(other(1.0))
        await s.until(lambda: sends(s.agent))
        await s.until_state(State.IDLE)

    s = await run_session(script)
    assert sends(s.agent) == [("send", 1, "one")] and not flt.calls
    assert s.trace.of("speaker_filter")[-1]["enabled"] is False


# ---- realtime protocol ----------------------------------------------------------------------
async def test_realtime_session_update_speaker_filter(tmp_path):
    from voice_harness.web.realtime import RealtimeSerializer

    svc = SpeakerService(speaker.ProfileStore(tmp_path), FakeEncoder())
    prof = speaker.Profile("spk_" + "b" * 20, np.ones(192, np.float32), 25.0, "good", "ok")
    svc.store.save(prof)
    sent: list[dict] = []

    async def send(text):
        sent.append(json.loads(text))

    ser = RealtimeSerializer(model="m", voice="v", send=send, speaker=svc)
    frame = await ser.deserialize(json.dumps({"type": "session.update", "session": {
        "speaker_filter": {"profile_id": prof.profile_id, "enabled": True, "threshold": 0.4}}}))
    flt = frame.message["speaker_filter"]
    assert isinstance(flt, speaker.SpeakerFilter) and flt.threshold == 0.4
    assert sent[-1]["type"] == "session.updated"
    assert sent[-1]["session"]["speaker_filter"] == {"profile_id": prof.profile_id, "enabled": True,
                                                      "threshold": 0.4}

    off = await ser.deserialize(json.dumps({"type": "session.update", "session": {
        "speaker_filter": {"profile_id": prof.profile_id, "enabled": False}}}))
    assert off.message["speaker_filter"] is None
    assert sent[-1]["session"]["speaker_filter"]["enabled"] is False

    await ser.deserialize(json.dumps({"type": "session.update", "session": {
        "speaker_filter": {"profile_id": "spk_" + "c" * 20, "enabled": True}}}))
    assert any(e["type"] == "error" and e["error"]["code"] == "unknown_speaker_profile" for e in sent)

    from pipecat.frames.frames import OutputTransportMessageFrame

    out = await ser._events_for(OutputTransportMessageFrame(message={"type": "trace", "event": {
        "ev": "speaker_rejected", "score": 0.12, "threshold": 0.35, "audio_ms": 1000}}))
    ev = json.loads(out[-1])
    assert ev["type"] == "input_audio_buffer.speaker_rejected" and ev["score"] == 0.12


async def test_realtime_speaker_filter_without_service():
    from voice_harness.web.realtime import RealtimeSerializer

    sent: list[dict] = []

    async def send(text):
        sent.append(json.loads(text))

    ser = RealtimeSerializer(model="m", voice="v", send=send)
    await ser.deserialize(json.dumps({"type": "session.update", "session": {
        "speaker_filter": {"profile_id": "spk_x", "enabled": True}}}))
    assert sent[0]["error"]["code"] == "speaker_verification_unavailable"


# ---- the real model on TTS voices --------------------------------------------------------------
@pytest.fixture(scope="module")
def owner_profile():
    enc = speaker.encoder()
    return speaker.enroll([speaker.read_wav((FIX / "owner_enrol.wav").read_bytes())], enc)


def test_real_model_enrolment(owner_profile):
    assert owner_profile.quality == "good" and owner_profile.seconds > 20


@pytest.mark.parametrize("name", sorted(p.name for p in FIX.glob("*_?.wav")))
def test_real_model_tells_voices_apart(owner_profile, name):
    x = speaker.read_wav((FIX / name).read_bytes())
    for seconds in (1.0, None):  # the barge-in window and the whole clip
        y = x if seconds is None else x[: int(seconds * RATE)]
        v = speaker.verify(owner_profile, y)
        assert v.match is name.startswith("owner"), (name, seconds, v.score)


async def test_real_model_in_the_pipeline(owner_profile):
    """TTS speech of two voices through the gate with the real model."""
    flt = speaker.SpeakerFilter(owner_profile.profile_id, owner_profile.centroid)

    def pcm(name):
        return speaker.read_wav((FIX / name).read_bytes()).astype("<i2").tobytes()

    async def script(s):
        await set_filter(s, flt)
        await s.pause(0.3)
        await s.play(pcm("other_george_0.wav"))
        await s.pause(1.5)
        await s.play(pcm("other_heart_1.wav"))
        await s.pause(1.5)
        assert not s.trace.of("vad_start") and not s.trace.of("speaker_accepted")
        await s.play(pcm("owner_0.wav"))
        await s.until(lambda: s.trace.of("stt_final"), timeout=15)
        await s.until_state(State.IDLE)

    s = await run_session(script)
    # (BurstSTT can't transcribe real speech: that the owner's turn reached STT is the point)
    assert [e["turn"] for e in s.trace.of("stt_final")] == [1]
    assert len(s.trace.of("speaker_accepted")) >= 1 and s.trace.of("speaker_accepted")[0]["score"] > 0.5
    assert len(s.trace.of("speaker_rejected")) >= 2
    assert all(e["score"] < 0.35 for e in s.trace.of("speaker_rejected"))
