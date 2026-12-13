"""Per-connection turn patience and push to talk (core/turn.py)."""

from types import SimpleNamespace

import pytest
from fakes import ScriptedSmartTurn, run_session
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.frames.frames import InputTransportMessageFrame

from voice_harness.bridges.fake import FakeAgent
from voice_harness.core.state import State
from voice_harness.core.turn import PATIENCE, TurnParams, turn_settings


def sends(agent):
    return [c for c in agent.calls if c[0] == "send"]


def test_levels_and_explicit_values_and_limits():
    p = turn_settings(TurnParams(), {"patience": "patient"})
    assert (p.min_silence_ms, p.end_confidence, p.max_silence_ms) == (900, 0.8, 3500)
    p = turn_settings(TurnParams(), {"patience": "normal", "min_silence_ms": "700"})
    assert (p.min_silence_ms, p.end_confidence) == (700, 0.65)
    p = turn_settings(TurnParams(), {"min_silence_ms": 50, "max_silence_ms": 99999, "end_confidence": 2})
    assert (p.min_silence_ms, p.max_silence_ms, p.end_confidence) == (200, 10000, 0.99)
    p = turn_settings(TurnParams(), {"min_silence_ms": 3000, "max_silence_ms": 1000})
    assert p.max_silence_ms == 3000  # never below the minimum
    assert turn_settings(TurnParams(), {"manual": True}).manual
    with pytest.raises(ValueError):
        turn_settings(TurnParams(), {"patience": "glacial"})
    assert set(PATIENCE) == {"snappy", "normal", "patient"}
    assert turn_settings(TurnParams(), {"aec": "client"}).aec_client
    assert not turn_settings(TurnParams(aec_client=True), {"aec": "none"}).aec_client
    with pytest.raises(ValueError):
        turn_settings(TurnParams(), {"aec": "browser"})


async def pause_then_more(s):
    await s.say(0.8)
    await s.pause(0.6)  # a mid-thought pause: 0.2 s VAD stop + 0.4 s
    await s.say(0.8)
    await s.until(lambda: s.agent.calls and s.tracker.state is State.IDLE, timeout=15)
    await s.pause(0.2)


async def test_snappy_ends_the_turn_at_the_pause():
    s = await run_session(pause_then_more, agent=FakeAgent(first_delay=1.0))
    assert sends(s.agent)[0] == ("send", 1, "one")  # cut off mid-thought, then continued


async def test_patient_waits_through_the_pause():
    s = await run_session(pause_then_more, agent=FakeAgent(first_delay=1.0),
                          turn_params=turn_settings(TurnParams(), {"min_silence_ms": 900}))
    assert sends(s.agent) == [("send", 1, "one two")]
    assert s.trace.of("turn_end")[0]["reason"] == "smart_turn"


class ProbSmartTurn(ScriptedSmartTurn):
    """Reports a fixed completion probability, like the real model."""

    def __init__(self, prob):
        super().__init__()
        self.prob = prob

    async def analyze_end_of_turn(self):
        state = EndOfTurnState.COMPLETE if self.prob > 0.5 else EndOfTurnState.INCOMPLETE
        return state, SimpleNamespace(probability=self.prob, inference_time_ms=1.0)


async def one_turn(s):
    await s.say(0.8)
    await s.until(lambda: s.agent.calls, timeout=10)
    await s.pause(0.2)


async def test_end_confidence_decides_and_max_silence_backs_it_up():
    s = await run_session(one_turn, smart_turn=ProbSmartTurn(0.7))
    assert s.trace.of("turn_end")[0]["reason"] == "smart_turn"  # 0.7 >= the model's own 0.5
    s = await run_session(one_turn, smart_turn=ProbSmartTurn(0.7),
                          turn_params=turn_settings(TurnParams(), {"end_confidence": 0.8, "max_silence_ms": 1500}))
    end = s.trace.of("turn_end")[0]
    assert end["reason"] == "smart_turn_timeout"  # not confident enough: waited for max_silence
    assert 1200 <= end["smart_turn_wait_ms"] <= 1450  # 1.5 s total silence = 0.2 s VAD stop + 1.3 s


async def push(s, kind):
    await s.feed.push_frame(InputTransportMessageFrame(message={"type": kind}))


async def test_push_to_talk_ends_turns_only_on_commit():
    async def script(s):
        await s.say(0.8)
        await s.pause(2.5)  # long silence: no automatic end
        assert not s.agent.calls and not s.trace.of("turn_end")
        await s.say(0.6)
        await s.pause(0.3)
        await push(s, "turn_commit")
        await s.until(lambda: s.agent.calls and s.tracker.state is State.IDLE)
        await s.pause(0.2)

    s = await run_session(script, turn_params=TurnParams(manual=True))
    assert sends(s.agent) == [("send", 1, "one two")]  # everything since the press, both stretches
    assert s.trace.of("turn_end")[0]["reason"] == "commit"
    assert s.trace.of("stt_interim")  # transcription still runs per segment


async def test_push_to_talk_clear_and_empty_commit():
    async def script(s):
        await push(s, "turn_commit")  # nothing yet
        await s.say(0.8)
        await push(s, "turn_clear")
        await s.pause(0.5)
        assert s.tracker.state is State.IDLE
        await push(s, "turn_commit")  # only silence since the clear: commits, transcribes empty
        await s.until(lambda: s.trace.of("stt_final"))
        await s.pause(0.3)

    s = await run_session(script, turn_params=TurnParams(manual=True))
    assert s.trace.of("commit_ignored")[0]["reason"] == "empty"
    assert ("LISTENING", "IDLE", "cleared") in s.trace.transitions()
    assert not sends(s.agent)


async def test_push_to_talk_still_barges_in():
    long_reply = "This is a long answer. " * 6

    async def script(s):
        await s.say(0.8)
        await push(s, "turn_commit")
        await s.until_state(State.SPEAKING)
        await s.say(0.8)
        await s.until(lambda: s.trace.of("barge_in"))
        await push(s, "turn_commit")
        await s.until(lambda: len(sends(s.agent)) == 2, timeout=15)
        await s.pause(0.3)

    s = await run_session(script, agent=FakeAgent(reply=lambda t: long_reply),
                          turn_params=TurnParams(manual=True))
    assert s.trace.of("interruption_confirmed")
    assert sends(s.agent)[1] == ("send", 2, "one")


async def test_switching_modes_mid_session():
    async def script(s):
        await push_settings(s, {"manual": True})
        await s.say(0.8)
        await s.pause(2.0)
        assert not s.agent.calls
        await push_settings(s, {"manual": False})  # back to automatic: the open turn still needs ending
        await s.say(0.6)
        await s.until(lambda: s.agent.calls, timeout=10)
        await s.pause(0.2)

    s = await run_session(script)
    assert sends(s.agent) == [("send", 1, "one two")]  # the push-to-talk part was kept
    assert [e["manual"] for e in s.trace.of("turn_settings")] == [True, False]


async def push_settings(s, settings):
    await s.feed.push_frame(InputTransportMessageFrame(message={"type": "session_update", "turn_settings": settings}))


def test_aec_client_defaults_and_detection_settings():
    p = turn_settings(TurnParams(), {"aec": "client"})
    assert (p.min_volume, p.max_silence_incomplete_ms, p.playback_min_volume) == (0.4, 8000, 0.6)
    p = turn_settings(TurnParams(), {"aec": "client", "min_volume": "0.5", "max_silence_incomplete_ms": 6000})
    assert (p.min_volume, p.max_silence_incomplete_ms) == (0.5, 6000)  # explicit values win
    p = turn_settings(TurnParams(), {"min_volume": 2, "vad_confidence": 0, "start_ms": 5000})
    assert (p.min_volume, p.vad_confidence, p.start_ms) == (1.0, 0.1, 1000)
    assert turn_settings(TurnParams(), {}).min_volume is None  # the server's VAD settings


async def test_clearly_unfinished_sentences_get_the_longer_wait():
    # trace 20261212-180052: Smart Turn said 0.011 at "...where you've not actually",
    # but max_silence ended the turn while the user was still (quietly) talking.
    params = turn_settings(TurnParams(), {"end_confidence": 0.8, "max_silence_ms": 1500,
                                          "max_silence_incomplete_ms": 3000})
    s = await run_session(one_turn, smart_turn=ProbSmartTurn(0.05), turn_params=params)
    assert 2700 <= s.trace.of("turn_end")[0]["smart_turn_wait_ms"] <= 2950  # 0.2 s VAD stop + 2.8 s
    s = await run_session(one_turn, smart_turn=ProbSmartTurn(0.3), turn_params=params)  # unsure: as before
    assert 1200 <= s.trace.of("turn_end")[0]["smart_turn_wait_ms"] <= 1450


async def test_min_volume_reaches_the_speech_detector():
    async def script(s):
        await s.say(0.8)
        await s.pause(1.5)

    s = await run_session(script, turn_params=turn_settings(TurnParams(), {"min_volume": 1.0}))
    assert not s.trace.of("vad_start")  # the test tone is below a floor of 1.0
    s = await run_session(script, turn_params=turn_settings(TurnParams(), {"min_volume": 0.0}))
    assert s.trace.of("vad_start")


async def test_playback_min_volume_applies_only_while_our_audio_plays():
    # Leftover echo from a client canceller that hasn't settled: while the reply plays,
    # sound must clear playback_min_volume to count as speech (here: nothing can).
    async def script(s):
        await s.say(0.8)
        await s.until_state(State.SPEAKING)
        await s.pause(0.3)
        await s.say(0.8)  # during playback: below the floor of 1.0, no barge-in
        await s.until_state(State.IDLE, timeout=20)
        await s.pause(1.8)  # past the near-playback tail
        await s.say(0.8)  # after playback: min_volume 0.0 applies again
        await s.until(lambda: len(s.trace.of("vad_start")) >= 2, timeout=5)

    params = turn_settings(TurnParams(), {"min_volume": 0.0, "playback_min_volume": 1.0})
    s = await run_session(script, turn_params=params,
                          agent=FakeAgent(reply=lambda t: "This is a fairly long answer. " * 3))
    assert not s.trace.of("barge_in")
    assert len(s.trace.of("vad_start")) == 2


def test_url_patience_is_traced_from_the_first_turn(tmp_path, monkeypatch):
    # night of 2026-12-13: was ?patience=patient in effect for the first turn? The trace
    # now says so at session start.
    import json
    import time

    from fastapi.testclient import TestClient

    from voice_harness import server

    monkeypatch.setattr(server, "TRACE_DIR", tmp_path)
    monkeypatch.setenv("VH_RECORD_AUDIO", "0")
    import concurrent.futures
    import contextlib

    events: list = []
    with contextlib.suppress(concurrent.futures.CancelledError), TestClient(server.create_app("fake")) as c, \
            c.websocket_connect("/v1/realtime?agent=external&patience=patient&aec=client") as ws:
        ws.send_text(json.dumps({"type": "session.update", "session": {
            "type": "realtime", "audio": {"input": {"transcription": {"model": "parakeet-v2"}}}}}))
        deadline = time.time() + 20
        while time.time() < deadline:
            events = [json.loads(line) for f in tmp_path.glob("session-*.jsonl") for line in f.read_text().splitlines()]
            if any(e["ev"] == "turn_settings" for e in events) and any(e["ev"] == "stt_model" for e in events):
                break
            time.sleep(0.2)
    settings = [e for e in events if e["ev"] == "turn_settings"]
    assert settings and settings[0]["initial"] is True
    assert (settings[0]["min_silence_ms"], settings[0]["end_confidence"]) == (900, 0.8)
    assert len(settings) == 1  # a session.update without turn_detection changes nothing
