"""Core pipeline behaviour with hermetic fakes (no model servers)."""

from __future__ import annotations

from fakes import BurstSTT, ScriptedSmartTurn, run_session

from voice_harness.bridges.fake import FakeAgent
from voice_harness.core.state import State

S = State
SIMPLE_TURN = [
    ("IDLE", "LISTENING", "vad_start"),
    ("LISTENING", "PROCESSING_STT", "vad_stop"),
    ("PROCESSING_STT", "PROCESSING_AGENT", "user_turn"),
    ("PROCESSING_AGENT", "GENERATING", "first_text"),
    ("GENERATING", "SPEAKING", "bot_started"),
    ("SPEAKING", "IDLE", "reply_done"),
]


def sends(agent: FakeAgent) -> list[tuple]:
    return [c for c in agent.calls if c[0] == "send"]


async def test_simple_turn():
    async def script(s):
        await s.pause(0.3)
        await s.say(1.0)
        await s.until(lambda: len(s.trace.of("state")) >= 6)
        await s.pause(0.3)

    s = await run_session(script, agent=FakeAgent(reply=lambda t: "Hello there. How can I help?"))
    assert s.trace.transitions() == SIMPLE_TURN
    assert sends(s.agent) == [("send", 1, "one")]
    assert s.tts.spoken == ["Hello there.", "How can I help?"]
    assert not s.trace.of("state_ignored")


async def test_mid_sentence_pause_is_one_turn():
    # SmartTurn says "not finished" at the first pause; the user carries on.
    async def script(s):
        await s.say(0.8)
        await s.pause(0.6)
        await s.say(0.8)
        await s.until(lambda: s.tracker.state is S.IDLE and s.agent.calls)
        await s.pause(0.2)

    s = await run_session(script, smart_turn=ScriptedSmartTurn([False]))
    assert sends(s.agent) == [("send", 1, "one two")]
    assert [e["complete"] for e in s.trace.of("smart_turn")] == [False, True]
    assert ("PROCESSING_STT", "LISTENING", "vad_start") in s.trace.transitions()


async def test_continuation_before_reply_audio():
    # The agent is slow, so no reply audio has played when the user resumes.
    async def script(s):
        await s.say(0.8)
        await s.until_state(S.PROCESSING_AGENT)
        await s.pause(0.2)
        await s.say(0.8)
        await s.until(lambda: len(sends(s.agent)) == 2)
        await s.until_state(S.IDLE)

    s = await run_session(script, agent=FakeAgent(first_delay=1.5))
    assert s.agent.calls[:3] == [("send", 1, "one"), ("cancel", 1), ("send", 1, "one two")]
    assert ("PROCESSING_AGENT", "LISTENING", "continuation") in s.trace.transitions()
    assert len(s.trace.of("continuation")) == 1 and not s.trace.of("barge_in")


async def test_barge_in_confirmed_by_transcript():
    long_reply = "This is a long answer. " * 6

    async def script(s):
        await s.say(0.8)
        await s.until_state(S.SPEAKING)
        await s.pause(0.3)
        await s.say(0.8)
        await s.until(lambda: len(sends(s.agent)) == 2)
        await s.until_state(S.IDLE, timeout=20)

    s = await run_session(script, agent=FakeAgent(reply=lambda t: long_reply if t == "one" else "Ok."))
    tr = s.trace.transitions()
    assert ("SPEAKING", "INTERRUPTED", "barge_in") in tr
    assert ("INTERRUPTED", "LISTENING", "user_speaking") in tr
    assert s.trace.of("interruption_confirmed")[0]["interrupted_turn"] == 1
    interrupted = [c for c in s.agent.calls if c[0] == "interrupted"]
    # ~0.5 s of a reply whose sentences take ~0.9 s each: only the first was heard
    assert interrupted == [("interrupted", 1, "This is a long answer.")]
    assert sends(s.agent)[1] == ("send", 2, "one")
    assert not s.trace.of("continuation")


async def test_empty_turn_returns_to_idle():
    # Bug 1: a flush that yields no transcript used to leave the state stuck.
    async def script(s):
        await s.noise(0.3)  # long enough for VAD, too short to transcribe
        await s.until(lambda: s.trace.of("stt_final"))
        await s.pause(0.3)

    s = await run_session(script)
    assert s.trace.transitions()[-1] == ("PROCESSING_STT", "IDLE", "empty_turn")
    assert s.trace.of("stt_final")[0]["filtered"] == "empty"
    assert s.tracker.state is S.IDLE and not s.agent.calls


async def test_resume_during_slow_flush():
    # Bug 2: the whole-turn STT must not block the audio path. The user starts
    # again while the first flush is in flight; that flush is discarded and the
    # next one covers both segments.
    # calls: 0 = interim of segment 1, 1 = first flush (slow), then fast
    stt = BurstSTT(delay=lambda ms, n: 0.8 if n == 1 else 0.05)

    async def script(s):
        await s.say(0.8)
        await s.until(lambda: s.trace.of("turn_end"))
        await s.say(0.8)
        await s.until(lambda: s.agent.calls)
        await s.until_state(S.IDLE)

    s = await run_session(script, stt=stt)
    finals = s.trace.of("stt_final")
    assert finals[0].get("stale") is True
    assert sends(s.agent) == [("send", 1, "one two")]


async def test_late_interim_does_not_confirm_barge_in():
    # Bug 3: a slow per-segment transcript from turn 1 lands after a barge-in
    # that turns out to be noise. It must neither confirm the interruption nor
    # feed the new turn.
    # call 0 is the interim for turn 1's segment: make it land very late
    stt = BurstSTT(delay=lambda ms, n: 2.5 if n == 0 else 0.05)
    long_reply = "Here is a fairly long reply. " * 8

    async def script(s):
        await s.say(0.9)
        await s.until_state(S.SPEAKING)
        await s.noise(0.3)
        await s.until(lambda: s.trace.of("interruption_discarded"))
        await s.until(lambda: any(e["turn"] == 1 for e in s.trace.of("stt_interim")), timeout=5)

    s = await run_session(script, stt=stt, agent=FakeAgent(reply=lambda t: long_reply))
    interim = next(e for e in s.trace.of("stt_interim") if e["turn"] == 1)
    assert interim["text"] == "one" and interim.get("stale") is True
    # it landed after the barge-in opened turn 2
    assert interim["t"] > s.trace.of("barge_in")[0]["t"]
    assert not s.trace.of("interruption_confirmed")
    assert not [c for c in s.agent.calls if c[0] == "interrupted"]


async def test_code_blocks_are_not_spoken():
    reply = "Run this:\n```python\nprint(3.14)\n```\nThen edit file.py, e.g. line 3. Done."

    async def script(s):
        await s.say(0.8)
        await s.until(lambda: s.agent.calls and s.tracker.state is S.IDLE)

    s = await run_session(script, agent=FakeAgent(reply=lambda t: reply))
    spoken = " ".join(s.tts.spoken)
    assert "print" not in spoken
    assert "Then edit file.py, e.g. line 3." in spoken  # sentence splitting kept "file.py" and "e.g." intact
    assert spoken.endswith("Done.")  # the short "Done." joins the sentence before it


def test_parse_voice():
    from voice_harness.core.tts import TTSBackend, parse_voice

    b = {"kokoro": TTSBackend("kokoro", "u", "af_heart"), "omnivoice": TTSBackend("omnivoice", "u", "auto")}
    assert parse_voice("omnivoice|clone:her", b, "kokoro|af_heart") == ("omnivoice", "clone:her")
    assert parse_voice("omnivoice", b, "kokoro|af_heart") == ("omnivoice", "auto")
    assert parse_voice("nope|x", b, "kokoro|af_heart") == ("kokoro", "af_heart")
    assert parse_voice(None, b, "kokoro|bf_emma") == ("kokoro", "bf_emma")


class SwitchingAgent(FakeAgent):
    """Speaks a sentence, switches voice mid-reply, speaks another."""

    async def replies(self, turn_id):
        from voice_harness.bridges.base import VoiceSwitch

        yield "This is the first voice. "
        yield VoiceSwitch("b|two")
        yield "And this is the second. "
        yield "Still the second."


async def test_voice_switch_mid_reply():
    async def script(s):
        await s.say(1.0)
        await s.until(lambda: s.tracker.state is S.IDLE and len(s.tts.spoken) >= 3)
        await s.pause(0.3)

    s = await run_session(script, agent=SwitchingAgent(reply=lambda t: ""))
    assert s.tts.spoken_as == [
        ("none", "This is the first voice."),
        ("b|two", "And this is the second."),
        ("b|two", "Still the second."),
    ]
    # One reply: a single SPEAKING -> IDLE at the very end, no early reply_done.
    assert s.trace.transitions()[-2:] == [("GENERATING", "SPEAKING", "bot_started"),
                                          ("SPEAKING", "IDLE", "reply_done")]
    assert [e["voice"] for e in s.trace.of("agent_voice_switch")] == ["b|two"]
    assert not s.trace.of("state_ignored")


class OpeningAgent(FakeAgent):
    opening = "[session started]"


async def test_agent_opens_the_session():
    async def script(s):
        await s.until(lambda: s.tracker.state is S.IDLE and s.tts.spoken)
        await s.pause(0.3)

    s = await run_session(script, agent=OpeningAgent(reply=lambda t: f"Hello first. {t}"))
    assert sends(s.agent) == [("send", 1, "[session started]")]
    assert s.trace.transitions() == [
        ("IDLE", "PROCESSING_AGENT", "agent_opens"),
        ("PROCESSING_AGENT", "GENERATING", "first_text"),
        ("GENERATING", "SPEAKING", "bot_started"),
        ("SPEAKING", "IDLE", "reply_done"),
    ]
    assert not s.trace.of("state_ignored")


async def test_echo_of_our_own_reply_is_not_a_turn():
    # Phantom turn (trace 20261212-013041): the mic picked up the reply and it
    # came back as the user's words. Same barge-in, but the transcript is the bot.
    from voice_harness.core.stt import STTResult

    long_reply = "This is a long answer. " * 6
    barged = []

    class EchoSTT(BurstSTT):
        async def transcribe(self, pcm16):
            r = await super().transcribe(pcm16)
            return STTResult("is a long answer", 1.0, r.audio_ms) if barged else r

    async def script(s):
        await s.say(0.8)
        await s.until_state(S.SPEAKING)
        await s.pause(0.3)
        barged.append(True)
        await s.say(0.8)
        await s.until(lambda: s.trace.of("interruption_discarded"), timeout=10)
        await s.pause(0.2)

    s = await run_session(script, stt=EchoSTT(), agent=FakeAgent(reply=lambda t: long_reply))
    assert [e.get("filtered") for e in s.trace.of("stt_final")][-1] == "echo"
    assert ("PROCESSING_STT", "IDLE", "empty_turn") in s.trace.transitions()
    assert not s.trace.of("interruption_confirmed")
    assert sends(s.agent) == [("send", 1, "one")]


async def test_live_partials_while_speaking_and_bounded():
    from voice_harness.core.turn import TurnParams

    slow = BurstSTT(delay=lambda ms, n: 0.7)  # slower than the 0.3 s tick: ticks get skipped

    async def script(s):
        await s.say(2.5)
        await s.until(lambda: s.agent.calls)
        await s.pause(0.2)

    s = await run_session(script, stt=slow, turn_params=TurnParams(partial_ms=300))
    partials = s.trace.of("stt_partial")
    assert partials and all(p["turn"] == 1 and p["text"] == "one" for p in partials)
    assert partials[-1]["t"] < s.trace.of("stt_final")[0]["t"]
    # one in flight at a time: 2.5 s of speech at 0.3 s ticks would be 8 requests; 0.7 s each allows ~3
    assert len(slow.calls) - 2 <= 4  # minus the interim and the final

    s = await run_session(script)  # default: off
    assert not s.trace.of("stt_partial")


async def test_slow_partial_landing_in_a_pause_is_kept():
    # A partial that finishes just after the user paused (same turn, not ended) still
    # goes out; dropping it froze the live line until speech resumed (cold STT on a Mac).
    from voice_harness.core.turn import TurnParams

    slow = BurstSTT(delay=lambda ms, n: 0.9)

    async def script(s):
        await s.say(1.0)
        await s.pause(1.0)
        await s.say(1.0)
        await s.until(lambda: s.agent.calls)
        await s.pause(0.2)

    s = await run_session(script, stt=slow, smart_turn=ScriptedSmartTurn([False]),
                          turn_params=TurnParams(partial_ms=500))
    stop = s.trace.of("vad_stop")[0]["t"]
    resume = next(e["t"] for e in s.trace.of("vad_start") if e["t"] > stop)
    assert any(stop < p["t"] < resume for p in s.trace.of("stt_partial"))


async def test_short_speech_during_playback_is_not_a_turn():
    # A muffled fragment of the reply leaking into the mic: ~0.2 s of "speech" during
    # playback, transcribed as words that don't match the reply closely enough.
    from voice_harness.core.stt import STTResult

    long_reply = "This is a long answer. " * 6
    barged = []

    class LeakSTT(BurstSTT):
        async def transcribe(self, pcm16):
            r = await super().transcribe(pcm16)
            return STTResult("Rick already has", 1.0, r.audio_ms) if barged else r

    async def script(s):
        await s.say(0.8)
        await s.until_state(S.SPEAKING)
        await s.pause(0.3)
        barged.append(True)
        await s.say(0.22)  # just past the VAD's 0.2 s start: ~0.2 s of speech
        await s.until(lambda: s.trace.of("stt_final") and len(s.trace.of("stt_final")) >= 2, timeout=10)
        await s.pause(0.3)

    s = await run_session(script, stt=LeakSTT(), agent=FakeAgent(reply=lambda t: long_reply))
    assert s.trace.of("barge_in")
    assert s.trace.of("stt_final")[-1]["filtered"] == "short_near_playback"
    assert not s.trace.of("interruption_confirmed")
    assert sends(s.agent) == [("send", 1, "one")]


async def test_client_aec_keeps_a_barge_in_that_repeats_the_reply():
    # ?aec=client (the Orca plugin runs WebRTC AEC3): the same barge-in as above,
    # whose words are in the reply, is the user, and so is a short one near playback.
    from voice_harness.core.stt import STTResult
    from voice_harness.core.turn import TurnParams

    long_reply = "This is a long answer. " * 6
    barged = []

    class EchoSTT(BurstSTT):
        async def transcribe(self, pcm16):
            r = await super().transcribe(pcm16)
            return STTResult("is a long answer", 1.0, r.audio_ms) if barged else r

    async def script(s):
        await s.say(0.8)
        await s.until_state(S.SPEAKING)
        await s.pause(0.3)
        barged.append(True)
        await s.say(0.8)
        await s.until(lambda: len(sends(s.agent)) == 2, timeout=10)
        await s.pause(0.2)

    s = await run_session(script, stt=EchoSTT(), agent=FakeAgent(reply=lambda t: long_reply),
                          turn_params=TurnParams(aec_client=True))
    assert [e.get("filtered") for e in s.trace.of("stt_final")] == [None, None]
    assert s.trace.of("interruption_confirmed")
    assert sends(s.agent) == [("send", 1, "one"), ("send", 2, "is a long answer")]
    assert not s.trace.of("echo_dropped")
