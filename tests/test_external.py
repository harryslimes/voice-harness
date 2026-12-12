"""External agent (Realtime ?agent=external): the client writes the replies."""

import asyncio
import json

from pipecat.frames.frames import OutputTransportMessageUrgentFrame

from voice_harness.bridges.external import ExternalAgent
from voice_harness.web.realtime import RealtimeSerializer


async def collect(agent, turn):
    return [t async for t in agent.replies(turn)]


async def test_replies_stream_until_done():
    a = ExternalAgent(wait_s=2)
    await a.send_user_turn("hi", 1)
    task = asyncio.create_task(collect(a, 1))
    assert a.feed("Hello ") and a.feed("there.") and a.finish()
    assert await task == ["Hello ", "there."]
    assert not a.feed("late")  # finished: nothing waiting


async def test_cancel_ends_the_reply_and_notifies():
    a, seen = ExternalAgent(wait_s=2), []

    async def notify(ev, turn, **f):
        seen.append((ev, turn))

    a.notify = notify
    await a.send_user_turn("hi", 3)
    task = asyncio.create_task(collect(a, 3))
    await a.cancel(3)
    assert await task == [] and seen == [("turn_cancelled", 3)]


def make(agent):
    sent = []

    async def send(text):
        sent.append(json.loads(text))

    return RealtimeSerializer(model="external", voice="v", send=send, external=agent), sent


async def test_serializer_feeds_the_turn_named_by_item_id():
    a = ExternalAgent(wait_s=2)
    s, sent = make(a)
    await a.send_user_turn("what time is it", 1)
    last = await s.serialize(OutputTransportMessageUrgentFrame(
        message={"type": "trace", "event": {"ev": "bridge_send", "turn": 1, "text": "what time is it"}}))
    item_id = json.loads(last)["item_id"]  # transcription.completed names the turn
    task = asyncio.create_task(collect(a, 1))
    await s.deserialize(json.dumps({"type": "external.reply.delta", "item_id": item_id, "delta": "It's noon."}))
    await s.deserialize(json.dumps({"type": "external.reply.done", "item_id": item_id}))
    assert await task == ["It's noon."]
    # a stale turn gets one error, not one per delta
    for _ in range(3):
        await s.deserialize(json.dumps({"type": "external.reply.delta", "item_id": item_id, "delta": "x"}))
    assert [e["error"]["code"] for e in sent if e["type"] == "error"] == ["turn_not_waiting"]


async def test_whole_reply_as_assistant_item_and_interrupt_notice():
    a = ExternalAgent(wait_s=2)
    s, sent = make(a)
    a.notify = s.external_notify
    await a.send_user_turn("hello", 2)
    task = asyncio.create_task(collect(a, 2))
    await s.deserialize(json.dumps({"type": "conversation.item.create", "item": {
        "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Hi! How can I help?"}]}}))
    assert await task == ["Hi! How can I help?"]
    await a.interrupted(2, "Hi!")
    assert sent[-1]["type"] == "external.reply.interrupted" and sent[-1]["heard"] == "Hi!"


# ---- unprompted speech (external.say) -------------------------------------------------

from fakes import run_session
from pipecat.frames.frames import InputTransportMessageFrame

from voice_harness.core.state import State


class Ext(ExternalAgent):
    """ExternalAgent with FakeAgent's bits the session runner reads."""

    def __init__(self):
        super().__init__(wait_s=5)
        self.calls, self.seen = [], []

        async def notify(ev, turn, **f):
            self.seen.append((ev, f.get("say_id")))

        self.notify = notify


async def say(s, agent, say_id, text="", done=True):
    if agent.say(say_id, text, done):
        await s.feed.push_frame(InputTransportMessageFrame(message={"type": "agent_say", "id": say_id}))


async def test_say_speaks_from_idle_with_no_user_turn():
    agent = Ext()

    async def script(s):
        await s.pause(0.2)
        await say(s, agent, "s1", "Your research is done. It's in the chat.")
        await s.until(lambda: s.tracker.state is State.IDLE and s.tts.spoken)
        await s.pause(0.3)

    s = await run_session(script, agent=agent)
    assert s.tts.spoken == ["Your research is done.", "It's in the chat."]
    assert s.trace.transitions() == [
        ("IDLE", "PROCESSING_AGENT", "agent_says"),
        ("PROCESSING_AGENT", "GENERATING", "first_text"),
        ("GENERATING", "SPEAKING", "bot_started"),
        ("SPEAKING", "IDLE", "reply_done"),
    ]
    assert s.trace.of("agent_says")[0]["say_id"] == "s1"


async def test_say_waits_for_a_pending_turn_to_finish():
    agent = Ext()

    async def script(s):
        await s.say(0.8)
        await s.until_state(State.PROCESSING_AGENT)
        await say(s, agent, "s1", "Also, the build passed.")  # arrives while the turn waits
        await s.pause(0.3)
        assert not s.tts.spoken
        agent.feed("Hi there.")
        agent.finish()
        await s.until(lambda: len(s.tts.spoken) == 2 and s.tracker.state is State.IDLE)
        await s.pause(0.3)

    s = await run_session(script, agent=agent)
    assert s.tts.spoken == ["Hi there.", "Also, the build passed."]


async def test_user_talking_before_a_say_plays_cancels_it_and_gets_a_fresh_turn():
    agent = Ext()

    async def script(s):
        await s.say(0.8)  # turn 1: "one"
        await s.until_state(State.PROCESSING_AGENT)
        agent.feed("Ok.")
        agent.finish()
        await s.until(lambda: s.tracker.state is State.IDLE and s.tts.spoken)
        await say(s, agent, "s1", done=False)  # streamed: no text yet
        await s.until_state(State.PROCESSING_AGENT)
        await s.say(0.8)  # the user talks first
        await s.until(lambda: len(s.trace.of("bridge_send")) == 2)
        await s.pause(0.2)

    s = await run_session(script, agent=agent)
    assert ("turn_cancelled", "s1") in agent.seen
    # The new turn is only what the user just said, not turn 1's audio again.
    assert s.trace.of("bridge_send")[-1]["text"] == "one"
    assert agent.say("s1", "late") is None  # a cancelled say can't be fed


async def test_serializer_say_messages():
    a = ExternalAgent(wait_s=2)
    s, sent = make(a)
    frame = await s.deserialize(json.dumps({"type": "external.say", "text": "Done.", "id": "r1"}))
    assert frame.message == {"type": "agent_say", "id": "r1"} and sent[-1] == {**sent[-1], "type": "external.say.queued", "id": "r1"}
    # streamed: first delta queues it, later ones and done just add
    frame = await s.deserialize(json.dumps({"type": "external.say.delta", "id": "r2", "delta": "One, "}))
    assert frame.message["id"] == "r2"
    assert await s.deserialize(json.dumps({"type": "external.say.delta", "id": "r2", "delta": "two."})) is None
    assert await s.deserialize(json.dumps({"type": "external.say.done", "id": "r2"})) is None
    assert a.bind_say("r2", 7)
    assert await collect(a, 7) == ["One, ", "two."]
    # the cut-off notice names the say, not a user item
    await s.external_notify("interrupted", 7, heard="One,", say_id="r2")
    assert sent[-1]["type"] == "external.say.interrupted" and sent[-1]["id"] == "r2" and sent[-1]["heard"] == "One,"


async def test_short_first_reply_is_spoken_before_the_rest_arrives():
    # Orca: "On it. " as an acknowledgement, the rest 1.5 s later. It must not wait.
    agent = Ext()

    async def script(s):
        await s.say(0.8)
        await s.until_state(State.PROCESSING_AGENT)
        agent.feed("On it. ")
        await s.until(lambda: s.tts.spoken, timeout=1.0)  # within the 150 ms idle + slack
        assert s.tts.spoken == ["On it."]
        await s.pause(0.6)
        agent.feed("You have plenty of space. ")
        agent.feed("Nothing to delete.")
        agent.finish()
        await s.until(lambda: s.tracker.state is State.IDLE and len(s.tts.spoken) >= 2)
        await s.pause(0.2)

    s = await run_session(script, agent=agent)
    # the later short sentences are still joined, as after any first sentence
    assert s.tts.spoken == ["On it.", "You have plenty of space. Nothing to delete."]


async def test_flush_flag_speaks_unpunctuated_text_at_once():
    agent = Ext()

    async def script(s):
        await s.say(0.8)
        await s.until_state(State.PROCESSING_AGENT)
        agent.feed("Hang on", flush=True)
        await s.until(lambda: s.tts.spoken, timeout=1.0)
        agent.feed(", checking the logs.")
        agent.finish()
        await s.until(lambda: s.tracker.state is State.IDLE and len(s.tts.spoken) >= 2)

    s = await run_session(script, agent=agent)
    assert s.tts.spoken[0] == "Hang on"


async def test_committed_at_turn_end_and_failed_for_empty_turns():
    a = ExternalAgent(wait_s=2)
    s, sent = make(a)

    async def ev(e, **f):
        last = await s.serialize(OutputTransportMessageUrgentFrame(message={"type": "trace", "event": {"ev": e, **f}}))
        if last:
            sent.append(json.loads(last))

    await ev("vad_start")
    item = sent[-1]["item_id"]
    await ev("vad_stop")
    await ev("turn_end", reason="smart_turn")
    assert sent[-1] == {**sent[-1], "type": "input_audio_buffer.committed", "item_id": item}
    await ev("stt_final", text="hello", filtered=None)
    await ev("bridge_send", turn=1, text="hello")
    types = [e["type"] for e in sent]
    assert types.count("input_audio_buffer.committed") == 1  # not again with the transcript
    assert types[-1] == "conversation.item.input_audio_transcription.completed"
    # an empty turn: committed, then failed (nothing usable was said)
    await ev("vad_start")
    item2 = sent[-1]["item_id"]
    await ev("turn_end", reason="smart_turn")
    await ev("stt_final", text="", filtered="empty")
    assert sent[-1]["type"] == "conversation.item.input_audio_transcription.failed" and sent[-1]["item_id"] == item2
    await ev("vad_start")
    assert sent[-1]["item_id"] not in (item, item2)  # the next turn is a new item


async def test_failed_says_interrupted_when_the_turn_already_cut_a_reply_off():
    a = ExternalAgent(wait_s=2)
    s, sent = make(a)

    async def ev(e, **f):
        last = await s.serialize(OutputTransportMessageUrgentFrame(message={"type": "trace", "event": {"ev": e, **f}}))
        if last:
            sent.append(json.loads(last))

    await ev("vad_start")
    await ev("turn_end", reason="smart_turn")
    await ev("stt_final", text="", filtered="empty")
    assert sent[-1]["type"] == "conversation.item.input_audio_transcription.failed"
    assert "interrupted" not in sent[-1]
    await ev("vad_start")
    item = sent[-1]["item_id"]
    await ev("interruption_confirmed", interrupted_turn=1)  # external.reply.interrupted went out
    await ev("turn_end", reason="smart_turn")
    await ev("stt_final", text="stop, quick question", filtered="echo")
    assert sent[-1]["type"] == "conversation.item.input_audio_transcription.failed"
    assert sent[-1]["item_id"] == item and sent[-1]["interrupted"] is True
    assert sent[-1]["error"]["code"] == "echo"
