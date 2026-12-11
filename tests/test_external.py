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
