"""HermesBridge against a fake gateway replaying recorded Hermes streams."""

from __future__ import annotations

import asyncio

from fake_hermes import FakeHermes, load

from voice_harness.bridges.base import AgentBridge, InterruptAware
from voice_harness.bridges.hermes import HermesBridge


def bridge(fake: FakeHermes, **kw) -> HermesBridge:
    return HermesBridge(base_url="http://hermes", api_key="test-key", session_id="voice-test",
                        transport=fake.transport, **kw)


async def collect(b: HermesBridge, turn: int) -> str:
    return "".join([d async for d in b.replies(turn)])


def expected_text(name: str) -> str:
    return "".join(e["event"].get("delta", "") for e in load(name))


def test_is_an_agent_bridge():
    b = HermesBridge(api_key="k")
    assert isinstance(b, AgentBridge) and isinstance(b, InterruptAware)


async def test_streams_reply_deltas_and_sends_session():
    fake = FakeHermes([load("plain_reply")])
    b = bridge(fake)
    await b.send_user_turn("how should I structure a CLI?", 1)
    text = await collect(b, 1)
    assert text == expected_text("plain_reply")
    assert text.startswith("Use a src/ layout")
    run = fake.bodies("/v1/runs")[0]
    assert run == {"input": "how should I structure a CLI?", "session_id": "voice-test", "conversation_history": []}


async def test_history_carries_into_next_run():
    fake = FakeHermes([load("plain_reply"), load("plain_reply")])
    b = bridge(fake)
    await b.send_user_turn("first", 1)
    first = await collect(b, 1)
    await b.send_user_turn("second", 2)
    await collect(b, 2)
    hist = fake.bodies("/v1/runs")[1]["conversation_history"]
    assert hist == [{"role": "user", "content": "first"}, {"role": "assistant", "content": first}]


async def test_cancel_stops_the_run_and_leaves_no_history():
    fake = FakeHermes([load("plain_reply"), load("plain_reply")], speed=1.0)
    b = bridge(fake)
    await b.send_user_turn("what's the weather", 1)
    got = []

    async def read():
        async for d in b.replies(1):
            got.append(d)

    reader = asyncio.create_task(read())
    while not got:
        await asyncio.sleep(0.01)
    await b.cancel(1)  # continuation
    await asyncio.wait_for(reader, 5)
    assert fake.stopped == ["run_0"]
    await b.send_user_turn("what's the weather today and tomorrow", 1)
    assert fake.bodies("/v1/runs")[1]["conversation_history"] == []


async def test_barge_in_stops_run_and_records_what_was_heard():
    fake = FakeHermes([load("plain_reply"), load("plain_reply")], speed=1.0)
    b = bridge(fake)
    await b.send_user_turn("structure?", 1)
    got = []

    async def read():
        async for d in b.replies(1):
            got.append(d)

    reader = asyncio.create_task(read())
    while len(got) < 3:
        await asyncio.sleep(0.01)
    await b.interrupted(1, "Use a src/ layout.")
    await asyncio.wait_for(reader, 5)
    assert fake.stopped == ["run_0"]
    await b.send_user_turn("stop, that's enough", 2)
    hist = fake.bodies("/v1/runs")[1]["conversation_history"]
    assert hist[1] == {"role": "assistant", "content": "Use a src/ layout. [interrupted by the user here]"}


async def test_events_reach_the_handler():
    seen = []

    async def on_event(turn, ev):
        seen.append(ev["event"])
        if ev["event"] == "approval.request":
            await b.approve(turn, "once")

    fake = FakeHermes([load("approval_once")])
    b = bridge(fake, on_event=on_event)
    await b.send_user_turn("what time is it?", 1)
    text = await collect(b, 1)
    assert text == expected_text("approval_once")
    assert seen[:2] == ["tool.started", "approval.request"]
    assert "tool.completed" in seen and fake.approvals == ["once"]


async def test_approval_without_handler_is_denied():
    fake = FakeHermes([load("approval_once")], on_deny=load("approval_deny"))
    b = bridge(fake)
    await b.send_user_turn("what time is it?", 1)
    text = await asyncio.wait_for(collect(b, 1), 5)
    assert fake.approvals == ["deny"]
    assert text.strip().startswith("I couldn't check")
