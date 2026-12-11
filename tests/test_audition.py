"""Voice audition agent: tool loop, voice switches, feedback store."""

import json

import httpx

from voice_harness.bridges.audition import AuditionAgent
from voice_harness.bridges.base import VoiceSwitch
from voice_harness.bridges.feedback import FeedbackStore

VOICES = [
    {"id": "kokoro|af_heart", "description": "Heart (American, Female)"},
    {"id": "omnivoice|clone:samantha_02", "description": "Cloned: samantha_02 (16 steps)"},
    {"id": "omnivoice|clone:samantha_02@32", "description": "Cloned: samantha_02 (32 steps)"},
    {"id": "voxcpm2|clone:her", "description": "Cloned: her (VoxCPM2)"},
]


def text_chunks(*parts: str) -> list[dict]:
    return [{"choices": [{"delta": {"content": p}}]} for p in parts]


def tool_call(name: str, args: dict, index: int = 0, call_id: str = "c1") -> list[dict]:
    raw = json.dumps(args)
    half = len(raw) // 2  # arguments arrive in pieces
    return [
        {"choices": [{"delta": {"tool_calls": [
            {"index": index, "id": call_id, "type": "function",
             "function": {"name": name, "arguments": raw[:half]}}]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": index, "function": {"arguments": raw[half:]}}]}}]},
    ]


def sse(chunks: list[dict]) -> bytes:
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


class Server:
    def __init__(self, rounds: list[list[dict]]):
        self.rounds = rounds
        self.requests: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        return httpx.Response(200, content=sse(self.rounds.pop(0)))


async def voices():
    return VOICES


def agent(server: Server, tmp_path) -> AuditionAgent:
    return AuditionAgent(base_url="http://x/v1", model="m", api_key="k",
                         transport=httpx.MockTransport(server.handler), voices=voices,
                         current_voice="kokoro|af_heart",
                         store=FeedbackStore(tmp_path / "fb.json"), session="s1")


async def run(a, turn_id):
    return [d async for d in a.replies(turn_id)]


async def test_feedback_then_switch_mid_reply(tmp_path):
    s = Server([
        text_chunks("Noted. ")
        + tool_call("record_feedback", {"voice_id": "kokoro|af_heart", "rating": 2,
                                        "notes": "too flat"})
        + tool_call("switch_voice", {"voice_id": "omnivoice|clone:samantha_02"}, index=1,
                    call_id="c2"),
        text_chunks("This is samantha two, on OmniVoice."),
    ])
    a = agent(s, tmp_path)
    await a.send_user_turn("meh, it's flat", 1)
    out = await run(a, 1)
    assert out == ["Noted. ", VoiceSwitch("omnivoice|clone:samantha_02"),
                   "This is samantha two, on OmniVoice."]
    assert a.current_voice == "omnivoice|clone:samantha_02"
    # The second request carries the tool calls and their results.
    msgs = s.requests[1]["messages"]
    assert msgs[-3]["tool_calls"][0]["function"]["name"] == "record_feedback"
    assert [m["role"] for m in msgs[-2:]] == ["tool", "tool"]
    # Feedback persisted and shows in the next system prompt.
    store = FeedbackStore(tmp_path / "fb.json")
    assert store.summary()["kokoro|af_heart"].mean == 2
    assert "rated 2.0/5 x1" in await a.system() and "too flat" in await a.system()
    assert "Current voice: omnivoice|clone:samantha_02" in await a.system()


async def test_catalogue_hides_step_variants_but_accepts_them(tmp_path):
    s = Server([tool_call("switch_voice", {"voice_id": "omnivoice|clone:samantha_02@32"}),
                text_chunks("Thirty two steps now.")])
    a = agent(s, tmp_path)
    prompt = await a.system()
    assert "samantha_02@32" not in prompt and "omnivoice|clone:samantha_02 |" in prompt
    await a.send_user_turn("try more steps", 1)
    out = await run(a, 1)
    assert out[0] == VoiceSwitch("omnivoice|clone:samantha_02@32")


async def test_unknown_voice_is_refused(tmp_path):
    s = Server([tool_call("switch_voice", {"voice_id": "nope|x"}), text_chunks("Sorry.")])
    a = agent(s, tmp_path)
    await a.send_user_turn("try nope", 1)
    out = await run(a, 1)
    assert out == ["Sorry."] and a.current_voice == "kokoro|af_heart"
    assert "unknown voice" in s.requests[1]["messages"][-1]["content"]


async def test_ab_updates_elo(tmp_path):
    store = FeedbackStore(tmp_path / "fb.json")
    store.compare("omnivoice|clone:samantha_02", "voxcpm2|clone:her", "a")
    store.compare("omnivoice|clone:samantha_02", "voxcpm2|clone:her", "a")
    elo = store.elo()
    assert elo["omnivoice|clone:samantha_02"] > 1500 > elo["voxcpm2|clone:her"]
    summ = FeedbackStore(tmp_path / "fb.json").summary()
    assert (summ["omnivoice|clone:samantha_02"].ab_wins, summ["voxcpm2|clone:her"].ab_losses) == (2, 2)
    store.rate("voxcpm2|clone:her", 1, "muffled")
    assert store.model_summary()["voxcpm2"] == (1, 1.0)
