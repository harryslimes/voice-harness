"""Voice audition agent: inline markers, voice switches, feedback store."""

import json

import httpx

from voice_harness.bridges.audition import AuditionAgent, Marker, MarkerStream
from voice_harness.bridges.base import VoiceSwitch
from voice_harness.bridges.feedback import FeedbackStore

VOICES = [
    {"id": "kokoro|af_heart", "description": "Heart (American, Female)"},
    {"id": "kokoro|af_bella", "description": "Bella (American, Female)"},
    {"id": "omnivoice|clone:samantha_02", "description": "Cloned: samantha_02 (16 steps)"},
    {"id": "omnivoice|clone:samantha_02@32", "description": "Cloned: samantha_02 (32 steps)"},
    {"id": "voxcpm2|clone:her", "description": "Cloned: her (VoxCPM2)"},
]


def sse(*parts: str) -> bytes:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': p}}]})}\n\n" for p in parts]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


class Server:
    def __init__(self, replies: list[list[str]]):
        self.replies = replies
        self.requests: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        return httpx.Response(200, content=sse(*self.replies.pop(0)))


async def voices():
    return VOICES


def agent(server: Server, tmp_path) -> AuditionAgent:
    return AuditionAgent(base_url="http://x/v1", model="m", api_key="k",
                         transport=httpx.MockTransport(server.handler), voices=voices,
                         current_voice="voxcpm2|clone:her", models=("omnivoice", "voxcpm2"),
                         store=FeedbackStore(tmp_path / "fb.json"), session="s1")


async def run(a, turn_id):
    out = []
    for d in [d async for d in a.replies(turn_id)]:
        if isinstance(d, str) and out and isinstance(out[-1], str):
            out[-1] += d  # join text chunks for readable asserts
        else:
            out.append(d)
    return out


def test_marker_stream_splits_markers_across_chunks():
    s = MarkerStream()
    out = []
    for chunk in ["Noted. {{ra", "te:kokoro|af_heart|2|flat}} Next {", "{voice:kokoro|af_bella}}Hi", " there {not a marker}"]:
        out += s.feed(chunk)
    out.append(s.flush())
    text = "".join(x for x in out if isinstance(x, str))
    marks = [x for x in out if isinstance(x, Marker)]
    assert text == "Noted.  Next Hi there {not a marker}"
    assert marks == [Marker("rate", "kokoro|af_heart|2|flat"), Marker("voice", "kokoro|af_bella")]
    assert marks[0].ids_then(1) == (["kokoro|af_heart"], ["2", "flat"])


async def test_feedback_then_switch_in_one_reply(tmp_path):
    s = Server([["Got it, too flat. {{rate:voxcpm2|clone:her|2|too flat}}",
                 "{{voice:omnivoice|clone:samantha_02}}This is samantha two, on OmniVoice."]])
    a = agent(s, tmp_path)
    await a.send_user_turn("meh, it's flat", 1)
    out = await run(a, 1)
    assert out == ["Got it, too flat. ", VoiceSwitch("omnivoice|clone:samantha_02"),
                   "This is samantha two, on OmniVoice."]
    assert len(s.requests) == 1 and "tools" not in s.requests[0]  # one response, no tool rounds
    assert a.current_voice == "omnivoice|clone:samantha_02"
    assert FeedbackStore(tmp_path / "fb.json").summary()["voxcpm2|clone:her"].mean == 2
    prompt = await a.system()
    assert "rated 2.0/5 x1" in prompt and "too flat" in prompt
    assert "Current voice: omnivoice|clone:samantha_02" in prompt
    # History keeps the markers so the model sees its own pattern next turn.
    assert "{{voice:omnivoice|clone:samantha_02}}" in a.history.messages()[-1]["content"]


async def test_step_variants_hidden_but_accepted(tmp_path):
    s = Server([["{{voice:omnivoice|clone:samantha_02@32}}Thirty two steps now."]])
    a = agent(s, tmp_path)
    prompt = await a.system()
    assert "samantha_02@32" not in prompt.split("Voices (")[1]
    await a.send_user_turn("try more steps", 1)
    assert (await run(a, 1))[0] == VoiceSwitch("omnivoice|clone:samantha_02@32")


async def test_unknown_voice_marker_is_dropped(tmp_path):
    s = Server([["{{voice:nope|x}}Still me."]])
    a = agent(s, tmp_path)
    seen = []
    a.on_event = seen.append
    await a.send_user_turn("try nope", 1)
    assert await run(a, 1) == ["Still me."]
    assert a.current_voice == "voxcpm2|clone:her" and "unknown voice" in seen[0]["error"]


async def test_ab_marker_and_elo(tmp_path):
    s = Server([["B it is. {{ab:voxcpm2|clone:her|omnivoice|clone:samantha_02|b|warmer}}"]])
    a = agent(s, tmp_path)
    await a.send_user_turn("the second one", 1)
    await run(a, 1)
    assert a.events[-1] == {"marker": "ab", "a": "voxcpm2|clone:her",
                            "b": "omnivoice|clone:samantha_02", "winner": "b"}
    assert FeedbackStore(tmp_path / "fb.json").summary()["omnivoice|clone:samantha_02"].ab_wins == 1


def test_store_elo(tmp_path):
    store = FeedbackStore(tmp_path / "fb.json")
    store.compare("omnivoice|clone:samantha_02", "voxcpm2|clone:her", "a")
    store.compare("omnivoice|clone:samantha_02", "voxcpm2|clone:her", "a")
    elo = store.elo()
    assert elo["omnivoice|clone:samantha_02"] > 1500 > elo["voxcpm2|clone:her"]
    summ = FeedbackStore(tmp_path / "fb.json").summary()
    assert (summ["omnivoice|clone:samantha_02"].ab_wins, summ["voxcpm2|clone:her"].ab_losses) == (2, 2)
    store.rate("voxcpm2|clone:her", 1, "muffled")
    assert store.model_summary()["voxcpm2"] == (1, 1.0)


async def test_catalogue_is_clones_only(tmp_path):
    s = Server([["{{voice:kokoro|af_bella}}Still the clone."]])
    a = agent(s, tmp_path)
    voices_part = (await a.system()).split("Voices (")[1]
    assert "kokoro|" not in voices_part
    assert "omnivoice|clone:samantha_02 |" in voices_part and "voxcpm2|clone:her |" in voices_part
    await a.send_user_turn("try bella", 1)
    assert await run(a, 1) == ["Still the clone."]  # non-clone switch refused
    assert "unknown voice" in a.events[-1]["error"]


async def test_default_models_leave_out_voxcpm(tmp_path):
    a = AuditionAgent(base_url="http://x/v1", model="m", api_key="k", voices=voices,
                      current_voice="omnivoice|clone:samantha_02", store=FeedbackStore(tmp_path / "fb.json"))
    voices_part = (await a.system()).split("Voices (")[1]
    assert "omnivoice|clone:samantha_02 |" in voices_part and "voxcpm2|" not in voices_part
    assert not a.known("voxcpm2|clone:her") and a.known("omnivoice|clone:samantha_02@32")


async def test_same_rating_twice_is_recorded_once(tmp_path):
    s = Server([["{{rate:omnivoice|clone:samantha_02|4|warm}}Shortlisted."],
                ["{{rate:omnivoice|clone:samantha_02|4|warm}}It's the 4-bit one."]])
    a = agent(s, tmp_path)
    for turn in (1, 2):
        await a.send_user_turn("it's good" if turn == 1 else "which quant was that?", turn)
        await run(a, turn)
    assert len(FeedbackStore(tmp_path / "fb.json").data["ratings"]) == 1
    assert a.events[-1].get("duplicate")
