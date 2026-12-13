import json

import httpx

from voice_harness.bridges.openai_compat import OpenAICompatAgent


def sse(*parts: str) -> bytes:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': p}}]})}\n\n" for p in parts]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


class Server:
    def __init__(self):
        self.requests: list[dict] = []
        self.replies: list[list[str]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        assert request.headers["authorization"] == "Bearer k"
        return httpx.Response(200, content=sse(*self.replies.pop(0)))


def agent(server: Server) -> OpenAICompatAgent:
    return OpenAICompatAgent(base_url="http://x/v1", model="m", api_key="k", transport=httpx.MockTransport(server.handler))


async def collect(a, turn_id):
    return "".join([d async for d in a.replies(turn_id)])


async def test_streams_and_keeps_history():
    s = Server()
    s.replies = [["Hel", "lo."], ["Fine."]]
    a = agent(s)
    await a.send_user_turn("hi", 1)
    assert await collect(a, 1) == "Hello."
    await a.send_user_turn("how are you", 2)
    assert await collect(a, 2) == "Fine."
    msgs = s.requests[1]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[2]["content"] == "Hello." and s.requests[1]["stream"] is True


async def test_cancelled_turn_leaves_no_history():
    s = Server()
    s.replies = [["Partial"], ["Merged answer."]]
    a = agent(s)
    await a.send_user_turn("what's the weather", 1)
    await a.cancel(1)
    await a.send_user_turn("what's the weather today and tomorrow", 1)
    assert await collect(a, 1) == "Partial"
    await a.send_user_turn("thanks", 2)
    await collect(a, 2)
    contents = [m["content"] for m in s.requests[1]["messages"][1:]]
    assert contents == ["what's the weather today and tomorrow", "Partial", "thanks"]


async def test_interrupted_reply_recorded_as_heard():
    s = Server()
    s.replies = [["One. ", "Two. ", "Three."], ["Ok."]]
    a = agent(s)
    await a.send_user_turn("count", 1)
    await collect(a, 1)
    await a.interrupted(1, "One.")
    await a.send_user_turn("stop", 2)
    await collect(a, 2)
    assert s.requests[1]["messages"][2]["content"] == "One. [interrupted by the user here]"


async def test_stream_stops_once_interruption_confirmed():
    s = Server()
    s.replies = [["One. ", "Two. ", "Three."]]
    a = agent(s)
    await a.send_user_turn("count", 1)
    got = []
    async for d in a.replies(1):
        got.append(d)
        if len(got) == 1:
            await a.interrupted(1, "One.")
    assert got == ["One. "]
    assert a.messages("next")[2]["content"] == "One. [interrupted by the user here]"


async def test_list_chat_models_filters_non_chat():
    from voice_harness.bridges.openai_compat import list_chat_models

    ids = ["deepseek-v4-flash", "bge-m3", "host-a/gpt-image-1", "host-a/tts-1", "host-a/whisper-1",
           "Qwen4-35B-A3B", "host-a/gpt-4o-mini-transcribe", "host-a/gpt-5.4-mini", "host-b/embed"]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/model/info":  # not a LiteLLM proxy: no route info
            return httpx.Response(404)
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": i} for i in ids]})

    got = await list_chat_models("http://x/v1", "k", transport=httpx.MockTransport(handler))
    assert got == ["deepseek-v4-flash", "host-a/gpt-5.4-mini", "Qwen4-35B-A3B"]


async def test_list_chat_models_drops_dead_litellm_routes():
    from voice_harness.bridges.openai_compat import list_chat_models

    info = [
        {"model_name": "deepseek-v4-flash", "litellm_params": {"model": "deepseek/deepseek-v4-flash"}},
        {"model_name": "host-a/gpt-4o", "litellm_params": {"model": "openai/gpt-4o", "api_base": "http://dead:8000/v1"}},
        {"model_name": "Qwen4-35B-A3B", "litellm_params": {"model": "openai/Qwen4-35B-A3B", "api_base": "http://up:8092/v1"}},
        {"model_name": "old-qwen", "litellm_params": {"model": "openai/gone", "api_base": "http://up:8092/v1"}},
        {"model_name": "keyed", "litellm_params": {"model": "openai/x", "api_base": "http://auth:1/v1"}},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://proxy/v1/models":
            return httpx.Response(200, json={"data": [{"id": d["model_name"]} for d in info]})
        if url == "http://proxy/model/info":
            return httpx.Response(200, json={"data": info})
        if url.startswith("http://dead"):
            return httpx.Response(404)
        if url.startswith("http://up"):
            return httpx.Response(200, json={"data": [{"id": "Qwen4-35B-A3B"}]})
        if url.startswith("http://auth"):
            return httpx.Response(401)
        raise AssertionError(url)

    got = await list_chat_models("http://proxy/v1", "k", transport=httpx.MockTransport(handler))
    assert got == ["deepseek-v4-flash", "keyed", "Qwen4-35B-A3B"]
