"""The management page (/manage) and its read-only /api/status."""

import re
from html.parser import HTMLParser

import httpx
import pytest
from fastapi import FastAPI

from voice_harness.core.stt_models import STTModel, STTModels
from voice_harness.core.tts import TTSBackend
from voice_harness.web import manage

BACKENDS = {"kokoro": TTSBackend("kokoro", "http://k", "af_heart", title="Kokoro"),
            "omnivoice": TTSBackend("omnivoice", "http://o", "auto", title="OmniVoice (MLX)",
                                    profile="omnivoice/mlx")}


def make_client(monkeypatch):
    async def voices(backends):
        return [{"id": "kokoro|af_heart", "backend": "kokoro", "description": "Heart"}]

    async def listing(self, timeout=1.5):
        return [{"id": "cohere-2", "object": "model", "description": "Cohere", "default": True, "available": True}]

    monkeypatch.setattr(manage, "list_voices", voices)
    monkeypatch.setattr(STTModels, "listing", listing)
    app = FastAPI()
    manage.add_manage(app, backends=BACKENDS, default_voice="kokoro|af_heart",
                      stt_models=STTModels({"cohere-2": STTModel("cohere-2", "http://c", "Cohere")}, "cohere-2"),
                      agent_kind="fake", sessions={"live": 1, "realtime": 0})
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_status_reports_engines_models_and_rules(monkeypatch):
    monkeypatch.delenv("VH_SPEECH_API_KEY", raising=False)
    d = (await make_client(monkeypatch).get("/api/status")).json()
    assert d["agent"] == "fake" and d["auth"] is False and d["sessions"] == {"active": 1, "live": 1, "realtime": 0}
    k, o = d["tts"]
    assert (k["id"], k["available"], k["voices"], k["rules"]) == ("kokoro", True, 1, {"ellipsis": "keep"})
    assert (o["available"], o["profile"], o["rules"]) == (False, "omnivoice/mlx", {})  # defaults: no changes
    assert d["stt"]["default"] == "cohere-2" and d["stt"]["models"][0]["available"]
    assert d["normalize"]["default"]["ellipsis"] == "drop" and "kokoro" in d["normalize"]["overrides"]
    assert d["normalize"]["default"]["symbols"]["→"].strip() == "to"


async def test_status_needs_the_key_when_one_is_set(monkeypatch):
    monkeypatch.setenv("VH_SPEECH_API_KEY", "k")
    c = make_client(monkeypatch)
    assert (await c.get("/api/status")).status_code == 401
    r = await c.get("/api/status", headers={"Authorization": "Bearer k"})
    assert r.status_code == 200 and r.json()["auth"] is True
    assert (await c.get("/manage")).status_code == 200  # the page itself is static; it asks for the key


class _Controls(HTMLParser):
    def __init__(self):
        super().__init__()
        self.controls, self.labels, self.landmarks, self.lang = [], set(), set(), None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "html":
            self.lang = a.get("lang")
        if tag in ("input", "select", "textarea"):
            self.controls.append(a.get("id"))
        if tag == "label" and a.get("for"):
            self.labels.add(a["for"])
        if tag in ("main", "nav", "header"):
            self.landmarks.add(tag)


async def test_page_is_labelled_and_versions_its_script(monkeypatch):
    r = await make_client(monkeypatch).get("/manage")
    p = _Controls()
    p.feed(r.text)
    assert p.lang == "en" and {"main", "nav", "header"} <= p.landmarks
    assert p.controls and all(c in p.labels for c in p.controls), p.controls
    assert re.search(r'src="/static/manage\.js\?v=[0-9a-f]{10}"', r.text)


@pytest.mark.parametrize("path", sorted(set(re.findall(r'api\("(/[^"?]+)', (manage.STATIC / "manage.js").read_text()))))
def test_page_only_calls_endpoints_the_server_has(path):
    from voice_harness.server import create_app

    routes = {getattr(r, "path", None) for r in create_app("fake").routes}
    assert path in routes
