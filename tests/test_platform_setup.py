"""Machine setup (platform_setup.py) and its /manage endpoints."""

import json
import re
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from voice_harness import platform_setup as ps
from voice_harness.core.stt_models import STTModel, STTModels
from voice_harness.core.tts import TTSBackend
from voice_harness.web import manage

ROOT = Path(__file__).resolve().parents[1]


def fake_machine(monkeypatch, system, arch, tools, outputs):
    monkeypatch.setattr(ps.platform, "system", lambda: system)
    monkeypatch.setattr(ps.platform, "machine", lambda: arch)
    monkeypatch.setattr(ps.shutil, "which", lambda t: f"/usr/bin/{t}" if t in tools else None)
    monkeypatch.setattr(ps, "_run", lambda argv, timeout=5.0: outputs.get(argv[0], (-1, "")))
    monkeypatch.setattr(ps, "_ram_gb", lambda: 64.0)


def test_gb10_unified_memory_and_cdi_gpu_is_the_nvidia_plan(monkeypatch):
    # what this GB10 really reports: memory [N/A], GPU through CDI, no nvidia runtime
    fake_machine(monkeypatch, "Linux", "aarch64", {"nvidia-smi", "docker", "uv"}, {
        "nvidia-smi": (0, "NVIDIA GB10, [N/A], 580.173.02"),
        "docker": (0, "Server Version: 28\n Runtimes: io.containerd.runc.v2 runc\n CDI devices:\n  cdi: nvidia.com/gpu=all"),
    })
    d = ps.detect()
    assert d["platform"] == "nvidia" and d["gpu"]["unified"] and d["gpu"]["memory_gb"] == 64.0
    assert not d["notes"]


def test_other_nvidia_gpu_is_flagged_untested(monkeypatch):
    fake_machine(monkeypatch, "Linux", "x86_64", {"nvidia-smi", "docker", "uv"}, {
        "nvidia-smi": (0, "NVIDIA GeForce RTX 4090, 24564, 560.1"),
        "docker": (0, "Server Version: 27\n Runtimes: nvidia runc"),
    })
    d = ps.detect()
    assert d["platform"] == "nvidia" and d["gpu"]["memory_gb"] == 24.0 and "untested" in d["notes"][0]


def test_gpu_without_usable_docker_falls_back_to_cpu_with_a_hint(monkeypatch):
    fake_machine(monkeypatch, "Linux", "x86_64", {"nvidia-smi", "docker", "uv"}, {
        "nvidia-smi": (0, "NVIDIA RTX A4000, 16376, 550"),
        "docker": (1, "permission denied while trying to connect to the Docker daemon socket"),
    })
    d = ps.detect()
    assert d["platform"] == "cpu" and "docker group" in d["docker"]["problem"]


def test_apple_silicon_is_the_mac_plan(monkeypatch):
    fake_machine(monkeypatch, "Darwin", "arm64", {"uv"}, {})
    d = ps.detect()
    assert d["platform"] == "mac" and d["gpu"]["unified"]


def test_plans_recommend_what_each_platform_can_run():
    assert ps.recommended("nvidia", "stt") == ["cohere-2", "parakeet-v2"]
    assert ps.recommended("mac", "stt") == ["cohere-2", "parakeet-v2-coreml", "parakeet-v2"]
    assert ps.recommended("cpu", "stt") == ["parakeet-v2"] and ps.recommended("cpu", "tts") == ["kokoro"]
    assert "voxcpm2" not in ps.recommended("nvidia", "tts")  # advanced: needs your own voice clip
    assert any("up -d --build stt-cohere stt tts omnivoice" in c for c in ps.commands("nvidia"))
    assert "scripts/mac.sh install" in ps.commands("mac")
    assert any("services/tts/server.py" in c for c in ps.commands("cpu"))


def test_catalog_matches_compose_and_mac_sh():
    compose = (ROOT / "services/compose.yaml").read_text()
    mac = (ROOT / "scripts/mac.sh").read_text()
    mac_services = re.search(r"^SERVICES=\((.*)\)", mac, re.MULTILINE).group(1).split()
    for c in ps.CATALOG:
        if (r := c.runs.get("nvidia")) and r.service:
            assert re.search(rf"^  {re.escape(r.service)}:$", compose, re.MULTILINE), r.service
            assert f":{r.port}\"" in compose or f"-{r.port}}}:" in compose, (r.service, r.port)
        if (r := c.runs.get("mac")) and r.service:
            assert r.service in mac_services
            assert f"LISTEN_PORT={r.port} " in mac, (r.service, r.port)


def test_choices_validate_save_and_fill_only_what_env_leaves_open(tmp_path):
    f = tmp_path / "setup.json"
    with pytest.raises(ValueError):
        ps.save_choices({**ps.default_choices("cpu"), "stt_models": ["cohere-2"]}, f)  # not on CPU
    with pytest.raises(ValueError):
        ps.save_choices({**ps.default_choices("nvidia"), "smart_turn": "huge"}, f)
    ps.save_choices({**ps.default_choices("nvidia"), "stt_default": "parakeet-v2", "smart_turn": "int8",
                     "tts_default": "omnivoice|auto"}, f)
    env = {"VH_TTS_DEFAULT": "kokoro|am_adam"}
    applied = ps.apply_choices(env, f)
    assert env["VH_TTS_DEFAULT"] == "kokoro|am_adam" and "VH_TTS_DEFAULT" not in applied  # env wins
    assert env["VH_STT_MODELS"] == "cohere-2=http://127.0.0.1:4230,parakeet-v2=http://127.0.0.1:4224"
    assert env["VH_STT_DEFAULT"] == "parakeet-v2" and env["VOICE_HARNESS_SMART_TURN"] == "cpu"
    f.write_text("{not json")
    assert ps.apply_choices({}, f) == {}  # a broken file never stops the server


def test_tts_default_from_env(monkeypatch):
    from voice_harness.core.pipeline import VoiceConfig

    monkeypatch.setenv("VH_TTS_DEFAULT", "omnivoice|auto")
    assert VoiceConfig().tts_default == "omnivoice|auto"


def test_admin_token_file_is_private_and_checked(tmp_path):
    p = tmp_path / "admin-token"
    tok = ps.admin_token(p)
    assert (p.stat().st_mode & 0o777) == 0o600 and ps.admin_token(p) == tok
    assert ps.token_ok(f"Bearer {tok}", p) and not ps.token_ok("Bearer nope", p) and not ps.token_ok(tok, p)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "CHOICES_FILE", tmp_path / "setup.json")
    monkeypatch.setattr(ps, "TOKEN_FILE", tmp_path / "admin-token")
    monkeypatch.setattr(ps, "detect", lambda: {"platform": "nvidia", "os": "Linux", "arch": "aarch64", "notes": []})
    monkeypatch.delenv("VH_SPEECH_API_KEY", raising=False)
    app = FastAPI()
    manage.add_manage(app, backends={"kokoro": TTSBackend("kokoro", "http://127.0.0.1:9", "af_heart")},
                      default_voice="kokoro|af_heart",
                      stt_models=STTModels({"cohere-2": STTModel("cohere-2", "http://127.0.0.1:9", "C")}, "cohere-2"),
                      agent_kind="fake", sessions={"live": 0, "realtime": 0})
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_setup_endpoint_reports_the_plan(client):
    d = (await client.get("/api/setup")).json()
    assert d["platform"] == "nvidia" and d["choices"] is None and d["defaults"]["stt_default"] == "cohere-2"
    assert {c["id"] for c in d["components"] if c["kind"] == "turn"} == {"fp32", "int8"}
    assert (await client.get("/api/setup?platform=mac")).json()["commands"][1] == "scripts/mac.sh install"
    assert (await client.get("/api/setup?platform=amiga")).status_code == 400


async def test_saving_choices_needs_the_admin_token_and_same_origin(client):
    body = ps.default_choices("nvidia")
    assert (await client.post("/api/setup/choices", json=body)).status_code == 401
    tok = ps.admin_token()
    auth = {"Authorization": f"Bearer {tok}"}
    r = await client.post("/api/setup/choices", json=body, headers={**auth, "Origin": "https://evil.example"})
    assert r.status_code == 403
    bad = await client.post("/api/setup/choices", json={**body, "stt_models": ["../../etc"]}, headers=auth)
    assert bad.status_code == 400
    r = await client.post("/api/setup/choices", json=body, headers={**auth, "Origin": "http://t"})
    assert r.status_code == 200 and r.json()["restart_needed"]
    assert json.loads(ps.CHOICES_FILE.read_text())["stt_default"] == "cohere-2"
