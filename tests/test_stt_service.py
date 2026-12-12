"""services/stt model selection (STT_MODEL presets, PARAKEET_ONNX_MODEL override)."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("stt_server", Path(__file__).parents[1] / "services/stt/server.py")
stt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stt)


def test_default_is_parakeet_v2():
    assert stt.resolve_model({}) == ("parakeet-tdt-0.6b-v2", "nemo-parakeet-tdt-0.6b-v2", None)


def test_transcribepsy2_loads_the_local_export():
    assert stt.resolve_model({"STT_MODEL": "transcribepsy2-0.6b", "STT_MODEL_DIR": "/m"}) == (
        "transcribepsy2-0.6b", "nemo-conformer-tdt", "/m/transcribepsy2-0.6b")


def test_switch_back_and_legacy_override():
    assert stt.resolve_model({"STT_MODEL": "parakeet-tdt-0.6b-v3"})[1] == "nemo-parakeet-tdt-0.6b-v3"
    assert stt.resolve_model({"STT_MODEL": "transcribepsy2-0.6b", "PARAKEET_ONNX_MODEL": "x"}) == ("x", "x", None)


def test_unknown_model_is_refused():
    with pytest.raises(SystemExit):
        stt.resolve_model({"STT_MODEL": "whisper"})
