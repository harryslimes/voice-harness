from voice_harness.core.models import SMART_TURN_V3_2, _sha256, fetch
from voice_harness.core.turn_analyzer import make_smart_turn


def test_smart_turn_is_pinned_v3_2_fp32():
    path = fetch(SMART_TURN_V3_2)
    assert path.name == "smart-turn-v3.2-gpu.onnx"
    assert _sha256(path) == SMART_TURN_V3_2.sha256


def test_analyzer_loads_pinned_model():
    analyzer = make_smart_turn()
    shape = analyzer._session.get_inputs()[0].shape
    assert shape[1:] == [80, 800]
