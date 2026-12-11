"""Factory for the SmartTurn end-of-turn analyzer."""

from __future__ import annotations

from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3

from voice_harness.core.models import smart_turn_model_path


def make_smart_turn(params: SmartTurnParams | None = None, cpu_count: int = 4):
    return LocalSmartTurnAnalyzerV3(
        smart_turn_model_path=smart_turn_model_path(),
        cpu_count=cpu_count,
        params=params or SmartTurnParams(),
    )
