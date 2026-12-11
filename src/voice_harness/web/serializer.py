"""WebSocket wire format between the browser client and the pipeline.

Client -> server: binary = PCM16 16 kHz mono (20 ms chunks); text = JSON.
Server -> client: binary = PCM16 24 kHz mono; text = JSON messages:
  {"type": "interrupt"}            stop and discard queued playback now
  {"type": "trace", "event": {...}} a trace event (state changes etc.)
  {"type": "transcript", ...}       transcripts from the turn processor
"""

from __future__ import annotations

import json

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer

IN_RATE = 16000


class HarnessSerializer(FrameSerializer):
    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, OutputAudioRawFrame):
            return frame.audio
        if isinstance(frame, InterruptionFrame):
            return json.dumps({"type": "interrupt"})
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            return json.dumps(frame.message, ensure_ascii=False)
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, bytes):
            if len(data) % 2:
                data = data[:-1]
            return InputAudioRawFrame(audio=data, sample_rate=IN_RATE, num_channels=1)
        try:
            return InputTransportMessageFrame(message=json.loads(data))
        except (json.JSONDecodeError, TypeError):
            return None
