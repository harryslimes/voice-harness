"""WebSocket wire format between the browser client and the pipeline.

Client -> server: binary = PCM16 16 kHz mono (20 ms chunks); text = JSON.
Server -> client: binary = PCM16 24 kHz mono; text = JSON messages:
  {"type": "interrupt"}            stop and discard queued playback now
  {"type": "trace", "event": {...}} a trace event (state changes etc.)
  {"type": "transcript", ...}       transcripts from the turn processor
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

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
OUT_RATE = 24000


class HarnessSerializer(FrameSerializer):
    """record: if given, every outbound audio frame is also written to this WAV, so a
    session's bot audio can be compared byte for byte with what the TTS service made."""

    def __init__(self, record: Path | None = None, on_rate_mismatch=None):
        super().__init__()
        self._record_path = record
        self._wav: wave.Wave_write | None = None
        self._on_rate_mismatch = on_rate_mismatch
        self._warned = False

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, OutputAudioRawFrame):
            if frame.sample_rate != OUT_RATE and not self._warned and self._on_rate_mismatch:
                self._warned = True
                self._on_rate_mismatch(frame.sample_rate)
            if self._record_path is not None:
                if self._wav is None:
                    self._wav = wave.open(str(self._record_path), "wb")  # noqa: SIM115 (closed in close())
                    self._wav.setnchannels(1)
                    self._wav.setsampwidth(2)
                    self._wav.setframerate(frame.sample_rate)
                self._wav.writeframes(frame.audio)
            return frame.audio
        if isinstance(frame, InterruptionFrame):
            return json.dumps({"type": "interrupt"})
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            return json.dumps(frame.message, ensure_ascii=False)
        return None

    def close(self) -> None:
        if self._wav is not None:
            self._wav.close()
            self._wav = None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, bytes):
            if len(data) % 2:
                data = data[:-1]
            return InputAudioRawFrame(audio=data, sample_rate=IN_RATE, num_channels=1)
        try:
            return InputTransportMessageFrame(message=json.loads(data))
        except (json.JSONDecodeError, TypeError):
            return None
