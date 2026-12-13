"""Assemble the voice pipeline.

  transport.input -> TurnProcessor -> AgentBridgeProcessor -> LLMTextProcessor
    -> TTS -> PlaybackObserver -> transport.output
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field

from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.tts_service import TTSService

from voice_harness.bridges.base import AgentBridge
from voice_harness.core.agent import AgentBridgeProcessor
from voice_harness.core.playback import PlaybackObserver
from voice_harness.core.speech import SKIP_TEXT_TYPES, TTS_TEXT_TRANSFORMS, make_text_processor
from voice_harness.core.state import TurnStateTracker
from voice_harness.core.stt import STTClient
from voice_harness.core.stt_models import STTModels, SwitchableSTT
from voice_harness.core.tts import HttpTTSService, TTSBackend
from voice_harness.core.turn import TurnParams, TurnProcessor
from voice_harness.core.turn_analyzer import make_smart_turn


def tts_backends_from_env(backends: dict[str, TTSBackend], env=None) -> dict[str, TTSBackend]:
    """Apply VH_TTS_URLS ("name=url,..." moves a backend), VH_TTS_EXTRA ("new=base@url,..."
    adds a copy of backend ``base`` at ``url``, e.g. omnivoice-torch=omnivoice@http://127.0.0.1:4236)
    VH_TTS_TITLES ("name=Title,..." renames an engine in voice pickers, e.g. the Mac's
    omnivoice=OmniVoice (MLX); voice ids stay the same) and VH_TTS_PROFILES ("name=profile,..."
    picks the text normalisation rules, e.g. the Mac's omnivoice=omnivoice/mlx; core/normalize.py)."""
    env = os.environ if env is None else env
    out = dict(backends)
    for part in filter(None, (p.strip() for p in env.get("VH_TTS_URLS", "").split(","))):
        name, _, url = part.partition("=")
        if name.strip() not in out or not url.strip():
            raise ValueError(f"VH_TTS_URLS: unknown backend or missing url in {part!r}")
        out[name.strip()] = dataclasses.replace(out[name.strip()], url=url.strip().rstrip("/"))
    for part in filter(None, (p.strip() for p in env.get("VH_TTS_EXTRA", "").split(","))):
        name, _, rest = part.partition("=")
        base, _, url = rest.partition("@")
        name, base, url = name.strip(), base.strip(), url.strip().rstrip("/")
        if not name or base not in out or not url:
            raise ValueError(f"VH_TTS_EXTRA: expected new=base@url with a known base, got {part!r}")
        b = out[base]
        out[name] = dataclasses.replace(b, name=name, url=url, title=f"{b.title or b.name} ({name})")
    for part in filter(None, (p.strip() for p in env.get("VH_TTS_TITLES", "").split(","))):
        name, _, title = part.partition("=")
        if name.strip() not in out or not title.strip():
            raise ValueError(f"VH_TTS_TITLES: unknown backend or missing title in {part!r}")
        out[name.strip()] = dataclasses.replace(out[name.strip()], title=title.strip())
    for part in filter(None, (p.strip() for p in env.get("VH_TTS_PROFILES", "").split(","))):
        name, _, profile = part.partition("=")
        if name.strip() not in out or not profile.strip():
            raise ValueError(f"VH_TTS_PROFILES: unknown backend or missing profile in {part!r}")
        out[name.strip()] = dataclasses.replace(out[name.strip()], profile=profile.strip())
    return out


@dataclass
class VoiceConfig:
    """Defaults follow Muse's tuned voice_config.json."""

    # Speech-to-text models (core/stt_models.py; VH_STT_MODELS / VH_STT_DEFAULT): by default
    # Cohere Transcribe 2 (services/stt-cohere, :4230) and Parakeet v2 (services/stt, :4224).
    stt_models: STTModels = field(default_factory=STTModels.from_env)
    tts_backends: dict[str, TTSBackend] = field(
        default_factory=lambda: tts_backends_from_env({
            "kokoro": TTSBackend("kokoro", "http://127.0.0.1:4225", "af_heart", speed=1.2, title="Kokoro"),
            "omnivoice": TTSBackend("omnivoice", "http://127.0.0.1:4226", "auto", speed=1.0,
                                    title="OmniVoice"),
            "voxcpm2": TTSBackend("voxcpm2", "http://127.0.0.1:4227", "clone:her", kind="voxcpm",
                                  title="VoxCPM2"),
            "breeze": TTSBackend("breeze", "http://127.0.0.1:4228", "clone:her_soft", kind="voxcpm",
                                  gen_speed=2.2, title="Breeze TTS 2 (4-bit)"),  # int4: 0.44x real time on GB10
            "breeze16": TTSBackend("breeze16", "http://127.0.0.1:4229", "clone:her_soft", kind="voxcpm",
                                    gen_speed=0.9, title="Breeze TTS 2 (bf16)"),  # bf16: 1.1x real time
            "voxcpm": TTSBackend("voxcpm", "http://127.0.0.1:8999", "her", kind="voxcpm",
                                 label="Cloned: her (VoxCPM 1.5)", title="VoxCPM 1.5"),
        })
    )
    # the voice when a client names none (VH_TTS_DEFAULT; `voice-harness setup` / /manage can set it)
    tts_default: str = field(default_factory=lambda: os.environ.get("VH_TTS_DEFAULT", "").strip() or "kokoro|af_heart")
    vad: VADParams = field(
        default_factory=lambda: VADParams(confidence=0.5, start_secs=0.2, stop_secs=0.2, min_volume=0.6)
    )
    smart_turn: SmartTurnParams = field(
        default_factory=lambda: SmartTurnParams(stop_secs=1.0, pre_speech_ms=500)
    )
    turn: TurnParams = field(default_factory=TurnParams)


@dataclass
class Components:
    stt: STTClient
    tts: TTSService
    vad: VADAnalyzer
    turn_analyzer: BaseTurnAnalyzer


def default_components(cfg: VoiceConfig, *, voice: str | None = None, trace=None,
                       stt: STTClient | None = None) -> Components:
    return Components(
        stt=stt or SwitchableSTT(cfg.stt_models, trace=trace),
        tts=HttpTTSService(
            backends=cfg.tts_backends,
            voice=voice,
            default=cfg.tts_default,
            trace=trace,
            skip_text_types=SKIP_TEXT_TYPES,
            text_transforms=TTS_TEXT_TRANSFORMS,
        ),
        vad=SileroVADAnalyzer(params=cfg.vad),
        turn_analyzer=make_smart_turn(cfg.smart_turn),
    )


def build_pipeline(
    *,
    transport_in: FrameProcessor,
    transport_out: FrameProcessor,
    bridge: AgentBridge,
    tracker: TurnStateTracker,
    components: Components,
    turn_params: TurnParams | None = None,
) -> Pipeline:
    return Pipeline(
        [
            transport_in,
            TurnProcessor(
                tracker=tracker,
                stt=components.stt,
                vad=components.vad,
                turn_analyzer=components.turn_analyzer,
                params=turn_params,
            ),
            AgentBridgeProcessor(bridge=bridge, tracker=tracker),
            make_text_processor(),
            components.tts,
            PlaybackObserver(tracker=tracker),
            transport_out,
        ]
    )
