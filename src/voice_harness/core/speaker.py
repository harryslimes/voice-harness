"""Speaker verification: is this speech the enrolled owner's voice?

Model: WeSpeaker ECAPA-TDNN (512 channels, large-margin fine-tuned, VoxCeleb2), its ONNX
export (25 MB, 192-dim embeddings), pinned by revision + sha256 and fetched to
``~/.cache/voice-harness/`` on first use, like Smart Turn. It runs on the CPU through
onnxruntime (already a dependency), with Kaldi-style 80-bin log-mel features computed
here in numpy (the same as ``torchaudio.compliance.kaldi.fbank``, which WeSpeaker uses;
tests/test_speaker.py checks the two agree when torchaudio is installed).

A profile is the normalised mean of embeddings of ~3 s chunks of the enrolment speech
(the "centroid"); a segment matches when the cosine similarity of its embedding to the
centroid reaches the threshold. Profiles are JSON files under ``state/speaker/``
(``VH_SPEAKER_DIR``): embeddings only, no audio is kept.

Environment:
  VH_SPEAKER_VERIFICATION=0     turn the feature off (capability reports unavailable)
  VH_SPEAKER_THRESHOLD          default threshold (see DEFAULT_THRESHOLD)
  VH_SPEAKER_THREADS            onnxruntime threads per embedding (default 2)
"""

from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from voice_harness.core.models import PinnedFile, fetch

SAMPLE_RATE = 16000
ECAPA512_LM = PinnedFile(
    repo="Wespeaker/wespeaker-ecapa-tdnn512-LM",
    revision="a2f3dcb1c8702caccc7a55ceb57f5e8d1842112b",
    filename="voxceleb_ECAPA512_LM.onnx",
    sha256="d71b85d9b48058ef68004f04f1b78acebefb9dfcf542e19b976a12a5ad1f10b0",
)
# Cosine similarity to the centroid at or above which a segment is the owner's.
# Chosen from tests/test_speaker.py's measurements (see the README, "Speaker verification").
DEFAULT_THRESHOLD = float(os.environ.get("VH_SPEAKER_THRESHOLD", "0.35"))
MIN_ENROLL_SECONDS = 20  # speech needed for quality "good"
CHUNK_S = 1.0  # enrolment speech is embedded in chunks of this length (1 s suits the short
# windows realtime decides on better than 3 s chunks: measured in scripts/speaker_eval.py)
# Speech under FULL_S is judged against a lower threshold, down to SHORT_MARGIN less at
# SHORT_S: a short clip's embedding scores lower for everyone, the owner included.
FULL_S, SHORT_S, SHORT_MARGIN = 1.0, 0.5, 0.1
PROFILE_DIR = Path(os.environ.get("VH_SPEAKER_DIR", "state/speaker"))
THREADS = int(os.environ.get("VH_SPEAKER_THREADS", "2"))


def enabled() -> bool:
    return os.environ.get("VH_SPEAKER_VERIFICATION", "1").lower() not in ("0", "false", "off", "no")


# ---- features ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _mel_banks(num_bins: int = 80, n_fft: int = 512, rate: int = SAMPLE_RATE,
               low: float = 20.0) -> np.ndarray:
    """Kaldi's triangular mel filters (in mel space), shape (num_bins, n_fft // 2 + 1)."""
    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    half = n_fft // 2
    m_low, m_high = mel(low), mel(rate / 2)
    delta = (m_high - m_low) / (num_bins + 1)
    bins = mel(np.arange(half) * rate / n_fft)
    left = m_low + np.arange(num_bins)[:, None] * delta
    center, right = left + delta, left + 2 * delta
    up = (bins - left) / (center - left)
    down = (right - bins) / (right - center)
    w = np.maximum(0.0, np.minimum(up, down))
    return np.pad(w, ((0, 0), (0, 1))).astype(np.float32)  # Kaldi leaves the Nyquist bin out


@lru_cache(maxsize=1)
def _hamming(n: int = 400) -> np.ndarray:
    return (0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / (n - 1))).astype(np.float32)


def fbank(samples: np.ndarray) -> np.ndarray:
    """``torchaudio.compliance.kaldi.fbank(x, num_mel_bins=80, window_type="hamming",
    dither=0)`` for 16 kHz audio on the int16 scale: (frames, 80) float32."""
    x = np.asarray(samples, dtype=np.float32)
    flen, shift = 400, 160
    n = 1 + (len(x) - flen) // shift if len(x) >= flen else 0
    if n <= 0:
        return np.zeros((0, 80), np.float32)
    idx = np.arange(flen)[None, :] + shift * np.arange(n)[:, None]
    frames = x[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = np.concatenate([frames[:, :1] * (1 - 0.97), frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1)
    frames = frames * _hamming(flen)
    power = np.abs(np.fft.rfft(frames, n=512, axis=1)).astype(np.float32) ** 2
    # Each filter covers a few bins: summing those beats a matrix product, which numpy
    # hands to a multi-threaded BLAS whose threads then spin (~10x the CPU for 2 s of audio).
    mel = np.empty((n, 80), np.float32)
    for i, (lo, hi, w) in enumerate(_mel_bands()):
        mel[:, i] = (power[:, lo:hi] * w).sum(axis=1)
    return np.log(np.maximum(mel, np.finfo(np.float32).eps)).astype(np.float32)


@lru_cache(maxsize=1)
def _mel_bands() -> list[tuple[int, int, np.ndarray]]:
    out = []
    for row in _mel_banks():
        nz = np.nonzero(row)[0]
        lo, hi = int(nz[0]), int(nz[-1]) + 1
        out.append((lo, hi, row[lo:hi].copy()))
    return out


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    """PCM16 bytes -> samples on the int16 scale (what WeSpeaker feeds its fbank)."""
    return np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32)


# ---- model --------------------------------------------------------------------------------
class SpeakerEncoder:
    """ECAPA-TDNN embeddings on the CPU. Thread-safe; load() is lazy and cached."""

    def __init__(self, model_path: str | None = None, threads: int = THREADS):
        self._path = model_path
        self._threads = threads
        self._session = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._session is None:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self._threads
                opts.inter_op_num_threads = 1
                # idle threads sleep instead of spinning: calls are seconds apart, and
                # spinning after each one cost ~20% of a core for nothing
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                path = self._path or str(fetch(ECAPA512_LM))
                self._session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        return self._session

    def embed(self, samples: np.ndarray) -> np.ndarray:
        """Unit-length 192-dim embedding of 16 kHz samples (int16 scale)."""
        feats = fbank(samples)
        if len(feats) < 10:  # under ~0.1 s: pad so the model has something to pool
            feats = np.pad(feats, ((0, 10 - len(feats)), (0, 0)), mode="edge") if len(feats) else \
                np.zeros((10, 80), np.float32)
        feats = feats - feats.mean(axis=0, keepdims=True)  # CMN, as WeSpeaker does
        emb = self.load().run(None, {"feats": feats[None]})[0][0]
        return _unit(emb)

    def embed_pcm(self, pcm: bytes) -> np.ndarray:
        return self.embed(pcm16_to_float(pcm))


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(_unit(a), _unit(b)))


_ENCODER: SpeakerEncoder | None = None


def encoder() -> SpeakerEncoder:
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = SpeakerEncoder()
    return _ENCODER


# ---- speech / quality ---------------------------------------------------------------------
def speech_frames(samples: np.ndarray, frame: int = 480) -> tuple[np.ndarray, float]:
    """Frames (30 ms) that carry speech-level energy, and the estimated SNR in dB.

    Energy based: a frame is speech when it is within 30 dB of the loud end of the clip
    and well above its noise floor. Good enough to count enrolment seconds and cut
    silences out; the realtime path uses Silero's segments instead."""
    n = len(samples) // frame
    if n == 0:
        return np.zeros(0, bool), 0.0
    fr = samples[: n * frame].reshape(n, frame)
    db = 10 * np.log10(np.mean(fr.astype(np.float64) ** 2, axis=1) + 1.0)
    floor, peak = np.percentile(db, 10), np.percentile(db, 95)
    thresh = max(floor + 6.0, peak - 30.0, 30.0)  # 30 dB ~ -60 dBFS on the int16 scale
    speech = db > thresh
    snr = float(np.median(db[speech]) - floor) if speech.any() else 0.0
    return speech, snr


def speech_only(samples: np.ndarray, frame: int = 480, pad: int = 3) -> np.ndarray:
    """``samples`` with the long silences removed (a little padding kept around speech)."""
    speech, _ = speech_frames(samples, frame)
    if not speech.any():
        return samples[:0]
    keep = np.convolve(speech.astype(int), np.ones(2 * pad + 1, int), mode="same") > 0
    return samples[: len(keep) * frame].reshape(len(keep), frame)[keep].reshape(-1)


# ---- WAV input ----------------------------------------------------------------------------
class BadAudio(ValueError):
    pass


def read_wav(data: bytes) -> np.ndarray:
    """A WAV clip -> 16 kHz mono samples on the int16 scale. The contract is 16 kHz mono
    PCM16; other rates and stereo are converted rather than refused."""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            ch, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as e:
        raise BadAudio(f"not a PCM WAV file: {e}") from e
    if width != 2:
        raise BadAudio(f"expected 16-bit PCM, got {8 * width}-bit")
    x = np.frombuffer(raw[: len(raw) // (2 * ch) * 2 * ch], dtype="<i2").astype(np.float32)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if rate != SAMPLE_RATE:
        import soxr

        x = soxr.resample(x, rate, SAMPLE_RATE).astype(np.float32)
    return x


# ---- profiles -----------------------------------------------------------------------------
@dataclass
class Profile:
    profile_id: str
    centroid: np.ndarray
    seconds: float
    quality: str
    message: str
    created: float = field(default_factory=time.time)
    clips: int = 1
    snr_db: float | None = None
    consistency: float | None = None  # mean cosine of the chunks to the centroid

    def info(self) -> dict:
        return {"profile_id": self.profile_id, "seconds": round(self.seconds, 1), "quality": self.quality,
                "message": self.message, "created": self.created, "clips": self.clips,
                "snr_db": None if self.snr_db is None else round(self.snr_db, 1),
                "consistency": None if self.consistency is None else round(self.consistency, 3),
                "threshold": DEFAULT_THRESHOLD}

    def to_json(self) -> dict:
        return {**self.info(), "centroid": [round(float(v), 6) for v in self.centroid],
                "model": ECAPA512_LM.filename}

    @classmethod
    def from_json(cls, d: dict) -> Profile:
        return cls(profile_id=d["profile_id"], centroid=_unit(np.array(d["centroid"], np.float32)),
                   seconds=float(d["seconds"]), quality=d["quality"], message=d.get("message", ""),
                   created=float(d.get("created", 0)), clips=int(d.get("clips", 1)),
                   snr_db=d.get("snr_db"), consistency=d.get("consistency"))


_ID = re.compile(r"^spk_[0-9a-f]{20}$")


class ProfileStore:
    def __init__(self, root: Path = PROFILE_DIR):
        self.root = Path(root)

    def _path(self, pid: str) -> Path | None:
        return self.root / f"{pid}.json" if _ID.match(pid or "") else None

    def get(self, pid: str) -> Profile | None:
        p = self._path(pid)
        if p is None or not p.exists():
            return None
        return Profile.from_json(json.loads(p.read_text()))

    def save(self, prof: Profile) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        p = self._path(prof.profile_id)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(prof.to_json()))
        tmp.replace(p)

    def delete(self, pid: str) -> bool:
        p = self._path(pid)
        if p is None or not p.exists():
            return False
        p.unlink()
        return True


def enroll(clips: list[np.ndarray], enc: SpeakerEncoder | None = None) -> Profile:
    """A profile from one or more clips of the owner talking (16 kHz, int16 scale)."""
    enc = enc or encoder()
    chunk = int(CHUNK_S * SAMPLE_RATE)
    embs, seconds, snrs = [], 0.0, []
    for clip in clips:
        _, snr = speech_frames(clip)
        speech = speech_only(clip)
        if len(speech) < SAMPLE_RATE // 2:
            continue
        seconds += len(speech) / SAMPLE_RATE
        snrs.append((snr, len(speech)))
        starts = range(0, max(1, len(speech) - chunk // 2), chunk)
        for s in starts:
            piece = speech[s: s + chunk]
            if len(piece) >= SAMPLE_RATE:  # a tail under 1 s adds noise, not information
                embs.append(enc.embed(piece))
        if not embs or len(speech) < SAMPLE_RATE:
            embs.append(enc.embed(speech))
    pid = f"spk_{uuid.uuid4().hex[:20]}"
    if not embs:
        return Profile(pid, np.zeros(192, np.float32), 0.0, "too_short",
                       "No speech found in the recording. Record again, closer to the microphone.")
    centroid = _unit(np.mean(embs, axis=0))
    consistency = float(np.mean([cosine(e, centroid) for e in embs]))
    snr = sum(s * n for s, n in snrs) / max(1, sum(n for _, n in snrs))
    if seconds < MIN_ENROLL_SECONDS:
        quality, message = "too_short", (
            f"Only {seconds:.0f} s of speech; {MIN_ENROLL_SECONDS} s or more makes recognition reliable. "
            "It will work, but record more for better results.")
    elif snr < 15 or (len(embs) >= 3 and consistency < 0.6):
        quality, message = "noisy", (
            "The recording is noisy or has other voices in it"
            f" (signal to noise {snr:.0f} dB, consistency {consistency:.2f}). "
            "Record again somewhere quiet, with only you talking.")
    else:
        quality, message = "good", f"Enrolled from {seconds:.0f} s of speech."
    return Profile(pid, centroid, seconds, quality, message, clips=len(clips), snr_db=snr,
                   consistency=consistency)


def effective_threshold(threshold: float, seconds: float) -> float:
    """The threshold for ``seconds`` of audio (see SHORT_MARGIN)."""
    short = min(1.0, max(0.0, (FULL_S - seconds) / (FULL_S - SHORT_S)))
    return threshold - SHORT_MARGIN * short


@dataclass
class Verdict:
    match: bool
    score: float
    threshold: float


def verify(prof: Profile, samples: np.ndarray, threshold: float | None = None,
           enc: SpeakerEncoder | None = None) -> Verdict:
    th = DEFAULT_THRESHOLD if threshold is None else threshold
    speech = speech_only(samples)
    x = speech if len(speech) >= SAMPLE_RATE // 2 else samples
    score = cosine((enc or encoder()).embed(x), prof.centroid)
    return Verdict(score >= effective_threshold(th, len(x) / SAMPLE_RATE), score, th)


# ---- realtime filter ----------------------------------------------------------------------
@dataclass
class SpeakerFilter:
    """Per-connection setting (session.update ``speaker_filter``)."""
    profile_id: str
    centroid: np.ndarray
    enabled: bool = True
    threshold: float = DEFAULT_THRESHOLD
    encoder: SpeakerEncoder | None = None

    def view(self) -> dict:
        return {"profile_id": self.profile_id, "enabled": self.enabled, "threshold": self.threshold}

    def score(self, pcm: bytes) -> float:
        return cosine((self.encoder or encoder()).embed_pcm(pcm), self.centroid)
