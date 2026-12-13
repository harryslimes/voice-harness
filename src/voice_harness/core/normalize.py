"""Text normalisation before TTS: what reaches a voice engine is something it can say.

Applied to everything spoken (live turns, Realtime, /v1/audio/speech) in the voice
server, so every client benefits. The text shown to clients is not changed; only
what the engine is asked to say.

Order:
  1. Pronunciations: the user's file (``state/pronunciations.txt``, or VH_PRONUNCIATIONS)
     then the built-in defaults. Whole words/phrases, case-insensitive; an entry can
     also give an emoji a spoken form ("👍 = thumbs up"). The file is re-read when it
     changes, so edits apply to the next sentence without a restart.
  2. Numbers with units and symbols: 20°C, 50%, 200ms, 16 GB, 0.6B, 2.1x, 10–20, $5.
  3. Ellipses (… or ...): dropped mid-sentence, a full stop at the end of the text.
     Engines differ: OmniVoice paused for up to 0.8 s on "Sent to … line".
  4. Remaining symbols: → & ± × ≈ ≤ ≥ ≠ •
  5. Emoji and other pictographs are dropped (they came out as noise).

Markdown, code and paths are out of scope: clients strip chat markup before sending.

Per-engine rules: DEFAULT holds the rules every engine gets; PROFILES holds overrides,
keyed by profile name, which is the backend name unless the backend sets another
(TTSBackend.profile, or VH_TTS_PROFILES="omnivoice=omnivoice/mlx" on the Mac).
A profile only lists what it changes. For profile "omnivoice/mlx" and voice
"clone:her@32" these keys are tried, general first, each overriding the last:
"omnivoice", "omnivoice|clone:her", "omnivoice/mlx", "omnivoice/mlx|clone:her".
"""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

PRONUNCIATIONS_FILE = Path(os.environ.get("VH_PRONUNCIATIONS", "state/pronunciations.txt"))

# Built-in pronunciations (the user's file wins on the same key).
DEFAULT_PRONUNCIATIONS: dict[str, str] = {
    "e.g.": "for example",
    "i.e.": "that is",
    "etc.": "et cetera",
    "vs.": "versus",
    "vs": "versus",
    "approx.": "approximately",
    "w/": "with",
    "w/o": "without",
}

FILE_HEADER = """\
# Pronunciations for the voice server: one entry per line, "written = spoken".
# Whole words or phrases, matched case-insensitively; applied to everything the
# voices say (live page, Realtime, /v1/audio/speech). Lines starting with # are
# comments. Edits apply to the next sentence spoken; no restart needed.
#
#   nginx = engine X
#   👍 = thumbs up
"""


@dataclass(frozen=True)
class Profile:
    """Normalisation rules. In PROFILES, None (or no symbols entry) means "as DEFAULT"."""

    currency: bool | None = None  # "$5" -> "5 dollars"
    units: bool | None = None  # "200ms" -> "200 milliseconds"
    ellipsis: str | None = None  # "drop" (mid-sentence gone, a full stop at the end) or "keep" ("...")
    emoji: bool | None = None  # True: drop emoji and pictographs
    symbols: dict[str, str] = field(default_factory=dict)  # symbol -> spoken; "" drops it

    def over(self, base: Profile) -> Profile:
        """This profile's settings on top of ``base``."""
        set_ = {k: v for k, v in vars(self).items() if k != "symbols" and v is not None}
        return replace(base, **set_, symbols={**base.symbols, **self.symbols})


ELLIPSIS_MODES = ("drop", "keep")

# -- pronunciation file ------------------------------------------------------------


def parse_pronunciations(text: str) -> tuple[dict[str, str], list[str]]:
    """``written = spoken`` lines -> ({written: spoken}, [problems])."""
    out: dict[str, str] = {}
    problems: list[str] = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            problems.append(f"line {n}: no '=' in {line[:60]!r}")
            continue
        written, spoken = (p.strip() for p in line.split("=", 1))
        if not written:
            problems.append(f"line {n}: nothing before '='")
            continue
        out[written] = spoken
    return out, problems


class Pronunciations:
    """Defaults + the user's file, re-read when its modification time changes."""

    def __init__(self, path: Path = PRONUNCIATIONS_FILE, defaults: dict[str, str] | None = None):
        self.path = Path(path)
        self.defaults = dict(DEFAULT_PRONUNCIATIONS if defaults is None else defaults)
        self._mtime: float | None = None
        self._user: dict[str, str] = {}
        self._pattern: re.Pattern | None = None
        self._table: dict[str, str] = {}
        self._lock = threading.Lock()
        self._compile()

    def entries(self) -> dict[str, str]:
        self._refresh()
        return {**self.defaults, **self._user}

    def _refresh(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            mtime = None
        if mtime == self._mtime:
            return
        with self._lock:
            self._mtime = mtime
            try:
                self._user = parse_pronunciations(self.path.read_text(encoding="utf-8"))[0] if mtime else {}
            except OSError:
                self._user = {}
            self._compile()

    def _compile(self) -> None:
        table = {k.lower(): v for k, v in {**self.defaults, **self._user}.items()}
        if not table:
            self._pattern, self._table = None, {}
            return
        alts = []
        for k in sorted(table, key=len, reverse=True):  # longest first: "w/o" before "w/"
            e = re.escape(k)
            # word boundaries only where the entry starts/ends with a word character
            alts.append((r"(?<!\w)" if k[0].isalnum() else "") + e + (r"(?!\w)" if k[-1].isalnum() else ""))
        self._pattern = re.compile("|".join(alts), re.IGNORECASE)
        self._table = table

    def apply(self, text: str) -> str:
        self._refresh()
        if self._pattern is None:
            return text
        return self._pattern.sub(lambda m: self._table.get(m.group(0).lower(), m.group(0)), text)


# -- numbers, units, symbols ------------------------------------------------------------

_NUM = r"(\d+(?:[.,]\d+)*)"
UNITS = {
    # single letters ("s", "m", "g") are left out: "1990s", "5m" (minutes? million?)
    "ms": "milliseconds", "sec": "seconds", "secs": "seconds", "min": "minutes", "mins": "minutes",
    "h": "hours", "hr": "hours", "hrs": "hours", "km": "kilometres", "cm": "centimetres", "mm": "millimetres",
    "kg": "kilograms", "mph": "miles per hour", "km/h": "kilometres per hour",
    "kb": "kilobytes", "mb": "megabytes", "gb": "gigabytes", "tb": "terabytes",
    "kib": "kibibytes", "mib": "mebibytes", "gib": "gibibytes", "tib": "tebibytes",
    "hz": "hertz", "khz": "kilohertz", "mhz": "megahertz", "ghz": "gigahertz",
    "kw": "kilowatts",
}
# Model-size style suffixes, case-sensitive: 0.6B, 35B, 250M, 16k
SCALE = {"B": "billion", "M": "million", "K": "thousand", "k": "thousand"}
CURRENCY = {"$": "dollars", "£": "pounds", "€": "euros", "¥": "yen"}

_UNIT_RE = re.compile(_NUM + r"\s?(" + "|".join(sorted(map(re.escape, UNITS), key=len, reverse=True)) + r")(?![\w/])",
                      re.IGNORECASE)
_SCALE_RE = re.compile(_NUM + r"([BMKk])(?![\w])")
_TIMES_RE = re.compile(_NUM + r"\s?[x×](?![\w])")
_DEG_RE = re.compile(_NUM + r"\s?°\s?([CF])?(?![\w])")
_PCT_RE = re.compile(_NUM + r"\s?%")
_CUR_RE = re.compile(r"([$£€¥])\s?" + _NUM + r"(?:\s?([kKmMbB]n?)(?!\w))?")
_RANGE_RE = re.compile(_NUM + r"\s?[–—]\s?" + _NUM)  # 10–20 (en/em dash only: "2026-12-12" is a date)
_MUL_RE = re.compile(r"(\d)\s?×\s?(\d)")
_PLUS_RE = re.compile(r"(\d)\s?\+\s?(\d)")
_NUMBER_SIGN_RE = re.compile(r"#(\d)")

SYMBOLS = [
    ("→", " to "), ("⇒", " to "), ("⟶", " to "), ("➔", " to "), ("->", " to "), ("=>", " to "),
    ("←", " from "), ("↔", " to and from "),
    ("&", " and "), ("±", " plus or minus "), ("÷", " divided by "), ("×", " times "),
    ("≈", " about "), ("≤", " less than or equal to "), ("≥", " at least "), ("≠", " not equal to "),
    ("—", ", "), ("–", ", "), ("•", ", "), ("·", ", "),
    ("½", " a half"), ("¼", " a quarter"), ("¾", " three quarters"),
    ("°", " degrees"), ("§", " section "), ("@", " at "),
]
_TILDE_NUM = re.compile(r"~\s?(\d)")
# "…" or three or more dots (". . ." too), not between digits ("1...10" is a range)
_ELLIPSIS = r"(?<!\d)(?:…|\.{3,}|\.(?:\s\.){2,})"
_ELLIPSIS_END_RE = re.compile(r"\s*" + _ELLIPSIS + r"(?=[\"'”’)\]]*\s*$)")
_ELLIPSIS_RE = re.compile(r"\s*" + _ELLIPSIS + r"(?!\d)\s*")

# The rules every engine gets ...
DEFAULT = Profile(currency=True, units=True, ellipsis="drop", emoji=True, symbols=dict(SYMBOLS))

# ... and per-engine (or per-voice) overrides of them; see the module docstring for keys.
PROFILES: dict[str, Profile] = {
    # Kokoro makes "..." a short natural pause (0.3 s, against OmniVoice's 0.5-0.8 s).
    "kokoro": Profile(ellipsis="keep"),
}


def profile_for(engine: str = "", voice: str = "") -> Profile:
    """The rules for ``engine`` (a backend's profile name) speaking ``voice``."""
    voice = voice.split("@", 1)[0]  # "clone:her@32": steps don't change the text rules
    parts = [p for p in engine.split("/") if p]
    prof = DEFAULT
    for i in range(1, len(parts) + 1):
        name = "/".join(parts[:i])
        for key in (name, f"{name}|{voice}" if voice else None):
            if key and key in PROFILES:
                prof = PROFILES[key].over(prof)
    if prof.ellipsis not in ELLIPSIS_MODES:
        raise ValueError(f"ellipsis must be one of {ELLIPSIS_MODES}, got {prof.ellipsis!r}")
    return prof


def _ellipses(text: str, mode: str) -> str:
    if mode == "keep":
        return re.sub(_ELLIPSIS, "...", text)
    text = _ELLIPSIS_END_RE.sub(".", text)
    # mid-sentence: gone, leaving one space ("Sent to … line" -> "Sent to line")
    return _ELLIPSIS_RE.sub(lambda m: "" if m.start() == 0 or m.end() == len(text) else " ", text)

# Emoji and pictographs (plus the joiners/selectors that build them)
_EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"  # emoji, symbols & pictographs, flags, extended-A
    "\U00002600-\U000027BF"  # misc symbols, dingbats (☀ ✓ ✨ ❤)
    "\U00002B00-\U00002BFF"  # arrows/stars block (⭐ ⬆)
    "\U00002300-\U000023FF"  # misc technical (⌚ ⏰ ⏩)
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U0000200D"  # zero-width joiner
    "\U000020E3"  # combining keycap
    "\U0000E000-\U0000F8FF"  # private use (icon fonts)
    "]+"
)


def _scale(m: re.Match) -> str:
    return f"{m.group(1)} {SCALE[m.group(2)]}"


def _currency(m: re.Match) -> str:
    sym, num, mag = m.group(1), m.group(2), (m.group(3) or "").lower()
    mag = {"k": " thousand", "m": " million", "mn": " million", "b": " billion", "bn": " billion"}.get(mag, "")
    return f"{num}{mag} {CURRENCY[sym]}"


def normalize(text: str, backend: str = "", pronunciations: Pronunciations | None = None,
              voice: str = "") -> str:
    """What ``backend`` (a profile name) should be asked to say for ``text`` in ``voice``.
    May return "" (nothing to say)."""
    prof = profile_for(backend, voice)
    if pronunciations is not None:
        text = pronunciations.apply(text)
    text = _DEG_RE.sub(lambda m: f"{m.group(1)} degrees"
                       + {"C": " Celsius", "F": " Fahrenheit"}.get(m.group(2) or "", ""), text)
    text = _PCT_RE.sub(r"\1 percent", text)
    if prof.currency:
        text = _CUR_RE.sub(_currency, text)
    text = _RANGE_RE.sub(r"\1 to \2", text)
    text = _MUL_RE.sub(r"\1 times \2", text)
    text = _PLUS_RE.sub(r"\1 plus \2", text)
    text = _TIMES_RE.sub(r"\1 times", text)
    text = _SCALE_RE.sub(_scale, text)
    if prof.units:
        text = _UNIT_RE.sub(lambda m: f"{m.group(1)} {UNITS[m.group(2).lower()]}", text)
    text = _NUMBER_SIGN_RE.sub(r"number \1", text)
    text = _TILDE_NUM.sub(r"about \1", text)
    for sym, spoken in prof.symbols.items():
        text = text.replace(sym, spoken)
    if prof.emoji:
        text = _EMOJI_RE.sub(" ", text)
    text = _ellipses(text, prof.ellipsis)  # after emoji: "Done… 👍" ends with the ellipsis
    # tidy: spaces, space before punctuation, doubled commas, leading punctuation
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"([.!?])(\s+\.(?!\.))+(?=\s|$)", r"\1", text)  # "Great. . Enjoy" -> "Great. Enjoy"
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([,;:])(\s*[,;:])+", r"\1", text)
    # a chunk must not start with punctuation: OmniVoice reads ". Enjoy" as "dot enjoy"
    # (but keep ".5 GB" and "...")
    text = re.sub(r"^(?:[\s,;:!?]|\.(?![\d.]))+", "", text).strip()
    return text if re.search(r"\w", text) else ""


_default: Pronunciations | None = None


def default_pronunciations() -> Pronunciations:
    global _default
    if _default is None:
        _default = Pronunciations()
    return _default


def speakable(text: str, backend: str = "", voice: str = "") -> str:
    """normalize() with the server's pronunciation list."""
    return normalize(text, backend, default_pronunciations(), voice)
