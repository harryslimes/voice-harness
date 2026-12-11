"""Speech shaping: what of an agent's reply gets spoken.

Agent replies are full of code. Fenced code blocks become their own text type
("code"), which the TTS skips, so they stay in the transcript but are not read
aloud; markdown is stripped from what is spoken. Sentence splitting is
Pipecat's (sentencex-based), which keeps "3.14", "e.g." and "file.py" intact.

Short sentences are joined onto the next one before they reach the TTS: each TTS
request is read as a fresh line, so a lone "Anyway." gets its own tone and
jumps out. The first sentence of a reply (or of a voice segment) still goes
out at once, so time to first audio is unchanged; later sentences queue behind
playback anyway, so holding a short one back costs nothing.
"""

from __future__ import annotations

from pipecat.processors.aggregators.llm_text_processor import LLMTextProcessor
from collections.abc import AsyncIterator

from pipecat.utils.text.base_text_aggregator import Aggregation, TextType
from pipecat.utils.text.pattern_pair_aggregator import MatchAction, PatternPairAggregator
from pipecat.utils.text.transforms.strip_markdown import strip_markdown

CODE = "code"
SKIP_TEXT_TYPES = [CODE]
TTS_TEXT_TRANSFORMS = [("*", strip_markdown)]
MIN_WORDS = 8  # sentences shorter than this are joined onto the next one


class JoiningAggregator(PatternPairAggregator):
    """PatternPairAggregator that joins short sentences onto the following sentence."""

    def __init__(self, min_words: int = MIN_WORDS, **kwargs):
        super().__init__(**kwargs)
        self.min_words = min_words
        self._pending = ""
        self._sent = False  # a sentence of this reply/segment has gone out

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        async for agg in super().aggregate(text):
            if agg.type != TextType.SENTENCE:  # code blocks etc.: release what is held first
                if self._pending:
                    yield self._release()
                yield agg
                continue
            joined = f"{self._pending} {agg.text}".strip() if self._pending else agg.text
            if self._sent and len(joined.split()) < self.min_words:
                self._pending = joined
                continue
            self._pending = ""
            self._sent = True
            yield Aggregation(text=joined, type=TextType.SENTENCE)

    def _release(self) -> Aggregation:
        out, self._pending = self._pending, ""
        self._sent = True
        return Aggregation(text=out, type=TextType.SENTENCE)

    async def flush(self) -> Aggregation | None:
        pending = self._pending
        rest = await super().flush()  # resets, which clears _pending and _sent
        if pending and rest and rest.type == TextType.SENTENCE:
            return Aggregation(text=f"{pending} {rest.text}".strip(), type=TextType.SENTENCE)
        if pending:
            return Aggregation(text=pending, type=TextType.SENTENCE) if not rest else \
                Aggregation(text=f"{pending} {rest.text}".strip(), type=rest.type)
        return rest

    async def handle_interruption(self):
        await super().handle_interruption()
        self._pending, self._sent = "", False

    async def reset(self):
        await super().reset()
        self._pending, self._sent = "", False


def make_text_processor() -> LLMTextProcessor:
    agg = JoiningAggregator()
    agg.add_pattern(type=CODE, start_pattern="```", end_pattern="```", action=MatchAction.AGGREGATE)
    return LLMTextProcessor(text_aggregator=agg)
