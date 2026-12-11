"""Speech shaping: what of an agent's reply gets spoken.

Agent replies are full of code. Fenced code blocks become their own text type
("code"), which the TTS skips, so they stay in the transcript but are not read
aloud; markdown is stripped from what is spoken. Sentence splitting is
Pipecat's (sentencex-based), which keeps "3.14", "e.g." and "file.py" intact.
"""

from __future__ import annotations

from pipecat.processors.aggregators.llm_text_processor import LLMTextProcessor
from pipecat.utils.text.pattern_pair_aggregator import MatchAction, PatternPairAggregator
from pipecat.utils.text.transforms.strip_markdown import strip_markdown

CODE = "code"
SKIP_TEXT_TYPES = [CODE]
TTS_TEXT_TRANSFORMS = [("*", strip_markdown)]


def make_text_processor() -> LLMTextProcessor:
    agg = PatternPairAggregator()
    agg.add_pattern(type=CODE, start_pattern="```", end_pattern="```", action=MatchAction.AGGREGATE)
    return LLMTextProcessor(text_aggregator=agg)
