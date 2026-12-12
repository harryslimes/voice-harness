"""Short sentences are joined onto the next before reaching the TTS; the first goes out at once."""

from voice_harness.core.speech import JoiningAggregator


async def chunks(agg, text):
    out = []
    for piece in text.split(" "):  # stream word by word, like an LLM
        out += [a.text for a in [a async for a in agg.aggregate(piece + " ")]]
    rest = await agg.flush()
    return out + ([rest.text] if rest else [])


async def test_first_sentence_goes_out_even_if_short():
    out = await chunks(JoiningAggregator(), "Sure. I can have a look at that build failure for you right now.")
    assert out[0] == "Sure."


async def test_short_sentences_join_the_next():
    text = ("He would have turned fifty next month, and I keep doing the maths. Anyway. "
            "That's enough of that. What do you think when you hear it at this length?")
    out = await chunks(JoiningAggregator(), text)
    assert out == ["He would have turned fifty next month, and I keep doing the maths.",
                   "Anyway. That's enough of that. What do you think when you hear it at this length?"]


async def test_trailing_short_sentence_is_flushed():
    out = await chunks(JoiningAggregator(), "I tried baking bread last week and it came out like a brick. So, yeah.")
    assert out[-1] == "So, yeah."


async def test_reset_starts_a_new_reply():
    agg = JoiningAggregator()
    await chunks(agg, "This is the first sentence of the reply, long enough. Okay.")
    out = await chunks(agg, "Right. Next reply now.")
    assert out[0] == "Right."


async def test_speak_now_releases_held_text_mid_reply():
    from voice_harness.core.speech import make_text_processor

    agg = make_text_processor()._text_aggregator
    assert [a.text async for a in agg.aggregate("On it. ")] == []  # the splitter waits for more
    out = await agg.speak_now()
    assert out.text == "On it."
    got = [a.text async for a in agg.aggregate("Yes. Two words. And now a longer sentence with many words in it. More")]
    assert got == ["Yes. Two words. And now a longer sentence with many words in it."]  # still joined


async def test_speak_now_leaves_an_open_code_block_alone():
    from voice_harness.core.speech import make_text_processor

    agg = make_text_processor()._text_aggregator
    _ = [a async for a in agg.aggregate("Here:\n```python\nx = 1.")]
    assert await agg.speak_now() is None
