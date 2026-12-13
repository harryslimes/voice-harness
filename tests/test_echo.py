"""Echo guard (core/echo.py), with timings from a real phantom turn (trace 20261212-013041)."""

from voice_harness.core.echo import EchoGuard

REPLY = [
    (0.0, "That one came through word for word, \"Samantha\" included."),
    (3.17, ("The mic is fine. I checked the recording: no distortion, very little background hiss, "
            "and your voice at a sensible level, if slightly quiet.")),
    (11.24, ("I also sent the same recording to your server's transcription separately, "
             "and it came back word for word as well.")),
    (19.0, "Use it normally for a while and tell me if it still mishears you."),
]


def guard() -> EchoGuard:
    g = EchoGuard()
    g.new_reply()
    for off, text in REPLY:
        g.sentence(off, text)
    g.playing(22.07)
    g.stopped(27.44)  # barge-in (itself triggered by echo: empty transcript)
    return g


def test_bot_words_after_a_barge_in_are_echo():
    # The client was still draining ~1 s of audio; the mic heard "No distortion." at 28.2 s.
    assert guard().is_echo("No distortion.", 28.18)


def test_short_answers_are_never_echo():
    g = guard()
    assert not g.is_echo("No.", 28.18)
    assert not g.is_echo("Fine", 28.18)


def test_real_speech_during_playback_is_not_echo():
    assert not guard().is_echo("Okay, great. So I had another idea though.", 28.18)


def test_quoting_the_bot_after_it_stopped_is_a_turn():
    # Well after the reply ended (and the client's buffer drained), repeating it is the user talking.
    assert not guard().is_echo("No distortion", 34.0)


def test_only_sentences_near_the_playhead_count():
    g = EchoGuard()
    g.new_reply()
    for off, text in REPLY:
        g.sentence(off, text)
    g.playing(100.0)  # still playing, never stopped
    # 1 s in: the "use it normally" sentence (at 19 s) hasn't been sent to the speaker yet.
    assert not g.is_echo("Use it normally for a while", 101.0)
    assert g.is_echo("Use it normally for a while", 120.5)
    # The first sentence is long gone by then.
    assert not g.is_echo("That one came through word for word", 135.0)


def test_short_muffled_fragment_is_echo():
    # trace 20261212-023305: the barge-in fired during this sentence and came back as "Rick already has."
    g = EchoGuard()
    g.new_reply()
    g.sentence(31.52, "The speech cleanup: emojis dropped, and symbols and units said properly.")
    g.sentence(35.4, "There's also a pronunciation list you can edit in the browser, "
                     "which already has \"nginx\" as \"engine X\".")
    g.sentence(40.6, "So the plugin side is now unblocked for all of those.")
    g.playing(100.0)
    g.stopped(138.85)
    assert g.is_echo("Rick already has.", 139.0)
    assert not g.is_echo("No, stop.", 139.0)  # a real interruption
    assert not g.is_echo("Wait, what about the arrow?", 139.0)
    assert g.near_playback(139.5) and not g.near_playback(141.0)


def test_client_aec_drops_only_near_verbatim_runs_of_the_playing_reply():
    # ?aec=client: the plugin cancels echo itself. A barge-in that repeats the reply's
    # words is the user ("stop, quick question" was in the reply being spoken).
    g = EchoGuard()
    g.new_reply()
    g.sentence(0.0, "If you want to stop, quick question first: should I keep the old config "
                    "or replace it with the new one?")
    g.playing(100.0)
    assert g.is_echo("Stop, quick question.", 101.0)  # what the similarity filter did
    assert g.exact_echo("Stop, quick question.", 101.0) is None  # under 6 words
    assert g.exact_echo("No wait, keep the old config please", 101.0) is None  # 4 in a row
    # 6+ words, near-verbatim, while it was playing: residual echo
    assert g.exact_echo("should I keep the old config or replace it", 101.5) == \
        "should i keep the old config or replace it"
    assert g.exact_echo("should I keep the old config or replace this", 101.5)  # one word misheard
    assert g.exact_echo("should I keep the old config or what do you think", 101.5) is None
    g.stopped(104.0)
    assert g.exact_echo("should I keep the old config or replace it", 104.5) is None  # no tail
