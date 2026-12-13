"""Text normalisation before TTS (core/normalize.py) and the pronunciation file."""

import pytest

from voice_harness.core import normalize as norm
from voice_harness.core.normalize import (
    DEFAULT,
    Profile,
    Pronunciations,
    normalize,
    parse_pronunciations,
    profile_for,
)


@pytest.mark.parametrize("text, spoken", [
    ("Done 👍", "Done"),
    ("👍", ""),
    ("Great job! 🎉🎉 See you ✨tomorrow✨.", "Great job! See you tomorrow."),
    ("Family: 👨‍👩‍👧 ok", "Family: ok"),
    ("Hi 👋🏽 there", "Hi there"),
    ("London → Paris", "London to Paris"),
    ("R&D", "R and D"),
    ("Tom & Jerry", "Tom and Jerry"),
    ("50% off", "50 percent off"),
    ("It's 20°C outside", "It's 20 degrees Celsius outside"),
    ("Turn it 90°", "Turn it 90 degrees"),
    ("±5 volts", "plus or minus 5 volts"),
    ("3 × 4", "3 times 4"),
    ("It's 2.1x faster", "It's 2.1 times faster"),
    ("A 0.6B model and a 35B one", "A 0.6 billion model and a 35 billion one"),
    ("First audio in 190ms", "First audio in 190 milliseconds"),
    ("16 GB of RAM at 3.2GHz", "16 gigabytes of RAM at 3.2 gigahertz"),
    ("pages 10–20", "pages 10 to 20"),
    ("~30 s", "about 30 s"),
    ("It costs $5", "It costs 5 dollars"),
    ("A £2.5bn deal", "A 2.5 billion pounds deal"),
    ("issue #42", "issue number 42"),
    ("x ≤ 3", "x less than or equal to 3"),
    ("Wait… really?", "Wait really?"),
    ("e.g. this, i.e. that, etc.", "for example this, that is that, et cetera"),
    ("cats vs. dogs", "cats versus dogs"),
])
def test_defaults(text, spoken):
    assert normalize(text, pronunciations=Pronunciations(path="/nonexistent")) == spoken


@pytest.mark.parametrize("text", [
    "On 2026-12-12 at 10:30.",  # dates and times are left alone
    "The 1990s were fun.",  # not "1990 seconds"
    "Call 555-0100 now.",
    "A plain sentence, with commas; and colons: fine.",
])
def test_leaves_ordinary_text_alone(text):
    assert normalize(text, pronunciations=Pronunciations(path="/nonexistent")) == text


def test_user_file_wins_and_reloads(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text("# mine\nnginx = engine X\n👍 = thumbs up\ne.g. = for instance\n", encoding="utf-8")
    p = Pronunciations(path=f)
    assert normalize("The NGINX is up 👍, e.g. now", pronunciations=p) == "The engine X is up thumbs up, for instance now"
    assert normalize("nginxs stays", pronunciations=p) == "nginxs stays"  # whole words only
    import os
    f.write_text("Orca = Orker\n", encoding="utf-8")
    os.utime(f, (1, 1))  # a different mtime, as an edit makes
    assert normalize("Orca and nginx", pronunciations=p) == "Orker and nginx"


def test_parse_reports_bad_lines():
    entries, problems = parse_pronunciations("a = b\nno equals here\n = empty\n# ok\n")
    assert entries == {"a": "b"} and len(problems) == 2


def test_stray_full_stops_are_not_spoken():
    # Mac trace 20261212-185610: the reply "Great. . Enjoy testing..." split into "Great."
    # and ". Enjoy testing...", and OmniVoice said "dot".
    assert normalize(". Enjoy testing the Mac server.") == "Enjoy testing the Mac server."
    assert normalize("Great. . Enjoy it.") == "Great. Enjoy it."
    assert normalize(" ?! Right.") == "Right."
    assert normalize(".") == ""
    assert normalize(".5 GB left") == ".5 gigabytes left"
    assert normalize("...and then") == "and then"
    assert normalize("Wait... what?") == "Wait what?"


NO_FILE = Pronunciations(path="/nonexistent")


@pytest.mark.parametrize("text, spoken", [
    # live trace 20261213-021317: OmniVoice paused for most of a second on "Sent to …"
    ('Optionally, a small "Sent to …" line under it.', 'Optionally, a small "Sent to " line under it.'),
    ("Sent to … line", "Sent to line"),
    ("Sent to... line", "Sent to line"),
    ("Sent to . . . line", "Sent to line"),
    ("I wonder…", "I wonder."),
    ("I wonder ...", "I wonder."),
    ('She said "maybe…"', 'She said "maybe."'),
    ("Really...?", "Really?"),
    ("…", ""),
    ("Count 1...10", "Count 1...10"),  # between digits it is a range, left alone
    ("Version 2.5.1 ships.", "Version 2.5.1 ships."),
])
def test_ellipsis_dropped_mid_sentence_and_a_full_stop_at_the_end(text, spoken):
    assert normalize(text, "omnivoice", NO_FILE) == spoken


def test_an_engine_can_keep_ellipses():
    assert normalize("Sent to … line", "kokoro", NO_FILE) == "Sent to... line"
    assert normalize("Hmm… ok", "kokoro", NO_FILE) == "Hmm... ok"


def test_profiles_override_the_default_per_engine_variant_and_voice(monkeypatch):
    monkeypatch.setattr(norm, "PROFILES", {
        "omnivoice": Profile(ellipsis="keep", symbols={"&": " plus "}),
        "omnivoice/mlx": Profile(units=False),
        "omnivoice|clone:her": Profile(ellipsis="drop"),
        "omnivoice/mlx|clone:her": Profile(emoji=False, symbols={"→": " then "}),
    })
    t = "A & B → 200ms… 👍"
    assert normalize(t, "kokoro", NO_FILE) == "A and B to 200 milliseconds."  # no entry: DEFAULT
    assert normalize(t, "omnivoice", NO_FILE) == "A plus B to 200 milliseconds..."
    assert normalize(t, "omnivoice/mlx", NO_FILE) == "A plus B to 200ms..."  # inherits omnivoice
    # voice entries apply after their engine's, steps suffix ignored
    assert normalize(t, "omnivoice", NO_FILE, voice="clone:her@32") == "A plus B to 200 milliseconds."
    assert normalize(t, "omnivoice/mlx", NO_FILE, voice="clone:her") == "A plus B then 200ms 👍"
    assert profile_for("") == DEFAULT


def test_a_bad_ellipsis_mode_is_an_error(monkeypatch):
    monkeypatch.setattr(norm, "PROFILES", {"x": Profile(ellipsis="pause")})
    with pytest.raises(ValueError):
        normalize("hi", "x", NO_FILE)
