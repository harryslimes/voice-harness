"""Text normalisation before TTS (core/normalize.py) and the pronunciation file."""

import pytest

from voice_harness.core.normalize import Pronunciations, normalize, parse_pronunciations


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
    ("Wait… really?", "Wait... really?"),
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
    f.write_text("# mine\ngx10 = G X ten\n👍 = thumbs up\ne.g. = for instance\n", encoding="utf-8")
    p = Pronunciations(path=f)
    assert normalize("The GX10 is up 👍, e.g. now", pronunciations=p) == "The G X ten is up thumbs up, for instance now"
    assert normalize("gx100 stays", pronunciations=p) == "gx100 stays"  # whole words only
    import os
    f.write_text("Orca = Orker\n", encoding="utf-8")
    os.utime(f, (1, 1))  # a different mtime, as an edit makes
    assert normalize("Orca and gx10", pronunciations=p) == "Orker and gx10"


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
    assert normalize("...and then") == "...and then"
    assert normalize("Wait... what?") == "Wait... what?"
