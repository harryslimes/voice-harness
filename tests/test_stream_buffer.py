from voice_harness.core.stream_buffer import PlaybackClock, RateModel


def simulate(gen_speed: float, length: float, lead: float, chunk: float = 0.08) -> float:
    """Total playback stall (s) when playback starts once `lead` s is buffered."""
    t, produced, started, stalled = 0.0, 0.0, None, 0.0
    dt = chunk / gen_speed  # wall time per chunk
    while produced < length - 1e-9:
        t += dt
        produced = min(length, produced + chunk)
        if started is None and (produced >= lead or produced >= length):
            started = t
        if started is not None:
            # playback position at time t (cannot pass what's produced)
            want = t - started
            if want > produced:
                stalled += want - produced
                started += want - produced  # playback waits for audio
    return stalled


def test_lead_rule_prevents_gaps():
    m = RateModel(gen_speed=0.74, sec_per_char=0.065, margin=1.3)
    chars = 70
    length = chars * m.sec_per_char
    assert simulate(0.74, length, m.lead_needed(chars)) == 0.0
    assert simulate(0.74, length, 0.08) > 1.0  # streaming from the first chunk: >1 s of stutter


def test_fast_backend_needs_no_lead():
    assert RateModel(gen_speed=1.5).lead_needed(100) == 0.0


def test_model_learns_from_observations():
    m = RateModel(gen_speed=0.75, sec_per_char=0.065, alpha=0.5)
    m.observe(audio_s=4.0, gen_s=5.4, chars=60)
    assert 0.74 < m.gen_speed < 0.75 and m.sec_per_char > 0.065


def test_playback_clock_backlog():
    now = [0.0]
    c = PlaybackClock(now=lambda: now[0])
    c.queued(2.0)
    now[0] = 0.5
    assert c.backlog() == 1.5
    c.queued(1.0)
    assert c.backlog() == 2.5
    now[0] = 10.0
    assert c.backlog() == 0.0
    c.reset()
    assert c.backlog() == 0.0
