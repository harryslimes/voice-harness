"""Replay fixtures through the real VAD, SmartTurn and Parakeet STT.

Needs the local STT service (./scripts/services.sh up); skipped otherwise.
Each fixture asserts its (from, to, trigger) sequence, what was sent to the
agent (normalised text) and event counts — see tests/fixtures/replay/*.json.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from voice_harness.debug.replay import Fixture, replay

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "replay").glob("*.json"))


def _stt_up() -> bool:
    try:
        return httpx.get("http://127.0.0.1:4224/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


pytestmark = [
    pytest.mark.replay,
    pytest.mark.skipif(not _stt_up(), reason="STT service not running (scripts/services.sh up)"),
]


@pytest.mark.parametrize("path", FIXTURES, ids=[p.stem for p in FIXTURES])
async def test_fixture(path: Path, tmp_path: Path):
    result = await replay(Fixture.load(path), trace_path=tmp_path / f"{path.stem}.jsonl")
    assert not result.failures, "\n".join(result.failures) + f"\ntrace: {tmp_path}"


async def test_barge_in_heard_only_what_played(tmp_path: Path):
    fx = Fixture.load(Path(__file__).parent / "fixtures" / "replay" / "barge_in.json")
    result = await replay(fx, trace_path=tmp_path / "t.jsonl")
    heard = result.trace.of("bridge_interrupted")[0]["heard"]
    story = fx.spec["agent"]["replies"][0]
    assert heard and story.startswith(heard) and len(heard) < len(story) / 2
