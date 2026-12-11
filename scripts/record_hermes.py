"""Record a real Hermes /v1/runs event stream into a test fixture.

    uv run python scripts/record_hermes.py NAME "prompt" [--approve once|deny]

Writes tests/fixtures/hermes/NAME.jsonl: one line per SSE event with ``dt``
(seconds since the run was created) and the raw event. An approval.request is
answered with --approve (default deny). The key is read from Hermes's .env at
runtime and never written out.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
BASE = os.environ.get("VH_HERMES_URL", "http://127.0.0.1:8642")
ENV = Path(os.environ.get("VH_HERMES_ENV", Path.home() / "Projects/hermes_agent/.env"))


def hermes_key() -> str:
    for line in ENV.read_text().splitlines():
        if line.startswith("API_SERVER_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit(f"API_SERVER_KEY not found in {ENV}")


def scrub(obj, key: str):
    """Drop the key and home-directory paths from anything recorded."""
    s = json.dumps(obj)
    s = s.replace(key, "<key>")
    s = re.sub(r"/home/[A-Za-z0-9_.-]+", "/home/<user>", s)
    return json.loads(s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("prompt")
    ap.add_argument("--approve", default="deny", choices=["once", "deny"])
    ap.add_argument("--session", default="vh-fixture-recording")
    args = ap.parse_args()
    key = hermes_key()
    h = {"Authorization": f"Bearer {key}"}
    out = ROOT / "tests/fixtures/hermes" / f"{args.name}.jsonl"
    with httpx.Client(timeout=httpx.Timeout(10, read=180), headers=h) as c:
        t0 = time.monotonic()
        r = c.post(f"{BASE}/v1/runs", json={"input": args.prompt, "session_id": args.session})
        r.raise_for_status()
        run_id = r.json()["run_id"]
        lines = []
        with c.stream("GET", f"{BASE}/v1/runs/{run_id}/events") as s:
            for raw in s.iter_lines():
                if not raw.startswith("data:"):
                    continue
                ev = json.loads(raw[5:].strip())
                lines.append({"dt": round(time.monotonic() - t0, 3), "event": scrub(ev, key)})
                print(f"{lines[-1]['dt']:7.2f} {ev.get('event')}: "
                      f"{json.dumps({k: v for k, v in ev.items() if k not in ('event', 'run_id', 'timestamp')})[:140]}")
                if ev.get("event") == "approval.request":
                    a = c.post(f"{BASE}/v1/runs/{run_id}/approval", json={"choice": args.approve})
                    print(f"        -> approval {args.approve}: HTTP {a.status_code}")
    out.write_text("".join(json.dumps(x) + "\n" for x in lines))
    print(f"wrote {out} ({len(lines)} events)")


if __name__ == "__main__":
    main()
