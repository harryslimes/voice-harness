"""Pronunciation list: a settings page and a small API over core/normalize.py's file.

  GET  /settings/pronunciations   page: edit the list, try text, listen in any voice
  GET  /v1/pronunciations         {"file": text, "path", "defaults": {...}}
  PUT  /v1/pronunciations         body: the whole file (text/plain); 400 lists bad lines
  POST /v1/audio/normalize        {"input", "voice"?} -> {"spoken"}: what a voice would be asked to say

Writes need the VH_SPEECH_API_KEY bearer when that key is set (like /v1/audio/speech).
"""

from __future__ import annotations

import hmac
import html
import os

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from voice_harness.core.normalize import (
    DEFAULT_PRONUNCIATIONS,
    FILE_HEADER,
    default_pronunciations,
    parse_pronunciations,
    speakable,
)
from voice_harness.core.tts import TTSBackend, parse_voice

MAX_BYTES = 200_000


def add_pronunciation_api(app: FastAPI, backends: dict[str, TTSBackend], default_voice: str) -> None:
    def refused(request: Request) -> JSONResponse | None:
        key = os.environ.get("VH_SPEECH_API_KEY", "").strip()
        if key and not hmac.compare_digest(request.headers.get("authorization", "").encode(),
                                           f"Bearer {key}".encode()):
            return JSONResponse({"error": {"message": "invalid API key"}}, status_code=401)
        return None

    def current_file() -> str:
        p = default_pronunciations().path
        try:
            return p.read_text(encoding="utf-8")
        except OSError:
            return FILE_HEADER

    @app.get("/v1/pronunciations")
    async def get_pronunciations():
        return {"file": current_file(), "path": str(default_pronunciations().path),
                "defaults": DEFAULT_PRONUNCIATIONS}

    @app.put("/v1/pronunciations")
    async def put_pronunciations(request: Request):
        if (r := refused(request)) is not None:
            return r
        body = await request.body()
        if len(body) > MAX_BYTES:
            return JSONResponse({"error": {"message": "file too large"}}, status_code=400)
        text = body.decode("utf-8", errors="replace")
        entries, problems = parse_pronunciations(text)
        if problems:
            return JSONResponse({"error": {"message": "; ".join(problems[:10]), "problems": problems}},
                                status_code=400)
        p = default_pronunciations().path
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
        os.replace(tmp, p)  # atomic: a sentence being spoken never sees half a file
        return {"entries": len(entries)}

    @app.post("/v1/audio/normalize")
    async def normalize_preview(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": {"message": "body must be JSON"}}, status_code=400)
        name, voice = parse_voice(str(body.get("voice") or ""), backends, default_voice)
        profile = backends[name].text_profile
        return {"spoken": speakable(str(body.get("input") or ""), profile, voice), "backend": name,
                "profile": profile}

    @app.get("/settings/pronunciations")
    async def pronunciations_page():
        defaults = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>"
                           for k, v in DEFAULT_PRONUNCIATIONS.items())
        return HTMLResponse(PAGE.replace("{{DEFAULTS}}", defaults).replace("{{VOICE}}", html.escape(default_voice)),
                            headers={"Cache-Control": "no-cache"})


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Pronunciations</title>
<style>
 body{font:15px/1.45 system-ui,sans-serif;max-width:52rem;margin:0 auto;padding:1rem;color:#222;background:#fafafa}
 h1{font-size:1.3rem} h2{font-size:1.05rem;margin-top:1.6rem}
 textarea{width:100%;box-sizing:border-box;min-height:16rem;font:14px/1.4 ui-monospace,monospace;padding:.6rem}
 input[type=text]{width:100%;box-sizing:border-box;padding:.45rem;font-size:15px}
 button{padding:.45rem .9rem;font-size:15px;margin:.4rem .4rem 0 0}
 #msg{margin-left:.4rem} .ok{color:#176b2c} .err{color:#a11}
 pre{background:#fff;border:1px solid #ddd;padding:.6rem;white-space:pre-wrap;overflow-wrap:anywhere}
 table{border-collapse:collapse} td{border-bottom:1px solid #e3e3e3;padding:.2rem .8rem .2rem 0}
 .muted{color:#666;font-size:.9rem}
 @media (prefers-color-scheme:dark){body{background:#161616;color:#ddd}textarea,input,pre{background:#222;color:#ddd;border-color:#444}td{border-color:#333}.muted{color:#999}}
</style>
<h1>Pronunciations</h1>
<p class=muted>Applied to everything the voices say (live page, Realtime, <code>/v1/audio/speech</code>).
One entry per line, <code>written = spoken</code>; whole words, any case. Saved changes apply to the next sentence.</p>
<textarea id=file spellcheck=false></textarea>
<div><button id=save>Save</button><span id=msg></span></div>
<p id=keyrow hidden><input type=text id=key placeholder="API key (VH_SPEECH_API_KEY)"></p>
<h2>Try it</h2>
<input type=text id=try value="It's 20°C → great 👍 &amp; the nginx box loaded 0.6B in 200ms (~2.1x faster)">
<div><button id=preview>Show what's spoken</button><button id=listen>Listen</button>
<input type=text id=voice value="{{VOICE}}" style="width:18rem" title="voice id"></div>
<pre id=out></pre><audio id=audio controls hidden></audio>
<h2>Built-in</h2>
<p class=muted>Also built in: emoji are dropped; symbols, percentages, temperatures, units, sizes (0.6B),
multipliers (2x), ranges (10–20) and currency are read out. Your entries win over these.</p>
<table>{{DEFAULTS}}</table>
<script>
const $ = id => document.getElementById(id);
const auth = () => $('key').value ? {Authorization: 'Bearer ' + $('key').value} : {};
async function load(){ const r = await fetch('/v1/pronunciations'); $('file').value = (await r.json()).file; }
$('save').onclick = async () => {
  const r = await fetch('/v1/pronunciations', {method:'PUT', headers:{'Content-Type':'text/plain', ...auth()}, body:$('file').value});
  const j = await r.json();
  if (r.status === 401) $('keyrow').hidden = false;
  $('msg').className = r.ok ? 'ok' : 'err';
  $('msg').textContent = r.ok ? `Saved: ${j.entries} entries` : j.error.message;
};
$('preview').onclick = async () => {
  const r = await fetch('/v1/audio/normalize', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({input:$('try').value, voice:$('voice').value})});
  $('out').textContent = (await r.json()).spoken || '(nothing to say)';
};
$('listen').onclick = async () => {
  $('out').textContent = '…';
  const r = await fetch('/v1/audio/speech', {method:'POST', headers:{'Content-Type':'application/json', ...auth()},
    body: JSON.stringify({input:$('try').value, voice:$('voice').value, response_format:'wav'})});
  if (!r.ok) { $('out').textContent = (await r.json()).error.message; return; }
  $('audio').src = URL.createObjectURL(await r.blob()); $('audio').hidden = false; $('audio').play();
  $('preview').onclick();
};
load();
</script>
"""
