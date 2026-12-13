// voice-harness browser client: mic capture, playback, transcript and trace.
const $ = (id) => document.getElementById(id);
const OUT_RATE = 24000;

let ws = null, micCtx = null, micStream = null, worklet = null;
let playCtx = null, nextPlay = 0, sources = [];
const traceLines = [];
// Cut-off replies: show what was heard once the interruption is confirmed, or
// the full reply if it turns out to be noise. reply_end can arrive either side.
const cut = {}; // turn -> {shown, discarded, text}
let lastUserBubble = null, currentTurn = 0;

function setStatus(text, cls = "") { const s = $("status"); s.textContent = text; s.className = cls; }
function setState(state) { const el = $("state"); el.textContent = state; el.dataset.state = state; }

function addBubble(who, text, extra = "") {
  const div = document.createElement("div");
  div.className = `bubble ${who} ${extra}`.trim();
  div.textContent = text;
  $("log").appendChild(div);
  div.scrollIntoView({ block: "end" });
  return div;
}

function addEvent(e) {
  const row = document.createElement("div");
  row.className = "ev";
  const t = (e.t ?? 0).toFixed(2).padStart(7);
  let body = e.ev;
  if (e.ev === "state") body = `${e.from} → ${e.to}  [${e.trigger}]`;
  else if (e.text) body += `  “${e.text}”`;
  if (e.filtered) body += `  (filtered: ${e.filtered})`;
  if (e.stale) body += "  (stale)";
  row.textContent = `${t}  t${e.turn}  ${body}`;
  if (["continuation", "barge_in"].includes(e.ev) || ["continuation", "barge_in"].includes(e.trigger)) row.classList.add("hot");
  const box = $("events");
  box.appendChild(row);
  while (box.childNodes.length > 300) box.removeChild(box.firstChild);
  box.scrollTop = box.scrollHeight;
}

function onTrace(e) {
  traceLines.push(JSON.stringify(e));
  addEvent(e);
  if (e.ev === "state") setState(e.to);
  if (e.ev === "stt_interim" && !e.stale && e.text && !e.filtered) {
    if (e.turn !== currentTurn || !lastUserBubble) { lastUserBubble = addBubble("you", e.text, "interim"); currentTurn = e.turn; }
    else { lastUserBubble.textContent = e.text; }
  }
  if (e.ev === "stt_final" && !e.stale) {
    if (e.text && !e.filtered) {
      if (e.turn === currentTurn && lastUserBubble) { lastUserBubble.textContent = e.text; lastUserBubble.classList.remove("interim"); }
      else { lastUserBubble = addBubble("you", e.text); currentTurn = e.turn; }
    }
  }
  if (e.ev === "continuation" && lastUserBubble) lastUserBubble.classList.add("interim");
  if (e.ev === "reply_end" && !e.muted) addBubble("agent", e.text || "(empty reply)");
  if (e.ev === "reply_end" && e.muted) {
    const c = (cut[e.turn] ||= {});
    c.text = e.text;
    if (c.discarded && !c.shown) { c.shown = true; addBubble("agent", e.text, "stopped"); }
  }
  if (e.ev === "bridge_interrupted") {
    const c = (cut[e.turn] ||= {});
    if (!c.shown) { c.shown = true; addBubble("agent", e.heard || "…", "cut"); }
  }
  if (e.ev === "interruption_discarded") {
    const c = (cut[e.interrupted_turn] ||= {});
    c.discarded = true;
    if (c.text && !c.shown) { c.shown = true; addBubble("agent", c.text, "stopped"); }
  }
  if (e.ev === "agent_error") addBubble("agent", `Agent error: ${e.error}`, "error");
  if (e.ev === "agent_model") addBubble("note", `model → ${e.model}`, "note");
  if (e.ev === "session_start") {
    const mode = e.agent === "audition" ? "Voice audition" : e.agent === "openai" ? "Chat" : e.agent;
    addBubble("note", `${mode} · ${e.model || "?"} · voice ${voiceLabel(e.voice)}`, "note");
  }
  if (e.ev === "tts_voice") {
    addBubble("note", `voice → ${voiceLabel(e.voice)}`, "note");
    const sel = $("voice");
    if ([...sel.options].some((o) => o.value === e.voice)) sel.value = e.voice;
  }
}

// -- playback: straight to the Web Audio destination at the device's native
// rate (WebAudio resamples the 24 kHz buffers). Routing through a MediaStream
// and an <audio> element made Chrome's real-time renderer speed up / slow down
// playback to manage its buffer, which shifted the pitch. Chunks arrive in
// real time (40 ms every 40 ms), so keep a jitter buffer: start LEAD_S ahead,
// and after an underrun re-buffer instead of playing fragments.
const LEAD_S = 0.15;

function ensurePlayback() {
  if (playCtx) return;
  playCtx = new AudioContext({ latencyHint: "interactive" });
  nextPlay = 0;
}

function playPcm(buf) {
  ensurePlayback();
  if (playCtx.state === "suspended") playCtx.resume();
  const i16 = new Int16Array(buf);
  const f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
  const ab = playCtx.createBuffer(1, f32.length, OUT_RATE);
  ab.getChannelData(0).set(f32);
  const src = playCtx.createBufferSource();
  src.buffer = ab;
  src.connect(playCtx.destination);
  const now = playCtx.currentTime;
  const start = nextPlay < now + 0.005 ? now + LEAD_S : nextPlay; // underrun or first chunk: re-buffer
  src.start(start);
  nextPlay = start + ab.duration;
  sources.push(src);
  src.onended = () => { sources = sources.filter((s) => s !== src); };
}

function stopPlayback() {
  for (const s of sources) { try { s.stop(); } catch {} }
  sources = [];
  nextPlay = 0;
}

// -- session --------------------------------------------------------------
async function start() {
  $("talk").disabled = true;
  setStatus("starting…");
  try {
    // With echo cancellation on, Android Chrome puts audio into voice-call mode and
    // playback goes through the narrowband call path. Headphones mode opens the mic
    // with no processing so playback stays full quality.
    const processed = !$("headphones").checked;
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: processed, noiseSuppression: processed, autoGainControl: processed },
    });
  } catch (err) {
    setStatus(`Microphone blocked: ${err.message}. The page must be on https:// or http://localhost.`, "error");
    $("talk").disabled = false;
    return;
  }
  ensurePlayback();
  micCtx = new AudioContext();
  await micCtx.audioWorklet.addModule("/static/capture-worklet.js");
  const srcNode = micCtx.createMediaStreamSource(micStream);
  worklet = new AudioWorkletNode(micCtx, "capture-processor");
  const sink = micCtx.createGain();
  sink.gain.value = 0;
  srcNode.connect(worklet).connect(sink).connect(micCtx.destination);

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const params = new URLSearchParams();
  if ($("model").value) params.set("model", $("model").value);
  if ($("voice").value) params.set("voice", $("voice").value);
  if ($("mode").value) params.set("agent", $("mode").value);
  const q = params.toString() ? `?${params}` : "";
  ws = new WebSocket(`${proto}://${location.host}/ws${q}`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    setStatus("listening — just talk", "ok");
    worklet.port.onmessage = (ev) => { if (ws && ws.readyState === WebSocket.OPEN) ws.send(ev.data); };
    $("talk").textContent = "Stop";
    $("talk").disabled = false;
    $("talk").onclick = stop;
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data !== "string") { playPcm(ev.data); return; }
    const msg = JSON.parse(ev.data);
    if (msg.type === "interrupt") stopPlayback();
    else if (msg.type === "trace") onTrace(msg.event);
  };
  ws.onclose = () => { setStatus("disconnected"); cleanup(); };
  ws.onerror = () => setStatus("connection error", "error");
}

function cleanup() {
  if (worklet) worklet.port.onmessage = null;
  micStream?.getTracks().forEach((t) => t.stop());
  micCtx?.close().catch(() => {});
  stopPlayback();
  micStream = micCtx = worklet = null;
  setState("IDLE");
  $("talk").textContent = "Start talking";
  $("talk").disabled = false;
  $("talk").onclick = start;
}

function stop() {
  if (ws) { ws.onclose = null; ws.close(); ws = null; }
  setStatus("stopped");
  cleanup();
}

async function copyTrace() {
  const text = traceLines.join("\n") + "\n";
  try { await navigator.clipboard.writeText(text); $("copy").textContent = `Copied ${traceLines.length} events`; }
  catch { $("copy").textContent = "Copy failed"; }
  setTimeout(() => ($("copy").textContent = "Copy trace"), 2000);
}

// -- model picker: populated from the server's /api/models (LiteLLM /models,
// chat models only). Changing it mid-session applies from the next turn.
const MODEL_KEY = "vh.model";

async function loadModels() {
  let data;
  try { data = await (await fetch("/api/models")).json(); } catch { return; }
  const models = data.models || [];
  if (!models.length) return;
  const sel = $("model");
  sel.innerHTML = "";
  // group by LiteLLM prefix ("host-a/...", "host-b/...", unprefixed)
  const groups = new Map();
  for (const m of models) {
    const g = m.includes("/") ? m.split("/")[0] : "models";
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(m);
  }
  for (const [g, ms] of [...groups].sort(([a], [b]) => (a === "models" ? -1 : b === "models" ? 1 : a.localeCompare(b)))) {
    const og = document.createElement("optgroup");
    og.label = g;
    for (const m of ms) og.appendChild(new Option(m.startsWith(g + "/") ? m.slice(g.length + 1) : m, m));
    sel.appendChild(og);
  }
  let saved = null;
  try { saved = localStorage.getItem(MODEL_KEY); } catch {}
  sel.value = models.includes(saved) ? saved : (data.default || models[0]);
  $("model-wrap").hidden = false;
  if (data.error) sel.title = `Could not list models: ${data.error}`;
}

$("model").onchange = () => {
  const model = $("model").value;
  try { localStorage.setItem(MODEL_KEY, model); } catch {}
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "set_model", model }));
};

// -- voice picker: every voice from the TTS backends that are up.
const VOICE_KEY = "vh.voice";

async function loadVoices() {
  let data;
  try { data = await (await fetch("/api/voices")).json(); } catch { return; }
  const voices = data.voices || [];
  if (!voices.length) return;
  const sel = $("voice");
  sel.innerHTML = "";
  const groups = new Map();
  for (const v of voices) {
    if (!groups.has(v.backend)) groups.set(v.backend, []);
    groups.get(v.backend).push(v);
  }
  for (const [backend, vs] of groups) {
    const og = document.createElement("optgroup");
    og.label = { omnivoice: "OmniVoice", kokoro: "Kokoro", voxcpm: "VoxCPM 1.5", voxcpm2: "VoxCPM2", breeze: "Breeze TTS 2 (4-bit)", breeze16: "Breeze TTS 2 (bf16)" }[backend] || backend;
    for (const v of vs) og.appendChild(new Option(v.description, v.id));
    sel.appendChild(og);
  }
  const ids = voices.map((v) => v.id);
  let saved = null;
  try { saved = localStorage.getItem(VOICE_KEY); } catch {}
  sel.value = ids.includes(saved) ? saved : (ids.includes(data.default) ? data.default : ids[0]);
  $("voice-wrap").hidden = false;
}

$("voice").onchange = () => {
  const voice = $("voice").value;
  try { localStorage.setItem(VOICE_KEY, voice); } catch {}
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "set_voice", voice }));
};

$("talk").onclick = start;
$("copy").onclick = copyTrace;
loadModels();
loadVoices();
setState("IDLE");

// -- headphones mode ------------------------------------------------------
const HEADPHONES_KEY = "vh.headphones";
(() => {
  const box = $("headphones");
  try { box.checked = localStorage.getItem(HEADPHONES_KEY) === "1"; } catch {}
  box.addEventListener("change", () => {
    try { localStorage.setItem(HEADPHONES_KEY, box.checked ? "1" : "0"); } catch {}
    if (micStream) setStatus("Headphones setting applies from the next Start", "");
  });
})();

function voiceLabel(id) {
  const o = [...$("voice").options].find((x) => x.value === id);
  return o ? `${o.parentElement?.label ? o.parentElement.label + " · " : ""}${o.textContent}` : id;
}

// -- mode -----------------------------------------------------------------
const MODE_KEY = "vh.mode";
(() => {
  const sel = $("mode");
  try { sel.value = localStorage.getItem(MODE_KEY) || ""; } catch {}
  sel.addEventListener("change", () => {
    try { localStorage.setItem(MODE_KEY, sel.value); } catch {}
    if (micStream) setStatus("Mode applies from the next Start", "");
  });
})();
