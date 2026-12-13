// /manage: status, voices, speech to text, text rules, pronunciations. No build step.
"use strict";

const $ = (id) => document.getElementById(id);
const KEY = "vh-api-key";
let status = null;

function el(tag, text, attrs = {}) {
  const e = document.createElement(tag);
  if (text !== undefined && text !== null) e.textContent = String(text);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}
function row(cells, header = 0) {
  const tr = el("tr");
  cells.forEach((c, i) => {
    const td = el(i < header ? "th" : "td");
    if (i < header) td.setAttribute("scope", "row");
    if (c instanceof Node) td.append(c); else td.textContent = c ?? "";
    tr.append(td);
  });
  return tr;
}
function state(ok, yes = "available", no = "not reachable") {
  return el("span", ok ? yes : no, { class: ok ? "ok" : "bad" });
}
function say(id, text, bad = false) {
  const m = $(id);
  m.textContent = text;
  m.className = "msg" + (bad ? " bad" : "");
}

class AuthError extends Error {}

async function api(path, opts = {}) {
  const headers = new Headers(opts.headers || {});
  const key = sessionStorage.getItem(KEY);
  if (key) headers.set("Authorization", `Bearer ${key}`);
  const r = await fetch(path, { ...opts, headers });
  if (r.status === 401) {
    showKey("The server needs its API key for this.");
    throw new AuthError("API key needed");
  }
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { msg = (await r.json()).error?.message || msg; } catch { /* not JSON */ }
    throw new Error(msg);
  }
  return r;
}

function showKey(msg) {
  const s = $("key");
  const wasHidden = s.hidden;
  s.hidden = false;
  say("key-msg", msg || "");
  if (wasHidden) $("key-input").focus();
}

// -- status ---------------------------------------------------------------------------

function fmtUptime(s) {
  const d = Math.floor(s / 86400), h = Math.floor(s / 3600) % 24, m = Math.floor(s / 60) % 60;
  return d ? `${d} d ${h} h` : h ? `${h} h ${m} min` : `${m} min`;
}

function rulesText(rules) {
  const parts = [];
  if (rules.ellipsis) parts.push(`ellipses: ${rules.ellipsis}`);
  if (rules.units === false) parts.push("units: as written");
  if (rules.currency === false) parts.push("currency: as written");
  if (rules.emoji === false) parts.push("emoji: kept");
  return parts.join(", ");
}

async function loadStatus() {
  say("status-msg", "Checking…");
  try {
    status = await (await api("/api/status")).json();
  } catch (e) {
    say("status-msg", `Could not load status: ${e.message}`, true);
    return false;
  }
  const facts = $("facts");
  facts.replaceChildren();
  const add = (k, v) => { facts.append(el("dt", k), el("dd", v)); };
  add("Version", status.version || "unknown");
  add("Running for", fmtUptime(status.uptime_s));
  add("Agent", { openai: "an OpenAI-compatible chat model", fake: "a scripted test agent (no model)",
                 external: "an external client supplies replies", audition: "voice audition" }[status.agent] || status.agent);
  add("Active sessions", `${status.sessions.active} (talk page ${status.sessions.live}, Realtime ${status.sessions.realtime})`);
  add("API key", status.auth ? "required" : "not set: anyone who can reach this port can use and change it");
  const up = status.tts.filter((e) => e.available).length;
  const sttUp = status.stt.models.filter((m) => m.available).length;
  add("Engines", `${up} of ${status.tts.length} voice engines and ${sttUp} of ${status.stt.models.length} speech-to-text models reachable`);

  const tts = $("tts-rows");
  tts.replaceChildren(...status.tts.map((e) => row([
    `${e.name} (${e.id})`, state(e.available), String(e.voices), el("code", e.default_voice),
    `${e.profile}${rulesText(e.rules) ? ": " + rulesText(e.rules) : ""}`,
  ], 1)));

  const stt = $("stt-rows");
  stt.replaceChildren(...status.stt.models.map((m) => row([
    el("code", m.id), state(m.available, m.default ? "available (default)" : "available"), m.description,
  ], 1)));
  const sel = $("stt-model");
  const keep = sel.value;
  sel.replaceChildren(...status.stt.models.map((m) =>
    el("option", `${m.id}${m.default ? " (default)" : ""}${m.available ? "" : " (not reachable)"}`, { value: m.id })));
  sel.value = keep || status.stt.default;

  $("talk-agent").textContent = status.agent === "fake"
    ? "This server runs the scripted test agent, so it repeats what you said."
    : status.agent === "external" ? "This server expects an external client to supply replies." : "";
  renderRules();
  say("status-msg", `Updated ${new Date().toLocaleTimeString()}.`);
  return true;
}

// -- voices ---------------------------------------------------------------------------

let voices = [];

async function loadVoices() {
  try {
    const data = await (await api("/v1/audio/voices")).json();
    voices = data.voices;
    const engines = data.backends.filter((b) => b.available);
    const eng = $("v-engine");
    eng.replaceChildren(...engines.map((b) => el("option", `${b.name} (${b.voices} voices)`, { value: b.id })));
    const def = (data.default || "").split("|")[0];
    if (engines.some((b) => b.id === def)) eng.value = def;
    fillVoices(data.backends);
    eng.onchange = () => fillVoices(data.backends);
    if (!engines.length) say("v-msg", "No voice engine is reachable.", true);
  } catch (e) {
    if (!(e instanceof AuthError)) say("v-msg", `Could not list voices: ${e.message}`, true);
  }
}

function fillVoices(backends) {
  const b = $("v-engine").value;
  const sel = $("v-voice");
  const list = voices.filter((v) => v.backend === b);
  sel.replaceChildren(...list.map((v) => {
    const name = v.id.split("|").slice(1).join("|");
    const label = v.description && v.description !== name ? `${name}: ${v.description}` : name;
    return el("option", label, { value: v.id });
  }));
  const def = backends.find((x) => x.id === b)?.default_voice;
  if (list.some((v) => v.id === def)) sel.value = def;
}

let audioUrl = null;
$("voice-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const voice = $("v-voice").value, input = $("v-text").value.trim();
  if (!voice || !input) { say("v-msg", "Pick a voice and type a sentence.", true); return; }
  const btn = $("v-play");
  btn.disabled = true;
  say("v-msg", "Generating…");
  const t0 = performance.now();
  try {
    const r = await api("/v1/audio/speech", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input, voice, response_format: "wav" }),
    });
    const blob = await r.blob();
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    audioUrl = URL.createObjectURL(blob);
    const a = $("v-audio");
    a.src = audioUrl;
    a.hidden = false;
    say("v-msg", `Ready in ${((performance.now() - t0) / 1000).toFixed(1)} s. Playing ${voice}.`);
    a.play().catch(() => say("v-msg", "Ready: press play on the audio player."));
  } catch (e) {
    if (!(e instanceof AuthError)) say("v-msg", `Could not speak: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
});

// -- microphone test --------------------------------------------------------------------

let recorder = null, chunks = [];
const recBtn = $("rec");
if (!window.isSecureContext || !navigator.mediaDevices || !window.MediaRecorder) {
  recBtn.disabled = true;
  $("mic-note").textContent = "The microphone test needs https:// or http://localhost in a browser that can record audio.";
}
recBtn.addEventListener("click", async () => {
  if (recorder) { recorder.stop(); return; }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    say("rec-msg", `No microphone: ${e.message}`, true);
    return;
  }
  chunks = [];
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  recorder.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    const type = recorder.mimeType || "audio/webm";
    recorder = null;
    recBtn.setAttribute("aria-pressed", "false");
    recBtn.textContent = "Start recording";
    const ext = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
    const form = new FormData();
    form.append("file", new Blob(chunks, { type }), `test.${ext}`);
    form.append("model", $("stt-model").value);
    say("rec-msg", "Transcribing…");
    const t0 = performance.now();
    try {
      const data = await (await api("/v1/audio/transcriptions", { method: "POST", body: form })).json();
      $("rec-out").textContent = data.text || "(no speech found)";
      say("rec-msg", `Transcribed in ${((performance.now() - t0) / 1000).toFixed(1)} s.`);
    } catch (e) {
      if (!(e instanceof AuthError)) say("rec-msg", `Could not transcribe: ${e.message}`, true);
    }
  };
  recorder.start();
  recBtn.setAttribute("aria-pressed", "true");
  recBtn.textContent = "Stop recording";
  say("rec-msg", "Recording. Press the button again to stop.");
});

// -- text rules -------------------------------------------------------------------------

function ruleTable(caption, rules) {
  const wrap = el("div", null, { class: "table-wrap" });
  const t = el("table");
  t.append(el("caption", caption));
  const head = el("thead"), tr = el("tr");
  tr.append(el("th", "Setting or symbol", { scope: "col" }), el("th", "Spoken as", { scope: "col" }));
  head.append(tr);
  const body = el("tbody");
  const label = { currency: "Currency ($5 → 5 dollars)", units: "Units (200ms → 200 milliseconds)",
                  ellipsis: "Ellipses", emoji: "Drop emoji" };
  for (const [k, v] of Object.entries(rules)) {
    if (k === "symbols") continue;
    body.append(row([label[k] || k, k === "ellipsis"
      ? (v === "drop" ? "drop mid-sentence, full stop at the end" : "keep as a pause")
      : (v === true ? "yes" : v === false ? "no" : String(v))], 1));
  }
  for (const [sym, spoken] of Object.entries(rules.symbols || {})) {
    body.append(row([el("code", sym), spoken.trim() ? `“${spoken.trim()}”` : "dropped"], 1));
  }
  t.append(head, body);
  wrap.append(t);
  return wrap;
}

function renderRules() {
  const box = $("rules-detail");
  box.replaceChildren();
  const n = status.normalize;
  box.append(el("h3", "Default rules (every engine)"), ruleTable("Default rules", n.default));
  const keys = Object.keys(n.overrides);
  box.append(el("h3", "Overrides"));
  if (!keys.length) box.append(el("p", "None: every engine uses the defaults."));
  for (const k of keys) box.append(ruleTable(`Override for ${k}`, n.overrides[k]));
}

$("norm-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const input = $("norm-text").value;
  const body = $("norm-rows");
  if (!status && !(await loadStatus())) return;
  body.replaceChildren(row(["Working…", "", ""]));
  const rows = await Promise.all(status.tts.map(async (e) => {
    try {
      const r = await api("/v1/audio/normalize", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ input, voice: e.default_voice }),
      });
      const d = await r.json();
      return row([e.name, el("code", d.profile || e.profile), d.spoken || "(nothing to say)"], 1);
    } catch (err) {
      return row([e.name, el("code", e.profile), `error: ${err.message}`], 1);
    }
  }));
  body.replaceChildren(...rows);
});

// -- pronunciations ---------------------------------------------------------------------

async function loadPronunciations() {
  try {
    const d = await (await api("/v1/pronunciations")).json();
    $("pron-text").value = d.file;
    $("pron-path").textContent = `Stored on the server in ${d.path}.`;
    $("pron-builtin").replaceChildren(...Object.entries(d.defaults).map(([w, s]) => row([el("code", w), s], 1)));
    return true;
  } catch (e) {
    if (!(e instanceof AuthError)) say("pron-msg", `Could not load the list: ${e.message}`, true);
    return false;
  }
}
$("pron-reload").addEventListener("click", async () => {
  if (await loadPronunciations()) say("pron-msg", "Reloaded the saved list.");
});
$("pron-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  say("pron-msg", "Saving…");
  try {
    const d = await (await api("/v1/pronunciations", {
      method: "PUT", headers: { "Content-Type": "text/plain; charset=utf-8" }, body: $("pron-text").value,
    })).json();
    say("pron-msg", `Saved: ${d.entries} ${d.entries === 1 ? "entry" : "entries"}.`);
  } catch (e) {
    if (!(e instanceof AuthError)) say("pron-msg", `Not saved: ${e.message}`, true);
  }
});

// -- setup ------------------------------------------------------------------------------

const TOKEN = "vh-admin-token";
const KINDS = { stt: "Speech to text", tts: "Voices (text to speech)", turn: "Turn taking" };
let setup = null;

function check(type, name, value, label, checked, id) {
  const wrap = el("div", null, { class: "choice" });
  const input = el("input", null, { type, name, value, id });
  input.checked = checked;
  wrap.append(input, el("label", label, { for: id }));
  return wrap;
}

async function loadSetup() {
  const plat = $("plan-platform").value;
  try {
    setup = await (await api("/api/setup" + (plat ? `?platform=${encodeURIComponent(plat)}` : ""))).json();
  } catch (e) {
    if (!(e instanceof AuthError)) say("choices-msg", `Could not load setup: ${e.message}`, true);
    return;
  }
  const m = setup.machine;
  const facts = $("machine");
  facts.replaceChildren();
  const add = (k, v) => facts.append(el("dt", k), el("dd", v));
  add("Machine", `${m.os} ${m.arch}, ${m.ram_gb ?? "?"} GB memory`);
  add("GPU", m.gpu ? `${m.gpu.name}${m.gpu.unified ? " (shares system memory)" : m.gpu.memory_gb ? `, ${m.gpu.memory_gb} GB` : ""}` : "none found");
  add("Docker", m.os === "Darwin" ? "not needed on a Mac" : !m.docker.present ? "not installed"
      : m.docker.problem ? "installed, not usable by this user" : m.docker.nvidia_runtime ? "ready, with GPU access" : "ready, no GPU access");
  add("Plan", { nvidia: "NVIDIA GPU: model containers with Docker", mac: "Apple Silicon: native MLX and Core ML services",
                cpu: "CPU only: Parakeet and Kokoro, no Docker" }[m.platform]);
  $("machine-notes").replaceChildren(...[...m.notes, ...(m.docker.problem ? [m.docker.problem] : [])].map((n) => el("li", n)));

  const box = $("setup-tables");
  box.replaceChildren();
  for (const [kind, title] of Object.entries(KINDS)) {
    const list = setup.components.filter((c) => c.kind === kind && c.suits);
    const wrap = el("div", null, { class: "table-wrap", role: "region", tabindex: "0", "aria-label": title });
    const t = el("table"), head = el("thead"), hr = el("tr");
    t.append(el("caption", title));
    for (const h of ["Model", "Advice", "Download", "State", "About"]) hr.append(el("th", h, { scope: "col" }));
    head.append(hr);
    const body = el("tbody");
    for (const c of list) {
      const advice = c.recommended ? "recommended" : c.advanced ? "advanced" : "optional";
      const st = c.running === null ? el("span", "built in")
        : el("span", c.running ? "running" : "not running", { class: c.running ? "ok" : "bad" });
      body.append(row([c.name, advice, c.download, st, c.notes + (c.needs ? ` Needs ${c.needs}.` : "")], 1));
    }
    t.append(head, body);
    wrap.append(t);
    box.append(wrap);
  }
  $("setup-cmds").textContent = setup.commands.join("\n");
  renderChoices();
}

function renderChoices() {
  const plat = setup.platform;
  const here = plat === setup.machine.platform;
  const c = setup.choices && setup.choices.platform === plat ? setup.choices : setup.defaults;
  const stt = setup.components.filter((x) => x.kind === "stt" && x.suits);
  $("ch-stt").replaceChildren(...stt.map((x) => check("checkbox", "stt", x.id, x.name, c.stt_models.includes(x.id), `ch-stt-${x.id}`)));
  const fillDefault = () => {
    const chosen = [...document.querySelectorAll('#ch-stt input:checked')].map((i) => i.value);
    const sel = $("ch-stt-default"), keep = sel.value || c.stt_default;
    sel.replaceChildren(...stt.filter((x) => chosen.includes(x.id)).map((x) => el("option", x.name, { value: x.id })));
    if (chosen.includes(keep)) sel.value = keep;
  };
  $("ch-stt").onchange = fillDefault;
  $("ch-stt-default").value = "";
  fillDefault();
  const engines = setup.components.filter((x) => x.kind === "tts" && x.suits).map((x) => x.id);
  const vs = voices.filter((v) => engines.includes(v.backend)).map((v) => v.id);
  if (!vs.includes(c.tts_default)) vs.unshift(c.tts_default);
  $("ch-voice").replaceChildren(...vs.map((v) => el("option", v, { value: v })));
  $("ch-voice").value = c.tts_default;
  const turn = setup.components.filter((x) => x.kind === "turn");
  $("ch-turn").replaceChildren(...turn.map((x) => check("radio", "turn", x.id, `${x.name}: ${x.notes}`, c.smart_turn === x.id, `ch-turn-${x.id}`)));
  const saved = setup.choices ? "Saved choices are shown." : "Nothing saved yet: these are the recommendations.";
  const env = setup.env_overrides.length
    ? ` The server's environment sets ${setup.env_overrides.join(", ")}, which wins over saved choices.` : "";
  $("env-note").textContent = here ? saved + env : "This is another platform's plan: choices can only be saved for this machine.";
  for (const e of $("choices-form").elements) e.disabled = !here;
}

$("plan-platform").addEventListener("change", loadSetup);
$("copy-cmds").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText($("setup-cmds").textContent);
    say("copy-msg", "Copied.");
  } catch {
    say("copy-msg", "Copying isn't allowed here: select the commands and copy them by hand.", true);
  }
});
$("choices-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const tok = $("admin-token").value.trim() || sessionStorage.getItem(TOKEN) || "";
  if (!tok) { say("choices-msg", "Enter the admin token first.", true); $("admin-token").focus(); return; }
  const body = {
    platform: setup.platform,
    stt_models: [...document.querySelectorAll('#ch-stt input:checked')].map((i) => i.value),
    stt_default: $("ch-stt-default").value,
    tts_default: $("ch-voice").value,
    smart_turn: document.querySelector('#ch-turn input:checked')?.value,
  };
  say("choices-msg", "Saving…");
  try {
    const r = await fetch("/api/setup/choices", { method: "POST", body: JSON.stringify(body),
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${tok}` } });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || r.statusText);
    sessionStorage.setItem(TOKEN, tok);
    $("admin-token").value = "";
    setup.choices = d.saved;
    say("choices-msg", "Saved. Restart the server to use them." +
      (d.env_overrides.length ? ` (${d.env_overrides.join(", ")} from the environment still win.)` : ""));
  } catch (e) {
    say("choices-msg", `Not saved: ${e.message}`, true);
  }
});

// -- key and start ----------------------------------------------------------------------

$("key-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  sessionStorage.setItem(KEY, $("key-input").value.trim());
  $("key-input").value = "";
  if (await loadAll()) { say("key-msg", "Key accepted."); }
});
$("key-forget").addEventListener("click", () => {
  sessionStorage.removeItem(KEY);
  say("key-msg", "Key forgotten for this tab.");
});
$("refresh").addEventListener("click", loadStatus);

async function loadAll() {
  const ok = await loadStatus();
  if (ok) { await Promise.all([loadVoices(), loadPronunciations()]); await loadSetup(); }
  return ok;
}
loadAll();
