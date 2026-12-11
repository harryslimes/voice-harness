// Microphone -> PCM16 16 kHz mono in 20 ms chunks (ported from Muse).
// The AudioContext runs at the device rate (44.1/48 kHz); downsample here.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buf = new Float32Array(0);
    this._pcm = new Int16Array(0);
    this._chunk = 320; // 20 ms at 16 kHz
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch || ch.length === 0) return true;
    const ratio = sampleRate / 16000;

    const all = new Float32Array(this._buf.length + ch.length);
    all.set(this._buf, 0);
    all.set(ch, this._buf.length);

    const n = Math.floor(all.length / ratio);
    if (n === 0) { this._buf = all; return true; }
    const out = new Int16Array(n);
    for (let i = 0; i < n; i++) {
      // average over the source window: a cheap low-pass before decimating
      const a = Math.floor(i * ratio), b = Math.max(a + 1, Math.floor((i + 1) * ratio));
      let s = 0;
      for (let j = a; j < b; j++) s += all[j] || 0;
      const v = Math.max(-1, Math.min(1, s / (b - a)));
      out[i] = v < 0 ? v * 32768 : v * 32767;
    }
    this._buf = all.slice(Math.floor(n * ratio));

    const pcm = new Int16Array(this._pcm.length + out.length);
    pcm.set(this._pcm, 0);
    pcm.set(out, this._pcm.length);
    let off = 0;
    while (pcm.length - off >= this._chunk) {
      const c = pcm.slice(off, off + this._chunk);
      this.port.postMessage(c.buffer, [c.buffer]);
      off += this._chunk;
    }
    this._pcm = pcm.slice(off);
    return true;
  }
}
registerProcessor("capture-processor", CaptureProcessor);
