// Record the real demo web UI while speaking commands into it (screen capture, no audio track).
// The spoken audio comes from WAV files that are fed into the page's own microphone pipeline
// (getUserMedia is replaced by a stream that plays the WAV), so VAD, ASR, planning and execution
// all run for real. Writes <out>/frames/<epoch_ms>.jpg and <out>/events.json.
//
// node record_live.mjs --browser <msedge.exe> --url http://127.0.0.1:8765/ --script script.json --out <dir>
// script.json: [{"reset": true}, {"say": "path/to/01.wav", "text": "向左移一点"}, {"wait": 1500}, ...]
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const browser = opt("--browser"), url = opt("--url", "http://127.0.0.1:8765/");
const steps = JSON.parse(fs.readFileSync(opt("--script"), "utf8"));
const out = path.resolve(opt("--out", "live_rec"));
const W = Number(opt("--width", 1920)), H = Number(opt("--height", 1080)), PORT = Number(opt("--port", 9334));
fs.mkdirSync(path.join(out, "frames"), { recursive: true });

const profile = fs.mkdtempSync(path.join(os.tmpdir(), "live-cdp-"));
const proc = spawn(browser, [
  "--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`, "--hide-scrollbars",
  "--autoplay-policy=no-user-gesture-required", "--use-fake-ui-for-media-stream", `--window-size=${W + 30},${H + 176}`, "about:blank",
], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function target() {
  for (let i = 0; i < 100; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      const page = list.find((t) => t.type === "page");
      if (page) return page.webSocketDebuggerUrl;
    } catch {}
    await sleep(100);
  }
  throw new Error("browser did not start");
}

const ws = new WebSocket(await target());
await new Promise((r) => (ws.onopen = r));
let nextId = 1;
const pending = new Map();
let nFrames = 0;
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
  if (m.method === "Page.screencastFrame") {
    const { data, metadata, sessionId } = m.params;
    const ms = Math.round(metadata.timestamp * 1000);
    fs.writeFileSync(path.join(out, "frames", `${ms}.jpg`), Buffer.from(data, "base64"));
    nFrames++;
    cdp("Page.screencastFrameAck", { sessionId }).catch(() => {});
  }
};
const cdp = (method, params = {}) => new Promise((resolve, reject) => {
  const id = nextId++;
  pending.set(id, (m) => (m.error ? reject(new Error(`${method}: ${m.error.message}`)) : resolve(m.result)));
  ws.send(JSON.stringify({ id, method, params }));
});
const evaluate = async (expr) => (await cdp("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result.value;

const SHIM = `(() => {
  const ctx = new AudioContext({ sampleRate: 48000 });
  const dest = ctx.createMediaStreamDestination();
  navigator.mediaDevices.getUserMedia = async () => { await ctx.resume(); return dest.stream; };
  window.__say = async (b64) => {
    await ctx.resume();
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const buf = await ctx.decodeAudioData(bytes.buffer);
    const src = ctx.createBufferSource(); src.buffer = buf; src.connect(dest); src.start();
    window.__ev.push({ t: performance.now(), type: "say_start", dur: buf.duration });
    return buf.duration;
  };
  window.__ev = [];
  window.addEventListener("resize", () => window.__ev.push({ t: performance.now(), type: "resize", w: innerWidth, h: innerHeight, dpr: devicePixelRatio }));
  const Orig = window.WebSocket;
  function Hooked(...a) {
    const w = new Orig(...a);
    w.addEventListener("message", (e) => {
      const m = JSON.parse(e.data);  // the demo server only sends JSON text messages
      if (m.type === "frame") return;
      const r = { t: performance.now(), type: m.type };
      if (m.type === "plan") { r.vlm_ms = m.vlm_ms; r.slots = m.slots; }
      if (m.type === "asr_result") { r.text = m.text; r.asr_ms = m.asr_ms; }
      if (m.type === "run_state") r.running = m.running;
      if (m.type === "status" || m.type === "obs") r.status = m.status;
      window.__ev.push(r);
    });
    return w;
  }
  Hooked.prototype = Orig.prototype;
  Object.assign(Hooked, { CONNECTING: 0, OPEN: 1, CLOSING: 2, CLOSED: 3 });
  window.WebSocket = Hooked;
})();`;

const waitEv = async (pred, timeoutMs, fromIdx = 0) => {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    const hit = await evaluate(`(() => { const e = window.__ev.slice(${fromIdx}); const i = e.findIndex(${pred}); return i < 0 ? -1 : ${fromIdx} + i; })()`);
    if (hit >= 0) return hit;
    await sleep(150);
  }
  return -1;
};

try {
  await cdp("Page.enable");
  await cdp("Runtime.enable");
  await cdp("Page.addScriptToEvaluateOnNewDocument", { source: SHIM });
  await cdp("Page.navigate", { url });
  if ((await waitEv(`(e) => e.type === "obs"`, 90000)) < 0) throw new Error("no initial obs");
  await sleep(1500);
  // Warm-up before recording: the first executed command makes the headless browser shrink the
  // viewport once (an info bar appears). Trigger it now, then reset the scene and clear the log.
  const warm = opt("--warmup");
  await evaluate("toggleVoice()");
  await sleep(1200);
  if (warm) {
    const n0 = await evaluate("window.__ev.length");
    await evaluate(`window.__say(${JSON.stringify(fs.readFileSync(warm).toString("base64"))})`);
    await waitEv(`(e) => e.type === "run_state" && e.running === false`, 120000, n0);
    await sleep(1500);
    const n1 = await evaluate("window.__ev.length");
    await evaluate("resetScene(\"none\")");
    await waitEv(`(e) => e.type === "obs"`, 90000, n1);
    // Clear the warm-up decision from the latency card so the recording starts from a blank state.
    await evaluate(`(() => { const $ = (i) => document.getElementById(i);
      $("latMs").textContent = "—"; $("latNote").textContent = "等待第一条指令";
      $("cmpOurs").style.width = "0%"; $("cmpOursV").textContent = "";
      $("asrMs").textContent = "— ms"; updateMiniSlots([], -1);
      $("agentHm").src = ""; $("wristHm").src = "";
      $("liveSubtitle").className = "subtitle idle"; $("liveSubtitle").textContent = "直接对机械臂说话"; })()`);
    await evaluate("clearHistory(); document.getElementById(\"emptyHint\").innerHTML = \"还没有语音指令。<br/>开启实时语音后直接说话，每一句都会记录在这里。\"");
    await sleep(2000);
    await evaluate("window.__ev.length = 0");
  }
  const vp = await evaluate("[innerWidth, innerHeight]");
  console.log(`viewport ${vp[0]}x${vp[1]}`);
  const timeOrigin = await evaluate("performance.timeOrigin");
  // Screencast at the real window size. With Emulation.setDeviceMetricsOverride active the screencast
  // silently switched to the (smaller) native surface mid-session, so the window itself is sized instead.
  await cdp("Page.startScreencast", { format: "jpeg", quality: 92, maxWidth: W, maxHeight: H + 200, everyNthFrame: 1 });
  const marks = [];
  const mark = async (type, extra = {}) => marks.push({ t_epoch: Date.now(), type, ...extra });
  await sleep(1500);
  for (const s of steps) {
    if (s.reset) {
      await mark("reset");
      const n = await evaluate("window.__ev.length");
      await evaluate("resetScene('none')");
      await waitEv(`(e) => e.type === "obs"`, 90000, n);
      await sleep(1800);
    } else if (s.mic) {
      await evaluate("toggleVoice()");
      await sleep(1200);
    } else if (s.say) {
      const n = await evaluate("window.__ev.length");
      await mark("say", { text: s.text });
      const b64 = fs.readFileSync(s.say).toString("base64");
      await evaluate(`window.__say(${JSON.stringify(b64)})`);
      const asr = await waitEv(`(e) => e.type === "asr_result"`, 30000, n);
      const done = await waitEv(`(e) => e.type === "run_state" && e.running === false`, 240000, Math.max(n, asr));
      console.log(`${s.text}: asr=${asr >= 0} done=${done >= 0}`);
      await sleep(s.after ?? 2200);
    } else if (s.wait) {
      await sleep(s.wait);
    }
  }
  await cdp("Page.stopScreencast");
  await sleep(500);
  const events = await evaluate("window.__ev");
  for (const e of events) e.t_epoch = timeOrigin + e.t;
  fs.writeFileSync(path.join(out, "events.json"), JSON.stringify({ width: W, height: H, events, marks }, null, 1));
  console.log(`frames=${nFrames} events=${events.length} -> ${out}`);
} finally {
  ws.close();
  proc.kill();
}
