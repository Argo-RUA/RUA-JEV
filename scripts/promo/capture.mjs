// Render a composer page (default grid_compose.html) frame by frame through the Chrome DevTools Protocol and encode with ffmpeg.
// Usage:
//   node capture.mjs --browser <chrome-or-edge.exe> [--html <page.html>] --out promo.mp4 [--fps 30] [--from 0] [--to <sec>]
//   node capture.mjs --browser <...> --stills 1.5,6,12 --still-dir ./stills      (preview frames only)
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const here = path.dirname(fileURLToPath(import.meta.url));
const browser = opt("--browser");
const html = path.resolve(opt("--html", path.join(here, "grid_compose.html")));
const fps = Number(opt("--fps", 30));
const W = 1920, H = 1080, PORT = Number(opt("--port", 9333));
if (!browser) throw new Error("--browser is required");

const profile = fs.mkdtempSync(path.join(os.tmpdir(), "promo-cdp-"));
const proc = spawn(browser, [
  "--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`, "--hide-scrollbars",
  "--allow-file-access-from-files", "--disable-gpu", `--window-size=${W},${H}`, "about:blank",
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
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
};
const cdp = (method, params = {}) => new Promise((resolve, reject) => {
  const id = nextId++;
  pending.set(id, (m) => (m.error ? reject(new Error(`${method}: ${m.error.message}`)) : resolve(m.result)));
  ws.send(JSON.stringify({ id, method, params }));
});
const evaluate = async (expr) => (await cdp("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result.value;

await cdp("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });
await cdp("Page.navigate", { url: pathToFileURL(html).href });
for (let i = 0; i < 200 && !(await evaluate("window.READY === true").catch(() => false)); i++) await sleep(50);
const total = await evaluate("window.TOTAL");
console.log(`timeline: ${total.toFixed(2)} s`);

async function shot(t, fmt = "jpeg") {
  await evaluate(`window.seek(${t})`);
  const r = await cdp("Page.captureScreenshot", { format: fmt, quality: fmt === "jpeg" ? 95 : undefined, captureBeyondViewport: false });
  return Buffer.from(r.data, "base64");
}

try {
  const stills = opt("--stills");
  if (stills) {
    const dir = path.resolve(opt("--still-dir", "."));
    fs.mkdirSync(dir, { recursive: true });
    for (const t of stills.split(",").map(Number)) {
      fs.writeFileSync(path.join(dir, `still_${t.toFixed(2)}.png`), await shot(t, "png"));
    }
    console.log(`stills -> ${dir}`);
  } else {
    const out = path.resolve(opt("--out", "promo.mp4"));
    const t0 = Number(opt("--from", 0)), t1 = Math.min(Number(opt("--to", total)), total);
    const ff = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(fps), "-c:v", "mjpeg", "-i", "-",
      "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], { stdio: ["pipe", "inherit", "inherit"] });
    const n = Math.round((t1 - t0) * fps);
    const started = Date.now();
    for (let i = 0; i < n; i++) {
      const buf = await shot(t0 + i / fps);
      if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once("drain", r));
      if (i % 60 === 0) process.stdout.write(`\rframe ${i}/${n}  ${((Date.now() - started) / 1000).toFixed(0)} s`);
    }
    ff.stdin.end();
    await new Promise((r) => ff.on("close", r));
    console.log(`\nvideo -> ${out}`);
  }
} finally {
  ws.close();
  proc.kill();
}
