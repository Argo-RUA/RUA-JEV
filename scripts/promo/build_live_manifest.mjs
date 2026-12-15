// Build scripts/promo/live_manifest.js (window.LIVE) from a record_live.mjs output directory.
// node build_live_manifest.mjs <rec_dir> [--sections "0-2:同一张桌子，连续三句|3:重置后：打开灶台|4:重置后：拉开柜门"]
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";

const argv = process.argv.slice(2);
const dir = path.resolve(argv[0]);
const opt = (k, d) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const here = path.dirname(fileURLToPath(import.meta.url));

const frames = fs.readdirSync(path.join(dir, "frames")).filter((f) => f.endsWith(".jpg")).map((f) => +f.slice(0, -4)).sort((a, b) => a - b);
const t0 = frames[0];
const rel = (epoch) => +((epoch - t0) / 1000).toFixed(3);
const rec = JSON.parse(fs.readFileSync(path.join(dir, "events.json"), "utf8"));
const ev = rec.events;
const sayMarks = rec.marks.filter((m) => m.type === "say");

const cmds = [];
let cur = null;
for (const e of ev) {
  if (e.type === "say_start") {
    cur = { said: rel(e.t_epoch), dur: e.dur, text: sayMarks[cmds.length]?.text || "", asr_t: null, asr_text: "", asr_ms: null, plans: [], end: null };
    cmds.push(cur);
  } else if (!cur) {
    continue;
  } else if (e.type === "asr_result" && cur.asr_t === null) {
    cur.asr_t = rel(e.t_epoch); cur.asr_text = e.text; cur.asr_ms = e.asr_ms;
  } else if (e.type === "plan") {
    cur.plans.push({ t: rel(e.t_epoch), vlm_ms: e.vlm_ms, n: (e.slots || []).length, ops: (e.slots || []).map((s) => s.op_zh || s.op) });
  } else if (e.type === "run_state" && e.running === false && cur.plans.length && cur.end === null) {
    cur.end = rel(e.t_epoch);
  }
}
const resets = rec.marks.filter((m) => m.type === "reset").map((m) => rel(m.t_epoch));

const sections = [];
for (const part of opt("--sections", "0-2:同一张桌子，连续三句|3:重置场景后：打开灶台|4:重置场景后：拉开柜门").split("|")) {
  const [range, title] = part.split(":");
  const [a, b] = range.split("-").map(Number);
  sections.push({ from: a, to: Number.isFinite(b) ? b : a, title });
}

const LIVE = {
  dir: pathToFileURL(path.join(dir, "frames")).href,
  width: rec.width, height: rec.height,
  t0_epoch: t0,
  frames: frames.map((f) => f - t0),
  duration: rel(frames.at(-1)),
  cmds, resets, sections,
};
const out = path.join(here, "live_manifest.js");
fs.writeFileSync(out, `window.LIVE = ${JSON.stringify(LIVE)};\n`);
console.log(`${cmds.length} commands, ${frames.length} frames, ${LIVE.duration}s -> ${out}`);
for (const c of cmds) console.log(` ${c.said}s 「${c.text}」 asr@${c.asr_t} plans=${c.plans.map((p) => Math.round(p.vlm_ms)).join("/")} end@${c.end}`);
