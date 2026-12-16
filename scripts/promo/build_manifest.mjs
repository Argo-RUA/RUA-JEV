// Build manifest.js (window.FOOTAGE, read by architecture.html) from a footage directory produced by scripts/record_promo.py.
// Usage: node build_manifest.mjs <footage_dir> --teaser <task_id> [--out manifest.js]   (architecture.html shows that task's first pointing plan)
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const argv = process.argv.slice(2);
const footage = path.resolve(argv[0]);
const opt = (k, d) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const tasks = {};
for (const id of fs.readdirSync(footage)) {
  const metaPath = path.join(footage, id, "meta.json");
  if (!fs.existsSync(metaPath)) continue;
  const m = JSON.parse(fs.readFileSync(metaPath, "utf8"));
  tasks[id] = { dir: pathToFileURL(path.join(footage, id)).href, n: m.n_frames, spec: m.spec, frames: m.frames,
                events: m.events, success: m.success, latencies_ms: m.latencies_ms };
}
const cfg = { hero: opt("--hero"), grid: (opt("--grid", "") || "").split(",").filter(Boolean), heroSpeed: Number(opt("--hero-speed", 3)),
              cmp: opt("--cmp"), teaser: opt("--teaser") };
for (const id of [cfg.hero, cfg.cmp, cfg.teaser, ...cfg.grid].filter(Boolean)) if (!tasks[id]) throw new Error(`task not found in footage: ${id}`);
const out = opt("--out", path.join(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1")), "manifest.js"));
fs.writeFileSync(out, `window.FOOTAGE = ${JSON.stringify({ cfg, tasks })};\n`);
console.log(`manifest: ${Object.keys(tasks).length} tasks -> ${out}`);
