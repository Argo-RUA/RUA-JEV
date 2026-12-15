// Build scripts/promo/ws_manifest.js (window.WS) from record_ws.py output.
// node build_ws_manifest.mjs <footage_dir> [id1,id2,...]
// Heatmaps embedded in plan events are written to <task>/hm/<k>.png.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL, fileURLToPath } from "node:url";

const [root, only] = process.argv.slice(2);
const here = path.dirname(fileURLToPath(import.meta.url));
const ids = only ? only.split(",") : fs.readdirSync(root).filter((d) => fs.existsSync(path.join(root, d, "events.json")));
const OPS = { "定点移动": "移动", "夹爪": "夹爪", "安全抬升": "抬升", "相对微移": "微移", "腕部旋转": "旋转", "完成": "完成" };

const tasks = {};
for (const id of ids) {
  const dir = path.join(root, id);
  const rec = JSON.parse(fs.readFileSync(path.join(dir, "events.json"), "utf8"));
  const frames = fs.readdirSync(path.join(dir, "frames")).map((f) => +f.slice(0, -4)).sort((a, b) => a - b);
  const t0 = rec.t0 * 1000;
  fs.mkdirSync(path.join(dir, "hm"), { recursive: true });
  const plans = [];
  let end = null;
  for (const e of rec.events) {
    if (e.type === "plan") {
      const k = plans.length;
      if (e.heatmap_agent_b64) fs.writeFileSync(path.join(dir, "hm", `${k}.png`), Buffer.from(e.heatmap_agent_b64, "base64"));
      const ops = (e.slots || []).map((s) => OPS[s.op_zh] || s.op_zh || s.op);
      const pts = [];
      for (const s of e.slots || []) if (s.cam === "agentview" && s.u_norm != null && !pts.some((p) => Math.hypot(p[0] - s.u_norm, p[1] - s.v_norm) < 0.02)) pts.push([s.u_norm, s.v_norm]);
      plans.push({ t: Math.round(e.t * 1000 - t0), ms: e.vlm_ms, n: ops.length, ops, pts, hm: !!e.heatmap_agent_b64 });
    } else if (e.type === "run_state" && e.running === false && end === null) {
      end = Math.round(e.t * 1000 - t0);
    }
  }
  tasks[id] = {
    dir: pathToFileURL(dir).href, instr: rec.spec.instruction, t0,
    frames: frames.map((f) => f - t0).filter((f) => f >= -2000),
    plans, end,
  };
  console.log(`${id}: ${frames.length} frames, plans ${plans.map((p) => Math.round(p.ms)).join("/")}, end ${end} ms`);
}
fs.writeFileSync(path.join(here, "ws_manifest.js"), `window.WS = ${JSON.stringify({ tasks })};\n`);
