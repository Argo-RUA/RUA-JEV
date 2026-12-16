"""Record clean simulator footage from a running demo server over its WebSocket.

For every task: reset the scene, send the instruction as text, and save every streamed
agent/wrist frame plus each plan (measured vlm_ms, action slots, heatmaps) with wall-clock
timestamps. Run it next to the server (e.g. on the GPU box) so frame timing is not distorted
by network bandwidth. Output: <out>/<task_id>/{frames/*.jpg, wrist/*.jpg, events.json}.

python scripts/promo/record_ws.py --url ws://127.0.0.1:8765/ws --tasks scripts/promo/tasks.example.json --out footage_ws
tasks.json: a list of {"id", "instruction"} objects; optional per-task "task_id" / "trial_id" (LIBERO-Goal scene,
default --task-id / --trial-id) and "perturbation" (sent to the server reset; server default "none").
The ids in tasks.example.json are the ones grid_compose.html and race_compose.html use by default.
"""
import argparse
import asyncio
import base64
import json
import time
from pathlib import Path

import websockets


async def wait_for(ws, pred, timeout, sink=None):
    end = time.time() + timeout
    while time.time() < end:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, end - time.time()))
        except asyncio.TimeoutError:
            break
        m = json.loads(raw)
        if sink:
            sink(m, time.time())
        if pred(m):
            return m
    return None


async def record_task(ws, spec, out: Path, args):
    d = out / spec["id"]
    (d / "frames").mkdir(parents=True, exist_ok=True)
    (d / "wrist").mkdir(parents=True, exist_ok=True)
    reset = {"action": "reset", "suite": "libero_goal", "task_id": spec.get("task_id", args.task_id),
             "trial_id": spec.get("trial_id", args.trial_id)}
    if "perturbation" in spec:
        reset["perturbation"] = spec["perturbation"]
    await ws.send(json.dumps({"action": "stop"}))
    await ws.send(json.dumps(reset))
    await wait_for(ws, lambda m: m.get("type") == "obs", 120)
    await wait_for(ws, lambda m: False, 1.5)
    await ws.send(json.dumps({"action": "set_speed", "stream_every_n": args.stream_every_n}))

    events, n = [], [0]

    def save_img(name, b64, t):
        if b64:
            (d / name / f"{int(t * 1000)}.jpg").write_bytes(base64.b64decode(b64))

    def sink(m, t):
        typ = m.get("type")
        if typ in ("frame", "obs"):
            save_img("frames", m.get("agent_jpg"), t)
            save_img("wrist", m.get("wrist_jpg"), t)
            n[0] += 1
            if typ == "frame":
                events.append({"t": t, "type": "frame", "slot_idx": m.get("slot_idx"), "grip_cm": m.get("grip_cm")})
            else:
                events.append({"t": t, "type": "obs", "status": m.get("status")})
        elif typ == "plan":
            events.append({"t": t, "type": "plan", "vlm_ms": m.get("vlm_ms"), "slots": m.get("slots"),
                           "heatmap_agent_b64": m.get("heatmap_agent_b64")})
        elif typ in ("run_state", "status", "error"):
            events.append({"t": t, "type": typ, **{k: m.get(k) for k in ("running", "status", "error") if k in m}})

    t0 = time.time()
    sink({"type": "obs", "status": "start"}, t0)  # placeholder event; first real frame follows
    await ws.send(json.dumps({"action": "command", "instruction": spec["instruction"]}))
    await wait_for(ws, lambda m: m.get("type") == "run_state" and m.get("running") is False, args.timeout, sink)
    await wait_for(ws, lambda m: False, 1.0, sink)
    (d / "events.json").write_text(json.dumps({"spec": spec, "t0": t0, "events": events}, ensure_ascii=False))
    plans = [round(e["vlm_ms"]) for e in events if e["type"] == "plan"]
    print(f"{spec['id']}: frames={n[0]} plans={plans} dur={time.time() - t0:.1f}s", flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", default="footage_ws")
    ap.add_argument("--task-id", type=int, default=8)
    ap.add_argument("--trial-id", type=int, default=40)
    ap.add_argument("--stream-every-n", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=240)
    args = ap.parse_args()
    out = Path(args.out)
    specs = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    async with websockets.connect(args.url, max_size=None) as ws:
        await wait_for(ws, lambda m: m.get("type") == "obs", 120)
        for spec in specs:
            await record_task(ws, spec, out, args)


if __name__ == "__main__":
    asyncio.run(main())
