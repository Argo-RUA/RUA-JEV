"""
Record raw promo footage for RUA-JEV (OnePass-RUA-4B-Preview).

For every task this saves, without any overlay or layout:
  <out>/<task_id>/agent/NNNNNN.jpg, wrist/NNNNNN.jpg   streamed simulator frames
  <out>/<task_id>/heat/callK_slotI{.npy,_agent.png,_wrist.png}  pointer heatmap: raw (2,112,112) probs + rendered overlays
  <out>/<task_id>/meta.json                              timeline: turns, plans (real measured latency, slots), outcome

Layout / typography is done afterwards by the promo composer, so the design can be iterated without a GPU.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from onepass_demo.inference_utils import build_batched_obs_inputs, heatmap_to_rgba, slot_summary, slot_to_wire  # noqa: E402
from onepass_demo.model_onepass import decode_action_block  # noqa: E402
from render_showcase_grid import VideoSimClient, _decode_rgb_wire, load_model, warmup_model  # noqa: E402

PROMO_TASKS: List[Dict[str, Any]] = [
    # Hero candidates (multi-turn voice interaction on one table).
    {"id": "hero_bowl_plate", "turns": ["把黑碗放到红色盘子上"], "task_id": 8},
    {"id": "hero_chain_bottle", "turns": ["把瓶子夹起来", "放到柜子上面"], "task_id": 2},
    {"id": "hero_micro_then_task", "turns": ["向左移一点", "向上抬高", "把奶油奶酪放进碗里"], "task_id": 6},
    # Grid tasks.
    {"id": "g_wine_cab", "turns": ["把瓶子放到柜子上面"], "task_id": 2},
    {"id": "g_cheese_bowl", "turns": ["把奶油奶酪放进碗里"], "task_id": 6},
    {"id": "g_wine_rack", "turns": ["把瓶子放到酒架上"], "task_id": 9},
    {"id": "g_mid_drawer", "turns": ["把柜子门拉开"], "task_id": 0},
    {"id": "g_stove_on", "turns": ["打开灶台开关"], "task_id": 7},
    {"id": "g_bowl_plate", "turns": ["把黑碗放到红色盘子上"], "task_id": 8},
    {"id": "g_wine_plate", "turns": ["把红酒瓶放到红色盘子上"], "task_id": 8},
    {"id": "g_live_swap", "turns": ["把碗放到灶台上"], "task_id": 1, "perturbation": "goal_swap"},
    {"id": "g_plate_stove", "turns": ["把红色盘子放到灶台上"], "task_id": 8},
    # Multi-stage (only expected to work with the compositional checkpoint).
    {"id": "m_nesting", "turns": ["把奶油奶酪放进黑碗里，再把黑碗放到红色盘子上"], "task_id": 8, "max_calls": 12},
    {"id": "m_cook", "turns": ["把黑碗放到灶台上并打开灶台开关"], "task_id": 1, "max_calls": 10},
    {"id": "m_drawer_hide", "turns": ["打开最上层抽屉把蓝色盒子放进去并关上"], "task_id": 3, "max_calls": 14},
]


@torch.no_grad()
def pointer_heatmaps(model, h_ctx, v_agent, v_wrist, out, slots) -> Dict[int, np.ndarray]:
    """(2, 112, 112) pointer probabilities for every slot that points at the image."""
    res: Dict[int, np.ndarray] = {}
    if not hasattr(model.pointer_head, "compute_dense_heatmap"):
        return res
    ctx_d, _, _ = model.mini_head.encode_context(h_ctx)
    vis_cache = model.pointer_head.encode_views(v_agent, v_wrist)
    h_slots = model.mini_head.decode_slot_states_teacher_forced(ctx_d, out["fields"][:, : len(slots), :], vis_cache["feats"])
    for i, s in enumerate(slots):
        if s.op not in ("MOVE_TO_ANCHOR", "LOOK_AT", "GUARDED_PUSH"):
            continue
        op_id = out["fields"][:, i : i + 1, 0]
        q_op = model.mini_head.op_cond_norm(h_slots[:, i : i + 1, :] + model.mini_head.intra_op_emb(op_id))
        hm = model.pointer_head.compute_dense_heatmap(q_op, vis_cache)[0, 0]
        res[i] = F.softmax(hm.reshape(-1).float(), dim=0).reshape(2, 112, 112).cpu().numpy().astype(np.float16)
    return res


@torch.no_grad()
def record_task(sim, model, processor, device, spec, out_dir: Path, size: int, every_n: int, quality: int) -> Dict[str, Any]:
    d = out_dir / spec["id"]
    for sub in ("agent", "wrist", "heat"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    frames: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []

    def save_pair(ag_jpg: bytes, wr_jpg: bytes, info: Dict[str, Any]) -> None:
        idx = len(frames)
        (d / "agent" / f"{idx:06d}.jpg").write_bytes(ag_jpg)
        (d / "wrist" / f"{idx:06d}.jpg").write_bytes(wr_jpg)
        frames.append(info)

    def save_obs(obs: Dict[str, Any], info: Dict[str, Any]) -> None:
        def enc(w):
            buf = io.BytesIO()
            _decode_rgb_wire(w).resize((size, size), Image.Resampling.LANCZOS).save(buf, format="JPEG", quality=quality)
            return buf.getvalue()
        save_pair(enc(obs["agent_rgb"]), enc(obs["wrist_rgb"]), info)

    obs = sim.call({"cmd": "reset", "spec": {
        "suite": "libero_goal", "task_id": int(spec["task_id"]), "trial_id": int(spec.get("trial_id", 40)),
        "perturbation": str(spec.get("perturbation", "none")), "image_size": 448, "seed": 7,
    }})["obs"]
    save_obs(obs, {"phase": "init", "slot_idx": -1, "grip_cm": None})

    calls, success, stopped = 0, False, False
    for turn_idx, text in enumerate(spec["turns"]):
        obs = sim.call({"cmd": "set_instruction", "text": text})["obs"]
        events.append({"frame": len(frames), "type": "turn", "turn": turn_idx, "text": text})
        stopped = False
        for _ in range(int(spec.get("max_calls", 6))):
            obs_item = {
                "instruction": str(obs["instruction"]),
                "receipt_text": str(obs["receipt_text"]),
                "agent_rgb": _decode_rgb_wire(obs["agent_rgb"]),
                "wrist_rgb": _decode_rgb_wire(obs["wrist_rgb"]),
                "history_pairs": [(_decode_rgb_wire(a), _decode_rgb_wire(w), str(rc)) for (a, w, rc) in obs.get("history_pairs", [])],
            }
            prompt_in = build_batched_obs_inputs(processor, [obs_item], device=device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            h_ctx, v_agent, v_wrist = model.extract_vlm_features(prompt_in)
            out = model.mini_head.predict_autoregressive(
                h_ctx=h_ctx, v_agent=v_agent, v_wrist=v_wrist,
                pointer_head=model.pointer_head, deterministic=True, temperature=0.0,
            )
            torch.cuda.synchronize(device)
            vlm_ms = (time.perf_counter() - t0) * 1000.0
            calls += 1
            slots = decode_action_block(int(out["block_len"][0].item()), out["fields"][0], offset_frame="cam_horiz")
            heat = pointer_heatmaps(model, h_ctx, v_agent, v_wrist, out, slots)
            heat_files = {}
            for i, hm in heat.items():
                stem = f"heat/call{calls:02d}_slot{i}"
                np.save(d / f"{stem}.npy", hm)
                heatmap_to_rgba(hm[0].astype(np.float32), size=size).save(d / f"{stem}_agent.png")
                heatmap_to_rgba(hm[1].astype(np.float32), size=size).save(d / f"{stem}_wrist.png")
                heat_files[str(i)] = stem
            events.append({
                "frame": len(frames), "type": "plan", "call": calls, "turn": turn_idx,
                "vlm_ms": round(vlm_ms, 1), "n_history": len(obs_item["history_pairs"]),
                "slots": [slot_summary(s, i) for i, s in enumerate(slots)], "heat": heat_files,
            })

            def on_frame(m: Dict[str, Any]) -> None:
                save_pair(m["agent_jpg"], m["wrist_jpg"], {"phase": "exec", "call": calls, "slot_idx": int(m["slot_idx"]), "grip_cm": round(float(m["grip_cm"]), 2)})

            resp = sim.call({"cmd": "step_block", "slots": [slot_to_wire(s) for s in slots],
                             "stream_every_n": every_n, "stream_size": size, "stream_quality": quality}, on_frame=on_frame)
            obs, res = resp["obs"], resp["result"]
            events.append({"frame": len(frames), "type": "block_end", "call": calls,
                           "guard": res.get("guard_reason"), "guard_triggered": bool(res.get("guard_triggered")),
                           "terminated_by_policy": bool(res.get("terminated_by_policy"))})
            success = bool(obs.get("success"))
            if res.get("terminated_by_policy") or obs.get("done"):
                stopped = True
                break
    events.append({"frame": len(frames), "type": "end", "success": success, "stopped_by_policy": stopped})
    meta = {"spec": spec, "size": size, "every_n": every_n, "n_frames": len(frames), "frames": frames, "events": events,
            "calls": calls, "success": success, "latencies_ms": [e["vlm_ms"] for e in events if e["type"] == "plan"]}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    lat = meta["latencies_ms"]
    print(f"[promo] {spec['id']:22s} frames={len(frames):4d} calls={calls:2d} success={success} "
          f"lat_ms={min(lat) if lat else 0:.0f}-{max(lat) if lat else 0:.0f}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Record raw promo footage (frames + real latencies + heatmaps).")
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--ckpt-path", required=True)
    ap.add_argument("--sim-python", required=True)
    ap.add_argument("--sim-root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="Comma-separated task ids to record (default: all)")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--every-n", type=int, default=2)
    ap.add_argument("--quality", type=int, default=92)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    model, processor = load_model(args.base_model, args.ckpt_path, device)
    warmup_model(model, processor, device)
    sim = VideoSimClient(args.sim_python, args.sim_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wanted = {s for s in args.only.split(",") if s}
    summary = []
    try:
        for spec in PROMO_TASKS:
            if wanted and spec["id"] not in wanted:
                continue
            m = record_task(sim, model, processor, device, spec, out, args.size, args.every_n, args.quality)
            summary.append({"id": spec["id"], "success": m["success"], "calls": m["calls"], "latencies_ms": m["latencies_ms"], "n_frames": m["n_frames"]})
            (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    finally:
        sim.close()


if __name__ == "__main__":
    main()
