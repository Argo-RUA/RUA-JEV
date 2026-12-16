"""
Minimal inference example for OnePass-RUA-4B-Preview (`scripts/infer_once.py`).

Loads the released checkpoint and runs one forward pass (no decoded tokens) on an
agentview + wrist RGB image pair and a text instruction, then prints the action block.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onepass_demo.inference_utils import build_batched_obs_inputs
from onepass_demo.model_onepass import decode_action_block, load_onepass_policy


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Run one OnePass-RUA-4B-Preview inference step.")
    parser.add_argument(
        "--model", type=str, default="Argo-RUA/OnePass-RUA-4B-Preview",
        help="Released model directory or Hugging Face Hub repo id",
    )
    parser.add_argument("--agent-img", type=str, required=True, help="Path to agentview RGB image")
    parser.add_argument("--wrist-img", type=str, required=True, help="Path to wrist RGB image")
    parser.add_argument("--instruction", type=str, default="把红酒瓶放到木柜顶部")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, processor = load_onepass_policy(args.model, device)

    obs_item = {
        "instruction": args.instruction,
        "receipt_text": "guard=init m=0/0",
        "agent_rgb": Image.open(args.agent_img).convert("RGB").resize((448, 448)),
        "wrist_rgb": Image.open(args.wrist_img).convert("RGB").resize((448, 448)),
        "history_pairs": [],
    }
    prompt_in = build_batched_obs_inputs(processor, [obs_item], device=device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    h_ctx, v_agent, v_wrist = model.extract_vlm_features(prompt_in)
    out = model.mini_head.predict_autoregressive(
        h_ctx=h_ctx,
        v_agent=v_agent,
        v_wrist=v_wrist,
        pointer_head=model.pointer_head,
        deterministic=True,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    slots = decode_action_block(int(out["block_len"][0].item()), out["fields"][0], offset_frame="cam_horiz")
    print(f"Instruction : {args.instruction}")
    print(f"Latency     : {dt_ms:.1f} ms (0 decode tokens)")
    print(f"Block len L : {len(slots)}")
    for i, s in enumerate(slots):
        print(f"  Slot #{i+1}: {s}")


if __name__ == "__main__":
    main()
