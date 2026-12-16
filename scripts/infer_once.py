"""
Standalone Minimal Inference Example for OnePass-RUA-4B-Preview (`scripts/infer_once.py`).

Demonstrates loading the OnePass-RUA-4B-Preview checkpoint and running a single
0-token forward pass (~75 ms on NVIDIA H20) on a pair of RGB images + a voice/text instruction.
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
from onepass_demo.model_onepass import (
    OnePassConfig,
    OnePassRUAModel,
    configure_qwen35_processor,
    decode_action_block,
)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Run one 0-token OnePass-RUA-4B-Preview inference step.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--ckpt-path", type=str, required=True, help="Path to onepass_rua_4b_preview.pt (OnePass-RUA-4B-Preview)")
    parser.add_argument("--agent-img", type=str, required=True, help="Path to agentview RGB image")
    parser.add_argument("--wrist-img", type=str, required=True, help="Path to wrist RGB image")
    parser.add_argument("--instruction", type=str, default="把红酒瓶放到木柜顶部")
    args = parser.parse_args()

    from transformers import AutoProcessor

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    processor = configure_qwen35_processor(AutoProcessor.from_pretrained(args.base_model))

    ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get("policy_state_dict", ckpt.get("model_state_dict", ckpt))
    ckpt_args = ckpt.get("args", {})

    cfg = OnePassConfig(
        max_block_len=int(ckpt_args.get("max_slots", 4)),
        pointer_type=ckpt_args.get("pointer_type", "heatmap_2d"),
        decoder_type=ckpt_args.get("decoder_type", "causal_mini_head"),
    )
    model = OnePassRUAModel.from_pretrained_qwen35(
        model_path=args.base_model,
        config=cfg,
        torch_dtype=(torch.bfloat16 if device.type == "cuda" else torch.float32),
        device_map={"": str(device)},
        # Released weights: the LoRA is already merged into --base-model and the .pt only holds the heads.
        use_lora=not bool(ckpt_args.get("merged_backbone", False)),
        lora_r=int(ckpt_args.get("lora_r", 16)),
        lora_alpha=int(ckpt_args.get("lora_alpha", 32)),
    )
    cur = model.state_dict()
    model.load_state_dict({k: v for k, v in sd.items() if k in cur and tuple(v.shape) == tuple(cur[k].shape)}, strict=False)
    if hasattr(model.backbone, "merge_and_unload"):
        model.backbone = model.backbone.merge_and_unload()
    model.eval()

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
        temperature=0.0,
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
