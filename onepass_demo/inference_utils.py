"""
Minimal Inference Prompt Builder & Wire Helpers for RUA-JEV (OnePass-RUA-4B-Preview).

Standalone inference-only module (no training dependencies).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image

from .action_schema import (
    ActionSlot,
    DELTA_DIST_BINS_M,
    DX_BINS_M,
    DY_BINS_M,
    DZ_BINS_M,
    PointerGridSpec,
    RETRACT_Z_BINS_M,
    ROTATE_DEG_BINS,
)

_GRID_SPEC = PointerGridSpec(image_size=448)

OP_ZH = {
    "MOVE_TO_ANCHOR": "定点移动",
    "MOVE_DELTA": "相对微移",
    "GRIPPER": "夹爪",
    "LOOK_AT": "对准观察",
    "GUARDED_PUSH": "柔顺推动",
    "ROTATE_WRIST": "腕部旋转",
    "RETRACT": "安全抬升",
    "TERMINATE": "完成",
}

# World-frame direction words as seen from the agentview camera (forward = -x, left = -y).
_AXIS_WORDS = {
    "world_x": ("向前", "向后"),
    "world_y": ("向左", "向右"),
    "world_z": ("向下", "向上"),
    "cam_u": ("画面左移", "画面右移"),
    "cam_v": ("画面上移", "画面下移"),
}


def _as_pil(x: Any) -> Image.Image:
    if isinstance(x, Image.Image):
        return x
    arr = np.asarray(x, dtype=np.uint8)
    return Image.fromarray(arr)


def slot_to_wire(slot: ActionSlot) -> Dict[str, Any]:
    """Serialize an ActionSlot into pure Python built-ins (cross-Python / cross-NumPy safe)."""
    return {
        "op": str(slot.op),
        "cam": None if slot.cam is None else str(slot.cam),
        "patch_rc": None if slot.patch_rc is None else (int(slot.patch_rc[0]), int(slot.patch_rc[1])),
        "subcell_rc": None if slot.subcell_rc is None else (int(slot.subcell_rc[0]), int(slot.subcell_rc[1])),
        "offset_frame": str(slot.offset_frame),
        "dx_bin": int(slot.dx_bin),
        "dy_bin": int(slot.dy_bin),
        "dz_bin": int(slot.dz_bin),
        "orient_bin": int(slot.orient_bin),
        "axis": str(slot.axis),
        "dist_bin": int(slot.dist_bin),
        "gripper_cmd": str(slot.gripper_cmd),
        "contact_mode": str(slot.contact_mode),
        "retract_z_bin": int(slot.retract_z_bin),
        "rot_deg_bin": int(slot.rot_deg_bin),
    }


def heatmap_to_rgba(prob_2d: Any, size: int = 224) -> Image.Image:
    """Render a (H, W) pointer probability map as a single-hue (accent blue #2457d6) transparent RGBA image."""
    p = np.asarray(prob_2d, dtype=np.float32)
    pmax = float(p.max())
    # Gamma lift so secondary peaks stay visible without washing out the background.
    norm = np.zeros_like(p) if pmax <= 1e-8 else np.power(np.clip(p / pmax, 0.0, 1.0), 0.55)
    rgba = np.stack([
        0.14 + 0.36 * norm,
        0.34 + 0.40 * norm,
        0.84 + 0.16 * norm,
        np.clip((norm - 0.10) * 0.95, 0.0, 0.62),
    ], axis=-1)
    img = Image.fromarray(np.clip(rgba * 255.0, 0, 255).astype(np.uint8), mode="RGBA")
    return img.resize((size, size), Image.Resampling.BILINEAR)


def slot_summary(slot: ActionSlot, idx: int) -> Dict[str, Any]:
    """Human-readable (Chinese) summary of one action slot, plus its normalized pointer location."""
    u_norm = v_norm = None
    if slot.patch_rc is not None and slot.subcell_rc is not None:
        u, v = _GRID_SPEC.decode_pixel(
            int(slot.patch_rc[0]), int(slot.patch_rc[1]),
            int(slot.subcell_rc[0]), int(slot.subcell_rc[1]),
        )
        u_norm, v_norm = round(u / 448.0, 4), round(v / 448.0, 4)
    detail = ""
    if slot.op in ("MOVE_TO_ANCHOR", "LOOK_AT", "GUARDED_PUSH"):
        cam = "全局相机" if slot.cam == "agentview" else "腕部相机"
        off = [DX_BINS_M[slot.dx_bin], DY_BINS_M[slot.dy_bin], DZ_BINS_M[slot.dz_bin]]
        if any(abs(x) > 1e-6 for x in off):
            detail = f"{cam} · 偏移 ({off[0]*100:+.0f}, {off[1]*100:+.0f}, {off[2]*100:+.0f} cm)"
        else:
            detail = f"{cam} · 指向目标"
    elif slot.op == "GRIPPER":
        detail = "张开" if slot.gripper_cmd == "open" else "闭合"
    elif slot.op == "MOVE_DELTA":
        dist = DELTA_DIST_BINS_M[slot.dist_bin] * 100.0
        neg, pos = _AXIS_WORDS.get(slot.axis, (slot.axis + " -", slot.axis + " +"))
        detail = f"{neg if dist < 0 else pos} {abs(dist):.0f} cm"
    elif slot.op == "RETRACT":
        detail = f"+{RETRACT_Z_BINS_M[slot.retract_z_bin] * 100:.0f} cm"
    elif slot.op == "ROTATE_WRIST":
        detail = f"{ROTATE_DEG_BINS[slot.rot_deg_bin]:+d}°"
    return {
        "idx": idx,
        "op": slot.op,
        "op_zh": OP_ZH.get(slot.op, slot.op),
        "cam": slot.cam,
        "u_norm": u_norm,
        "v_norm": v_norm,
        "detail": detail,
    }


def build_batched_obs_inputs(
    processor: Any,
    obs_batch: Sequence[Dict[str, Any]],
    device: torch.device,
    system_prompt: Optional[str] = None,
    padding_side: Optional[str] = None,
) -> Dict[str, Any]:
    """Build Qwen3.5 dual-view + history + receipt multimodal prompt tensors for OnePass inference."""
    from .model_onepass import configure_qwen35_processor

    configure_qwen35_processor(processor)
    sys_text = system_prompt or (
        "You are OnePass-RUA, a robotic manipulation controller. "
        "Inspect the history and current dual-view observations (agentview, wrist) "
        "and predict the next causal action block."
    )

    texts: List[str] = []
    images: List[Image.Image] = []
    for obs in obs_batch:
        ag = _as_pil(obs["agent_pil"] if obs.get("agent_pil") is not None else obs["agent_rgb"])
        wr = _as_pil(obs["wrist_pil"] if obs.get("wrist_pil") is not None else obs["wrist_rgb"])
        content: List[Dict[str, Any]] = [{"type": "text", "text": f"Task: {obs['instruction']}\n"}]
        hist = obs.get("history_pairs") or []
        if hist:
            content.append({"type": "text", "text": "Recent history:\n"})
            for idx, (h_ag, h_wr, h_rec) in enumerate(hist):
                h_ag_pil = _as_pil(h_ag)
                h_wr_pil = _as_pil(h_wr)
                content.append({"type": "text", "text": f"Step -{len(hist) - idx} [agentview, wrist]:"})
                content.append({"type": "image", "image": h_ag_pil})
                content.append({"type": "image", "image": h_wr_pil})
                images.extend([h_ag_pil, h_wr_pil])
                if h_rec:
                    content.append({"type": "text", "text": f" Receipt: {h_rec}\n"})

        content.append({"type": "text", "text": "Current observation [agentview 448px, wrist 448px]:"})
        content.append({"type": "image", "image": ag})
        content.append({"type": "image", "image": wr})
        images.extend([ag, wr])

        ptxt = obs.get("receipt_text", "")
        tail = f"\nProprioception: {ptxt}\nPredict action block." if ptxt else "\nPredict action block."
        content.append({"type": "text", "text": tail})

        messages = [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": content},
        ]
        try:
            txt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            txt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        texts.append(txt)

    tok = getattr(processor, "tokenizer", None)
    orig_side = getattr(tok, "padding_side", None) if tok is not None else None
    if padding_side is not None and tok is not None:
        tok.padding_side = padding_side
    try:
        inputs = processor(text=texts, images=images, return_tensors="pt", padding=True)
    finally:
        if padding_side is not None and tok is not None and orig_side is not None:
            tok.padding_side = orig_side

    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
