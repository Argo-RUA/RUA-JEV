"""
OnePass-RUA Shared Data Format, AR-JSON Serialization, Camera/Depth Storage
and Dataset Integrity Helpers.

Provides:
- Conversion between ActionSlot, discrete head labels and the equivalent compact AR-JSON string
- Formatting of the non-privileged System-0 execution receipt fed back to the model
- RGB / 16-bit depth image I/O and camera metadata (de)serialization for 3D unprojection
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from onepass_demo.action_schema import (
    ActionSlot,
    CameraSnapshot,
    CONTACT_MODES,
    DELTA_AXES,
    DELTA_DIST_BINS_M,
    DX_BINS_M,
    DY_BINS_M,
    DZ_BINS_M,
    GRIPPER_CMDS,
    OP_TO_ID,
    OPERATIONS,
    ORIENTATION_PRESETS,
    PointerGridSpec,
    RETRACT_Z_BINS_M,
    ROTATE_DEG_BINS,
    SlotReceipt,
)

CAM_NAMES = ("agentview", "robot0_eye_in_hand")
CAM_TO_ID = {c: i for i, c in enumerate(CAM_NAMES)}
ORIENT_NAMES = tuple(name for name, _ in ORIENTATION_PRESETS)
OFFSET_FRAMES = ("cam_horiz", "world")
OFFSET_FRAME_TO_ID = {f: i for i, f in enumerate(OFFSET_FRAMES)}
DELTA_AXIS_TO_ID = {a: i for i, a in enumerate(DELTA_AXES)}
GRIPPER_CMD_TO_ID = {g: i for i, g in enumerate(GRIPPER_CMDS)}
CONTACT_MODE_TO_ID = {c: i for i, c in enumerate(CONTACT_MODES)}


# ---------------------------------------------------------------------------
# 1. Image & Metric Depth Compact I/O (JPEG RGB + uint16 0.1mm PNG depth)
# ---------------------------------------------------------------------------
def save_rgb_jpeg(rgb: np.ndarray, path: Path, size: Optional[int] = None, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    if size is not None and (img.width != size or img.height != size):
        img = img.resize((size, size), Image.Resampling.BILINEAR)
    img.save(str(path), format="JPEG", quality=quality)


def save_depth_png16(depth_m: np.ndarray, path: Path, scale: float = 10000.0) -> None:
    """
    Save metric depth (meters) as lossless uint16 PNG with 0.1 mm precision (scale=10000,
    max range 6.5535 m, plenty for LIBERO workspace [0.05 m .. 2.80 m]).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    d = np.nan_to_num(np.asarray(depth_m, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    q = np.clip(np.round(d * scale), 0, 65535).astype(np.uint16)
    Image.fromarray(q).save(str(path), format="PNG", compress_level=6)


def load_depth_png16(path: Path, scale: float = 10000.0) -> np.ndarray:
    arr = np.asarray(Image.open(str(path)), dtype=np.float32)
    return arr / float(scale)


def serialize_camera_meta(snap: CameraSnapshot) -> Dict[str, Any]:
    return {
        "name": snap.name,
        "width": int(snap.width),
        "height": int(snap.height),
        "fovy_deg": round(float(snap.fovy_deg), 6),
        "focal_px": round(float(snap.focal_px), 6),
        "cam_pos": [round(float(x), 6) for x in snap.cam_pos.tolist()],
        "cam_rot": [[round(float(v), 6) for v in row] for row in snap.cam_rot.tolist()],
    }


def unproject_from_meta(meta: Dict[str, Any], u: float, v: float, depth_m: float) -> np.ndarray:
    f = float(meta["focal_px"])
    w = float(meta["width"])
    h = float(meta["height"])
    cx = (u - 0.5 * w) * depth_m / f
    cy = (0.5 * h - v) * depth_m / f
    cz = -depth_m
    cam_pos = np.asarray(meta["cam_pos"], dtype=np.float64)
    cam_rot = np.asarray(meta["cam_rot"], dtype=np.float64)
    return cam_pos + cam_rot @ np.array([cx, cy, cz], dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Canonical Structured Slot Encoding (OnePass Head Labels <-> AR-JSON)
# ---------------------------------------------------------------------------
def slot_to_structured_dict(slot: ActionSlot, grid_hw: int = 14, subcells: int = 8) -> Dict[str, Any]:
    """
    Convert an ActionSlot into exact discrete integer labels for OnePass-Causal heads
    (NO `require_hold` bit anywhere!).
    """
    op_id = OP_TO_ID[slot.op]
    cam_id = CAM_TO_ID[slot.cam] if slot.cam in CAM_TO_ID else -1
    if slot.patch_rc is not None:
        pr, pc = int(slot.patch_rc[0]), int(slot.patch_rc[1])
        patch_idx = pr * grid_hw + pc
    else:
        pr, pc, patch_idx = -1, -1, -1
    if slot.subcell_rc is not None:
        sr, sc = int(slot.subcell_rc[0]), int(slot.subcell_rc[1])
        subcell_idx = sr * subcells + sc
    else:
        sr, sc, subcell_idx = -1, -1, -1

    # Global unified candidate pool index across 2 cameras (agentview: 0..195, wrist: 196..391)
    if cam_id >= 0 and patch_idx >= 0:
        global_patch_idx = cam_id * (grid_hw * grid_hw) + patch_idx
    else:
        global_patch_idx = -1

    return {
        "op": slot.op,
        "op_id": op_id,
        "cam": slot.cam,
        "cam_id": cam_id,
        "patch_rc": [pr, pc] if patch_idx >= 0 else None,
        "patch_idx": patch_idx,
        "global_patch_idx": global_patch_idx,
        "subcell_rc": [sr, sc] if subcell_idx >= 0 else None,
        "subcell_idx": subcell_idx,
        "offset_frame": slot.offset_frame,
        "offset_frame_id": OFFSET_FRAME_TO_ID[slot.offset_frame],
        "dx_bin": int(slot.dx_bin),
        "dy_bin": int(slot.dy_bin),
        "dz_bin": int(slot.dz_bin),
        "orient_bin": int(slot.orient_bin),
        "axis": slot.axis,
        "axis_id": DELTA_AXIS_TO_ID[slot.axis],
        "dist_bin": int(slot.dist_bin),
        "gripper_cmd": slot.gripper_cmd,
        "gripper_cmd_id": GRIPPER_CMD_TO_ID[slot.gripper_cmd],
        "contact_mode": slot.contact_mode,
        "contact_mode_id": CONTACT_MODE_TO_ID[slot.contact_mode],
        "retract_z_bin": int(slot.retract_z_bin),
        "rot_deg_bin": int(slot.rot_deg_bin),
    }


def structured_dict_to_slot(d: Dict[str, Any]) -> ActionSlot:
    return ActionSlot(
        op=str(d["op"]),
        cam=d.get("cam"),
        patch_rc=tuple(d["patch_rc"]) if d.get("patch_rc") is not None else None,
        subcell_rc=tuple(d["subcell_rc"]) if d.get("subcell_rc") is not None else None,
        offset_frame=str(d.get("offset_frame", "cam_horiz")),
        dx_bin=int(d.get("dx_bin", 9)),
        dy_bin=int(d.get("dy_bin", 9)),
        dz_bin=int(d.get("dz_bin", 6)),
        orient_bin=int(d.get("orient_bin", 0)),
        axis=str(d.get("axis", "world_z")),
        dist_bin=int(d.get("dist_bin", 9)),
        gripper_cmd=str(d.get("gripper_cmd", "open")),
        contact_mode=str(d.get("contact_mode", "free")),
        retract_z_bin=int(d.get("retract_z_bin", 1)),
        rot_deg_bin=int(d.get("rot_deg_bin", 5)),
    )


def slot_to_ar_compact_dict(slot: ActionSlot) -> Dict[str, Any]:
    """
    Minimal lossless JSON dict for AR-JSON baseline (strictly active fields per op,
    NO `require_hold`, exact discrete bins matching ActionSlot).
    """
    op = slot.op
    if op == "TERMINATE":
        return {"op": "TERMINATE"}
    if op == "GRIPPER":
        return {"op": "GRIPPER", "cmd": slot.gripper_cmd}
    if op == "RETRACT":
        return {"op": "RETRACT", "z_bin": int(slot.retract_z_bin)}
    if op == "ROTATE_WRIST":
        return {"op": "ROTATE_WRIST", "deg_bin": int(slot.rot_deg_bin)}
    if op == "MOVE_DELTA":
        out: Dict[str, Any] = {"op": "MOVE_DELTA", "axis": slot.axis, "dist_bin": int(slot.dist_bin)}
        if slot.axis in ("cam_u", "cam_v"):
            out["cam"] = slot.cam or "agentview"
        return out
    if op == "LOOK_AT":
        return {
            "op": "LOOK_AT",
            "cam": slot.cam or "agentview",
            "patch": list(slot.patch_rc) if slot.patch_rc is not None else [0, 0],
            "sub": list(slot.subcell_rc) if slot.subcell_rc is not None else [0, 0],
        }
    # MOVE_TO_ANCHOR or GUARDED_PUSH
    return {
        "op": op,
        "cam": slot.cam or "agentview",
        "patch": list(slot.patch_rc) if slot.patch_rc is not None else [0, 0],
        "sub": list(slot.subcell_rc) if slot.subcell_rc is not None else [0, 0],
        "frame": slot.offset_frame,
        "dx": int(slot.dx_bin),
        "dy": int(slot.dy_bin),
        "dz": int(slot.dz_bin),
        "ori": int(slot.orient_bin),
        "mode": slot.contact_mode,
    }


def _clamp_int(val: Any, lo: int, hi: int, default: int) -> int:
    try:
        iv = int(val)
    except Exception:
        iv = default
    return max(lo, min(hi, iv))


def ar_compact_dict_to_slot(d: Dict[str, Any]) -> ActionSlot:
    from onepass_demo.action_schema import (
        CONTACT_MODES,
        DELTA_AXES,
        DELTA_DIST_BINS_M,
        DX_BINS_M,
        DY_BINS_M,
        DZ_BINS_M,
        GRIPPER_CMDS,
        OPERATIONS,
        ORIENTATION_PRESETS,
        RETRACT_Z_BINS_M,
        ROTATE_DEG_BINS,
    )

    op = str(d["op"])
    if op not in OPERATIONS:
        raise ValueError(f"Unknown op: {op}")
    if op == "TERMINATE":
        return ActionSlot(op="TERMINATE")
    if op == "GRIPPER":
        cmd = str(d.get("cmd", "open"))
        if cmd not in GRIPPER_CMDS:
            raise ValueError(f"Invalid gripper cmd: {cmd}")
        return ActionSlot(op="GRIPPER", gripper_cmd=cmd)
    if op == "RETRACT":
        return ActionSlot(op="RETRACT", retract_z_bin=_clamp_int(d.get("z_bin", 1), 0, len(RETRACT_Z_BINS_M) - 1, 1))
    if op == "ROTATE_WRIST":
        return ActionSlot(op="ROTATE_WRIST", rot_deg_bin=_clamp_int(d.get("deg_bin", 5), 0, len(ROTATE_DEG_BINS) - 1, 5))
    if op == "MOVE_DELTA":
        axis = str(d.get("axis", "world_z"))
        if axis not in DELTA_AXES:
            raise ValueError(f"Invalid axis: {axis}")
        cam = d.get("cam")
        if cam is not None and str(cam) not in CAM_NAMES:
            cam = "agentview"
        return ActionSlot(
            op="MOVE_DELTA",
            axis=axis,
            dist_bin=_clamp_int(d.get("dist_bin", 9), 0, len(DELTA_DIST_BINS_M) - 1, 9),
            cam=cam,
        )
    if op == "LOOK_AT":
        cam = str(d.get("cam", "agentview"))
        if cam not in CAM_NAMES:
            cam = "agentview"
        return ActionSlot(
            op="LOOK_AT",
            cam=cam,
            patch_rc=(_clamp_int(d["patch"][0], 0, 13, 7), _clamp_int(d["patch"][1], 0, 13, 7)),
            subcell_rc=(_clamp_int(d["sub"][0], 0, 7, 3), _clamp_int(d["sub"][1], 0, 7, 3)),
        )
    cam = str(d.get("cam", "agentview"))
    if cam not in CAM_NAMES:
        cam = "agentview"
    mode = str(d.get("mode", "free"))
    if mode not in CONTACT_MODES:
        mode = "free"
    frame = str(d.get("frame", "cam_horiz"))
    if frame not in ("cam_horiz", "world"):
        frame = "cam_horiz"
    return ActionSlot(
        op=op,
        cam=cam,
        patch_rc=(_clamp_int(d["patch"][0], 0, 13, 7), _clamp_int(d["patch"][1], 0, 13, 7)),
        subcell_rc=(_clamp_int(d["sub"][0], 0, 7, 3), _clamp_int(d["sub"][1], 0, 7, 3)),
        offset_frame=frame,
        dx_bin=_clamp_int(d.get("dx", 9), 0, len(DX_BINS_M) - 1, 9),
        dy_bin=_clamp_int(d.get("dy", 9), 0, len(DY_BINS_M) - 1, 9),
        dz_bin=_clamp_int(d.get("dz", 6), 0, len(DZ_BINS_M) - 1, 6),
        orient_bin=_clamp_int(d.get("ori", 0), 0, len(ORIENTATION_PRESETS) - 1, 0),
        contact_mode=mode,
    )


def block_to_ar_json(slots: List[ActionSlot]) -> str:
    payload = {
        "len": len(slots),
        "slots": [slot_to_ar_compact_dict(s) for s in slots],
    }
    return json.dumps(payload, separators=(",", ":"))


def ar_json_to_block(text: str) -> List[ActionSlot]:
    payload = json.loads(text)
    return [ar_compact_dict_to_slot(sd) for sd in payload["slots"]]


def format_receipt_text(
    prev_guard_reason: str,
    prev_effective_m: int,
    prev_requested_len: int,
    receipts: List[SlotReceipt],
    proprio: Dict[str, Any],
) -> str:
    """
    Compact non-privileged physical execution receipt string fed to the VLM prompt
    at the next block decision boundary (shared identically by OnePass & AR-JSON).
    """
    eef = [round(float(x), 3) for x in proprio["eef_world"]]
    grip = round(float(proprio["grip_cm"]), 2)
    rpy = [round(float(x), 2) for x in proprio["base_rpy"]]
    if not receipts:
        return f"state: init | eef={eef} rpy={rpy} grip_cm={grip}"
    parts = []
    for r in receipts:
        parts.append(
            f"s{r.slot_idx + 1}:{r.op}({r.guard_reason},err={r.pos_err_cm:.1f}cm,grip={r.end_grip_cm:.2f}cm)"
        )
    return (
        f"prev_block: m={prev_effective_m}/{prev_requested_len} status={prev_guard_reason} "
        f"[{'; '.join(parts)}] | eef={eef} rpy={rpy} grip_cm={grip}"
    )


def serialize_receipts(receipts: List[SlotReceipt]) -> List[Dict[str, Any]]:
    return [asdict(r) for r in receipts]
