"""
OnePass-RUA VLM Architecture, Dual Visual Frontends & <5M Causal Mini-Head.

Model architecture on top of Qwen3.5-4B:
1. Single-Pass VLM Prefill (ZERO VLM autoregressive decoding steps):
   - Asymmetric multi-resolution input: up to 3 history steps x 2 views at 224x224
     (49 merged tokens/view) + current dual views (agentview + wrist) at 448x448
     (196 merged tokens/view, matching PointerGridSpec 14x14 + 8x8 subcell = 112x112).
   - Skips the 248K-vocab `lm_head` completely during OnePass forward passes.
   - Extracts final prompt token hidden state `h_ctx (B, 2560)` and the two current
     448x448 view token grids `V_agent (B, 196, 2560)` and `V_wrist (B, 196, 2560)`.
2. Switchable Visual Pointer Frontends (`pointer_type`):
   - `mv_pointer`: Multi-View Patch Cross-Attention Pointer over concat(V_agent, V_wrist)
     (392 patch tokens -> joint view+patch logits) + selected-patch-conditioned 8x8
     subcell refinement head (64 classes).
   - `heatmap_2d`: BridgeVLA/RVT-2-style lightweight 2D spatial upsampling/deconv head
     producing dense `(B, 2, 112, 112)` spatial logits, factorized identically via exact
     Bayes' rule into marginal `patch_logits (B, 392)` + conditional `subcell_logits (B, 64)`
     so `log p(patch) + log p(subcell | patch) == log p(cell)` to machine precision.
3. Switchable Action-Block Decoders (`decoder_type`):
   - `causal_mini_head`: <5M-parameter 2-layer causal Transformer (`d_model=384`, `nhead=6`,
     `dim_feedforward=1024`) over K=4 slots + `LenHead` (`L in {1, 2, 3, 4}`) + optional
     scalar `ValueHead`. Teacher-forced in one pass during SFT/RL; auto-regressed inside
     the tiny <5M head at inference (ZERO VLM decoding!).
   - `parallel_independent`: 4 independent slot queries with no causal conditioning
     between slots (for mode-mixing ablation).
4. Exact Per-Slot & Per-Field Log-Prob Computation (`evaluate_prefix_logprobs` /
   `compute_prefix_logprobs`):
   - Matches `action_schema.py` 100% (8 operations, NO `require_hold` head!).
   - Exposes exact executed-prefix joint log-prob, full-block log-prob, slot-wise
     geometric-mean log-prob, and per-field log-probs + active masks for PPO/GRPO.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from onepass_demo.action_schema import (
    ActionSlot,
    CONTACT_MODES,
    DELTA_AXES,
    DELTA_DIST_BINS_M,
    DX_BINS_M,
    DY_BINS_M,
    DZ_BINS_M,
    GRIPPER_CMDS,
    OPERATIONS,
    OP_TO_ID,
    ORIENTATION_PRESETS,
    PointerGridSpec,
    RETRACT_Z_BINS_M,
    ROTATE_DEG_BINS,
)


# ---------------------------------------------------------------------------
# 1. Canonical Action Vocabulary & Discrete Field Layout (100% action_schema)
# ---------------------------------------------------------------------------
MAX_BLOCK_LEN: int = 4
CAMERAS: Tuple[str, str] = ("agentview", "robot0_eye_in_hand")
CAM_TO_ID: Dict[str, int] = {
    "agentview": 0,
    "robot0_eye_in_hand": 1,
    "wrist": 1,
}

POINTER_GRID = PointerGridSpec(image_size=448, patch_size=16, spatial_merge=2, subcells=8)
GRID_HW: int = POINTER_GRID.grid_hw            # 14
PATCHES_PER_VIEW: int = GRID_HW * GRID_HW      # 196
NUM_VIEWS: int = len(CAMERAS)                  # 2
NUM_JOINT_PATCHES: int = NUM_VIEWS * PATCHES_PER_VIEW  # 392
SUBCELL_HW: int = POINTER_GRID.subcells        # 8
NUM_SUBCELLS: int = SUBCELL_HW * SUBCELL_HW    # 64
DENSE_HW: int = GRID_HW * SUBCELL_HW           # 112

AXIS_TO_ID: Dict[str, int] = {a: i for i, a in enumerate(DELTA_AXES)}
GRIPPER_TO_ID: Dict[str, int] = {g: i for i, g in enumerate(GRIPPER_CMDS)}
CONTACT_TO_ID: Dict[str, int] = {c: i for i, c in enumerate(CONTACT_MODES)}

# Fixed deterministic field ordering across every slot (13 fields total; NO require_hold!)
FIELD_NAMES: Tuple[str, ...] = (
    "op",            # 0: 8 ops
    "joint_patch",   # 1: 392 = 2 views * 14 * 14 patches
    "subcell",       # 2: 64 = 8 * 8 within-patch subcells
    "dx",            # 3: 19 bins
    "dy",            # 4: 19 bins
    "dz",            # 5: 18 bins
    "orient",        # 6: 15 orientation presets
    "axis",          # 7: 5 axes
    "dist",          # 8: 18 signed delta distances
    "gripper_cmd",   # 9: 2 ("open", "close")
    "contact_mode",  # 10: 2 ("free", "guarded")
    "retract_z",     # 11: 4 vertical retract heights
    "rot_deg",       # 12: 10 wrist yaw delta bins
)
FIELD_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(FIELD_NAMES)}
NUM_FIELDS: int = len(FIELD_NAMES)

FIELD_SIZES: Dict[str, int] = {
    "op": len(OPERATIONS),                    # 8
    "joint_patch": NUM_JOINT_PATCHES,         # 392
    "subcell": NUM_SUBCELLS,                  # 64
    "dx": len(DX_BINS_M),                     # 19
    "dy": len(DY_BINS_M),                     # 19
    "dz": len(DZ_BINS_M),                     # 18
    "orient": len(ORIENTATION_PRESETS),       # 15
    "axis": len(DELTA_AXES),                  # 5
    "dist": len(DELTA_DIST_BINS_M),           # 18
    "gripper_cmd": len(GRIPPER_CMDS),         # 2
    "contact_mode": len(CONTACT_MODES),       # 2
    "retract_z": len(RETRACT_Z_BINS_M),       # 4
    "rot_deg": len(ROTATE_DEG_BINS),          # 10
}

ARG_FIELD_NAMES: Tuple[str, ...] = (
    "dx",
    "dy",
    "dz",
    "orient",
    "axis",
    "dist",
    "gripper_cmd",
    "contact_mode",
    "retract_z",
    "rot_deg",
)
ARG_FIELD_DIMS: Tuple[int, ...] = tuple(FIELD_SIZES[name] for name in ARG_FIELD_NAMES)
ARG_TOTAL_DIM: int = sum(ARG_FIELD_DIMS)  # 112
ARG_FIELD_INDICES: Tuple[int, ...] = tuple(FIELD_TO_IDX[name] for name in ARG_FIELD_NAMES)
_arg_off = 0
_arg_offsets_list: List[int] = []
for _dim in ARG_FIELD_DIMS:
    _arg_offsets_list.append(_arg_off)
    _arg_off += _dim
ARG_FIELD_OFFSETS: Tuple[int, ...] = tuple(_arg_offsets_list)

POINTER_OP_NAMES: Tuple[str, ...] = ("MOVE_TO_ANCHOR", "LOOK_AT", "GUARDED_PUSH")
POINTER_OP_IDS: Tuple[int, ...] = tuple(OP_TO_ID[name] for name in POINTER_OP_NAMES)

# Active fields per operation — matches `system0_executor.py` 100%
OP_ACTIVE_FIELDS: Dict[str, Tuple[str, ...]] = {
    "MOVE_TO_ANCHOR": ("op", "joint_patch", "subcell", "dx", "dy", "dz", "orient", "contact_mode"),
    "MOVE_DELTA": ("op", "axis", "dist", "contact_mode"),
    "GRIPPER": ("op", "gripper_cmd"),
    "LOOK_AT": ("op", "joint_patch", "subcell"),
    "GUARDED_PUSH": ("op", "joint_patch", "subcell", "dx", "dy", "dz", "orient"),
    "ROTATE_WRIST": ("op", "rot_deg"),
    "RETRACT": ("op", "retract_z"),
    "TERMINATE": ("op",),
}


def _build_op_active_field_mask() -> torch.Tensor:
    mask = torch.zeros((len(OPERATIONS), NUM_FIELDS), dtype=torch.bool)
    for op_name, fields in OP_ACTIVE_FIELDS.items():
        op_id = OP_TO_ID[op_name]
        for fname in fields:
            mask[op_id, FIELD_TO_IDX[fname]] = True
    return mask


OP_ACTIVE_FIELD_MASK: torch.Tensor = _build_op_active_field_mask()

DEFAULT_QWEN35_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


# ---------------------------------------------------------------------------
# 2. Encoding / Decoding Helpers (ActionSlot <-> Discrete Tensors & Compact JSON)
# ---------------------------------------------------------------------------
def encode_pointer_indices(
    cam: Optional[str],
    patch_rc: Optional[Tuple[int, int]],
    subcell_rc: Optional[Tuple[int, int]],
) -> Tuple[int, int]:
    """Encode (cam, (patch_r, patch_c), (sub_r, sub_c)) -> (joint_patch in 0..391, subcell in 0..63)."""
    cam_id = CAM_TO_ID.get(cam or "agentview", 0)
    pr, pc = patch_rc if patch_rc is not None else (0, 0)
    sr, sc = subcell_rc if subcell_rc is not None else (0, 0)
    pr = max(0, min(GRID_HW - 1, int(pr)))
    pc = max(0, min(GRID_HW - 1, int(pc)))
    sr = max(0, min(SUBCELL_HW - 1, int(sr)))
    sc = max(0, min(SUBCELL_HW - 1, int(sc)))
    joint_patch = cam_id * PATCHES_PER_VIEW + pr * GRID_HW + pc
    subcell = sr * SUBCELL_HW + sc
    return joint_patch, subcell


def decode_pointer_indices(joint_patch: int, subcell: int) -> Tuple[str, Tuple[int, int], Tuple[int, int]]:
    """Decode (joint_patch in 0..391, subcell in 0..63) -> (cam_name, (patch_r, patch_c), (sub_r, sub_c))."""
    jp = max(0, min(NUM_JOINT_PATCHES - 1, int(joint_patch)))
    sc_flat = max(0, min(NUM_SUBCELLS - 1, int(subcell)))
    cam_id = jp // PATCHES_PER_VIEW
    patch_in_view = jp % PATCHES_PER_VIEW
    pr = patch_in_view // GRID_HW
    pc = patch_in_view % GRID_HW
    sr = sc_flat // SUBCELL_HW
    sc = sc_flat % SUBCELL_HW
    return CAMERAS[cam_id], (pr, pc), (sr, sc)


def encode_slot_to_ids(slot: ActionSlot) -> List[int]:
    """Convert a single ActionSlot into a length-13 list of canonical discrete field IDs."""
    op_id = OP_TO_ID[slot.op]
    jp, sc = encode_pointer_indices(slot.cam, slot.patch_rc, slot.subcell_rc)
    return [
        op_id,
        jp,
        sc,
        int(slot.dx_bin),
        int(slot.dy_bin),
        int(slot.dz_bin),
        int(slot.orient_bin),
        AXIS_TO_ID.get(slot.axis, 2),
        int(slot.dist_bin),
        GRIPPER_TO_ID.get(slot.gripper_cmd, 0),
        CONTACT_TO_ID.get(slot.contact_mode, 0),
        int(slot.retract_z_bin),
        int(slot.rot_deg_bin),
    ]


def decode_ids_to_slot(field_ids: Sequence[int], offset_frame: str = "cam_horiz") -> ActionSlot:
    """Convert a length-13 sequence of discrete field IDs into an ActionSlot."""
    op_id = int(field_ids[0])
    op_name = OPERATIONS[op_id]
    cam_name: Optional[str] = None
    patch_rc: Optional[Tuple[int, int]] = None
    subcell_rc: Optional[Tuple[int, int]] = None
    if op_id in POINTER_OP_IDS:
        cam_name, patch_rc, subcell_rc = decode_pointer_indices(int(field_ids[1]), int(field_ids[2]))
    elif op_name == "MOVE_DELTA":
        cam_name = "agentview"

    return ActionSlot(
        op=op_name,
        cam=cam_name,
        patch_rc=patch_rc,
        subcell_rc=subcell_rc,
        offset_frame=offset_frame,
        dx_bin=int(field_ids[3]),
        dy_bin=int(field_ids[4]),
        dz_bin=int(field_ids[5]),
        orient_bin=int(field_ids[6]),
        axis=DELTA_AXES[int(field_ids[7])],
        dist_bin=int(field_ids[8]),
        gripper_cmd=GRIPPER_CMDS[int(field_ids[9])],
        contact_mode=CONTACT_MODES[int(field_ids[10])],
        retract_z_bin=int(field_ids[11]),
        rot_deg_bin=int(field_ids[12]),
    )


def collate_action_blocks(
    blocks: Sequence[Sequence[ActionSlot]],
    max_block_len: int = MAX_BLOCK_LEN,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Batch a list of ActionSlot blocks into {'block_len': (B,), 'fields': (B, K, 13)}."""
    bsz = len(blocks)
    block_len = torch.empty((bsz,), dtype=torch.long)
    fields = torch.zeros((bsz, max_block_len, NUM_FIELDS), dtype=torch.long)
    for b, slots in enumerate(blocks):
        L = max(1, min(max_block_len, len(slots)))
        block_len[b] = L
        for i in range(L):
            fields[b, i] = torch.tensor(encode_slot_to_ids(slots[i]), dtype=torch.long)
    if device is not None:
        block_len = block_len.to(device)
        fields = fields.to(device)
    return {"block_len": block_len, "fields": fields}


def decode_action_block(
    block_len: int,
    field_ids: torch.Tensor,
    offset_frame: str = "cam_horiz",
) -> List[ActionSlot]:
    """Decode one sample's (L, fields[K, 13]) into a List[ActionSlot] of length L."""
    L = max(1, min(int(block_len), int(field_ids.shape[0])))
    arr = field_ids[:L].detach().cpu().tolist()
    return [decode_ids_to_slot(row, offset_frame=offset_frame) for row in arr]


def serialize_block_to_compact_json(slots: Sequence[ActionSlot], ultra_compact: bool = False) -> str:
    """
    Exact compact JSON serialization of an action block for the AR-JSON baseline.
    - ultra_compact=False: readable compact JSON with short keys (standard AR-JSON).
    - ultra_compact=True: minimal positional array JSON (lower-bound AR token count).
    """
    if ultra_compact:
        rows = []
        for s in slots:
            op_id = OP_TO_ID[s.op]
            if s.op == "MOVE_TO_ANCHOR":
                cam_id = CAM_TO_ID.get(s.cam or "agentview", 0)
                pr, pc = s.patch_rc or (0, 0)
                sr, sc = s.subcell_rc or (0, 0)
                rows.append([op_id, cam_id, pr, pc, sr, sc, s.dx_bin, s.dy_bin, s.dz_bin, s.orient_bin, CONTACT_TO_ID[s.contact_mode]])
            elif s.op == "GUARDED_PUSH":
                cam_id = CAM_TO_ID.get(s.cam or "agentview", 0)
                pr, pc = s.patch_rc or (0, 0)
                sr, sc = s.subcell_rc or (0, 0)
                rows.append([op_id, cam_id, pr, pc, sr, sc, s.dx_bin, s.dy_bin, s.dz_bin, s.orient_bin])
            elif s.op == "LOOK_AT":
                cam_id = CAM_TO_ID.get(s.cam or "agentview", 0)
                pr, pc = s.patch_rc or (0, 0)
                sr, sc = s.subcell_rc or (0, 0)
                rows.append([op_id, cam_id, pr, pc, sr, sc])
            elif s.op == "MOVE_DELTA":
                rows.append([op_id, AXIS_TO_ID[s.axis], s.dist_bin, CONTACT_TO_ID[s.contact_mode]])
            elif s.op == "GRIPPER":
                rows.append([op_id, GRIPPER_TO_ID[s.gripper_cmd]])
            elif s.op == "RETRACT":
                rows.append([op_id, s.retract_z_bin])
            elif s.op == "ROTATE_WRIST":
                rows.append([op_id, s.rot_deg_bin])
            else:
                rows.append([op_id])
        return json.dumps(rows, separators=(",", ":"))

    items = []
    for s in slots:
        d: Dict[str, Any] = {"op": s.op}
        if s.op in ("MOVE_TO_ANCHOR", "GUARDED_PUSH", "LOOK_AT"):
            d["cam"] = 0 if (s.cam or "agentview") == "agentview" else 1
            d["p"] = list(s.patch_rc or (0, 0))
            d["u"] = list(s.subcell_rc or (0, 0))
        if s.op in ("MOVE_TO_ANCHOR", "GUARDED_PUSH"):
            d["d"] = [s.dx_bin, s.dy_bin, s.dz_bin]
            d["o"] = s.orient_bin
        if s.op == "MOVE_TO_ANCHOR":
            d["cm"] = CONTACT_TO_ID[s.contact_mode]
        elif s.op == "MOVE_DELTA":
            d["ax"] = AXIS_TO_ID[s.axis]
            d["ds"] = s.dist_bin
            d["cm"] = CONTACT_TO_ID[s.contact_mode]
        elif s.op == "GRIPPER":
            d["g"] = s.gripper_cmd
        elif s.op == "RETRACT":
            d["z"] = s.retract_z_bin
        elif s.op == "ROTATE_WRIST":
            d["r"] = s.rot_deg_bin
        items.append(d)
    return json.dumps({"L": len(items), "s": items}, separators=(",", ":"))


# ---------------------------------------------------------------------------
# 3. Qwen3.5-4B Processor Configuration & Asymmetric Multi-Res Prompt Builder
# ---------------------------------------------------------------------------
def configure_qwen35_processor(processor: Any) -> Any:
    """
    Configure Qwen3VLProcessor so 224x224 history views remain 224x224 (49 merged tokens)
    and 448x448 current views remain 448x448 (196 merged tokens).
    Default Qwen3.5-4B `shortest_edge=65536` (256^2) would otherwise upscale 224->256 (64 tok).
    """
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        processor.image_processor.size = {
            "shortest_edge": 224 * 224,
            "longest_edge": 16777216,
        }
    return processor


def build_onepass_prompt_inputs(
    processor: Any,
    instruction: str,
    current_agent_img: Any,
    current_wrist_img: Any,
    history_pairs: Optional[Sequence[Tuple[Any, Any, str]]] = None,
    proprio_text: str = "",
    system_prompt: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """
    Build a single Qwen3.5-4B multimodal prompt batch (B=1) with:
      - Up to 3 history steps x (224x224 agentview, 224x224 wrist, compact physical receipt)
      - Current 448x448 agentview + 448x448 wrist (ALWAYS the last 2 image spans!)
      - Instruction + proprioception, with `enable_thinking=False`.
    """
    configure_qwen35_processor(processor)
    sys_text = system_prompt or (
        "You are OnePass-RUA, a robotic manipulation controller. "
        "Inspect the history and current dual-view observations (agentview, wrist) "
        "and predict the next causal action block."
    )
    content: List[Dict[str, Any]] = [{"type": "text", "text": f"Task: {instruction}\n"}]
    images: List[Any] = []

    if history_pairs:
        content.append({"type": "text", "text": "Recent history:\n"})
        for idx, (h_ag, h_wr, receipt_str) in enumerate(history_pairs):
            content.append({"type": "text", "text": f"Step -{len(history_pairs) - idx} [agentview, wrist]:"})
            content.append({"type": "image", "image": h_ag})
            content.append({"type": "image", "image": h_wr})
            images.extend([h_ag, h_wr])
            if receipt_str:
                content.append({"type": "text", "text": f" Receipt: {receipt_str}\n"})

    content.append({"type": "text", "text": "Current observation [agentview 448px, wrist 448px]:"})
    content.append({"type": "image", "image": current_agent_img})
    content.append({"type": "image", "image": current_wrist_img})
    images.extend([current_agent_img, current_wrist_img])

    tail = f"\nProprioception: {proprio_text}\nPredict action block." if proprio_text else "\nPredict action block."
    content.append({"type": "text", "text": tail})

    messages = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": content},
    ]
    try:
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)
    out = {k: v.to(device) if (device is not None and isinstance(v, torch.Tensor)) else v for k, v in inputs.items()}
    return out


# ---------------------------------------------------------------------------
# 4. Configuration Dataclass
# ---------------------------------------------------------------------------
@dataclass
class OnePassConfig:
    vlm_hidden_size: int = 2560
    d_model: int = 384
    nhead: int = 6
    dim_feedforward: int = 1024
    num_decoder_layers: int = 2
    dropout: float = 0.0
    max_block_len: int = MAX_BLOCK_LEN
    pointer_type: str = "mv_pointer"           # "mv_pointer" | "heatmap_2d" | "coord_cls"
    decoder_type: str = "causal_mini_head"     # "causal_mini_head" | "parallel_independent"
    d_ptr: int = 256
    heatmap_channels: Tuple[int, int, int, int] = (160, 96, 64, 32)
    use_value_head: bool = True
    head_dtype: str = "float32"                # "float32" (exact PPO log-probs) | "bfloat16"
    image_token_id: int = 248056
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    grid_hw: int = GRID_HW
    subcells: int = SUBCELL_HW

    def __post_init__(self) -> None:
        if self.pointer_type not in ("mv_pointer", "heatmap_2d", "coord_cls"):
            raise ValueError(f"Unsupported pointer_type: {self.pointer_type}")
        if self.decoder_type not in ("causal_mini_head", "parallel_independent"):
            raise ValueError(f"Unsupported decoder_type: {self.decoder_type}")
        if self.head_dtype not in ("float32", "bfloat16"):
            raise ValueError(f"Unsupported head_dtype: {self.head_dtype}")


# ---------------------------------------------------------------------------
# 5. Dual Visual Pointer Frontends (MV-Pointer vs BridgeVLA/RVT-2 2D Heatmap)
# ---------------------------------------------------------------------------
class MultiViewPointerFrontend(nn.Module):
    """
    Multi-View Patch Cross-Attention Pointer (`mv_pointer`):
      1. Projects V_agent (B, 196, D_vlm) and V_wrist (B, 196, D_vlm) once per prefill
         into `d_ptr` with learned view + 2D spatial embeddings and a lightweight
         depthwise-separable 3x3 spatial mixer.
      2. Given slot query `q_slot (B, S, d_model)`, performs multi-head cross-attention
         refinement over concat(V_agent, V_wrist) (392 tokens) and scaled dot-product
         pointer scoring -> `patch_logits (B, S, 392)`.
      3. Conditions on the selected patch hidden feature `v_sel` to predict `8x8`
         within-patch subcell logits `(B, S, 64)`.
    """

    def __init__(self, cfg: OnePassConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.grid_hw = cfg.grid_hw
        self.patches_per_view = cfg.grid_hw * cfg.grid_hw
        self.num_patches = NUM_VIEWS * self.patches_per_view
        self.num_subcells = cfg.subcells * cfg.subcells
        self.d_ptr = cfg.d_ptr

        self.vis_norm = nn.LayerNorm(cfg.vlm_hidden_size)
        self.vis_proj = nn.Linear(cfg.vlm_hidden_size, cfg.d_ptr)
        self.view_emb = nn.Parameter(torch.randn(NUM_VIEWS, 1, cfg.d_ptr) * 0.02)
        self.row_emb = nn.Parameter(torch.randn(cfg.grid_hw, cfg.d_ptr) * 0.02)
        self.col_emb = nn.Parameter(torch.randn(cfg.grid_hw, cfg.d_ptr) * 0.02)

        # Lightweight depthwise-separable 3x3 local mixer on each 14x14 grid
        self.local_dw = nn.Conv2d(cfg.d_ptr, cfg.d_ptr, kernel_size=3, padding=1, groups=cfg.d_ptr)
        self.local_pw = nn.Conv2d(cfg.d_ptr, cfg.d_ptr, kernel_size=1)
        self.local_norm = nn.LayerNorm(cfg.d_ptr)

        # Cross-attention query refinement + pointer key projection
        self.q_in = nn.Linear(cfg.d_model, cfg.d_ptr)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=cfg.d_ptr,
            num_heads=4,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.q_norm = nn.LayerNorm(cfg.d_ptr)
        self.ptr_q = nn.Linear(cfg.d_ptr, cfg.d_ptr)
        self.ptr_k = nn.Linear(cfg.d_ptr, cfg.d_ptr)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(cfg.d_ptr))))

        # Within-patch 8x8 subcell head conditioned on (slot_query, selected_patch_feat)
        self.subcell_mlp = nn.Sequential(
            nn.Linear(cfg.d_model + cfg.d_ptr, cfg.d_ptr),
            nn.SiLU(),
            nn.Linear(cfg.d_ptr, self.num_subcells),
        )

    def encode_views(self, v_agent: torch.Tensor, v_wrist: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Precompute projected multi-view patch bank ONCE per VLM prefill."""
        bsz = v_agent.shape[0]
        g = self.grid_hw
        views = torch.stack([v_agent, v_wrist], dim=1)  # (B, 2, 196, D_vlm)
        x = self.vis_proj(self.vis_norm(views))         # (B, 2, 196, d_ptr)

        pos_2d = (self.row_emb[:, None, :] + self.col_emb[None, :, :]).reshape(1, 1, g * g, self.d_ptr)
        x = x + pos_2d + self.view_emb.unsqueeze(0)

        # Local 3x3 depthwise-separable refinement per view
        x_2d = x.reshape(bsz * NUM_VIEWS, g, g, self.d_ptr).permute(0, 3, 1, 2).contiguous()
        x_loc = self.local_pw(F.silu(self.local_dw(x_2d)))
        x_loc = x_loc.permute(0, 2, 3, 1).reshape(bsz, NUM_VIEWS, g * g, self.d_ptr)
        feats = self.local_norm(x + x_loc).reshape(bsz, self.num_patches, self.d_ptr)  # (B, 392, d_ptr)
        keys = self.ptr_k(feats)
        return {"feats": feats, "keys": keys}

    def score_patches(
        self,
        q_slot: torch.Tensor,
        vis_cache: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute joint view+patch logits `(B, S, 392)` for slot queries `q_slot (B, S, d_model)`.
        """
        feats = vis_cache["feats"]  # (B, 392, d_ptr)
        keys = vis_cache["keys"]    # (B, 392, d_ptr)
        q0 = self.q_in(q_slot)      # (B, S, d_ptr)
        attn_out, _ = self.cross_attn(q0, feats, feats, need_weights=False)
        q_ref = self.q_norm(q0 + attn_out)
        q_ptr = self.ptr_q(q_ref)   # (B, S, d_ptr)
        scale = self.logit_scale.exp().clamp(min=1e-3, max=10.0)
        patch_logits = torch.einsum("bsd,bnd->bsn", q_ptr, keys) * scale  # (B, S, 392)
        return patch_logits, {"feats": feats}

    def score_subcells_and_gather(
        self,
        q_slot: torch.Tensor,
        selected_patch: torch.Tensor,
        vis_cache: Dict[str, torch.Tensor],
        step_aux: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Given `selected_patch (B, S)` in `0..391`, gather visual feature `v_sel (B, S, d_ptr)`
        and predict within-patch `8x8` subcell logits `(B, S, 64)`.
        """
        feats = step_aux["feats"]  # (B, 392, d_ptr)
        idx = selected_patch.clamp(0, self.num_patches - 1).unsqueeze(-1).expand(-1, -1, self.d_ptr)
        v_sel = torch.gather(feats, dim=1, index=idx)  # (B, S, d_ptr)
        subcell_logits = self.subcell_mlp(torch.cat([q_slot, v_sel], dim=-1))  # (B, S, 64)
        return subcell_logits, v_sel

    def sample_or_argmax_spatial(
        self,
        q_slot: torch.Tensor,
        vis_cache: Dict[str, torch.Tensor],
        deterministic: bool = True,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Inference helper for a single slot `(B, 1, d_model)`:
        Returns `(joint_patch (B,), subcell (B,), patch_logp (B,), subcell_logp (B,), v_sel (B, d_ptr))`.
        """
        patch_logits, aux = self.score_patches(q_slot, vis_cache)  # (B, 1, 392)
        inv_temp = 1.0 if deterministic else (1.0 / max(temperature, 1e-5))
        p_logits = patch_logits[:, 0, :] * inv_temp
        p_log_probs = F.log_softmax(p_logits, dim=-1)
        if deterministic:
            jp = p_logits.argmax(dim=-1)
        else:
            p_dist = torch.distributions.Categorical(logits=p_logits)
            jp = p_dist.sample()
        patch_logp = p_log_probs.gather(-1, jp.unsqueeze(-1)).squeeze(-1)

        sub_logits, v_sel = self.score_subcells_and_gather(q_slot, jp.unsqueeze(1), vis_cache, aux)
        s_logits = sub_logits[:, 0, :] * inv_temp
        s_log_probs = F.log_softmax(s_logits, dim=-1)
        if deterministic:
            sc = s_logits.argmax(dim=-1)
        else:
            s_dist = torch.distributions.Categorical(logits=s_logits)
            sc = s_dist.sample()
        subcell_logp = s_log_probs.gather(-1, sc.unsqueeze(-1)).squeeze(-1)
        return jp, sc, patch_logp, subcell_logp, v_sel[:, 0, :]


class SpatialHeatmap2DFrontend(nn.Module):
    """
    BridgeVLA / RVT-2-style Lightweight 2D Spatial Heatmap Head (`heatmap_2d`):
      1. Projects V_agent (B, 196, D_vlm) and V_wrist (B, 196, D_vlm) once per prefill
         to `(B, 2, C0, 14, 14)` with learned view + 2D spatial embeddings.
      2. Conditions on slot query `q_slot (B, S, d_model)` via FiLM at 14x14 and 28x28,
         upsampling through a lightweight 3-stage pyramid `14 -> 28 -> 56 -> 112` and
         scoring dense `(B, S, 2, 112, 112)` spatial logits via bilinear slot dot-product.
      3. Factorizes `(B, S, 2, 112, 112)` into `(B, S, 392, 64)` via exact Bayes' rule:
           - `patch_logits = logsumexp(H_grouped, dim=-1)` -> `(B, S, 392)`
           - `subcell_logits(patch) = H_grouped[:, :, patch, :]` -> `(B, S, 64)`
         so `log p(patch) + log p(subcell | patch) == log p(cell)` to machine precision!
    """

    def __init__(self, cfg: OnePassConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.grid_hw = cfg.grid_hw
        self.subcells = cfg.subcells
        self.dense_hw = cfg.grid_hw * cfg.subcells  # 112
        self.patches_per_view = cfg.grid_hw * cfg.grid_hw  # 196
        self.num_patches = NUM_VIEWS * self.patches_per_view  # 392
        self.d_ptr = cfg.d_ptr

        c0, c1, c2, c3 = cfg.heatmap_channels  # default (160, 96, 64, 32)
        self.c0 = c0
        self.c3 = c3

        self.vis_norm = nn.LayerNorm(cfg.vlm_hidden_size)
        self.vis_proj = nn.Linear(cfg.vlm_hidden_size, c0)
        self.view_emb = nn.Parameter(torch.randn(NUM_VIEWS, c0, 1, 1) * 0.02)
        self.pos_2d = nn.Parameter(torch.randn(1, c0, cfg.grid_hw, cfg.grid_hw) * 0.02)

        # Slot-conditioned FiLM modulation at 14x14 and 28x28
        self.film_14 = nn.Linear(cfg.d_model, 2 * c0)
        self.film_28 = nn.Linear(cfg.d_model, 2 * c1)

        # Lightweight 3-stage 2D upsampling pyramid: 14 -> 28 -> 56 -> 112 (zero checkerboard!)
        self.up1 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=3, padding=1),
            nn.GroupNorm(8, c1),
            nn.SiLU(),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.GroupNorm(8, c2),
            nn.SiLU(),
        )
        self.up3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.GroupNorm(8, c3),
            nn.SiLU(),
        )

        # Slot query bilinear spatial readout + residual 1x1 conv + view bias
        self.q_readout = nn.Linear(cfg.d_model, c3)
        self.res_conv = nn.Conv2d(c3, 1, kernel_size=1)
        self.view_logit_bias = nn.Parameter(torch.zeros(NUM_VIEWS, 1, 1))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(c3))))

        # Project selected 14x14 patch feature to `d_ptr` for downstream argument heads
        self.sel_proj = nn.Linear(c0, cfg.d_ptr)

    def encode_views(self, v_agent: torch.Tensor, v_wrist: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Precompute 14x14 projected feature maps ONCE per VLM prefill."""
        bsz = v_agent.shape[0]
        g = self.grid_hw
        views = torch.stack([v_agent, v_wrist], dim=1)  # (B, 2, 196, D_vlm)
        x = self.vis_proj(self.vis_norm(views))         # (B, 2, 196, c0)
        x_2d = x.reshape(bsz, NUM_VIEWS, g, g, self.c0).permute(0, 1, 4, 2, 3).contiguous()
        x_2d = x_2d + self.pos_2d.unsqueeze(0) + self.view_emb.unsqueeze(0)  # (B, 2, c0, 14, 14)
        # Flattened 14x14 features for downstream v_sel gathering
        flat_feats = self.sel_proj(
            x_2d.permute(0, 1, 3, 4, 2).reshape(bsz, self.num_patches, self.c0)
        )  # (B, 392, d_ptr)
        return {"feat_14": x_2d, "feats": flat_feats}

    def compute_dense_heatmap(
        self,
        q_slot: torch.Tensor,
        vis_cache: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Produce dense 2D spatial heatmap logits of shape `(B, S, 2, 112, 112)`.
        """
        feat_14 = vis_cache["feat_14"]  # (B, 2, c0, 14, 14)
        bsz, s_len, _ = q_slot.shape
        g = self.grid_hw

        # Broadcast 14x14 features across S slots -> (B*S*2, c0, 14, 14)
        x = feat_14.unsqueeze(1).expand(bsz, s_len, NUM_VIEWS, self.c0, g, g)
        x = x.reshape(bsz * s_len * NUM_VIEWS, self.c0, g, g)

        # FiLM conditioning at 14x14
        g14, b14 = self.film_14(q_slot).chunk(2, dim=-1)  # (B, S, c0)
        g14 = g14.unsqueeze(2).expand(bsz, s_len, NUM_VIEWS, self.c0).reshape(-1, self.c0, 1, 1)
        b14 = b14.unsqueeze(2).expand(bsz, s_len, NUM_VIEWS, self.c0).reshape(-1, self.c0, 1, 1)
        x = x * (1.0 + g14) + b14

        # 14 -> 28
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.up1(x)  # (B*S*2, c1, 28, 28)

        # FiLM conditioning at 28x28
        c1 = x.shape[1]
        g28, b28 = self.film_28(q_slot).chunk(2, dim=-1)
        g28 = g28.unsqueeze(2).expand(bsz, s_len, NUM_VIEWS, c1).reshape(-1, c1, 1, 1)
        b28 = b28.unsqueeze(2).expand(bsz, s_len, NUM_VIEWS, c1).reshape(-1, c1, 1, 1)
        x = x * (1.0 + g28) + b28

        # 28 -> 56 -> 112
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.up2(x)
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.up3(x)  # (B*S*2, c3, 112, 112)

        # Bilinear dot-product with slot readout + residual 1x1 conv
        q_w = self.q_readout(q_slot).unsqueeze(2).expand(bsz, s_len, NUM_VIEWS, self.c3)
        q_w = q_w.reshape(-1, self.c3, 1, 1)
        scale = self.logit_scale.exp().clamp(min=1e-3, max=10.0)
        logits = (x * q_w).sum(dim=1, keepdim=True) * scale + self.res_conv(x)  # (B*S*2, 1, 112, 112)
        logits = logits.reshape(bsz, s_len, NUM_VIEWS, self.dense_hw, self.dense_hw)
        logits = logits + self.view_logit_bias.unsqueeze(0).unsqueeze(0)
        return logits

    def _group_heatmap(self, heatmap: torch.Tensor) -> torch.Tensor:
        """Reshape `(B, S, 2, 112, 112)` -> `(B, S, 392, 64)` matching exact PointerGridSpec ordering."""
        bsz, s_len = heatmap.shape[:2]
        g = self.grid_hw
        sc = self.subcells
        # (B, S, 2, 14, 8, 14, 8) -> (B, S, 2, 14, 14, 8, 8) -> (B, S, 392, 64)
        return (
            heatmap.reshape(bsz, s_len, NUM_VIEWS, g, sc, g, sc)
            .permute(0, 1, 2, 3, 5, 4, 6)
            .reshape(bsz, s_len, self.num_patches, sc * sc)
        )

    def score_patches(
        self,
        q_slot: torch.Tensor,
        vis_cache: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute exact marginal patch logits `(B, S, 392)` from dense `(B, S, 2, 112, 112)` heatmap.
        """
        heatmap = self.compute_dense_heatmap(q_slot, vis_cache)
        grouped = self._group_heatmap(heatmap)  # (B, S, 392, 64)
        patch_logits = torch.logsumexp(grouped, dim=-1)  # exact marginal log-unnormalized prob
        return patch_logits, {"heatmap": heatmap, "grouped": grouped, "feats": vis_cache["feats"]}

    def score_subcells_and_gather(
        self,
        q_slot: torch.Tensor,
        selected_patch: torch.Tensor,
        vis_cache: Dict[str, torch.Tensor],
        step_aux: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract exact conditional subcell logits `(B, S, 64)` at `selected_patch` and gather `v_sel`.
        """
        grouped = step_aux["grouped"]  # (B, S, 392, 64)
        feats = step_aux["feats"]      # (B, 392, d_ptr)
        n_sub = grouped.shape[-1]
        p_idx = selected_patch.clamp(0, self.num_patches - 1)
        subcell_logits = torch.gather(
            grouped,
            dim=2,
            index=p_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, n_sub),
        ).squeeze(2)  # (B, S, 64)
        v_sel = torch.gather(
            feats,
            dim=1,
            index=p_idx.unsqueeze(-1).expand(-1, -1, self.d_ptr),
        )  # (B, S, d_ptr)
        return subcell_logits, v_sel

    def sample_or_argmax_spatial(
        self,
        q_slot: torch.Tensor,
        vis_cache: Dict[str, torch.Tensor],
        deterministic: bool = True,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Inference helper for a single slot `(B, 1, d_model)` using exact joint 2D heatmap decoding.
        Returns `(joint_patch (B,), subcell (B,), patch_logp (B,), subcell_logp (B,), v_sel (B, d_ptr))`.
        Note: `patch_logp + subcell_logp == joint_cell_logp` identically!
        """
        patch_logits, aux = self.score_patches(q_slot, vis_cache)  # (B, 1, 392)
        grouped = aux["grouped"][:, 0, :, :]                       # (B, 392, 64)
        bsz, n_p, n_s = grouped.shape
        inv_temp = 1.0 if deterministic else (1.0 / max(temperature, 1e-5))
        grouped_t = grouped * inv_temp

        if deterministic:
            # True BridgeVLA/RVT-2 dense 2D heatmap argmax across all 2*112*112 cells
            flat_idx = grouped_t.reshape(bsz, n_p * n_s).argmax(dim=-1)
            jp = flat_idx // n_s
            sc = flat_idx % n_s
        else:
            flat_logits = grouped_t.reshape(bsz, n_p * n_s)
            flat_idx = torch.distributions.Categorical(logits=flat_logits).sample()
            jp = flat_idx // n_s
            sc = flat_idx % n_s

        # Exact Bayes factorization on the SAME temperature-scaled dense heatmap `grouped_t`
        # so patch_logp + subcell_logp == log softmax(grouped_t.flatten())[flat_idx] identically!
        p_logits_t = torch.logsumexp(grouped_t, dim=-1)  # (B, 392)
        p_log_probs = F.log_softmax(p_logits_t, dim=-1)
        patch_logp = p_log_probs.gather(-1, jp.unsqueeze(-1)).squeeze(-1)

        _, v_sel = self.score_subcells_and_gather(q_slot, jp.unsqueeze(1), vis_cache, aux)
        sub_logits_t = torch.gather(
            grouped_t,
            dim=1,
            index=jp.clamp(0, n_p - 1).unsqueeze(-1).unsqueeze(-1).expand(-1, 1, n_s),
        ).squeeze(1)  # (B, 64)
        s_log_probs = F.log_softmax(sub_logits_t, dim=-1)
        subcell_logp = s_log_probs.gather(-1, sc.unsqueeze(-1)).squeeze(-1)
        return jp, sc, patch_logp, subcell_logp, v_sel[:, 0, :]


class CoordClassifierFrontend(nn.Module):
    """
    Single-factor Representation Disentanglement Control (`coord_cls`):
      - Identical 0-token single-prefill VLM backbone + identical ActionBlockMiniHead
        + identical 13-field discrete schema + identical fg_p25 depth unprojection + identical System-0!
      - Replaces the 2D visual-token pointer/heatmap with a pure context-only coordinate classifier
        from `q_slot (B, S, d_model)` -> `patch_logits (B, S, 392)` and `subcell_logits (B, S, 64)`
        (ZERO cross-attention or 2D spatial dot-product over visual patch tokens!).
      - Cleanly separates: (1) 0-token structured causal mini-head vs AR-JSON decoding, from
        (2) visual-token-grounded spatial addressing (`mv_pointer` / `heatmap_2d`) vs direct
        coordinate-index classification (`coord_cls`).
    """

    def __init__(self, cfg: OnePassConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.grid_hw = cfg.grid_hw
        self.subcells = cfg.subcells
        self.patches_per_view = cfg.grid_hw * cfg.grid_hw
        self.num_patches = NUM_VIEWS * self.patches_per_view  # 392
        self.num_subcells = cfg.subcells * cfg.subcells       # 64
        self.d_ptr = cfg.d_ptr

        # Context-only coordinate classification MLPs (no spatial grounding over V_agent/V_wrist)
        self.patch_head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, self.num_patches),
        )
        self.patch_emb = nn.Embedding(self.num_patches, cfg.d_ptr)
        self.subcell_head = nn.Sequential(
            nn.Linear(cfg.d_model + cfg.d_ptr, cfg.d_ptr),
            nn.SiLU(),
            nn.Linear(cfg.d_ptr, self.num_subcells),
        )

    def encode_views(self, v_agent: torch.Tensor, v_wrist: torch.Tensor) -> Dict[str, torch.Tensor]:
        bsz = v_agent.shape[0]
        # Zero visual-feature cache: keeps exact tensor interface (`feats (B, 392, d_ptr)`) with zero spatial grounding
        feats = self.patch_emb.weight.unsqueeze(0).expand(bsz, -1, -1).contiguous()
        return {"feats": feats}

    def score_patches(
        self,
        q_slot: torch.Tensor,
        vis_cache: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        patch_logits = self.patch_head(q_slot)  # (B, S, 392)
        return patch_logits, {"feats": vis_cache["feats"]}

    def score_subcells_and_gather(
        self,
        q_slot: torch.Tensor,
        selected_patch: torch.Tensor,
        vis_cache: Dict[str, torch.Tensor],
        step_aux: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        p_idx = selected_patch.clamp(0, self.num_patches - 1)
        v_sel = self.patch_emb(p_idx)  # (B, S, d_ptr) — learned coordinate-index embedding only
        subcell_logits = self.subcell_head(torch.cat([q_slot, v_sel], dim=-1))  # (B, S, 64)
        return subcell_logits, v_sel

    def sample_or_argmax_spatial(
        self,
        q_slot: torch.Tensor,
        vis_cache: Dict[str, torch.Tensor],
        deterministic: bool = True,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        patch_logits, aux = self.score_patches(q_slot, vis_cache)  # (B, 1, 392)
        inv_temp = 1.0 if deterministic else (1.0 / max(temperature, 1e-5))
        p_logits = patch_logits[:, 0, :] * inv_temp
        p_log_probs = F.log_softmax(p_logits, dim=-1)
        if deterministic:
            jp = p_logits.argmax(dim=-1)
        else:
            jp = torch.distributions.Categorical(logits=p_logits).sample()
        patch_logp = p_log_probs.gather(-1, jp.unsqueeze(-1)).squeeze(-1)

        sub_logits, v_sel = self.score_subcells_and_gather(q_slot, jp.unsqueeze(1), vis_cache, aux)
        s_logits = sub_logits[:, 0, :] * inv_temp
        s_log_probs = F.log_softmax(s_logits, dim=-1)
        if deterministic:
            sc = s_logits.argmax(dim=-1)
        else:
            sc = torch.distributions.Categorical(logits=s_logits).sample()
        subcell_logp = s_log_probs.gather(-1, sc.unsqueeze(-1)).squeeze(-1)
        return jp, sc, patch_logp, subcell_logp, v_sel[:, 0, :]


# ---------------------------------------------------------------------------
# 6. <5M Action-Block Decoders (Causal Mini-Head vs Parallel Independent)
# ---------------------------------------------------------------------------
class SlotActionEmbedder(nn.Module):
    """
    Embeds a complete discrete slot action `s_i` (all 13 fields masked by `OP_ACTIVE_FIELD_MASK`)
    plus selected visual feature `v_sel` into `d_model` to condition subsequent slot `i+1`.
    Uses fused offset embedding tables to avoid per-field Python loop dispatch overhead.
    """

    def __init__(self, cfg: OnePassConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.op_emb = nn.Embedding(FIELD_SIZES["op"], d)
        self.cam_emb = nn.Embedding(NUM_VIEWS, d)
        self.patch_r_emb = nn.Embedding(cfg.grid_hw, d)
        self.patch_c_emb = nn.Embedding(cfg.grid_hw, d)
        self.sub_r_emb = nn.Embedding(cfg.subcells, d)
        self.sub_c_emb = nn.Embedding(cfg.subcells, d)

        # Single fused table for all 10 argument fields (112 total entries)
        self.arg_emb_table = nn.Embedding(ARG_TOTAL_DIM, d)
        self.vis_in = nn.Linear(cfg.d_ptr, d)
        self.out_proj = nn.Linear(d, d)
        self.out_norm = nn.LayerNorm(d)
        self.register_buffer("op_field_mask", OP_ACTIVE_FIELD_MASK.clone(), persistent=False)
        self.register_buffer("arg_offsets", torch.tensor(ARG_FIELD_OFFSETS, dtype=torch.long), persistent=False)
        self.register_buffer("arg_max_ids", torch.tensor([n - 1 for n in ARG_FIELD_DIMS], dtype=torch.long), persistent=False)

    def forward(
        self,
        fields: torch.Tensor,
        v_sel: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            fields: `(B, S, 13)` LongTensor of discrete action field IDs.
            v_sel: optional `(B, S, d_ptr)` selected visual patch features (for pointer ops).
        Returns:
            `(B, S, d_model)` action embedding.
        """
        op_ids = fields[..., 0]
        active = self.op_field_mask[op_ids]  # (B, S, 13) bool

        emb = self.op_emb(op_ids)

        # Pointer embedding (active only for pointer ops)
        ptr_mask = active[..., 1].unsqueeze(-1).to(emb.dtype)
        jp = fields[..., 1].clamp(0, NUM_JOINT_PATCHES - 1)
        sc = fields[..., 2].clamp(0, NUM_SUBCELLS - 1)
        cam_id = jp // PATCHES_PER_VIEW
        p_in = jp % PATCHES_PER_VIEW
        pr = p_in // GRID_HW
        pc = p_in % GRID_HW
        sr = sc // SUBCELL_HW
        sc_c = sc % SUBCELL_HW

        ptr_e = (
            self.cam_emb(cam_id)
            + self.patch_r_emb(pr)
            + self.patch_c_emb(pc)
            + self.sub_r_emb(sr)
            + self.sub_c_emb(sc_c)
        )
        if v_sel is not None:
            ptr_e = ptr_e + self.vis_in(v_sel)
        emb = emb + ptr_mask * ptr_e

        # Fused lookup & masked sum over all 10 argument fields (indices 3..12) in ONE op
        arg_ids = torch.minimum(fields[..., 3:].clamp(min=0), self.arg_max_ids) + self.arg_offsets  # (B, S, 10)
        arg_embs = self.arg_emb_table(arg_ids)                                                      # (B, S, 10, d)
        arg_mask = active[..., 3:].unsqueeze(-1).to(emb.dtype)                                      # (B, S, 10, 1)
        emb = emb + (arg_embs * arg_mask).sum(dim=-2)

        return self.out_norm(self.out_proj(emb))


class ParallelSlotBlock(nn.Module):
    """Independent per-slot 2-layer FFN block (ZERO cross-slot conditioning, for mode-mixing ablation)."""

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ffn1(self.norm1(x))
        x = x + self.ffn2(self.norm2(x))
        return x


class ActionBlockMiniHead(nn.Module):
    """
    <5M-parameter Action-Block Decoder + LenHead + Optional ValueHead.
    Supports both `causal_mini_head` (2-layer causal Transformer over K=4 slots)
    and `parallel_independent` (4 independent slot queries).
    """

    def __init__(self, cfg: OnePassConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Context projection from VLM hidden_size (2560) -> d_model (384)
        self.ctx_norm = nn.LayerNorm(cfg.vlm_hidden_size)
        self.ctx_proj = nn.Linear(cfg.vlm_hidden_size, d)

        # LenHead: L in {1, 2, 3, 4} (index 0..3 -> L = idx + 1)
        self.len_head = nn.Sequential(
            nn.Linear(d, 128),
            nn.SiLU(),
            nn.Linear(128, cfg.max_block_len),
        )

        # Optional scalar ValueHead for PPO / critic baselines
        self.value_head: Optional[nn.Module] = None
        if cfg.use_value_head:
            self.value_head = nn.Sequential(
                nn.Linear(d, 128),
                nn.SiLU(),
                nn.Linear(128, 1),
            )

        self.slot_pos_emb = nn.Parameter(torch.randn(cfg.max_block_len, d) * 0.02)

        if cfg.decoder_type == "causal_mini_head":
            self.bos_slot_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.prev_action_embedder = SlotActionEmbedder(cfg)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=cfg.nhead,
                dim_feedforward=cfg.dim_feedforward,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.slot_decoder = nn.TransformerEncoder(
                enc_layer,
                num_layers=cfg.num_decoder_layers,
                enable_nested_tensor=False,
            )
            self.decoder_out_norm = nn.LayerNorm(d)
        else:
            self.bos_slot_emb = None
            self.prev_action_embedder = None
            self.slot_decoder = ParallelSlotBlock(d, cfg.dim_feedforward, dropout=cfg.dropout)
            self.decoder_out_norm = nn.LayerNorm(d)

        # Intra-slot causal chain: h_i -> op_i -> pointer(j_i, o_i) -> args(y_i)
        self.op_head = nn.Linear(d, FIELD_SIZES["op"])
        self.intra_op_emb = nn.Embedding(FIELD_SIZES["op"], d)
        self.op_cond_norm = nn.LayerNorm(d)

        self.intra_subcell_emb = nn.Embedding(NUM_SUBCELLS, d)
        self.vis_arg_proj = nn.Linear(cfg.d_ptr, d)
        self.arg_cond_norm = nn.LayerNorm(d)

        # Fused single linear projection for all 10 argument fields (112 logits total)
        self.arg_proj = nn.Linear(d, ARG_TOTAL_DIM)

        # Precomputed (10, max_arg_dim=19) indexing + validity mask for single-kernel arg decoding
        max_arg_dim = max(ARG_FIELD_DIMS)
        arg_flat_idx = torch.zeros((len(ARG_FIELD_NAMES), max_arg_dim), dtype=torch.long)
        arg_valid_mask = torch.zeros((len(ARG_FIELD_NAMES), max_arg_dim), dtype=torch.bool)
        for j, (off, dim) in enumerate(zip(ARG_FIELD_OFFSETS, ARG_FIELD_DIMS)):
            arg_flat_idx[j, :dim] = torch.arange(off, off + dim, dtype=torch.long)
            arg_valid_mask[j, :dim] = True
        self.register_buffer("arg_flat_idx", arg_flat_idx, persistent=False)
        self.register_buffer("arg_valid_mask", arg_valid_mask, persistent=False)

        self.register_buffer("op_field_mask", OP_ACTIVE_FIELD_MASK.clone(), persistent=False)
        causal_mask = torch.triu(
            torch.full((cfg.max_block_len, cfg.max_block_len), float("-inf")),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def encode_context(self, h_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project h_ctx -> (ctx_d (B, d), len_logits (B, 4), values (B,))."""
        ctx_d = self.ctx_proj(self.ctx_norm(h_ctx))
        len_logits = self.len_head(ctx_d)
        if self.value_head is not None:
            values = self.value_head(ctx_d).squeeze(-1)
        else:
            values = torch.zeros(h_ctx.shape[0], device=h_ctx.device, dtype=ctx_d.dtype)
        return ctx_d, len_logits, values

    def decode_slot_states_teacher_forced(
        self,
        ctx_d: torch.Tensor,
        fields: torch.Tensor,
        vis_feats: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute all K=4 slot hidden states `h_slots (B, K, d)` in ONE batched forward pass.
        For `causal_mini_head`: slot `i` sees `[x_0, ..., x_i]` where `x_0` uses `bos_slot_emb`
        and `x_i (i>=1)` uses `prev_action_embedder(fields[:, i-1], v_sel_{i-1})`.
        For `parallel_independent`: slot `i` depends ONLY on `ctx_d + slot_pos_emb[i]`.
        """
        bsz, k_len, _ = fields.shape
        base = ctx_d.unsqueeze(1) + self.slot_pos_emb[:k_len].unsqueeze(0)  # (B, K, d)

        if self.cfg.decoder_type == "parallel_independent":
            return self.decoder_out_norm(self.slot_decoder(base))

        # Gather v_sel for previous slots 0 .. K-2
        if k_len > 1:
            prev_fields = fields[:, :-1, :]  # (B, K-1, 13)
            prev_jp = prev_fields[..., FIELD_TO_IDX["joint_patch"]].clamp(0, NUM_JOINT_PATCHES - 1)
            prev_v_sel = torch.gather(
                vis_feats,
                dim=1,
                index=prev_jp.unsqueeze(-1).expand(-1, -1, vis_feats.shape[-1]),
            )  # (B, K-1, d_ptr)
            prev_embs = self.prev_action_embedder(prev_fields, prev_v_sel)  # (B, K-1, d)
            bos = self.bos_slot_emb.expand(bsz, 1, -1)
            shifted = torch.cat([bos, prev_embs], dim=1)  # (B, K, d)
        else:
            shifted = self.bos_slot_emb.expand(bsz, 1, -1)

        x_in = base + shifted
        mask = self.causal_mask[:k_len, :k_len]
        h_slots = self.slot_decoder(x_in, mask=mask)
        return self.decoder_out_norm(h_slots)

    def forward_teacher_forced(
        self,
        h_ctx: torch.Tensor,
        v_agent: torch.Tensor,
        v_wrist: torch.Tensor,
        pointer_head: nn.Module,
        fields: torch.Tensor,
    ) -> Dict[str, Any]:
        """
        Full teacher-forced pass over K=4 slots (used by BOTH `forward_sft` and `evaluate_prefix_logprobs`).
        """
        ctx_d, len_logits, values = self.encode_context(h_ctx)
        vis_cache = pointer_head.encode_views(v_agent, v_wrist)
        h_slots = self.decode_slot_states_teacher_forced(ctx_d, fields, vis_cache["feats"])  # (B, K, d)

        # 1. Operation logits
        op_logits = self.op_head(h_slots)  # (B, K, 8)
        op_ids = fields[..., FIELD_TO_IDX["op"]].clamp(0, FIELD_SIZES["op"] - 1)
        q_op = self.op_cond_norm(h_slots + self.intra_op_emb(op_ids))  # (B, K, d)

        # 2. Visual pointer logits (joint_patch & conditional subcell)
        patch_logits, ptr_aux = pointer_head.score_patches(q_op, vis_cache)  # (B, K, 392)
        jp_ids = fields[..., FIELD_TO_IDX["joint_patch"]].clamp(0, NUM_JOINT_PATCHES - 1)
        subcell_logits, v_sel = pointer_head.score_subcells_and_gather(q_op, jp_ids, vis_cache, ptr_aux)

        # 3. Argument heads conditioned on (q_op, v_sel, subcell) for pointer ops
        active_mask = self.op_field_mask[op_ids]  # (B, K, 13)
        ptr_active = active_mask[..., FIELD_TO_IDX["joint_patch"]].unsqueeze(-1).to(q_op.dtype)
        sc_ids = fields[..., FIELD_TO_IDX["subcell"]].clamp(0, NUM_SUBCELLS - 1)
        h_args = self.arg_cond_norm(
            q_op + ptr_active * (self.vis_arg_proj(v_sel) + self.intra_subcell_emb(sc_ids))
        )
        arg_splits = torch.split(self.arg_proj(h_args), ARG_FIELD_DIMS, dim=-1)
        arg_logits = {name: t for name, t in zip(ARG_FIELD_NAMES, arg_splits)}

        all_logits: Dict[str, torch.Tensor] = {
            "op": op_logits,
            "joint_patch": patch_logits,
            "subcell": subcell_logits,
            **arg_logits,
        }
        return {
            "len_logits": len_logits,
            "values": values,
            "logits": all_logits,
            "active_field_mask": active_mask,
            "ptr_aux": ptr_aux,
        }

    def predict_autoregressive(
        self,
        h_ctx: torch.Tensor,
        v_agent: torch.Tensor,
        v_wrist: torch.Tensor,
        pointer_head: nn.Module,
        deterministic: bool = True,
        temperature: float = 1.0,
        force_block_len: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Fast inference pass inside the <5M mini-head (ZERO VLM autoregressive decoding!).
        Produces exact sampled/greedy `(L, fields)` AND exact log-prob records matching
        `evaluate_prefix_logprobs` to machine precision!
        """
        bsz = h_ctx.shape[0]
        device = h_ctx.device
        k_max = self.cfg.max_block_len

        ctx_d, len_logits, values = self.encode_context(h_ctx)
        inv_temp = 1.0 if deterministic else (1.0 / max(temperature, 1e-5))
        len_logits_t = len_logits * inv_temp
        len_log_probs = F.log_softmax(len_logits_t, dim=-1)  # (B, 4)

        if force_block_len is not None:
            L_idx = torch.full((bsz,), int(force_block_len) - 1, dtype=torch.long, device=device)
        elif deterministic:
            L_idx = len_logits_t.argmax(dim=-1)
        else:
            L_idx = torch.distributions.Categorical(logits=len_logits_t).sample()
        block_len = L_idx + 1  # (B,) in {1, 2, 3, 4}
        len_logp = len_log_probs.gather(-1, L_idx.unsqueeze(-1)).squeeze(-1)  # (B,)

        vis_cache = pointer_head.encode_views(v_agent, v_wrist)

        pred_fields = torch.zeros((bsz, k_max, NUM_FIELDS), dtype=torch.long, device=device)
        slot_field_logps = torch.zeros((bsz, k_max, NUM_FIELDS), dtype=ctx_d.dtype, device=device)
        active_field_mask = torch.zeros((bsz, k_max, NUM_FIELDS), dtype=torch.bool, device=device)

        max_L_run = int(block_len.max().item())

        if self.cfg.decoder_type == "parallel_independent":
            base_all = ctx_d.unsqueeze(1) + self.slot_pos_emb[:max_L_run].unsqueeze(0)
            h_all = self.decoder_out_norm(self.slot_decoder(base_all))  # (B, max_L, d)
            seq_tokens: Optional[torch.Tensor] = None
        else:
            h_all = None
            seq_tokens = (
                ctx_d.unsqueeze(1)
                + self.slot_pos_emb[0:1].unsqueeze(0)
                + self.bos_slot_emb.expand(bsz, 1, -1)
            )  # (B, 1, d)

        for i in range(max_L_run):
            if self.cfg.decoder_type == "parallel_independent":
                h_i = h_all[:, i : i + 1, :]  # (B, 1, d)
            else:
                cur_len = seq_tokens.shape[1]
                mask = self.causal_mask[:cur_len, :cur_len]
                h_seq = self.decoder_out_norm(self.slot_decoder(seq_tokens, mask=mask))
                h_i = h_seq[:, -1:, :]  # (B, 1, d)

            # 1. Sample/argmax op (using exact same temperature for sampling & log-prob!)
            op_logits = self.op_head(h_i)[:, 0, :] * inv_temp  # (B, 8)
            op_lp_all = F.log_softmax(op_logits, dim=-1)
            if deterministic:
                op_id = op_logits.argmax(dim=-1)
            else:
                op_id = torch.distributions.Categorical(logits=op_logits).sample()
            op_logp = op_lp_all.gather(-1, op_id.unsqueeze(-1)).squeeze(-1)

            slot_active = self.op_field_mask[op_id]  # (B, 13)
            pred_fields[:, i, FIELD_TO_IDX["op"]] = op_id
            slot_field_logps[:, i, FIELD_TO_IDX["op"]] = op_logp

            # 2. Visual pointer (ZERO CPU-GPU sync: compute vectorized & mask at end of slot)
            q_op = self.op_cond_norm(h_i + self.intra_op_emb(op_id).unsqueeze(1))  # (B, 1, d)
            ptr_active_b = slot_active[:, 1]  # (B,) bool

            jp, sc, p_lp, s_lp, v_sel = pointer_head.sample_or_argmax_spatial(
                q_op, vis_cache, deterministic=deterministic, temperature=temperature
            )
            ptr_f = ptr_active_b.unsqueeze(-1).unsqueeze(-1).to(q_op.dtype)
            h_args = self.arg_cond_norm(
                q_op + ptr_f * (self.vis_arg_proj(v_sel).unsqueeze(1) + self.intra_subcell_emb(sc).unsqueeze(1))
            )

            # 3. Remaining 10 argument heads via ONE fused linear + vectorized (B, 10, 19) log-softmax/sample
            arg_raw = self.arg_proj(h_args[:, 0, :]) * inv_temp  # (B, 112)
            arg_padded = arg_raw[:, self.arg_flat_idx].masked_fill(
                ~self.arg_valid_mask.unsqueeze(0), float("-inf")
            )  # (B, 10, 19)
            arg_lp_all = F.log_softmax(arg_padded, dim=-1)
            if deterministic:
                arg_choices = arg_padded.argmax(dim=-1)  # (B, 10)
            else:
                arg_choices = torch.distributions.Categorical(logits=arg_padded).sample()  # (B, 10)
            arg_lps = arg_lp_all.gather(-1, arg_choices.unsqueeze(-1)).squeeze(-1)  # (B, 10)

            # Single vectorized write + mask (zero per-field CPU-GPU syncs)
            in_block = i < block_len  # (B,) bool
            slot_active_masked = slot_active & in_block.unsqueeze(-1)  # (B, 13)
            active_field_mask[:, i, :] = slot_active_masked

            head_fields = torch.stack([op_id, jp, sc], dim=-1)               # (B, 3)
            head_lps = torch.stack([op_logp, p_lp, s_lp], dim=-1)            # (B, 3)
            raw_slot_fields = torch.cat([head_fields, arg_choices], dim=-1)  # (B, 13)
            raw_slot_lps = torch.cat([head_lps, arg_lps], dim=-1)            # (B, 13)
            pred_fields[:, i, :] = raw_slot_fields * slot_active_masked.long()
            slot_field_logps[:, i, :] = raw_slot_lps * slot_active_masked.to(ctx_d.dtype)

            # 4. Append causal action embedding for slot i+1
            if self.cfg.decoder_type == "causal_mini_head" and (i + 1) < max_L_run:
                prev_emb = self.prev_action_embedder(
                    pred_fields[:, i : i + 1, :],
                    v_sel.unsqueeze(1),
                )  # (B, 1, d)
                next_tok = ctx_d.unsqueeze(1) + self.slot_pos_emb[i + 1 : i + 2].unsqueeze(0) + prev_emb
                seq_tokens = torch.cat([seq_tokens, next_tok], dim=1)

        # Aggregate log-prob summaries
        slot_counts = active_field_mask.sum(dim=-1).clamp(min=1).to(ctx_d.dtype)  # (B, K)
        slot_joint_logp = slot_field_logps.sum(dim=-1)  # (B, K)
        slot_geom_logp = slot_joint_logp / slot_counts
        slot_idx_grid = torch.arange(k_max, device=device).unsqueeze(0)
        full_slot_mask = slot_idx_grid < block_len.unsqueeze(1)  # (B, K)
        full_block_logp = len_logp + (slot_joint_logp * full_slot_mask.to(ctx_d.dtype)).sum(dim=-1)

        return {
            "block_len": block_len,
            "fields": pred_fields,
            "logp_info": {
                "len_logp": len_logp,
                "slot_field_logps": slot_field_logps,
                "active_field_mask": active_field_mask,
                "full_slot_mask": full_slot_mask,
                "slot_joint_logp": slot_joint_logp,
                "slot_geom_logp": slot_geom_logp,
                "full_block_logp": full_block_logp,
                "values": values,
            },
        }


# ---------------------------------------------------------------------------
# 7. Complete OnePass-RUA Model Wrapping Qwen3.5-4B (+ Optional PEFT LoRA)
# ---------------------------------------------------------------------------
class OnePassRUAModel(nn.Module):
    """
    OnePass-RUA multimodal policy wrapping Qwen3.5-4B (with optional PEFT LoRA) +
    switchable visual pointer frontend (`mv_pointer` vs `heatmap_2d`) +
    switchable action-block decoder (`causal_mini_head` vs `parallel_independent`).
    """

    def __init__(
        self,
        backbone: nn.Module,
        config: Optional[OnePassConfig] = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.config = config or OnePassConfig()

        # Infer hidden size & special token IDs from Qwen3.5-4B config if available
        bcfg = getattr(backbone, "config", None)
        if bcfg is not None:
            tcfg = getattr(bcfg, "text_config", bcfg)
            if hasattr(tcfg, "hidden_size"):
                self.config.vlm_hidden_size = int(tcfg.hidden_size)
            for attr in ("image_token_id", "vision_start_token_id", "vision_end_token_id"):
                if hasattr(bcfg, attr) and getattr(bcfg, attr) is not None:
                    setattr(self.config, attr, int(getattr(bcfg, attr)))

        if self.config.pointer_type == "mv_pointer":
            self.pointer_head: nn.Module = MultiViewPointerFrontend(self.config)
        elif self.config.pointer_type == "coord_cls":
            self.pointer_head = CoordClassifierFrontend(self.config)
        else:
            self.pointer_head = SpatialHeatmap2DFrontend(self.config)

        self.mini_head = ActionBlockMiniHead(self.config)

        self._head_dtype = torch.float32 if self.config.head_dtype == "float32" else torch.bfloat16
        self.pointer_head.to(dtype=self._head_dtype)
        self.mini_head.to(dtype=self._head_dtype)

        # Match backbone device if already placed on GPU
        try:
            dev = next(backbone.parameters()).device
            self.pointer_head.to(device=dev)
            self.mini_head.to(device=dev)
        except StopIteration:
            pass

    @classmethod
    def from_pretrained_qwen35(
        cls,
        model_path: str = "Qwen/Qwen3.5-4B",
        config: Optional[OnePassConfig] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: Any = "cuda:0",
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: Sequence[str] = DEFAULT_QWEN35_LORA_TARGETS,
        freeze_backbone: bool = False,
    ) -> "OnePassRUAModel":
        """Load Qwen3.5-4B, optionally apply PEFT LoRA, and attach OnePass-RUA heads."""
        from transformers import Qwen3_5ForConditionalGeneration

        backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch_dtype,
            device_map=device_map,
        )
        if freeze_backbone:
            for p in backbone.parameters():
                p.requires_grad = False
        elif use_lora:
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=list(lora_target_modules),
                bias="none",
            )
            backbone = get_peft_model(backbone, lora_cfg)

        return cls(backbone=backbone, config=config)

    def enable_gradient_checkpointing(self) -> None:
        """Enable gradient checkpointing safely for LoRA / full-VLM SFT & RL training."""
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(self.backbone, "enable_input_require_grads"):
            self.backbone.enable_input_require_grads()

    def _get_inner_qwen_model(self) -> nn.Module:
        """
        Locate the underlying `Qwen3_5Model` inside `Qwen3_5ForConditionalGeneration`
        (and optional PEFT wrapper) so OnePass forward skips the 248K-vocab `lm_head`
        while still executing all LoRA adapters attached to the backbone!
        """
        m = self.backbone
        # Unwrap PeftModel -> LoraModel -> Qwen3_5ForConditionalGeneration
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            m = m.base_model.model
        if hasattr(m, "model") and hasattr(m.model, "visual") and hasattr(m.model, "language_model"):
            return m.model
        return m

    def _filter_backbone_inputs(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        allowed = (
            "input_ids",
            "attention_mask",
            "position_ids",
            "inputs_embeds",
            "pixel_values",
            "pixel_values_videos",
            "image_grid_thw",
            "video_grid_thw",
            "mm_token_type_ids",
        )
        return {k: v for k, v in inputs.items() if k in allowed and v is not None}

    def extract_vlm_features(
        self,
        inputs: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single VLM prefill pass extracting:
          - `h_ctx`: `(B, 2560)` final non-padding prompt token hidden state
          - `V_agent`: `(B, 196, 2560)` current 448x448 agentview visual tokens
          - `V_wrist`: `(B, 196, 2560)` current 448x448 wrist visual tokens

        Strictly separates the last two 196-token (448x448) views from any preceding
        49-token (224x224) history views, supporting both right- and left-padding.
        """
        inner = self._get_inner_qwen_model()
        fwd_inputs = self._filter_backbone_inputs(inputs)
        out = inner(**fwd_inputs, use_cache=False)
        hidden = out.last_hidden_state  # (B, T, D_vlm)

        bsz, seq_len, d_vlm = hidden.shape
        input_ids = inputs["input_ids"]
        attn_mask = inputs.get("attention_mask")
        if attn_mask is None:
            attn_mask = torch.ones((bsz, seq_len), dtype=torch.long, device=hidden.device)

        # 1. Final non-padding prompt token hidden state (works for left OR right padding!)
        pos_idx = torch.arange(seq_len, device=hidden.device).unsqueeze(0)
        last_idx = (attn_mask.long() * (pos_idx + 1)).argmax(dim=1)  # (B,)
        h_ctx = hidden[torch.arange(bsz, device=hidden.device), last_idx]  # (B, D_vlm)

        # 2. Extract the two current 448x448 views (196 tokens each)
        n_tok = self.config.grid_hw * self.config.grid_hw  # 196
        vstart_id = self.config.vision_start_token_id
        vend_id = self.config.vision_end_token_id
        img_id = self.config.image_token_id

        v_agent_list: List[torch.Tensor] = []
        v_wrist_list: List[torch.Tensor] = []

        if "agent_span_start" in inputs and "wrist_span_start" in inputs:
            ag_starts = inputs["agent_span_start"].tolist()
            wr_starts = inputs["wrist_span_start"].tolist()
            for b in range(bsz):
                s_ag = int(ag_starts[b])
                s_wr = int(wr_starts[b])
                v_agent_list.append(hidden[b, s_ag : s_ag + n_tok])
                v_wrist_list.append(hidden[b, s_wr : s_wr + n_tok])
        else:
            ids_cpu = input_ids.detach().cpu()
            mask_cpu = attn_mask.detach().cpu()
            for b in range(bsz):
                valid = mask_cpu[b].bool()
                starts = ((ids_cpu[b] == vstart_id) & valid).nonzero(as_tuple=True)[0].tolist()
                ends = ((ids_cpu[b] == vend_id) & valid).nonzero(as_tuple=True)[0].tolist()
                if len(starts) < 2 or len(starts) != len(ends):
                    raise ValueError(
                        f"Expected >=2 matched vision spans for current dual views, "
                        f"got starts={starts}, ends={ends} in sample {b}."
                    )
                # The last two vision spans are ALWAYS current agentview (196) & wrist (196)
                s_ag, e_ag = starts[-2], ends[-2]
                s_wr, e_wr = starts[-1], ends[-1]
                len_ag = e_ag - s_ag - 1
                len_wr = e_wr - s_wr - 1
                if len_ag != n_tok or len_wr != n_tok:
                    raise ValueError(
                        f"Current views must have {n_tok} merged visual tokens each "
                        f"(448x448), got agent={len_ag}, wrist={len_wr} in sample {b}."
                    )
                if not bool((ids_cpu[b, s_ag + 1 : e_ag] == img_id).all().item()):
                    raise ValueError(f"Non-image tokens found inside agentview span in sample {b}.")
                if not bool((ids_cpu[b, s_wr + 1 : e_wr] == img_id).all().item()):
                    raise ValueError(f"Non-image tokens found inside wrist span in sample {b}.")

                v_agent_list.append(hidden[b, s_ag + 1 : e_ag])
                v_wrist_list.append(hidden[b, s_wr + 1 : e_wr])

        v_agent = torch.stack(v_agent_list, dim=0)  # (B, 196, D_vlm)
        v_wrist = torch.stack(v_wrist_list, dim=0)  # (B, 196, D_vlm)

        # Cast to head dtype (default fp32 for exact log-probs and PPO ratios)
        return (
            h_ctx.to(dtype=self._head_dtype),
            v_agent.to(dtype=self._head_dtype),
            v_wrist.to(dtype=self._head_dtype),
        )

    def forward_sft(
        self,
        inputs: Dict[str, Any],
        targets: Dict[str, torch.Tensor],
        len_loss_weight: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Supervised Fine-Tuning forward pass:
          - Exact masked cross-entropy over active fields per operation (only for active slots < L)
          - LenHead cross-entropy loss (`L in {1, 2, 3, 4}`)
          - Pointer accuracy & 448x448 2D pixel error metrics
        """
        h_ctx, v_agent, v_wrist = self.extract_vlm_features(inputs)
        device = h_ctx.device
        block_len = targets["block_len"].to(device=device, dtype=torch.long)  # (B,) in 1..4
        fields = targets["fields"].to(device=device, dtype=torch.long)        # (B, K, 13)

        out = self.mini_head.forward_teacher_forced(
            h_ctx=h_ctx,
            v_agent=v_agent,
            v_wrist=v_wrist,
            pointer_head=self.pointer_head,
            fields=fields,
        )
        bsz, k_len, _ = fields.shape
        slot_mask = torch.arange(k_len, device=device).unsqueeze(0) < block_len.unsqueeze(1)  # (B, K)
        active_mask = out["active_field_mask"] & slot_mask.unsqueeze(-1)                      # (B, K, 13)

        # LenHead CE loss
        len_loss = F.cross_entropy(out["len_logits"], (block_len - 1).clamp(0, self.config.max_block_len - 1))

        # Exact per-field masked CE loss
        total_field_nll = torch.zeros((), device=device, dtype=out["len_logits"].dtype)
        total_active_count = torch.zeros((), device=device, dtype=out["len_logits"].dtype)
        per_group_loss: Dict[str, torch.Tensor] = {}

        for fname in FIELD_NAMES:
            f_idx = FIELD_TO_IDX[fname]
            f_mask = active_mask[..., f_idx]  # (B, K)
            f_logits = out["logits"][fname]   # (B, K, C)
            f_tgt = fields[..., f_idx].clamp(0, FIELD_SIZES[fname] - 1)
            ce = F.cross_entropy(
                f_logits.reshape(-1, f_logits.shape[-1]),
                f_tgt.reshape(-1),
                reduction="none",
            ).reshape(bsz, k_len)
            f_mask_f = f_mask.to(ce.dtype)
            n_f = f_mask_f.sum()
            sum_ce = (ce * f_mask_f).sum()
            total_field_nll = total_field_nll + sum_ce
            total_active_count = total_active_count + n_f
            per_group_loss[fname] = sum_ce / n_f.clamp(min=1.0)

        slot_loss = total_field_nll / total_active_count.clamp(min=1.0)
        total_loss = slot_loss + len_loss_weight * len_loss

        # Compute pointer metrics on active pointer slots (detached)
        metrics: Dict[str, float] = {
            "loss_total": float(total_loss.detach().item()),
            "loss_slot": float(slot_loss.detach().item()),
            "loss_len": float(len_loss.detach().item()),
            "loss_op": float(per_group_loss["op"].detach().item()),
            "loss_patch": float(per_group_loss["joint_patch"].detach().item()),
            "loss_subcell": float(per_group_loss["subcell"].detach().item()),
            "len_acc": float((out["len_logits"].argmax(dim=-1) == (block_len - 1)).float().mean().item()),
        }

        with torch.no_grad():
            ptr_mask = active_mask[..., FIELD_TO_IDX["joint_patch"]]  # (B, K)
            n_ptr = int(ptr_mask.sum().item())
            metrics["n_pointer_slots"] = float(n_ptr)
            if n_ptr > 0:
                gt_jp = fields[..., FIELD_TO_IDX["joint_patch"]][ptr_mask]
                gt_sc = fields[..., FIELD_TO_IDX["subcell"]][ptr_mask]

                if self.config.pointer_type == "heatmap_2d":
                    grouped = out["ptr_aux"]["grouped"][ptr_mask]  # (N, 392, 64)
                    flat_pred = grouped.reshape(n_ptr, -1).argmax(dim=-1)
                    pred_jp = flat_pred // NUM_SUBCELLS
                    pred_sc_joint = flat_pred % NUM_SUBCELLS
                else:
                    pred_jp = out["logits"]["joint_patch"][ptr_mask].argmax(dim=-1)
                    pred_sc_joint = out["logits"]["subcell"][ptr_mask].argmax(dim=-1)

                pred_sc_cond = out["logits"]["subcell"][ptr_mask].argmax(dim=-1)
                gt_cam = gt_jp // PATCHES_PER_VIEW
                pred_cam = pred_jp // PATCHES_PER_VIEW

                metrics["view_acc"] = float((pred_cam == gt_cam).float().mean().item())
                metrics["patch_top1_acc"] = float((pred_jp == gt_jp).float().mean().item())
                metrics["subcell_cond_top1_acc"] = float((pred_sc_cond == gt_sc).float().mean().item())
                metrics["joint_cell_top1_acc"] = float(
                    ((pred_jp == gt_jp) & (pred_sc_joint == gt_sc)).float().mean().item()
                )

                # Decode to 448x448 pixel coordinates
                def _to_uv(jp_t: torch.Tensor, sc_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                    p_in = jp_t % PATCHES_PER_VIEW
                    pr = p_in // GRID_HW
                    pc = p_in % GRID_HW
                    sr = sc_t // SUBCELL_HW
                    sc_c = sc_t % SUBCELL_HW
                    scale = float(POINTER_GRID.image_size) / float(DENSE_HW)
                    u = (pc * SUBCELL_HW + sc_c + 0.5) * scale
                    v = (pr * SUBCELL_HW + sr + 0.5) * scale
                    return u, v

                gt_u, gt_v = _to_uv(gt_jp, gt_sc)
                pr_u, pr_v = _to_uv(pred_jp, pred_sc_joint)
                px_err = torch.sqrt((pr_u - gt_u) ** 2 + (pr_v - gt_v) ** 2)
                metrics["pixel_err_mean_px"] = float(px_err.mean().item())
                metrics["pixel_err_median_px"] = float(px_err.median().item())

        return {
            "loss": total_loss,
            "len_loss": len_loss,
            "slot_loss": slot_loss,
            "field_losses": per_group_loss,
            "metrics": metrics,
        }

    def evaluate_prefix_logprobs(
        self,
        inputs: Dict[str, Any],
        actions: Dict[str, torch.Tensor],
        prefix_m: torch.Tensor,
        temperature: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Exact per-slot and per-field log-prob evaluation for Guard-Interrupted Prefix PPO / GRPO.

        Args:
            inputs: Qwen3.5-4B multimodal input dict.
            actions: dict with `"block_len": (B,)` (1..4) and `"fields": (B, K, 13)`.
            prefix_m: `(B,)` LongTensor (1..block_len) = effective executed/attempted prefix length
                      (including any precheck-rejected or guard-interrupted slot `m`).

        Returns:
            Dict containing:
              - `len_logp`: (B,) log p(L)
              - `len_entropy`: (B,)
              - `slot_field_logps`: (B, K, 13) exact per-slot per-field log-prob (0 where inactive)
              - `slot_field_entropies`: (B, K, 13) per-slot per-field entropy (0 where inactive)
              - `active_field_mask`: (B, K, 13) bool active fields for planned slots i < L
              - `prefix_slot_mask`: (B, K) bool mask for executed prefix i < prefix_m
              - `full_slot_mask`: (B, K) bool mask for planned block i < L
              - `prefix_field_mask`: (B, K, 13) bool active fields inside executed prefix
              - `full_field_mask`: (B, K, 13) bool active fields inside planned block
              - `slot_joint_logp`: (B, K) sum_{c in C_i} log p(x_i^c)
              - `slot_geom_logp`: (B, K) (1/|C_i|) sum_{c in C_i} log p(x_i^c)
              - `exact_prefix_logp`: (B,) log p(L) + sum_{i=1..m} sum_{c in C_i} log p(x_i^c)
              - `full_block_logp`: (B,) log p(L) + sum_{i=1..L} sum_{c in C_i} log p(x_i^c)
              - `values`: (B,) scalar state value from ValueHead
        """
        h_ctx, v_agent, v_wrist = self.extract_vlm_features(inputs)
        device = h_ctx.device
        dtype = h_ctx.dtype

        block_len = actions["block_len"].to(device=device, dtype=torch.long)  # (B,)
        fields = actions["fields"].to(device=device, dtype=torch.long)        # (B, K, 13)
        pref_m = prefix_m.to(device=device, dtype=torch.long).clamp(min=1)
        pref_m = torch.minimum(pref_m, block_len)

        out = self.mini_head.forward_teacher_forced(
            h_ctx=h_ctx,
            v_agent=v_agent,
            v_wrist=v_wrist,
            pointer_head=self.pointer_head,
            fields=fields,
        )
        bsz, k_len, _ = fields.shape
        slot_idx = torch.arange(k_len, device=device).unsqueeze(0)
        full_slot_mask = slot_idx < block_len.unsqueeze(1)   # (B, K)
        prefix_slot_mask = slot_idx < pref_m.unsqueeze(1)    # (B, K)

        op_active_mask = out["active_field_mask"]            # (B, K, 13)
        active_field_mask = op_active_mask & full_slot_mask.unsqueeze(-1)
        prefix_field_mask = op_active_mask & prefix_slot_mask.unsqueeze(-1)
        full_field_mask = active_field_mask

        # Temperature-consistent scaling: guarantees evaluated log-probs match the EXACT
        # sampling distribution used in `predict_autoregressive(..., temperature=temperature)`!
        inv_temp = 1.0 / max(float(temperature), 1e-5)

        # Length head log-prob & entropy
        len_log_probs = F.log_softmax(out["len_logits"] * inv_temp, dim=-1)
        len_probs = len_log_probs.exp()
        len_entropy = -(len_probs * len_log_probs).sum(dim=-1)
        len_idx = (block_len - 1).clamp(0, self.config.max_block_len - 1)
        len_logp = len_log_probs.gather(-1, len_idx.unsqueeze(-1)).squeeze(-1)

        # For heatmap_2d with temperature != 1.0, re-derive marginal patch & conditional subcell
        # logits from temperature-scaled dense heatmap so Bayes identity holds at ANY temperature!
        hm_patch_logits_t: Optional[torch.Tensor] = None
        hm_subcell_logits_t: Optional[torch.Tensor] = None
        if self.config.pointer_type == "heatmap_2d" and abs(inv_temp - 1.0) > 1e-7:
            grouped_t = out["ptr_aux"]["grouped"] * inv_temp  # (B, K, 392, 64)
            hm_patch_logits_t = torch.logsumexp(grouped_t, dim=-1)  # (B, K, 392)
            jp_ids = fields[..., FIELD_TO_IDX["joint_patch"]].clamp(0, NUM_JOINT_PATCHES - 1)
            hm_subcell_logits_t = torch.gather(
                grouped_t,
                dim=2,
                index=jp_ids.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, NUM_SUBCELLS),
            ).squeeze(2)  # (B, K, 64)

        # Per-slot, per-field log-probs & entropies
        field_logp_list: List[torch.Tensor] = []
        field_ent_list: List[torch.Tensor] = []
        for fname in FIELD_NAMES:
            f_idx = FIELD_TO_IDX[fname]
            if fname == "joint_patch" and hm_patch_logits_t is not None:
                f_logits = hm_patch_logits_t
            elif fname == "subcell" and hm_subcell_logits_t is not None:
                f_logits = hm_subcell_logits_t
            else:
                f_logits = out["logits"][fname] * inv_temp  # (B, K, C)
            f_lp_all = F.log_softmax(f_logits, dim=-1)
            f_ent = -(f_lp_all.exp() * f_lp_all).sum(dim=-1)  # (B, K)
            f_tgt = fields[..., f_idx].clamp(0, FIELD_SIZES[fname] - 1)
            f_lp = f_lp_all.gather(-1, f_tgt.unsqueeze(-1)).squeeze(-1)  # (B, K)
            field_logp_list.append(f_lp)
            field_ent_list.append(f_ent)

        raw_field_logps = torch.stack(field_logp_list, dim=-1)  # (B, K, 13)
        raw_field_ents = torch.stack(field_ent_list, dim=-1)    # (B, K, 13)

        slot_field_logps = raw_field_logps * active_field_mask.to(dtype)
        slot_field_entropies = raw_field_ents * active_field_mask.to(dtype)

        slot_counts = active_field_mask.sum(dim=-1).clamp(min=1).to(dtype)  # (B, K)
        slot_joint_logp = slot_field_logps.sum(dim=-1)                      # (B, K)
        slot_geom_logp = slot_joint_logp / slot_counts                      # (B, K)

        exact_prefix_logp = len_logp + (slot_joint_logp * prefix_slot_mask.to(dtype)).sum(dim=-1)
        full_block_logp = len_logp + (slot_joint_logp * full_slot_mask.to(dtype)).sum(dim=-1)

        return {
            "len_logp": len_logp,
            "len_entropy": len_entropy,
            "slot_field_logps": slot_field_logps,
            "slot_field_entropies": slot_field_entropies,
            "active_field_mask": active_field_mask,
            "prefix_slot_mask": prefix_slot_mask,
            "full_slot_mask": full_slot_mask,
            "prefix_field_mask": prefix_field_mask,
            "full_field_mask": full_field_mask,
            "slot_joint_logp": slot_joint_logp,
            "slot_geom_logp": slot_geom_logp,
            "exact_prefix_logp": exact_prefix_logp,
            "full_block_logp": full_block_logp,
            "values": out["values"],
        }

    # Alias matching system instructions item 5
    def compute_prefix_logprobs(
        self,
        batch: Dict[str, Any],
        prefix_m: torch.Tensor,
        actions: Optional[Dict[str, torch.Tensor]] = None,
        temperature: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Alias for `evaluate_prefix_logprobs` accepting either `(batch, prefix_m)` or `(inputs, prefix_m, actions)`."""
        if actions is None:
            actions = {"block_len": batch["block_len"], "fields": batch["fields"]}
        return self.evaluate_prefix_logprobs(inputs=batch, actions=actions, prefix_m=prefix_m, temperature=temperature)

    def predict_block_candidates(
        self,
        inputs: Dict[str, Any],
        num_candidates: int = 8,
        temperature: float = 0.65,
        force_block_len: Optional[int] = None,
        decode_slots: bool = True,
        offset_frame: str = "cam_horiz",
        include_greedy: bool = True,
    ) -> Dict[str, Any]:
        """
        Amortized Zero-VLM-Decode Multi-Candidate Block Generation (`K` candidates from ONE prefill!):
          1. Runs Qwen3.5-4B prefill EXACTLY ONCE -> `(h_ctx, V_agent, V_wrist)`.
          2. Expands only the lightweight cached features by `K = num_candidates` and samples
             `K` complete causal action blocks in parallel inside the <5M mini-head
             (candidate 0 is the exact deterministic greedy block when `include_greedy=True`!).
        Because VLM prefill (~198 ms) is completely amortized and the <5M mini-head runs in
        batched mode, generating `K=8..16` candidates costs only a few milliseconds extra
        (ZERO extra VLM decode tokens!) — impossible for AR-JSON (which would cost `K * 1.5 s`).
        """
        K = max(1, int(num_candidates))
        h_ctx, v_agent, v_wrist = self.extract_vlm_features(inputs)
        bsz = h_ctx.shape[0]

        cand_slots: List[List[List[ActionSlot]]] = [[] for _ in range(bsz)]
        cand_logps: List[List[float]] = [[] for _ in range(bsz)]

        # Candidate 0: exact deterministic greedy block (zero degradation when greedy passes precheck!)
        if include_greedy:
            res_g = self.mini_head.predict_autoregressive(
                h_ctx=h_ctx,
                v_agent=v_agent,
                v_wrist=v_wrist,
                pointer_head=self.pointer_head,
                deterministic=True,
                temperature=1.0,
                force_block_len=force_block_len,
            )
            for b in range(bsz):
                sl = decode_action_block(int(res_g["block_len"][b].item()), res_g["fields"][b], offset_frame=offset_frame)
                cand_slots[b].append(sl)
                cand_logps[b].append(float(res_g["logp_info"]["full_block_logp"][b].item()))

        n_samp = K - (1 if include_greedy else 0)
        if n_samp > 0:
            # Batched <5M mini-head sampling across (B * n_samp) in ONE parallel pass!
            h_rep = h_ctx.unsqueeze(1).expand(bsz, n_samp, -1).reshape(bsz * n_samp, -1)
            va_rep = v_agent.unsqueeze(1).expand(bsz, n_samp, -1, -1).reshape(bsz * n_samp, v_agent.shape[1], v_agent.shape[2])
            vw_rep = v_wrist.unsqueeze(1).expand(bsz, n_samp, -1, -1).reshape(bsz * n_samp, v_wrist.shape[1], v_wrist.shape[2])
            res_s = self.mini_head.predict_autoregressive(
                h_ctx=h_rep,
                v_agent=va_rep,
                v_wrist=vw_rep,
                pointer_head=self.pointer_head,
                deterministic=False,
                temperature=float(temperature),
                force_block_len=force_block_len,
            )
            for b in range(bsz):
                for j in range(n_samp):
                    idx = b * n_samp + j
                    sl = decode_action_block(int(res_s["block_len"][idx].item()), res_s["fields"][idx], offset_frame=offset_frame)
                    cand_slots[b].append(sl)
                    cand_logps[b].append(float(res_s["logp_info"]["full_block_logp"][idx].item()))

        return {
            "candidate_slots": cand_slots,   # (B, K) list of List[ActionSlot]
            "candidate_logps": cand_logps,   # (B, K) list of float
        }

    def predict_block(
        self,
        inputs: Dict[str, Any],
        deterministic: bool = True,
        temperature: float = 1.0,
        force_block_len: Optional[int] = None,
        decode_slots: bool = True,
        offset_frame: str = "cam_horiz",
    ) -> Dict[str, Any]:
        """
        Single-pass deployment inference:
          1. One VLM prefill (ZERO VLM decode tokens)
          2. Fast <5M mini-head autoregression over L in {1..4} slots
        Returns `(block_len, fields, slots, logp_info)`.
        """
        h_ctx, v_agent, v_wrist = self.extract_vlm_features(inputs)
        res = self.mini_head.predict_autoregressive(
            h_ctx=h_ctx,
            v_agent=v_agent,
            v_wrist=v_wrist,
            pointer_head=self.pointer_head,
            deterministic=deterministic,
            temperature=temperature,
            force_block_len=force_block_len,
        )
        slots_out: Optional[List[List[ActionSlot]]] = None
        if decode_slots:
            slots_out = [
                decode_action_block(int(res["block_len"][b].item()), res["fields"][b], offset_frame=offset_frame)
                for b in range(res["block_len"].shape[0])
            ]
        return {
            "block_len": res["block_len"],
            "fields": res["fields"],
            "slots": slots_out,
            "logp_info": res["logp_info"],
        }

    def parameter_summary(self) -> Dict[str, Any]:
        """Return exact parameter breakdown across backbone, <5M mini-head, and pointer frontend."""
        def _count(m: nn.Module) -> Tuple[int, int]:
            tot = sum(p.numel() for p in m.parameters())
            trn = sum(p.numel() for p in m.parameters() if p.requires_grad)
            return int(tot), int(trn)

        bb_tot, bb_trn = _count(self.backbone)
        mh_tot, mh_trn = _count(self.mini_head)
        pt_tot, pt_trn = _count(self.pointer_head)
        heads_tot = mh_tot + pt_tot
        heads_trn = mh_trn + pt_trn
        return {
            "pointer_type": self.config.pointer_type,
            "decoder_type": self.config.decoder_type,
            "backbone_total": bb_tot,
            "backbone_trainable": bb_trn,
            "mini_head_total": mh_tot,
            "mini_head_trainable": mh_trn,
            "mini_head_under_5M": mh_tot < 5_000_000,
            "pointer_head_total": pt_tot,
            "pointer_head_trainable": pt_trn,
            "onepass_heads_total": heads_tot,
            "onepass_heads_trainable": heads_trn,
            "heads_pct_of_backbone": round(100.0 * heads_tot / max(bb_tot, 1), 4),
            "total_params": bb_tot + heads_tot,
            "trainable_params": bb_trn + heads_trn,
        }
