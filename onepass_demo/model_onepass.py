"""
OnePass-RUA policy: Qwen3.5-4B backbone + 2D heatmap pointer head + causal mini head.

Inference runs one VLM prefill and no VLM decoding steps:
1. The prompt holds up to 3 history steps x 2 views at 224x224 (49 merged tokens per view)
   and the current agentview + wrist views at 448x448 (196 merged tokens per view, a 14x14
   grid that matches PointerGridSpec). The backbone runs without the `lm_head`; we read the
   hidden state of the last prompt token `h_ctx (B, 2560)` and the two current view token
   grids `V_agent (B, 196, 2560)` and `V_wrist (B, 196, 2560)`.
2. The pointer head (`SpatialHeatmap2DFrontend`) upsamples the view tokens into dense
   `(B, 2, 112, 112)` logits over both views; the argmax cell gives (view, patch, subcell).
3. The action head (`ActionBlockMiniHead`) is a 2-layer causal Transformer over up to 4 slots
   (`d_model=384`, `nhead=6`, `dim_feedforward=1024`) with a length head. It decodes the
   block slot by slot: op -> pointer -> arguments, then feeds the decoded slot back in.
"""
from __future__ import annotations

import math
import os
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
# 1. Discrete field layout
# ---------------------------------------------------------------------------
MAX_BLOCK_LEN: int = 4
CAMERAS: Tuple[str, str] = ("agentview", "robot0_eye_in_hand")

POINTER_GRID = PointerGridSpec(image_size=448, patch_size=16, spatial_merge=2, subcells=8)
GRID_HW: int = POINTER_GRID.grid_hw            # 14
PATCHES_PER_VIEW: int = GRID_HW * GRID_HW      # 196
NUM_VIEWS: int = len(CAMERAS)                  # 2
NUM_JOINT_PATCHES: int = NUM_VIEWS * PATCHES_PER_VIEW  # 392
SUBCELL_HW: int = POINTER_GRID.subcells        # 8
NUM_SUBCELLS: int = SUBCELL_HW * SUBCELL_HW    # 64

HEAD_DTYPE = torch.float32

# Field order of every slot (13 fields).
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
_arg_off = 0
_arg_offsets_list: List[int] = []
for _dim in ARG_FIELD_DIMS:
    _arg_offsets_list.append(_arg_off)
    _arg_off += _dim
ARG_FIELD_OFFSETS: Tuple[int, ...] = tuple(_arg_offsets_list)

POINTER_OP_NAMES: Tuple[str, ...] = ("MOVE_TO_ANCHOR", "LOOK_AT", "GUARDED_PUSH")
POINTER_OP_IDS: Tuple[int, ...] = tuple(OP_TO_ID[name] for name in POINTER_OP_NAMES)

# Fields each operation uses (same as `system0_executor.py`); the rest are zeroed.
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


# ---------------------------------------------------------------------------
# 2. Decoding field IDs into ActionSlots
# ---------------------------------------------------------------------------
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


def decode_action_block(
    block_len: int,
    field_ids: torch.Tensor,
    offset_frame: str = "cam_horiz",
) -> List[ActionSlot]:
    """Decode one sample's (L, fields[K, 13]) into a List[ActionSlot] of length L."""
    L = int(block_len)
    if not 1 <= L <= int(field_ids.shape[0]):
        raise ValueError(f"block_len must be in [1, {int(field_ids.shape[0])}], got {L}")
    arr = field_ids[:L].detach().cpu().tolist()
    return [decode_ids_to_slot(row, offset_frame=offset_frame) for row in arr]


# ---------------------------------------------------------------------------
# 3. Processor configuration
# ---------------------------------------------------------------------------
def configure_qwen35_processor(processor: Any) -> Any:
    """
    Keep 224x224 history views at 224x224 (49 merged tokens) and 448x448 current views at
    448x448 (196 merged tokens). The Qwen3.5-4B default `shortest_edge=65536` (256^2) would
    upscale 224 -> 256 (64 tokens).
    """
    processor.image_processor.size = {
        "shortest_edge": 224 * 224,
        "longest_edge": 16777216,
    }
    return processor


# ---------------------------------------------------------------------------
# 4. Configuration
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
    pointer_type: str = "heatmap_2d"           # only "heatmap_2d" is supported
    decoder_type: str = "causal_mini_head"     # only "causal_mini_head" is supported
    d_ptr: int = 256
    heatmap_channels: Tuple[int, int, int, int] = (160, 96, 64, 32)
    image_token_id: int = 248056
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    grid_hw: int = GRID_HW
    subcells: int = SUBCELL_HW

    def __post_init__(self) -> None:
        if self.pointer_type != "heatmap_2d":
            raise ValueError(f"Unsupported pointer_type: {self.pointer_type} (only 'heatmap_2d')")
        if self.decoder_type != "causal_mini_head":
            raise ValueError(f"Unsupported decoder_type: {self.decoder_type} (only 'causal_mini_head')")


# ---------------------------------------------------------------------------
# 5. 2D heatmap pointer head
# ---------------------------------------------------------------------------
class SpatialHeatmap2DFrontend(nn.Module):
    """
    Lightweight 2D heatmap pointer head (in the style of BridgeVLA / RVT-2):
      1. Projects V_agent (B, 196, D_vlm) and V_wrist (B, 196, D_vlm) once per prefill
         to `(B, 2, C0, 14, 14)` with learned view + 2D position embeddings.
      2. Conditions on the slot query `q_slot (B, S, d_model)` via FiLM at 14x14 and 28x28,
         upsamples through `14 -> 28 -> 56 -> 112`, and scores dense `(B, S, 2, 112, 112)`
         logits with a dot product against a slot readout vector.
      3. Each 112x112 cell maps to one (patch, subcell) pair of the 14x14 grid with 8x8
         subcells, so the argmax cell gives the joint patch (0..391) and subcell (0..63).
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

        # 3-stage upsampling: 14 -> 28 -> 56 -> 112 (bilinear interpolation + 3x3 conv)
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

        # Slot query readout + residual 1x1 conv + per-view bias
        self.q_readout = nn.Linear(cfg.d_model, c3)
        self.res_conv = nn.Conv2d(c3, 1, kernel_size=1)
        self.view_logit_bias = nn.Parameter(torch.zeros(NUM_VIEWS, 1, 1))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(c3))))

        # Projects the selected 14x14 patch feature to `d_ptr` for the argument heads
        self.sel_proj = nn.Linear(c0, cfg.d_ptr)

    def encode_views(self, v_agent: torch.Tensor, v_wrist: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Precompute the 14x14 projected feature maps once per VLM prefill."""
        bsz = v_agent.shape[0]
        g = self.grid_hw
        views = torch.stack([v_agent, v_wrist], dim=1)  # (B, 2, 196, D_vlm)
        x = self.vis_proj(self.vis_norm(views))         # (B, 2, 196, c0)
        x_2d = x.reshape(bsz, NUM_VIEWS, g, g, self.c0).permute(0, 1, 4, 2, 3).contiguous()
        x_2d = x_2d + self.pos_2d.unsqueeze(0) + self.view_emb.unsqueeze(0)  # (B, 2, c0, 14, 14)
        # Flattened 14x14 features, gathered later as `v_sel`
        flat_feats = self.sel_proj(
            x_2d.permute(0, 1, 3, 4, 2).reshape(bsz, self.num_patches, self.c0)
        )  # (B, 392, d_ptr)
        return {"feat_14": x_2d, "feats": flat_feats}

    def compute_dense_heatmap(
        self,
        q_slot: torch.Tensor,
        vis_cache: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Dense 2D pointer logits of shape `(B, S, 2, 112, 112)`."""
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

        # Dot product with the slot readout + residual 1x1 conv
        q_w = self.q_readout(q_slot).unsqueeze(2).expand(bsz, s_len, NUM_VIEWS, self.c3)
        q_w = q_w.reshape(-1, self.c3, 1, 1)
        scale = self.logit_scale.exp().clamp(min=1e-3, max=10.0)
        logits = (x * q_w).sum(dim=1, keepdim=True) * scale + self.res_conv(x)  # (B*S*2, 1, 112, 112)
        logits = logits.reshape(bsz, s_len, NUM_VIEWS, self.dense_hw, self.dense_hw)
        logits = logits + self.view_logit_bias.unsqueeze(0).unsqueeze(0)
        return logits

    def _group_heatmap(self, heatmap: torch.Tensor) -> torch.Tensor:
        """Reshape `(B, S, 2, 112, 112)` -> `(B, S, 392, 64)` in PointerGridSpec order."""
        bsz, s_len = heatmap.shape[:2]
        g = self.grid_hw
        sc = self.subcells
        # (B, S, 2, 14, 8, 14, 8) -> (B, S, 2, 14, 14, 8, 8) -> (B, S, 392, 64)
        return (
            heatmap.reshape(bsz, s_len, NUM_VIEWS, g, sc, g, sc)
            .permute(0, 1, 2, 3, 5, 4, 6)
            .reshape(bsz, s_len, self.num_patches, sc * sc)
        )

    def select_cell(
        self,
        q_slot: torch.Tensor,
        vis_cache: Dict[str, torch.Tensor],
        deterministic: bool = True,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Pick one cell of the dense heatmap for a single slot query `(B, 1, d_model)`
        (argmax over all 2*112*112 cells, or a sample when `deterministic=False`).
        Returns `(joint_patch (B,), subcell (B,), v_sel (B, d_ptr))`.
        """
        grouped = self._group_heatmap(self.compute_dense_heatmap(q_slot, vis_cache))[:, 0]  # (B, 392, 64)
        bsz, n_p, n_s = grouped.shape
        flat_logits = grouped.reshape(bsz, n_p * n_s)
        if deterministic:
            flat_idx = flat_logits.argmax(dim=-1)
        else:
            flat_idx = torch.distributions.Categorical(logits=flat_logits / max(temperature, 1e-5)).sample()
        jp = flat_idx // n_s
        sc = flat_idx % n_s
        v_sel = vis_cache["feats"][torch.arange(bsz, device=jp.device), jp]  # (B, d_ptr)
        return jp, sc, v_sel


# ---------------------------------------------------------------------------
# 6. Causal action-block head
# ---------------------------------------------------------------------------
class SlotActionEmbedder(nn.Module):
    """
    Embeds a decoded slot (its 13 fields, masked by `OP_ACTIVE_FIELD_MASK`) plus the selected
    visual feature `v_sel` into `d_model`; this embedding conditions the next slot.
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

        # One table for all 10 argument fields (112 entries)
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
        v_sel: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            fields: `(B, S, 13)` LongTensor of discrete action field IDs.
            v_sel: `(B, S, d_ptr)` selected visual patch features (used for pointer ops).
        Returns:
            `(B, S, d_model)` action embedding.
        """
        op_ids = fields[..., 0]
        active = self.op_field_mask[op_ids]  # (B, S, 13) bool

        emb = self.op_emb(op_ids)

        # Pointer embedding (only for pointer ops)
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
            + self.vis_in(v_sel)
        )
        emb = emb + ptr_mask * ptr_e

        # Masked sum over the 10 argument fields (indices 3..12)
        arg_ids = torch.minimum(fields[..., 3:].clamp(min=0), self.arg_max_ids) + self.arg_offsets  # (B, S, 10)
        arg_embs = self.arg_emb_table(arg_ids)                                                      # (B, S, 10, d)
        arg_mask = active[..., 3:].unsqueeze(-1).to(emb.dtype)                                      # (B, S, 10, 1)
        emb = emb + (arg_embs * arg_mask).sum(dim=-2)

        return self.out_norm(self.out_proj(emb))


class ActionBlockMiniHead(nn.Module):
    """
    2-layer causal Transformer over up to K=4 slots plus a length head (L in {1, 2, 3, 4}).
    Within a slot the decoding order is op -> pointer (patch, subcell) -> arguments.
    """

    def __init__(self, cfg: OnePassConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Context projection from VLM hidden_size (2560) -> d_model (384)
        self.ctx_norm = nn.LayerNorm(cfg.vlm_hidden_size)
        self.ctx_proj = nn.Linear(cfg.vlm_hidden_size, d)

        # Length head: index 0..3 -> L = idx + 1
        self.len_head = nn.Sequential(
            nn.Linear(d, 128),
            nn.SiLU(),
            nn.Linear(128, cfg.max_block_len),
        )

        self.slot_pos_emb = nn.Parameter(torch.randn(cfg.max_block_len, d) * 0.02)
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

        # Within-slot chain: h_i -> op_i -> pointer(j_i, o_i) -> args(y_i)
        self.op_head = nn.Linear(d, FIELD_SIZES["op"])
        self.intra_op_emb = nn.Embedding(FIELD_SIZES["op"], d)
        self.op_cond_norm = nn.LayerNorm(d)

        self.intra_subcell_emb = nn.Embedding(NUM_SUBCELLS, d)
        self.vis_arg_proj = nn.Linear(cfg.d_ptr, d)
        self.arg_cond_norm = nn.LayerNorm(d)

        # One linear layer for all 10 argument fields (112 logits)
        self.arg_proj = nn.Linear(d, ARG_TOTAL_DIM)

        # (10, max_arg_dim=19) index + validity mask to split the 112 logits per field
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

    def encode_context(self, h_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project h_ctx -> (ctx_d (B, d), len_logits (B, 4))."""
        ctx_d = self.ctx_proj(self.ctx_norm(h_ctx))
        len_logits = self.len_head(ctx_d)
        return ctx_d, len_logits

    def decode_slot_states_teacher_forced(
        self,
        ctx_d: torch.Tensor,
        fields: torch.Tensor,
        vis_feats: torch.Tensor,
    ) -> torch.Tensor:
        """
        Slot hidden states `h_slots (B, K, d)` for given slot fields, in one forward pass.
        Slot `i` sees `[x_0, ..., x_i]`, where `x_0` uses `bos_slot_emb` and `x_i (i>=1)` uses
        `prev_action_embedder(fields[:, i-1], v_sel_{i-1})`. Used to recompute pointer heatmaps
        for an already decoded block.
        """
        bsz, k_len, _ = fields.shape
        base = ctx_d.unsqueeze(1) + self.slot_pos_emb[:k_len].unsqueeze(0)  # (B, K, d)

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

    def predict_autoregressive(
        self,
        h_ctx: torch.Tensor,
        v_agent: torch.Tensor,
        v_wrist: torch.Tensor,
        pointer_head: SpatialHeatmap2DFrontend,
        deterministic: bool = True,
        temperature: float = 1.0,
        force_block_len: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Decode one action block slot by slot inside the mini head (no VLM decoding).
        `temperature` only applies when `deterministic=False`.
        Returns `{"block_len": (B,), "fields": (B, K, 13)}`; inactive fields are 0.
        """
        bsz = h_ctx.shape[0]
        device = h_ctx.device
        k_max = self.cfg.max_block_len

        ctx_d, len_logits = self.encode_context(h_ctx)
        inv_temp = 1.0 if deterministic else (1.0 / max(temperature, 1e-5))

        if force_block_len is not None:
            L_idx = torch.full((bsz,), int(force_block_len) - 1, dtype=torch.long, device=device)
        elif deterministic:
            L_idx = len_logits.argmax(dim=-1)
        else:
            L_idx = torch.distributions.Categorical(logits=len_logits * inv_temp).sample()
        block_len = L_idx + 1  # (B,) in {1, 2, 3, 4}

        vis_cache = pointer_head.encode_views(v_agent, v_wrist)
        pred_fields = torch.zeros((bsz, k_max, NUM_FIELDS), dtype=torch.long, device=device)
        max_L_run = int(block_len.max().item())

        seq_tokens = (
            ctx_d.unsqueeze(1)
            + self.slot_pos_emb[0:1].unsqueeze(0)
            + self.bos_slot_emb.expand(bsz, 1, -1)
        )  # (B, 1, d)

        for i in range(max_L_run):
            cur_len = seq_tokens.shape[1]
            mask = self.causal_mask[:cur_len, :cur_len]
            h_seq = self.decoder_out_norm(self.slot_decoder(seq_tokens, mask=mask))
            h_i = h_seq[:, -1:, :]  # (B, 1, d)

            # 1. Operation
            op_logits = self.op_head(h_i)[:, 0, :] * inv_temp  # (B, 8)
            if deterministic:
                op_id = op_logits.argmax(dim=-1)
            else:
                op_id = torch.distributions.Categorical(logits=op_logits).sample()
            slot_active = self.op_field_mask[op_id]  # (B, 13)

            # 2. Pointer (computed for every sample, masked out for non-pointer ops)
            q_op = self.op_cond_norm(h_i + self.intra_op_emb(op_id).unsqueeze(1))  # (B, 1, d)
            jp, sc, v_sel = pointer_head.select_cell(
                q_op, vis_cache, deterministic=deterministic, temperature=temperature
            )
            ptr_f = slot_active[:, 1].unsqueeze(-1).unsqueeze(-1).to(q_op.dtype)
            h_args = self.arg_cond_norm(
                q_op + ptr_f * (self.vis_arg_proj(v_sel).unsqueeze(1) + self.intra_subcell_emb(sc).unsqueeze(1))
            )

            # 3. The 10 argument fields from one linear layer, split into (B, 10, 19) padded logits
            arg_raw = self.arg_proj(h_args[:, 0, :]) * inv_temp  # (B, 112)
            arg_padded = arg_raw[:, self.arg_flat_idx].masked_fill(
                ~self.arg_valid_mask.unsqueeze(0), float("-inf")
            )  # (B, 10, 19)
            if deterministic:
                arg_choices = arg_padded.argmax(dim=-1)  # (B, 10)
            else:
                arg_choices = torch.distributions.Categorical(logits=arg_padded).sample()  # (B, 10)

            # Zero inactive fields and slots past the block length
            in_block = i < block_len  # (B,) bool
            slot_active_masked = slot_active & in_block.unsqueeze(-1)  # (B, 13)
            raw_slot_fields = torch.cat([torch.stack([op_id, jp, sc], dim=-1), arg_choices], dim=-1)  # (B, 13)
            pred_fields[:, i, :] = raw_slot_fields * slot_active_masked.long()

            # 4. Append the decoded slot as the input token for slot i+1
            if (i + 1) < max_L_run:
                prev_emb = self.prev_action_embedder(
                    pred_fields[:, i : i + 1, :],
                    v_sel.unsqueeze(1),
                )  # (B, 1, d)
                next_tok = ctx_d.unsqueeze(1) + self.slot_pos_emb[i + 1 : i + 2].unsqueeze(0) + prev_emb
                seq_tokens = torch.cat([seq_tokens, next_tok], dim=1)

        return {"block_len": block_len, "fields": pred_fields}


# ---------------------------------------------------------------------------
# 7. Full model and loader
# ---------------------------------------------------------------------------
class OnePassRUAModel(nn.Module):
    """Qwen3.5-4B backbone + `SpatialHeatmap2DFrontend` pointer head + `ActionBlockMiniHead`."""

    def __init__(self, backbone: nn.Module, config: OnePassConfig) -> None:
        super().__init__()
        self.backbone = backbone
        self.config = config

        # Hidden size and special token IDs come from the backbone config
        bcfg = backbone.config
        self.config.vlm_hidden_size = int(bcfg.text_config.hidden_size)
        self.config.image_token_id = int(bcfg.image_token_id)
        self.config.vision_start_token_id = int(bcfg.vision_start_token_id)
        self.config.vision_end_token_id = int(bcfg.vision_end_token_id)

        self.pointer_head = SpatialHeatmap2DFrontend(self.config)
        self.mini_head = ActionBlockMiniHead(self.config)

        # Heads run in fp32 on the backbone's device
        dev = next(backbone.parameters()).device
        self.pointer_head.to(device=dev, dtype=HEAD_DTYPE)
        self.mini_head.to(device=dev, dtype=HEAD_DTYPE)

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
        One VLM prefill pass. Returns (in fp32):
          - `h_ctx`: `(B, 2560)` hidden state of the last non-padding prompt token
          - `V_agent`: `(B, 196, 2560)` current 448x448 agentview visual tokens
          - `V_wrist`: `(B, 196, 2560)` current 448x448 wrist visual tokens

        The current views are the last two vision spans in the prompt; any earlier spans are
        49-token (224x224) history views. Works with left or right padding.
        """
        # `Qwen3_5ForConditionalGeneration.model` is the backbone without `lm_head`.
        inner = self.backbone.model
        out = inner(**self._filter_backbone_inputs(inputs), use_cache=False)
        hidden = out.last_hidden_state  # (B, T, D_vlm)

        bsz, seq_len, _ = hidden.shape
        input_ids = inputs["input_ids"]
        attn_mask = inputs["attention_mask"]

        # 1. Hidden state of the last non-padding token
        pos_idx = torch.arange(seq_len, device=hidden.device).unsqueeze(0)
        last_idx = (attn_mask.long() * (pos_idx + 1)).argmax(dim=1)  # (B,)
        h_ctx = hidden[torch.arange(bsz, device=hidden.device), last_idx]  # (B, D_vlm)

        # 2. The two current 448x448 views (196 tokens each)
        n_tok = self.config.grid_hw * self.config.grid_hw  # 196
        vstart_id = self.config.vision_start_token_id
        vend_id = self.config.vision_end_token_id
        img_id = self.config.image_token_id

        v_agent_list: List[torch.Tensor] = []
        v_wrist_list: List[torch.Tensor] = []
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

        return (
            h_ctx.to(dtype=HEAD_DTYPE),
            v_agent.to(dtype=HEAD_DTYPE),
            v_wrist.to(dtype=HEAD_DTYPE),
        )


def load_onepass_policy(model: str, device: torch.device) -> Tuple[OnePassRUAModel, Any]:
    """
    Load the released OnePass-RUA checkpoint (e.g. `Argo-RUA/OnePass-RUA-4B-Preview`).

    `model` is a local directory or a Hugging Face Hub repo id. It holds the Qwen3.5 backbone
    (LoRA already merged), the processor files, and `onepass_heads.pt` with the pointer and
    action heads. Returns `(model in eval mode, processor)`.
    """
    from huggingface_hub import hf_hub_download
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    if os.path.isdir(model):
        heads_path = os.path.join(model, "onepass_heads.pt")
    else:
        heads_path = hf_hub_download(model, "onepass_heads.pt")
    ckpt = torch.load(heads_path, map_location="cpu", weights_only=True)
    sd: Dict[str, torch.Tensor] = ckpt["policy_state_dict"]
    args: Dict[str, Any] = ckpt["args"]

    processor = configure_qwen35_processor(AutoProcessor.from_pretrained(model))
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
        model,
        dtype=(torch.bfloat16 if device.type == "cuda" else torch.float32),
        device_map={"": str(device)},
    )
    cfg = OnePassConfig(
        max_block_len=int(args["max_slots"]),
        pointer_type=args["pointer_type"],
        decoder_type=args["decoder_type"],
    )
    policy = OnePassRUAModel(backbone=backbone, config=cfg)

    result = policy.load_state_dict(sd, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith("backbone.")]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"{heads_path} does not match the OnePass heads: "
            f"missing={missing}, unexpected={list(result.unexpected_keys)}"
        )
    policy.eval()
    return policy, processor
