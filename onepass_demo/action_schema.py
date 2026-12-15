"""
OnePass-RUA Action Vocabulary, Discrete Codebooks & 3D Geometry Utilities.

Design notes:
1. Compact 8-operation vocabulary WITHOUT `require_hold` as a policy action bit
   (System-0 deterministically enforces hold verification whenever a close precedes
   lift/transport slots, preventing reward hacking).
2. View-equivariant horizontal offset basis via Gram-Schmidt projection of image
   axes (+u_cam, -v_cam) onto the world horizontal plane (well-conditioned even
   for downward-facing wrist cameras) + optional world-frame offset comparison.
3. Foreground near-percentile depth filter (20-30th percentile after rejecting
   background jumps in a 5x5 window) to protect thin rims / drawer handles from
   median-filter background bleed.
4. Patch (14x14) + within-patch 8x8 subcell quantization/dequantization matching
   Qwen3.5-4B (448x448, patch_size=16, spatial_merge_size=2 -> 14x14 grid,
   effective 112x112 subcell resolution = 4.0 px/subcell).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Action Vocabulary & Discrete Codebooks
# ---------------------------------------------------------------------------
OPERATIONS = (
    "MOVE_TO_ANCHOR",  # 0: visual pointer + 3D offset + orientation + path/contact
    "MOVE_DELTA",      # 1: relative local delta move along axis / tool frame
    "GRIPPER",         # 2: open / close / target opening (NO policy require_hold!)
    "LOOK_AT",         # 3: actively aim wrist camera toward pointed target
    "GUARDED_PUSH",    # 4: contact-compliant push/press from anchor along axis
    "ROTATE_WRIST",    # 5: wrist yaw/roll delta rotation
    "RETRACT",         # 6: safe vertical retreat / home
    "TERMINATE",       # 7: explicit completion declaration
)
OP_TO_ID = {op: idx for idx, op in enumerate(OPERATIONS)}

# Discretized 3D offset codebooks (meters) relative to visible surface anchor p_surf
# Horizontal offsets: +/- 12 cm with 1 cm granularity up to +/- 6 cm (covers 5 cm bowl radius exactly!)
DX_BINS_M = (-0.12, -0.09, -0.075, -0.06, -0.05, -0.04, -0.03, -0.02, -0.01, 0.0,
             0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.09, 0.12)
DY_BINS_M = DX_BINS_M
# Vertical offsets relative to surface anchor (gravity +z up):
# negative = dip below rim/top surface into grasp depth; positive = pre-grasp / hover clearance
DZ_BINS_M = (-0.06, -0.045, -0.035, -0.025, -0.015, -0.008, 0.0,
             0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.24)

# MOVE_DELTA signed distance codebook (meters)
DELTA_DIST_BINS_M = (
    -0.20, -0.15, -0.12, -0.09, -0.07, -0.05, -0.035, -0.02, -0.01,
    0.01, 0.02, 0.035, 0.05, 0.07, 0.09, 0.12, 0.15, 0.20,
)
DELTA_AXES = ("world_x", "world_y", "world_z", "cam_u", "cam_v")

# Orientation bins: (name, roll_rad, pitch_rad, yaw_rad) in robot base frame
# In LIBERO Panda base frame, straight-down top grasp has roll~pi, pitch~0, yaw in {-pi/2, 0, pi/2, ...}
# Yaw is quantized every 30 deg for top-down grasps plus tilted/side approach presets
TOP_YAW_DEG = (-90, -60, -30, 0, 30, 60, 90, 120, 150, 180)
ORIENTATION_PRESETS = (
    ("keep", None),
    *[("top_yaw_" + str(y), (math.pi, 0.0, math.radians(y))) for y in TOP_YAW_DEG],
    ("tilt_front_30", (math.pi - math.radians(30), 0.0, 0.0)),
    ("tilt_back_30", (math.pi + math.radians(30), 0.0, 0.0)),
    ("tilt_left_30", (math.pi, math.radians(30), 0.0)),
    ("tilt_right_30", (math.pi, -math.radians(30), 0.0)),
)
# Suite-specific articulated-drawer override: on `libero_goal`, bin 11 (`tilt_front_30` in Spatial,
# unused by all 10 top-down Spatial tasks) maps to an 80-deg horizontal front-grasp preset so
# articulated drawer handles are grasped cleanly while keeping vocab size = 15 (100% checkpoint-compatible).
GOAL_ORIENTATION_OVERRIDES = {
    11: ("tilt_front_80", (math.pi - math.radians(80), 0.0, 0.0)),
}


def resolve_orientation_rpy(orient_bin: int, suite: str = "libero_spatial") -> Optional[Tuple[float, float, float]]:
    idx = int(orient_bin)
    if suite == "libero_goal" and idx in GOAL_ORIENTATION_OVERRIDES:
        return GOAL_ORIENTATION_OVERRIDES[idx][1]
    return ORIENTATION_PRESETS[idx][1]

GRIPPER_CMDS = ("open", "close")
CONTACT_MODES = ("free", "guarded")
RETRACT_Z_BINS_M = (0.06, 0.10, 0.14, 0.18)
ROTATE_DEG_BINS = (-90, -60, -45, -30, -15, 15, 30, 45, 60, 90)


def quantize_to_bin(val: float, bins: Tuple[float, ...]) -> Tuple[int, float]:
    arr = np.asarray(bins, dtype=np.float64)
    idx = int(np.argmin(np.abs(arr - float(val))))
    return idx, float(arr[idx])


# ---------------------------------------------------------------------------
# 2. Patch + 8x8 Subcell Pointer Quantization (Matches Qwen3.5-4B 448x448)
# ---------------------------------------------------------------------------
@dataclass
class PointerGridSpec:
    image_size: int = 448
    patch_size: int = 16
    spatial_merge: int = 2
    subcells: int = 8

    @property
    def grid_hw(self) -> int:
        assert self.image_size % (self.patch_size * self.spatial_merge) == 0
        return self.image_size // (self.patch_size * self.spatial_merge)

    def encode_pixel(self, u: float, v: float) -> Tuple[int, int, int, int]:
        """Encode pixel (u=col, v=row) in [0, W) into (patch_r, patch_c, sub_r, sub_c)."""
        g = self.grid_hw
        s = self.subcells
        total = g * s  # 14 * 8 = 112
        uc = max(0, min(total - 1, int(math.floor(u * total / self.image_size))))
        vc = max(0, min(total - 1, int(math.floor(v * total / self.image_size))))
        return vc // s, uc // s, vc % s, uc % s

    def decode_pixel(self, patch_r: int, patch_c: int, sub_r: int, sub_c: int) -> Tuple[float, float]:
        """Decode (patch_r, patch_c, sub_r, sub_c) back to subcell-center pixel (u, v)."""
        g = self.grid_hw
        s = self.subcells
        total = g * s
        u = (patch_c * s + sub_c + 0.5) * (self.image_size / total)
        v = (patch_r * s + sub_r + 0.5) * (self.image_size / total)
        return float(u), float(v)


# ---------------------------------------------------------------------------
# 3. Camera Projection, Metric Depth Unprojection & View-Equivariant Basis
# ---------------------------------------------------------------------------
@dataclass
class CameraSnapshot:
    name: str
    width: int
    height: int
    rgb: np.ndarray          # (H, W, 3) uint8, upright (flipped from OpenGL)
    depth_m: np.ndarray      # (H, W) float32 metric depth in meters, upright
    cam_pos: np.ndarray      # (3,) world position
    cam_rot: np.ndarray      # (3, 3) camera-to-world rotation (OpenGL: +x right, +y up, -z forward)
    fovy_deg: float
    seg_instance: Optional[np.ndarray] = None  # optional (for oracle Step 0 only!)

    @property
    def focal_px(self) -> float:
        return 0.5 * self.height / math.tan(math.radians(self.fovy_deg) / 2.0)

    def project_world_to_pixel(self, pt_world: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """Project world 3D point -> upright image (u=col, v=row, depth_m)."""
        rel = np.asarray(pt_world, dtype=np.float64) - self.cam_pos
        cam_pt = self.cam_rot.T @ rel
        depth = float(-cam_pt[2])  # OpenGL camera looks along -z
        if depth <= 1e-4:
            return None
        f = self.focal_px
        u = 0.5 * self.width + f * (cam_pt[0] / depth)
        v = 0.5 * self.height - f * (cam_pt[1] / depth)
        return float(u), float(v), depth

    def unproject_pixel_to_world(self, u: float, v: float, depth_m: float) -> np.ndarray:
        """Unproject upright image pixel (u, v) + metric depth -> world 3D point."""
        f = self.focal_px
        cx = (u - 0.5 * self.width) * depth_m / f
        cy = (0.5 * self.height - v) * depth_m / f
        cz = -depth_m
        return self.cam_pos + self.cam_rot @ np.array([cx, cy, cz], dtype=np.float64)

    def horizontal_basis(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        View-equivariant horizontal basis via Gram-Schmidt projection of image axes
        (+u_cam = cam_rot[:,0], -v_cam = -cam_rot[:,1]) onto the world horizontal plane (z=0).
        Well-conditioned for BOTH angled agentview and vertically downward wrist cameras!
        """
        u_world = self.cam_rot[:, 0].copy()  # image right in world
        u_world[2] = 0.0
        nu = np.linalg.norm(u_world)
        if nu < 1e-6:
            u_world = np.array([1.0, 0.0, 0.0])
        else:
            u_world /= nu

        # -v_cam corresponds to "up in image" = +y_cam = cam_rot[:, 1]
        v_up_world = self.cam_rot[:, 1].copy()
        v_up_world[2] = 0.0
        # Gram-Schmidt orthogonalize against u_world
        v_up_world = v_up_world - np.dot(v_up_world, u_world) * u_world
        nv = np.linalg.norm(v_up_world)
        if nv < 1e-6:
            # Fallback: z_world x u_world
            v_up_world = np.cross(np.array([0.0, 0.0, 1.0]), u_world)
        else:
            v_up_world /= nv
        return u_world, v_up_world


def gl_depth_to_metric_m(sim: Any, depth_buf: np.ndarray) -> np.ndarray:
    """Convert MuJoCo OpenGL normalized depth buffer [0, 1] -> true metric depth (meters)."""
    extent = float(sim.model.stat.extent)
    near = float(sim.model.vis.map.znear) * extent
    far = float(sim.model.vis.map.zfar) * extent
    d = np.squeeze(depth_buf).astype(np.float64)
    # Standard robosuite/MuJoCo formula: z = near / (1 - d * (1 - near / far))
    denom = np.clip(1.0 - d * (1.0 - near / far), 1e-7, None)
    return (near / denom).astype(np.float32)


def sample_foreground_depth(
    depth_m: np.ndarray,
    u: float,
    v: float,
    radius: int = 2,
    percentile: float = 25.0,
    jump_reject_m: float = 0.08,
) -> Tuple[float, Dict[str, float]]:
    """
    Foreground near-percentile depth filter in a (2*radius+1)^2 window (default 5x5).
    Rejects background depth jumps (> jump_reject_m behind the local near mode) so thin
    rims and drawer handles are not averaged/medianed into the background table.
    """
    H, W = depth_m.shape
    ui = int(round(max(0, min(W - 1, u))))
    vi = int(round(max(0, min(H - 1, v))))
    r0, r1 = max(0, vi - radius), min(H, vi + radius + 1)
    c0, c1 = max(0, ui - radius), min(W, ui + radius + 1)
    patch = depth_m[r0:r1, c0:c1].reshape(-1)
    valid = patch[np.isfinite(patch) & (patch > 0.02) & (patch < 5.0)]
    if valid.size == 0:
        return float(depth_m[vi, ui]), {"valid_n": 0, "spread_m": 0.0, "center_m": float(depth_m[vi, ui])}

    near_anchor = float(np.percentile(valid, 15.0))
    fg = valid[valid <= near_anchor + jump_reject_m]
    if fg.size == 0:
        fg = valid
    d_fg = float(np.percentile(fg, percentile))
    return d_fg, {
        "valid_n": int(valid.size),
        "fg_n": int(fg.size),
        "center_m": float(depth_m[vi, ui]),
        "median_m": float(np.median(valid)),
        "fg_p25_m": d_fg,
        "spread_m": float(np.max(valid) - np.min(valid)),
    }


def capture_camera_snapshot(sim: Any, obs: Dict[str, Any], cam_name: str) -> CameraSnapshot:
    """Bind RGB, upright metric depth, and camera extrinsics at the exact same instant."""
    rgb_key = f"{cam_name}_image"
    depth_key = f"{cam_name}_depth"
    seg_key = f"{cam_name}_segmentation_instance"

    # MuJoCo offscreen render is vertically flipped relative to standard upright image coords
    rgb = np.flipud(obs[rgb_key]).copy()
    depth_buf = np.flipud(obs[depth_key]).copy()
    depth_m = gl_depth_to_metric_m(sim, depth_buf)
    seg = np.flipud(obs[seg_key]).copy() if seg_key in obs else None

    cid = sim.model.camera_name2id(cam_name)
    cam_pos = sim.data.cam_xpos[cid].copy()
    cam_rot = sim.data.cam_xmat[cid].reshape(3, 3).copy()
    fovy = float(sim.model.cam_fovy[cid])
    H, W = rgb.shape[:2]
    return CameraSnapshot(
        name=cam_name,
        width=W,
        height=H,
        rgb=rgb,
        depth_m=depth_m,
        cam_pos=cam_pos,
        cam_rot=cam_rot,
        fovy_deg=fovy,
        seg_instance=seg,
    )


@dataclass
class ActionSlot:
    op: str
    cam: Optional[str] = None
    patch_rc: Optional[Tuple[int, int]] = None
    subcell_rc: Optional[Tuple[int, int]] = None
    offset_frame: str = "cam_horiz"  # "cam_horiz" (view-equivariant) or "world"
    dx_bin: int = 9                  # 0.0 m
    dy_bin: int = 9                  # 0.0 m
    dz_bin: int = 6                  # 0.0 m
    orient_bin: int = 0              # "keep"
    axis: str = "world_z"
    dist_bin: int = 9                # +0.01 m
    gripper_cmd: str = "open"
    contact_mode: str = "free"
    retract_z_bin: int = 1           # 0.10 m
    rot_deg_bin: int = 5             # +15 deg


@dataclass
class SlotReceipt:
    slot_idx: int
    op: str
    executed: bool
    guard_triggered: bool
    guard_reason: str  # "ok" | "precheck_workspace" | "precheck_table" | "precheck_depth" | "stalled" | "empty_grasp" | "budget" | "done"
    native_steps: int
    pos_err_cm: float
    end_eef_world: List[float] = field(default_factory=list)
    end_grip_cm: float = 0.0
    grip_empty_shut: bool = False
    target_world: Optional[List[float]] = None
    depth_diag: Optional[Dict[str, float]] = None
