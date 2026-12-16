"""
System-0: compiles OnePass action slots into PEAR MotionController targets on a LIBERO scene.

- Pointer slots are unprojected through the 448x448 RGB-D snapshot of the chosen camera; the precheck
  uses only the workspace bounds, table height, arm reach and the depth range (no simulator object state).
- Block execution, with the empty-grasp and stall guards, lives in `sim_worker.execute_block_streaming`.
- MuJoCo offscreen rendering is skipped during physics steps (`_no_render`) and done once per block.
"""
from __future__ import annotations

import functools
import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from onepass_demo.action_schema import (
    ActionSlot,
    CameraSnapshot,
    DELTA_DIST_BINS_M,
    DX_BINS_M,
    DY_BINS_M,
    DZ_BINS_M,
    PointerGridSpec,
    RETRACT_Z_BINS_M,
    ROTATE_DEG_BINS,
    capture_camera_snapshot,
    resolve_orientation_rpy,
    sample_foreground_depth,
)

# per-episode native step budget
MAX_STEP_N_BY_SUITE = {
    "libero_spatial": 220,
    "libero_goal": 300,
}


@contextmanager
def _permissive_torch_load():
    """LIBERO's init-state files need torch.load(weights_only=False)."""
    orig = torch.load

    @functools.wraps(orig)
    def load(*a, **k):
        k.setdefault("weights_only", False)
        return orig(*a, **k)

    torch.load = load
    try:
        yield
    finally:
        torch.load = orig


@dataclass
class GuardConfig:
    # Non-privileged workspace limits in world coordinates (LIBERO Panda table setup)
    x_bounds_m: Tuple[float, float] = (-0.55, 0.35)
    y_bounds_m: Tuple[float, float] = (-0.50, 0.50)
    z_table_min_m: float = 0.902       # static table top is 0.900 m; fingertip is ~1.1 cm below eef_pos
    z_max_m: float = 1.48
    max_shoulder_reach_m: float = 0.96 # Panda shoulder-to-eef reach envelope
    shoulder_z_offset_m: float = 0.333 # Panda joint-1/shoulder height above robot0_base
    # Valid metric depth range for RGB-D unprojection
    min_depth_m: float = 0.05
    max_depth_m: float = 2.80
    # Depth filter mode for unprojection: "fg_p25" | "median" | "center"
    depth_mode: str = "fg_p25"
    depth_window_radius: int = 2
    depth_fg_percentile: float = 25.0
    depth_jump_reject_m: float = 0.08
    # Deterministic post-close hold guard (empty Panda close is ~0.400 cm; thin bowl rim is ~0.61-0.91 cm)
    empty_grasp_thresh_cm: float = 0.48
    # Mid-motion stall guard threshold (triggers only when blocked significantly short of target)
    stall_err_thresh_cm: float = 2.5


class LiberoSystem0Env:
    """
    LIBERO wrapper with deterministic System-0 block compilation, physical guards,
    bound 448x448 RGB-D camera snapshots, and fast render-skipping during motion.
    """

    CAMERAS = ("agentview", "robot0_eye_in_hand")
    STABILIZATION_STEP_N = 10
    STABILIZATION_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
    _bench_cache: Dict[str, Any] = {}

    def __init__(
        self,
        suite: str = "libero_spatial",
        task_id: int = 0,
        trial_id: int = 0,
        image_size: int = 448,
        guard_cfg: Optional[GuardConfig] = None,
        seed: int = 7,
    ) -> None:
        self.suite = suite
        self.task_id = int(task_id)
        self.trial_id = int(trial_id)
        self.benchmark_name = suite
        self.image_size = int(image_size)
        self.guard_cfg = guard_cfg or GuardConfig()
        self.seed = int(seed)
        self.grid_spec = PointerGridSpec(image_size=self.image_size)
        self.max_steps = MAX_STEP_N_BY_SUITE[suite]

        self.scene: Any = None
        self.obs: Optional[Dict[str, Any]] = None
        self.snapshots: Dict[str, CameraSnapshot] = {}
        self.native_steps: int = 0
        self.done: bool = False
        self.success: bool = False
        self.instruction: str = ""
        self._render_cache: Dict[Tuple[int, int, bool, bool], Any] = {}

    @classmethod
    def _get_benchmark(cls, benchmark_name: str):
        from libero.libero.benchmark import get_benchmark_dict

        if benchmark_name not in cls._bench_cache:
            cls._bench_cache[benchmark_name] = get_benchmark_dict()[benchmark_name]()
        return cls._bench_cache[benchmark_name]

    def _noop_render(
        self,
        width=None,
        height=None,
        *,
        camera_name=None,
        depth=False,
        mode="offscreen",
        device_id=-1,
        segmentation=False,
    ):
        h, w = int(height or 1), int(width or 1)
        key = (h, w, bool(depth), bool(segmentation))
        if key not in self._render_cache:
            if segmentation:
                self._render_cache[key] = np.zeros((h, w, 2), dtype=np.int32)
            else:
                rgb = np.zeros((h, w, 3), dtype=np.uint8)
                self._render_cache[key] = (rgb, np.zeros((h, w), dtype=np.float32)) if depth else rgb
        return self._render_cache[key]

    @contextmanager
    def _no_render(self):
        sim = self.scene.sim
        orig_render = sim.render
        sim.render = self._noop_render
        try:
            yield
        finally:
            sim.render = orig_render

    def reset(self) -> Dict[str, CameraSnapshot]:
        from libero.libero.envs import OffScreenRenderEnv

        b = self._get_benchmark(self.benchmark_name)
        bddl = b.get_task_bddl_file_path(self.task_id)
        with _permissive_torch_load():
            init_state = b.get_task_init_states(self.task_id)[self.trial_id]

        self.instruction = str(b.get_task(self.task_id).language)

        if self.scene is not None:
            self.scene.close()
        self.scene = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=self.image_size,
            camera_widths=self.image_size,
            camera_depths=True,
            hard_reset=False,
        )
        self.scene.seed(self.seed)
        self.scene.reset()
        self.scene.set_init_state(init_state)

        with self._no_render():
            for _ in range(self.STABILIZATION_STEP_N - 1):
                self.scene.step(self.STABILIZATION_ACTION)
        self.obs, _, _, _ = self.scene.step(self.STABILIZATION_ACTION)
        self.native_steps = 0
        self.max_steps = MAX_STEP_N_BY_SUITE[self.suite]
        self.done = False
        self.success = False
        self._refresh_snapshots()
        return self.snapshots

    def apply_goal_object_swap(self) -> Dict[str, Any]:
        """
        Swap the XY positions (keeping each object's Z and orientation) of the LIBERO-Goal movable objects
        bowl <-> plate and wine bottle <-> cream cheese; fixtures (cabinet, stove, wine rack) stay. Then settle the
        scene with a few zero-motion steps and refresh the snapshots. Works mid-episode: the step count is kept,
        only the done/success flags are cleared because the layout changed.
        """
        sim = self.scene.sim
        pairs = [
            ("akita_black_bowl_1_joint0", "plate_1_joint0"),
            ("wine_bottle_1_joint0", "cream_cheese_1_joint0"),
        ]
        swapped = {}
        jnames = set(sim.model.joint_names)
        for j1, j2 in pairs:
            if j1 in jnames and j2 in jnames:
                a1 = sim.model.get_joint_qpos_addr(j1)
                a2 = sim.model.get_joint_qpos_addr(j2)
                if isinstance(a1, tuple) and isinstance(a2, tuple) and (a1[1] - a1[0]) == 7 and (a2[1] - a2[0]) == 7:
                    p1 = sim.data.qpos[a1[0] : a1[0] + 2].copy()
                    p2 = sim.data.qpos[a2[0] : a2[0] + 2].copy()
                    sim.data.qpos[a1[0] : a1[0] + 2] = p2
                    sim.data.qpos[a2[0] : a2[0] + 2] = p1
                    swapped[f"{j1}<->{j2}"] = [p1.tolist(), p2.tolist()]
        sim.data.qvel[:] = 0.0
        sim.forward()
        with self._no_render():
            for _ in range(self.STABILIZATION_STEP_N - 1):
                self.scene.step(self.STABILIZATION_ACTION)
        self.obs, _, _, _ = self.scene.step(self.STABILIZATION_ACTION)
        self.done = False
        self.success = False
        self._refresh_snapshots()
        return swapped

    def close(self) -> None:
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    def _refresh_snapshots(self) -> None:
        self.snapshots = {
            cam: capture_camera_snapshot(self.scene.sim, self.obs, cam)
            for cam in self.CAMERAS
        }

    def get_proprio(self) -> Dict[str, Any]:
        from onepass_demo.pear_protocol.motion_controller import MotionController

        eef_pos, eef_quat, gap = MotionController._tool(self.obs)
        mq = MotionController._measured_quantities(self.scene, self.obs)
        return {
            "eef_world": eef_pos.tolist(),
            "eef_quat": eef_quat.tolist(),
            "grip_cm": float(gap * 100.0),
            "base_rpy": [float(mq["roll"]), float(mq["pitch"]), float(mq["yaw"])],
        }

    # ------------------------------------------------------------------
    # System-0 Slot Compilation & Non-Privileged Precheck
    # ------------------------------------------------------------------
    def _sample_depth_by_mode(self, snap: CameraSnapshot, u: float, v: float) -> Tuple[float, Dict[str, float]]:
        cfg = self.guard_cfg
        d_fg, diag = sample_foreground_depth(
            snap.depth_m,
            u,
            v,
            radius=cfg.depth_window_radius,
            percentile=cfg.depth_fg_percentile,
            jump_reject_m=cfg.depth_jump_reject_m,
        )
        if cfg.depth_mode == "fg_p25":
            return d_fg, diag
        if cfg.depth_mode == "median":
            return float(diag.get("median_m", d_fg)), diag
        if cfg.depth_mode == "center":
            return float(diag.get("center_m", d_fg)), diag
        raise ValueError(f"Unknown depth_mode: {cfg.depth_mode}")

    def _precheck_target_world(self, target_w: np.ndarray) -> Optional[str]:
        """Non-privileged geometric safety check (workspace bounds + table clearance + arm reach)."""
        cfg = self.guard_cfg
        from onepass_demo.pear_protocol.motion_controller import MotionController

        if not np.all(np.isfinite(target_w)):
            return "precheck_nan"
        x, y, z = float(target_w[0]), float(target_w[1]), float(target_w[2])
        if z < cfg.z_table_min_m:
            return "precheck_table"
        if not (cfg.x_bounds_m[0] <= x <= cfg.x_bounds_m[1] and cfg.y_bounds_m[0] <= y <= cfg.y_bounds_m[1] and z <= cfg.z_max_m):
            return "precheck_workspace"
        base_pos, _ = MotionController._base(self.scene)
        shoulder = base_pos + np.array([0.0, 0.0, cfg.shoulder_z_offset_m], dtype=np.float64)
        if float(np.linalg.norm(target_w - shoulder)) > cfg.max_shoulder_reach_m:
            return "precheck_reach"
        return None

    def _compile_slot(
        self,
        slot: ActionSlot,
        snapshots: Dict[str, CameraSnapshot],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[np.ndarray], Optional[Dict[str, float]], Optional[str]]:
        """
        Compile an ActionSlot into a PEAR MotionController action dict + target world position.
        Returns (mc_action, target_world, depth_diag, precheck_error_reason).
        """
        from onepass_demo.pear_protocol.motion_controller import MotionController

        base_pos, base_rot = MotionController._base(self.scene)
        mq = MotionController._measured_quantities(self.scene, self.obs)
        cur_pos_w, _, _ = MotionController._tool(self.obs)
        cur_rpy = np.array([mq["roll"], mq["pitch"], mq["yaw"]], dtype=np.float64)

        def _delta_rpy(target_rpy: Optional[Tuple[float, float, float]]) -> np.ndarray:
            if target_rpy is None:
                return np.zeros(3, dtype=np.float64)
            drpy = np.array(target_rpy, dtype=np.float64) - cur_rpy
            # Wrap angle difference to [-pi, pi]
            return (drpy + math.pi) % (2.0 * math.pi) - math.pi

        def _make_action(
            target_w: np.ndarray,
            target_rpy: Optional[Tuple[float, float, float]] = None,
            grip_width_delta_cm: float = 0.0,
        ) -> Dict[str, Any]:
            cur_base = np.array([mq["x"], mq["y"], mq["z"]], dtype=np.float64) / 100.0
            tgt_base = base_rot.T @ (target_w - base_pos)
            dpos_cm = (tgt_base - cur_base) * 100.0
            drpy = _delta_rpy(target_rpy)
            return {
                "arm": {
                    "x": float(dpos_cm[0]),
                    "y": float(dpos_cm[1]),
                    "z": float(dpos_cm[2]),
                    "roll": float(drpy[0]),
                    "pitch": float(drpy[1]),
                    "yaw": float(drpy[2]),
                },
                "gripper": {"width": float(grip_width_delta_cm)},
            }

        op = slot.op
        if op == "TERMINATE":
            return None, None, None, None

        if op == "GRIPPER":
            w_delta = -8.0 if slot.gripper_cmd == "close" else 8.0
            act = _make_action(cur_pos_w, None, grip_width_delta_cm=w_delta)
            return act, cur_pos_w.copy(), None, None

        if op == "RETRACT":
            dz = RETRACT_Z_BINS_M[slot.retract_z_bin]
            target_w = cur_pos_w + np.array([0.0, 0.0, dz], dtype=np.float64)
            target_w[2] = min(target_w[2], self.guard_cfg.z_max_m - 0.01)
            err = self._precheck_target_world(target_w)
            if err is not None:
                return None, target_w, None, err
            return _make_action(target_w, None, 0.0), target_w, None, None

        if op == "ROTATE_WRIST":
            dyaw = math.radians(ROTATE_DEG_BINS[slot.rot_deg_bin])
            target_rpy = (float(cur_rpy[0]), float(cur_rpy[1]), float(cur_rpy[2] + dyaw))
            return _make_action(cur_pos_w, target_rpy, 0.0), cur_pos_w.copy(), None, None

        if op == "MOVE_DELTA":
            dist = DELTA_DIST_BINS_M[slot.dist_bin]
            axis = slot.axis
            if axis == "world_x":
                vec = np.array([1.0, 0.0, 0.0])
            elif axis == "world_y":
                vec = np.array([0.0, 1.0, 0.0])
            elif axis == "world_z":
                vec = np.array([0.0, 0.0, 1.0])
            elif axis in ("cam_u", "cam_v"):
                cam_name = slot.cam or "agentview"
                u_hat, v_hat = snapshots[cam_name].horizontal_basis()
                vec = u_hat if axis == "cam_u" else v_hat
            else:
                return None, None, None, "precheck_axis"
            target_w = cur_pos_w + dist * vec
            err = self._precheck_target_world(target_w)
            if err is not None:
                return None, target_w, None, err
            return _make_action(target_w, None, 0.0), target_w, None, None

        if op in ("MOVE_TO_ANCHOR", "LOOK_AT", "GUARDED_PUSH"):
            cam_name = slot.cam or "agentview"
            if cam_name not in snapshots:
                return None, None, None, "precheck_cam"
            if slot.patch_rc is None or slot.subcell_rc is None:
                return None, None, None, "precheck_pointer"
            snap = snapshots[cam_name]
            u, v = self.grid_spec.decode_pixel(
                slot.patch_rc[0], slot.patch_rc[1], slot.subcell_rc[0], slot.subcell_rc[1]
            )
            depth_m, diag = self._sample_depth_by_mode(snap, u, v)
            if not np.isfinite(depth_m) or not (self.guard_cfg.min_depth_m <= depth_m <= self.guard_cfg.max_depth_m):
                return None, None, diag, "precheck_depth"

            p_surf = snap.unproject_pixel_to_world(u, v, depth_m)
            dx = DX_BINS_M[slot.dx_bin]
            dy = DY_BINS_M[slot.dy_bin]
            dz = DZ_BINS_M[slot.dz_bin]

            if op == "LOOK_AT":
                # Hover 22 cm above pointed surface for unobstructed wrist close-up
                target_w = p_surf + np.array([0.0, 0.0, 0.22], dtype=np.float64)
                target_rpy = None
            elif slot.offset_frame == "cam_horiz":
                u_hat, v_hat = snap.horizontal_basis()
                target_w = p_surf + dx * u_hat + dy * v_hat + dz * np.array([0.0, 0.0, 1.0])
                target_rpy = resolve_orientation_rpy(slot.orient_bin, self.suite)
            elif slot.offset_frame == "world":
                target_w = p_surf + np.array([dx, dy, dz], dtype=np.float64)
                target_rpy = resolve_orientation_rpy(slot.orient_bin, self.suite)
            else:
                return None, None, diag, "precheck_frame"

            err = self._precheck_target_world(target_w)
            if err is not None:
                return None, target_w, diag, err
            return _make_action(target_w, target_rpy, 0.0), target_w, diag, None

        return None, None, None, "precheck_op"
