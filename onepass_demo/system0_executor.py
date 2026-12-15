"""
OnePass-RUA Deterministic System-0 Action-Block Compiler & Physical Guard Executor.

Key invariants:
1. ZERO privileged simulator truth in precheck or guard checks:
   - Precheck uses only calibrated workspace reach/bounds, static table height clearance,
     and valid metric depth range from the bound RGB-D CameraSnapshot.
   - Hold guard uses only proprioceptive gripper finger gap after GRIPPER(close).
2. NO `require_hold` policy action bit:
   - System-0 deterministically verifies gripper hold whenever GRIPPER(close) precedes
     subsequent motion/lift/transport slots in the same block, preventing RL reward hacking.
   - Independently logs `grip_empty_shut` on EVERY close operation.
3. Exact guard-interrupted prefix semantics:
   - If slot `m` (1-indexed) triggers a precheck rejection OR execution guard (stalled /
     empty_grasp / budget / done), slots `m+1 .. L` are NEVER executed.
   - `effective_prefix_m` includes the rejected/interrupted slot `m` (since it caused the
     interrupt), guaranteeing exact tail-invariance of environment transition & receipts.
4. Fast snapshot rendering:
   - Skips MuJoCo offscreen rendering during intermediate OSC/MotionController physics steps
     and renders 448x448 RGB-D strictly at block decision boundaries.
"""
from __future__ import annotations

import functools
import math
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from onepass_demo.action_schema import (
    ActionSlot,
    CameraSnapshot,
    DELTA_AXES,
    DELTA_DIST_BINS_M,
    DX_BINS_M,
    DY_BINS_M,
    DZ_BINS_M,
    ORIENTATION_PRESETS,
    PointerGridSpec,
    RETRACT_Z_BINS_M,
    ROTATE_DEG_BINS,
    SlotReceipt,
    capture_camera_snapshot,
    resolve_orientation_rpy,
    sample_foreground_depth,
)

MAX_STEP_N_BY_SUITE = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def _ensure_libero_paths() -> None:
    sim_dir = os.path.expanduser("~/sim")
    os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(sim_dir, "libero_config"))
    libero_repo = os.environ.get("LIBERO_REPO", os.path.join(sim_dir, "LIBERO"))
    for p in (libero_repo, sim_dir):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


@contextmanager
def _permissive_torch_load():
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


@dataclass
class BlockResult:
    effective_prefix_m: int            # 1-indexed count of processed slots including precheck-rejected / interrupted slot
    requested_len: int
    guard_triggered: bool
    guard_reason: str                  # "ok" | "done" | "terminated" | "budget" | "precheck_*" | "stalled" | "empty_grasp"
    terminated_by_policy: bool
    done: bool
    success: bool
    total_native_steps: int
    block_native_steps: int
    receipts: List[SlotReceipt] = field(default_factory=list)
    physics_sec: float = 0.0
    render_sec: float = 0.0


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
        perturbation: str = "none",
        image_size: int = 448,
        with_segmentation: bool = False,
        guard_cfg: Optional[GuardConfig] = None,
        seed: int = 7,
    ) -> None:
        _ensure_libero_paths()
        self.suite = suite
        self.task_id = int(task_id)
        self.trial_id = int(trial_id)
        self.perturbation = perturbation
        self.benchmark_name = suite if perturbation == "none" else f"{suite}_{perturbation}"
        self.image_size = int(image_size)
        self.with_segmentation = bool(with_segmentation)
        self.guard_cfg = guard_cfg or GuardConfig()
        self.seed = int(seed)
        self.grid_spec = PointerGridSpec(image_size=self.image_size)
        self.max_steps = MAX_STEP_N_BY_SUITE[suite]

        self.scene: Any = None
        self.obs: Optional[Dict[str, Any]] = None
        self.snapshots: Dict[str, CameraSnapshot] = {}
        self.native_steps: int = 0
        self.native_action_history: List[List[float]] = []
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
        from libero.libero.envs.bddl_utils import get_problem_info

        b = self._get_benchmark(self.benchmark_name)
        bddl = b.get_task_bddl_file_path(self.task_id)
        with _permissive_torch_load():
            init_state = b.get_task_init_states(self.task_id)[self.trial_id]

        if self.perturbation in ("lan", "task"):
            self.instruction = str(get_problem_info(bddl)["language_instruction"])
        else:
            self.instruction = str(b.get_task(self.task_id).language)

        if self.scene is not None:
            self.scene.close()
        kwargs: Dict[str, Any] = dict(
            bddl_file_name=bddl,
            camera_heights=self.image_size,
            camera_widths=self.image_size,
            camera_depths=True,
            hard_reset=False,
        )
        if self.with_segmentation:
            kwargs["camera_segmentations"] = "instance"

        self.scene = OffScreenRenderEnv(**kwargs)
        self.scene.seed(self.seed)
        self.scene.reset()
        self.scene.set_init_state(init_state)

        with self._no_render():
            for _ in range(self.STABILIZATION_STEP_N - 1):
                self.scene.step(self.STABILIZATION_ACTION)
        self.obs, _, _, _ = self.scene.step(self.STABILIZATION_ACTION)
        self.native_steps = 0
        self.native_action_history = []
        self.done = False
        self.success = False
        self._refresh_snapshots()
        return self.snapshots

    def reset_and_replay(self, native_actions: List[List[float]]) -> Dict[str, CameraSnapshot]:
        """
        Bit-for-bit exact state restoration (0.0 diff across MuJoCo qpos/qvel/warmstart,
        OSC controller buffers, and gripper actuators) via deterministic reset + fast
        render-skipped native action replay. Ideal for bifurcation & tail-invariance tests.
        """
        self.reset()
        if native_actions:
            with self._no_render():
                for act in native_actions:
                    self.obs, _, done, _ = self.scene.step(np.asarray(act, dtype=np.float64))
                    self.native_action_history.append(list(act))
                    self.native_steps += 1
                    if done:
                        self.done = True
                        self.success = bool(self.scene.check_success())
                        break
            if not self.done:
                self.obs = self.scene.env._get_observations(force_update=True)
                self._refresh_snapshots()
        return self.snapshots

    def apply_goal_object_swap(self) -> Dict[str, Any]:
        """
        Controlled spatial layout rearrangement (`goal_swap`) for LIBERO-Goal OOD evaluation!
        Deterministically swaps XY positions (preserving each object's resting Z & orientation!)
        of the 4 movable tabletop objects (`akita_black_bowl`, `plate`, `wine_bottle`, `cream_cheese`)
        while keeping fixed fixtures (cabinet, stove, wine_rack) intact, then stabilizes with
        standard zero-action physics steps and refreshes RGB-D snapshots.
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
        self.native_steps = 0
        self.native_action_history = []
        self.done = False
        self.success = False
        self._refresh_snapshots()
        return swapped

    def close(self) -> None:
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    def get_sim_state(self) -> Dict[str, Any]:
        """Snapshot exact MuJoCo + robosuite controller/gripper state for bit-exact bifurcation."""
        sim = self.scene.sim
        robot = self.scene.robots[0]
        ctrl = robot.controller
        ctrl_state = {}
        for k, val in ctrl.__dict__.items():
            if isinstance(val, np.ndarray):
                ctrl_state[k] = val.copy()
            elif isinstance(val, (int, float, bool, str)) or val is None:
                ctrl_state[k] = val
        return {
            "flattened": sim.get_state().flatten().copy(),
            "ctrl": sim.data.ctrl.copy(),
            "qacc_warmstart": sim.data.qacc_warmstart.copy(),
            "qfrc_applied": sim.data.qfrc_applied.copy(),
            "xfrc_applied": sim.data.xfrc_applied.copy(),
            "gripper_action": np.array(robot.gripper.current_action, copy=True),
            "ctrl_state": ctrl_state,
            "native_steps": self.native_steps,
            "done": self.done,
            "success": self.success,
        }

    def restore_sim_state(self, state: Dict[str, Any]) -> Dict[str, CameraSnapshot]:
        """Restore exact MuJoCo + controller + gripper snapshot and re-render bound RGB-D."""
        sim = self.scene.sim
        robot = self.scene.robots[0]
        ctrl = robot.controller
        sim.set_state_from_flattened(state["flattened"])
        sim.data.ctrl[:] = state["ctrl"]
        sim.data.qfrc_applied[:] = state["qfrc_applied"]
        sim.data.xfrc_applied[:] = state["xfrc_applied"]
        sim.forward()
        # Restore warmstart AFTER sim.forward() so solver warm start matches bit-for-bit!
        sim.data.qacc_warmstart[:] = state["qacc_warmstart"]
        robot.gripper.current_action = state["gripper_action"].copy()
        for k, val in state["ctrl_state"].items():
            setattr(ctrl, k, val.copy() if isinstance(val, np.ndarray) else val)
        self.native_steps = int(state["native_steps"])
        self.done = bool(state["done"])
        self.success = bool(state["success"])
        self.obs = self.scene.env._get_observations(force_update=True)
        self._refresh_snapshots()
        return self.snapshots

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

    def precheck_block_nonprivileged(self, slots: List[ActionSlot]) -> Dict[str, Any]:
        """
        Pure non-privileged System-0 geometric precheck of an entire candidate action block
        against the current bound RGB-D `self.snapshots` and proprioception (ZERO simulator
        stepping, ZERO privileged object truth!).

        Tracks predicted sequential EEF kinematics (`sim_pos_w`) across MOVE_TO_ANCHOR,
        MOVE_DELTA, RETRACT, LOOK_AT, and checks every slot against:
          - valid metric depth range `[min_depth_m, max_depth_m]`
          - static table clearance `z >= z_table_min_m`
          - calibrated workspace bounds `(x_bounds_m, y_bounds_m, z_max_m)`
          - Panda shoulder reach envelope `<= max_shoulder_reach_m`
          - RGB-D foreground depth edge ambiguity (`depth_spread_m`)
        """
        from onepass_demo.pear_protocol.motion_controller import MotionController

        if not self.snapshots or self.obs is None:
            return {"ok": False, "first_fail_idx": 0, "reason": "no_snapshot", "max_spread_m": 0.0, "n_checked": 0}

        cur_pos_w, _, _ = MotionController._tool(self.obs)
        sim_pos_w = np.asarray(cur_pos_w, dtype=np.float64).copy()
        max_spread_m = 0.0
        min_z_clearance_m = 1.0
        n_checked = 0

        for idx, slot in enumerate(slots):
            op = slot.op
            if op in ("TERMINATE", "GRIPPER", "ROTATE_WRIST"):
                n_checked += 1
                continue
            if op == "RETRACT":
                dz = RETRACT_Z_BINS_M[slot.retract_z_bin]
                target_w = sim_pos_w + np.array([0.0, 0.0, dz], dtype=np.float64)
                target_w[2] = min(target_w[2], self.guard_cfg.z_max_m - 0.01)
                err = self._precheck_target_world(target_w)
                if err is not None:
                    return {
                        "ok": False,
                        "first_fail_idx": idx,
                        "reason": err,
                        "max_spread_m": float(max_spread_m),
                        "min_z_clearance_m": float(min_z_clearance_m),
                        "n_checked": n_checked,
                    }
                sim_pos_w = target_w
                min_z_clearance_m = min(min_z_clearance_m, float(target_w[2] - self.guard_cfg.z_table_min_m))
                n_checked += 1
                continue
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
                    if cam_name not in self.snapshots:
                        return {"ok": False, "first_fail_idx": idx, "reason": "precheck_cam", "max_spread_m": float(max_spread_m), "min_z_clearance_m": float(min_z_clearance_m), "n_checked": n_checked}
                    u_hat, v_hat = self.snapshots[cam_name].horizontal_basis()
                    vec = u_hat if axis == "cam_u" else v_hat
                else:
                    return {"ok": False, "first_fail_idx": idx, "reason": "precheck_axis", "max_spread_m": float(max_spread_m), "min_z_clearance_m": float(min_z_clearance_m), "n_checked": n_checked}
                target_w = sim_pos_w + dist * vec
                err = self._precheck_target_world(target_w)
                if err is not None:
                    return {
                        "ok": False,
                        "first_fail_idx": idx,
                        "reason": err,
                        "max_spread_m": float(max_spread_m),
                        "min_z_clearance_m": float(min_z_clearance_m),
                        "n_checked": n_checked,
                    }
                sim_pos_w = target_w
                min_z_clearance_m = min(min_z_clearance_m, float(target_w[2] - self.guard_cfg.z_table_min_m))
                n_checked += 1
                continue
            if op in ("MOVE_TO_ANCHOR", "LOOK_AT", "GUARDED_PUSH"):
                cam_name = slot.cam or "agentview"
                if cam_name not in self.snapshots:
                    return {"ok": False, "first_fail_idx": idx, "reason": "precheck_cam", "max_spread_m": float(max_spread_m), "min_z_clearance_m": float(min_z_clearance_m), "n_checked": n_checked}
                if slot.patch_rc is None or slot.subcell_rc is None:
                    return {"ok": False, "first_fail_idx": idx, "reason": "precheck_pointer", "max_spread_m": float(max_spread_m), "min_z_clearance_m": float(min_z_clearance_m), "n_checked": n_checked}
                snap = self.snapshots[cam_name]
                u, v = self.grid_spec.decode_pixel(
                    slot.patch_rc[0], slot.patch_rc[1], slot.subcell_rc[0], slot.subcell_rc[1]
                )
                depth_m, diag = self._sample_depth_by_mode(snap, u, v)
                if not np.isfinite(depth_m) or not (self.guard_cfg.min_depth_m <= depth_m <= self.guard_cfg.max_depth_m):
                    return {"ok": False, "first_fail_idx": idx, "reason": "precheck_depth", "max_spread_m": float(max_spread_m), "min_z_clearance_m": float(min_z_clearance_m), "n_checked": n_checked}
                max_spread_m = max(max_spread_m, float(diag.get("spread_m", 0.0)))
                p_surf = snap.unproject_pixel_to_world(u, v, depth_m)
                dx = DX_BINS_M[slot.dx_bin]
                dy = DY_BINS_M[slot.dy_bin]
                dz = DZ_BINS_M[slot.dz_bin]
                if op == "LOOK_AT":
                    target_w = p_surf + np.array([0.0, 0.0, 0.22], dtype=np.float64)
                elif slot.offset_frame == "cam_horiz":
                    u_hat, v_hat = snap.horizontal_basis()
                    target_w = p_surf + dx * u_hat + dy * v_hat + dz * np.array([0.0, 0.0, 1.0])
                elif slot.offset_frame == "world":
                    target_w = p_surf + np.array([dx, dy, dz], dtype=np.float64)
                else:
                    return {"ok": False, "first_fail_idx": idx, "reason": "precheck_frame", "max_spread_m": float(max_spread_m), "min_z_clearance_m": float(min_z_clearance_m), "n_checked": n_checked}
                err = self._precheck_target_world(target_w)
                if err is not None:
                    return {
                        "ok": False,
                        "first_fail_idx": idx,
                        "reason": err,
                        "max_spread_m": float(max_spread_m),
                        "min_z_clearance_m": float(min_z_clearance_m),
                        "n_checked": n_checked,
                    }
                sim_pos_w = target_w
                min_z_clearance_m = min(min_z_clearance_m, float(target_w[2] - self.guard_cfg.z_table_min_m))
                n_checked += 1
                continue
            return {"ok": False, "first_fail_idx": idx, "reason": "precheck_op", "max_spread_m": float(max_spread_m), "min_z_clearance_m": float(min_z_clearance_m), "n_checked": n_checked}

        return {
            "ok": True,
            "first_fail_idx": -1,
            "reason": "ok",
            "max_spread_m": float(max_spread_m),
            "min_z_clearance_m": float(min_z_clearance_m),
            "n_checked": n_checked,
        }

    # ------------------------------------------------------------------
    # System-0 Block Execution with Exact Guard-Interrupted Prefix
    # ------------------------------------------------------------------
    def execute_block(self, slots: List[ActionSlot]) -> BlockResult:
        """
        Execute an action block of length L >= 1 open-loop from the current bound RGB-D
        snapshots under deterministic System-0 physical guards.
        Re-renders 448x448 RGB-D ONCE at the end of the block (unless episode done).
        """
        from onepass_demo.pear_protocol.motion_controller import MotionController

        if self.done:
            raise RuntimeError("Episode already finished.")
        if not slots:
            raise ValueError("Action block must contain at least 1 slot.")

        # Freeze the snapshot captured at block start t (all anchor slots compile against t)
        block_snapshots = self.snapshots
        receipts: List[SlotReceipt] = []
        block_steps = 0
        guard_triggered = False
        guard_reason = "ok"
        terminated_by_policy = False
        t_phys_start = time.perf_counter()

        for idx, slot in enumerate(slots):
            if slot.op == "TERMINATE":
                eef_pos, _, gap = MotionController._tool(self.obs)
                self.success = bool(self.scene.check_success())
                self.done = True
                terminated_by_policy = True
                guard_reason = "terminated"
                receipts.append(
                    SlotReceipt(
                        slot_idx=idx,
                        op=slot.op,
                        executed=True,
                        guard_triggered=False,
                        guard_reason="terminated",
                        native_steps=0,
                        pos_err_cm=0.0,
                        end_eef_world=eef_pos.tolist(),
                        end_grip_cm=float(gap * 100.0),
                    )
                )
                break

            budget = self.max_steps - self.native_steps
            if budget <= 0:
                self.done = True
                guard_triggered = True
                guard_reason = "budget"
                eef_pos, _, gap = MotionController._tool(self.obs)
                receipts.append(
                    SlotReceipt(
                        slot_idx=idx,
                        op=slot.op,
                        executed=False,
                        guard_triggered=True,
                        guard_reason="budget",
                        native_steps=0,
                        pos_err_cm=0.0,
                        end_eef_world=eef_pos.tolist(),
                        end_grip_cm=float(gap * 100.0),
                    )
                )
                break

            mc_action, target_w, depth_diag, precheck_err = self._compile_slot(slot, block_snapshots)
            if precheck_err is not None:
                eef_pos, _, gap = MotionController._tool(self.obs)
                guard_triggered = True
                guard_reason = precheck_err
                receipts.append(
                    SlotReceipt(
                        slot_idx=idx,
                        op=slot.op,
                        executed=False,
                        guard_triggered=True,
                        guard_reason=precheck_err,
                        native_steps=0,
                        pos_err_cm=0.0,
                        end_eef_world=eef_pos.tolist(),
                        end_grip_cm=float(gap * 100.0),
                        target_world=target_w.tolist() if target_w is not None else None,
                        depth_diag=depth_diag,
                    )
                )
                break

            with self._no_render():
                mc = MotionController(self.scene, self.obs, mc_action)
                self.obs, actions, _, env_done, outcome = mc.move(budget)

            n_act = len(actions)
            self.native_steps += n_act
            self.native_action_history.extend(actions)
            block_steps += n_act
            eef_pos, _, gap = MotionController._tool(self.obs)
            gap_cm = float(gap * 100.0)
            pos_err_cm = float(np.linalg.norm(target_w - eef_pos) * 100.0) if target_w is not None else 0.0

            grip_empty_shut = False
            slot_guard = False
            slot_reason = "ok"

            if outcome == "done" or env_done:
                self.success = bool(outcome == "done" or self.scene.check_success())
                self.done = True
                slot_reason = "done" if self.success else "budget"
                guard_reason = slot_reason
                receipts.append(
                    SlotReceipt(
                        slot_idx=idx,
                        op=slot.op,
                        executed=True,
                        guard_triggered=(not self.success),
                        guard_reason=slot_reason,
                        native_steps=n_act,
                        pos_err_cm=pos_err_cm,
                        end_eef_world=eef_pos.tolist(),
                        end_grip_cm=gap_cm,
                        grip_empty_shut=grip_empty_shut,
                        target_world=target_w.tolist() if target_w is not None else None,
                        depth_diag=depth_diag,
                    )
                )
                break

            if self.native_steps >= self.max_steps:
                self.done = True
                self.success = bool(self.scene.check_success())
                guard_triggered = not self.success
                guard_reason = "done" if self.success else "budget"
                receipts.append(
                    SlotReceipt(
                        slot_idx=idx,
                        op=slot.op,
                        executed=True,
                        guard_triggered=guard_triggered,
                        guard_reason=guard_reason,
                        native_steps=n_act,
                        pos_err_cm=pos_err_cm,
                        end_eef_world=eef_pos.tolist(),
                        end_grip_cm=gap_cm,
                        target_world=target_w.tolist() if target_w is not None else None,
                        depth_diag=depth_diag,
                    )
                )
                break

            # Deterministic System-0 hold guard on GRIPPER(close) (NO policy require_hold bit!
            # Strictly prefix-only: NEVER inspects unexecuted tail slots `slots[idx + 1 :]`
            # so P(guard at m | prefix 1..m) is identically invariant to tail slots m+1..L!)
            if slot.op == "GRIPPER" and slot.gripper_cmd == "close":
                grip_empty_shut = gap_cm < self.guard_cfg.empty_grasp_thresh_cm
                if grip_empty_shut:
                    slot_guard = True
                    slot_reason = "empty_grasp"

            # Deterministic System-0 stall/collision guard on free-space motion
            if (
                not slot_guard
                and outcome == "stopped"
                and slot.op != "GUARDED_PUSH"
                and slot.contact_mode != "guarded"
                and pos_err_cm > self.guard_cfg.stall_err_thresh_cm
            ):
                slot_guard = True
                slot_reason = "stalled"

            receipts.append(
                SlotReceipt(
                    slot_idx=idx,
                    op=slot.op,
                    executed=True,
                    guard_triggered=slot_guard,
                    guard_reason=slot_reason,
                    native_steps=n_act,
                    pos_err_cm=pos_err_cm,
                    end_eef_world=eef_pos.tolist(),
                    end_grip_cm=gap_cm,
                    grip_empty_shut=grip_empty_shut,
                    target_world=target_w.tolist() if target_w is not None else None,
                    depth_diag=depth_diag,
                )
            )

            if slot_guard:
                guard_triggered = True
                guard_reason = slot_reason
                break

        physics_sec = time.perf_counter() - t_phys_start

        # Render bound 448x448 RGB-D snapshot ONCE at the block boundary
        t_ren_start = time.perf_counter()
        if not self.done:
            self.obs = self.scene.env._get_observations(force_update=True)
            self._refresh_snapshots()
        render_sec = time.perf_counter() - t_ren_start

        return BlockResult(
            effective_prefix_m=len(receipts),
            requested_len=len(slots),
            guard_triggered=guard_triggered,
            guard_reason=guard_reason,
            terminated_by_policy=terminated_by_policy,
            done=self.done,
            success=self.success,
            total_native_steps=self.native_steps,
            block_native_steps=block_steps,
            receipts=receipts,
            physics_sec=physics_sec,
            render_sec=render_sec,
        )
