"""
Standalone Real-Time Streaming LIBERO Simulator Worker.

Streams live dual-view (`agentview` + `robot0_eye_in_hand`) JPEG frames during System-0 execution
with <50 ms mid-motion cancellation over length-prefixed binary pipes (compatible across separate
Python 3.10 simulator and Python 3.12 GPU environments).
"""
from __future__ import annotations

import argparse
import io
import os
import pickle
import signal
import struct
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

PKG_DIR = Path(__file__).resolve().parent
ROOT = PKG_DIR.parent
for _p in (str(PKG_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_PICKLE_PROTOCOL = 4
_HEADER_STRUCT = struct.Struct("<Q")


def _send_frame(fd: int, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=_PICKLE_PROTOCOL)
    header = _HEADER_STRUCT.pack(len(payload))
    view = memoryview(header + payload)
    sent = 0
    total = len(view)
    while sent < total:
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Pipe closed while writing frame")
        sent += n


def _recv_exact(fd: int, nbytes: int) -> bytes:
    chunks: List[bytes] = []
    remaining = nbytes
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError(f"Pipe EOF with {remaining} bytes remaining")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_frame(fd: int) -> Any:
    raw_hdr = _recv_exact(fd, _HEADER_STRUCT.size)
    (length,) = _HEADER_STRUCT.unpack(raw_hdr)
    payload = _recv_exact(fd, length)
    return pickle.loads(payload)


def _jpeg_bytes(rgb: np.ndarray, quality: int = 80) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).save(
        buf, format="JPEG", quality=quality
    )
    return buf.getvalue()


def _render_live_pair(sim: Any, size: int = 320, quality: int = 76, wrist_size: int = 0) -> Tuple[bytes, bytes]:
    """Render the two display views. The wrist view is shown as a small inset, so it can use a smaller size."""
    ws = int(wrist_size) or int(size)
    ag = np.flipud(
        sim.render(width=size, height=size, camera_name="agentview", depth=False)
    )
    wr = np.flipud(
        sim.render(width=ws, height=ws, camera_name="robot0_eye_in_hand", depth=False)
    )
    return _jpeg_bytes(ag, quality=quality), _jpeg_bytes(wr, quality=quality)


def _wire_to_slot(d: Dict[str, Any]):
    from onepass_demo.action_schema import ActionSlot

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


def _encode_rgb_wire(rgb: np.ndarray) -> Tuple[bytes, int, int]:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    return arr.tobytes(), int(arr.shape[0]), int(arr.shape[1])


def _configure_env(sim_root: str, mujoco_gl: str = "osmesa") -> None:
    os.environ["MUJOCO_GL"] = mujoco_gl
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if mujoco_gl == "osmesa":
        os.environ.setdefault("MESA_SHADER_CACHE_DISABLE", "true")
        os.environ.setdefault("MESA_GLSL_CACHE_DISABLE", "true")
    if os.path.isdir(sim_root):
        os.environ["LIBERO_CONFIG_PATH"] = os.path.join(sim_root, "libero_config")
        os.environ["LIBERO_REPO"] = os.path.join(sim_root, "LIBERO")
        for p in (os.path.join(sim_root, "LIBERO"), sim_root):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)


class StreamingDemoEnv:
    def __init__(self, resp_fd: int, cancel_path: str, max_history: int = 3) -> None:
        self.resp_fd = resp_fd
        self.cancel_path = cancel_path
        self.max_history = max_history
        self.env: Any = None
        self.scene_key: Optional[Tuple[str, int, str, int]] = None
        self.history_wire: List[Tuple[Tuple[bytes, int, int], Tuple[bytes, int, int], str]] = []
        self.last_receipt_text: str = ""
        self.custom_instruction: Optional[str] = None
        self.stream_size: int = 320
        # Resolution of the frames sent to the web UI (model inputs stay at image_size).
        self.display_size: int = int(os.environ.get("ONEPASS_DISPLAY_SIZE", "640"))
        self.display_wrist_size: int = int(os.environ.get("ONEPASS_DISPLAY_WRIST_SIZE", "320"))
        # Last display frames (agent, wrist JPEG). Reused when the scene has not changed since they were
        # rendered, so switching commands does not pay for two extra CPU renders before planning.
        self.last_display: Optional[Tuple[bytes, bytes]] = None

    def _is_cancelled(self) -> bool:
        return bool(self.cancel_path) and os.path.exists(self.cancel_path)

    def _clear_cancel(self) -> None:
        if self.cancel_path and os.path.exists(self.cancel_path):
            try:
                os.remove(self.cancel_path)
            except OSError:
                pass

    def list_tasks(self) -> Dict[str, List[Dict[str, Any]]]:
        from onepass_demo.system0_executor import LiberoSystem0Env

        out: Dict[str, List[Dict[str, Any]]] = {}
        for suite in ("libero_spatial", "libero_goal"):
            try:
                b = LiberoSystem0Env._get_benchmark(suite)
                out[suite] = [
                    {"task_id": i, "language": str(b.get_task(i).language)}
                    for i in range(10)
                ]
            except Exception as exc:
                out[suite] = [{"task_id": 0, "language": f"Error: {exc}"}]
        return out

    def _pack_obs(self, proprio: Dict[str, Any], scene_reused: bool = False, fresh_display: bool = True) -> Dict[str, Any]:
        ag_rgb = self.env.snapshots["agentview"].rgb
        wr_rgb = self.env.snapshots["robot0_eye_in_hand"].rgb
        inst = self.custom_instruction if self.custom_instruction else str(self.env.instruction)
        if fresh_display or self.last_display is None:
            try:
                self.last_display = _render_live_pair(self.env.scene.sim, size=self.display_size, quality=88, wrist_size=self.display_wrist_size)
            except Exception:
                self.last_display = (_jpeg_bytes(ag_rgb, quality=84), _jpeg_bytes(wr_rgb, quality=84))
        ag_jpg, wr_jpg = self.last_display
        return {
            "instruction": inst,
            "default_instruction": str(self.env.instruction),
            "receipt_text": str(self.last_receipt_text),
            "proprio": {
                "eef_world": [float(x) for x in proprio["eef_world"]],
                "eef_quat": [float(x) for x in proprio["eef_quat"]],
                "grip_cm": float(proprio["grip_cm"]),
                "base_rpy": [float(x) for x in proprio["base_rpy"]],
            },
            "agent_rgb": _encode_rgb_wire(ag_rgb),
            "wrist_rgb": _encode_rgb_wire(wr_rgb),
            "agent_jpg": ag_jpg,
            "wrist_jpg": wr_jpg,
            "history_pairs": list(self.history_wire),
            "native_steps": int(self.env.native_steps),
            "max_steps": int(self.env.max_steps),
            "done": bool(self.env.done),
            "success": bool(self.env.success),
            "scene_reused": bool(scene_reused),
            "suite": str(self.env.suite),
            "task_id": int(self.env.task_id),
            "trial_id": int(self.env.trial_id),
            "perturbation": str(self.env.perturbation),
        }

    def _fast_reuse_reset(self, trial_id: int, seed: int) -> bool:
        from onepass_demo.system0_executor import _permissive_torch_load

        env = self.env
        if env is None or env.scene is None:
            return False
        env.trial_id = int(trial_id)
        env.seed = int(seed)
        b = env._get_benchmark(env.benchmark_name)
        with _permissive_torch_load():
            init_state = b.get_task_init_states(env.task_id)[env.trial_id]
        sim = env.scene.sim
        sim.reset()
        sim.data.ctrl[:] = 0.0
        sim.data.qacc_warmstart[:] = 0.0
        sim.data.qfrc_applied[:] = 0.0
        sim.data.xfrc_applied[:] = 0.0
        if getattr(env.scene, "robots", None):
            robot = env.scene.robots[0]
            if hasattr(robot, "gripper") and getattr(robot.gripper, "current_action", None) is not None:
                robot.gripper.current_action = np.zeros_like(robot.gripper.current_action)
        env.scene.seed(env.seed)
        env.scene.reset()
        env.scene.set_init_state(init_state)
        with env._no_render():
            for _ in range(env.STABILIZATION_STEP_N - 1):
                env.scene.step(env.STABILIZATION_ACTION)
        env.obs, _, _, _ = env.scene.step(env.STABILIZATION_ACTION)
        env.native_steps = 0
        env.native_action_history = []
        env.done = False
        env.success = False
        env._refresh_snapshots()
        return True

    def reset(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        from onepass_demo.data_utils import format_receipt_text
        from onepass_demo.system0_executor import LiberoSystem0Env

        self._clear_cancel()
        suite = str(spec.get("suite", "libero_spatial"))
        task_id = int(spec.get("task_id", 0))
        trial_id = int(spec.get("trial_id", 40))
        perturbation = str(spec.get("perturbation", "none"))
        goal_swap = bool(perturbation == "goal_swap")
        # For libero_spatial live swap without needing LIBERO-PRO XML rebuild:
        # if sim_pro is mounted, `perturbation="swap"` uses LIBERO-PRO exact swap benchmark!
        # Otherwise fallback cleanly to in-place XY swap of movable tabletop objects.
        env_perturbation = "none" if goal_swap else perturbation
        image_size = int(spec.get("image_size", 448))
        seed = int(spec.get("seed", 7))
        self.custom_instruction = spec.get("custom_instruction") or None

        new_key = (suite, task_id, env_perturbation, image_size)
        reused = False
        if self.env is not None and self.scene_key == new_key:
            reused = self._fast_reuse_reset(trial_id=trial_id, seed=seed)
        else:
            if self.env is not None:
                try:
                    self.env.close()
                except Exception:
                    pass
                self.env = None
                self.scene_key = None
            self.env = LiberoSystem0Env(
                suite=suite,
                task_id=task_id,
                trial_id=trial_id,
                perturbation=env_perturbation,
                image_size=image_size,
                seed=seed,
            )
            self.env.reset()
            self.scene_key = new_key
            reused = False

        if goal_swap:
            self.env.apply_goal_object_swap()

        self.history_wire = []
        proprio = self.env.get_proprio()
        self.last_receipt_text = format_receipt_text("init", 0, 0, [], proprio)
        return self._pack_obs(proprio, scene_reused=reused)

    def swap_live_objects(self) -> Dict[str, Any]:
        """In-place live XY swap of tabletop objects (works mid-episode too!)."""
        from onepass_demo.data_utils import format_receipt_text

        if self.env is None or self.env.scene is None:
            raise RuntimeError("Environment not initialized")
        if self.env.suite == "libero_goal":
            swapped = self.env.apply_goal_object_swap()
        else:
            # Spatial live swap: swap plate_1 and ramekin/akita_black_bowl or swap bowls' XY!
            sim = self.env.scene.sim
            jnames = list(sim.model.joint_names)
            movable = []
            for jn in jnames:
                if any(k in jn for k in ("plate_", "bowl_", "ramekin_", "cookie_box_", "wooden_cabinet")):
                    if "cabinet" in jn:
                        continue
                    addr = sim.model.get_joint_qpos_addr(jn)
                    if isinstance(addr, tuple) and (addr[1] - addr[0]) == 7:
                        movable.append((jn, addr))
            swapped = {}
            # Prefer swapping plate_1 with akita_black_bowl_2 or ramekin_1 or akita_black_bowl_1
            plate = [m for m in movable if "plate_" in m[0]]
            others = [m for m in movable if "plate_" not in m[0]]
            pairs = []
            if plate and others:
                # Pick the farthest movable object from plate_1 so the swap is visually dramatic!
                p_xy = sim.data.qpos[plate[0][1][0] : plate[0][1][0] + 2].copy()
                others.sort(
                    key=lambda m: float(np.linalg.norm(sim.data.qpos[m[1][0] : m[1][0] + 2] - p_xy)),
                    reverse=True,
                )
                pairs.append((plate[0], others[0]))
                if len(others) >= 3:
                    pairs.append((others[1], others[2]))
            elif len(movable) >= 2:
                pairs.append((movable[0], movable[1]))

            for (j1, a1), (j2, a2) in pairs:
                p1 = sim.data.qpos[a1[0] : a1[0] + 2].copy()
                p2 = sim.data.qpos[a2[0] : a2[0] + 2].copy()
                sim.data.qpos[a1[0] : a1[0] + 2] = p2
                sim.data.qpos[a2[0] : a2[0] + 2] = p1
                swapped[f"{j1}<->{j2}"] = [p1.tolist(), p2.tolist()]
            sim.data.qvel[:] = 0.0
            sim.forward()
            with self.env._no_render():
                for _ in range(self.env.STABILIZATION_STEP_N - 1):
                    self.env.scene.step(self.env.STABILIZATION_ACTION)
            self.env.obs, _, _, _ = self.env.scene.step(self.env.STABILIZATION_ACTION)
            self.env._refresh_snapshots()

        proprio = self.env.get_proprio()
        self.last_receipt_text = format_receipt_text("live_swap", 0, 0, [], proprio)
        obs = self._pack_obs(proprio, scene_reused=True)
        obs["swapped_pairs"] = list(swapped.keys())
        return obs

    def set_instruction(self, text: str) -> Dict[str, Any]:
        """Start a fresh user voice command in-place on the CURRENT physical table state (NO scene reset!)."""
        from onepass_demo.data_utils import format_receipt_text

        self.custom_instruction = text.strip() or None
        # Clear previous command's history & completion flags so consecutive voice commands
        # on the SAME table (e.g., "向前移动" -> "把红白盘子夹起来" -> "放到灶台上") never reset!
        self.history_wire = []
        if self.env is not None:
            self.env.done = False
            self.env.success = False
            # Keep generous continuous-session step budget AND prevent robosuite horizon crash
            # (`ValueError: executing action in terminated episode` after 1000 cumulative steps!).
            self.env.max_steps = max(int(self.env.max_steps), int(self.env.native_steps) + 400)
            if self.env.scene is not None and hasattr(self.env.scene, "env"):
                self.env.scene.env.done = False
                self.env.scene.env.ignore_done = True
                if hasattr(self.env.scene.env, "horizon"):
                    self.env.scene.env.horizon = max(int(self.env.scene.env.horizon), int(getattr(self.env.scene.env, "timestep", 0)) + 2000)
        proprio = self.env.get_proprio()
        self.last_receipt_text = format_receipt_text("init", 0, 0, [], proprio)
        return self._pack_obs(proprio, scene_reused=True, fresh_display=False)

    def get_world_state(self) -> Dict[str, Any]:
        """Return 3D MuJoCo tabletop body/joint state for quantitative Demo evaluation (eval-only)."""
        env = self.env
        if env is None or env.scene is None:
            raise RuntimeError("Environment not initialized")
        sim = env.scene.sim
        proprio = env.get_proprio()

        def _bpos(name: str) -> Optional[List[float]]:
            try:
                return sim.data.body_xpos[sim.model.body_name2id(name)].astype(float).tolist()
            except Exception:
                return None

        rack = None
        try:
            rack = sim.data.geom_xpos[sim.model.geom_name2id("wine_rack_1_g0")].astype(float).tolist()
        except Exception:
            pass

        mid_q, top_q, bot_q, stove_q = 0.0, 0.0, 0.0, 0.0
        for jn in sim.model.joint_names:
            addr = sim.model.get_joint_qpos_addr(jn)
            if isinstance(addr, (tuple, list)):
                continue
            idx = int(addr)
            if jn == "wooden_cabinet_1_middle_level" or ("wooden_cabinet_1_middle" in jn):
                mid_q = float(sim.data.qpos[idx])
            elif jn == "wooden_cabinet_1_top_level" or ("wooden_cabinet_1_top" in jn):
                top_q = float(sim.data.qpos[idx])
            elif jn == "wooden_cabinet_1_bottom_level" or ("wooden_cabinet_1_bottom" in jn):
                bot_q = float(sim.data.qpos[idx])
            elif jn == "flat_stove_1_button" or ("stove" in jn and ("button" in jn or "knob" in jn)):
                stove_q = float(sim.data.qpos[idx])

        return {
            "eef": [float(x) for x in proprio["eef_world"]],
            "grip_cm": float(proprio["grip_cm"]),
            "bowl": _bpos("akita_black_bowl_1_main"),
            "plate": _bpos("plate_1_main"),
            "wine": _bpos("wine_bottle_1_main"),
            "cheese": _bpos("cream_cheese_1_main"),
            "stove": _bpos("flat_stove_1_burner"),
            "stove_btn": _bpos("flat_stove_1_button"),
            "cabinet": _bpos("wooden_cabinet_1_base"),
            "rack": rack,
            "mid_q": mid_q,
            "top_q": top_q,
            "bot_q": bot_q,
            "stove_q": stove_q,
        }

    def execute_block_streaming(
        self,
        wire_slots: List[Dict[str, Any]],
        stream_every_n: int = 3,
        stream_size: int = 320,
        stream_quality: int = 74,
        stream_wrist_size: int = 0,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Execute an action block identically to `LiberoSystem0Env.execute_block`,
        EXCEPT:
          1. Streams live dual-view JPEG frames every `stream_every_n` native steps!
          2. Checks `cancel_path` between every native physics step for <50ms STOP/re-direct!
        """
        from onepass_demo.action_schema import SlotReceipt
        from onepass_demo.data_utils import format_receipt_text
        from onepass_demo.pear_protocol.motion_controller import MotionController

        env = self.env
        if env is None or env.scene is None:
            raise RuntimeError("Environment not initialized")

        # Update 224x224 history buffer identically to sim_pool
        if self.max_history > 0 and env.snapshots:
            ag_224 = np.asarray(
                Image.fromarray(env.snapshots["agentview"].rgb).resize(
                    (224, 224), Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
            wr_224 = np.asarray(
                Image.fromarray(env.snapshots["robot0_eye_in_hand"].rgb).resize(
                    (224, 224), Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
            self.history_wire.append(
                (_encode_rgb_wire(ag_224), _encode_rgb_wire(wr_224), self.last_receipt_text)
            )
            if len(self.history_wire) > self.max_history:
                self.history_wire = self.history_wire[-self.max_history :]

        slots = [_wire_to_slot(s) for s in wire_slots]
        t_phys_start = time.perf_counter()
        receipts: List[SlotReceipt] = []
        guard_triggered = False
        guard_reason = "ok"
        terminated_by_policy = False
        cancelled = False
        block_steps = 0
        block_snapshots = env.snapshots
        stream_every_n = max(1, int(stream_every_n))

        for idx, slot in enumerate(slots):
            if self._is_cancelled():
                cancelled = True
                guard_triggered = True
                guard_reason = "user_interrupt"
                break

            if env.done:
                break

            if slot.op == "TERMINATE":
                terminated_by_policy = True
                env.done = True
                env.success = bool(env.scene.check_success())
                guard_reason = "done" if env.success else "terminated"
                eef_pos, _, gap = MotionController._tool(env.obs)
                receipts.append(
                    SlotReceipt(
                        slot_idx=idx,
                        op=slot.op,
                        executed=True,
                        guard_triggered=(not env.success),
                        guard_reason=guard_reason,
                        native_steps=0,
                        pos_err_cm=0.0,
                        end_eef_world=eef_pos.tolist(),
                        end_grip_cm=float(gap * 100.0),
                    )
                )
                break

            budget = env.max_steps - env.native_steps
            if budget <= 0:
                env.done = True
                env.success = bool(env.scene.check_success())
                guard_triggered = True
                guard_reason = "budget"
                eef_pos, _, gap = MotionController._tool(env.obs)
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

            mc_action, target_w, depth_diag, precheck_err = env._compile_slot(slot, block_snapshots)
            if precheck_err is not None:
                eef_pos, _, gap = MotionController._tool(env.obs)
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

            # Step MotionController manually step-by-step so we can stream live video & check cancel!
            mc = MotionController(env.scene, env.obs, mc_action)
            actions: List[List[float]] = []
            env_done = False
            outcome = "timeout"
            max_n = min(mc.MAX_ACTION_STEP_N, budget)
            sim = env.scene.sim
            orig_render = sim.render

            for step_i in range(max_n):
                if self._is_cancelled():
                    cancelled = True
                    outcome = "user_interrupt"
                    break

                # Skip expensive internal 448x448 RGB-D rendering inside env.scene.step
                sim.render = env._noop_render
                try:
                    native_action = np.concatenate([mc._arm_offsets(), [mc._grip_direction()]])
                    mc.observation, _, step_done, _ = mc.scene.step(native_action)
                finally:
                    sim.render = orig_render

                actions.append(native_action.tolist())
                env.obs = mc.observation

                # Stream crisp live RGB frames every `stream_every_n` physics steps!
                if (step_i % stream_every_n == 0) or step_done:
                    ag_jpg, wr_jpg = _render_live_pair(sim, size=stream_size, quality=int(stream_quality), wrist_size=int(stream_wrist_size))
                    self.last_display = (ag_jpg, wr_jpg)
                    eef_cur, _, gap_cur = MotionController._tool(env.obs)
                    _send_frame(
                        self.resp_fd,
                        {
                            "event": "frame",
                            "agent_jpg": ag_jpg,
                            "wrist_jpg": wr_jpg,
                            "slot_idx": idx,
                            "slot_op": str(slot.op),
                            "native_steps": int(env.native_steps + len(actions)),
                            "max_steps": int(env.max_steps),
                            "grip_cm": float(gap_cur * 100.0),
                            "eef_world": [float(x) for x in eef_cur],
                        },
                    )

                if step_done:
                    env_done = True
                    outcome = "done"
                    break
                step_out = mc._step_outcome()
                if step_out is not None:
                    outcome = step_out
                    break
            else:
                if len(actions) >= budget:
                    env_done = True
                    outcome = "budget"

            n_act = len(actions)
            env.native_steps += n_act
            env.native_action_history.extend(actions)
            block_steps += n_act
            eef_pos, _, gap = MotionController._tool(env.obs)
            gap_cm = float(gap * 100.0)
            pos_err_cm = float(np.linalg.norm(target_w - eef_pos) * 100.0) if target_w is not None else 0.0

            if cancelled:
                guard_triggered = True
                guard_reason = "user_interrupt"
                receipts.append(
                    SlotReceipt(
                        slot_idx=idx,
                        op=slot.op,
                        executed=True,
                        guard_triggered=True,
                        guard_reason="user_interrupt",
                        native_steps=n_act,
                        pos_err_cm=pos_err_cm,
                        end_eef_world=eef_pos.tolist(),
                        end_grip_cm=gap_cm,
                        target_world=target_w.tolist() if target_w is not None else None,
                    )
                )
                break

            grip_empty_shut = False
            slot_guard = False
            slot_reason = "ok"

            if outcome == "done" or env_done:
                env.success = bool(outcome == "done" or env.scene.check_success())
                env.done = True
                slot_reason = "done" if env.success else "budget"
                guard_reason = slot_reason
                receipts.append(
                    SlotReceipt(
                        slot_idx=idx,
                        op=slot.op,
                        executed=True,
                        guard_triggered=(not env.success),
                        guard_reason=slot_reason,
                        native_steps=n_act,
                        pos_err_cm=pos_err_cm,
                        end_eef_world=eef_pos.tolist(),
                        end_grip_cm=gap_cm,
                        target_world=target_w.tolist() if target_w is not None else None,
                    )
                )
                break

            if env.native_steps >= env.max_steps:
                env.done = True
                env.success = bool(env.scene.check_success())
                guard_triggered = not env.success
                guard_reason = "done" if env.success else "budget"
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
                    )
                )
                break

            if slot.op == "GRIPPER" and slot.gripper_cmd == "close":
                grip_empty_shut = gap_cm < env.guard_cfg.empty_grasp_thresh_cm
                if grip_empty_shut:
                    slot_guard = True
                    slot_reason = "empty_grasp"

            if (
                not slot_guard
                and outcome == "stopped"
                and slot.op != "GUARDED_PUSH"
                and slot.contact_mode != "guarded"
                and pos_err_cm > env.guard_cfg.stall_err_thresh_cm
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
                )
            )
            if slot_guard:
                guard_triggered = True
                guard_reason = slot_reason
                break

        physics_sec = time.perf_counter() - t_phys_start

        t_ren = time.perf_counter()
        env.obs = env.scene.env._get_observations(force_update=True)
        env._refresh_snapshots()
        render_sec = time.perf_counter() - t_ren

        proprio = env.get_proprio()
        self.last_receipt_text = format_receipt_text(
            guard_reason,
            len(receipts),
            len(slots),
            receipts,
            proprio,
        )
        wire_res = {
            "effective_prefix_m": int(len(receipts)),
            "requested_len": int(len(slots)),
            "guard_triggered": bool(guard_triggered),
            "guard_reason": str(guard_reason),
            "terminated_by_policy": bool(terminated_by_policy),
            "cancelled": bool(cancelled),
            "done": bool(env.done),
            "success": bool(env.success),
            "total_native_steps": int(env.native_steps),
            "block_native_steps": int(block_steps),
            "physics_sec": float(physics_sec),
            "render_sec": float(render_sec),
            "receipts": [
                {
                    "slot_idx": int(r.slot_idx),
                    "op": str(r.op),
                    "executed": bool(r.executed),
                    "guard_triggered": bool(r.guard_triggered),
                    "guard_reason": str(r.guard_reason),
                    "native_steps": int(r.native_steps),
                    "pos_err_cm": float(r.pos_err_cm),
                    "end_grip_cm": float(r.end_grip_cm),
                }
                for r in receipts
            ],
        }
        return self._pack_obs(proprio, scene_reused=True, fresh_display=False), wire_res

    def close(self) -> None:
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
            self.env = None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--resp-fd", type=int, required=True)
    parser.add_argument("--sim-root", type=str, default="")
    parser.add_argument("--mujoco-gl", type=str, default="osmesa")
    parser.add_argument("--cancel-path", type=str, required=True)
    args = parser.parse_args()

    _configure_env(args.sim_root, args.mujoco_gl)
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass

    worker = StreamingDemoEnv(resp_fd=args.resp_fd, cancel_path=args.cancel_path)
    _send_frame(args.resp_fd, {"ok": True, "ready": True, "pid": os.getpid()})

    while True:
        try:
            msg = _recv_frame(args.cmd_fd)
        except (EOFError, BrokenPipeError):
            break
        cmd = msg.get("cmd")
        try:
            if cmd == "list_tasks":
                _send_frame(args.resp_fd, {"ok": True, "tasks": worker.list_tasks()})
            elif cmd == "reset":
                obs = worker.reset(msg["spec"])
                _send_frame(args.resp_fd, {"ok": True, "obs": obs})
            elif cmd == "swap_live":
                obs = worker.swap_live_objects()
                _send_frame(args.resp_fd, {"ok": True, "obs": obs})
            elif cmd == "set_instruction":
                obs = worker.set_instruction(str(msg.get("text", "")))
                _send_frame(args.resp_fd, {"ok": True, "obs": obs})
            elif cmd == "get_world_state":
                ws = worker.get_world_state()
                _send_frame(args.resp_fd, {"ok": True, "world": ws})
            elif cmd == "step_block":
                obs, res = worker.execute_block_streaming(
                    msg["slots"],
                    stream_every_n=int(msg.get("stream_every_n", 3)),
                    stream_size=int(msg.get("stream_size", 320)),
                    stream_quality=int(msg.get("stream_quality", 74)),
                    stream_wrist_size=int(msg.get("stream_wrist_size", 0)),
                )
                _send_frame(args.resp_fd, {"ok": True, "obs": obs, "result": res})
            elif cmd == "close":
                worker.close()
                _send_frame(args.resp_fd, {"ok": True})
                break
            else:
                _send_frame(args.resp_fd, {"ok": False, "error": f"Unknown cmd: {cmd}"})
        except Exception as exc:
            _send_frame(
                args.resp_fd,
                {"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()},
            )


if __name__ == "__main__":
    main()
