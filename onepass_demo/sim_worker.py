"""
LIBERO simulator worker for the demo server, run in the simulator's own Python (3.10, robosuite 1.4).

Talks to the server over two pipes with length-prefixed pickled frames (one command in, one reply out, plus
`frame` events while a block executes). Streams agentview + wrist JPEGs during execution and checks a cancel
file between physics steps so a stop or a new command interrupts the arm within one control step.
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
    def __init__(
        self,
        resp_fd: int,
        cancel_path: str,
        display_size: int = 640,
        display_wrist_size: int = 320,
        max_history: int = 3,
    ) -> None:
        self.resp_fd = resp_fd
        self.cancel_path = cancel_path
        self.max_history = max_history
        self.env: Any = None
        self.scene_key: Optional[Tuple[str, int, str, int]] = None
        self.history_wire: List[Tuple[Tuple[bytes, int, int], Tuple[bytes, int, int], str]] = []
        self.last_receipt_text: str = ""
        self.custom_instruction: Optional[str] = None
        self.perturbation: str = "none"
        # Resolution of the frames sent to the web UI (model inputs stay at image_size).
        self.display_size = int(display_size)
        self.display_wrist_size = int(display_wrist_size)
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
            b = LiberoSystem0Env._get_benchmark(suite)
            out[suite] = [{"task_id": i, "language": str(b.get_task(i).language)} for i in range(10)]
        return out

    def _pack_obs(self, proprio: Dict[str, Any], scene_reused: bool = False, fresh_display: bool = True) -> Dict[str, Any]:
        ag_rgb = self.env.snapshots["agentview"].rgb
        wr_rgb = self.env.snapshots["robot0_eye_in_hand"].rgb
        inst = self.custom_instruction if self.custom_instruction else str(self.env.instruction)
        if fresh_display or self.last_display is None:
            self.last_display = _render_live_pair(
                self.env.scene.sim, size=self.display_size, quality=88, wrist_size=self.display_wrist_size
            )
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
            "perturbation": self.perturbation,
        }

    def _fast_reuse_reset(self, trial_id: int, seed: int) -> bool:
        from onepass_demo.system0_executor import MAX_STEP_N_BY_SUITE, _permissive_torch_load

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
        gripper = env.scene.env.robots[0].gripper
        gripper.current_action = np.zeros_like(gripper.current_action)
        env.scene.seed(env.seed)
        env.scene.reset()
        env.scene.set_init_state(init_state)
        with env._no_render():
            for _ in range(env.STABILIZATION_STEP_N - 1):
                env.scene.step(env.STABILIZATION_ACTION)
        env.obs, _, _, _ = env.scene.step(env.STABILIZATION_ACTION)
        env.native_steps = 0
        env.max_steps = MAX_STEP_N_BY_SUITE[env.suite]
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
        # "goal_swap": reset, then swap the movable objects' positions (see apply_goal_object_swap)
        perturbation = str(spec.get("perturbation", "none"))
        if perturbation not in ("none", "goal_swap"):
            raise ValueError(f"Unknown perturbation: {perturbation!r} (expected 'none' or 'goal_swap')")
        image_size = int(spec.get("image_size", 448))
        seed = int(spec.get("seed", 7))
        self.custom_instruction = spec.get("custom_instruction") or None

        new_key = (suite, task_id, image_size)
        reused = False
        if self.env is not None and self.scene_key == new_key:
            reused = self._fast_reuse_reset(trial_id=trial_id, seed=seed)
        else:
            if self.env is not None:
                self.env.close()
                self.env = None
                self.scene_key = None
            self.env = LiberoSystem0Env(
                suite=suite,
                task_id=task_id,
                trial_id=trial_id,
                image_size=image_size,
                seed=seed,
            )
            self.env.reset()
            self.scene_key = new_key

        self.perturbation = perturbation
        if perturbation == "goal_swap":
            self.env.apply_goal_object_swap()

        self.history_wire = []
        proprio = self.env.get_proprio()
        self.last_receipt_text = format_receipt_text("init", 0, 0, [], proprio)
        return self._pack_obs(proprio, scene_reused=reused)

    def swap_live_objects(self) -> Dict[str, Any]:
        """Swap the tabletop objects in place on the current scene (also mid-episode)."""
        from onepass_demo.data_utils import format_receipt_text

        if self.env is None or self.env.scene is None:
            raise RuntimeError("Environment not initialized")
        if self.env.suite != "libero_goal":
            raise ValueError(f"Live object swap is only defined for libero_goal scenes, not {self.env.suite}")
        swapped = self.env.apply_goal_object_swap()

        proprio = self.env.get_proprio()
        self.last_receipt_text = format_receipt_text("live_swap", 0, 0, [], proprio)
        obs = self._pack_obs(proprio, scene_reused=True)
        obs["swapped_pairs"] = list(swapped.keys())
        return obs

    def set_instruction(self, text: str) -> Dict[str, Any]:
        """Start a new command on the current table state, without resetting the scene."""
        from onepass_demo.data_utils import format_receipt_text

        if self.env is None or self.env.scene is None:
            raise RuntimeError("Environment not initialized")
        self.custom_instruction = text.strip() or None
        # Consecutive commands share the table, so drop the previous command's history and completion flags.
        self.history_wire = []
        self.env.done = False
        self.env.success = False
        # Give the new command at least 400 more native steps (restored to the suite budget on reset), and keep
        # robosuite from ending the episode at its horizon ("executing action in terminated episode").
        self.env.max_steps = max(int(self.env.max_steps), int(self.env.native_steps) + 400)
        rs_env = self.env.scene.env
        rs_env.done = False
        rs_env.ignore_done = True
        rs_env.horizon = max(int(rs_env.horizon), int(rs_env.timestep) + 2000)
        proprio = self.env.get_proprio()
        self.last_receipt_text = format_receipt_text("init", 0, 0, [], proprio)
        return self._pack_obs(proprio, scene_reused=True, fresh_display=False)

    def execute_block_streaming(
        self,
        wire_slots: List[Dict[str, Any]],
        stream_every_n: int = 3,
        stream_size: int = 320,
        stream_quality: int = 74,
        stream_wrist_size: int = 0,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Execute one action block slot by slot. A precheck rejection or a guard (empty grasp, stall, budget, done)
        stops the block at that slot; the later slots are not executed. Sends a `frame` event every
        `stream_every_n` native steps and checks the cancel file before every native step.
        """
        from onepass_demo.action_schema import SlotReceipt
        from onepass_demo.data_utils import format_receipt_text
        from onepass_demo.pear_protocol.motion_controller import MotionController

        env = self.env
        if env is None or env.scene is None:
            raise RuntimeError("Environment not initialized")

        # history the model sees: 224x224 views + receipt of the previous blocks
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

            # Step the MotionController one native action at a time to stream frames and check the cancel file.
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
                and outcome in ("stopped", "timeout")  # timeout: the per-action step cap ran out before the target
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
        return self._pack_obs(proprio, scene_reused=True), wire_res  # fresh render: the last streamed frame can lag

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmd-fd", type=int, required=True)
    parser.add_argument("--resp-fd", type=int, required=True)
    parser.add_argument("--sim-root", type=str, default="")
    parser.add_argument("--mujoco-gl", type=str, default="osmesa")
    parser.add_argument("--cancel-path", type=str, required=True)
    parser.add_argument("--display-size", type=int, default=640, help="size of the agentview frames sent to the UI")
    parser.add_argument("--display-wrist-size", type=int, default=320, help="size of the wrist frames sent to the UI")
    args = parser.parse_args()

    _configure_env(args.sim_root, args.mujoco_gl)
    # Ctrl+C in the server's terminal reaches this process too; the server closes it over the pipe instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    worker = StreamingDemoEnv(
        resp_fd=args.resp_fd,
        cancel_path=args.cancel_path,
        display_size=args.display_size,
        display_wrist_size=args.display_wrist_size,
    )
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
