"""
RUA-JEV real-time voice-controlled manipulation demo server (OnePass-RUA-4B-Preview).

Pipeline: browser microphone -> Whisper-small (ASR) -> OnePass-RUA (one VLM prefill per action block, no decoded
tokens) -> System-0 executor in a LIBERO simulator subprocess (`sim_worker.py`, its own Python environment).
The page shows the agentview and wrist streams, the predicted pointer heatmap, and accepts a new spoken command
at any time, which interrupts the running block and replans.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import gc
import io
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

PKG_DIR = Path(__file__).resolve().parent
ROOT = PKG_DIR.parent
for _p in (str(ROOT), str(PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from onepass_demo.inference_utils import build_batched_obs_inputs, heatmap_to_rgba, slot_summary, slot_to_wire
from onepass_demo.model_onepass import decode_action_block, load_onepass_policy

_PICKLE_PROTOCOL = 4
_HEADER_STRUCT = struct.Struct("<Q")

DEFAULT_MODEL = "Argo-RUA/OnePass-RUA-4B-Preview"
DEFAULT_WHISPER_MODEL = "openai/whisper-small"
MODEL_LABEL = "OnePass-RUA-4B-Preview"

RUNTIME_CFG: Dict[str, Any] = {
    "model": DEFAULT_MODEL,
    "sim_python": sys.executable,
    "sim_root": "",
    "mujoco_gl": "osmesa",
    # Live frames streamed to the browser while the arm moves (display only; model inputs are unaffected).
    # Sized to stay within ~1 MB/s so remote viewers (e.g. over an SSH tunnel) do not fall behind.
    "stream_size": 640,
    "stream_quality": 85,
    "stream_wrist_size": 320,
}

# Whisper decoding prompt: only nudges Whisper-small toward simplified-Chinese Mandarin output.
# Keep it short; a long vocabulary list biased Whisper-small toward wrong homophones (e.g. 瓶子 -> 瓢子).
WHISPER_PROMPT_TEXT = "以下是普通话的句子。"

VOICE_HALLUCINATION_SUBSTRINGS = (
    "字幕", "索兰娅", "优优", "点赞", "订阅", "感谢观看", "谢谢观看", "感谢收看",
    "请不吝", "转发", "打赏", "明镜", "Amara", "Thank you", "Thanks for watching",
    "MBC", "Subtitles", "subtitles", "by bwd", "bwd6", "bwd",
)

VOICE_HALLUCINATION_EXACT = {
    "谢谢", "謝謝", "谢谢大家", "謝謝大家", "感谢", "感謝", "you", "bye",
}

_FILLER_CHARS = set("嗯啊哦呃唉喂哈唔哎 ")
_PUNCT = str.maketrans("", "", "。，！？.,!? ")


def _is_noise_or_hallucination(text: str) -> bool:
    """True for empty text, pure filler sounds and the phrases Whisper typically hallucinates on silence.
    Anything else goes to the policy unchanged."""
    t = text.translate(_PUNCT).strip()
    if not t or set(t) <= _FILLER_CHARS:
        return True
    tl = t.lower()
    return tl in VOICE_HALLUCINATION_EXACT or any(bad.lower() in tl for bad in VOICE_HALLUCINATION_SUBSTRINGS)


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


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _decode_rgb_wire(pack: Tuple[bytes, int, int]) -> np.ndarray:
    raw, h, w = pack
    return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()


def _heatmap_to_png_b64(prob_2d: np.ndarray) -> str:
    img = heatmap_to_rgba(prob_2d, size=224)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return _b64(buf.getvalue())


# ---------------------------------------------------------------------------
# Simulator subprocess bridge
# ---------------------------------------------------------------------------
class SimBridge:
    def __init__(self) -> None:
        self.sim_python = RUNTIME_CFG["sim_python"]
        self.sim_root = RUNTIME_CFG["sim_root"]
        self.mujoco_gl = RUNTIME_CFG["mujoco_gl"]
        self.proc: Optional[subprocess.Popen] = None
        self.cmd_w: Optional[int] = None
        self.resp_r: Optional[int] = None
        # The worker checks this file between physics steps; its existence interrupts the running block.
        self.cancel_path = os.path.join(tempfile.gettempdir(), f"rua_demo_cancel_{os.getpid()}.flag")
        self.lock = threading.Lock()
        self._start_worker()

    def _start_worker(self) -> None:
        self.close()
        cmd_r, cmd_w = os.pipe()
        resp_r, resp_w = os.pipe()
        cmd = [
            self.sim_python,
            str(PKG_DIR / "sim_worker.py"),
            "--cmd-fd", str(cmd_r),
            "--resp-fd", str(resp_w),
            "--sim-root", self.sim_root,
            "--mujoco-gl", self.mujoco_gl,
            "--cancel-path", self.cancel_path,
            "--display-size", str(RUNTIME_CFG["stream_size"]),
            "--display-wrist-size", str(RUNTIME_CFG["stream_wrist_size"]),
        ]
        self.proc = subprocess.Popen(
            cmd,
            pass_fds=(cmd_r, resp_w),
            stdout=subprocess.DEVNULL,
            stderr=sys.stderr,
        )
        os.close(cmd_r)
        os.close(resp_w)
        self.cmd_w = cmd_w
        self.resp_r = resp_r
        ready = _recv_frame(self.resp_r)
        if not ready.get("ok"):
            raise RuntimeError(f"Sim worker failed to start: {ready}")

    def request_cancel(self) -> None:
        with open(self.cancel_path, "wb") as f:
            f.write(b"1")

    def clear_cancel(self) -> None:
        # the worker also removes the file (on reset), so it may already be gone
        with contextlib.suppress(FileNotFoundError):
            os.remove(self.cancel_path)

    def call(
        self,
        payload: Dict[str, Any],
        on_frame: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start_worker()
            _send_frame(self.cmd_w, payload)
            while True:
                msg = _recv_frame(self.resp_r)
                if msg.get("event") == "frame":
                    if on_frame is not None:
                        on_frame(msg)
                    continue
                if not msg.get("ok"):
                    raise RuntimeError(msg.get("error", "Sim worker error"))
                return msg

    def close(self) -> None:
        self.clear_cancel()
        if self.proc is not None:
            if self.cmd_w is not None and self.proc.poll() is None:
                with contextlib.suppress(OSError):  # the worker may have exited already
                    _send_frame(self.cmd_w, {"cmd": "close"})
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
        for fd_attr in ("cmd_w", "resp_r"):
            fd = getattr(self, fd_attr)
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
                setattr(self, fd_attr, None)


# ---------------------------------------------------------------------------
# Lazy policy manager: loads on first use, unloads after being idle
# ---------------------------------------------------------------------------
class ModelManager:
    def __init__(self, device: torch.device, idle_unload_sec: int = 720) -> None:
        self.device = device
        self.idle_unload_sec = idle_unload_sec
        self.lock = threading.Lock()
        self.processor: Any = None
        self.model: Any = None
        self.last_used: float = time.time()

    def unload(self) -> None:
        with self.lock:
            self._unload_locked()

    def _unload_locked(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def gpu_status(self) -> Dict[str, Any]:
        active = MODEL_LABEL if self.model is not None else None
        if self.device.type != "cuda":
            return {"active_model": active, "alloc_gb": 0.0, "free_gb": 0.0, "total_gb": 0.0}
        free_b, total_b = torch.cuda.mem_get_info(self.device)
        alloc_b = torch.cuda.memory_allocated(self.device)
        return {
            "active_model": active,
            "alloc_gb": round(alloc_b / (1024**3), 2),
            "free_gb": round(free_b / (1024**3), 2),
            "total_gb": round(total_b / (1024**3), 2),
        }

    def check_idle_unload(self) -> bool:
        with self.lock:
            if self.model is not None and (time.time() - self.last_used) > self.idle_unload_sec:
                print(f"[Demo] Unloading idle model `{RUNTIME_CFG['model']}` to free GPU memory", flush=True)
                self._unload_locked()
                return True
        return False

    def ensure_loaded(self) -> Dict[str, Any]:
        with self.lock:
            return self._ensure_loaded_locked()

    def _ensure_loaded_locked(self) -> Dict[str, Any]:
        self.last_used = time.time()
        if self.model is not None:
            return {"reused": True, **self.gpu_status()}
        t0 = time.perf_counter()
        self.model, self.processor = load_onepass_policy(RUNTIME_CFG["model"], self.device)
        load_sec = time.perf_counter() - t0
        print(f"[Demo] Loaded `{RUNTIME_CFG['model']}` in {load_sec:.2f}s", flush=True)
        return {"reused": False, "load_sec": round(load_sec, 2), **self.gpu_status()}

    @torch.no_grad()
    def predict_one(self, wire_obs: Dict[str, Any]) -> Dict[str, Any]:
        # Hold the lock from the load check to the end of the forward pass so the idle reaper cannot unload
        # the model in between.
        with self.lock:
            self._ensure_loaded_locked()
            obs_item = {
                "instruction": wire_obs["instruction"],
                "receipt_text": wire_obs["receipt_text"],
                "agent_rgb": _decode_rgb_wire(wire_obs["agent_rgb"]),
                "wrist_rgb": _decode_rgb_wire(wire_obs["wrist_rgb"]),
                "history_pairs": [
                    (_decode_rgb_wire(h_ag), _decode_rgb_wire(h_wr), str(h_rec))
                    for (h_ag, h_wr, h_rec) in wire_obs["history_pairs"]
                ],
            }
            prompt_in = build_batched_obs_inputs(self.processor, [obs_item], device=self.device)

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()

            h_ctx, v_agent, v_wrist = self.model.extract_vlm_features(prompt_in)
            mh = self.model.mini_head
            pt = self.model.pointer_head
            res = mh.predict_autoregressive(
                h_ctx=h_ctx,
                v_agent=v_agent,
                v_wrist=v_wrist,
                pointer_head=pt,
                deterministic=True,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            vlm_ms = (time.perf_counter() - t0) * 1000.0

            slots = decode_action_block(int(res["block_len"][0].item()), res["fields"][0], offset_frame="cam_horiz")

            # Dense pointer heatmap of the first pointer slot, for the overlay (not part of the timed decision)
            heatmap_agent_b64: Optional[str] = None
            heatmap_wrist_b64: Optional[str] = None
            ptr_slot_idx = next(
                (i for i, s in enumerate(slots) if s.op in ("MOVE_TO_ANCHOR", "LOOK_AT", "GUARDED_PUSH")),
                None,
            )
            if ptr_slot_idx is not None:
                ctx_d, _ = mh.encode_context(h_ctx)
                vis_cache = pt.encode_views(v_agent, v_wrist)
                h_slots = mh.decode_slot_states_teacher_forced(
                    ctx_d, res["fields"][:, : len(slots), :], vis_cache["feats"]
                )
                op_id = res["fields"][:, ptr_slot_idx : ptr_slot_idx + 1, 0]
                q_op = mh.op_cond_norm(h_slots[:, ptr_slot_idx : ptr_slot_idx + 1, :] + mh.intra_op_emb(op_id))
                hm = pt.compute_dense_heatmap(q_op, vis_cache)[0, 0]  # (2, 112, 112)
                probs = F.softmax(hm.reshape(-1).float(), dim=0).reshape(2, 112, 112).cpu().numpy()
                heatmap_agent_b64 = _heatmap_to_png_b64(probs[0])
                heatmap_wrist_b64 = _heatmap_to_png_b64(probs[1])

            self.last_used = time.time()
            return {
                "wire_slots": [slot_to_wire(s) for s in slots],
                "slot_summaries": [slot_summary(s, i) for i, s in enumerate(slots)],
                "vlm_ms": round(vlm_ms, 1),
                "heatmap_agent_b64": heatmap_agent_b64,
                "heatmap_wrist_b64": heatmap_wrist_b64,
            }


# ---------------------------------------------------------------------------
# Server-side Whisper ASR (~0.5 GB of GPU memory)
# ---------------------------------------------------------------------------
class ServerWhisperASR:
    def __init__(self, model_dir: str, device: torch.device) -> None:
        self.model_dir = model_dir
        self.device = device
        self.lock = threading.Lock()
        self.processor: Any = None
        self.model: Any = None
        self.prompt_ids: Optional[torch.Tensor] = None
        self.last_used: float = 0.0

    def is_available(self) -> bool:
        """A local directory must contain the weights; anything else is treated as a Hub id."""
        if not self.model_dir:
            return False
        if os.path.isdir(self.model_dir):
            return os.path.isfile(os.path.join(self.model_dir, "model.safetensors")) or os.path.isfile(
                os.path.join(self.model_dir, "pytorch_model.bin")
            )
        return True

    def unload(self) -> None:
        with self.lock:
            self.model = None
            self.processor = None
            self.prompt_ids = None
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def ensure_loaded(self) -> None:
        with self.lock:
            self._ensure_loaded_locked()

    def _ensure_loaded_locked(self) -> None:
        self.last_used = time.time()
        if self.model is not None:
            return
        if not self.is_available():
            raise RuntimeError(f"Whisper weights not found at `{self.model_dir}` (set --whisper-model).")
        t0 = time.perf_counter()
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.processor = WhisperProcessor.from_pretrained(self.model_dir)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = WhisperForConditionalGeneration.from_pretrained(self.model_dir, dtype=dtype).to(self.device).eval()
        self.prompt_ids = self.processor.get_prompt_ids(WHISPER_PROMPT_TEXT, return_tensors="pt").to(self.device)
        # One short warm-up generation so the first real utterance does not pay for CUDA initialisation
        dummy = np.zeros(16000, dtype=np.float32)
        din = self.processor(dummy, sampling_rate=16000, return_tensors="pt").input_features.to(
            device=self.device, dtype=dtype
        )
        self.model.generate(din, language="zh", task="transcribe", max_new_tokens=4, prompt_ids=self.prompt_ids)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        print(f"[Demo ASR] Loaded Whisper `{self.model_dir}` on {self.device} in {time.perf_counter()-t0:.2f}s", flush=True)

    @torch.no_grad()
    def transcribe_pcm16(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> Tuple[str, float]:
        """Returns (text, asr_ms); text is empty for silence and for known Whisper hallucinations."""
        with self.lock:
            self._ensure_loaded_locked()
            audio = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            if audio.size < 1600:
                return "", 0.0
            # The page sends 16 kHz; resample anything else
            if sample_rate != 16000 and sample_rate > 0:
                import math

                from scipy.signal import resample_poly

                g = math.gcd(int(sample_rate), 16000)
                audio = resample_poly(audio, 16000 // g, int(sample_rate) // g).astype(np.float32)
            # Energy and peak gate: skip silence and faint background noise before running Whisper
            rms = float(np.sqrt(np.mean(audio * audio)))
            peak = float(np.max(np.abs(audio)))
            if rms < 0.008 or peak < 0.025:
                return "", 0.0

            t0 = time.perf_counter()
            inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
            feats = inputs.input_features.to(
                device=self.device,
                dtype=(torch.float16 if self.device.type == "cuda" else torch.float32),
            )
            gen_ids = self.model.generate(
                feats,
                language="zh",
                task="transcribe",
                max_new_tokens=64,
                do_sample=False,
                no_repeat_ngram_size=3,
                prompt_ids=self.prompt_ids,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            asr_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
            if _is_noise_or_hallucination(text):
                return "", asr_ms
            return text, asr_ms


# ---------------------------------------------------------------------------
# FastAPI + WebSocket control loop
# ---------------------------------------------------------------------------
app = FastAPI(title="RUA-JEV Real-Time Manipulation Demo")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_MGR = ModelManager(device=DEVICE, idle_unload_sec=720)
ASR_MGR = ServerWhisperASR(model_dir=DEFAULT_WHISPER_MODEL, device=DEVICE)
SIM_BRIDGE: Optional[SimBridge] = None
SIM_BRIDGE_LOCK = threading.Lock()
TASK_CATALOG: Dict[str, List[Dict[str, Any]]] = {}

GUARD_ZH = {
    "ok": "正常完成",
    "done": "任务成功",
    "empty_grasp": "空抓保护触发",
    "stalled": "卡阻保护触发",
    "precheck_table": "桌面碰撞拦截",
    "precheck_workspace": "工作空间越界拦截",
    "precheck_reach": "臂展超限拦截",
    "precheck_depth": "深度异常拦截",
    "user_interrupt": "用户主动打断",
    "budget": "步数耗尽",
    "terminated": "策略提前终止",
}


def _get_sim() -> SimBridge:
    """One simulator worker shared by all clients; the lock keeps concurrent connects from starting two."""
    global SIM_BRIDGE, TASK_CATALOG
    with SIM_BRIDGE_LOCK:
        if SIM_BRIDGE is None:
            bridge = SimBridge()
            try:
                TASK_CATALOG = bridge.call({"cmd": "list_tasks"})["tasks"]
            except Exception:
                bridge.close()
                raise
            SIM_BRIDGE = bridge
        return SIM_BRIDGE


@app.on_event("startup")
async def _startup() -> None:
    # Free the GPU when nobody has used the demo for a while; the next request reloads.
    async def _reaper():
        while True:
            await asyncio.sleep(60)
            if MODEL_MGR.check_idle_unload():
                ASR_MGR.unload()

    asyncio.create_task(_reaper())


@app.get("/api/info")
async def api_info() -> JSONResponse:
    await asyncio.to_thread(_get_sim)
    return JSONResponse({"model": RUNTIME_CFG["model"], "tasks": TASK_CATALOG, "gpu": MODEL_MGR.gpu_status()})


@app.post("/api/unload")
async def api_unload() -> JSONResponse:
    await asyncio.to_thread(MODEL_MGR.unload)
    await asyncio.to_thread(ASR_MGR.unload)
    return JSONResponse({"ok": True, "gpu": MODEL_MGR.gpu_status()})


# There is one simulated arm, so one page controls it at a time. A new connection takes over: the previous page
# is told, closed with TAKEOVER_CLOSE_CODE (the page does not auto-reconnect on it), and its run is stopped first.
TAKEOVER_CLOSE_CODE = 4000
CONTROLLER: Dict[str, Any] = {"ws": None, "released": None}
CONTROLLER_LOCK = asyncio.Lock()


async def _take_control(ws: WebSocket) -> asyncio.Event:
    async with CONTROLLER_LOCK:
        prev_ws, prev_released = CONTROLLER["ws"], CONTROLLER["released"]
        if prev_ws is not None:
            with contextlib.suppress(WebSocketDisconnect, RuntimeError, OSError):
                await prev_ws.send_json({"type": "error", "error": "另一个页面接管了机械臂控制，此页面已断开。"})
                await prev_ws.close(code=TAKEOVER_CLOSE_CODE)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(prev_released.wait(), timeout=20.0)
        released = asyncio.Event()
        CONTROLLER.update(ws=ws, released=released)
        return released


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    released = await _take_control(ws)
    try:
        await _control_session(ws)
    finally:
        if CONTROLLER["ws"] is ws:
            CONTROLLER.update(ws=None, released=None)
        released.set()


async def _control_session(ws: WebSocket) -> None:
    loop = asyncio.get_running_loop()
    sim = await asyncio.to_thread(_get_sim)

    state: Dict[str, Any] = {
        "suite": "libero_goal",
        "task_id": 8,
        "trial_id": 40,
        "perturbation": "none",
        "obs": None,
        # True from the moment a run task is created until its `finally` block
        "running": False,
        "stop_requested": False,
        # a command received while running: the loop interrupts the block and replans with it
        "pending_instruction": None,
        "run_task": None,
        "call_count": 0,
        "stream_every_n": 3,
    }

    send_lock = asyncio.Lock()
    log_path = ROOT / "logs" / "demo_voice_calls.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def _record_call_log(event: Dict[str, Any]) -> None:
        row = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **event}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    async def send_json(payload: Dict[str, Any]) -> None:
        async with send_lock:
            # A closed socket raises WebSocketDisconnect, or RuntimeError/OSError depending on the server backend.
            # The receive loop handles the disconnect itself.
            with contextlib.suppress(WebSocketDisconnect, RuntimeError, OSError):
                await ws.send_json(payload)

    def emit_obs(obs: Dict[str, Any], status: str = "就绪", extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        msg = {
            "type": "obs",
            "status": status,
            "agent_jpg": _b64(obs["agent_jpg"]),
            "wrist_jpg": _b64(obs["wrist_jpg"]),
            "instruction": str(obs["instruction"]),
            "default_instruction": obs["default_instruction"],
            "receipt_text": obs["receipt_text"],
            "native_steps": obs["native_steps"],
            "max_steps": obs["max_steps"],
            "grip_cm": round(obs["proprio"]["grip_cm"], 2),
            "eef_world": [round(x, 3) for x in obs["proprio"]["eef_world"]],
            "done": obs["done"],
            "success": obs["success"],
            "suite": obs["suite"],
            "task_id": obs["task_id"],
            "trial_id": obs["trial_id"],
            "perturbation": obs["perturbation"],
            "running": state["running"],
            "call_count": state["call_count"],
            "gpu": MODEL_MGR.gpu_status(),
        }
        if extra:
            msg.update(extra)
        return msg

    def start_run(max_calls: int, single_block: bool = False) -> None:
        # Set synchronously so a message handled before the task first runs sees it as running.
        state["running"] = True
        state["stop_requested"] = False
        sim.clear_cancel()
        state["run_task"] = asyncio.create_task(run_autonomous_loop(max_calls=max_calls, single_block=single_block))

    async def stop_running(timeout: float = 15.0) -> bool:
        """Ask the run task to stop and wait for it. The task's own `finally` clears the cancel file and the
        running flag. Returns False if it is still alive after `timeout` (it stops at its next check)."""
        state["stop_requested"] = True
        task = state["run_task"]
        if task is None or task.done():
            sim.clear_cancel()
            return True
        sim.request_cancel()
        await asyncio.wait({task}, timeout=timeout)  # unlike wait_for, does not cancel the task on timeout
        if not task.done():
            return False
        sim.clear_cancel()  # in case the request landed after the task's own clear
        return True

    async def do_reset(
        suite: str,
        task_id: int,
        trial_id: int,
        perturbation: str,
        custom_instruction: Optional[str] = None,
    ) -> None:
        if not await stop_running():
            await send_json({"type": "error", "error": "上一轮执行仍在停止中，请稍后再重置。"})
            return
        suite_zh = "空间抓取 (Spatial)" if suite == "libero_spatial" else "多技能任务 (Goal)"
        await send_json({"type": "status", "status": f"正在重置场景：{suite_zh} 任务 {task_id}（测试局 #{trial_id}）..."})
        resp = await asyncio.to_thread(
            sim.call,
            {
                "cmd": "reset",
                "spec": {
                    "suite": suite,
                    "task_id": task_id,
                    "trial_id": trial_id,
                    "perturbation": perturbation,
                    "custom_instruction": custom_instruction,
                },
            },
        )
        obs = resp["obs"]
        state["suite"] = suite
        state["task_id"] = task_id
        state["trial_id"] = trial_id
        state["perturbation"] = perturbation
        state["obs"] = obs
        state["call_count"] = 0
        await send_json(emit_obs(obs, status="场景已就绪 — 点击下方开启语音，直接对机械臂说话"))

    async def run_autonomous_loop(max_calls: int = 12, single_block: bool = False) -> None:
        try:
            await send_json({"type": "status", "status": f"正在准备模型 {MODEL_LABEL}..."})
            load_info = await asyncio.to_thread(MODEL_MGR.ensure_loaded)
            if not load_info["reused"]:
                await send_json(
                    {
                        "type": "log",
                        "level": "info",
                        "text": f"模型 {MODEL_LABEL} 加载完成（耗时 {load_info['load_sec']} 秒，显存占用 {load_info['alloc_gb']} GB）",
                    }
                )

            calls_this_run = 0
            # A pending redirect always gets its turn, even if this command used up its call budget.
            while not state["stop_requested"] and (calls_this_run < max_calls or state["pending_instruction"]):
                # A command that arrived mid-run: switch the instruction on the current table and replan.
                if state["pending_instruction"]:
                    new_txt = state["pending_instruction"]
                    state["pending_instruction"] = None
                    sim.clear_cancel()  # the cancel that interrupted the previous block must not hit the new one
                    resp = await asyncio.to_thread(sim.call, {"cmd": "set_instruction", "text": new_txt})
                    state["obs"] = resp["obs"]
                    calls_this_run = 0
                    await send_json(emit_obs(resp["obs"], status=f"已中途切换目标 -> 「{new_txt}」"))

                obs = state["obs"]
                if obs is None or obs["done"]:
                    break

                await send_json({"type": "status", "status": "视觉语言模型正在单次前向推理..."})
                pred = await asyncio.to_thread(MODEL_MGR.predict_one, obs)
                if state["stop_requested"]:
                    break

                state["call_count"] += 1
                calls_this_run += 1

                # Send the plan and heatmap before the arm starts moving
                await send_json(
                    {
                        "type": "plan",
                        "call_idx": state["call_count"],
                        "vlm_ms": pred["vlm_ms"],
                        "slots": pred["slot_summaries"],
                        "heatmap_agent_b64": pred["heatmap_agent_b64"],
                        "heatmap_wrist_b64": pred["heatmap_wrist_b64"],
                        "gpu": MODEL_MGR.gpu_status(),
                    }
                )

                # Forward the worker's frames to the browser while System-0 executes the block
                def _on_frame(fmsg: Dict[str, Any]) -> None:
                    asyncio.run_coroutine_threadsafe(
                        send_json(
                            {
                                "type": "frame",
                                "agent_jpg": _b64(fmsg["agent_jpg"]),
                                "wrist_jpg": _b64(fmsg["wrist_jpg"]),
                                "slot_idx": fmsg["slot_idx"],
                                "slot_op": fmsg["slot_op"],
                                "native_steps": fmsg["native_steps"],
                                "max_steps": fmsg["max_steps"],
                                "grip_cm": round(fmsg["grip_cm"], 2),
                                "eef_world": [round(x, 3) for x in fmsg["eef_world"]],
                            }
                        ),
                        loop,
                    )

                step_resp = await asyncio.to_thread(
                    sim.call,
                    {
                        "cmd": "step_block",
                        "slots": pred["wire_slots"],
                        "stream_every_n": state["stream_every_n"],
                        "stream_size": RUNTIME_CFG["stream_size"],
                        "stream_quality": RUNTIME_CFG["stream_quality"],
                        "stream_wrist_size": RUNTIME_CFG["stream_wrist_size"],
                    },
                    _on_frame,
                )
                new_obs = step_resp["obs"]
                res = step_resp["result"]
                state["obs"] = new_obs

                g_zh = GUARD_ZH.get(res["guard_reason"], res["guard_reason"])
                res["guard_reason_zh"] = g_zh

                _record_call_log({
                    "event": "block_exec",
                    "model": RUNTIME_CFG["model"],
                    "instruction": str(new_obs["instruction"]),
                    "call_idx": state["call_count"],
                    "vlm_ms": pred["vlm_ms"],
                    "slots": [f"{s['op']}({s['detail']})" for s in pred["slot_summaries"]],
                    "m": res["effective_prefix_m"],
                    "L": res["requested_len"],
                    "guard": res["guard_reason"],
                    "terminated_by_policy": res["terminated_by_policy"],
                    "success": bool(new_obs["success"]),
                    "grip_cm": round(new_obs["proprio"]["grip_cm"], 2),
                    "eef": [round(x, 3) for x in new_obs["proprio"]["eef_world"]],
                })

                if new_obs["success"]:
                    status_str = "任务执行成功！"
                elif res["terminated_by_policy"]:
                    status_str = "模型自主完成并停机（TERMINATE）"
                elif res["cancelled"]:
                    status_str = "已被用户实时打断"
                elif res["guard_triggered"]:
                    status_str = f"System-0 守卫：{g_zh} → 正在重新规划..."
                else:
                    status_str = (
                        f"已执行 {res['effective_prefix_m']}/{res['requested_len']} 步动作（{res['block_native_steps']} 物理步）"
                    )
                await send_json(emit_obs(new_obs, status=status_str, extra={"block_result": res}))

                # No await between these checks and the `finally` below, so a command cannot slip in between.
                if state["pending_instruction"] and not state["stop_requested"]:
                    continue
                if new_obs["done"] or single_block or res["cancelled"]:
                    break

        except Exception as exc:
            await send_json({"type": "error", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            state["running"] = False
            state["pending_instruction"] = None
            sim.clear_cancel()
            await send_json({"type": "run_state", "running": False, "gpu": MODEL_MGR.gpu_status()})

    async def handle_instruction(text: str, status: str, single_block: bool = False) -> None:
        if state["running"]:
            state["pending_instruction"] = text
            sim.request_cancel()
            await send_json({"type": "status", "status": f"实时打断改向 → OnePass 规划：「{text}」"})
            return
        # Commands continue on the current table; the scene is only reset by an explicit reset.
        resp = await asyncio.to_thread(sim.call, {"cmd": "set_instruction", "text": text})
        state["obs"] = resp["obs"]
        await send_json(emit_obs(resp["obs"], status=f"{status}：「{text}」"))
        start_run(max_calls=14, single_block=single_block)

    try:
        await send_json(
            {
                "type": "init",
                "active_model": RUNTIME_CFG["model"],
                "tasks": TASK_CATALOG,
                "active_suite": state["suite"],
                "active_task_id": state["task_id"],
                "gpu": MODEL_MGR.gpu_status(),
            }
        )
        await do_reset(state["suite"], state["task_id"], state["trial_id"], "none")

        while True:
            msg = await ws.receive_json()
            action = msg.get("action")

            if action == "reset":
                await do_reset(
                    suite=str(msg.get("suite", state["suite"])),
                    task_id=int(msg.get("task_id", state["task_id"])),
                    trial_id=int(msg.get("trial_id", state["trial_id"])),
                    perturbation=str(msg.get("perturbation", "none")),
                    custom_instruction=msg.get("instruction") or None,
                )

            elif action == "swap_live":
                was_running = state["running"]
                if not await stop_running():
                    await send_json({"type": "error", "error": "上一轮执行仍在停止中，请稍后再试。"})
                    continue
                resp = await asyncio.to_thread(sim.call, {"cmd": "swap_live"})
                state["obs"] = resp["obs"]
                pairs = resp["obs"]["swapped_pairs"]
                await send_json(emit_obs(resp["obs"], status=f"已实时交换桌面物体位置！（{len(pairs)} 组物体换位）"))
                if was_running and not state["obs"]["done"]:
                    start_run(max_calls=12)

            elif action == "command":
                # typed instruction (also used by scripts/promo/record_ws.py); the raw text goes to the policy
                raw_text = str(msg.get("instruction", "")).strip()
                single_block = bool(msg.get("single_block", False))
                if raw_text:
                    await handle_instruction(raw_text, "OnePass 端到端规划", single_block=single_block)
                elif not state["running"]:
                    start_run(max_calls=14, single_block=single_block)

            elif action == "voice_audio":
                # 16 kHz PCM16 from the page -> Whisper -> the transcript goes to the policy as is
                pcm_b64 = str(msg.get("pcm16_b64", ""))
                sr = int(msg.get("sample_rate", 16000))
                if not pcm_b64:
                    continue
                try:
                    pcm_bytes = base64.b64decode(pcm_b64)
                    text_heard, asr_ms = await asyncio.to_thread(ASR_MGR.transcribe_pcm16, pcm_bytes, sr)
                    await send_json({"type": "asr_result", "text": text_heard, "asr_ms": asr_ms})
                    if not text_heard:
                        continue
                    _record_call_log({"event": "asr", "text": text_heard, "asr_ms": asr_ms})
                    await handle_instruction(text_heard, "OnePass 端到端执行")
                except Exception as exc:
                    await send_json({"type": "error", "error": f"语音识别失败：{exc}"})

            elif action == "stop":
                state["pending_instruction"] = None
                if await stop_running():
                    await send_json({"type": "status", "status": "已紧急停止机械臂（快捷键 Esc）。"})
                else:
                    await send_json({"type": "error", "error": "已发出停止请求，但当前动作 15 秒内仍未结束，请稍候。"})

            elif action == "set_speed":
                state["stream_every_n"] = max(1, min(8, int(msg.get("stream_every_n", 3))))

    except WebSocketDisconnect:
        await stop_running()
    except Exception as exc:
        await stop_running()
        print(f"[Demo WS] Error: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Web UI (static page in onepass_demo/web/index.html)
# ---------------------------------------------------------------------------
HTML_PAGE = (PKG_DIR / "web" / "index.html").read_text(encoding="utf-8")


@app.get("/")
async def index() -> HTMLResponse:
    return HTMLResponse(HTML_PAGE)


def main() -> None:
    parser = argparse.ArgumentParser(description="RUA-JEV real-time voice manipulation demo server (OnePass-RUA-4B-Preview)")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Hugging Face Hub id or local directory of the merged OnePass-RUA model")
    parser.add_argument("--whisper-model", type=str, default=DEFAULT_WHISPER_MODEL, help="Whisper Hub id or local directory (empty string disables ASR)")
    parser.add_argument("--sim-python", type=str, default=sys.executable, help="Python executable that has LIBERO / robosuite / MuJoCo installed")
    parser.add_argument("--sim-root", type=str, default="", help="Optional directory containing LIBERO/ and libero_config/")
    parser.add_argument("--mujoco-gl", type=str, default="osmesa", choices=("osmesa", "egl", "glfw"))
    parser.add_argument("--stream-size", type=int, default=640, help="Pixel size of the main live view streamed to the browser (display only)")
    parser.add_argument("--stream-wrist-size", type=int, default=320, help="Pixel size of the streamed wrist view (shown as a small inset)")
    parser.add_argument("--stream-quality", type=int, default=85, help="JPEG quality of streamed frames")
    parser.add_argument("--no-preload", action="store_true", help="Load the model on the first request instead of at startup")
    args = parser.parse_args()

    RUNTIME_CFG["model"] = args.model
    RUNTIME_CFG["sim_python"] = args.sim_python
    RUNTIME_CFG["sim_root"] = args.sim_root
    RUNTIME_CFG["mujoco_gl"] = args.mujoco_gl
    RUNTIME_CFG["stream_size"] = args.stream_size
    RUNTIME_CFG["stream_quality"] = args.stream_quality
    RUNTIME_CFG["stream_wrist_size"] = args.stream_wrist_size
    ASR_MGR.model_dir = args.whisper_model

    if not args.no_preload:
        print(f"[Demo] Loading `{args.model}`...", flush=True)
        MODEL_MGR.ensure_loaded()

    if ASR_MGR.is_available():
        print(f"[Demo] Loading Whisper ASR (`{args.whisper_model}`)...", flush=True)
        try:
            ASR_MGR.ensure_loaded()
        except Exception as exc:  # typed commands still work; voice requests retry the load and report the error
            print(f"[Demo] Whisper could not be loaded, voice input unavailable until it loads: {exc}", flush=True)
    else:
        print("[Demo] Whisper ASR disabled (--whisper-model is empty or has no weights); typed commands only.", flush=True)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
