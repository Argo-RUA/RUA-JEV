"""
RUA-JEV Real-Time Voice-Controlled Robotic Manipulation Demo Server (OnePass-RUA-4B-Preview).

Open-source standalone demo server:
  - Pure-neural pipeline: Microphone -> Whisper-small (ASR) -> OnePass-RUA-4B-Preview (0-Token, ~75 ms) -> System-0
  - Live dual-view (`agentview` + `wrist`) streaming video + real-time 2D Bayesian spatial heatmap overlay
  - Instant mid-motion voice interrupt & live tabletop object swap
  - Configurable via CLI arguments or environment variables (zero hardcoded private paths!)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import copy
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
from PIL import Image

PKG_DIR = Path(__file__).resolve().parent
ROOT = PKG_DIR.parent
for _p in (str(ROOT), str(PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from onepass_demo.action_schema import ActionSlot
from onepass_demo.inference_utils import build_batched_obs_inputs, heatmap_to_rgba, slot_summary, slot_to_wire as _slot_to_wire
from onepass_demo.model_onepass import (
    DEFAULT_QWEN35_LORA_TARGETS,
    OnePassConfig,
    OnePassRUAModel,
    configure_qwen35_processor,
    decode_action_block,
)

_PICKLE_PROTOCOL = 4
_HEADER_STRUCT = struct.Struct("<Q")

# ---------------------------------------------------------------------------
# Configurable Runtime Paths (CLI flags override env vars; zero private paths!)
# ---------------------------------------------------------------------------
DEFAULT_MODEL_PATH = os.environ.get("ONEPASS_BASE_MODEL", "Qwen/Qwen3.5-4B")
DEFAULT_CKPT_PATH = os.environ.get(
    "ONEPASS_DEMO_CKPT", str(ROOT / "checkpoints" / "onepass_rua_4b_preview.pt")
)
DEFAULT_WHISPER_MODEL = os.environ.get("ONEPASS_WHISPER_MODEL", "openai/whisper-small")
DEFAULT_SIM_PYTHON = os.environ.get("ONEPASS_SIM_PYTHON", sys.executable)
DEFAULT_SIM_ROOT = os.environ.get("ONEPASS_SIM_ROOT", "")

RUNTIME_CFG: Dict[str, Any] = {
    "sim_python": DEFAULT_SIM_PYTHON,
    "sim_root": DEFAULT_SIM_ROOT,
    "mujoco_gl": os.environ.get("MUJOCO_GL", "osmesa"),
    # Live frames streamed to the browser while the arm moves (display only; model inputs are unaffected).
    # Sized to stay within ~1 MB/s so remote viewers (e.g. over an SSH tunnel) do not fall behind.
    "stream_size": 640,
    "stream_quality": 85,
    "stream_wrist_size": 320,
}

MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "onepass_rua_4b_preview": {
        "label": "OnePass-RUA-4B-Preview（纯神经 · 0-Token · ~75 ms）",
        "policy_type": "onepass",
        "suite_hint": "libero_goal",
        "model_path": DEFAULT_MODEL_PATH,
        "ckpt_path": DEFAULT_CKPT_PATH,
        "vram_gb": 9.5,
    },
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
    "谢谢", "謝謝", "谢谢大家", "謝謝大家", "感谢", "感謝",
    "好的", "好吧", "嗯好的", "嗯", "啊", "哦", "呃", "you", "You", "bye", "Bye",
}

_VALID_EN_CMD_WORDS = {
    "move", "up", "down", "left", "right", "forward", "backward", "back",
    "open", "close", "gripper", "release", "drop", "stop", "halt", "freeze",
    "pick", "grab", "put", "place", "push", "turn", "on", "off", "rotate",
    "bowl", "plate", "bottle", "wine", "cheese", "stove", "drawer", "cabinet",
    "rack", "table", "top", "middle", "home", "reset", "center", "swap", "tidy",
}


def _is_noise_or_hallucination(text: str) -> bool:
    """Filter ONLY empty silence / Whisper silence hallucinations; every real utterance goes RAW to OnePass!"""
    t = (
        text.strip()
        .replace("。", "")
        .replace("，", "")
        .replace("！", "")
        .replace("？", "")
        .replace(".", "")
        .replace(",", "")
        .replace("!", "")
        .replace("?", "")
        .strip()
    )
    if len(t) == 0:
        return True
    if t in VOICE_HALLUCINATION_EXACT or t.lower() in VOICE_HALLUCINATION_EXACT:
        return True
    if len(t) == 1 and t not in ("停", "上", "下", "左", "右", "前", "后", "後", "开", "開", "关", "關", "抓", "放"):
        return True
    if set(t) <= {"嗯", "啊", "哦", "呃", "唉", "喂", "哈", "唔", "哎", " "}:
        return True
    tl = t.lower()
    for bad in VOICE_HALLUCINATION_SUBSTRINGS:
        if bad.lower() in tl:
            return True
    # Reject pure short ASCII garbage (e.g. "by bwd6", "xf3", "aa") that contains no valid English command word
    if all(ord(ch) < 128 for ch in t):
        words = [w for w in tl.replace("-", " ").replace("_", " ").split() if w]
        if not words or not any(w in _VALID_EN_CMD_WORDS for w in words):
            return True
    return False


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


def _format_slot_summary(slot: ActionSlot, idx: int) -> Dict[str, Any]:
    return slot_summary(slot, idx)


def _heatmap_to_png_b64(prob_2d: np.ndarray) -> str:
    img = heatmap_to_rgba(prob_2d, size=224)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return _b64(buf.getvalue())


# ---------------------------------------------------------------------------
# Persistent Streaming Simulator Subprocess Bridge
# ---------------------------------------------------------------------------
class SimBridge:
    def __init__(
        self,
        sim_python: Optional[str] = None,
        sim_root: Optional[str] = None,
        mujoco_gl: Optional[str] = None,
    ) -> None:
        self.sim_python = sim_python or RUNTIME_CFG["sim_python"]
        self.sim_root = sim_root if sim_root is not None else RUNTIME_CFG["sim_root"]
        self.mujoco_gl = mujoco_gl or RUNTIME_CFG["mujoco_gl"]
        self.proc: Optional[subprocess.Popen] = None
        self.cmd_w: Optional[int] = None
        self.resp_r: Optional[int] = None
        self.cancel_path = os.path.join(tempfile.gettempdir(), f"rua_demo_cancel_{os.getpid()}.flag")
        self.lock = threading.Lock()
        self._start_worker(self.sim_root)

    def _start_worker(self, sim_root: str) -> None:
        self.close()
        self.sim_root = sim_root
        cmd_r, cmd_w = os.pipe()
        resp_r, resp_w = os.pipe()
        worker_script = str(PKG_DIR / "sim_worker.py")
        cmd = [
            self.sim_python,
            worker_script,
            "--cmd-fd", str(cmd_r),
            "--resp-fd", str(resp_w),
            "--sim-root", sim_root,
            "--mujoco-gl", self.mujoco_gl,
            "--cancel-path", self.cancel_path,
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

    def ensure_sim_root(self, need_pro: bool) -> None:
        _ = need_pro
        if self.proc is None or self.proc.poll() is not None:
            self._start_worker(self.sim_root)

    def request_cancel(self) -> None:
        try:
            with open(self.cancel_path, "wb") as f:
                f.write(b"1")
        except OSError:
            pass

    def clear_cancel(self) -> None:
        if os.path.exists(self.cancel_path):
            try:
                os.remove(self.cancel_path)
            except OSError:
                pass

    def call(
        self,
        payload: Dict[str, Any],
        on_frame: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start_worker(self.sim_root)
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
            try:
                if self.cmd_w is not None and self.proc.poll() is None:
                    _send_frame(self.cmd_w, {"cmd": "close"})
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        for fd_attr in ("cmd_w", "resp_r"):
            fd = getattr(self, fd_attr, None)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, fd_attr, None)


# ---------------------------------------------------------------------------
# Lazy Single-Model GPU Manager (Protects Co-Resident Experiments on GPU 0!)
# ---------------------------------------------------------------------------
class ModelManager:
    def __init__(self, device: torch.device, idle_unload_sec: int = 720) -> None:
        self.device = device
        self.idle_unload_sec = idle_unload_sec
        self.lock = threading.Lock()
        self.active_key: Optional[str] = None
        self.policy_type: str = "onepass"
        self.processor: Any = None
        self.model: Any = None
        self.recovery_mini_head: Any = None
        self.recovery_pointer_head: Any = None
        self.has_recovery_head: bool = False
        self.last_used: float = time.time()

    def unload(self) -> None:
        with self.lock:
            self._unload_locked()

    def _unload_locked(self) -> None:
        self.model = None
        self.processor = None
        self.recovery_mini_head = None
        self.recovery_pointer_head = None
        self.has_recovery_head = False
        self.active_key = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def gpu_status(self) -> Dict[str, Any]:
        if self.device.type != "cuda":
            return {"active_model": self.active_key, "alloc_gb": 0.0, "free_gb": 0.0, "total_gb": 0.0}
        free_b, total_b = torch.cuda.mem_get_info(self.device)
        alloc_b = torch.cuda.memory_allocated(self.device)
        return {
            "active_model": self.active_key,
            "alloc_gb": round(alloc_b / (1024**3), 2),
            "free_gb": round(free_b / (1024**3), 2),
            "total_gb": round(total_b / (1024**3), 2),
        }

    def check_idle_unload(self) -> bool:
        with self.lock:
            if self.model is not None and (time.time() - self.last_used) > self.idle_unload_sec:
                print(f"[Demo] Auto-unloading idle model `{self.active_key}` to free GPU 0 VRAM", flush=True)
                self._unload_locked()
                return True
        return False

    def ensure_loaded(self, model_key: str) -> Dict[str, Any]:
        if model_key not in MODEL_PRESETS:
            raise ValueError(f"Unknown model preset: {model_key}")
        with self.lock:
            self.last_used = time.time()
            if self.active_key == model_key and self.model is not None:
                return {"loaded": model_key, "reused": True, **self.gpu_status()}

            preset = MODEL_PRESETS[model_key]
            # Safety guard: check free GPU VRAM before loading a larger model
            self._unload_locked()
            if self.device.type == "cuda":
                free_gb = torch.cuda.mem_get_info(self.device)[0] / (1024**3)
                need_gb = float(preset["vram_gb"]) + 1.5
                if free_gb < need_gb:
                    raise RuntimeError(
                        f"GPU currently has {free_gb:.1f} GB free (needs ~{need_gb:.1f} GB for {model_key})."
                    )

            t0 = time.perf_counter()
            from transformers import AutoProcessor

            model_path = preset["model_path"]
            ckpt_path = preset["ckpt_path"]
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError(
                    f"Demo checkpoint not found at `{ckpt_path}`. "
                    f"Pass --ckpt-path /path/to/onepass_rua_4b_preview.pt or set ONEPASS_DEMO_CKPT."
                )

            processor = configure_qwen35_processor(AutoProcessor.from_pretrained(model_path))
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            sd = ckpt.get("policy_state_dict", ckpt.get("model_state_dict", ckpt))
            ckpt_args = ckpt.get("args", {})
            pointer_type = ckpt_args.get("pointer_type", "heatmap_2d")
            decoder_type = ckpt_args.get("decoder_type", "causal_mini_head")
            lora_r = int(ckpt_args.get("lora_r", 16))
            lora_alpha = int(ckpt_args.get("lora_alpha", 32))
            freeze_backbone = bool(ckpt_args.get("freeze_backbone", False))
            # Released weights: LoRA already merged into model_path; the .pt only holds the action heads.
            merged_backbone = bool(ckpt_args.get("merged_backbone", False))

            max_bl = int(ckpt_args.get("max_slots", 4)) if ckpt_args else 4
            if ckpt_args and ckpt_args.get("algo") == "single_step":
                max_bl = 1
            cfg = OnePassConfig(
                max_block_len=max_bl,
                pointer_type=pointer_type,
                decoder_type=decoder_type,
                use_value_head=any("value_head" in k for k in sd.keys()),
            )
            model = OnePassRUAModel.from_pretrained_qwen35(
                model_path=model_path,
                config=cfg,
                torch_dtype=torch.bfloat16,
                device_map={"": str(self.device)},
                use_lora=(not freeze_backbone and not merged_backbone),
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                freeze_backbone=freeze_backbone,
            )
            cur_sd = model.state_dict()
            compat_sd = {k: v for k, v in sd.items() if k in cur_sd and tuple(v.shape) == tuple(cur_sd[k].shape)}
            model.load_state_dict(compat_sd, strict=False)
            # Merge LoRA into backbone weights for true fast deployment (~75 ms)!
            if hasattr(model.backbone, "merge_and_unload"):
                model.backbone = model.backbone.merge_and_unload()
            model.eval()
            policy_type = "onepass"

            self.processor = processor
            self.model = model
            self.policy_type = policy_type
            self.active_key = model_key
            load_sec = time.perf_counter() - t0
            print(f"[Demo] Loaded `{model_key}` in {load_sec:.2f}s (merged LoRA)", flush=True)
            return {"loaded": model_key, "reused": False, "load_sec": round(load_sec, 2), **self.gpu_status()}

    @torch.no_grad()
    def predict_one(
        self,
        model_key: str,
        wire_obs: Dict[str, Any],
        use_recovery: bool = False,
    ) -> Dict[str, Any]:
        self.ensure_loaded(model_key)
        with self.lock:
            self.last_used = time.time()
            obs_item = {
                "instruction": wire_obs["instruction"],
                "receipt_text": wire_obs["receipt_text"],
                "agent_rgb": _decode_rgb_wire(wire_obs["agent_rgb"]),
                "wrist_rgb": _decode_rgb_wire(wire_obs["wrist_rgb"]),
                "history_pairs": [
                    (_decode_rgb_wire(h_ag), _decode_rgb_wire(h_wr), str(h_rec))
                    for (h_ag, h_wr, h_rec) in wire_obs.get("history_pairs", [])
                ],
            }
            pad_side = "left" if self.policy_type == "ar_json" else None
            prompt_in = build_batched_obs_inputs(
                self.processor, [obs_item], device=self.device, padding_side=pad_side
            )

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()

            heatmap_agent_b64: Optional[str] = None
            heatmap_wrist_b64: Optional[str] = None
            raw_text: Optional[str] = None
            routed_recovery = False

            h_ctx, v_agent, v_wrist = self.model.extract_vlm_features(prompt_in)
            mh = self.model.mini_head
            pt = self.model.pointer_head
            res = mh.predict_autoregressive(
                h_ctx=h_ctx,
                v_agent=v_agent,
                v_wrist=v_wrist,
                pointer_head=pt,
                deterministic=True,
                temperature=0.0,
                force_block_len=None,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            vlm_ms = (time.perf_counter() - t0) * 1000.0

            slots = decode_action_block(
                int(res["block_len"][0].item()), res["fields"][0], offset_frame="cam_horiz"
            )
            parse_ok = True
            gen_tokens = 0

            # Extract live 2D spatial heatmap for the first pointer slot
            try:
                ptr_slot_idx = next(
                    (i for i, s in enumerate(slots) if s.op in ("MOVE_TO_ANCHOR", "LOOK_AT", "GUARDED_PUSH")),
                    None,
                )
                if ptr_slot_idx is not None and hasattr(pt, "compute_dense_heatmap"):
                    ctx_d, _, _ = mh.encode_context(h_ctx)
                    vis_cache = pt.encode_views(v_agent, v_wrist)
                    h_slots = mh.decode_slot_states_teacher_forced(
                        ctx_d, res["fields"][:, : len(slots), :], vis_cache["feats"]
                    )
                    op_id = res["fields"][:, ptr_slot_idx : ptr_slot_idx + 1, 0]
                    q_op = mh.op_cond_norm(
                        h_slots[:, ptr_slot_idx : ptr_slot_idx + 1, :] + mh.intra_op_emb(op_id)
                    )
                    hm = pt.compute_dense_heatmap(q_op, vis_cache)[0, 0]  # (2, 112, 112)
                    probs = F.softmax(hm.reshape(-1).float(), dim=0).reshape(2, 112, 112).cpu().numpy()
                    heatmap_agent_b64 = _heatmap_to_png_b64(probs[0])
                    heatmap_wrist_b64 = _heatmap_to_png_b64(probs[1])
            except Exception as exc:
                print(f"[Demo] Heatmap overlay skipped: {exc}", flush=True)

            return {
                "slots": slots,
                "wire_slots": [_slot_to_wire(s) for s in slots],
                "slot_summaries": [_format_slot_summary(s, i) for i, s in enumerate(slots)],
                "vlm_ms": round(vlm_ms, 1),
                "parse_ok": bool(parse_ok),
                "gen_tokens": gen_tokens,
                "raw_text": raw_text,
                "routed_recovery": routed_recovery,
                "heatmap_agent_b64": heatmap_agent_b64,
                "heatmap_wrist_b64": heatmap_wrist_b64,
            }


# ---------------------------------------------------------------------------
# Server-Side Real-Time Whisper ASR (Runs on H20 GPU 0, ~0.5 GB VRAM, ~60ms!)
# ---------------------------------------------------------------------------
class ServerWhisperASR:
    def __init__(self, model_dir: str = DEFAULT_WHISPER_MODEL, device: torch.device = torch.device("cuda:0")) -> None:
        self.model_dir = model_dir
        self.device = device
        self.lock = threading.Lock()
        self.processor: Any = None
        self.model: Any = None
        self.last_used: float = 0.0

    def is_available(self) -> bool:
        if not self.model_dir:
            return False
        if os.path.isdir(self.model_dir):
            return os.path.isfile(os.path.join(self.model_dir, "model.safetensors")) or os.path.isfile(
                os.path.join(self.model_dir, "pytorch_model.bin")
            )
        return "/" in self.model_dir

    def unload(self) -> None:
        with self.lock:
            self.model = None
            self.processor = None
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def ensure_loaded(self) -> None:
        with self.lock:
            self.last_used = time.time()
            if self.model is not None:
                return
            if not self.is_available():
                raise RuntimeError("Whisper-small weights not found on server.")
            t0 = time.perf_counter()
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            self.processor = WhisperProcessor.from_pretrained(self.model_dir)
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self.model = WhisperForConditionalGeneration.from_pretrained(
                self.model_dir, dtype=dtype
            ).to(self.device).eval()
            self.prompt_ids: Optional[torch.Tensor] = None
            try:
                self.prompt_ids = self.processor.get_prompt_ids(
                    WHISPER_PROMPT_TEXT, return_tensors="pt"
                ).to(self.device)
            except Exception as exc:
                print(f"[Demo ASR] Whisper prompt_ids skipped: {exc}", flush=True)
                self.prompt_ids = None
            # 1-step CUDA warmup so user's very first spoken sentence is ~80-120 ms!
            dummy = np.zeros(16000, dtype=np.float32)
            din = self.processor(dummy, sampling_rate=16000, return_tensors="pt").input_features.to(
                device=self.device, dtype=dtype
            )
            warm_kw: Dict[str, Any] = dict(language="zh", task="transcribe", max_new_tokens=4)
            if self.prompt_ids is not None:
                warm_kw["prompt_ids"] = self.prompt_ids
            try:
                _ = self.model.generate(din, **warm_kw)
            except Exception:
                self.prompt_ids = None
                _ = self.model.generate(din, language="zh", task="transcribe", max_new_tokens=4)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            print(f"[Demo ASR] Loaded & warmed Whisper-small on {self.device} in {time.perf_counter()-t0:.2f}s (prompt_ids={self.prompt_ids is not None})", flush=True)

    @torch.no_grad()
    def transcribe_pcm16(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> Tuple[str, float]:
        self.ensure_loaded()
        with self.lock:
            self.last_used = time.time()
            audio = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            if audio.size < 1600:
                return "", 0.0
            # Resample to 16kHz if browser provided a different rate
            if sample_rate != 16000 and sample_rate > 0:
                from scipy.signal import resample_poly
                import math
                g = math.gcd(int(sample_rate), 16000)
                audio = resample_poly(audio, 16000 // g, int(sample_rate) // g).astype(np.float32)
            # Energy & peak gate: skip pure silence / faint background hiss before running Whisper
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
            # Bias Whisper natively via prompt_ids toward tabletop vocabulary (pure ASR conditioning, ZERO action rules!)
            gen_kw: Dict[str, Any] = dict(
                language="zh",
                task="transcribe",
                max_new_tokens=64,
                do_sample=False,
                no_repeat_ngram_size=3,
            )
            if getattr(self, "prompt_ids", None) is not None:
                gen_kw["prompt_ids"] = self.prompt_ids
            try:
                gen_ids = self.model.generate(feats, **gen_kw)
            except Exception:
                gen_kw.pop("prompt_ids", None)
                gen_ids = self.model.generate(feats, **gen_kw)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            asr_ms = (time.perf_counter() - t0) * 1000.0
            text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
            if _is_noise_or_hallucination(text):
                return "", round(asr_ms, 1)
            return text, round(asr_ms, 1)


# ---------------------------------------------------------------------------
# FastAPI + WebSocket Real-Time Control Loop
# ---------------------------------------------------------------------------
app = FastAPI(title="RUA-JEV Real-Time Manipulation Demo")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_MGR = ModelManager(device=DEVICE, idle_unload_sec=720)
ASR_MGR = ServerWhisperASR(model_dir=DEFAULT_WHISPER_MODEL, device=DEVICE)
SIM_BRIDGE: Optional[SimBridge] = None
TASK_CATALOG: Dict[str, List[Dict[str, Any]]] = {}


def _get_sim() -> SimBridge:
    global SIM_BRIDGE, TASK_CATALOG
    if SIM_BRIDGE is None:
        SIM_BRIDGE = SimBridge()
        TASK_CATALOG = SIM_BRIDGE.call({"cmd": "list_tasks"})["tasks"]
    return SIM_BRIDGE


@app.on_event("startup")
async def _startup() -> None:
    # Start background idle VRAM reaper so GPU 0 stays clean when nobody is interacting
    async def _reaper():
        while True:
            await asyncio.sleep(60)
            if MODEL_MGR.check_idle_unload():
                ASR_MGR.unload()

    asyncio.create_task(_reaper())


@app.get("/api/info")
async def api_info() -> JSONResponse:
    sim = await asyncio.to_thread(_get_sim)
    _ = sim
    return JSONResponse(
        {
            "models": {
                k: {"label": v["label"], "suite_hint": v["suite_hint"], "vram_gb": v["vram_gb"]}
                for k, v in MODEL_PRESETS.items()
                if os.path.isfile(v["ckpt_path"])
            },
            "tasks": TASK_CATALOG,
            "gpu": MODEL_MGR.gpu_status(),
        }
    )


@app.post("/api/unload")
async def api_unload() -> JSONResponse:
    await asyncio.to_thread(MODEL_MGR.unload)
    await asyncio.to_thread(ASR_MGR.unload)
    return JSONResponse({"ok": True, "gpu": MODEL_MGR.gpu_status()})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    loop = asyncio.get_running_loop()
    sim = await asyncio.to_thread(_get_sim)

    state: Dict[str, Any] = {
        "model_key": "onepass_rua_4b_preview",
        "suite": "libero_goal",
        "task_id": 8,
        "trial_id": 40,
        "perturbation": "none",
        "obs": None,
        "running": False,
        "stop_requested": False,
        "pending_instruction": None,
        "run_task": None,
        "call_count": 0,
        "stream_every_n": 3,
        "in_recovery_mode": False,
        "guard_hits": 0,
    }

    send_lock = asyncio.Lock()

    def _record_call_log(event: Dict[str, Any]) -> None:
        try:
            log_path = ROOT / "logs" / "demo_voice_calls.jsonl"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            row = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **event}
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass

    async def send_json(payload: Dict[str, Any]) -> None:
        async with send_lock:
            try:
                await ws.send_json(payload)
            except Exception:
                pass

    def emit_obs(obs: Dict[str, Any], status: str = "就绪", extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        inst_raw = str(obs["instruction"])
        msg = {
            "type": "obs",
            "status": status,
            "agent_jpg": _b64(obs["agent_jpg"]),
            "wrist_jpg": _b64(obs["wrist_jpg"]),
            "instruction": inst_raw,
            "instruction_zh": inst_raw,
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

    async def stop_running(wait: bool = True) -> None:
        state["stop_requested"] = True
        sim.request_cancel()
        task = state.get("run_task")
        if wait and task is not None and not task.done():
            try:
                await asyncio.wait_for(task, timeout=15.0)
            except Exception:
                pass
        sim.clear_cancel()
        state["running"] = False

    async def do_reset(
        suite: str,
        task_id: int,
        trial_id: int,
        perturbation: str,
        custom_instruction: Optional[str] = None,
    ) -> None:
        await stop_running(wait=True)
        suite_zh = "空间抓取 (Spatial)" if suite == "libero_spatial" else "多技能任务 (Goal)"
        await send_json({"type": "status", "status": f"正在重置场景：{suite_zh} 任务 {task_id}（测试局 #{trial_id}）..."})
        need_pro = bool(suite == "libero_spatial" and perturbation == "swap")

        def _reset_sync():
            sim.ensure_sim_root(need_pro)
            return sim.call(
                {
                    "cmd": "reset",
                    "spec": {
                        "suite": suite,
                        "task_id": task_id,
                        "trial_id": trial_id,
                        "perturbation": perturbation,
                        "custom_instruction": custom_instruction,
                    },
                }
            )["obs"]

        obs = await asyncio.to_thread(_reset_sync)
        state["suite"] = suite
        state["task_id"] = task_id
        state["trial_id"] = trial_id
        state["perturbation"] = perturbation
        state["obs"] = obs
        state["call_count"] = 0
        state["in_recovery_mode"] = False
        state["guard_hits"] = 0
        await send_json(emit_obs(obs, status="场景已就绪 — 点击下方开启语音，直接对机械臂说话"))

    async def run_autonomous_loop(max_calls: int = 12, single_block: bool = False) -> None:
        state["running"] = True
        state["stop_requested"] = False
        sim.clear_cancel()
        try:
            await send_json({"type": "status", "status": f"正在 H20 GPU 0 上准备模型 {state['model_key']}..."})
            load_info = await asyncio.to_thread(MODEL_MGR.ensure_loaded, state["model_key"])
            if not load_info.get("reused"):
                await send_json(
                    {
                        "type": "log",
                        "level": "info",
                        "text": f"模型 {state['model_key']} 加载完成（耗时 {load_info.get('load_sec')}秒，合并 LoRA，显存占用 {load_info['alloc_gb']} GB）",
                    }
                )

            calls_this_run = 0
            while not state["stop_requested"] and calls_this_run < max_calls:
                obs = state["obs"]
                if obs is None:
                    break
                if obs["done"]:
                    break

                # Apply any mid-execution user instruction redirect immediately!
                if state["pending_instruction"]:
                    new_txt = state["pending_instruction"]
                    state["pending_instruction"] = None
                    obs = await asyncio.to_thread(
                        sim.call, {"cmd": "set_instruction", "text": new_txt}
                    )
                    obs = obs["obs"]
                    state["obs"] = obs
                    await send_json(emit_obs(obs, status=f"已中途切换目标 -> 「{new_txt}」"))

                await send_json({"type": "status", "status": "视觉语言模型正在单次前向思考（0-Token 推理）..."})
                pred = await asyncio.to_thread(
                    MODEL_MGR.predict_one,
                    state["model_key"],
                    obs,
                    state["in_recovery_mode"],
                )

                if state["stop_requested"]:
                    break

                state["call_count"] += 1
                calls_this_run += 1

                # Push prediction + 2D Heatmap overlay + crosshairs IMMEDIATELY before arm moves!
                await send_json(
                    {
                        "type": "plan",
                        "call_idx": state["call_count"],
                        "model_key": state["model_key"],
                        "vlm_ms": pred["vlm_ms"],
                        "gen_tokens": pred["gen_tokens"],
                        "parse_ok": pred["parse_ok"],
                        "routed_recovery": pred["routed_recovery"],
                        "slots": pred["slot_summaries"],
                        "heatmap_agent_b64": pred["heatmap_agent_b64"],
                        "heatmap_wrist_b64": pred["heatmap_wrist_b64"],
                        "raw_text": pred["raw_text"],
                        "gpu": MODEL_MGR.gpu_status(),
                    }
                )

                # Stream live frames while System-0 executes the block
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

                # Asymmetric Dual-Head routing (if Dual-Head preset active)
                if res["guard_triggered"] and not res.get("cancelled"):
                    if res["guard_reason"] == "empty_grasp":
                        state["in_recovery_mode"] = True
                    else:
                        state["guard_hits"] += 1
                        if state["guard_hits"] >= 2:
                            state["in_recovery_mode"] = True
                elif not res["guard_triggered"]:
                    state["in_recovery_mode"] = False
                    state["guard_hits"] = 0

                guard_zh_map = {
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
                g_zh = guard_zh_map.get(res["guard_reason"], res["guard_reason"])
                res["guard_reason_zh"] = g_zh

                _record_call_log({
                    "event": "block_exec",
                    "model": state["model_key"],
                    "instruction": str(new_obs.get("instruction", "")),
                    "call_idx": state["call_count"],
                    "vlm_ms": pred["vlm_ms"],
                    "slots": [f"{s['op']}({s['detail']})" for s in pred["slot_summaries"]],
                    "m": res["effective_prefix_m"],
                    "L": res["requested_len"],
                    "guard": res["guard_reason"],
                    "terminated_by_policy": bool(res.get("terminated_by_policy")),
                    "success": bool(new_obs.get("success")),
                    "grip_cm": round(new_obs["proprio"]["grip_cm"], 2),
                    "eef": [round(x, 3) for x in new_obs["proprio"]["eef_world"]],
                })

                status_str = (
                    "任务执行成功！"
                    if new_obs["success"]
                    else (
                        "模型自主完成并停机（TERMINATE）"
                        if res.get("terminated_by_policy")
                        else (
                            "已被用户实时打断"
                            if res.get("cancelled")
                            else (
                                f"System-0 守卫：{g_zh} → 正在立刻重规划..."
                                if res["guard_triggered"]
                                else f"已执行 {res['effective_prefix_m']}/{res['requested_len']} 步动作（{res['block_native_steps']} 物理步）"
                            )
                        )
                    )
                )

                await send_json(
                    emit_obs(
                        new_obs,
                        status=status_str,
                        extra={"block_result": res},
                    )
                )

                if new_obs["done"] or single_block:
                    break

                if res.get("cancelled"):
                    if state["pending_instruction"]:
                        state["stop_requested"] = False
                        sim.clear_cancel()
                        continue
                    break

        except Exception as exc:
            await send_json({"type": "error", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            state["running"] = False
            sim.clear_cancel()
            await send_json({"type": "run_state", "running": False, "gpu": MODEL_MGR.gpu_status()})

    # Initial scene load on connect
    try:
        await send_json(
            {
                "type": "init",
                "models": {
                    k: {"label": v["label"], "suite_hint": v["suite_hint"], "vram_gb": v["vram_gb"]}
                    for k, v in MODEL_PRESETS.items()
                    if os.path.isfile(v["ckpt_path"])
                },
                "tasks": TASK_CATALOG,
                "active_model": state["model_key"],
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
                await stop_running(wait=True)
                resp = await asyncio.to_thread(sim.call, {"cmd": "swap_live"})
                state["obs"] = resp["obs"]
                pairs = resp["obs"].get("swapped_pairs", [])
                await send_json(
                    emit_obs(
                        resp["obs"],
                        status=f"已实时交换桌面物体位置！（{len(pairs)} 组物体换位）",
                    )
                )
                if was_running and not state["obs"]["done"]:
                    state["run_task"] = asyncio.create_task(run_autonomous_loop(max_calls=12))

            elif action == "set_model":
                mk = str(msg.get("model_key", "onepass_0p8b_aug"))
                if mk in MODEL_PRESETS:
                    await stop_running(wait=True)
                    state["model_key"] = mk
                    await send_json({"type": "status", "status": f"正在 GPU 0 上切换模型：{MODEL_PRESETS[mk]['label']}..."})
                    try:
                        info = await asyncio.to_thread(MODEL_MGR.ensure_loaded, mk)
                        await send_json(
                            {
                                "type": "log",
                                "level": "info",
                                "text": f"已切换至 {MODEL_PRESETS[mk]['label']}（当前显存占用 {info['alloc_gb']} GB）",
                            }
                        )
                        await send_json({"type": "status", "status": f"模型已就绪：{MODEL_PRESETS[mk]['label']}", "gpu": info})
                    except Exception as exc:
                        await send_json({"type": "error", "error": str(exc)})

            elif action == "command":
                # 100% pure neural pipeline: pass RAW user text straight to OnePass 4B (ZERO rules / ZERO hard-code!)
                raw_text = str(msg.get("instruction", "")).strip()
                single_block = bool(msg.get("single_block", False))
                if raw_text:
                    if state["running"]:
                        state["pending_instruction"] = raw_text
                        sim.request_cancel()
                        await send_json({"type": "status", "status": f"实时打断改向 → OnePass 规划：「{raw_text}」"})
                        continue
                    else:
                        # Continuous tabletop session: NEVER auto-reset table between voice commands!
                        resp = await asyncio.to_thread(sim.call, {"cmd": "set_instruction", "text": raw_text})
                        state["obs"] = resp["obs"]
                        await send_json(emit_obs(resp["obs"], status=f"OnePass 端到端规划：「{raw_text}」"))
                if not state["running"]:
                    state["run_task"] = asyncio.create_task(
                        run_autonomous_loop(max_calls=14, single_block=single_block)
                    )

            elif action == "voice_audio":
                # 100% pure neural pipeline: Audio -> Whisper-small (Neural) -> RAW text -> OnePass 4B (Neural) -> System-0!
                # ZERO keyword rules, ZERO translation dictionaries, ZERO hard-coded action primitives!
                pcm_b64 = str(msg.get("pcm16_b64", ""))
                sr = int(msg.get("sample_rate", 16000))
                if not pcm_b64:
                    continue
                try:
                    pcm_bytes = base64.b64decode(pcm_b64)
                    text_heard, asr_ms = await asyncio.to_thread(ASR_MGR.transcribe_pcm16, pcm_bytes, sr)
                    if not text_heard:
                        await send_json({"type": "asr_result", "text": "", "asr_ms": asr_ms})
                        continue

                    ignored = _is_noise_or_hallucination(text_heard)
                    _record_call_log({
                        "event": "asr",
                        "text": text_heard,
                        "asr_ms": asr_ms,
                        "ignored": ignored,
                    })
                    await send_json(
                        {
                            "type": "asr_result",
                            "text": text_heard,
                            "asr_ms": asr_ms,
                            "ignored": ignored,
                        }
                    )
                    if ignored:
                        continue

                    if state["running"]:
                        state["pending_instruction"] = text_heard
                        sim.request_cancel()
                        await send_json({"type": "status", "status": f"语音实时打断改向 → OnePass：「{text_heard}」"})
                    else:
                        # Continuous tabletop session: keep physical table state across consecutive voice commands!
                        resp = await asyncio.to_thread(sim.call, {"cmd": "set_instruction", "text": text_heard})
                        state["obs"] = resp["obs"]
                        await send_json(emit_obs(resp["obs"], status=f"OnePass 端到端执行：「{text_heard}」"))
                        state["run_task"] = asyncio.create_task(run_autonomous_loop(max_calls=14))
                except Exception as exc:
                    await send_json({"type": "error", "error": f"语音识别失败：{exc}"})

            elif action == "stop":
                state["pending_instruction"] = None
                await stop_running(wait=True)
                await send_json({"type": "status", "status": "已紧急停止机械臂（快捷键 Esc）。"})

            elif action == "unload_gpu":
                await stop_running(wait=True)
                await asyncio.to_thread(MODEL_MGR.unload)
                await asyncio.to_thread(ASR_MGR.unload)
                await send_json(
                    {
                        "type": "log",
                        "level": "info",
                        "text": "已从 GPU 0 卸载策略与 Whisper 语音模型，显存占用已清零。",
                    }
                )
                await send_json({"type": "status", "status": "模型已卸载，点击「开始执行」或说话会自动重新加载。", "gpu": MODEL_MGR.gpu_status()})

            elif action == "set_speed":
                state["stream_every_n"] = max(1, min(8, int(msg.get("stream_every_n", 3))))

    except WebSocketDisconnect:
        await stop_running(wait=False)
    except Exception as exc:
        await stop_running(wait=False)
        print(f"[Demo WS] Error: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Web UI (static page in onepass_demo/web/index.html)
# ---------------------------------------------------------------------------
HTML_PAGE = (PKG_DIR / "web" / "index.html").read_text(encoding="utf-8")


@app.get("/")
async def index() -> HTMLResponse:
    return HTMLResponse(HTML_PAGE)


def main() -> None:
    parser = argparse.ArgumentParser(description="RUA-JEV Real-Time Voice Manipulation Demo Server (OnePass-RUA-4B-Preview)")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--base-model", type=str, default=DEFAULT_MODEL_PATH, help="Base Qwen3.5-4B HuggingFace ID or local path")
    parser.add_argument("--ckpt-path", type=str, default=DEFAULT_CKPT_PATH, help="Path to the OnePass-RUA-4B-Preview checkpoint (.pt)")
    parser.add_argument("--whisper-model", type=str, default=DEFAULT_WHISPER_MODEL, help="Whisper-small HF ID or local directory (empty to disable ASR)")
    parser.add_argument("--sim-python", type=str, default=DEFAULT_SIM_PYTHON, help="Python executable that has LIBERO / robosuite / MuJoCo installed")
    parser.add_argument("--sim-root", type=str, default=DEFAULT_SIM_ROOT, help="Optional directory containing LIBERO & libero_config")
    parser.add_argument("--mujoco-gl", type=str, default=RUNTIME_CFG["mujoco_gl"], choices=("osmesa", "egl", "glfw"))
    parser.add_argument("--stream-size", type=int, default=640, help="Pixel size of the main live view streamed to the browser (display only)")
    parser.add_argument("--stream-wrist-size", type=int, default=320, help="Pixel size of the streamed wrist view (shown as a small inset)")
    parser.add_argument("--stream-quality", type=int, default=85, help="JPEG quality of streamed frames")
    parser.add_argument("--no-preload", action="store_true", help="Lazy-load model weights on first request instead of at startup")
    args = parser.parse_args()

    MODEL_PRESETS["onepass_rua_4b_preview"]["model_path"] = args.base_model
    MODEL_PRESETS["onepass_rua_4b_preview"]["ckpt_path"] = args.ckpt_path
    RUNTIME_CFG["sim_python"] = args.sim_python
    RUNTIME_CFG["sim_root"] = args.sim_root
    RUNTIME_CFG["mujoco_gl"] = args.mujoco_gl
    RUNTIME_CFG["stream_size"] = args.stream_size
    RUNTIME_CFG["stream_quality"] = args.stream_quality
    RUNTIME_CFG["stream_wrist_size"] = args.stream_wrist_size
    ASR_MGR.model_dir = args.whisper_model

    if not args.no_preload and os.path.isfile(args.ckpt_path):
        print(f"[Demo] Preloading OnePass-RUA-4B-Preview from `{args.ckpt_path}`...", flush=True)
        MODEL_MGR.ensure_loaded("onepass_rua_4b_preview")
    elif not os.path.isfile(args.ckpt_path):
        print(f"[Demo] Warning: checkpoint not found at `{args.ckpt_path}`. Pass --ckpt-path to load weights.", flush=True)

    if ASR_MGR.is_available():
        try:
            print(f"[Demo] Preloading Whisper ASR (`{args.whisper_model}`)...", flush=True)
            ASR_MGR.ensure_loaded()
        except Exception as exc:
            print(f"[Demo] Whisper preload skipped: {exc}", flush=True)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
