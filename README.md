# RUA-JEV — Real-Time 0-Token Voice Robotic Manipulation

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Model](https://img.shields.io/badge/Model-OnePass--RUA--4B--Preview-orange.svg)](#2-download-the-onepass-rua-4b-preview-checkpoint-137-mb)
[![Backbone](https://img.shields.io/badge/Backbone-Qwen3.5--4B-purple.svg)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![Latency](https://img.shields.io/badge/Policy_Forward-~75_ms_(0_tokens)-brightgreen.svg)](#speed-benchmark)

**Speak to a robot arm and watch it act at the speed of thought.**

**RUA-JEV** brings the Jev-style single-pass decision model, previously used for GUI agents (GUI-JEV), to **robot-use agents (RUA)**. This repository releases **`OnePass-RUA-4B-Preview`**, a **100% pure-neural**, real-time voice-controlled robotic manipulation model built on **Qwen3.5-4B** (it is not derived from the Jev model weights). By bypassing the 248K-vocabulary autoregressive `lm_head` and attaching a lightweight `<5M` causal multi-step action-block head + 2D Bayesian spatial heatmap pointer directly to a single VLM prefill pass (**0 decode tokens**), the model plans multi-step 3D manipulation blocks in **~75 ms** of model time (single NVIDIA H20, batch=1, merged LoRA; see [Speed Benchmark](#speed-benchmark) for exact conditions).

![RUA-JEV teaser](assets/rua_jev_teaser.png)

[![RUA-JEV demo: three spoken commands, one forward pass each](assets/rua_jev_demo.gif)](assets/rua_jev_promo.mp4)

<sub>Click the GIF for the full 33 s video (multi-turn voice control, side-by-side speed comparison with token-by-token decoding, and 8 tasks). All footage is real closed-loop LIBERO-Goal simulation, sped up for playback. The `ms` numbers are the measured model forward time of each decision; see the note under [Speed Benchmark](#speed-benchmark) for why they are higher than the isolated benchmark. The token-stream panel in the comparison is illustrative and paced at the measured vLLM median.</sub>

---

## Highlights

- **0-Decode-Token Policy (`~75 ms` / `~13 Hz`)**: Single VLM prefill + `~8.7 ms` causal mini-head (`4.34M` decoder + `0.91M` 2D heatmap pointer = `5.25M` total head parameters, `0.12%` of Qwen3.5-4B).
- **100% Pure-Neural Voice-to-Action Pipeline**:
  `Microphone -> Whisper-small (ASR) -> Raw Spoken Chinese/English Text -> OnePass-RUA-4B-Preview (0-Token) -> System-0 Physics Guard & Controller`
  Zero keyword rules, zero translation dictionaries, and zero hard-coded action macros.
- **2D Spatial Heatmap Grounding + RGB-D Unprojection**: Predicts dense `(2, 112, 112)` dual-view spatial heatmaps with foreground depth filtering (`fg_p25`) for robust tracking even when objects are swapped live mid-episode.
- **Non-Privileged System-0 Safety Guard**: Deterministic physical prechecks (`precheck_table`, `precheck_reach`, `stalled`, `empty_grasp`) stream compact text receipts back to the model for closed-loop recovery.
- **Rich Continuous Tabletop Control**: Supports atomic micro-controls (6 directions, gripper open/close, wrist rotation, instant `TERMINATE` stop), object hover/pointing, standalone picks, split-turn follow-up placement, cross-object pick-and-place, articulated drawers, stove knob control, and multi-stage compositional tasks on the same table without resetting.

---

## Architecture

```mermaid
flowchart LR
    MIC["User Voice (ZH / EN)"] --> ASR["Whisper-small ASR"]
    CAM["Dual-View RGB-D (Agentview + Wrist)"] --> VLM["Qwen3.5-4B Prefill (No 248K lm_head, 0 Decode Tokens)"]
    ASR --> VLM
    REC["System-0 Physical Receipt"] --> VLM
    VLM --> PTR["2D Spatial Heatmap Pointer (0.91M)"]
    VLM --> HEAD["Causal Multi-Step Mini-Head (4.34M, L <= 4)"]
    PTR --> HEAD
    HEAD --> SYS0["System-0 Non-Privileged Guard + IK Controller"]
    SYS0 --> SIM["LIBERO / MuJoCo Panda Arm"]
    SIM --> CAM
    SYS0 --> REC
```

---

## Speed Benchmark

Single NVIDIA H20 (`Batch=1`, merged LoRA, held-out real dual-view LIBERO observations). Latency = one policy decision (prefill + action head for OnePass; prefill + full decode for AR), measured with CUDA synchronization on an otherwise idle GPU; ASR and physics simulation are excluded:

| Method (Same `Qwen3.5-4B` Backbone) | Inference Stack | Output Length | Median Latency (p50) | Speedup vs. AR |
| :--- | :--- | :---: | :---: | :---: |
| **AR-JSON (Standard)** | HF Eager | ~130 tok | `3,713 ms` | `1.0×` |
| **AR-JSON (Standard)** | **vLLM (CUDA Graphs)** | ~133 tok | `609.4 ms` | `6.1×` |
| **AR-Compact (Bare Integers)** | **vLLM (CUDA Graphs)** | 54 tok | `260.0 ms` | `14.3×` |
| **OnePass-RUA (Ours)** | **HF Eager (0-Token)** | **0 tok** | **`75.5 ms`** | **`8.1×` vs vLLM-JSON / `3.45×` vs vLLM-54tok** |
| OnePass-RUA (Ours, *estimated*) | vLLM prefill + head (not measured end-to-end) | 0 tok | `~53.4 ms` (est.) | `11.4×` / `4.87×` (est.) |

> **Live-demo latency is higher than the isolated benchmark.** In the interactive demo and the promo video, each decision also feeds up to 3 previous dual-view frames plus their receipts into the prompt, and the GPU may be shared with other jobs. In the promo recording the per-decision model time was 73–154 ms (mean 108 ms, 18 decisions). Whisper ASR adds roughly 0.4–0.5 s per spoken command on top of that.

---

## Repository Structure

```text
RUA-JEV/
├── onepass_demo/
│   ├── action_schema.py       # 8 discrete primitives, 13-field schema, fg_p25 depth unprojection
│   ├── data_utils.py          # Non-privileged receipt formatting & camera metadata helpers
│   ├── model_onepass.py       # 0-token Qwen3.5 backbone wrapper, 2D Heatmap pointer & <5M causal head
│   ├── inference_utils.py     # Multimodal prompt builder & cross-Python wire serialization
│   ├── system0_executor.py    # Deterministic non-privileged System-0 guard & LIBERO execution loop
│   ├── sim_worker.py          # Streaming dual-view MuJoCo simulator subprocess (<50 ms cancel)
│   ├── server.py              # FastAPI + WebSocket voice demo server
│   ├── web/index.html         # Web UI (live view, heatmap pointer, action block, latency)
│   └── pear_protocol/         # Apache-2.0 MotionController (adapted from mit-han-lab/pear)
├── scripts/
│   ├── infer_once.py          # Minimal single-step 0-token inference script
│   ├── launch_demo.sh         # One-command server launcher
│   ├── render_showcase_grid.py # 3x4 multi-task grid video renderer (also provides sim/model helpers)
│   ├── record_promo.py        # Records raw promo footage: frames, heatmaps, measured latencies
│   └── promo/                 # HTML composer + headless-browser capture for the promo video & teaser
├── assets/                    # Teaser image, demo GIF, promo video
├── requirements.txt           # GPU / VLM / Web server dependencies (Python 3.11 / 3.12)
├── requirements-sim.txt       # LIBERO / MuJoCo simulator dependencies (Python 3.10)
└── LICENSE                    # Apache-2.0
```

---

## Quick Start

### 1. Install Dependencies

The demo server targets **Linux** (it hands pipe file descriptors to the simulator subprocess, which Windows `subprocess` does not support). On Windows, use WSL2.

Because `Qwen3.5` (PyTorch 2.5+ / Python 3.11–3.12) and `LIBERO / robosuite 1.4` (Python 3.10) often live in separate virtual environments, `server.py` automatically communicates with `sim_worker.py` over clean cross-Python binary pipes (`--sim-python`).

```bash
# (A) GPU / VLM / Demo Server Environment (Python 3.11 or 3.12)
python3 -m venv .venv-demo
source .venv-demo/bin/activate
pip install -r requirements.txt

# (B) LIBERO Simulator Environment (Python 3.10)
python3.10 -m venv .venv-sim
source .venv-sim/bin/activate
pip install -r requirements-sim.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
pip install -e LIBERO
```

### 2. Download the OnePass-RUA-4B-Preview Checkpoint (~137 MB)

Download the lightweight LoRA + `<5M` OnePass head weights (`onepass_rua_4b_preview.pt`) from Hugging Face Hub *(replace with your published Hub repo URL)* into `checkpoints/`:

```bash
mkdir -p checkpoints
# Example:
# huggingface-cli download <YOUR_ORG>/OnePass-RUA-4B-Preview onepass_rua_4b_preview.pt --local-dir checkpoints/
```

Base backbone weights (`Qwen/Qwen3.5-4B`) and optional ASR weights (`openai/whisper-small`) are loaded automatically from Hugging Face Hub or any local path.

### 3. Launch the Real-Time Voice Web Demo

```bash
source .venv-demo/bin/activate

python -m onepass_demo.server \
  --host 0.0.0.0 \
  --port 8765 \
  --base-model Qwen/Qwen3.5-4B \
  --ckpt-path checkpoints/onepass_rua_4b_preview.pt \
  --whisper-model openai/whisper-small \
  --sim-python /path/to/.venv-sim/bin/python
```

Open **`http://127.0.0.1:8765`** in Chrome/Edge (if running on a remote GPU server, forward the port via `ssh -N -L 8765:127.0.0.1:8765 <your-server>`), click **「🎙️ 开启实时语音」** (or hold **「按住说话」**), and speak naturally in Chinese or English!

### 4. Minimal Standalone Inference (No Simulator Required)

```bash
python scripts/infer_once.py \
  --base-model Qwen/Qwen3.5-4B \
  --ckpt-path checkpoints/onepass_rua_4b_preview.pt \
  --agent-img path/to/agentview.jpg \
  --wrist-img path/to/wrist.jpg \
  --instruction "把瓶子放到柜子上面"
```

---

## Example Voice Commands (LIBERO-Goal Tabletop)

Start with the commands in the first table; they are the ones shown in the promo video. The second table lists harder commands the model accepts but completes less reliably.

| Category | Example Spoken Commands |
| :--- | :--- |
| **Atomic Micro-Control** | `向前移动` · `向左移一点` · `向上抬高` · `关闭它的夹子` · `松开` · `向左旋转` · `停下` |
| **Object Hover / Pick** | `移到红酒瓶上方` · `去夹那个红色的盘子` · `夹起蓝色盒子` |
| **Pick & Place / Fixtures** | `把瓶子放到柜子上面` · `把瓶子放到酒架上` · `把奶油奶酪放进碗里` · `把红酒瓶放到红色盘子上` · `把柜子门拉开` · `打开灶台开关` |
| **Split-Turn Follow-Up** | `把瓶子夹起来` → `放到柜子上面` |

| Harder (lower success rate) | Example Spoken Commands |
| :--- | :--- |
| **Bowl / High Placement** | `把黑碗放到红色盘子上` · `把黑碗拿起来` → `放到灶台上` · `把红色盘子放到柜子上面` · `打开最上层抽屉` |
| **Multi-Stage Compositional** | `打开最上层抽屉把蓝色盒子放进去并关上` · `把奶油奶酪放进黑碗里，再把黑碗放到红色盘子上` · `把黑碗放到灶台上并打开灶台开关` · `帮我整理桌面` |

---

## Limitations & Scope

- `OnePass-RUA-4B-Preview` is a **preview checkpoint trained only on the LIBERO-Goal tabletop scene**; it is not a general-purpose manipulation model. This repository releases this checkpoint and the interactive simulation runtime only (LIBERO-Goal tabletop scene with calibrated RGB-D camera unprojection and discrete 8-primitive System-0 execution).
- Real-world deployment requires camera-to-base calibration and hardware-specific low-level impedance/IK safety guards.

---

## Acknowledgements & License

- Built on [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [OpenAI Whisper](https://huggingface.co/openai/whisper-small), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
- `onepass_demo/pear_protocol/motion_controller.py` is adapted from [PEAR](https://github.com/mit-han-lab/pear) under the Apache-2.0 License (see `onepass_demo/pear_protocol/NOTICE`).
- Code in this repository is released under the **Apache-2.0 License**.
