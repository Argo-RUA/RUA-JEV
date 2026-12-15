<div align="center">

<img src="assets/rua_jev_teaser.png" alt="OnePass-RUA: speak once, and the arm decides its next block of actions in one forward pass" width="100%"/>

# RUA-JEV

### Talk to a robot arm. It decides in one forward pass, with zero decoded tokens.

[![License](https://img.shields.io/badge/License-Apache_2.0-2457d6.svg)](LICENSE)
[![Model](https://img.shields.io/badge/Model-OnePass--RUA--4B--Preview-1a1917.svg)](#2-get-the-checkpoint)
[![Backbone](https://img.shields.io/badge/Backbone-Qwen3.5--4B-6f6b63.svg)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![Decision](https://img.shields.io/badge/One_decision-75_ms_·_0_tokens-1f8a4c.svg)](#-speed)

[**Live demo video**](assets/rua_jev_live.mp4) &nbsp;·&nbsp; [**Promo video**](assets/rua_jev_promo.mp4) &nbsp;·&nbsp; [**Why it is fast**](#-why-it-is-fast) &nbsp;·&nbsp; [**Speed in context**](#speed-in-context) &nbsp;·&nbsp; [**Quick start**](#-quick-start)

</div>

<br/>

**RUA-JEV** brings the Jev-style single-pass decision model, previously used for GUI agents (GUI-JEV), to **robot-use agents (RUA)**. This repository releases **`OnePass-RUA-4B-Preview`**, a voice-controlled manipulation policy built on Qwen3.5-4B (not derived from the Jev model weights), together with the full real-time web demo.

Instead of making the VLM *write* its action as text, OnePass runs **one prefill**, skips the 248K-vocabulary `lm_head`, and reads the hidden states with a **5.25M-parameter head** that outputs a block of up to 4 actions and a 2D heatmap pointer. One decision takes **~75 ms** on a single H20, **8.1× faster** than the same backbone writing the same action as JSON.

<div align="center">
<a href="assets/rua_jev_promo.mp4"><img src="assets/rua_jev_demo.gif" alt="Three spoken commands on one table, one forward pass each" width="100%"/></a>
</div>

---

## 🎬 Videos

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="assets/rua_jev_live.mp4"><img src="assets/thumb_live.png" alt="Live demo: real-time screen recording" width="100%"/></a>
<br/><b>Live demo · real-time screen recording</b> (0:44)
<br/><sub>The released web UI, recorded in the browser while five spoken commands run end to end. Every segment is labeled with its true playback speed: real time from "speech recognized" to "arm starts moving", sped up while talking and executing.</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="assets/rua_jev_promo.mp4"><img src="assets/thumb_promo.png" alt="Promo: OnePass versus token-by-token decoding" width="100%"/></a>
<br/><b>Promo · OnePass vs. token-by-token decoding</b> (0:33)
<br/><sub>Multi-turn voice control on one table, a 5× slow-motion race against the same model writing JSON, and eight tasks. Footage is real closed-loop simulation; the token stream is illustrative and paced at the measured vLLM median.</sub>
</td>
</tr>
</table>

---

## ✨ Highlights

<table>
<tr>
<td width="33%" valign="top">

**⚡ 0 decoded tokens**<br/>
One Qwen3.5-4B prefill plus an 8.7 ms action head. No generation loop, no 248K-vocabulary projection.

</td>
<td width="33%" valign="top">

**🎯 Pixel-level pointing**<br/>
A 2 × 112 × 112 dual-view heatmap picks a pixel; RGB-D unprojection turns it into a 3D target.

</td>
<td width="33%" valign="top">

**🗣️ Plain speech in**<br/>
Microphone → Whisper-small → raw text → OnePass. No keyword rules, no translation tables, no action macros.

</td>
</tr>
<tr>
<td valign="top">

**🧩 Action blocks**<br/>
Each decision outputs 1–4 steps (move, grasp, push, rotate, retract, stop…), so the model is called only a few times per task.

</td>
<td valign="top">

**🛡️ System-0 guard**<br/>
Deterministic, non-privileged checks (table, reach, stall, empty grasp) send short text receipts back for closed-loop recovery.

</td>
<td valign="top">

**🖥️ Complete web demo**<br/>
FastAPI + WebSocket server, streaming simulator, and a browser UI that shows the heatmap, the action block, and the latency of every decision.

</td>
</tr>
</table>

---

## 🧠 Why it is fast

<div align="center">
<img src="assets/rua_jev_architecture.png" alt="Architecture: text-action baseline versus OnePass-RUA" width="100%"/>
</div>

<details>
<summary><b>Model details</b></summary>

<br/>

| Component | What it does | Size |
| :--- | :--- | :--- |
| Qwen3.5-4B + LoRA | One prefill over the command, the System-0 receipt, up to 3 history steps (2 views at 224 px, 49 tokens each) and the current agent + wrist views (448 px, 196 tokens each) | 4B (LoRA merged) |
| Causal mini-head | LenHead picks L ∈ {1,2,3,4}; a 2-layer causal Transformer (d = 384) decodes the slots; each slot has 13 small classifiers (op, offsets, orientation, gripper, …) | 4.34M |
| 2D heatmap pointer | Slot query × image tokens → 2 × 112 × 112 map, factorized into 392 patches × 64 sub-cells | 0.91M |
| System-0 | Unprojects the chosen pixel with depth, checks reach/contact, runs IK, writes a text receipt | rule-based, non-privileged |

```mermaid
flowchart LR
    MIC["Voice (ZH / EN)"] --> ASR["Whisper-small"]
    CAM["Agent + wrist RGB-D"] --> VLM["Qwen3.5-4B prefill<br/>(lm_head skipped, 0 tokens)"]
    ASR --> VLM
    REC["System-0 receipt"] --> VLM
    VLM --> PTR["2D heatmap pointer (0.91M)"]
    VLM --> HEAD["Causal mini-head (4.34M, L ≤ 4)"]
    PTR --> HEAD
    HEAD --> SYS0["System-0 guard + IK"]
    SYS0 --> SIM["LIBERO / MuJoCo Panda"]
    SIM --> CAM
    SYS0 --> REC
```

</details>

---

## 🚀 Speed

### Same backbone, same inputs

Single NVIDIA H20, batch 1, merged LoRA, held-out LIBERO observations, idle GPU. Latency = one policy decision (prefill + head for OnePass; prefill + full decode otherwise), with CUDA synchronization. ASR and simulation are excluded.

| Qwen3.5-4B used as … | Inference stack | Output per decision | Median latency | |
| :--- | :--- | :---: | :---: | :---: |
| **OnePass-RUA (ours)** | HF eager | **≤ 4-step action block, 0 tokens** | **75.5 ms** | — |
| Fine-tuned, writes the action as JSON | vLLM, CUDA graphs | ~133 tokens | 609 ms | 8.1× slower |
| Fine-tuned, writes bare integers | vLLM, CUDA graphs | 54 tokens | 260 ms | 3.4× slower |
| Fine-tuned, writes the action as JSON | HF eager | ~130 tokens | 3,713 ms | 49× slower |
| Untuned base model as a zero-shot agent, thinking off | vLLM, CUDA graphs | JSON plan, median 268 tokens | 1.12 s | 15× slower |
| Untuned base model as a zero-shot agent, thinking on | vLLM, CUDA graphs | did not finish within 4,096 tokens | > 16.7 s | > 220× slower |

<sub>The fine-tuned baselines were trained on the same data to write the same action block as text. The zero-shot rows give the untuned model the current two views and the command, list the same 8 primitives, and ask for JSON (`scripts/bench_base_llm_agent.py`, 10 scenes); only latency is compared, since its zero-shot plans are not executable. For reference, a 1-token prefill of the base model in vLLM takes 75 ms (p50), about the same as a full OnePass decision in HF eager.</sub>

> **In the live demo.** Each decision also feeds up to 3 history frames and receipts, so the per-decision model time in the live recording was **73–119 ms** (median 95 ms, 10 decisions) and Whisper-small took **69–123 ms** per command. From "speech recognized" to the first planned action the browser waited ~0.36 s, most of it network transfer over an SSH tunnel.

### Speed in context

How OnePass compares with other ways of driving a robot arm. These numbers come from each paper, on **different hardware and with different outputs per call**, so read them as orders of magnitude, not as a benchmark.

| Family | Method | Params | Reported latency per call | One call produces | Hardware |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **0-token VLM policy** | **OnePass-RUA (ours)** | 4B | **75.5 ms** | ≤ 4-step action block | H20 |
| VLA, autoregressive | [OpenVLA](https://arxiv.org/abs/2406.09246) | 7B | ~167 ms (6 Hz) | 1 action | RTX 4090 |
| VLA, autoregressive | [RT-2](https://arxiv.org/abs/2307.15818) | 55B | 330–1000 ms (1–3 Hz) | 1 action | TPU cloud service |
| VLA, autoregressive | [π0-FAST](https://arxiv.org/abs/2501.09747) | 3B | ~750 ms | ~1 s action chunk | RTX 4090 |
| VLA, flow / diffusion | [π0](https://arxiv.org/abs/2410.24164) | 3.3B | 73 ms | 50-step chunk | RTX 4090 |
| VLA, flow / diffusion | [GR00T N1](https://arxiv.org/abs/2503.14734) | 2.2B | 63.9 ms | 16-step chunk | L40 |
| VLA, flow / diffusion | [RDT-1B](https://arxiv.org/abs/2410.07864) | 1.2B | ~167 ms (6 Hz) | 64-step chunk | RTX 4090 |
| World-action model | [UniPi](https://arxiv.org/abs/2302.00111) (measured in [UVA](https://arxiv.org/abs/2503.00200)) | — | 24.07 s | 16 actions via video generation | L40 |
| World-action model | [Cosmos Policy](https://arxiv.org/abs/2601.16163) | 2B | 0.61 s (5 denoising steps) | action + future state + value | H100 |
| World-action model | [DreamZero](https://arxiv.org/abs/2602.15922) | 14B | 5.7 s naive / 150 ms optimized | 48-step chunk | GPU / GB200 + NVFP4 |
| World-action model | [Genie Envisioner](https://arxiv.org/abs/2508.05635) | 2B + 160M | 200 ms | 54-step chunk | RTX 4090 |
| LLM/VLM agent | [Text2Motion](https://arxiv.org/abs/2303.12153) | GPT-3.5 class | 2–10 s per query | one planning query | OpenAI API |
| LLM/VLM agent | [PEEK](https://arxiv.org/abs/2509.18282) | 3B | 4–6 s per query | path + mask points | RTX 3090 |

**Takeaway.** OnePass sits in the same per-call range as action-chunk VLAs such as π0 and GR00T N1, while keeping a general VLM that takes free-form multi-turn speech. It is one to two orders of magnitude faster than using an LLM/VLM as a text-writing agent, and 8× faster than the same backbone writing its actions as text.

<details>
<summary>Notes on the comparison</summary>

- Most VLA and world-model numbers are per action chunk; OpenVLA and RT-2 produce one action per call. Control frequencies obtained by executing chunks (e.g. "50 Hz") are not model latency and are not listed.
- Cloud and API numbers (RT-2, Text2Motion) include network time.
- World-model latency depends heavily on the inference stack: DreamZero goes from 5.7 s to 150 ms with distillation, NVFP4 and multi-GPU CFG.
- UniPi's number is a third-party measurement reported by UVA.
- OnePass numbers are measured by us on an H20 with HF eager; a vLLM prefill would be faster.

</details>

---

## 🗣️ Try these commands

The live demo video uses exactly these. The first three can be said back to back on one table; press **重置场景** before the other two.

| | Say | What happens |
| :---: | :--- | :--- |
| 1 | `向左移一点` → `向上抬高` | Small relative moves, one decision each |
| 2 | `把奶油奶酪放进碗里` | Pick and place in two 4-step blocks, then the model stops itself |
| 3 | `打开灶台开关` | Grasp the knob, rotate the wrist, release |
| 4 | `把柜子门拉开` | Grasp the handle and pull the drawer open |

<details>
<summary>More commands</summary>

<br/>

| Category | Commands |
| :--- | :--- |
| **Micro-control** | `向前移动` · `向左移一点` · `向上抬高` · `关闭它的夹子` · `松开` · `向左旋转` · `停下` |
| **Pick & place / fixtures** | `把奶油奶酪放进碗里` · `打开灶台开关` · `把柜子门拉开` · `把瓶子放到酒架上` · `把红酒瓶放到红色盘子上` |
| **Less reliable** | `把瓶子夹起来` → `放到柜子上面` · `把瓶子放到柜子上面` · `把黑碗放到红色盘子上` · `把黑碗拿起来` → `放到灶台上` · `打开最上层抽屉` |
| **Multi-stage (experimental)** | `打开最上层抽屉把蓝色盒子放进去并关上` · `把奶油奶酪放进黑碗里，再把黑碗放到红色盘子上` · `把黑碗放到灶台上并打开灶台开关` |

Long sessions without a reset get harder: earlier commands move objects and leave the arm in unusual poses.

</details>

---

## 🛠️ Quick start

### 1. Install

The demo server targets **Linux** (it hands pipe file descriptors to the simulator subprocess). On Windows, use WSL2. Qwen3.5 (Python 3.11–3.12) and LIBERO / robosuite 1.4 (Python 3.10) live in separate environments; the server talks to the simulator over binary pipes (`--sim-python`).

```bash
# (A) GPU / VLM / demo server (Python 3.11 or 3.12)
python3 -m venv .venv-demo && source .venv-demo/bin/activate
pip install -r requirements.txt

# (B) LIBERO simulator (Python 3.10)
python3.10 -m venv .venv-sim && source .venv-sim/bin/activate
pip install -r requirements-sim.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git && pip install -e LIBERO
```

### 2. Get the checkpoint

Download the LoRA + head weights (`onepass_rua_4b_preview.pt`, ~137 MB) into `checkpoints/`. Qwen3.5-4B and Whisper-small are loaded from the Hugging Face Hub or any local path.

```bash
mkdir -p checkpoints
# huggingface-cli download <YOUR_ORG>/OnePass-RUA-4B-Preview onepass_rua_4b_preview.pt --local-dir checkpoints/
```

### 3. Launch the web demo

```bash
source .venv-demo/bin/activate
python -m onepass_demo.server \
  --host 0.0.0.0 --port 8765 \
  --base-model Qwen/Qwen3.5-4B \
  --ckpt-path checkpoints/onepass_rua_4b_preview.pt \
  --whisper-model openai/whisper-small \
  --sim-python /path/to/.venv-sim/bin/python
```

Open **http://127.0.0.1:8765** in Chrome or Edge, click **开启实时语音** (or hold **按住说话**) and speak. On a remote GPU server, forward the port with `ssh -N -L 8765:127.0.0.1:8765 <server>`; browsers only allow the microphone on `localhost` or HTTPS. The live view is streamed at 640 px (`--stream-size`, `--stream-wrist-size`, `--stream-quality`) so it keeps up over a ~1 MB/s link.

### 4. Single decision, no simulator

```bash
python scripts/infer_once.py \
  --base-model Qwen/Qwen3.5-4B \
  --ckpt-path checkpoints/onepass_rua_4b_preview.pt \
  --agent-img path/to/agentview.jpg --wrist-img path/to/wrist.jpg \
  --instruction "把奶油奶酪放进碗里"
```

---

## 📁 Repository structure

```text
RUA-JEV/
├── onepass_demo/
│   ├── model_onepass.py       # 0-token Qwen3.5 wrapper, 2D heatmap pointer, <5M causal head
│   ├── action_schema.py       # 8 primitives, 13-field slots, depth unprojection
│   ├── inference_utils.py     # Prompt builder, wire format, heatmap rendering
│   ├── system0_executor.py    # Non-privileged System-0 guard and LIBERO execution loop
│   ├── sim_worker.py          # Streaming dual-view MuJoCo subprocess
│   ├── server.py              # FastAPI + WebSocket demo server (Whisper ASR, model manager)
│   ├── web/index.html         # Web UI
│   └── pear_protocol/         # MotionController adapted from mit-han-lab/pear (Apache-2.0)
├── scripts/
│   ├── infer_once.py          # Single-step inference
│   ├── launch_demo.sh         # One-command launcher
│   ├── bench_base_llm_agent.py # Base-model zero-shot agent latency (vLLM)
│   ├── record_promo.py        # Raw promo footage: frames, heatmaps, measured latencies
│   ├── render_showcase_grid.py # Multi-task grid renderer (also sim/model helpers)
│   └── promo/                 # Video/figure composers + headless-browser capture & live recorder
├── assets/                    # Teaser, architecture figure, GIF, both videos
├── requirements.txt           # Server / model dependencies (Python 3.11–3.12)
└── requirements-sim.txt       # LIBERO / MuJoCo dependencies (Python 3.10)
```

<details>
<summary>Rebuilding the videos and figures</summary>

<br/>

- **Promo:** `scripts/record_promo.py` records raw footage on a GPU; `scripts/promo/build_manifest.mjs` + `compose.html` lay it out; `scripts/promo/capture.mjs` renders it through headless Chrome/Edge into ffmpeg.
- **Live demo:** with the server running, `scripts/promo/record_live.mjs` opens the real web UI in a headless browser and feeds speech into its microphone pipeline (getUserMedia is replaced by a stream that plays WAV files), recording every frame and event; `build_live_manifest.mjs` + `live_compose.html` add captions, a real-time clock and speed labels; `capture.mjs --html live_compose.html` renders it.
- **Figures:** `teaser.html`, `architecture.html` and `thumb.html` are screenshot at device scale factor 2.

</details>

---

## ⚠️ Limitations

- `OnePass-RUA-4B-Preview` is a **preview checkpoint trained only on the LIBERO-Goal tabletop scene**. It is not a general-purpose manipulation model.
- Whisper-small sometimes mishears object names (for example 瓶子); a misheard noun sends the arm to the wrong object.
- Real-world deployment needs camera-to-base calibration and hardware-specific low-level safety (impedance, IK limits).

---

## 🙏 Acknowledgements & license

- Built on [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [Whisper](https://huggingface.co/openai/whisper-small) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
- `onepass_demo/pear_protocol/motion_controller.py` is adapted from [PEAR](https://github.com/mit-han-lab/pear) under Apache-2.0 (see `onepass_demo/pear_protocol/NOTICE`).
- Code is released under the **Apache-2.0 License**.
