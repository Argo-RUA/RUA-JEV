<div align="center">

# RUA-JEV

**Talk to a robot arm. It decides in one forward pass, with zero decoded tokens.**

[![Project Page](https://img.shields.io/badge/Project_Page-argo--rua.github.io-2457d6.svg)](https://argo-rua.github.io/RUA-JEV/)
[![Model](https://img.shields.io/badge/🤗_Model-OnePass--RUA--4B--Preview-ffd21e.svg)](https://huggingface.co/Argo-RUA/OnePass-RUA-4B-Preview)
[![License](https://img.shields.io/badge/License-Apache_2.0-6f6b63.svg)](LICENSE)
[![Decision](https://img.shields.io/badge/One_decision-75_ms_·_0_tokens-1f8a4c.svg)](#speed)

<a href="https://argo-rua.github.io/RUA-JEV/"><img src="assets/preview_grid.webp" alt="Six tasks running together in real time, each decision labeled with its measured latency" width="100%"/></a>

<sub><b>Six tasks, real time.</b> Every decision shows its measured latency and the target the model pointed at.</sub>

</div>

**RUA-JEV** releases **`OnePass-RUA-4B-Preview`**, a robot-arm policy on Qwen3.5-4B that takes a text instruction and two camera views, together with a real-time web demo where you speak the instruction (Whisper turns it into text). Instead of writing its action as text, the model runs **one prefill**, skips the output layer, and reads a block of up to 4 actions plus a pixel pointer from the hidden states with a 5.2M-parameter head. One decision takes **~75 ms** on a single H20.

## Why it is fast

<img src="assets/rua_jev_architecture.png" alt="Text-action baseline versus OnePass-RUA" width="100%"/>

## Speed

Qwen3.5-4B, one NVIDIA H20, batch 1, time per decision:

| Qwen3.5-4B used as … | Output | Latency |
| :--- | :--- | ---: |
| **OnePass-RUA (ours, HF eager)** | **≤ 4 actions, 0 tokens** | **75.5 ms** |
| Fine-tuned, writes the action as JSON (vLLM) | ~133 tokens | 609 ms |
| Untuned zero-shot agent, thinking off (vLLM) | ~268 tokens | 1.12 s |
| Untuned zero-shot agent, thinking on (vLLM) | 6k to over 32k tokens | > 140 s (median) |

With thinking on, 4 of 10 scenes finished (24–45 s) and 6 hit the 32,768-token cap after about 142 s. A comparison with VLAs, world-action models and LLM agents is on the [project page](https://argo-rua.github.io/RUA-JEV/#speed).

## Quick start

```bash
# model server: Python 3.11/3.12
python3 -m venv .venv-demo && .venv-demo/bin/pip install -r requirements.txt
# simulator: Python 3.10, plus LIBERO (see below)
python3.10 -m venv .venv-sim && .venv-sim/bin/pip install -r requirements-sim.txt

source .venv-demo/bin/activate

python -m onepass_demo.server --port 8765 \
  --model Argo-RUA/OnePass-RUA-4B-Preview \
  --whisper-model openai/whisper-small \
  --sim-python .venv-sim/bin/python
```

Open http://127.0.0.1:8765 in Chrome or Edge, click **开启实时语音**, and try:

`把奶油奶酪放进碗里` · `把酒瓶放到柜子上面` · `把黑碗放到盘子上` · `打开灶台开关` (press 重置场景 before each)

<details>
<summary>More setup details</summary>

<br/>

- The server runs on **Linux** (WSL2 on Windows). The model and the simulator use separate virtual environments and talk over pipes (`--sim-python`). For LIBERO: `git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git && pip install -e LIBERO` in the Python 3.10 environment.
- Weights: [`Argo-RUA/OnePass-RUA-4B-Preview`](https://huggingface.co/Argo-RUA/OnePass-RUA-4B-Preview) (9.1 GB: Qwen3.5-4B with the LoRA merged in, plus `onepass_heads.pt`). `--model` takes the Hub id or a local copy (`hf download Argo-RUA/OnePass-RUA-4B-Preview --local-dir <dir>`). Whisper-small is downloaded separately.
- On a remote GPU server, use `ssh -N -L 8765:127.0.0.1:8765 <server>`; browsers only allow the microphone on `localhost` or HTTPS. Stream size: `--stream-size`, `--stream-wrist-size`, `--stream-quality`.
- One decision without the simulator: `python scripts/infer_once.py --agent-img a.jpg --wrist-img w.jpg --instruction "把奶油奶酪放进碗里"`
- `scripts/promo/` has the recorders and headless-browser composers used for the videos (`record_ws.py` with `tasks.example.json`, then `grid_compose.html` / `race_compose.html` via `capture.mjs`).

</details>

## Roadmap

- [x] Code and real-time web demo
- [x] Model weights on Hugging Face
- [ ] Technical report
- [ ] Training code and data generation pipeline
- [ ] More scenes and a broader evaluation

## Limitations

This is a preview release. With the compute we have, it has been trained and checked in one setting only:

- **One scene.** Trained and tested only on the LIBERO-Goal tabletop scene in simulation (one kitchen table, one Franka Panda arm). It is not a general-purpose manipulation model.
- **No large-scale evaluation yet.** The runs shown here are demonstrations. We have not yet evaluated it across many scenes, robots or task suites.
- **Simulation only.** It has not been tested on a real robot. Real deployment would also need camera calibration and hardware safety limits.

## License

Apache-2.0. Built on [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), [Whisper](https://huggingface.co/openai/whisper-small) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). `onepass_demo/pear_protocol/motion_controller.py` is adapted from [PEAR](https://github.com/mit-han-lab/pear) (Apache-2.0, see its `NOTICE`).
