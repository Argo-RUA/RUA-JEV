"""
Latency of the *untuned* Qwen3.5-4B used as an LLM robot agent (zero-shot), single GPU, batch 1, vLLM.

Same inputs as one OnePass decision (current agent + wrist view at 448 px + spoken instruction), and the
model is asked to write the next action block as JSON using the same 8 primitives.
Modes:
  prefill_1tok  : 1 output token (lower bound: prefill only)
  no_think      : enable_thinking=False, natural EOS
  think         : default chat template (thinking on), natural EOS, capped at --think-max tokens
Inputs are the first frame + first instruction of each task in a scripts/record_promo.py footage directory
(at most --max-samples tasks, in sorted order).
Writes <out>/base_llm_agent_latency<tag>.json with per-sample latency, output tokens and texts.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

SYSTEM = (
    "You control a Franka Panda robot arm on a kitchen tabletop. You see two images: image 1 is the fixed "
    "third-person camera, image 2 is the wrist camera. Choose the next 1-4 actions from these primitives:\n"
    "MOVE_TO_ANCHOR(cam, u, v, dx_cm, dy_cm, dz_cm, orient): move the gripper to the 3D point under pixel (u, v) "
    "of camera cam (u, v in [0,1]) plus an offset\n"
    "MOVE_DELTA(axis, dist_cm): small relative move along world_x/world_y/world_z\n"
    "GRIPPER(cmd): open or close\n"
    "LOOK_AT(cam, u, v)\nGUARDED_PUSH(cam, u, v, dx_cm, dy_cm, dz_cm)\nROTATE_WRIST(deg)\nRETRACT(z_cm)\nTERMINATE()\n"
    'Answer with JSON only: {"slots": [{"op": ..., ...}, ...]}'
)


def stats(xs):
    a = np.asarray(xs, dtype=np.float64)
    return {"n": int(a.size), "p50_ms": round(float(np.median(a)), 1), "mean_ms": round(float(a.mean()), 1),
            "min_ms": round(float(a.min()), 1), "max_ms": round(float(a.max()), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--footage", required=True, help="Directory written by scripts/record_promo.py (uses each task's first frame + instruction)")
    ap.add_argument("--out", default="bench_out")
    ap.add_argument("--think-max", type=int, default=32768, help="Token cap for the think mode")
    ap.add_argument("--max-samples", type=int, default=10, help="Number of footage tasks to time")
    ap.add_argument("--modes", default="prefill_1tok,no_think,think")
    ap.add_argument("--tag", default="")
    ap.add_argument("--gpu-mem", type=float, default=0.80, help="vLLM gpu_memory_utilization")
    args = ap.parse_args()

    import torch
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    samples = []
    for d in sorted(Path(args.footage).iterdir()):
        mp = d / "meta.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        ag = Image.open(d / "agent" / "000000.jpg").convert("RGB").resize((448, 448), Image.Resampling.BILINEAR)
        wr = Image.open(d / "wrist" / "000000.jpg").convert("RGB").resize((448, 448), Image.Resampling.BILINEAR)
        samples.append({"id": d.name, "instruction": meta["spec"]["turns"][0], "ag": ag, "wr": wr})
    samples = samples[: args.max_samples]
    if not samples:
        raise SystemExit(f"no <task>/meta.json found under {args.footage}")

    proc = AutoProcessor.from_pretrained(args.model)

    def prompt(s, think):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": f"Instruction: {s['instruction']}"}]}]
        p = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think)
        return {"prompt": p, "multi_modal_data": {"image": [s["ag"], s["wr"]]}}

    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_mem, max_model_len=max(8192, args.think_max + 1024),
              limit_mm_per_prompt={"image": 2}, seed=0)
    modes = {
        "prefill_1tok": (False, SamplingParams(temperature=0.0, min_tokens=1, max_tokens=1, ignore_eos=True)),
        "no_think": (False, SamplingParams(temperature=0.0, max_tokens=1024)),
        "think": (True, SamplingParams(temperature=0.0, max_tokens=args.think_max)),
    }
    res = {"model": args.model, "gpu": torch.cuda.get_device_name(0), "batch": 1, "engine": "vLLM (CUDA graphs)", "modes": {}}
    modes = {k: v for k, v in modes.items() if k in args.modes.split(",")}
    for name, (think, sp) in modes.items():
        for _ in range(2):  # warmup
            llm.generate([prompt(samples[0], think)], sp, use_tqdm=False)
        ms, toks, texts, plen = [], [], [], []
        for s in samples:
            p = prompt(s, think)
            t0 = time.perf_counter()
            out = llm.generate([p], sp, use_tqdm=False)[0]
            ms.append((time.perf_counter() - t0) * 1000.0)
            toks.append(len(out.outputs[0].token_ids))
            texts.append({"id": s["id"], "text": out.outputs[0].text, "finish": out.outputs[0].finish_reason})
            plen.append(len(out.prompt_token_ids))
        res["modes"][name] = {"latency": stats(ms), "per_sample_ms": [round(x, 1) for x in ms],
                              "out_tokens": {"median": float(np.median(toks)), "min": min(toks), "max": max(toks), "per_sample": toks},
                              "prompt_tokens_median": float(np.median(plen)),
                              "truncated": sum(t["finish"] == "length" for t in texts), "outputs": texts}
        print(name, res["modes"][name]["latency"], "tokens", res["modes"][name]["out_tokens"]["median"],
              "truncated", res["modes"][name]["truncated"], flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"base_llm_agent_latency{args.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
