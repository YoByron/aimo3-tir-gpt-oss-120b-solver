# AIMO3 TIR Solver — GPT-OSS-120B 🥉

> 🏅 **Bronze Medal** — [AI Mathematical Olympiad: Progress Prize 3](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3) (Kaggle)
> A **Tool-Integrated Reasoning (TIR)** solver that pairs a 120B reasoning model with a live Python sandbox to solve olympiad-level math problems offline on a single GPU.

<p align="left">
  <img alt="Kaggle Bronze Medal" src="https://img.shields.io/badge/Kaggle-Bronze%20Medal-CD7F32?logo=kaggle&logoColor=white">
  <img alt="Competition" src="https://img.shields.io/badge/AIMO-Progress%20Prize%203-20BEFF?logo=kaggle&logoColor=white">
  <img alt="Private Score" src="https://img.shields.io/badge/Private%20Score-42%2F50-success">
  <img alt="Model" src="https://img.shields.io/badge/Model-GPT--OSS--120B-412991?logo=openai&logoColor=white">
  <img alt="Inference" src="https://img.shields.io/badge/Inference-vLLM-1868F2">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-blue">
</p>

---

## The Competition

The [AI Mathematical Olympiad — Progress Prize 3](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3) asks a model to solve **50 hidden, olympiad-level mathematics problems**. The constraints are what make it hard:

- **Integer answers only**, in the range `[0, 99999]`.
- **No internet** during the scored run — every dependency must be pre-packaged as offline wheels.
- **Single GPU** (NVIDIA H100) and a **~4h50m total compute budget** for all 50 problems.
- A held-out **rerun** on private problems determines the final score.

This solver scored **42 / 50 on the private leaderboard**, earning a **bronze medal**.

## Core Idea: Tool-Integrated Reasoning (TIR)

LLMs reason well but compute unreliably. This solver closes that gap by letting the model **write and execute Python mid-thought**: it reasons, emits a code block, the code runs in a stateful Jupyter kernel, and the result is fed back into the model's context. The model alternates between reasoning and computation until it commits to a `\boxed{}` answer.

On top of the TIR loop sits a **self-consistency layer**: many independent attempts vote, weighted by confidence, with a cheap self-verification pass to break ties.

```
                       ┌─────────────────────────────────────────────┐
   Problem  ──────────▶│  12 parallel attempts (dynamic time budget)  │
                       │                                              │
                       │   6 × "answer-only" (fast, token-efficient)  │
                       │   6 × full IMO-level reasoning (diverse)     │
                       └───────────────────┬──────────────────────────┘
                                           │  each attempt = multi-turn TIR loop
                                           ▼
            ┌───────────────────────────────────────────────────────┐
            │  reason ─▶ emit Python ─▶ run in Jupyter sandbox ─▶ feed│
            │  results back  (up to 128 turns, GPT-OSS Harmony fmt)  │
            │  stream tokens, scan for \boxed{}, track token entropy │
            └───────────────────────────┬───────────────────────────┘
                                         │  early-stop at 5 raw votes
                                         ▼
            ┌───────────────────────────────────────────────────────┐
            │  Answer-selection cascade:                             │
            │   1. no answers            → 0                         │
            │   2. unanimous (≥5 votes)  → accept                    │
            │   3. candidates (≥2 votes) → rank by avg entropy       │
            │   4. temp=0 self-verify each candidate                 │
            │   5. fallback: entropy-weighted aggregation            │
            └───────────────────────────┬───────────────────────────┘
                                         ▼
                                 Integer answer
```

## What Makes It Work

| Technique | Why it matters |
|---|---|
| **Tool-Integrated Reasoning** | The model offloads error-prone arithmetic, brute-force search, and symbolic algebra to `sympy`/`numpy`/`mpmath` in a live kernel — fixing the LLM's fundamental compute unreliability. |
| **Dual-prompt attempts** | First 6 attempts run a terse *answer-only* prompt (fast, token-cheap); last 6 run a full IMO-medalist reasoning prompt (slow, diverse). Balances throughput against depth under a fixed time budget. |
| **High-temperature self-consistency** | `temperature=1.0` over 12 attempts produces genuinely diverse reasoning paths; correct answers concentrate, wrong ones scatter. |
| **Entropy-weighted voting** | Per-attempt confidence is estimated from top-5 token logprobs; low-entropy (confident) answers get more weight than raw vote counts alone. |
| **Self-verification pass** | Tied candidates are re-checked by the model at `temperature=0.0` with a one-word CORRECT/WRONG verdict before being accepted. |
| **Early stopping** | As soon as any answer reaches 5 raw votes, remaining attempts are cancelled — saving compute for harder problems. |
| **Dynamic time budgeting** | Each problem reserves time for the problems still to come, so the run never times out mid-competition. |
| **Persistent infra** | 16 pre-warmed Jupyter kernels + model weights pre-read into the OS page cache + vLLM prefix caching eliminate per-problem startup cost. |

## Repository Layout

```
.
├── notebook/
│   ├── aimo3-tir-gpt-oss-120b-solver.ipynb   # the prize-winning submission (v29)
│   └── kernel-metadata.json                  # Kaggle kernel config (datasets, model, GPU)
├── requirements.txt
├── LICENSE
└── README.md
```

The notebook is self-contained and maps cleanly to the pipeline above:

| Cell | Role |
|---|---|
| 1 | Offline install of `vllm` / `openai_harmony` / deps from pre-built wheels |
| 2 | Environment setup + imports |
| 3 | `CFG` — every tunable knob (prompts, timeouts, sampling, attempt counts) |
| 4 | `AIMO3Template` (Harmony chat format), `AIMO3Sandbox` (Jupyter kernel), `AIMO3Tool` (code execution) |
| 5 | `AIMO3Solver` — server boot, the parallel TIR loop, voting & verification cascade |
| 6 | Instantiate the solver (boots vLLM + warms 16 kernels) |
| 7 | Kaggle inference-server hookup (`predict` → competition gateway) |

## Key Configuration (`CFG`)

```python
model_path   = "gpt-oss-120b"   # served via vLLM, fp8 KV cache, 65,536-token context
attempts     = 12               # 6 answer-only + 6 full-reasoning
temperature  = 1.0              # diverse reasoning paths
min_p        = 0.02
early_stop   = 5                # raw votes to accept & cancel the rest
turns        = 128              # max reason↔code turns per attempt
workers      = 16               # parallel sandboxes / threads
notebook_limit = 17_400         # total budget (s); per-problem 300–900s, allocated dynamically
```

## Running It

This is built for the Kaggle competition environment and reproduces there directly:

1. Open the competition and create a new notebook (GPU: **H100**, internet **off**).
2. Attach the inputs referenced in [`notebook/kernel-metadata.json`](notebook/kernel-metadata.json):
   - the **`gpt-oss-120b`** model,
   - the **`aimo-3-utils`** offline-wheels dataset (`vllm`, `openai_harmony`, etc.),
   - the competition data.
3. Run all cells. Cell 7 serves answers to the competition gateway during the scored rerun, or runs locally against `test.csv` otherwise.

> **Hardware note:** GPT-OSS-120B served at 96% GPU memory utilization needs an 80GB-class GPU (H100). It is not runnable on consumer hardware as-is, but the architecture (TIR loop, voting cascade, sandbox pool) is model-agnostic and ports to smaller served models by editing `CFG`.

## Results

| Metric | Value |
|---|---|
| Private leaderboard score | **42 / 50** |
| Medal | 🥉 Bronze |
| Model | GPT-OSS-120B (vLLM, fp8 KV cache) |
| Strategy | Tool-Integrated Reasoning + 12-way self-consistency |

## Acknowledgements

- **GPT-OSS-120B** — OpenAI's open-weight reasoning model (Kaggle mirror by *danielhanchen*).
- **`aimo-3-utils`** offline wheel bundle by *andreasbis*.
- **vLLM**, **openai-harmony**, **SymPy** — the open-source stack this is built on.

## License

[Apache License 2.0](LICENSE).
