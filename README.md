# Learning

> **Moved:** the published pages now live in the [learning portal](https://ylnhari.github.io/learn/) ([repository](https://github.com/ylnhari/learn)). The old page addresses redirect there. Notebooks and code stay here; publish new or re-exported pages to the portal, not to this repository.

Personal learning lab — deep dives into algorithms, papers, and ML concepts.
Each subfolder is one topic: notebook-first, visual, step-by-step.

---

## Setup — Do This Once

One shared Python environment for all subfolders.

```bash
cd <path-to-learning>

make venv      # creates .venv + installs all deps (numpy, scipy, matplotlib, jupyter …)
make kernel    # registers "Learning (shared)" Jupyter kernel system-wide
```

Then open any notebook and select **Kernel → Change Kernel → Learning (shared)**.

> No per-subfolder venv or kernel. One setup covers everything.

---

## Subfolders

| Folder | Topic | Open with |
|--------|-------|-----------|
| `turbo-quant/` | TurboQuant — vector quantization (ICLR 2026) | `make turbo-quant-notebook` |
| `attention-transformer/` | Attention Is All You Need (Vaswani 2017) | `make attention-transformer-notebook` |
| `nanogpt-from-scratch/` | Train a GPT + backprop by hand, in NumPy | `make nanogpt-notebook` |
| `kv-cache/` | KV-cache: make generation O(n) not O(n²) | `make kv-cache-notebook` |
| `rope/` | Rotary positional embeddings (Llama/Mistral) | `make rope-notebook` |
| `inference-engine/` | Paged KV-cache + speculative decoding (vLLM ideas) | `make inference-engine-notebook` |
| `continuous-batching/` | Rolling-slot request scheduling (vLLM core) | `make continuous-batching-notebook` |
| `vllm-memory/` | How vLLM budgets GPU memory: profiling, KV pool, scheduler, preemption — also published as a web page: https://ylnhari.github.io/ml-scratchpad/vllm-memory/ (visual version: https://ylnhari.github.io/ml-scratchpad/vllm-memory/visual/) | `make vllm-memory-notebook` |
| `llm-inference-visualized/` | Interactive page: forward pass shapes, every inference optimization (parallelism splits, KV cache, FlashAttention, paging…), backward pass and modern-LLM changes. Read it at https://ylnhari.github.io/ml-scratchpad/llm-inference-visualized/ | open in browser |

---

## Adding a New Topic

1. Create subfolder under `learning/`.
2. If new deps needed: `.venv/Scripts/pip install <pkg>` (no venv re-create needed).
3. Add a `make <name>-notebook` target to `Makefile`.
4. Add a row to the table above.
5. Notebook kernels use "Learning (shared)" — no per-subfolder setup needed.

---

## Quick Reference

```bash
make venv                         # first-time env setup
make kernel                       # first-time kernel registration
make turbo-quant-notebook         # open TurboQuant explainer
make attention-transformer-notebook  # open Attention explainer
make nanogpt-notebook             # open nanoGPT (train + backprop) explainer
make kv-cache-notebook            # open KV-cache explainer
make rope-notebook                # open RoPE explainer
make inference-engine-notebook    # open inference-engine explainer
make continuous-batching-notebook # open continuous-batching explainer
make vllm-memory-notebook         # open vLLM memory explainer
```
