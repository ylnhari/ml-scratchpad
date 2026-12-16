# ml-scratchpad project instructions

> **Moved:** the published pages now live in the [learning portal](https://ylnhari.github.io/learn/) ([repository](https://github.com/ylnhari/learn)). The old page addresses redirect there. Notebooks and code stay here; publish new or re-exported pages to the portal, not to this repository.

**Agent work split:** Antigravity first, then Codex; spend Claude tokens only when all of those are out. When Antigravity runs out of quota on one Google account, Claude switches Antigravity to the next subscribed account itself and carries on without waiting: sign Antigravity out, start its Google sign-in, complete it in the browser profile already signed in to that account, approve, and continue the work. Move to Codex only after every subscribed Antigravity account is out. Antigravity and Codex build; Claude orchestrates and reviews. Any Claude session starts on Sonnet and moves to Opus only when the task needs it.

## What This Is

`ml-scratchpad/` is the parent project (treat it like a monorepo root: shared env, shared tooling).
Each subfolder is a learning sub-project on one concept, algorithm, or paper.

## Operating Principles (these govern everything — there are no mandatory file lists)

1. **Everything is for the learner.** Every artifact exists to teach Hari a concept. Not to ship a feature, not to demo a product. If a file doesn't help understanding, it doesn't belong.

2. **The agent acts as a subject-matter expert and a teacher.** Explain the *why* behind every step. Build intuition before formalism. Anticipate where a learner gets stuck and address it inline. Use concrete worked examples (one real input traced end-to-end) over abstract description.

3. **Prefer Jupyter notebooks.** A notebook lets the learner read, run, tweak, and see results in one place — the best default teaching medium. Lead with a notebook unless another artifact teaches the topic better.

4. **Choose the artifact that teaches best — do not apply a fixed template.** What you create changes with the topic:
   - Concept with math + step-by-step transforms → notebook
   - Pure reference implementation to read → a clean, heavily-commented `.py`
   - Interactive parameter exploration → notebook with widgets, or a small script
   - Comparison of approaches → notebook with side-by-side cells
   - Something genuinely interactive that a notebook can't do → only then build more
   There is **no rule** that a subfolder must contain a visualizer, a summary figure, a README of fixed shape, or any specific file. Build what the learning objective needs.

5. **Visuals serve the "aha moment", inline.** Put plots where they explain something, inside the teaching flow (i.e. in the notebook). Do not build a separate script whose job is to emit a static figure for display — that is a product artifact, not a learning one.

6. **No app scaffolding.** No server.py / start.sh / start.bat / dashboards unless the running server *is* the thing being learned.

## Python Environment — Shared, One .venv

**One `.venv` at `ml-scratchpad/` root.** Never create a per-subfolder venv.

```
ml-scratchpad/
  .venv/              ← single shared environment (gitignored)
  pyproject.toml      ← dep list (all optional groups collapsed into install target)
  Makefile            ← venv + kernel + open-notebook shortcuts
```

### First-time setup (run once)

```bash
cd <path-to-learning>
make venv       # creates .venv and installs all deps
make kernel     # registers "ML Scratchpad (shared)" kernel in Jupyter
```

### Connecting a notebook to the kernel

When opening any notebook in this repo: **Kernel → Change Kernel → ML Scratchpad (shared)**

The kernel name is `ml-scratchpad` (registered at `%APPDATA%\jupyter\kernels\ml-scratchpad`).
All subfolders share it — no per-subfolder kernel needed.

### Adding a new subfolder

1. Decide the best teaching artifact for the topic (see principle 4).
2. If new deps needed, `cd learning && .venv/Scripts/pip install <pkg>` — no pyproject.toml edit required for one-off installs.
3. Add an open shortcut to `Makefile` if it has a notebook.
4. Add a row to the Subfolders table below.
5. Notebook kernels auto-use "ML Scratchpad (shared)" — no per-subfolder setup needed.

## Maintenance Note (not learner-facing)

Some subfolders keep a `create_notebook.py`. That is **maintenance tooling** for the active agent to
regenerate the `.ipynb` (editing notebook JSON by hand is error-prone) — it is not something
the learner runs or reads. The `.ipynb` is the deliverable.

## Published pages (living artifacts)

GitHub Pages serves this repository from `main` (root, `.nojekyll`). A subfolder may publish a
self-contained HTML export of its executed notebook as `<subfolder>/index.html`; that file is a
**generated snapshot** and must be regenerated after any change to the notebook, or the page
silently describes an older version.

The site root, https://ylnhari.github.io/ml-scratchpad/, is `index.html`: a hand-written home page that groups every
entry of `pages.json` by topic (`categories.json`) and searches pages, sections and glossary terms from `search-index.json`.
**When a page is added, renamed or removed, or its sections change, in the same change:**
1. update `pages.json` (path, title, kind `interactive` or `notebook`, date, tags, one-line description, `category` = an id from
   `categories.json`, and `keywords`: concept names a reader might search for that are not in the title);
2. run `python scripts/build_index.py`, which regenerates `search-index.json` and `llms.txt` and fails if a category is unknown.
Otherwise the page is missing from the home page, the search and the agent map.

### Finding a page or concept (for agents)
- `llms.txt`: every page and section with its URL, grouped by topic. Read this first.
- `search-index.json`: every page, section (`path#id`) and glossary term (`path#g-…`) with a short text.
- Search links: `https://ylnhari.github.io/ml-scratchpad/?q=bm25`, topic links: `?cat=retrieval`.
- Interactive pages keep stable section ids (`<section id="…">`); link to them, not to the page top.

| Page | Source | Regenerate |
|------|--------|------------|
| https://ylnhari.github.io/ml-scratchpad/vllm-memory/ | `vllm-memory/vllm_memory_explainer.ipynb` (executed) | `make vllm-memory-html` |
| https://ylnhari.github.io/ml-scratchpad/vllm-memory/visual/ | `vllm-memory/visual/src/` parts + the notebook's code cells (generated) | `make vllm-memory-visual` |
| https://ylnhari.github.io/ml-scratchpad/turbo-quant/ | `turbo-quant/turbo_quant_explainer.ipynb` (executed) | `make turbo-quant-html` |
| https://ylnhari.github.io/ml-scratchpad/attention-transformer/ | `attention-transformer/attention_explainer.ipynb` (executed) | `make attention-transformer-html` |
| https://ylnhari.github.io/ml-scratchpad/nanogpt-from-scratch/ | `nanogpt-from-scratch/nanogpt_explainer.ipynb` (executed) | `make nanogpt-html` |
| https://ylnhari.github.io/ml-scratchpad/kv-cache/ | `kv-cache/kvcache_explainer.ipynb` (executed) | `make kv-cache-html` |
| https://ylnhari.github.io/ml-scratchpad/rope/ | `rope/rope_explainer.ipynb` (executed) | `make rope-html` |
| https://ylnhari.github.io/ml-scratchpad/inference-engine/ | `inference-engine/inference_engine_explainer.ipynb` (executed) | `make inference-engine-html` |
| https://ylnhari.github.io/ml-scratchpad/continuous-batching/ | `continuous-batching/continuous_batching_explainer.ipynb` (executed) | `make continuous-batching-html` |
| https://ylnhari.github.io/ml-scratchpad/additive-inference/ | `additive-inference/additive_inference_explainer.ipynb` (executed) | `make additive-inference-html` |
| https://ylnhari.github.io/ml-scratchpad/llm-inference-visualized/ | `llm-inference-visualized/index.html` (hand-written source, not a generated export) | edit `index.html` directly |
| https://ylnhari.github.io/ml-scratchpad/gpu-stack-visualized/ | `gpu-stack-visualized/index.html` (hand-written source, shares the design system of llm-inference-visualized) | edit `index.html` directly |
| https://ylnhari.github.io/ml-scratchpad/load-testing-visualized/ | `load-testing-visualized/index.html` (hand-written source, shares the design system of llm-inference-visualized) | edit `index.html` directly |
| https://ylnhari.github.io/ml-scratchpad/number-formats-visualized/ | `number-formats-visualized/index.html` (hand-written source, shares the design system of llm-inference-visualized) | edit `index.html` directly |
| https://ylnhari.github.io/ml-scratchpad/llm-training-visualized/ | `llm-training-visualized/index.html` (hand-written source, shares the design system of llm-inference-visualized) | edit `index.html` directly |
| https://ylnhari.github.io/ml-scratchpad/llm-serving-visualized/ | `llm-serving-visualized/index.html` (hand-written source, shares the design system of llm-inference-visualized; three.js from jsDelivr with a 2D fallback) | edit `index.html` directly |
| https://ylnhari.github.io/ml-scratchpad/rag-visualized/ | `rag-visualized/index.html` (hand-written source, shares the design system of llm-inference-visualized) | edit `index.html` directly |
| https://ylnhari.github.io/ml-scratchpad/rules-of-ml-visualized/ | `rules-of-ml-visualized/index.html` (hand-written source, shares the design system of llm-inference-visualized) | edit `index.html` directly |
| https://ylnhari.github.io/ml-scratchpad/vllm-model-chooser-visualized/ | `vllm-model-chooser-visualized/index.html` (hand-written source, shares the design system of llm-inference-visualized) | edit `index.html` directly |
| https://ylnhari.github.io/ml-scratchpad/matmul-cube-3d/ | `matmul-cube-3d/index.html` (hand-written source, three.js 3D page with its own studio look) | edit `index.html` directly |
| https://ylnhari.github.io/ml-scratchpad/kv-cache-3d-prototype/ | `kv-cache-3d-prototype/index.html` (hand-written prototype; three.js 0.187.0 from jsDelivr via an import map, Pyodide on Run) | edit `index.html` directly |
| https://ylnhari.github.io/ml-scratchpad/classical-ml/linear-regression/ (and logistic-regression/, decision-trees/, gradient-boosting/, validation/, metrics/, features/, forecasting/, calibration/, ranking/, tuning-ensembles/, explainability/, losses/) | `classical-ml/<page>/index.html` (hand-written series; shares `classical-ml/shared.css`, `shared.js`, `shared3d.js`; three.js from jsDelivr with a 2D fallback) | edit `index.html` directly |

## Subfolders

| Folder | Concept | Primary artifact | Deps group |
|--------|---------|------------------|------------|
| turbo-quant/ | TurboQuant vector quantization (ICLR 2026) | turbo_quant_explainer.ipynb | `turbo-quant` |
| attention-transformer/ | Attention Is All You Need (Vaswani 2017) | attention_explainer.ipynb | `attention-transformer` |
| nanogpt-from-scratch/ | Train a GPT + manual backprop (NumPy) | nanogpt_explainer.ipynb | `nanogpt-from-scratch` |
| kv-cache/ | KV-cache inference speedup (builds on nanogpt) | kvcache_explainer.ipynb | `kv-cache` |
| rope/ | Rotary positional embeddings (RoPE) | rope_explainer.ipynb | `rope` |
| inference-engine/ | Paged KV-cache + speculative decoding | inference_engine_explainer.ipynb | `inference-engine` |
| continuous-batching/ | Continuous batching request scheduler | continuous_batching_explainer.ipynb | `continuous-batching` |
| additive-inference/ | Ternary 1.7-bit multiply-free inference (Mach-1 / BitNet) | additive_inference_explainer.ipynb | `additive-inference` |
| vllm-memory/ | vLLM GPU-memory lifecycle: profile run, KV pool sizing, scheduler steps, preemption | vllm_memory_explainer.ipynb (+ visual/index.html, interactive page with in-browser Python) | (numpy + matplotlib only) |
| llm-inference-visualized/ | Interactive tensor-shape explainer: tokenization (text → IDs, byte fallback), forward pass, inference optimizations (incl. engine scheduler: token budget + chunked prefill, prefix caching, preemption, engine tricks), backward pass (incl. embedding gradient), modern-LLM changes, RoPE word order, LoRA fine-tuning | index.html (interactive page; a notebook can't animate the splits) | none |
| gpu-stack-visualized/ | The GPU stack from code to silicon (training + inference): framework → kernels, kernel libraries, CUDA grid/blocks/warps, PTX/SASS, streams, H100 SMs, warp scheduling, memory hierarchy, HBM/L2 coalescing + bank conflicts, tiled GEMM, roofline, kernel optimization ladder, fusion, NVLink/NVSwitch server, ring All-Reduce, NVL72 rack + cluster, CUDA graphs, DDP overlap | index.html (interactive page) | none |
| load-testing-visualized/ | Production load testing: open vs closed load, coordinated omission, arrival patterns, Little's Law, utilization curve, tail amplification, six test types, telemetry (latency stages, CFS throttling, memory/GC, GPU metrics, HTTP/2 + DNS, probes), pitfalls, replica sizing, autoscaling lag, guardrails, LLM serving (TTFT/ITL/goodput) | index.html (interactive page with live simulations) | none |
| number-formats-visualized/ | Number formats from scratch: decimal/binary/hex, binary fractions, scientific notation, two's complement, FP4 by hand, float anatomy, step-by-step encoder, range vs precision and number density, format zoo (FP32/TF32/BF16/FP16/FP8/FP4), overflow/underflow/NaN, rounding and swamping, casting, INT8/INT4 quantization, MXFP4/NVFP4, loss scaling, TFLOPS, converter | index.html (interactive page; encoder verified against numpy/ml_dtypes) | none |
| llm-training-visualized/ | LLM training end to end: pipeline stages, pretraining loss and compute (6ND, Chinchilla), data filtering, SFT loss masking and packing, annotation and Cohen's kappa, RLHF/PPO and DPO, GRPO advantages, method choice, memory math (ZeRO, LoRA/QLoRA, activation checkpointing), DDP/FSDP/TP/PP, environment + torchrun, frameworks, Slurm vs Kubeflow Trainer vs KubeRay, gang scheduling, checkpoint interval (Young), monitoring, evaluation | index.html (interactive page) | none |
| llm-serving-visualized/ | Real-time large-scale LLM serving: one L4 with vLLM, 405B memory math, cluster to GPU bandwidth tiers (3D with 2D fallback), tensor, pipeline, expert and data parallelism, prefill versus decode roofline, aggregated versus disaggregated serving (seeded 320-request simulation), KV-aware routing, the Kubernetes and Dynamo stack, autoscaling and failure drills, recap ladder | index.html (interactive page) | none |
| rag-visualized/ | RAG end to end on one real document: parsing, chunking, analyzer + inverted index, toy embeddings + cosine, stored records and index size, HNSW search step-through, BM25 term-by-term, hybrid RRF, reranking, query transforms, prompt assembly, retrieval metrics, debugging, latency/permissions, agentic/GraphRAG/ColBERT | index.html (interactive page; BM25, cosine, RRF, HNSW and metrics computed live) | none |
| rules-of-ml-visualized/ | Martin Zinkevich's 43 Rules of ML: four-step approach, terminology traced, heuristics vs ML, first pipeline and infra tests, freshness and silent failures, proxy objectives and policy layer, Rule 21 feature scaling and crosses, model deltas and error patterns, training-serving skew (importance weighting, time split, clean holdout, four-level diagnosis), Phase III plateaus/ensembles/new sources, and LLM-era mapping | index.html (interactive page; Rule 21 scaling, Rule 24 deltas, Rule 30 weights and Rule 34 holdouts computed live) | none |
| vllm-model-chooser-visualized/ | How vLLM Model Chooser decides whether an LLM fits on GPUs: weight bytes, memory budget (util 0.92), KV cache geometry (GQA/MLA/sliding window + traps), FP8 KV dtype, dual format gate, 8 GB/GPU tight warning, concurrency floor, 1–8× multi-GPU scaling, provenance | index.html (interactive page + pure-Python Pyodide runner & Colab notebook fit_calculator.ipynb) | none |
| matmul-cube-3d/ | One matrix multiply as a 3D cube: fold A and B into a cube, an output is a column, work is volume and data is the walls, GPU tiles in rounds, one tile walking down k (shared memory, tensor cores, registers), reuse vs tile width | index.html (three.js 3D page, step-by-step with a speed control) | none |
| kv-cache-3d-prototype/ | 3D prototype: one request's KV cache as K and V towers (tokens in 16-token blocks × layers × KV heads), decode Play with a layer wave, paged GPU-memory layout, pull out a layer or head, then semantic zoom: tap or pinch into one cube (16 × 128 numbers as bars, key outlier channels) and one number (its BF16/FP8 bits); Python (Pyodide) drives the sizes | index.html (interactive page, three.js; built from parts by Claude) | none |
| classical-ml/ | Classical ML series, one dataset per page from raw rows to a trained model: linear regression (3D loss surface, ridge, lasso), logistic and softmax regression (3D probability surface), decision trees and random forests, gradient boosting (gradient and curvature per row, leaf weights, split gain, early stopping; XGBoost, LightGBM, CatBoost), validation (degree vs train and validation error, random, k-fold and time splits, leakage, scaling before splitting), metrics (threshold, confusion matrix, ROC and precision-recall curves, cost-optimal cutoff, class imbalance), features (scalers, descent with and without scaling, encodings and target-encoding leak, missing values, log and squared terms), forecasting (lags, rolling-origin backtest, boosted trees on differences, recursive and direct horizons, intervals), calibration (reliability diagrams, ECE, Brier decomposition, log loss, Platt, isotonic, temperature scaling, cost-aware cutoffs), ranking (Precision@k, MRR, DCG/NDCG, pointwise, pairwise and lambda gradients, LambdaMART, query-level splits), tuning and ensembles (grid, random and Gaussian-process search, successive halving, error correlation, averaging, bagging, out-of-fold stacking, selection optimism), explainability (exact Shapley values, waterfalls, interactions, split gain vs permutation vs SHAP, interventional vs conditional, proxy and leakage traps), losses (likelihood derivations, derivatives and 3D loss bowls, squared, absolute, Huber, quantile bands, log-link Poisson and Tweedie) | one index.html per page (interactive pages; every number computed live) | none |

## Running

```bash
# from ml-scratchpad/ root:
make turbo-quant-notebook
make attention-transformer-notebook
```

## Related tool: interview preparation
Concept chapters used for interview preparation live in the sibling repository `../interview-prep` (`core/library.js` and per-company packs). When a learner asks to go deeper on a concept that already has a prep chapter, link to it; when a prep chapter needs a worked derivation or runnable exploration, build the notebook here and link back from the chapter's readings.
