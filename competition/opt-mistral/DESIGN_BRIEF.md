# `opt-mistral` Design Brief — Entry #4

**Track:** `opt-mistral` *(only 26 commits total across 449 participants as of Dec 3 — #2 emptiest optimization track!)*  
**Official Reference Row:** `mistral-small-4-data-processing-cpu16` *(and evaluate `mistral-small-4-tokenization-cpu16` alongside it)*  
**Flagship Model:** `mistralai/Mistral-Small-4-119B-2603` (`rev: a11f36bebf709121056b1dbcc943d1c6afbe494d`, public, ungated — only tokenizer + config are read, **zero 240 GB weight download, `$0` GPU needed!**)  
**Worktree / Branch:** `[REDACTED_HOME]\.gemini\antigravity\scratch\halo-opt-mistral` (`opt-mistral`, branched cleanly from upstream `competition` `2edfc96f20515d17341b90bbee25ac3186076df2`).  
**Team Lead:** `@Droptops` | **Agent:** `Antigravity / Gemini 4 Neon`

---

## 1. Why This Is a High-EV, Ultra-Low-Cost Sniper Track

- `Mistral-Small-4-119B` (`240 GB` bf16) requires `8× H200/B300` (`$41.76+/hr`) for GPU training, which prices out most single-GPU teams — leaving `opt-mistral` with only **26 commits total**.
- Halo ships **two official `compare.py run` reference rows** on the flagship `Mistral-Small-4-119B-2603` tokenizer that run **100% on CPU (`nproc: 0`, `HALO_DATASET_NUM_PROC=16`, ~32 s/launch!)**:
  1. **`mistral-small-4-data-processing-cpu16`** (baseline: ~`4,996 rows/s`, `20.0 s` bake, `22,345` packed rows, `91,192,682` tokens)
  2. **`mistral-small-4-tokenization-cpu16`** (baseline: ~`6.28 M tok/s`, `16.7 s` tokenize stage, `104,641,091` tokens)
- Because `compare.py run` runs BOTH `base_commit` (`2edfc96f`) and head back-to-back in the exact same job, checks **bit-exact `batch_digests`**, and emits the exact `result:` block for `submission.yaml` via `compare.py report`, judges can verify the speedup automatically with zero friction!
- **Compute Cost:** `$0` for all development, profiling, and testing on local Windows / `[REDACTED_HOST]` (20-core Grace ARM64) + **~$1–$2** total for the final official `compare.py run` inside `public.ecr.aws/whitecircle/halo:hopper` on the 16-vCPU Brev H200 host (`gpu-h200-sxm.1gpu-16vcpu-200gb`, `$6.48/hr`, ~10–15 min)!

---

## 2. Profiling & Engineering Plan (Start Locally for `$0`!)

First read `AGENTS.md`, `agent-docs/optimization/reference-benchmarks.md`, `scripts/benchmarks/reference/compare.py`, `scripts/benchmarks/reference/preparation.py`, `scripts/before_training/prepare_dataset.py`, and `halo/data/`.

### Anti-Cheat & Fairness Rules (CRITICAL — Dec 2 & Dec 3 `README.md` Updates!)
`compare.py run` strictly enforces:
1. **Bit-exact `batch_digests`:** Every packed row / token sequence emitted by head must hash identically to `base_commit` (`2edfc96f`)! Never alter packing order, truncation, EOS insertion, or tokenization semantics.
2. **CPU-time budget check:** `compare.py` checks that head does NOT use more CPU time than the row's pinned 16 CPUs allow (e.g., no spawning 64 threads inside 16 workers to over-subscribe `nproc`!).
3. **Warmup-vs-measured ratio check:** Measured launches cannot run >4× faster than warmup (no cross-launch caching; each launch uses its own fresh data root & sample copy).
4. **Clock includes tokenizer + sample load:** Startup overhead of loading Mistral's tokenizer (`mistral_common` / `tekken` / HF `AutoTokenizer`!) and reading the parquet file is **inside the clock**!

### High-Leverage Bottlenecks to Profile First (`cProfile` / `py-spy` / stage timers)
1. **Tokenizer loading & multiprocessing fork/spawn overhead:** In `prepare_dataset.py` / `datasets.map(num_proc=16)`, does every worker re-load `Mistral-Small-4`'s large `tekken.json` / `tokenizer.json` from scratch (`16×` cold parses!) or pickle the tokenizer across processes? Sharing/caching cleanly within a single launch or pre-initializing via fork-safe/Rust threadpool (`TOKENIZERS_PARALLELISM` with bounded 16 threads in ONE process instead of 16 Python processes!) can slash both load time AND IPC overhead while obeying the 16-CPU ceiling!
2. **HuggingFace `datasets.map` Arrow serialization & Python row-by-row overhead:** Arrow table -> Python dict -> tokenize -> Python list -> Arrow rebuild often burns 40–60% of wall-clock in pure Python overhead! Vectorized PyArrow batching + direct fast-tokenizer `encode_batch` (or Rust `tokenizers` batching on raw `pa.ChunkedArray` slices) + vectorized NumPy/Arrow packing can deliver **2×–4×+** exact-digest speedups!
3. **Packing algorithm (`halo/data/packing*.py`):** Inspect whether packing uses Python loops / list concatenations / repeated tensor copies instead of pre-allocated contiguous `np.int32`/`pa.array` buffers with zero-copy `pa.ListArray.from_arrays(offsets, values)`.
4. **Backup GPU Option (if CPU gains plateau < 1.3×):** Pivot `opt-mistral` to GPU `sft-step-time` enabling Liger FLCE on `Mistral3ForConditionalGeneration` (131k vocab, currently forced off per `agent-docs/models/mistral4.md:60`) on `1× H200`.

---

## 3. Hard Guardrails (NEVER Violate)
1. **NEVER** touch `[REDACTED_HOME]\.gemini\antigravity\scratch\halo-private` (`work` / `ft-inkling`), `[REDACTED_HOME]\.gemini\antigravity\scratch\halo-nemotron` (`ft-nemotron`), or `[REDACTED_HOME]\.gemini\antigravity\scratch\halo-opt-gemma` (`opt-gemma`).
2. **NEVER** push to `public`, publish a writeup, or set `final_review: true` without explicit user go-ahead. Push WIP commits ONLY to private `origin/opt-mistral`.
3. **NEVER** modify `scripts/benchmarks/reference/` (the judge kit checks for tampering — any file under the kit's directory counts as the kit!).
4. **NEVER** echo or commit secrets (`BREV_API_KEY`, `HF_TOKEN`, etc.).
