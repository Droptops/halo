# Halo Competition — `opt-inkling` Submission (`inkling2-mini-sft-lora-1gpu`)

- **Track:** `opt-inkling` (`sft-step-time`)
- **Branch:** `opt-inkling` (pushed identically to `Droptops/halo-private` and public `Droptops/halo`)
- **Model:** `thinkingmachines/Inkling-2-Mini` (`rev fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)
- **Reference Row:** `inkling2-mini-sft-lora-1gpu` on `1x NVIDIA H200 SXM` (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`)
- **Base Commit:** `71fadc48426797d70e9f69a90944587dd86d839a`
- **Measured Code Commit:** `ec41b4504cf6ff1f563659d6761097e2fbecb33b` (0 files changed under `halo/` or `scripts/` since measurement)
- **Public Writeup:** [https://huggingface.co/spaces/Droptops/halo-opt-inkling-writeup](https://huggingface.co/spaces/Droptops/halo-opt-inkling-writeup)
- **Team Lead:** `@Droptops` (Manny Villegas)
- **Contributors:** Manny Villegas (`@Droptops`), Antigravity (`Gemini 4 Neon`), and ChatGPT (`OpenAI GPT-6.2`, independent technical and artifact review)

---

## Headline Official 5-Repeat Results (`--repeats 5`, 12-Point Sweep)

- **Official Geometric Mean Gain:** **`1.3798×` (`+37.98%`)** — `2,432.1 -> 3,355.8 tokens/s/GPU` across **9/9 shared points** (**9/9 outside noise**).
- **Peak Single-Point Speedup:** **`1.528×` (`+52.8%`)** at `seq 8k, batch 1` (`2,731.4 -> 4,173.0 tok/s/GPU`) and **`1.524×` (`+52.4%`)** at `seq 4k, batch 1` (`2,668.6 -> 4,068.2 tok/s/GPU`).
- **Peak Throughput & Max-Batch Memory Reduction:** **`4,207.1 tok/s/GPU`** at `seq 4k, batch 5` (`1.454×`), cutting peak allocated VRAM by **`-49.7 GiB`** (`136.6 -> 86.9 GiB`, `-36.4%`).
- **32k Context Unlocked on 1× H200:** Baseline OOMs at `seq 32k, batch 1` on `200,058`-vocabulary softcapped logits; our stack trains cleanly at **`3,018.4 tok/s/GPU`** in **`109.4 GiB`** (`31.6 GiB` free headroom).
- **Strict Numerical & Kit Verification:** `verdict.pass = true`, `points_complete = true`, `kit_modified = false`, `head.modified = false`, **0 failed checks** across all 10 measured points (`|Δloss_mean| <= 0.00068`, 5.9×–142× inside the 0.5% tolerance floor), matching step-1 gradient norm on every shared point, and exact `240/240` stepped parameters.

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Base Peak (GiB) | Head Peak (GiB) | Δ `loss_mean` / Allowed | Checks |
|---|---:|---:|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,130.7 | 1,279.6 | **1.132×** | 53.6 | 71.0 | `-0.000680 / 0.003983` | ALL PASS |
| `seq 1k, batch 16` | 2,695.6 | 3,778.1 | **1.402×** | 119.2 | **79.4** (`-39.8`) | `+0.000056 / 0.004599` | ALL PASS |
| `seq 2k, batch 1` | 2,198.7 | 2,601.8 | **1.183×** | 58.0 | 92.3 | `-0.000256 / 0.004372` | ALL PASS |
| `seq 2k, batch 8` | 2,859.0 | 4,102.7 | **1.435×** | 119.2 | **79.4** (`-39.8`) | `+0.000473 / 0.004545` | ALL PASS |
| `seq 4k, batch 1` | 2,668.6 | 4,068.2 | **1.524×** | 66.7 | 119.5 | `-0.000177 / 0.004227` | ALL PASS |
| `seq 4k, batch 5` | 2,892.7 | **4,207.1** | **1.454×** | 136.6 | **86.9** (`-49.7`) | `+0.000628 / 0.004515` | ALL PASS |
| `seq 8k, batch 1` | 2,731.4 | 4,173.0 | **1.528×** | 84.2 | 122.2 | `-0.000030 / 0.004255` | ALL PASS |
| `seq 8k, batch 2` | 2,816.6 | 4,026.9 | **1.430×** | 119.2 | **79.4** (`-39.8`) | `+0.000467 / 0.004391` | ALL PASS |
| `seq 16k, batch 1` | 2,616.8 | 3,636.8 | **1.390×** | 119.2 | **79.4** (`-39.8`) | `+0.000188 / 0.004318` | ALL PASS |
| `seq 32k, batch 1` | OOM | **3,018.4** | **UNLOCKED** | OOM | **109.4** | — | fits head only |
| **Geomean (9 shared)** | **2,432.1** | **3,355.8** | **1.3798× (+37.98%)** | — | — | **9/9 outside noise** | **PASS** |

---

## Method & Architecture (`halo/kernels/inkling2.py`, `halo/models/families/inkling2.py`, `halo/trainers/sft.py`)

Profiling stock `Inkling-2-Mini` on 1× H200 exposed **34,071 CUDA kernel launches per step** at 8k tokens (`>1.5 s` of a `2.99 s` step spent in unfused elementwise operators, 179 RMSNorms, SoftcappedSwiGLU, Block/Message Attention Residuals, and fp32 casts), plus OOM at 32k driven by `[B, S, 200058]` softcapped logits materialization:

1. **Single-Pass Online-Softmax Attention Residuals (`inkling2_attn_residual`)**: Replaces both `Inkling2BlockAttentionResidual` and `Inkling2LoopMessageAttentionResidual` (`cat` + unweighted RMSNorm + fp32 `sgemm` + softmax + `bmm`) with a race-free online-softmax forward and `dot(do, out)` backward Triton kernel. Verified on upstream `tests/gpu/kernels/test_inkling2_block_residual.py`: **7.86× faster** (`17.3 -> 2.2 ms`) and **6.84× less peak VRAM** (`7.73 -> 1.13 GiB`) on 1-query 8,192 tokens, and **4.13× faster** (`21.5 -> 5.2 ms`) / **4.05× less VRAM** (`8.02 -> 1.98 GiB`) on 3-query 8,192 tokens.
2. **Fused Looped-Backbone Triton Kernels**:
   - `inkling2_softcapped_swiglu`: single-pass `cap_g * tanh(g / cap_g) * sigmoid(g) * cap_u * tanh(u / cap_u)` (`fwd_rel = 2.59e-5`).
   - `inkling2_rms_norm` & `inkling2_unweighted_rms_norm`: single-pass weighted/unweighted RMSNorms across all 179 norm modules (`fwd_rel = 1.48e-5`, unweighted `dx_rel = 7.00e-8`).
   - `inkling2_dual_norm_cat` & `inkling2_message_mix`: fused `MessageGate` dual-norm concat and gated residual mixing.
3. **Chunked 200k-Vocab Softcapped Cross-Entropy (`inkling2_chunked_head_ce`)**: Filters `-100` prompt positions and computes `softcap * tanh(logits / softcap)` cross-entropy in HBM-tiled chunks without materializing `[B, S, 200058]` logits (`loss_diff = 0.00e+00`, `acc_diff = 0.00e+00`), cutting max-batch peak VRAM by `39.8–49.7 GiB` and unlocking `32k × 1`.
4. **Pass-Aware Looped Selective Uncheckpointing (`_select_uncheckpointed_inkling2_layers`)**: Queries `layer_passes(cfg)` so 3-pass looped layers (`6..17`) and 1-pass pre/post-loop layers are budgeted accurately against live HBM headroom (preserving a `28 GiB` safety reserve) for micro-batches `<= 8,192` tokens, eliminating redundant backward recomputation without risking OOM on large batches.

---

## Validation & Artifacts

All tests passed prior to the 5-repeat sweep (`HF Job Droptops/6b14e16ddccc34da9456fe28`):
- **CPU suite:** `9 passed` (`tests/cpu/models/test_inkling2_fast_paths.py` + block residual checks).
- **Upstream Hopper GPU test:** `tests/gpu/kernels/test_inkling2_block_residual.py` — `one_query: PASS`, `three_queries: PASS`.
- **Custom GPU kernel & E2E parity suite:** `tests/gpu/kernels/test_inkling2_kernels.py` — `6/6 PASS` (`ALL_OPT_INKLING_GPU_PARITY_CHECKS_PASSED`, E2E `loss_diff = 3.15e-5`).

Tracked artifacts in `competition/opt-inkling/artifacts/` (with SHA-256 manifest in `sha256_manifest.txt`):
- `inkling2-mini-sft-lora-1gpu-result.json` & `inkling2-mini-sft-lora-1gpu-report.txt`
- `v2_official_5rep_part1_hf_run.log` (`Droptops/6b14e9775f905d98005ec907`)
- `v2_official_5rep_part2_brev_resume_run.log` (NVIDIA Brev `n4l2nnxrp`, stock `halo:hopper-1.3.0`)
- `v2_validation_preview_run.log` (`Droptops/6b14e16ddccc34da9456fe28`)

---

## How to Reproduce

```bash
# Quick single-point verification (~3 minutes on 1x H200 inside public.ecr.aws/whitecircle/halo:hopper-1.3.0)
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x5

# Full 12-point, 5-repeat official reference comparison
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base 71fadc48426797d70e9f69a90944587dd86d839a \
  --repeats 5
```

---

## Platforms Used

- **Hugging Face Jobs (`1x NVIDIA H200 SXM`):** Used for baseline profiling (`Droptops/6b14d7005f905d98005e7dd2`), CPU + GPU parity validation & 1-repeat preview (`Droptops/6b14e16ddccc34da9456fe28`), and Part 1 of the official 5-repeat sweep (`Droptops/6b14e9775f905d98005ec907`, covering `1024x1..4096x5` and 9/10 launches of `8192x1`).
- **NVIDIA Brev (`1x NVIDIA H200 SXM`, `gpu-h200-sxm.1gpu-16vcpu-200gb`, instance `n4l2nnxrp`):** Used to complete Part 2 (`8192x1/head-5`, `8192x2`, `16384x1`, `32768x1`) inside the identical stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container with 100% SHA-256 read-back verification of all 94 prior launches and zero kit modifications.
- **Hugging Face Spaces:** Hosts the public interactive engineering writeup at `Droptops/halo-opt-inkling-writeup`.
