# Halo Competition — `opt-meta` Submission (`muse-glimmer-30b-sft-lora-1gpu`)

- **Track:** `opt-meta` (`sft-step-time`)
- **Branch:** `opt-meta` (pushed identically to `Droptops/halo-private` and public `Droptops/halo`)
- **Model:** `meta-models/Muse-Glimmer-30B` (`rev 1297fd7dfeac4598948a5d15886968435c81c2b7`)
- **Reference Row:** `muse-glimmer-30b-sft-lora-1gpu` on `1x NVIDIA H200 SXM` (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`)
- **Base Commit:** `71fadc48426797d70e9f69a90944587dd86d839a`
- **Measured Code Commit:** `badd2249759cd835b7023088733878939a2056bc` (0 files changed under `halo/` or `scripts/` since measurement)
- **Public Writeup:** [https://huggingface.co/spaces/Droptops/halo-opt-meta-writeup](https://huggingface.co/spaces/Droptops/halo-opt-meta-writeup)
- **Team Lead:** `@Droptops` (Manny Villegas)
- **Contributors:** Manny Villegas (`@Droptops`), Antigravity (`Gemini 4 Neon`), and ChatGPT (`OpenAI GPT-6.2`, independent technical and artifact review)

---

## Headline Official 5-Repeat Results (`--repeats 5`, 12-Point Sweep)

- **Official Geometric Mean Gain:** **`1.2126×` (`+21.26%`)** — `2,344.9 -> 2,843.3 tokens/s/GPU` across **9/9 shared points** (**8/9 outside noise**, `1024x1` within noise counted as `1.0×`).
- **Peak Single-Point Speedup & Throughput:** **`1.262×` (`+26.2%`)** at `seq 1k, batch 16` (`2,573.0 -> 3,247.6 tok/s/GPU`), **`1.259×`** at `seq 2k, batch 8` (`3,209.9 tok/s/GPU`), and **`1.258×`** at `seq 4k, batch 5` (`3,179.2 tok/s/GPU`).
- **Strictly Lower Peak VRAM on 9/9 Shared Points (Zero Memory Tradeoff):** Up to **`-46.4 GiB`** (`4k × 5`: `125.3 -> 78.9 GiB`, `-37.0%`) and **`-37.2 GiB`** (`1k × 16`, `2k × 8`, `8k × 2`, `16k × 1`: `111.8 -> 74.6–74.7 GiB`, `-33.2%`).
- **32k Context Unlocked on 1× H200:** Baseline OOMs at `seq 32k, batch 1` on `24.66 GiB` of fp32 `202,048`-vocab logits; our stack trains cleanly at **`2,948.2 tok/s/GPU`** in just **`91.6 GiB`** (`49.4 GiB` free headroom).
- **Strict Numerical & Kit Verification:** `verdict.pass = true`, `points_complete = true`, `kit_modified = false`, `head.modified = false`, **0 failed checks** across all 10 measured points (`|Δloss_mean| <= 0.00121`, 3.7×–735× inside the 0.5% tolerance floor), and exact `728/728` stepped LoRA parameters.

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Base Peak (GiB) | Head Peak (GiB) | Δ Peak GiB | Δ `loss_mean` / Allowed | Checks |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | 1,696.1 | 1,669.9 | `1.000×` *(noise)* | 61.1 | **58.8** | **`-2.3`** | `-0.000464 / 0.003882` | ALL PASS |
| `seq 1k, batch 16` | 2,573.0 | **3,247.6** | **1.262×** | 111.8 | **74.6** | **`-37.2`** | `-0.001151 / 0.004463` | ALL PASS |
| `seq 2k, batch 1` | 2,181.8 | 2,669.8 | **1.224×** | 64.4 | **59.8** | **`-4.6`** | `-0.000293 / 0.004115` | ALL PASS |
| `seq 2k, batch 8` | 2,549.4 | 3,209.9 | **1.259×** | 111.8 | **74.6** | **`-37.2`** | `-0.001208 / 0.004487` | ALL PASS |
| `seq 4k, batch 1` | 2,391.0 | 2,894.8 | **1.211×** | 71.2 | **61.9** | **`-9.3`** | `-0.000222 / 0.004295` | ALL PASS |
| `seq 4k, batch 5` | 2,526.8 | 3,179.2 | **1.258×** | 125.3 | **78.9** | **`-46.4`** | `-0.000825 / 0.004395` | ALL PASS |
| `seq 8k, batch 1` | 2,441.4 | 3,012.3 | **1.234×** | 84.7 | **66.2** | **`-18.6`** | `-0.000226 / 0.004362` | ALL PASS |
| `seq 8k, batch 2` | 2,468.6 | 3,086.7 | **1.250×** | 111.8 | **74.7** | **`-37.1`** | `+0.000006 / 0.004410` | ALL PASS |
| `seq 16k, batch 1` | 2,425.1 | 3,006.9 | **1.240×** | 111.8 | **74.7** | **`-37.1`** | `-0.001024 / 0.004435` | ALL PASS |
| `seq 32k, batch 1` | OOM | **2,948.2** | **UNLOCKED** | OOM | **91.6** | **UNLOCKED** | — | fits head only |
| **Geomean (9 shared)** | **2,344.9** | **2,843.3** | **1.2126× (+21.26%)** | — | — | **9/9 lower** | **8/9 outside noise** | **PASS** |

---

## Method & Architecture (`halo/kernels/muse_glimmer.py`, `halo/models/families/muse_glimmer.py`, `halo/trainers/sft.py`)

Baseline profiling of `meta-models/Muse-Glimmer-30B` on 1× H200 (`Droptops/6b14ccc05f905d98005e3d38`) exposed `>1.6 s/step` of unfused elementwise overhead (Centered RMSNorm, Q/K head norm + `qk_scale=3.87` + RoPE/NoPE, attention gating, SwiGLU, and 364 LoRA `r=64` projections) plus `24.66 GiB` of fp32 `202,048`-vocab logits causing OOM at 32k:

1. **Inline-PTX FMA-Proof Head Norm + Scale + RoPE (`muse_head_norm_scale_rope`)**: Fuses `transpose(1,2) + weightless RMSNorm + scale + RoPE` (handling both RoPE sliding and NoPE full layers) using explicit inline PTX (`_mul_round_add_bf16` / `_mul_round_add_fp16`) so LLVM cannot contract `bf16(a*b) + bf16(c*d)` into an fp32 FMA; achieves `fwd_rel <= 2.16e-5` and `dx_fused_vs_fp64 = 1.66e-3` (**2.05× closer to fp64** than stock eager backward `3.41e-3`).
2. **Bit-Exact Frozen-Base cuBLAS `addmm_` LoRA (`muse_lora_linear`)**: Fuses `base(x) + scaling * (x @ A.T) @ B.T` directly into cuBLAS `addmm_` across all 364 LoRA `r=64` projections (accepting `nn.Identity` and zeroed `nn.Dropout(0.0)` cleanly) with **100% bit-exact parity** (`fwd_rel=0.00e+00`, `dx_rel=0.00e+00`, `dA_rel=0.00e+00`, `dB_rel=0.00e+00`).
3. **Fused Centered RMSNorm, Attention Gate, and SwiGLU**: `muse_centered_rms_norm` (`fwd_rel <= 1.45e-5`, zero `dW` when frozen), `muse_attn_gate` (`fwd_rel = 0.00e+00`), and `muse_swiglu`.
4. **Chunked 202k-Vocab Softcapped Cross-Entropy (`muse_chunked_head_ce`)**: Filters `-100` tokens first and computes exact `MuseHeadTransform` (`output_multiplier` + `softcap * tanh(x / softcap)`) in HBM-tiled chunks without materializing `[B, S, 202048]` logits (`loss_diff <= 2.86e-6`, `acc_diff = 0.00e+00`, **2.6× closer to fp32** than eager backward), saving up to `46.4 GiB` VRAM and unlocking `32k × 1` at `91.6 GiB`.

---

## Validation & Artifacts

All tests passed on measured commit `badd2249` inside `Droptops/6b14ea74dccc34da9457215d`:
- **CPU suite:** `63 passed, 6 skipped` (optional local tokenizer cache checks in `test_muse_glimmer_support.py`), `902 subtests passed`.
- **Hopper H200 GPU Kernel & E2E Parity Suite:** `tests/gpu/kernels/test_muse_glimmer_kernels.py` — `6/6 PASS` (`ALL_MUSE_GLIMMER_GB10_PARITY_CHECKS_PASSED`, E2E `loss_diff = 1.12e-4`).

Tracked artifacts in `competition/opt-meta/artifacts/` (with SHA-256 manifest in `sha256_manifest.txt`):
- `muse-glimmer-30b-sft-lora-1gpu-result.json` & `muse-glimmer-30b-sft-lora-1gpu-report.txt`
- `v9_official_5rep_part1_hf_run.log` (`Droptops/6b14ea74dccc34da9457215d`)
- `v9_official_5rep_part2_brev_resume_run.log` (NVIDIA Brev `n4l2nnxrp`, stock `halo:hopper-1.3.0`)

---

## How to Reproduce

```bash
# Quick single-point verification (~3 minutes on 1x H200 inside public.ecr.aws/whitecircle/halo:hopper-1.3.0)
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x5

# Full 12-point, 5-repeat official reference comparison
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base 71fadc48426797d70e9f69a90944587dd86d839a \
  --repeats 5
```

---

## Platforms Used

- **Hugging Face Jobs (`1x NVIDIA H200 SXM`):** Used for baseline profiling (`Droptops/6b14ccc05f905d98005e3d38`), kernel validation & 5-point preview (`Droptops/6b14df86dccc34da9456f2f1`), and Part 1 of the official 5-repeat v9 sweep (`Droptops/6b14ea74dccc34da9457215d`, covering `1024x1..4096x5` + 4/10 launches of `8192x1`).
- **NVIDIA Brev (`1x NVIDIA H200 SXM`, `gpu-h200-sxm.1gpu-16vcpu-200gb`, instance `n4l2nnxrp`):** Used to complete Part 2 (`8192x1` remaining 6 launches, `8192x2`, `16384x1`, `32768x1`) inside the identical stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container with 100% SHA-256 read-back verification of all 64 prior launches and zero kit modifications.
- **Hugging Face Spaces:** Hosts the public interactive engineering writeup at `Droptops/halo-opt-meta-writeup`.
