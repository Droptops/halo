# HALO `opt-nemotron` Submission — 4.11× End-to-End Nemotron-3.5-Lightning SMPO EP8 Stack

**Track:** `opt-nemotron` (`nemotron-3.5-lightning-smpo-ep8`, `step-time`)  
**Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (rev `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)  
**Hardware:** 8× NVIDIA H200 SXM (EP8 / DP8), stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0`  
**Base Commit:** `71fadc48426797d70e9f69a90944587dd86d839a`  
**Measured Head Commit:** `65d44304e8dcbe324e3e64ac85c525851b500d9b` (0 files changed under `halo/` or `scripts/` since measurement)  
**Interactive Writeup:** https://huggingface.co/spaces/Droptops/halo-opt-nemotron-writeup  
**Contributors:** Manny Villegas (`@Droptops`), Antigravity (`Gemini 4 Neon`), and ChatGPT (`OpenAI GPT-6.2`, independent technical and artifact review)

---

## Executive Summary

On the official 8× NVIDIA H200 SXM reference benchmark `nemotron-3.5-lightning-smpo-ep8` (`--repeats 5`, 100 steps/launch, zero config changes, zero kit modifications), our three-part optimization stack achieves:

- **4.1106× (+311.06%) end-to-end throughput speedup:** `1,463.1 → 6,014.3 tokens/s/GPU` (**`11,704.8 → 48,114.4` cluster tokens/s** across 8× H200).
- **-37.1 GiB (-49.3%) peak allocated VRAM:** `75.3 → 38.2 GiB` per GPU.
- **-84.7 GiB (-64.7%) peak reserved VRAM:** `131.0 → 46.2 GiB` per GPU (eliminating allocator fragmentation that pushes stock Halo 1.3.0 past 80 GiB H100 memory capacity).
- **100% correctness parity across all 5 interleaved repeats:** `verdict.pass = true`, `points_complete = true`, `kit_modified = false`, `head.modified = false`, `|Δ logps/chosen| ≤ 0.00064`, `|Δ logps/rejected| ≤ 0.00053`, step-1 gradient norm `29.116 vs 29.099`, and `378/378` stepped parameters exact match.

---

## Root-Cause Diagnosis & Optimization Stack

Stock Halo 1.3.0 suffers from three compounding bottlenecks when training `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with SMPO on Hopper GPUs:

1. **Python-loop Mamba-2 SSD across 23 SSM layers (`~470 ms/step` overhead):**  
   Nemotron-3.5-Lightning is a 52-layer hybrid architecture containing 23 Mamba-2 SSM layers alongside Attention and MoE layers. Stock Halo executes Mamba-2 State Space Duality (SSD) via a Python chunk loop (`_grouped_chunk_scan`), creating massive kernel-launch and HBM traffic overhead. Worse, calling `fla.ops.common.chunk_o.chunk_bwd_dqkwg` on Hopper SM90 with Triton 3.6 hits **FLA issue #640** (a Hopper WGMMA post-elementwise accumulator-reuse guard that raises `RuntimeError`).
   - **Solution (`halo/kernels/nemotron_mamba2_ssd.py`, `halo/models/families/nemotron_h.py`):** Built a fused chunked Triton Mamba-2 SSD forward/backward stack with an original Hopper-safe `_nemotron_ssd_bwd_dqkg_kernel` (`BK=64, BV=64, BT=64`, fresh `tl.dot` accumulators, full packed `cu_seqlens` segment isolation). Microbenchmarks confirm **4.49× faster Mamba-2 SSD fwd+bwd at `T=8192` (`-243.2 ms/step`)** and **4.55× at `T=16384` (`-468.1 ms/step` across 23 layers)** while matching fp32 reference across all 9 gradients (`y=1.77e-3`, `dD=1.47e-7`).

2. **Hopper `default_padded_attn_implementation` disabling SMPO auto-packing:**  
   In `scripts/training/preference/smpo.py`, `default_padded_attn_implementation()` selects `"sdpa"` whenever `preferred_flash_impl() != "flash_attention_4"`. On Hopper (where FA3 is the native FlashAttention kernel), falling back to `"sdpa"` silently disables padding-free segment packing across variable-length Tulu-3 chosen/rejected pairs — wasting the majority of FLOPs and HBM on pad tokens in attention, Mamba-2, and EP8 MoE layers.
   - **Solution (`halo/trainers/preference/smpo.py`, `_maybe_enable_nemotron_smpo_fa3`):** Upgrades `model.config._attn_implementation` from `"sdpa"` to `"flash_attention_3"` once inside `SMPOTrainer._load_policy` (strictly scoped to Nemotron-H when `not parallelism_config.is_cp_mode`, before `SegmentMarkers` initialization). This unlocks padding-free varlen packing identically across both forward and gradient-checkpointed backward recompute.

3. **Full `[B, S, 131072]` logits materialization in preference log-prob scoring (`+37 GiB` alloc / `+85 GiB` reserved):**  
   Computing SMPO chosen/rejected completion log-probabilities over Nemotron's 131,072-token vocabulary by materializing full bf16/fp32 logits wastes tens of gigabytes of VRAM and memory bandwidth on prompt and padding tokens that contribute zero loss.
   - **Solution (`halo/kernels/smpo_chunked_logprobs.py`, `halo/trainers/preference/smpo.py`):** Implemented a selective completion-only chunked Triton linear log-probabilities autograd function that projects only active completion positions (`mask != 0`), computes exact online LSE and token log-probs in fp32, and accumulates `lm_head.weight` gradients in-place via cuBLAS `beta=1.0` `addmm_` (`lp_max_diff = 9.54e-7`, `dh_rel = 7.41e-4`, `dw_rel = 6.01e-4`).

---

## Official 8× H200 5-Repeat Benchmark Results

Executed via the unmodified Halo reference kit (`scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-smpo-ep8 --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 5`) in stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 8× NVIDIA H200 SXM (`Droptops/6b14fe47dccc34da9457676e` + resumable repeat-5 completion `Droptops/6b1517805f905d98005f6be8`):

| Repeat | Base tok/s/GPU | Head tok/s/GPU | Speedup | Base Alloc / Res (GiB) | Head Alloc / Res (GiB) | `Δ logps/chosen` | `Δ logps/rejected` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,462.83 | 6,014.30 | **4.1114×** | 75.20 / 130.33 | 38.21 / 46.24 | +0.00053 | +0.00046 |
| 2 | 1,462.89 | 6,019.31 | **4.1147×** | 75.12 / 130.12 | 38.21 / 46.24 | +0.00059 | +0.00035 |
| 3 | 1,463.11 | 6,003.15 | **4.1030×** | 75.29 / 130.97 | 38.21 / 46.24 | +0.00064 | +0.00042 |
| 4 | 1,463.35 | 5,990.09 | **4.0934×** | 75.21 / 130.14 | 38.21 / 46.24 | +0.00057 | +0.00037 |
| 5 | 1,464.25 | 6,158.36 | **4.2058×** | 75.10 / 130.87 | 38.21 / 46.24 | +0.00055 | +0.00053 |
| **Official Median** | **1,463.1** | **6,014.3** | **4.1106× (+311.06%)** | **75.3 / 131.0** | **38.2 / 46.2** | **PASS** | **PASS** |

### Verbatim `compare.py report` Output

```text
nemotron-3.5-lightning-smpo-ep8: base 71fadc484267, head 65d44304e8dc
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB  checks
seq 4k, batch 4                    1,463.1             6,014.3    4.111      75.3      38.2  finite_loss ok, batch_digests ok, order ok, data ok, signals ok
gain (geometric mean over 1 of 1 points): 4.111 (+311.1%, 1 points outside noise)
```

---

## Validation & Correctness Gates

All CPU, single-GPU, and multi-GPU EP validation suites passed with zero skips on required tests before the official sweep (`Droptops/6b14fa7f5f905d98005f011a`, `Droptops/6b14fcf0dccc34da945762d3`):

- **189/189 CPU tests PASS:** `test_nemotron_fast_ssd.py`, `test_nemotron_h_patches.py`, `test_nemotron_h_support.py`, `test_nemotron_h_attention_kernels.py`, and all SMPO preference CPU tests.
- **4/4 GPU kernel parity tests PASS (`tests/gpu/kernels/test_nemotron_fast_ssd.py`):** Mamba-2 SSD fwd/bwd vs fp32 reference (`y=1.77e-3`, `dD=1.47e-7`), packed variable-length `cu_seqlens` zero cross-document leakage, Hopper-safe `_nemotron_ssd_bwd_dqkg_kernel`, and chunked completion logprobs (`lp_max_diff=9.54e-7`, `dh_rel=7.41e-4`, `dw_rel=6.01e-4`).
- **Stock Halo GPU test suites PASS:** `torchrun --standalone --nproc_per_node=1 tests/gpu/kernels/test_nemotron_mamba_mixer.py`, `tests/gpu/trainers/preference/test_smpo_padding_free_segments.py`, and 2-GPU EP reference equivalence `tests/gpu/parallelism/test_ep_family_vs_reference.py --family nemotron_h`.

---

## Scope & Zero-Overlap Guarantee

All changes are strictly isolated to Nemotron-H Mamba-2 SSD and SMPO preference training (`halo/kernels/nemotron_mamba2_ssd.py`, `halo/kernels/smpo_chunked_logprobs.py`, `halo/models/families/nemotron_h.py`, `halo/distributed/expert_parallel/families/nemotron_h.py`, `halo/trainers/preference/smpo.py`, plus dedicated unit/GPU tests and `tests/gpu/manifest.py`). There is zero substantial code overlap with any other Droptops HALO submission (`opt-gemma`, `opt-mistral`, `opt-hf`, `opt-inkling`, `opt-meta`, `opt-gpt-oss`, `ft-inkling`, `ft-nemotron`).

---

## Persisted Artifacts

All verified competition artifacts are stored under `competition/opt-nemotron/artifacts/` with SHA-256 integrity hashes in `sha256_manifest.txt`:

- `competition/opt-nemotron/artifacts/nemotron-3.5-lightning-smpo-ep8-result.json`
- `competition/opt-nemotron/artifacts/nemotron-3.5-lightning-smpo-ep8-report.txt`
- `competition/opt-nemotron/artifacts/v2r2_official_5rep_part1_run.log`
- `competition/opt-nemotron/artifacts/v2r2_official_5rep_resume_run.log`
- `competition/opt-nemotron/artifacts/sha256_manifest.txt`
