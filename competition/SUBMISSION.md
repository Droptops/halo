# Halo Competition (`opt-hf`) — Packed Varlen Offline GRPO Stack for Qwen3-4B

**Track:** `opt-hf` (`other` — Offline GRPO training step-time optimization)  
**Model:** `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`)  
**Reference Row:** `qwen3-4b-offline-grpo-1gpu` (1× NVIDIA H200 SXM, `--repeats 5`, stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0`)  
**Base Commit:** `71fadc48426797d70e9f69a90944587dd86d839a`  
**Measured Code Commit:** `5018772797e9dbe75191126d58f5d08b82c48bb3` (0 files modified under `halo/` or `scripts/` since measurement)  
**Interactive Writeup:** https://huggingface.co/spaces/Droptops/halo-opt-hf-writeup  
**Contributors:** Manny Villegas (`@Droptops`), Antigravity (`Gemini 4 Neon`), and ChatGPT (`OpenAI GPT-6.2`, independent technical and artifact review)

---

## Executive Summary

On the official 5-repeat reference sweep (`HF Jobs Droptops/6b14eb7c5f905d98005ece3c`, 24 launches, 1,963 s), this zero-config-key Offline GRPO optimization stack achieves a **`2.09014×` (`+109.01%`) geometric mean speedup** (`7.25 -> 15.1 samples/s/GPU`, 2/2 points outside noise) with **0 failed correctness checks**:

| Point | Base (samples/s/GPU) | Head (samples/s/GPU) | Speedup | Base Peak VRAM | Head Peak VRAM | `step1_grad_norm` (Base / Head) | `loss_mean` Delta / Allowed | Checks |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `seq 6k, batch 1` (`6144x1`) | 4.5935 | **6.6554** | **1.4489× (+44.9%)** | 31.48 GiB | **30.76 GiB (-0.72 GiB)** | `3.328125` / `3.328125` (**bit-exact**) | `+0.000082` / `0.000396` (20.8%) | ALL PASS |
| `seq 6k, batch 8` (`6144x8`) | 11.4358 | **34.4818** | **3.0153× (+201.5%)** | 31.65 GiB | 45.86 GiB | `1.367188` / `1.375000` | `+0.000531` / `0.002614` (20.3%) | ALL PASS |
| **Geometric Mean** | **7.25** | **15.1** | **2.0901× (+109.01%)** | — | — | 398 / 398 stepped params | `kit_modified: false` | **`verdict.pass = true`** |

> At `seq 6k, batch 8`, a single H200 reaches **34.48 samples/s/GPU** — **28% faster than stock Halo 1.3.0 on a single Blackwell B300** (`26.9 samples/s`, per `scripts/benchmarks/reference/rows.yaml`).

---

## Architecture & Four-Pillar Optimization Stack

Profiling stock `qwen3-4b-offline-grpo-1gpu` on H200 exposed four orthogonal bottlenecks:
1. **Padded SDPA attention & redundant per-layer varlen syncs:** Offline GRPO completion lengths vary wildly (median 328 tokens, max 1,083), wasting >55% of compute on padding under default Hopper SDPA.
2. **Full-vocabulary `[B, S, 151936]` logits materialization on masked prompt tokens:** Stock logprob scoring projects all prompt + pad tokens through `lm_head` and materializes full FP32 logits.
3. **Python/Triton launch floor on Qwen3 norms & QK-Norm+RoPE:** At `B=1`, 144 Qwen3 RMSNorm + QK-Norm + RoPE launches dominated CPU dispatch (`215 ms` CPU vs `57.5 ms` GPU).
4. **Over-conservative activation checkpointing:** Full decoder checkpointing capped VRAM at 31.6 GiB on a 140 GiB H200 while doubling forward FLOPs.

### Implemented Components (Zero Overlap with Other Tracks)

1. **Packed Varlen Offline GRPO + Scoped Hopper FA3 Upgrade (`halo/trainers/grpo/offline/trainer.py`)**
   - Packs variable-length `[B, S]` trajectories into contiguous `[1, total_non_pad_tokens]` sequences with precomputed `cu_seq_lens_q/k` and `max_length_q/k` (zero per-layer host syncs) and upgrades default Hopper SDPA to FlashAttention-3 varlen inside a trainer-scoped context.
2. **Selective Completion-Only Triton Chunked Linear Logprobs (`halo/kernels/offline_grpo_logprobs.py`)**
   - Projects only valid completion positions through `lm_head` in bounded chunks with fused streaming LSE + target logprob forward and zero-copy cuBLAS `beta=1.0` `addmm_` weight-gradient accumulation in backward.
3. **2D-Tiled Fused Qwen3 QK-Head-Norm + RoPE & Scoped Native RMSNorm (`halo/kernels/qwen3.py`, `halo/models/families/qwen3.py`)**
   - Fuses Qwen3's per-head `q_norm` / `k_norm` RMSNorm and rotary embedding into a single 2D-tiled Triton kernel (`qwen3_qk_head_norm_rope`, `oq_rel = 5.35e-6`, `ok_rel = 4.18e-6` vs FP64) and routes `Qwen3RMSNorm` to PyTorch's native C++ `F.rms_norm` inside the Qwen3 Offline GRPO scope, eliminating >3× CPU launch overhead.
4. **VRAM-Budgeted Adaptive Decoder Uncheckpointing (`halo/trainers/grpo/offline/trainer.py`)**
   - Selectively disables decoder layer gradient checkpointing when measured free VRAM comfortably exceeds token-scaled activation demand, eliminating redundant forward recompute at `batch 8` while staying at 45.9 GiB allocated peak.

---

## Verification & Reproducibility

- **CPU Unit Suite (`CUDA_VISIBLE_DEVICES=""`):** `54/54` tests passed (`903` subtests), including `tests/cpu/grpo/test_offline_grpo_packed_triton.py`.
- **GPU Parity Suite (`tests/gpu/kernels/test_opt_hf_kernels.py`):** `[6/6]` parity checks passed on H200 (selective completion logprobs, fused QK-head-norm+RoPE fwd/bwd, SDPA->FA3 scoped upgrade with/without checkpointing, and `B=1` varlen parity).
- **Official 5-Repeat Benchmark (`compare.py`):**
  ```bash
  python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu \
    --base 71fadc48426797d70e9f69a90944587dd86d839a --repeats 5
  ```
- **Audited Artifacts:**
  - `competition/opt-hf/artifacts/qwen3-4b-offline-grpo-1gpu-result.json`
  - `competition/opt-hf/artifacts/qwen3-4b-offline-grpo-1gpu-report.txt`
  - `competition/opt-hf/artifacts/v4_validation_and_sweep_run.log`
  - `competition/opt-hf/artifacts/sha256_manifest.txt`
