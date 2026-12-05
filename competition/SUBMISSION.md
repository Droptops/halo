# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it` (`rev: 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`)
- Dataset: `HuggingFaceH4/ultrachat_200k` (`split: train_sft`, `rev: 8049631c405ae6576f93f445c6b8166f76f5505a`)
- Container image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`)
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `gemma4-26b-a4b-sft-ep2`
- Best-use tracks: none
- Team lead: `@Droptops`
- Branch of the public fork that holds the final code: `opt-gemma`
- Writeup: https://huggingface.co/spaces/Droptops/halo-opt-gemma-writeup
- Post: https://x.com/mannyv_sol/status/2128842740041712025

## What changed and why

`google/gemma-4-26B-A4B-it` combines a 262,144-token softcapped vocabulary (`final_logit_softcapping=30.0`), 30 MoE layers with 128 routed experts (top-8) whose BF16 router margins are thin, 25 sliding-window attention layers (`head_dim=256`, window `1,024`), and 5 wide global attention layers (`head_dim=512`, `attention_k_eq_v=True`). Because thin router margins amplify forward numerical drift into expert routing flips, we implemented a modular **5-Layer Exact-Forward + Fast-Backward SFT Optimization Stack** with zero new dependencies, zero new YAML config keys, and zero edits under `scripts/benchmarks/reference/`, `competition/relaxed_repeats.py`, or `.github/sensitive-paths`:

1. **Softcapped Liger Fused Linear Cross-Entropy (`FLCE`)** (`halo/model_loading/liger/{cross_entropy,family_specs,fused_modules,dispatch}.py`): Registers `gemma4`/`gemma4_text` directly with `flce_default=True`, eliminating the `[B*S, 262144]` fp32 logits + gradient materialization while forwarding `final_logit_softcapping=30.0` into Liger's kernel. Uses adaptive logits chunk sizing (`512 MiB` up to `5,120` tokens; `256 MiB` past `5,120` tokens), `bf16` `grad_weight` accumulation on large-vocab heads (avoiding a `2.75 GiB` fp32 buffer when chunk counts stay `<= 16`), a low-VRAM pre-FLCE caching-allocator defrag guard (`torch.cuda.empty_cache()` only when free VRAM falls below needed FLCE scratch and unused reserved headroom covers the target buffer), and bit-exact fallback to stock `Gemma4ForConditionalGeneration.forward` whenever multimodal inputs (`pixel_values`, etc.) are present.
2. **SM90 Hopper Multi-Tensor Fused `AdamWBF16`** (`halo/optimizers/adamw_bf16.py`): Enables `(9, 0)` Hopper in `_MULTI_TENSOR_LAUNCH_CAPABILITIES` after verifying identical PTX/TTGIR store dataflow and float ops across all 9 specializations, reducing 627 separate single-tensor launches to 3 grouped launches per step (verified **0 bit mismatches** vs forced single-tensor across 304 mixed bf16/fp32 params and 10 steps on H200).
3. **Bit-Exact Inline-PTX Single-Tensor Triton RoPE** (`halo/kernels/fused_rope.py`): Replaces Gemma 4's 60 unfused per-layer single-tensor rotary op chains with a single-pass Triton kernel using explicit inline PTX rounding barriers (`cvt.rn.bf16.f32` / `cvt.rn.f16.f32`) so both forward and backward match eager PyTorch bit-for-bit (`torch.equal == True`).
4. **Gated Exact-Forward + 1-Pass Persistent Triton `Gemma4RMSNorm` Backward** (`halo/kernels/fused_rms_norm.py`): Keeps bit-exact `F.rms_norm` forward and fuses `dX` + partial `dW` into one HBM read pass, gated strictly to large planes (`n_rows >= 8,192` and `numel >= 8M`) so small hidden norms stay on native PyTorch C++ backward.
5. **Exact-Forward + FA3 / O(S)-Tiled Backward Attention** (`halo/models/attention/sdpa_flex_sliding.py`, `halo/kernels/tiled_causal_attention.py`): Pairs bit-exact mem-efficient SDPA / compiled FlexAttention (`return_lse=True`) forwards with FlashAttention-3 backward on Hopper for pure sliding causal layers, and pairs bit-exact matmul / SDPA forwards on 512-dim global layers with an O(S)-memory GQA-aware tiled backward (eliminating saved `[B, H, S, S]` score planes and deduplicating `K == V` repeats past the 2 GiB budget).

Note: All throughput and peak-memory numbers below are **full-stack** measurements of the 5 layers combined; standalone per-component speedup ablations were not benchmarked.

## Result

Official `compare.py run gemma4-26b-a4b-sft-ep2 --base 2edfc96f20515d17341b90bbee25ac3186076df2 --repeats 5` on **2× NVIDIA H200 SXM** inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`):
- **12 logical points** collapsed to **8 physical points** (`5` jointly fitting, `1` head-only `seq 8k, batch 1`, `2` both-OOM `seq 16k` / `seq 32k`), **`97` total launches**, **`6,145.9 s` (`~102.4 min`) wall time** (`5,611.1 s` launch time).
- **Verdict & provenance:** `verdict.pass: true`, `points_complete: true`, `kit_modified: false`, `head.modified: false`, `head_changed_during_run: false`, `627/627` parameter updates matching base on every point. Executable `halo/` code is bit-identical to measured head `79331d0668c5b152398ec525b4bab4876f5c3b9c` (`git diff 79331d06..HEAD -- halo/` is empty).

```text
gemma4-26b-a4b-sft-ep2: base 2edfc96f2051, head 79331d0668c5
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB  checks
seq 1k, batch 1                    2,910.6             3,281.1    1.127     101.9     100.5  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 1k, batch 5                    7,405.0            10,219.3    1.380     126.0     116.7  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 2k, batch 1                    5,252.9             5,636.6    1.073     101.9     100.5  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 2k, batch 2                    7,696.2             8,932.4    1.161     118.1     107.4  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 4k, batch 1                    7,538.7             8,727.2    1.158     121.9     107.5  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 8k, batch 1                          -             7,526.1        -         -     134.9  does not fit on base
seq 16k, batch 1                         -                   -        -         -         -  does not fit on base and head
seq 32k, batch 1                         -                   -        -         -         -  does not fit on base and head
gain (geometric mean over 5 of 8 points): 1.175 (+17.5%, 5 points outside noise)
```

- **Headline full-stack throughput:** `5,800.9 -> 6,818.1 tok/s/GPU` (**`1.17535×` / `+17.53%` geomean** over the 5 jointly fitting physical points; 5/5 outside noise, peak `+38.0%` at `1024x5`).
- **Headline full-stack peak allocated memory:** `-9.3 GiB` at `1024x5`, `-10.7 GiB` at `2048x2`, **`-14.4 GiB`** at `4096x1`.
- **New context length unlocked (`seq 8k, batch 1`):** Head fits 5/5 official repeats at **`7,526.1 tok/s/GPU`** (`134.9 GiB` allocated) where base Halo 1.3.0 OOMs 5/5 times (excluded from joint-fit geomean). Independent cold 2×H200 verification confirmed base OOMs on both ranks (`torch.OutOfMemoryError` on step 2 at `134.80–134.85 GiB` allocated + `2.33–2.41 GiB` reserved-unallocated out of `139.81 GiB`), while 2 cold 25-step head runs completed cleanly (`0` OOMs, `134.79–134.91 GiB` peak allocated, **`137.43–137.44 GiB` peak reserved**, `2.37–2.38 GiB` reserved headroom, `84–86` allocator retries, `6–7` pre-FLCE `empty_cache` calls).
- **OOM manifest convention:** `competition/submission.yaml` embeds `compare.py report`'s verbatim `result:` block (6 jointly-fitting logical entries in `result.points`, with the 6 non-jointly-fitting `8k/16k/32k` logical points listed in `result.conditions`, matching `scripts/benchmarks/reference/judging.py:build_result_block`).

## Differential Gradient, Router & Optimizer-Step Equivalence Audit

Because exact forward equality and kit loss-band checks alone do not prove end-to-end training or gradient equivalence, we ran a dedicated CPU + 2×H200 GPU differential audit inside the digest-pinned stock container (`competition/opt-gemma/artifacts/remediation_audit_report.md`):

- **Unit & kernel differential suites:** `332` existing CPU tests + `140` core & new remediation CPU tests (`test_opt_gemma_remediation_cpu.py`) PASSED; `test_liger_family_kernels.py`, `test_sdpa_flex_sliding.py`, and `test_opt_gemma_remediation_gpu.py` (6/6 checks: FLCE 1–16 chunks at `V=262,144` `bf16` vs `fp32` `grad_weight`, Flex+FA3 `ln`-LSE & window boundaries `1022..1025`, `K is V` vs `K == V` `0.00e+00`, noncontiguous strides, odd tile tails `1023/1024/1025/1537`, FMA-barrier RoPE bit-exactness, RMSNorm thresholds & near-zero variance, SM90 AdamWBF16 0 bit mismatches) ALL PASSED (`RC=0`).
- **Paired real-model equivalence (`2048x1` & `4096x1`, 25 steps, identical weights/seed/batches):**
  - **Step-1 router decisions (30 MoE layers, both ranks):** **`0 / 122,880` flips at `2048x1`** and **`0 / 245,760` flips at `4096x1`** (`0.000000%` set/ordered/slot flip rate, `max_logit_abs_diff = 0.00e+00`) — confirming bit-exact forward routing on tested paths.
  - **Step-1 gradients (all 627 local tensors):** `nonfinite = 0`, global cosine `0.9990–0.9998` (`global L2 = 2.08–5.38e-2` vs stock `base_2 vs base_1 = 3.23–5.79e-6`). A 10-launch single-layer-on causal ablation at `2048x1` proved `head_all_off` and `head_only_rope` match base to `3.3–3.6e-6` (`567/627` bit-exact), `head_only_flce` (`bf16` dW) and `head_only_flce_fp32` (`fp32` dW) are identical to 5 significant digits (`4.0625e-2`), and each non-bit-exact backward kernel introduces normal `1e-5..4e-3` single-layer BF16 rounding amplified along Gemma 4's step-1 backward Jacobian.
  - **25-step trajectory equivalence (vs stock `base_2 vs base_1` repeat variability):**
    - `2048x1`: stock `base_2 vs base_1` (`loss_mean Δ = 0.0172`, `param L2 = 4.21e-4`, `upd_vs_w0 L2 = 0.847`, `exp_avg L2 = 1.006`) vs `head_1/head_2` (`loss_mean Δ = 0.0013–0.0051`, `param L2 = 3.94–4.05e-4`, `upd_vs_w0 L2 = 0.793–0.814`, `exp_avg L2 = 0.892–0.902`).
    - `4096x1`: stock `base_2 vs base_1` (`loss_mean Δ = 0.0164`, `param L2 = 4.17e-4`, `upd_vs_w0 L2 = 0.846`, `exp_avg L2 = 1.192`) vs `head_1/head_2` (`loss_mean Δ = 0.0028–0.0069`, `param L2 = 4.26–4.34e-4`, `upd_vs_w0 L2 = 0.864–0.881`, `exp_avg L2 = 1.185–1.252`).
- **Artifacts:** `competition/opt-gemma/artifacts/gemma4-26b-a4b-sft-ep2-result.json`, `gemma4-26b-a4b-sft-ep2-report.txt`, `remediation_audit_report.md`, `remediation_gpu_kernel_audit.json`, `remediation_paired_equivalence_audit.json`, `remediation_raw_logs.tar.gz`, and `sha256_manifest.txt`.

## How to reproduce

Inside stock `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5` on 2× NVIDIA H200 SXM (no tokens required):

```bash
# Single-point spot check (run.command: ~4 min cold including download/data build; 60.8 s warm)
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1

# Full official 12-logical / 8-physical point sweep (97 launches, ~102.4 min on 2x H200)
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 \
  --base 2edfc96f20515d17341b90bbee25ac3186076df2 \
  --repeats 5

# Differential CPU & GPU kernel verification
pytest -v tests/cpu/model_loading/test_liger_gemma4_flce.py \
          tests/cpu/models/test_flex_sliding_fast_paths.py \
          tests/cpu/optimizers/test_adamw_bf16_fused_launch.py \
          tests/cpu/models/test_opt_gemma_remediation_cpu.py
python tests/gpu/kernels/test_liger_family_kernels.py
python tests/gpu/kernels/test_sdpa_flex_sliding.py
python tests/gpu/kernels/test_opt_gemma_remediation_gpu.py
```

## What it builds on

Nothing beyond stock Halo 1.3.0 (`2edfc96f20515d17341b90bbee25ac3186076df2`) and its pre-installed container libraries (PyTorch `2.11.0a0+a6c236b`, Triton `3.6.0`, Liger Kernel `0.8.4`, FlashAttention-3 / FlashAttention-2).

## Limits

- **Long context without gradient checkpointing:** On 2× H200 (`139.81 GiB`/GPU), `seq 16k` and `seq 32k` OOM on both base and head (`gradient_checkpointing` is fixed off by the reference row). At `seq 8k, batch 1`, head fits cleanly (`0` OOMs across all official and cold audit runs) with `2.37 GiB` reserved headroom (`137.44 GiB` peak reserved).
- **Scoped equivalence:** Exact forward equality is verified on tested paths (`0` step-1 router flips at `2k` and `4k`), not bit-exact end-to-end training; alternate backward kernels introduce normal BF16 rounding differences whose 25-step trajectory deltas stay within stock base-vs-base repeat variability.
- **Manual `FLASH_ATTENTION_DETERMINISTIC=1` at `head_dim=256` on Hopper:** Upstream FA3 `_flash_attn_backward` does not support `deterministic=True` at `head_dim=256` (`flash_api_stable.cpp:1441`; `head_dim=128` passes bit-exact). Default training (`deterministic=False`) is unaffected, Halo's `full_determinism: true` already rejects `sdpa_flex_sliding`, and setting `HALO_FLEX_SLIDING=0` disables FA3 sliding backward if manual `FLASH_ATTENTION_DETERMINISTIC=1` is required.
- **Hardware & parallelism scope:** `_ExactFlexFwdFlashBwd` targets Hopper SM90; Ampere and Blackwell cleanly fall back to compiled FlexAttention backward while keeping FLCE, RoPE, RMSNorm, and tiled 512-dim global attention eligible (no unmeasured Ampere/Blackwell speedup is claimed). Only 2× H200 EP2 (`gemma4-26b-a4b-sft-ep2`) was benchmarked; 8-GPU EP8 was not separately benchmarked.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02
