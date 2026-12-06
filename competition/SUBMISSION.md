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
5. **Exact-Forward + Token-Volume-Gated FA3 / O(S)-Tiled Backward Attention** (`halo/models/attention/sdpa_flex_sliding.py`, `halo/kernels/tiled_causal_attention.py`): Pairs bit-exact mem-efficient SDPA / compiled FlexAttention (`return_lse=True`) forwards with FlashAttention-3 sliding backward on Hopper when `B * S >= 2,048` (falling back cleanly to exact SDPA backward below `2,048` tokens, under `FLASH_ATTENTION_DETERMINISTIC=1` at `head_dim > 128`, and on CPU warmup / non-CUDA tensors, with true sliding-window maskless semantics), and pairs bit-exact matmul / SDPA forwards on 512-dim global layers with an O(S)-memory GQA-aware tiled backward (eliminating saved `[B, H, S, S]` score planes and deduplicating `K == V` repeats past the 2 GiB budget).

Note: All throughput and peak-memory numbers below are **full-stack** measurements of the 5 layers combined; standalone per-component speedup ablations were not benchmarked.

## Result

Official `compare.py run gemma4-26b-a4b-sft-ep2 --base 2edfc96f20515d17341b90bbee25ac3186076df2 --repeats 5` on **2× NVIDIA H200 SXM** inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`, HF Jobs `Droptops/6b14cfdd5f905d98005e512a`):
- **12 logical points** collapsed to **8 physical points** (`5` jointly fitting, `1` head-only `seq 8k, batch 1`, `2` both-OOM `seq 16k` / `seq 32k`), **`97` total launches**, **`6,242 s` (`~104.0 min`) wall time**.
- **Verdict & provenance:** `verdict.pass: true`, `points_complete: true`, `kit_modified: false`, `head.modified: false`, `head_changed_during_run: false`, `627/627` parameter updates matching base on every point. Executable `halo/` and `scripts/` code is bit-identical to measured head `36faac915ac08f0d6983da0a5f79f907aa053e94` (`git diff 36faac91..HEAD -- halo/ scripts/` is empty).

```text
gemma4-26b-a4b-sft-ep2: base 2edfc96f2051, head 36faac915ac0
point                    base tokens/s/GPU   head tokens/s/GPU  speedup  base GiB  head GiB  checks
seq 1k, batch 1                    2,934.9             3,059.4    1.042     101.9     100.6  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 1k, batch 5                    7,415.8            10,220.9    1.378     126.0     116.7  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 2k, batch 1                    5,228.4             5,854.2    1.120     101.9     100.5  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 2k, batch 2                    7,628.6             8,888.3    1.165     118.1     107.4  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 4k, batch 1                    7,401.1             8,641.6    1.168     122.0     107.5  finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok
seq 8k, batch 1                          -             7,325.1        -         -     134.9  does not fit on base
seq 16k, batch 1                         -                   -        -         -         -  does not fit on base and head
seq 32k, batch 1                         -                   -        -         -         -  does not fit on base and head
gain (geometric mean over 5 of 8 points): 1.170 (+17.0%, 5 points outside noise)
```

- **Headline full-stack throughput:** `5,775.3 -> 6,754.6 tok/s/GPU` (**`1.16958×` / `+16.96%` geomean** over the 5 jointly fitting physical points; 5/5 outside noise, peak `+37.8%` at `1024x5`, `+16.8%` at `4096x1`).
- **Headline full-stack peak allocated memory:** `-9.3 GiB` at `1024x5`, `-10.7 GiB` at `2048x2`, **`-14.4 GiB`** at `4096x1`.
- **New context length unlocked (`seq 8k, batch 1`):** Head fits 5/5 official repeats at **`7,325.1 tok/s/GPU`** (`134.9 GiB` allocated) where base Halo 1.3.0 OOMs 5/5 times (excluded from joint-fit geomean). Independent cold 2×H200 verification confirmed base OOMs on both ranks (`torch.OutOfMemoryError` on step 2 at `134.80–134.85 GiB` allocated + `2.33–2.41 GiB` reserved-unallocated out of `139.81 GiB`), while 2 cold 25-step head runs completed cleanly (`0` OOMs, `134.79–134.91 GiB` peak allocated, **`137.43–137.44 GiB` peak reserved**, `2.37–2.38 GiB` reserved headroom, `84–86` allocator retries, `6–7` pre-FLCE `empty_cache` calls).
- **Dec 5 Stabilization Promotion (`36faac91`) & Preserved History (`79331d06`):** Prior validated `79331d06` (`1.17535×`, preserved verbatim in `competition/opt-gemma/artifacts/historical_79331d06/`) kept FA3 sliding backward active on small `1024x1` sequences and did not fall back under manual `FLASH_ATTENTION_DETERMINISTIC=1` at `head_dim=256`. Promoted `36faac91` adds the `< 2,048` token exact-SDPA backward gate, automatic `FLASH_ATTENTION_DETERMINISTIC=1` (`hdim > 128`) fallback, true maskless sliding-window semantics, and CUDA-device warmup guard — verified via Stage 1 r5 (`HF Jobs 6b14cb17dccc34da94568856`, 0 skips), Stage 2 standalone 5-repeat `1024x1` (`HF Jobs 6b14cc36dccc34da94568d35`, `verdict.pass=true`, `Δloss_mean = +0.003541` inside `0.5%` floor `0.005650`, `1.0435×` outside noise), and Stage 3 full 12-point 5-repeat sweep (`HF Jobs 6b14cfdd5f905d98005e512a`, `verdict.pass=true`, `1.16958×`, `5/5` outside noise, `0` failures).
- **OOM manifest convention:** `competition/submission.yaml` embeds `compare.py report`'s verbatim `result:` block (6 jointly-fitting logical entries in `result.points`, with the 6 non-jointly-fitting `8k/16k/32k` logical points listed in `result.conditions`, matching `scripts/benchmarks/reference/judging.py:build_result_block`).

## Differential Gradient, Router & Optimizer-Step Numerical Audit

Because exact forward equality and kit loss-band checks alone do not establish gradient or optimizer-step equivalence, we ran a dedicated CPU + 2×H200 GPU differential audit inside the digest-pinned stock container (`competition/opt-gemma/artifacts/remediation_audit_report.md`, strict RFC 8259 JSON with `allow_nan=False` and 78 zero-norm unused vision-projector `other.agg_cosine` fields serialized as `null`):

- **Unit & kernel differential suites:** In Run 1 (9 CPU files, 340 items, `296.07 s` pytest / `298.98 s` wall, `RC=1`), all 8 existing suites passed (`309` passed, `7` skipped for uncached remote-code Laguna/Bailing, `0` failed) while 1 assertion in the initial draft of `test_opt_gemma_remediation_cpu.py` (`17ch_small`) failed (`23/24`); fixing that test in Run 2 passed **`140/140` (`RC=0`, `70.27 s` pytest / `73.53 s` wall)** across the 4 core + remediation CPU suites. On GPU, `test_liger_family_kernels.py` (`RC=0`, `66.73 s`) and `test_sdpa_flex_sliding.py` (`RC=0`, `83.47 s`) passed; `test_opt_gemma_remediation_gpu.py` initially went `5/6` (`RC=1`) on Run 2 after hitting upstream FA3 `FLASH_ATTENTION_DETERMINISTIC=1` at `head_dim=256` and passed **`6/6` (`RC=0`, `90.69 s`)** in Run 3 after updating the check to verify `hdim=128` bit-exactness and explicitly assert/document the upstream `hdim=256` restriction.
- **Paired real-model numerical differences (`2048x1` & `4096x1`, 25 steps, identical weights/seed/batches):**
  - **Step-1 router decisions (30 MoE layers, both ranks):** **`0 / 122,880` flips at `2048x1`** and **`0 / 245,760` flips at `4096x1`** (`0.000000%` set/ordered/slot flip rate, `max_logit_abs_diff = 0.00e+00`) — confirming bit-exact forward routing on tested paths.
  - **Step-1 gradients & updates (all 627 local tensors):** `nonfinite = 0`, global grad L2 `2.26–5.57e-2` (`cos = 0.9990–0.9998`) and step-1 `upd_vs_w0` L2 `0.104–0.124` (`cos = 0.9923–0.9946`) vs stock `base_2 vs base_1` (`grad L2 = 3.23–5.79e-6`, `upd_vs_w0 L2 = 9.6e-5–2.08e-4`). A 10-launch single-layer-on causal ablation at `2048x1` showed `head_all_off` and `head_only_rope` match base to `3.3–3.6e-6` (`567/627` bit-exact), `head_only_flce` (`bf16` dW) and `head_only_flce_fp32` (`fp32` dW) match to 5 significant digits (`4.0625e-2`), and each non-bit-exact backward kernel introduces `1e-5..4e-3` single-layer BF16 rounding amplified along Gemma 4's step-1 backward Jacobian.
  - **25-step measured parameter, update, optimizer-moment, and loss differences (both ranks vs stock `base_2 vs base_1`):**
    - `2048x1`: stock `base_2` (`loss_mean Δ = 0.0172`, `param L2 = 4.13–4.21e-4`, `upd_vs_w0 L2 = 0.847–0.861`, `exp_avg L2 = 1.006–1.136`, `exp_avg_sq L2 = 0.433–1.499`) vs `head_1/head_2` (`loss_mean Δ = 0.0013–0.0051`, `param L2 = 3.86–4.05e-4`, `upd_vs_w0 L2 = 0.793–0.825`, `exp_avg L2 = 0.892–1.080`, `exp_avg_sq L2 = 0.315–0.791`) — all `head` deviations at or below `base_2`.
    - `4096x1`: stock `base_2` (`loss_mean Δ = 0.0164` [max step `0.0303`], `param L2 = 4.08–4.17e-4`, `upd_vs_w0 L2 = 0.846–0.858` [`cos 0.631–0.640`], `exp_avg L2 = 1.179–1.192` [`cos 0.340–0.360`], `exp_avg_sq L2 = 0.373–0.560` [`cos 0.913–0.931`]) vs `head_1/head_2` (`loss_mean Δ = 0.0028–0.0069` [max step `0.0238–0.0867`], `param L2 = 4.15–4.34e-4`, `upd_vs_w0 L2 = 0.864–0.889` [`cos 0.600–0.628`], `exp_avg L2 = 1.179–1.252` [`cos 0.272–0.328`], `exp_avg_sq L2 = 0.342–0.503` [`cos 0.865–0.952`]). Several 4K parameter (`+1.7%` to `+4.1%`), update (`+1.7%` to `+4.1%` L2), `exp_avg` (`+1.2%` to `+5.0%` L2 on `head_2`, lower cosine on both), `exp_avg_sq` (`+34.8%` on `head_1` Rank 1), and `head_2` max-step-loss deviations exceed the observed single-pair stock-vs-stock comparison while remaining comparable in magnitude.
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

Nothing beyond stock Halo 1.3.0 (`2edfc96f20515d17341b90bbee25ac3186076df2`) and its pre-installed container libraries (NVIDIA PyTorch `26.03`, PyTorch `2.11.0+cu130`, CUDA `13.0` [NCCL `2.31.2+cuda13.3`], Triton `3.6.0`, Transformers `5.24.1`, pre-installed Liger Kernel [package `__version__` not exposed, recorded as `"unknown"` in captured runtime metadata], FlashAttention-3 / FlashAttention-2).

## Limits

- **Long context without gradient checkpointing:** On 2× H200 (`139.81 GiB`/GPU), `seq 16k` and `seq 32k` OOM on both base and head (`gradient_checkpointing` is fixed off by the reference row). At `seq 8k, batch 1`, head fits cleanly (`0` OOMs across all official and cold audit runs) with `2.37 GiB` reserved headroom (`137.44 GiB` peak reserved).
- **Scoped numerical parity (not bit-exact training):** Exact forward equality is verified on tested paths (`0` step-1 router flips at `2k` and `4k`), not bit-exact end-to-end training. Alternate backward kernels introduce `1e-5..4e-3` single-layer BF16 rounding differences (step-1 grad L2 `2.26–5.57e-2`, `cos 0.9990–0.9998`); over 25 steps, `2048x1` deviations are at or below the observed stock `base_2 vs base_1` repeat, while at `4096x1` several parameter (`+1.7%..+4.1%`), update (`+1.7%..+4.1%` L2), `exp_avg` (`+1.2%..+5.0%` L2 on `head_2`), `exp_avg_sq` (`+34.8%` on `head_1` Rank 1), and max-step-loss (`0.0867` vs `0.0303`) deviations exceed the observed stock-vs-stock comparison while remaining comparable in magnitude.
- **Manual `FLASH_ATTENTION_DETERMINISTIC=1` at `head_dim=256` on Hopper:** Resolved in promoted `36faac91`: when `FLASH_ATTENTION_DETERMINISTIC=1` is set and `head_dim > 128`, `sdpa_flex_sliding` automatically falls back to exact SDPA backward instead of calling FA3 `_flash_attn_backward` (`head_dim=128` continues to pass bit-exact).
- **Hardware & parallelism scope:** `_ExactFlexFwdFlashBwd` targets Hopper SM90; Ampere and Blackwell cleanly fall back to compiled FlexAttention backward while keeping FLCE, RoPE, RMSNorm, and tiled 512-dim global attention eligible (no unmeasured Ampere/Blackwell speedup is claimed). Only 2× H200 EP2 (`gemma4-26b-a4b-sft-ep2`) was benchmarked; 8-GPU EP8 was not separately benchmarked.

## Dec 5 Hopper Edge-Case Verification & Unpromoted Candidate Disclosure

- **Hopper H200 edge-case audit (`HF Jobs Droptops/6b14652edccc34da9454882e`, `86 s`, exported at `competition/opt-gemma/artifacts/p2_hopper_edge_cases/gemma_hopper_edge_cases_595a789b.json`):** Confirmed across `seq ∈ {1022, 1023, 1024, 1025, 1026, 1536, 2048}` (unpadded, right-padded, left-padded) that `transformers`'s `sdpa_mask` always materializes a 4D bool mask for `seq >= 1024` (`G2` maskless `seq > sliding_window` is strictly synthetic-only), and verified that manual `FLASH_ATTENTION_DETERMINISTIC=1` at `head_dim=256` fails under `HALO_FLEX_SLIDING=1` and passes under `HALO_FLEX_SLIDING=0`.
- **Preserved unpromoted candidate (`3f6ae966`, exported at `competition/opt-gemma/artifacts/p2_hopper_edge_cases/unpromoted_candidate_3f6ae966_summary.json`):** An isolated candidate branch fixing manual `FLASH_ATTENTION_DETERMINISTIC=1` at `hdim=256` passed all 1× H200 CPU+GPU parity suites (`HF Jobs 6b14669edccc34da94548df2`, `364 s`) and achieved `1.1804×` geomean + `8k×1` fit (`7,540.4 tok/s/GPU`) on a full 2× H200 5-repeat `compare.py run` (`HF Jobs 6b146841dccc34da9454950a`, `6,160 s`), **but failed `seq 1k, batch 1: loss_mean`** (`1.12895` vs `1.13692`, `Δ = -0.00798` vs allowed `0.00733`). Candidate `3f6ae966` was never promoted; its root-cause analysis directly motivated promoted `36faac91`'s `< 2,048` token exact-SDPA backward gate, which passed Stage 1 r5, Stage 2 5-repeat `1024x1`, and Stage 3 full 12-point 5-repeat sweep (`verdict.pass: true`, `1.16958×`, `5/5` outside noise, `8k×1` unlocked). Historical `79331d06` (`1.17535×`) artifacts remain preserved verbatim in `competition/opt-gemma/artifacts/historical_79331d06/`.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02
- Independent review: ChatGPT (OpenAI GPT-6.2): independent technical and artifact review, reproducibility cross-checks, and final editorial polish; not original implementation or GPU experimentation.
