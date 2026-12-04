# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it` (`rev: 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`)
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `gemma4-26b-a4b-sft-ep2`
- Best-use tracks: none
- Team lead: `@Droptops`
- Branch of the public fork that holds the final code: `opt-gemma`
- Writeup: https://huggingface.co/spaces/Droptops/halo-opt-gemma-writeup
- Post: https://x.com/mannyv_sol/status/2128842740041712025

## What changed and why

`google/gemma-4-26B-A4B-it` combines a 262,144-token softcapped vocabulary (`final_logit_softcapping=30.0`), 30 MoE layers with 128 routed experts (top-8) whose BF16 router logits sit near `0.02–0.06`, 25 sliding-window attention layers (`head_dim=256`, window 1,024), and 5 wide global attention layers (`head_dim=512`, `attention_k_eq_v=True`). Because thin router margins amplify even a 1-ULP forward deviation into routing flips across layers, we designed a clean, modular **Exact-Forward 5-Layer SFT Optimization Stack** with zero new dependencies, zero new YAML config keys, and zero edits under `scripts/benchmarks/reference/` or `.github/sensitive-paths`:

1. **Softcapped Liger Fused Linear Cross-Entropy (`FLCE`)** (`halo/model_loading/liger/{cross_entropy,family_specs,fused_modules,dispatch}.py`): Registers `gemma4`/`gemma4_text` directly with `flce_default=True`, eliminating the `[B*S, 262144]` fp32 logits + grad plane while forwarding `final_logit_softcapping=30.0` into Liger's kernel. Uses adaptive logits chunk sizing (`512 MiB` up to 5,120 tokens; `256 MiB` past 5,120 tokens), bf16 `grad_weight` accumulation on large-vocab heads (saving `1.375 GiB` vs fp32), a low-VRAM pre-FLCE caching-allocator defrag guard, and bit-exact fallback to stock `Gemma4ForConditionalGeneration.forward` whenever multimodal inputs (`pixel_values`, etc.) are present.
2. **SM90 Hopper Multi-Tensor Fused `AdamWBF16`** (`halo/optimizers/adamw_bf16.py`): Enables `(9, 0)` Hopper in `_MULTI_TENSOR_LAUNCH_CAPABILITIES` after verifying identical PTX/TTGIR store dataflow and float ops across all 9 specializations, cutting 627 separate launches and 1,254 `pin_memory` H2D copies down to 3 grouped launches (`49.0 ms` CUDA, 99.8% HBM peak).
3. **Bit-Exact Inline-PTX Single-Tensor Triton RoPE** (`halo/kernels/fused_rope.py`): Replaces Gemma 4's 60 unfused per-layer single-tensor rotary op chains with a single-pass Triton kernel using explicit inline PTX rounding barriers (`cvt.rn.bf16.f32` / `cvt.rn.f16.f32`) so both forward and backward match eager PyTorch bit-for-bit (`torch.equal == True`).
4. **Gated Exact-Forward + 1-Pass Persistent Triton `Gemma4RMSNorm` Backward** (`halo/kernels/fused_rms_norm.py`): Keeps bit-exact `F.rms_norm` forward and fuses `dX` + partial `dW` into one HBM read pass, gated strictly to large planes (`n_rows >= 8,192` and `numel >= 8M`) so small hidden norms incur zero Python/Triton launch overhead while `q_norm`/`k_norm` (`>= 2k`) and long-context hidden norms (`>= 8k`) accelerate cleanly.
5. **Exact-Forward + FA3 / O(S)-Tiled Backward Attention** (`halo/models/attention/sdpa_flex_sliding.py`, `halo/kernels/tiled_causal_attention.py`): Pairs bit-exact mem-efficient SDPA / compiled FlexAttention (`return_lse=True`) forwards with FlashAttention-3 backward on Hopper for pure sliding causal layers, and pairs bit-exact matmul / SDPA forwards on 512-dim global layers with an O(S)-memory GQA-aware tiled backward (freeing `7.5 GiB` of `[B, H, S, S]` score planes at 4k and deduplicating `K == V` repeats past the 2 GiB budget).

## Result

Official 12-point `compare.py run gemma4-26b-a4b-sft-ep2 --base 2edfc96f20515d17341b90bbee25ac3186076df2 --repeats 5` on **2× NVIDIA H200 SXM** inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`verdict.pass: true`, `points_complete: true`, `kit_modified: false`, `head.modified: false`, `627/627` parameter updates matching base on every point):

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

- **Headline throughput:** `5,800.9 -> 6,818.1 tok/s/GPU` (**`1.1753×` / `+17.53%` geomean**, 5/5 points outside noise, peak `+38.0%` at `1024x5`).
- **Peak memory reduction:** `-9.3 GiB` at `1024x5`, `-10.7 GiB` at `2048x2`, **`-14.4 GiB`** at `4096x1`.
- **New context length unlocked:** `points_fit_on_head_only: ["seq 8k, batch 1"]` — head fits 5/5 repeats at **`7,526.1 tok/s/GPU`** (`134.9 GiB` allocated) where base Halo 1.3.0 OOMs 5/5 times.
- **Raw artifacts:** `competition/opt-gemma/artifacts/gemma4-26b-a4b-sft-ep2-result.json` and `competition/opt-gemma/artifacts/gemma4-26b-a4b-sft-ep2-report.txt`.

## How to reproduce

Inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 2× NVIDIA H200 SXM (no tokens required):

```bash
# Single-point verification (run.command: ~4 min cold including download/data build; 60.8 s warm)
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1

# Full official 12-point base-vs-head comparison (5 interleaved repeats per side)
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 \
  --base 2edfc96f20515d17341b90bbee25ac3186076df2 \
  --repeats 5
```

## What it builds on

Nothing beyond stock Halo 1.3.0 (`2edfc96f20515d17341b90bbee25ac3186076df2`) and its pre-installed container libraries (PyTorch, Triton, Liger Kernel 0.8.4, FlashAttention-3 / FlashAttention-2).

## Limits

- Without gradient checkpointing on 2× H200 (140 GiB/GPU), `seq 16k` and `seq 32k` still OOM on both base and head (fixed by the reference row config).
- `_ExactFlexFwdFlashBwd` uses FlashAttention-3 backward on Hopper SM90; Ampere/Blackwell fall back cleanly to Halo's native compiled FlexAttention backward while retaining FLCE, RoPE, RMSNorm, and tiled 512-dim global backward gains.
- Benchmarked on 2× H200 EP2 (`gemma4-26b-a4b-sft-ep2`); 8-GPU EP8 was not separately benchmarked in this run.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02
