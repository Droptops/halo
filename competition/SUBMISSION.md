# Submission

## Track

- Track: `opt-gemma` · Category: `sft-step-time` · Reference row: `gemma4-26b-a4b-sft-ep2` · Best-use tracks: none
- Model: `google/gemma-4-26B-A4B-it` (`rev: 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`)
- Team lead: `@Droptops` · Public branch: `opt-gemma`
- Writeup: https://huggingface.co/spaces/Droptops/halo-opt-gemma-writeup · Post: https://x.com/mannyv_sol/status/2128842740041712025

## What changed and why

`google/gemma-4-26B-A4B-it` pairs thin BF16 MoE router margins with a softcapped head (`final_logit_softcapping=30.0`), 25 sliding-window attention layers, and 5 wide 512-dim global layers. We added a modular, zero-config-key 5-layer exact-forward + fast-backward stack across `halo/model_loading/liger/`, `halo/optimizers/adamw_bf16.py`, `halo/kernels/{fused_rope,fused_rms_norm,tiled_causal_attention}.py`, and `halo/models/attention/sdpa_flex_sliding.py`: (1) softcapped Liger FLCE with adaptive 512/256 MiB chunking, bf16 `grad_weight` accumulation, low-VRAM defragmentation, and bit-exact multimodal fallback; (2) Hopper SM90 multi-tensor `AdamWBF16` (`627` to `3` launches); (3) inline-PTX bit-exact Triton single-tensor RoPE; (4) exact `F.rms_norm` forward with gated persistent Triton backward (`>= 8,192` rows, `>= 8M` elements); and (5) exact attention forwards paired with `>= 2,048`-token FA3 sliding backward on Hopper and O(S)-memory tiled backward on 512-dim global layers.

## Result

Official `compare.py run` on 2× H200 SXM (`halo:hopper-1.3.0`, `HuggingFaceH4/ultrachat_200k` `train_sft`, 25 steps, seed `42`, 5 interleaved repeats, base `2edfc96f2051` vs `36faac915ac0`): **`5,775.3 -> 6,754.6 tokens/s/GPU` (`1.1696×` / `+16.96%` geomean)** across 5 jointly fitting points (5/5 outside noise, all 7/7 checks passing, `627/627` updates matching base), plus **`seq 8k, batch 1` unlocked** (`7,325.1 tokens/s/GPU`, `134.9 GiB`) where base OOMs 5/5 times.

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Peak GiB (base/head) |
|---|---:|---:|---:|
| `1k × 1` | 2,934.9 | 3,059.4 | 101.9 / 100.6 |
| `1k × 5` (max) | 7,415.8 | 10,220.9 | 126.0 / 116.7 |
| `2k × 1` | 5,228.4 | 5,854.2 | 101.9 / 100.5 |
| `2k × 2` (max) | 7,628.6 | 8,888.3 | 118.1 / 107.4 |
| `4k × 1` (max) | 7,401.1 | 8,641.6 | 122.0 / 107.5 |
| `8k × 1` (max) | OOM | 7,325.1 | - / 134.9 |
| `16k × 1`, `32k × 1` | OOM | OOM | - / - |

Full differential gradient/router audit, Stage 1–3 stabilization (`36faac91`), preserved `79331d06` (`1.17535×`), and unpromoted `3f6ae966` logs are in the [writeup](https://huggingface.co/spaces/Droptops/halo-opt-gemma-writeup), [manifest](submission.yaml), and [remediation audit](opt-gemma/artifacts/remediation_audit_report.md).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

Requires 2× H200 SXM in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (zero tokens); ~4 minutes cold.

## What it builds on

[Halo 1.3.0](https://github.com/whitecircle/halo/tree/2edfc96f20515d17341b90bbee25ac3186076df2), [Liger Kernel 0.8.4](https://pypi.org/project/liger-kernel/0.8.4/), [FlashAttention-3 (Hopper)](https://github.com/Dao-AILab/flash-attention/tree/c46b8144f2d5039d3d3de05da1b668325130bb35/hopper), [FlashAttention-2 v2.8.3.post1](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3.post1), [Triton 3.6.0](https://pypi.org/project/triton/3.6.0/), [PyTorch 2.11.0](https://github.com/pytorch/pytorch/releases/tag/v2.11.0), [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52), [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a).

## Limits

Without gradient checkpointing on 2× H200 (`139.81 GiB`/GPU), `16k` and `32k` OOM on both sides and `8k × 1` sits near the ceiling (`134.9 GiB`). Forward parity is scoped to tested paths; alternate backward kernels introduce `1e-5` to `4e-3` per-layer BF16 rounding. Under manual `FLASH_ATTENTION_DETERMINISTIC=1` at `head_dim=256`, `36faac91` falls back to exact SDPA backward; `_ExactFlexFwdFlashBwd` targets Hopper SM90 with clean Ampere/Blackwell fallback. Only 2× H200 EP2 was benchmarked.

## Acknowledgment

Antigravity implemented the optimization. ChatGPT reviewed the technical work and Codex checked the public writeup against the benchmark report.

- Rules read and accepted by: @Droptops, 2026-12-02
