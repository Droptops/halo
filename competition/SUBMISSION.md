# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): pending (1× H200 SFT sweep and/or official `gemma4-26b-a4b-*` row)
- Best-use tracks: none
- Team lead: `@Droptops`
- Branch of the public fork that holds the final code: `opt-gemma`

## What changed and why

Work in progress: targeting high-leverage, modular Halo 1.3.0 SFT optimizations for `google/gemma-4-26B-A4B-it` (262,144 vocabulary, 30 MoE layers, `sdpa_flex_sliding` + global `head_dim=512`), starting with enabling softcapped Liger Fused Linear Cross-Entropy (`FLCE`) on `Gemma4ForConditionalGeneration` text SFT (currently forced off by Halo's multimodal wrapper gate, which materializes a multi-gigabyte `[B*S, 262144]` fp32 logits plane every step) plus profiled MoE/attention speedups.

## Result

Work in progress (no scored runs yet; all result fields in `competition/submission.yaml` remain unset until committed base-vs-head benchmark outputs back them).

## How to reproduce

```bash
# Pending final verified command
```

Target hardware: 1× H200 (141 GB VRAM).

## What it builds on

Nothing (pending final list).

## Limits

Work in progress.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02
