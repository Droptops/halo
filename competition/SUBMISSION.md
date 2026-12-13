# Inkling-2-Mini LoRA training on one H200

Team lead: @Droptops (Manny Villegas). Public branch [opt-inkling](https://github.com/Droptops/halo/tree/opt-inkling).

Track `opt-inkling` · Category `sft-step-time` · Model `thinkingmachines/Inkling-2-Mini` · Reference row `inkling2-mini-sft-lora-1gpu`.

## Method and result

Halo's Inkling 2 implementation fuses attention residuals, normalization and gated activations. The SFT loss processes softcapped logits in chunks over labeled tokens. Selective activation checkpointing accounts for how many times each layer runs in the looped decoder.

**1.3798× throughput** across the nine points that both versions could run (2,432.1 to 3,355.8 tokens/s/GPU). All nine gains exceeded the noise threshold. At 4,096 tokens, peak allocation fell from 136.6 to 86.9 GiB at batch 5 and rose from 66.7 to 119.5 GiB at batch 1. The optimized model also fit at 32,768 tokens, where the baseline ran out of memory.

The participant sweep used one H200 SXM, five interleaved repeats per side and seed 42 in Halo 1.3.0. It started on Hugging Face Jobs and resumed on NVIDIA Brev. Rates below are tokens/s/GPU. The reference checks passed on every shared point.

| Tokens × batch | Baseline | Optimized |
|---:|---:|---:|
| 1024 × 1 | 1,130.7 | 1,279.6 |
| 1024 × 16 | 2,695.6 | 3,778.1 |
| 2048 × 1 | 2,198.7 | 2,601.8 |
| 2048 × 8 | 2,859.0 | 4,102.7 |
| 4096 × 1 | 2,668.6 | 4,068.2 |
| 4096 × 5 | 2,892.7 | 4,207.1 |
| 8192 × 1 | 2,731.4 | 4,173.0 |
| 8192 × 2 | 2,816.6 | 4,026.9 |
| 16384 × 1 | 2,616.8 | 3,636.8 |
| 32768 × 1 | Out of memory | 3,018.4 |

## Reproduce

Run this point on one H200. The [manifest](submission.yaml) records the exact model revision and the UltraChat-200k `train_sft` data revision.

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x5
```

[Full benchmark report](opt-inkling/artifacts/inkling2-mini-sft-lora-1gpu-report.txt) · [Measurement JSON](opt-inkling/artifacts/inkling2-mini-sft-lora-1gpu-result.json) · [Public writeup](https://huggingface.co/spaces/Droptops/halo-opt-inkling-writeup) · [Detailed engineering notes](https://github.com/Droptops/halo/blob/6d59d01ee6a5f17e5704fa6f4d8184070e40a4a2/competition/SUBMISSION.md)

Best-use tracks: none. Prior work listed in `builds_on`: [Halo 1.3.0](https://github.com/whitecircle/halo/tree/71fadc48426797d70e9f69a90944587dd86d839a), [Triton 3.6.0](https://pypi.org/project/triton/3.6.0/), [PyTorch 2.11.0](https://github.com/pytorch/pytorch/releases/tag/v2.11.0), [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9), [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a). The original engineering notes credit Antigravity and ChatGPT assistance.

## Acknowledgment

The [agent archive](opt-inkling/trajectories.tar.gz) contains 55 redacted Antigravity tool calls for this entry. The original session spans multiple projects, so the export is partial. Codex reviewed the submission documents.

- Rules read and accepted by: @Droptops, 2026-12-01
