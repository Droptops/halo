# Muse Glimmer 30B LoRA training on one H200

Team lead: @Droptops (Manny Villegas). Public branch [opt-meta](https://github.com/Droptops/halo/tree/opt-meta).

Track `opt-meta` · Category `sft-step-time` · Model `meta-models/Muse-Glimmer-30B` · Reference row `muse-glimmer-30b-sft-lora-1gpu`.

## Method and result

Halo's Muse Glimmer implementation fuses normalization, rotary embedding and attention gating, and accumulates LoRA updates in cuBLAS. Its SFT loss computes softcapped cross-entropy in chunks over labeled tokens, reducing the peak memory used by logits.

**1.2126× throughput** across the nine points that both versions could run (2,344.9 to 2,843.3 tokens/s/GPU). Eight exceeded the noise threshold. At 1,024 tokens and batch 1, the raw rate fell from 1,696.1 to 1,669.9 and the kit scored the change as 1.0×. Peak allocation fell from 125.3 to 78.9 GiB at 4,096 tokens and batch 5. The optimized model also fit at 32,768 tokens, where the baseline ran out of memory.

The participant sweep used one H200 SXM, five interleaved repeats per side and seed 42 in Halo 1.3.0. It started on Hugging Face Jobs and resumed on NVIDIA Brev. Rates below are tokens/s/GPU. The reference checks passed on every shared point.

| Tokens × batch | Baseline | Optimized |
|---:|---:|---:|
| 1024 × 1 | 1,696.1 | 1,669.9 |
| 1024 × 16 | 2,573.0 | 3,247.6 |
| 2048 × 1 | 2,181.8 | 2,669.8 |
| 2048 × 8 | 2,549.4 | 3,209.9 |
| 4096 × 1 | 2,391.0 | 2,894.8 |
| 4096 × 5 | 2,526.8 | 3,179.2 |
| 8192 × 1 | 2,441.4 | 3,012.3 |
| 8192 × 2 | 2,468.6 | 3,086.7 |
| 16384 × 1 | 2,425.1 | 3,006.9 |
| 32768 × 1 | Out of memory | 2,948.2 |

## Reproduce

Run this point on one H200. The [manifest](submission.yaml) records the exact model revision and the UltraChat-200k `train_sft` data revision.

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x5
```

[Full benchmark report](opt-meta/artifacts/muse-glimmer-30b-sft-lora-1gpu-report.txt) · [Measurement JSON](opt-meta/artifacts/muse-glimmer-30b-sft-lora-1gpu-result.json) · [Public writeup](https://huggingface.co/spaces/Droptops/halo-opt-meta-writeup) · [Detailed engineering notes](https://github.com/Droptops/halo/blob/fa6b0fe315a59d63c556974590b952a6ca6b0729/competition/SUBMISSION.md)

Best-use tracks: none. Prior work listed in `builds_on`: [Halo 1.3.0](https://github.com/whitecircle/halo/tree/71fadc48426797d70e9f69a90944587dd86d839a), [Triton 3.6.0](https://pypi.org/project/triton/3.6.0/), [PyTorch 2.11.0](https://github.com/pytorch/pytorch/releases/tag/v2.11.0), [PEFT 0.22.0](https://pypi.org/project/peft/0.22.0/), [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7), [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a). The original engineering notes credit Antigravity and ChatGPT assistance.

## Acknowledgment

The [agent archive](opt-meta/trajectories.tar.gz) contains 94 redacted Antigravity tool calls for this entry. The original session spans multiple projects, so the export is partial. Codex reviewed the submission documents.

- Rules read and accepted by: @Droptops, 2026-12-01
