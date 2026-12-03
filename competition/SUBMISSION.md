# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a
- Best-use tracks: none yet (updated if partner platforms are used and disclosed in the writeup)
- Team lead: `@Droptops`
- Branch of the public fork that holds the final code: `ft-nemotron`

## What changed and why

We post-train `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with Halo (Attention + Mamba-2 LoRA SFT followed by calibration-rewarded Offline GRPO, merged back into standalone bf16 weights) to act as a non-generative System-1 branch pruner (`KEEP`, `KILL`, or `UNSURE` with calibrated probability) inside the three-layer **Prune, Route, Explore** architecture. Because Nemotron-3.5-Lightning activates only 3B parameters and uses 23 Mamba-2 linear-time layers, it evaluates long search and agentic ledger states cheaply in a single constrained decision step without generating prose. We test the trained pruner against the base model and self-judging baselines under a pre-registered exact-oracle shadow protocol (measuring false-kill rate `f`, ECE, and generated tokens per solved task), a same-weights `google/diffusiongemma-26B-A4B-it` autoregressive-vs-diffusion ablation, and an agentic authority-routing benchmark.

## Result

Work in progress (no scored runs yet; all result fields in `competition/submission.yaml` remain unset until committed evaluation ledgers back them).

## How to reproduce

```bash
# Pending final eval_command once training and evaluation are complete
```

Target hardware: 1x H200 (141 GB VRAM).

## What it builds on

Pending final list (see `competition/prune-route-explore/DESIGN_BRIEF.md` for planned references and author prior work).

## Limits

Work in progress. Full threats to validity and disclosed handicaps will be populated from the pre-registered evaluation runs.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02
