# X Post Draft (`finetune.post`) — White Circle Halo Competition (`ft-nemotron`)

## Option 1: Single Post (Recommended)

```text
What happens when you stop asking an expensive reasoning model to judge its own search branches?

For the @whitecircle Halo Competition (`ft-nemotron`), I post-trained @NVIDIAAI Nemotron-3.5-Lightning-30B-A3B with Halo 1.3.0 (Stage-1 SFT + Stage-2 Calibration-Rewarded Offline GRPO over Attention + Mamba-2 LoRA, merged to standalone bf16) into a zero-prose, single-token System-1 branch pruner (14.16 ms/branch on 1x H200).

Audited across 49,510 DICE-verified ledger records (16 ledgers):
• Held-out exact-oracle score: 0.4245 -> 0.8806 (+107.5%), ECE 0.1424 -> 0.0202 (-85.8%)
• Zero general-capability regression: GSM8K 92% -> 94% (0% collapse), 100% open-ended thinking/non-thinking chat
• Zero-shot OOD GSM8K math branches: 91% pairwise acc, +23.5 pts balanced acc (0 GSM8K training)
• Complete 100-puzzle same-weights DiffusionGemma-26B AR vs Diffusion 2x2:
  - AR + GRPO: 20% -> 34% solve (+14 pts), -55.4% tok/solve, -25.2% wall-clock
  - Diffusion + GRPO: 27% -> 39% solve (+12 pts), -15.6% median tokens (95% CI [+3.4%, +30.8%], H4 PASS), 8.06 s/puzzle (8.7x faster than unpruned AR) — beating live Stage-1 SFT by +5 pts solve with -37.9% fewer false kills
• 10-puzzle warmup Bayes prior shift cuts live shadow ECE 0.2878 -> 0.0325 (AR) and 0.3149 -> 0.0555 (Diffusion)
• Tier-2B authority-separation stress: Layer-2 Route cuts catastrophic failures 29% -> 0% (100% authorized solve)

Interactive writeup (with live puzzle traces & every PASS/KILLED verdict):
https://huggingface.co/spaces/Droptops/prune-route-explore-nemotron
```

## Option 2: 3-Post Thread

### Post 1/3
```text
Tree-search LLM agents burn >93% of their search branches on dead ends — and asking the explorer to self-judge is catastrophically slow (200 s/puzzle, ECE 0.936, 0/498 kills).

For the @whitecircle Halo Competition (`ft-nemotron`), I post-trained @NVIDIAAI Nemotron-3.5-Lightning-30B-A3B with Halo 1.3.0 (Stage-1 SFT + Stage-2 Calibration-Rewarded Offline GRPO) into a 14.16 ms/branch single-token System-1 branch pruner — with zero general-capability regression (GSM8K 92% -> 94%, 100% thinking on/off chat). 🧵👇
```

### Post 2/3
```text
Across all 100 held-out Tree of Thoughts Game of 24 puzzles on same-weights DiffusionGemma-26B (AR vs Diffusion x Unpruned vs Pruned):
• AR Unpruned (E): 20% solve, 70.1s/puzzle, 6,374 tok/solve
• AR + GRPO (F): 34% solve (+14 pts), 52.4s, 2,843 tok/solve (-55%)
• Diffusion Unpruned (G): 27% solve, 10.1s, 3,056 tok/solve
• Diffusion + Stage-1 SFT: 34% solve, 29 live false kills
• Diffusion + Stage-2 Offline GRPO (H): 39% solve (+12 pts vs G, +5 vs SFT), 8.06s/puzzle (8.7x faster than E, faster than single-shot Direct AR!), -15.6% median tokens (CI [+3.4%, +30.8%]), only 18 live false kills (-38% vs SFT).
```

### Post 3/3
```text
Three extra findings that surprised me:
1. Live search has 93.7% dead branches vs 50% in training. A 1-parameter 10-puzzle warmup Bayes prior-odds shift drops live ECE across 90 held-out puzzles from 0.2878 -> 0.0325 (AR) and 0.3149 -> 0.0555 (Diffusion).
2. Zero-shot OOD transfer to paired GSM8K steps hits 91% pairwise accuracy and +23.5 pts balanced accuracy in 17.1 ms with zero GSM8K training.
3. On Tier-2B authority stress, Layer-2 Route cuts catastrophic failures 29% -> 0% while keeping 100% authorized solves.

All 49,510 DICE-verified ledger records, standalone merged bf16 HF weights, dataset, and interactive writeup:
https://huggingface.co/spaces/Droptops/prune-route-explore-nemotron
```
