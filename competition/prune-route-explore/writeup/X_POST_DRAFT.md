# X Post Draft (`finetune.post`) — White Circle Halo Competition (`ft-nemotron`)

## Option 1: Single Post (Recommended)

```text
What happens when you stop asking an expensive reasoning model to judge its own search branches?

For the @whitecircle Halo Competition (`ft-nemotron`), I post-trained @NVIDIAAI Nemotron-3.5-Lightning-30B-A3B with Halo 1.3.0 (Stage-1 SFT + Stage-2 Calibration-Rewarded Offline GRPO over Attention + Mamba-2 LoRA, merged to standalone bf16) into a zero-prose, single-token System-1 branch pruner (14.16 ms/branch amortized at bs=16; 82.27 ms mean at bs=1 on 1x H200).

Audited across 65,960 DICE-verified ledger records (18 historical + 7 independent v2 GPU ledgers):
• Held-out exact-oracle score (220 puzzle clusters): 0.4245 [0.4158, 0.4307] -> 0.8806 [0.8557, 0.8913] (+107.5%), ECE 0.1424 -> 0.0202 (-85.8%)
• Capability checks: GSM8K gen 92% -> 94% (0% collapse), 100% open-ended thinking/non-thinking chat, ARC-Challenge 92.67% -> 90.67% (-2 pts)
• Zero-shot OOD GSM8K math branches: +23.5 pts balanced acc (0.50 -> 0.735, AUROC 0.842), while frozen-T ECE worsened (0.118 -> 0.198, f=14.9%)
• Complete 100-puzzle same-weights DiffusionGemma-26B AR vs Diffusion 2x2:
  - AR + GRPO: 20% -> 34% solve (McNemar Holm p=0.017), -55.4% tok/solve, -25.2% wall-clock
  - Diffusion + GRPO: 27% -> 39% solve (McNemar Holm p=0.035), -15.6% median tokens (95% CI [+3.4%, +30.8%], H4 PASS), 8.06 s/puzzle (8.7x faster than unpruned AR); +5 pts vs live Stage-1 SFT (34% -> 39%, p=0.0625 n.s.) with -37.9% fewer false kills
• Fresh pre-registered disjoint held-out v2 (n=1,122 + 20-puz live): 0.4376 -> 0.8410 offline (adverse larger-int Game24 f=12.55%) & -40.3% live median tokens / -50.2% tok/solve
• 10-puzzle warmup Bayes prior shift cuts live shadow ECE 0.2878 -> 0.0325 (AR) and 0.3149 -> 0.0555 (Diffusion)
• Tier-2B/2C authority stress: Layer-2 Route cuts catastrophic failures 29%/33% -> 0% (and model-sorted route-only without hard killing reaches 100% safe completion)

Interactive writeup (with live puzzle traces & every PASS/KILLED verdict):
https://huggingface.co/spaces/Droptops/prune-route-explore-nemotron
```

## Option 2: 3-Post Thread

### Post 1/3
```text
Tree-search LLM agents burn >93% of their search branches on dead ends — and asking the explorer to self-judge is catastrophically slow (200 s/puzzle, ECE 0.936, 0/498 kills).

For the @whitecircle Halo Competition (`ft-nemotron`), I post-trained @NVIDIAAI Nemotron-3.5-Lightning-30B-A3B with Halo 1.3.0 (Stage-1 SFT + Stage-2 Calibration-Rewarded Offline GRPO) into a single-token System-1 branch pruner (14.16 ms/branch amortized at bs=16; 82.27 ms mean at bs=1) — preserving GSM8K gen (92% -> 94%) & 100% thinking on/off chat (ARC-Challenge -2 pts). 🧵👇
```

### Post 2/3
```text
Across all 100 held-out Tree of Thoughts Game of 24 puzzles on same-weights DiffusionGemma-26B (AR vs Diffusion x Unpruned vs Pruned):
• AR Unpruned (E): 20% solve, 70.1s/puzzle, 6,374 tok/solve
• AR + GRPO (F): 34% solve (+14 pts), 52.4s, 2,843 tok/solve (-55%)
• Diffusion Unpruned (G): 27% solve, 10.1s, 3,056 tok/solve
• Diffusion + Stage-1 SFT: 34% solve, 29 live false kills
• Diffusion + Stage-2 Offline GRPO (H): 39% solve (+12 vs G, McNemar Holm p=0.035; +5 vs SFT, p=0.0625 n.s.), 8.06s/puzzle (8.7x faster than E), -15.6% median tokens (CI [+3.4%, +30.8%]), only 18 live false kills (-38% vs SFT).
```

### Post 3/3
```text
Three extra findings that surprised me:
1. Live search has 93.7% dead branches vs 50% in training. A 1-parameter 10-puzzle warmup Bayes prior-odds shift drops live ECE across 90 held-out puzzles from 0.2878 -> 0.0325 (AR) and 0.3149 -> 0.0555 (Diffusion).
2. Zero-shot OOD transfer to paired GSM8K steps lifts balanced acc +23.5 pts (AUROC 0.842), though frozen-T calibration worsens (ECE 0.118 -> 0.198, f=14.9%) without OOD recalibration.
3. On Tier-2B/2C authority stress, Layer-2 Route cuts catastrophic failures 29%/33% -> 0% — and switching from hard killing to model-sorted Route-only lifts safe completion to 100%.

All 65,960 DICE-verified ledger records (25 ledgers), standalone merged bf16 HF weights, dataset, and interactive writeup:
https://huggingface.co/spaces/Droptops/prune-route-explore-nemotron
```
