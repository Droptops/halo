# Ready-to-Post X Copy (`finetune.post` for `ft-nemotron`)

> **Note:** Wait until we flip the HF Space, Model, and Dataset public in Step 4 before posting on X so readers clicking the writeup link don't hit a 404! Then drop the `https://x.com/<handle>/status/<id>` URL back here to lock `finetune.post` into `competition/submission.yaml`.

---

## Option A — Punchy Single Post (Recommended for `finetune.post`)

```text
What happens when you stop asking an expensive reasoning model to judge its own search branches?

For the @whitecircle Halo Competition (`ft-nemotron`), I post-trained @NVIDIAAI Nemotron-3.5-Lightning-30B-A3B with Halo 1.3.0 (Stage-1 SFT + Stage-2 Calibration-Rewarded Offline GRPO over Attention + Mamba-2 LoRA, merged to standalone bf16) into a zero-prose, single-token System-1 branch pruner (14.16 ms/branch on 1x H200).

Audited results across 32,037 DICE-verified ledger records (3 seeds):
• Headline score: 0.4245 -> 0.8806 (+107.5%)
• Calibrated ECE: 0.1424 -> 0.0202 (-85.8%)
• False-kill rate: 60.87% -> 6.85% (0.66–0.88% in live search)

On a live 50-puzzle same-weights DiffusionGemma-26B AR vs Diffusion 2x2:
• AR + Pruner: 24% -> 42% solve (+18 pts), -58.1% tokens/solve, -29.1% wall-clock
• Diffusion + Pruner: 30% -> 42% solve (+12 pts), -40.1% tokens/solve, 8.86s/puzzle (8.1x faster than unpruned AR — faster than single-shot direct AR at ~2x solve rate)

Interactive writeup (including every pre-registered PASS and KILLED verdict):
https://huggingface.co/spaces/Droptops/prune-route-explore-nemotron
```

---

## Option B — 3-Post Thread (If You Want More Technical Depth)

### Post 1/3 (Use this URL as `finetune.post`)
```text
Stop asking generative models to judge their own search branches.

For the @whitecircle Halo Competition (`ft-nemotron`), I post-trained @NVIDIAAI Nemotron-3.5-Lightning-30B-A3B with Halo 1.3.0 SFT + Calibration-Rewarded Offline GRPO (merged to standalone bf16) into a zero-prose, 14.16 ms System-1 branch pruner (`A`=KEEP, `B`=KILL, `C`=UNSURE).

Full interactive writeup, audited ledgers & weights:
https://huggingface.co/spaces/Droptops/prune-route-explore-nemotron

1/3
```

### Post 2/3
```text
Why Nemotron-3.5-Lightning? 3B active params + 23 linear-time Mamba-2 layers prefill long search states cheaply, and single-token logit extraction costs zero prose generation.

On our SHA-256 pre-registered exact-oracle benchmark (2,378 held-out branches, 3 seeds, 1x H200):
• Calibration-Weighted Score: 0.4245 -> 0.8806 (+107.5%)
• Calibrated ECE: 0.1424 -> 0.0202 (-85.8%; Offline GRPO cut Game of 24 ECE -23.9% over SFT)
• False-kill rate: 60.87% -> 6.85%
• Tier-2 `prune_route` solve rate: 0% (miscalibrated base) -> 100% (0% catastrophic failures)

2/3
```

### Post 3/3
```text
Does generating faster (diffusion) compose with generating less (pruning)?

We ran a live 50-puzzle 2x2 on the exact same google/diffusiongemma-26B-A4B-it weights:
• AR Unpruned (E): 24% solve, 72.0s/puzzle
• AR + Pruner (F): 42% solve, 51.0s (-58.1% tok/solve; 1.22% pruner overhead)
• Diffusion Unpruned (G): 30% solve, 11.1s
• Diffusion + Pruner (H): 42% solve, 8.86s (8.1x faster than E, -68.9% tok/solve)

Every PASS and KILLED pre-registered criterion (including live prior-shift ECE & block-quantized median CI) is reported verbatim in the writeup + 32,037 DICE-audited ledger records.

3/3
```
