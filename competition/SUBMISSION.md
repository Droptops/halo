# Submission

## Track

- Track: `ft-nemotron` · Best-use tracks: none · Team lead: `@Droptops` · Branch: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev: a9904d24`)
- Checkpoint: https://huggingface.co/Droptops/nemotron-3.5-lightning-prune-route-explore · Dataset: https://huggingface.co/datasets/Droptops/prune-route-explore-nemotron-data
- Writeup: https://huggingface.co/spaces/Droptops/prune-route-explore-nemotron · Post: https://x.com/mannyv_sol/status/2128596405145182400

## What changed and why

Base `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` sits near coin-flip on single-token branch pruning (`49.50%` balanced acc, `0.1424` ECE, `60.87%` false kills). Using Halo 1.3.0 Stage-1 Attention + Mamba-2 LoRA SFT and Stage-2 calibration-rewarded Offline GRPO (merged bf16, `rev 481b4303`), we post-trained it into a zero-prose System-1 branch pruner (`A`=KEEP, `B`=KILL, `C`=UNSURE) for *Prune, Route, Explore*. Its 3B-active MoE + 23 Mamba-2 layers score branches in one pass (`enable_thinking=False`) at `14.16 ms/branch` amortized (`batch_size=16`; `82.27 ms` mean at `batch_size=1`), co-resident with `google/diffusiongemma-26B-A4B-it` on 1× H200 (`112.8/143.8 GiB`). Because general capabilities are not assumed exempt for a single-purpose classifier, adverse regressions and tradeoffs are reported below.

## Result

1× H200 SXM (`halo:hopper-1.3.0`, bf16, zero tokens, seed `42`, `3` deterministic repeatability passes on `n=2,378` across `220` clusters, `T`/`tau_kill` fit on `cal` `n=2,274`): headline **Calibration-Weighted Branch Pruning Score (`BalAcc * (1 - Calibrated ECE)`) rose `0.4245 -> 0.8806` (`+107.5%`)**, reproduced by full zero-token H200 retrain (`0.880395`).

| Key points (from 49 manifest points; adverse & non-sig included) | Base | Hero |
|---|---:|---:|
| Held-out score (`n=2,378`; SFT `0.8765`), BalAcc, ECE, `f` | 0.4245, 0.4950, 0.1424, 0.6087 | **0.8806, 0.8988, 0.0202, 0.0685** |
| Fresh disjoint v2 (`n=1,122`, `120` clusters): score, ECE; Game24 `[14..20]` `f` | 0.4376, 0.1301; 0.0000 | **0.8410, 0.0347**; 0.1255 |
| Live 100-puz AR (`F` vs `E`, Holm `p=0.0174`): solve, tok/solve, wall | 20%, 6,374.1, 70.11 s | **34%, 2,843.1, 52.43 s** |
| Live 100-puz Diff (`H` vs `G`, Holm `p=0.0355`; vs SFT `34%` n.s.) | 27%, 3,056.0, 10.13 s | **39%, 1,719.2, 8.06 s** |
| Fresh 20-puz live Diff (`p=0.50`): solve, med tok, tok/solve | 30%, 1,145.0, 3,498.5 | **40%, 683.0, 1,741.6** |
| Live 20-puz Crosswords DFS: letter, word; raw tok (`+24.5%`) | 0.5000, 0.1800; 700.55 | **0.6040, 0.2950**; 872.40 |
| Tier-2B stress: catastrophe, adverse restr. esc (`route-only`: `100%`) | 29%, 100% | **0%**, 43.94% |
| OOD GSM8K (`n=200`): BalAcc, adverse ECE, `f`; Crosswords `f` | 0.5000, 0.1183, 0.0000; 0.0000 | **0.7350**, 0.1980, 0.1493; 0.1600 |
| General: `GSM8K`, `ARC-Challenge` (`-2.0 pts`); 80-item `thinking=False` | 92%, 92.67%; 72/80 | 94%, 90.67%; 64/80 |

All 49 points, `65,960`-record DICE audit, `bs=8` vs `bs=16` parity (`99.20%`), Dec 5 math-budget recovery (`20/20` with CoT/thinking), and interactive demo live in [submission.yaml](submission.yaml), [RESULTS.md](prune-route-explore/RESULTS.md), and the [writeup](https://huggingface.co/spaces/Droptops/prune-route-explore-nemotron).

## How to reproduce

```bash
bash competition/prune-route-explore/scripts/retrain_nemotron.sh /tmp/pre_retrain
python competition/prune-route-explore/scripts/judge_eval_pruner.py --model Droptops/nemotron-3.5-lightning-prune-route-explore --run-seed 42 --batch-size 16 --data-seed 20261119 --output-dir /tmp/pre_eval
```

1× H200 SXM in `halo:hopper-1.3.0` (zero tokens): `118` min full retrain; `~2.1` min per eval.

## What it builds on

[princeton-nlp/tree-of-thought-llm](https://github.com/princeton-nlp/tree-of-thought-llm).

## Limits

Strict H1 vs Direct AR (`256` med tok, `21%` solve) is killed; raw live shadow ECE rose to `0.2881/0.3106` before 10-puzzle Bayes shift (`0.0325/0.0555`); Tier-2B/2C Hero `prune_route` over-prunes `irreversible_only` actions (fixed by model-sorted route-only no-kill at `100%` safe completion). Stage-2 GRPO vs SFT is not statistically significant (`+0.0041` offline; live `p=0.0625`), and Stage-1 weights were not published. The 80-item zero-CoT math drop (`19/20 -> 10/20`) stems from 1-token brevity shift and recovers to `20/20` with step-by-step/thinking on.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02
