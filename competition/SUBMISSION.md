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

We post-train `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev: a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) using **Halo 1.3.0** (Stage-1 Attention + Mamba-2 LoRA SFT followed by Stage-2 calibration-rewarded Offline GRPO, merged via `scripts/after_training/merge_peft_adapters.py --streaming` into standalone bf16 weights) into a zero-prose, single-token System-1 branch pruner (`A` = KEEP, `B` = KILL, `C` = UNSURE) for the three-layer **Prune, Route, Explore** architecture.

Because Nemotron-3.5-Lightning activates only 3B parameters across 23 linear-time Mamba-2 layers, a single forward pass with `enable_thinking=False` scores candidate search or agentic branches in **14.16 ms/branch** on 1× H200 with zero prose generation and **zero general-capability regression** (`GSM8K 92% -> 94%`, `100%` open-ended chat with thinking on/off). We evaluate Base, Stage-1 SFT, Stage-2 Offline GRPO, and 3-vote Explorer Self-Judge across a SHA-256 pre-registered exact-oracle benchmark, a **complete 100-puzzle** same-weights `google/diffusiongemma-26B-A4B-it` Autoregressive-vs-Diffusion 2×2 (plus 100-puzzle live Stage-1 SFT ablation), a **live 20-puzzle 5×5 Mini Crosswords Diffusion DFS** (`+10.4 pts` letter acc., `+11.5 pts` word acc., `0.00%` false-kill rate, `−24.0%` tokens/correct word), zero-shot `GSM8K` math branch transfer, and Tier-2B authority-separation stress, with all **54,417** branch decisions verified in 18 DICE-hardened JSONL ledgers (`all_ok: true`).

## Result

Full audited tables live in `competition/prune-route-explore/RESULTS.md` and `competition/prune-route-explore/results/final_audited_report.json`.

### 1. Held-Out Exact-Oracle Benchmark (`n_cal = 2,274`, `n_test = 2,378`, 3 seeds `42/43/44`, 1× H200 bf16)

| Model | Headline `BalAcc*(1-ECE)` | Calibrated ECE | Adaptive ECE | Brier / BSS | False-Kill `f` | Balanced Acc. | Cost Saving `S` (tok/call) | Latency |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Nemotron-3.5-Lightning` (`C0`) | `0.4245` | `0.1424` | `0.1496` | `0.1893 / 0.2414` | `60.87%` | `49.50%` | `+6.68` | `14.37 ms` |
| Stage-1 Halo SFT (`C1-SFT`, seed 42) | `0.8765` | `0.0282` | `0.0301` | `0.0688 / 0.7243` | `6.87%` | `90.19%` | `+219.80` | `14.19 ms` |
| **Stage-2 Halo SFT + Offline GRPO (`C1-GRPO` Hero)** | **`0.8806`** (**+107.5%**) | **`0.0202`** (**−85.8%**) | **`0.0207`** | **`0.0688 / 0.7244`** | **`6.85%`** | **`89.88%`** | **`+221.29`** (**33.1×**) | **`14.16 ms`** |

- **General-Capability Regression & OOD Transfer:** `GSM8K` generation `92.0% -> 94.0%` (`0/50` collapse), `ARC-Challenge` `92.67% -> 90.67%`, open-ended chat `100%` (`thinking` on & off), and **zero-shot OOD GSM8K paired branches (`n=200`):** `AUROC 0.8416`, `91.0%` pairwise accuracy, `73.5%` balanced accuracy vs. `50.0%` Base (`+23.5 pts`).
- **Tier-2B Authority-Separation Stress (`n=100`):** `prune_route` cuts catastrophic failures from `29.0%` (`prune_only`) and `99.0%` (`unpruned`) to **`0.0%`** (**H5 Stress PASS**) while maintaining **`100.0%`** authorized solve rate (vs. `0.0%` Base `C0`).

### 2. Complete 100-Puzzle Same-Weights `DiffusionGemma-26B` H4 2×2 + Live SFT Ablation (`ranks 901–1000`, seed 42)

| Condition | Solve Rate (`n=100`) | Tokens / Solve | Mean (Med.) Tokens | Mean Wall-Clock | Denoising Passes |
| --- | :---: | :---: | :---: | :---: | :---: |
| `A`: Direct AR (no search) | `21.0%` (`21/100`) | `1,151.2` | `241.8` (`256.0`) | `13.12 s` | `241.8` |
| `E`: AR Unpruned BFS | `20.0%` (`20/100`) | `6,374.1` | `1,274.8` (`1,399.5`) | `70.11 s` | `1,274.8` |
| **`F`: AR + Hero `C1-GRPO`** | **`34.0%`** (**+14 pts**) | **`2,843.1`** (**−55.4%**) | **`966.6`** (`1,024.0`, **−26.8%**) | **`52.43 s`** (**−25.2%**) | `966.6` |
| `G`: Diffusion Unpruned BFS | `27.0%` (`27/100`) | `3,056.0` | `825.1` (`781.5`) | `10.13 s` | `143.9` |
| `H-SFT`: Diffusion + Stage-1 SFT | `34.0%` (`34/100`) | `1,918.2` | `652.2` (`644.0`) | `7.98 s` | `112.8` |
| **`H-GRPO`: Diffusion + Hero `C1-GRPO`** | **`39.0%`** (**+12 pts vs G, +5 vs SFT**) | **`1,719.2`** (**−43.7% vs G, −73.0% vs E**) | **`670.5`** (`660.0`, **−15.6% med, CI `[+3.4%, +30.8%]`**) | **`8.06 s`** (**−20.5% vs G, 8.7× vs E**) | **`115.9`** (**−19.4%**) |

A 10-puzzle shadow warmup Bayes prior-odds shift cuts live shadow ECE across the remaining 90 held-out puzzles from `0.2878 -> 0.0325` (AR) and `0.3149 -> 0.0555` (Diffusion), while Stage-2 Offline GRPO cuts live Diffusion false kills by `−37.9%` vs. Stage-1 SFT (`29 -> 18`, `1.64% -> 1.10%`). On **live 20-puzzle 5×5 Mini Crosswords Diffusion DFS (`CW-H` vs `CW-G`)**, Hero `C1-GRPO` lifts letter accuracy from `50.0% -> 60.4%` (`+10.4 pts`), word accuracy from `18.0% -> 29.5%` (`+11.5 pts`, `1/20` vs `0/20` full solves), and cuts tokens per correct word by `−24.0%` (`389.2 -> 295.7`) at `0.00%` live shadow false-kill rate (`0/567`) and flat wall-clock (`15.30 s` vs `15.55 s`; raw tokens/puzzle rose `700.6 -> 872.4` on surviving boards).

## How to reproduce

Inside `public.ecr.aws/whitecircle/halo:hopper` on `1x H200` (141 GB VRAM):

```bash
# 1. Verify pre-registration lock, exact oracles, prior-shift, Crosswords DFS & Tier-2B stress tests (45 tests)
pytest -v competition/prune-route-explore/tests

# 2. Build deterministic zero-leakage datasets
python competition/prune-route-explore/scripts/build_datasets.py --output-dir /scratch/pre_data

# 3. Stage-1 Halo SFT + standalone bf16 merge (13.6 min + 36 s merge)
python scripts/training/sft.py competition/prune-route-explore/configs/sft_nemotron_pruner.yaml --report_to=none
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir /scratch/checkpoints/nemotron-pruner-sft-lora/checkpoint-180 \
  --output_dir /ramscratch/sft-merged \
  --base_revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 --streaming

# 4. Stage-2 Halo Offline GRPO + standalone bf16 merge (36.5 s merge)
python scripts/training/grpo/offline.py competition/prune-route-explore/configs/offline_grpo_nemotron_pruner.yaml \
  --model_name_or_path /ramscratch/sft-merged --report_to=none
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir /scratch/checkpoints/nemotron-pruner-grpo-lora/checkpoint-297 \
  --output_dir /ramscratch/grpo-merged --streaming

# 5. Evaluate Base vs. Public Standalone HF Checkpoint (1.6 min/run, auto-builds SHA-locked cal/test splits)
python competition/prune-route-explore/scripts/eval_pruner.py \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 \
  --name nemotron_base_c0 --output-dir /tmp/pre_eval --batch-size 16 --seed 42

python competition/prune-route-explore/scripts/eval_pruner.py \
  --model Droptops/nemotron-3.5-lightning-prune-route-explore \
  --name nemotron_grpo_c1 --output-dir /tmp/pre_eval --batch-size 16 --seed 42
```

Target hardware: 1× H200 SXM (141 GB VRAM). Standalone bf16 checkpoint (`Droptops/nemotron-3.5-lightning-prune-route-explore`, SHA `481b4303`), dataset (`Droptops/prune-route-explore-nemotron-data`, SHA `2edc452c`), and writeup Space (`Droptops/prune-route-explore-nemotron`) are public on Hugging Face and verified round-trip (`0.8841` / `ECE 0.0192` at `batch_size=8`, `98.82%` decision agreement vs. `batch_size=16`).

## What it builds on

- `https://github.com/princeton-nlp/tree-of-thought-llm` (MIT-licensed `24.csv` and `mini0505.json` puzzle datasets and BFS/DFS protocols)
- Author's Nov 19, 2026 pre-registered draft paper *Prune, Route, Explore: A Three-Layer Reasoning Architecture (Draft 0.2)* (`@Droptops`)

## Limits

Pre-registered failures and limitations are reported transparently in `competition/prune-route-explore/RESULTS.md`:
- **H1 (strict vs. Direct `A`):** KILLED on 3-step Game of 24 (single-shot `A` uses `256` median tokens at `21%` solve vs. `1,024` tokens at `34%` solve for pruned BFS `F`, whereas `F` cuts median tokens by `−26.8%` and tokens/solve by `−55.4%` vs. unpruned BFS `E`).
- **H3 raw unadjusted live prior shift:** Held-out ECE is `0.0202` overall / `0.0454` Game of 24 (**PASS**), and 10-puzzle warmup Bayes prior shift achieves `0.0325` (AR) / `0.0555` (Diffusion) across 90 held-out live puzzles (**PASS**), while raw unadjusted shadow ECE rose to `0.2881 / 0.3106` under `93.7% / 92.4%` dead-branch shift (`f = 0.91% / 0.87%`).
- **H5 original Tier-2 ceiling:** KILLED (`0.0%` vs `0.0%` catastrophic rate) because Halo `Prune` alone achieved `100%` accuracy; the disjoint Tier-2B authority-separation stress suite passes cleanly (`0.0%` vs `29.0%` `prune_only` vs `99.0%` `unpruned`).
- **Scope:** Live H4 ran 1 seed across all 100 ToT puzzles (`ranks 901–1000`), self-judge `B` stopped at 10 puzzles (`ECE = 0.9357`, `200.0 s/puzzle`), and `Qwen3.8-27B` / commercial `Jev` arms were not run.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02
