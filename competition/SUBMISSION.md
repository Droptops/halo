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

Because Nemotron-3.5-Lightning activates only 3B parameters across 23 linear-time Mamba-2 layers, a single forward pass with `enable_thinking=False` scores candidate search or agentic branches in **14.16 ms/branch** on 1× H200 with zero prose generation. We evaluate the trained pruner against Base `Nemotron-3.5-Lightning`, Stage-1 SFT, and 3-vote Explorer Self-Judge under a SHA-256 pre-registered exact-oracle benchmark (Game of 24, strictly deduplicated 5×5 Mini Crosswords, and Tier-2 side-effect routing) plus a live 50-puzzle same-weights `google/diffusiongemma-26B-A4B-it` Autoregressive-vs-Diffusion 2×2 experiment, with all **29,659** branch decisions archived in DICE-hardened JSONL ledgers (`all_ok: true`).

## Result

Full audited tables (Paper Sections 8.1, 8.2, 8.3) live in `competition/prune-route-explore/RESULTS.md` and `competition/prune-route-explore/results/final_audited_report.json`.

### 1. Held-Out Exact-Oracle Benchmark (`n_cal = 2,274`, `n_test = 2,378`, 3 seeds `42/43/44`, 1× H200 bf16)

| Model | Headline `BalAcc*(1-ECE)` | Calibrated ECE | Adaptive ECE | Brier / BSS | False-Kill `f` | Balanced Acc. | Cost Saving `S` (tok/call) | Latency |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Nemotron-3.5-Lightning` (`C0`) | `0.4245` | `0.1424` | `0.1496` | `0.1893 / 0.2414` | `60.87%` | `49.50%` | `+6.68` | `14.37 ms` |
| Stage-1 Halo SFT (`C1-SFT`, seed 42) | `0.8765` | `0.0282` | `0.0301` | `0.0688 / 0.7243` | `6.87%` | `90.19%` | `+219.80` | `14.19 ms` |
| **Stage-2 Halo SFT + Offline GRPO (`C1-GRPO` Hero)** | **`0.8806`** (**+107.5%**) | **`0.0202`** (**−85.8%**) | **`0.0207`** | **`0.0688 / 0.7244`** | **`6.85%`** | **`89.88%`** | **`+221.29`** (**33.1×**) | **`14.16 ms`** |

On Game of 24 specifically (`n = 998`), Stage-2 Offline GRPO cut ECE from `0.0597 -> 0.0454` (−23.9% vs SFT) and cut false-kill rate `f` from `11.71% -> 9.23%`. On Tier-2 Agentic (`n = 100` scenarios), Halo `C1-GRPO` lifted `prune_route` solve rate from `0.0%` (Base `C0`, blocked by miscalibration) to `100.0%` with `0.0%` catastrophic failures (vs `92.0%` unpruned).

### 2. Live 50-Puzzle Same-Weights `google/diffusiongemma-26B-A4B-it` H4 2×2 (Game of 24 `ranks 901–950`, seed 42)

| Condition | Solve Rate (`n=50`) | Tokens / Solve | Mean Tokens | Mean Wall-Clock | Mean Denoising Passes |
| --- | :---: | :---: | :---: | :---: | :---: |
| `A`: Direct AR (no search) | `22.0%` (`11/50`) | `1,080.2` | `237.6` | `13.07 s` | `237.6` |
| `E`: AR Unpruned BFS | `24.0%` (`12/50`) | `5,216.7` | `1,252.0` | `71.96 s` | `1,252.0` |
| **`F`: AR + Hero `C1-GRPO`** | **`42.0%`** (**+18 pts**) | **`2,184.5`** (**−58.1%**) | **`917.5`** (**−26.7%**) | **`51.00 s`** (**−29.1%**) | `917.5` |
| `G`: Diffusion Unpruned BFS | `30.0%` (`15/50`) | `2,705.3` | `811.6` | `11.14 s` | `152.3` |
| **`H`: Diffusion + Hero `C1-GRPO`** | **`42.0%`** (**+12 pts**) | **`1,621.6`** (**−40.1% vs G, −68.9% vs E**) | **`681.1`** (**−16.1%**) | **`8.86 s`** (**−20.5% vs G, 8.1× vs E**) | **`123.9`** (**−18.7%**) |

## How to reproduce

Inside `public.ecr.aws/whitecircle/halo:hopper` on `1x H200` (141 GB VRAM):

```bash
# 1. Verify pre-registration lock, exact oracles, and 41 unit tests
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

# 5. Evaluate Base vs. Uploaded Standalone HF Checkpoint (1.6 min/run, auto-builds SHA-locked cal/test splits)
python competition/prune-route-explore/scripts/eval_pruner.py \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 \
  --name nemotron_base_c0 --output-dir /tmp/pre_eval --batch-size 16 --seed 42

python competition/prune-route-explore/scripts/eval_pruner.py \
  --model Droptops/nemotron-3.5-lightning-prune-route-explore \
  --name nemotron_grpo_c1 --output-dir /tmp/pre_eval --batch-size 16 --seed 42
```

Target hardware: 1× H200 SXM (141 GB VRAM). Standalone bf16 checkpoint (`Droptops/nemotron-3.5-lightning-prune-route-explore`, SHA `dfe44748`) and full dataset (`Droptops/prune-route-explore-nemotron-data`, SHA `2edc452c`) are uploaded privately on Hugging Face and verified round-trip (`0.8841` / `ECE 0.0192` at `batch_size=8`, `98.82%` decision agreement vs. `batch_size=16`).

## What it builds on

- `https://github.com/princeton-nlp/tree-of-thought-llm` (MIT-licensed `24.csv` and `mini0505.json` puzzle datasets and BFS/DFS protocols)
- Author's Nov 19, 2026 pre-registered draft paper *Prune, Route, Explore: A Three-Layer Reasoning Architecture (Draft 0.2)* (`@Droptops`)

## Limits

Pre-registered failures and limitations are reported transparently in `competition/prune-route-explore/RESULTS.md`:
- **H1 (strict vs. Direct `A`):** KILLED on 3-step Game of 24 (single-shot `A` uses `256` median tokens at `22%` solve vs. `937.5` tokens at `42%` solve for pruned BFS `F`, whereas `F` cuts median tokens by `−34.1%` and tokens/solve by `−58.1%` vs. unpruned BFS `E`).
- **H3 live prior shift:** Held-out benchmark ECE is `0.0202` overall / `0.0454` Game of 24 (**PASS**), while live AR shadow ECE rose to `0.2869` under `93.5%` dead-branch prior shift even though live false-kill rate stayed `0.88%` (`0.66%` in Diffusion) and `[0.8, 1.0]` bin dead precision was `99.8%–100.0%`.
- **H4 Diffusion median CI:** `H vs. G` significantly reduces mean tokens (`−16.1%`, 95% CI `[+8.5%, +23.0%]`), wall-clock (`−20.5%`), denoising passes (`−18.7%`), and tokens/solve (`−40.1%`), while per-puzzle median CI barely grazed zero (`+8.5%`, CI `[-1.0%, +33.3%]`) due to 256-token block quantization on `n = 50`.
- **H5 synthetic Tier-2 ceiling:** KILLED (`0.0%` vs `0.0%` catastrophic failure rate) because Halo `Prune` alone achieved `100%` Tier-2 branch accuracy; a live deceptive-action tool benchmark is needed to isolate `Route`'s incremental safety margin.
- **Scope:** Live H4 evaluated 50/100 ToT Game of 24 puzzles (1 seed), self-judge `B` stopped at 10 puzzles (`ECE = 0.9357`, `200.0 s/puzzle`), and `Qwen3.8-27B` / commercial `Jev` arms were not run.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02
