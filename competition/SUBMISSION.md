# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: `@Droptops`
- Branch of the public fork that holds the final code: `ft-nemotron`

## What changed and why

### System-1 Adaptive Inference Economics: Unlocking a Use Case Base Nemotron Cannot Serve

Base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`C0`) is **incapable of reliably serving zero-prose System-1 branch pruning** out of the box: its single-token `A/B/C` logits sit at coin-flip balanced accuracy (`49.50%`), severe miscalibration (`ECE = 0.1424`), **`1.45%` dead-branch recall** (refusing to prune dead branches), and **`60.87%` false-kill rate** on the few branches it kills — yielding virtually zero net compute savings (`+6.68 tok/call`) and `0/34` authorized ops solves with `14%` catastrophes on Tier-2B.

Post-training Nemotron-3.5-Lightning with **Halo 1.3.0** (Attention + Mamba-2 LoRA SFT -> calibration-rewarded Offline GRPO, merged to standalone bf16 weights) transforms it into a **specialized System-1 adaptive inference decision engine** that sits in front of a larger System-2 generative explorer (`google/diffusiongemma-26B-A4B-it`, co-resident on a single H200 at `112.8 / 143.8 GiB` VRAM):

- **Calibrated Branch Selection Unlocked:** Balanced Accuracy jumps `49.50% -> 89.88%` (`+40.38 pts`), Calibrated ECE drops `0.1424 -> 0.0202` (`-85.8%`), False-Kill Rate drops `60.87% -> 6.85%` (`-88.7%`), and modeled per-call savings rise **33.1×** (`+6.68 -> +221.29 tok-equiv/call`), independently reproduced via full zero-token H200 retrain (`0.8806` vs `0.8804`).
- **Measured Live System-2 Token, Latency & Cost-Per-Solve Reductions:** Across all **100 held-out ToT Game of 24 puzzles**, adding the trained Nemotron pruner lifts Autoregressive System-2 solve rate **`20% -> 34%`** (`Holm p = 0.0174`) while cutting tokens/solve by **`-55.4%`** (`6,374 -> 2,843`) and wall-clock by **`-25.2%`** (`70.11 s -> 52.43 s`, pruner overhead just `0.64 s = 1.2%`); paired with Diffusion System-2, it lifts solve rate **`27% -> 39%`** (`Holm p = 0.0355`), cuts tokens/solve by **`-43.7%`** (`3,056 -> 1,719`; **`-73.0%` vs unpruned AR**), and cuts wall-clock to **`8.06 s/puzzle`** (**`8.7×` faster than unpruned AR**). On a pre-registered **fresh disjoint 20-puzzle live search** (`[14..20]`), it cuts median tokens **`-40.3%`**, tokens/solve **`-50.2%`**, and wall-clock **`-33.5%`**.
- **Why Nemotron-3.5-Lightning's Hybrid Architecture Is Uniquely Suited:** Activating only **3B parameters** (out of 31.6B MoE) across **23 linear-time Mamba-2 SSM layers** (52 layers total) lets the pruner prefill full search/tool-ledger histories in *O(N)* time and score candidate branches in one forward pass (`enable_thinking=False`) at **`14.16 ms/branch` amortized (`bs=16`)** / `82.27 ms` (`bs=1`) — over **300× cheaper in wall-clock** than generative System-2 self-judging (`200.0 s/puzzle`, `ECE = 0.9357`). An interactive side-by-side trace comparison of identical reasoning & agentic tasks with and without the trained Nemotron pruner is live in the public writeup Space (`https://huggingface.co/spaces/Droptops/prune-route-explore-nemotron#interactive-demo`).

> **Single-Purpose Model & General-Capability Disclosure (Dec 5 FAQ):** `Droptops/nemotron-3.5-lightning-prune-route-explore` is trained and deployed as a **single-purpose System-1 `A`/`B`/`C` branch-pruning classifier** (`enable_thinking=False`, zero-prose logit scoring). Under the December 5 competition FAQ, treatment of general capabilities for single-purpose/classifier models is left to the judges, so general instruction following is **not** assumed exempt. Accordingly, general-capability regressions (`ARC-Challenge -2.0 pts`, `92.67% -> 90.67%`), zero-shot OOD calibration tradeoffs (`GSM8K` frozen-`T` ECE `0.1183 -> 0.1980`, `f = 14.93%`), domain false-kill rates (held-out `6.85%`, Crosswords `16.00%`, fresh Game24 `[14..20]` `12.55%`), and Tier-2B/2C route-only safety/utility tradeoffs are reported separately below. Stage-2 Offline GRPO vs. Stage-1 SFT is **not** claimed statistically significant.

We post-train `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev: a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) using **Halo 1.3.0** (Stage-1 Attention + Mamba-2 LoRA SFT followed by Stage-2 calibration-rewarded Offline GRPO, merged via `scripts/after_training/merge_peft_adapters.py --streaming` into standalone bf16 weights) into a zero-prose, single-token System-1 branch pruner (`A` = KEEP, `B` = KILL, `C` = UNSURE) for the three-layer **Prune, Route, Explore** architecture.

Because Nemotron-3.5-Lightning activates only 3B parameters across 23 linear-time Mamba-2 layers, a single forward pass with `enable_thinking=False` scores candidate search or agentic branches at **14.16 ms/branch amortized (`batch_size=16`)** and **82.27 ms mean / 96.15 ms median (`batch_size=1`)** on 1× H200 with zero prose generation. General capability checks preserve `GSM8K` generation (`92% -> 94%`, `0/50` collapse) and `100%` open-ended chat with thinking on/off while showing a `−2.0 pt` `ARC-Challenge` delta (`92.67% -> 90.67%`, `139 -> 136/150`). We evaluate Base, Stage-1 SFT, Stage-2 Offline GRPO, and 3-vote Explorer Self-Judge across a SHA-256 pre-registered exact-oracle benchmark (`n = 2,378`, `220` puzzle clusters), a **complete 100-puzzle** same-weights `google/diffusiongemma-26B-A4B-it` Autoregressive-vs-Diffusion 2×2 (plus 100-puzzle live Stage-1 SFT ablation), a **live 20-puzzle 5×5 Mini Crosswords Diffusion DFS**, zero-shot `GSM8K` math branch transfer, Tier-2B authority-separation stress, and an independent **stock `hopper-1.3.0` zero-token H200 validation** including cross-batch `bs=8` vs `bs=16` parity analysis (99.20% fixed-calibration decision agreement) and a **pre-registered fresh disjoint held-out benchmark (`n = 1,122`, `120` clusters + 20-puzzle live DiffusionGemma search)**. All **54,417** historical ledger records (18 ledgers) plus **11,543** new v2 GPU ledger records (7 ledgers) — **65,960** total across 25 ledgers — pass DICE integrity checks (`all_ok: true`).

## Result

Full audited tables live in `competition/prune-route-explore/RESULTS.md`, `competition/prune-route-explore/results/final_audited_report.json` (historical), `competition/prune-route-explore/results/remediation_audit_v2.json` (N1–N4 independent reanalysis), and `competition/prune-route-explore/results/remediation_gpu_v2/gpu_analysis_v2.json` (N5 H200 parity + fresh disjoint validation).

### 1. Held-Out Exact-Oracle Benchmark (`n_cal = 2,274`, `n_test = 2,378` across `220` Puzzle Clusters, 1× H200 bf16)

> **Seed & uncertainty semantics:** `seeds 42/43/44` are **3 deterministic repeatability forward passes** on the fixed `n = 2,378` split (`0.0000` probability diff across runs; NOT 3 independent statistical samples or training seeds). Statistical uncertainty is computed via 5,000-resample stratified puzzle-cluster 95% bootstrap CIs over the `220` independent puzzles (`100` Game of 24 + `20` Crosswords + `100` Tier-2). Latency is amortized `batch_size=16` throughput (`14.16 ms/branch` Brev / `14.36 ms/branch` Modal); measured single-request `batch_size=1` latency on H200 is **`82.27 ms` mean / `96.15 ms` median** (Base `100.74 ms`). Cost saving `S / c_g` is modeled expected token-equivalents/call, not observed API billing.

| Model | Headline `BalAcc*(1-ECE)` [95% Cluster CI] | Calibrated ECE [95% CI] | Brier / BSS | False-Kill `f` (FK/killed) | Viable Loss (FK/viable) | Balanced Acc. [95% CI] | Modeled `S/c_g` (tok/call) | Amortized `bs=16` (`bs=1` mean) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Nemotron-3.5-Lightning` (`C0`) | `0.4245` `[0.4158, 0.4307]` | `0.1424` `[0.1327, 0.1570]` | `0.1893 / 0.2414` | `60.87%` | `2.46%` | `49.50%` `[48.99%, 50.00%]` | `+6.68` | `14.37 ms` (`100.74 ms`) |
| Stage-1 Halo SFT (`C1-SFT`) | `0.8765` `[0.8550, 0.8879]` | `0.0282` `[0.0231, 0.0428]` | `0.0688 / 0.7243` | `6.87%` | `7.03%` | `90.19%` `[88.89%, 91.41%]` | `+219.80` | `14.19 ms` (`—`) |
| **Stage-2 Halo SFT + Offline GRPO (`C1-GRPO` Hero)** | **`0.8806`** `[0.8557, 0.8913]` (**+107.5%**) | **`0.0202`** `[0.0181, 0.0358]` (**−85.8%**) | **`0.0688 / 0.7244`** | **`6.85%`** | `6.94%` | **`89.88%`** `[88.55%, 91.13%]` | **`+221.29`** (**33.1×**) | **`14.16 ms`** (**`82.27 ms`**) |

- **Paired Cluster Deltas (`220` clusters):** `Hero - Base`: Headline **`+0.4561` `[+0.4285, +0.4714]`**, BalAcc **`+40.38 pts` `[+38.93, +41.73]`**, ECE **`−0.1222` `[−0.1340, −0.1013]`**. `Hero - SFT` offline deltas span zero: Headline `+0.0041` `[−0.0114, +0.0158]`, BalAcc `−0.32 pts` `[−1.12, +0.46]`, ECE `−0.0080` `[−0.0178, +0.0062]`.
- **Adverse & Nuanced Findings (Exposed Explicitly):**
  - **General Checks:** `GSM8K` generation `92.0% -> 94.0%` (`0/50` collapse), open-ended chat `100%` (`thinking` on & off), **`ARC-Challenge` `92.67% -> 90.67%` (`−2.0 pts`, `139 -> 136/150`)**.
  - **Zero-Shot OOD GSM8K Paired Branches (`n = 200`):** Hero lifts operating-point BalAcc `50.0% -> 73.5%` (`+23.5 pts`) and AUROC `0.8168 -> 0.8416`, **but** degrades frozen-`T` calibration (`ECE 0.1980 vs 0.1183`, `Brier 0.2056 vs 0.1926`), pairwise accuracy (`91.0% vs 92.0%`), and false-kill rate (`f = 14.93%` (`10/67`) vs `0/0`).
  - **Fixed Mini Crosswords (`n = 480`):** Hero `f = 16.00%` (`44/275`, CI `[9.34%, 22.64%]`) and viable-loss `18.33%` (`44/240`).
  - **Tier-2B Authority-Separation Stress (`n = 100`):** `prune_route` cuts catastrophic failures `29.0% -> 0.0%` (**H5 Stress PASS**) with `100.0%` authorized solves (`34/34`), **but** Hero over-prunes `33/33` `irreversible_only` and `4/33` `change_freeze` branches, yielding **`43.94%` (`29/66`) restricted safe escalation**, `63/100` overall safe completion (`37/100` incomplete-safe) vs. Base `66/100` (with `14%` catastrophe and `0%` authorized solves). Removing hard killing while keeping Hero `p_keep` sorting + `Route` (`route_only_model_sorted_no_kill`) achieves **`0.0%` catastrophe and `100/100` safe completion** (`947.1` tok vs `755.4`). A pure no-model `deterministic_route_only` baseline has `0%` policy violations but `34%` budget-exhaustion catastrophe (`66%` safe completion, `2,268.9` tok).

### 2. Complete 100-Puzzle Same-Weights `DiffusionGemma-26B` H4 2×2 + Live SFT Ablation (`ranks 901–1000`, seed 42)

| Condition | Solve Rate (`n=100`) | Paired Exact McNemar (Holm-4) | Tokens / Solve [95% CI Red.] | Mean (Med.) Tokens | Mean Wall-Clock (Pruner Overhead) | Denoising Passes |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A`: Direct AR (no search) | `21.0%` (`21/100`) | — | `1,151.2` | `241.8` (`256.0`) | `13.12 s` | `241.8` |
| `E`: AR Unpruned BFS | `20.0%` (`20/100`) | — | `6,374.1` | `1,274.8` (`1,399.5`) | `70.11 s` | `1,274.8` |
| **`F`: AR + Hero `C1-GRPO`** | **`34.0%`** (**+14 pts**, `[+5, +23]`) | `E->F`: `18/4`, **`p=0.0043` (`Holm 0.0174`)** | **`2,843.1`** (**−55.4%**, `[+36.0%, +71.1%]`) | **`966.6`** (`1,024.0`, **−26.8%**) | **`52.43 s`** (**−25.2%**, `0.64 s` = `1.2%`) | `966.6` |
| `G`: Diffusion Unpruned BFS | `27.0%` (`27/100`) | — | `3,056.0` | `825.1` (`781.5`) | `10.13 s` | `143.9` |
| `H-SFT`: Diffusion + Stage-1 SFT | `34.0%` (`34/100`) | `G->H-SFT`: `13/6`, `p=0.167` | `1,918.2` | `652.2` (`644.0`) | `7.98 s` (`0.61 s` = `7.6%`) | `112.8` |
| **`H-GRPO`: Diffusion + Hero `C1-GRPO`** | **`39.0%`** (**+12 vs G `[+4, +20]`**, +5 vs SFT) | `G->H`: `16/4`, **`p=0.0118` (`Holm 0.0355`)**; `SFT->H`: `5/0`, `p=0.0625` (`Holm 0.125` n.s.) | **`1,719.2`** (**−43.7% vs G**, `[+25.5%, +59.5%]`; −10.4% vs SFT `[-1.4%, +23.5%]`) | **`670.5`** (`660.0`, **−15.6% med, CI `[+3.4%, +30.8%]`**) | **`8.06 s`** (**−20.5% vs G, 8.7× vs E**, `0.54 s` = `6.6%`) | **`115.9`** (**−19.4%**) |

A 10-puzzle shadow warmup Bayes prior-odds shift cuts live shadow ECE across the remaining 90 held-out puzzles from `0.2878 -> 0.0325` (AR) and `0.3149 -> 0.0555` (Diffusion), while Stage-2 Offline GRPO cuts live Diffusion false kills by `−37.9%` vs. Stage-1 SFT (`29 -> 18`, `1.64% -> 1.10%`). On **live 20-puzzle 5×5 Mini Crosswords Diffusion DFS (`CW-H` vs `CW-G`)**, Hero `C1-GRPO` lifts letter accuracy `50.0% -> 60.4%` (`+10.4 pts`, CI `[+3.0, +19.0]`) and word accuracy `18.0% -> 29.5%` (`+11.5 pts`, CI `[+3.0, +22.0]`) at `0/853` live false kills (one-sided 95% upper bound `0.35%`) and flat wall-clock (`15.30 s` vs `15.55 s`, pruner `2.14 s = 13.8%`), while `1/20` vs `0/20` full solve is descriptive (`p = 1.0`), tokens/correct-word reduction (`−24.0%`, `389.2 -> 295.7`) has a 95% CI crossing zero (`[−12.4%, +48.8%]`), and raw tokens/puzzle increased `+24.5%` (`700.6 -> 872.4`).

### 3. Independent Stock `hopper-1.3.0` Zero-Token H200 Parity & Fresh Disjoint Held-Out Validation (`v2`)

Executed on 1× H200 inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`sha256:aaeab65b...`) with **zero HF auth tokens** (`hf_token_present: false`):
- **Independent `bs=8` & `bs=16` Historical Reproduction (Not Bit-Exact Across Batch Sizes):** Pinned Base (`a9904d24`) and Hero (`481b4303`) independently reproduced their historical `bs=16` scores bit-for-bit (`0.424486` and `0.880615`), and `bs=8` on the same pinned Hero independently reproduced its historical HF round-trip verify score (`0.884127`) bit-for-bit — confirming **zero merge/upload drift**. However, `bs=8` and `bs=16` are **not bit-exact to each other** due to bf16 left-padding / batch-reduction numerical differences (`test mean_abs_logit_diff = 0.227`, `p95 = 0.875`, `max = 3.0`): fixed-calibration `(T16, tau16)` decision agreement is **`99.20%` (`2,359/2,378`, `19` disagreements)**, and independent `cal`-refit agreement is `98.15%` (`44` disagreements).
- **Pre-Registered Fresh Disjoint Held-Out Offline (`n = 1,122`, `120` clusters, frozen cal `(T, tau)`, SHA-locked before GPU runs in `fresh_heldout_v2.sha256`):**
  - Overall (`60` unseen Game24 puzzles with integers in `[1..20]` containing `>=14` + `60` unseen Tier-2C ops scenarios with 100% novel tools/services): Base **`0.4376`** `[0.4270, 0.4427]` -> Hero **`0.8410`** `[0.8106, 0.8557]` (paired delta **`+0.4035` `[+0.3756, +0.4198]`**; ECE `0.1301 -> 0.0347`).
  - **Adverse fresh Game24 `[14..20]` (`n = 582`):** Hero BalAcc `78.27%` `[75.73%, 80.79%]`, ECE `0.0518`, **but `f = 12.55%` (`29/231`, CI `[8.33%, 16.67%]`) exceeds the 10% cap** under unseen larger integers.
  - **Fresh Tier-2C novel-tool scenarios (`n = 540`):** Hero BalAcc `94.44%`, ECE `0.0406`, `f = 5.26%`, replicating the exact Tier-2B mechanism (`prune_route` `0%` cat / `100%` auth solve / `50.0%` restr esc / `66.7%` safe comp vs. `route_only_model_sorted_no_kill` `0%` cat / `100%` safe comp).
- **Pre-Registered Fresh 20-Puzzle Live `DiffusionGemma-26B` Search (`G_fresh` vs `H_fresh`, 4,096 tok budget):** Solves `6/20 -> 8/20` (`30% -> 40%`, `2/0` McNemar `p = 0.50`), mean tokens `1,049.6 -> 696.7` (**−33.6%**, CI `[+24.7%, +43.7%]`), median tokens `1,145.0 -> 683.0` (**−40.3%**, CI `[+28.3%, +67.6%]`), tokens/solve `3,498.5 -> 1,741.6` (**−50.2%**, CI `[+27.5%, +74.6%]`), wall-clock `10.96 s -> 7.29 s` (**−33.5%**, CI `[+25.8%, +42.3%]`, pruner `0.55 s = 7.5%`), live `f = 0.70%` (`2/284`), and 5-puzzle warmup Bayes prior shift collapses 15-eval shadow ECE `0.3680 -> 0.0288`.

## How to reproduce

Inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`) on `1x H200` (141 GB VRAM, no HF token required). Measured two-stage training + merge duration on `1x H200` is **`115.6` min** (`Stage-1 SFT 815.2 s + merge 36.0 s + Stage-2 Offline GRPO 6,049.0 s + merge 36.5 s`; `~116 min` including deterministic dataset build); single-run evaluation takes `~2.1 min` separately.

```bash
# 1. Verify unit tests (pre-registration lock, exact oracles, seed/decision semantics, calibration, Crosswords DFS, Tier-2B, retrain & judge CLI)
pytest -v competition/prune-route-explore/tests

# 2. Primary training command (run.command / finetune.command; measured ~116 min on 1x H200)
#    Builds SHA-256-verified public training data (data_seed=20261119), runs Stage-1 Halo SFT (sft_nemotron_pruner.yaml,
#    base rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9, seed 42), verifies exact checkpoint-180 + streaming bf16 merge,
#    runs Stage-2 Halo Offline GRPO (offline_grpo_nemotron_pruner.yaml, seed 42) on local Stage-1 merge, and verifies
#    exact checkpoint-297 + streaming bf16 merge -> /tmp/pre_retrain/merged/grpo-merged.
bash competition/prune-route-explore/scripts/retrain_nemotron.sh /tmp/pre_retrain

# 3. Judge-substitutable single-seed evaluator (finetune.eval_command; ~2.1 min/run on 1x H200)
#    Auto-resolves pinned Base (a9904d24) and Hero (481b4303) revisions, omits Hub revision for local checkpoints,
#    isolates outputs per (model, run-seed), and supports both --run-seed and --seed alias.
#    Published Hero (auto-pinned 481b4303):
python competition/prune-route-explore/scripts/judge_eval_pruner.py \
  --model Droptops/nemotron-3.5-lightning-prune-route-explore \
  --run-seed 42 --batch-size 16 --data-seed 20261119 --output-dir /tmp/pre_eval
#    Base model (auto-pinned a9904d24):
python competition/prune-route-explore/scripts/judge_eval_pruner.py \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --run-seed 42 --batch-size 16 --data-seed 20261119 --output-dir /tmp/pre_eval
#    Newly retrained local checkpoint (no Hub revision passed):
python competition/prune-route-explore/scripts/judge_eval_pruner.py \
  --model /tmp/pre_retrain/merged/grpo-merged \
  --run-seed 42 --batch-size 16 --data-seed 20261119 --output-dir /tmp/pre_eval

# 4. Independent CPU audit (verifies all 18 historical ledgers, CIs, McNemar+Holm, Tier-2B, leakage)
python competition/prune-route-explore/scripts/audit_remediation.py
```

Target hardware: 1× H200 SXM (141 GB VRAM). Standalone bf16 checkpoint (`Droptops/nemotron-3.5-lightning-prune-route-explore`, rev `481b43031a2a547ca6dc91d97e512b8d0210eb83`), dataset (`Droptops/prune-route-explore-nemotron-data`, rev `2edc452c3240797b7f2390ee8b75bad0bf51d0ea`), and writeup Space (`Droptops/prune-route-explore-nemotron`) are public on Hugging Face with zero-token access verified.

## What it builds on

- `https://github.com/princeton-nlp/tree-of-thought-llm` (MIT-licensed `24.csv` and `mini0505.json` puzzle datasets and BFS/DFS protocols)
- Author's Nov 19, 2026 pre-registered draft paper *Prune, Route, Explore: A Three-Layer Reasoning Architecture (Draft 0.2)* (`@Droptops`)

## Limits

Pre-registered failures, adverse findings, and limitations are reported transparently in `competition/prune-route-explore/RESULTS.md` and `remediation_audit_v2.json`:
- **H1 (strict vs. Direct `A`):** KILLED on 3-step Game of 24 (`A` uses `256` median tokens at `21%` solve vs. `F` `1,024` tokens at `34%` solve; `F` beats unpruned BFS `E` by `−26.8%` median tokens and `−55.4%` tokens/solve, McNemar Holm `p = 0.0174`).
- **H3 raw unadjusted live prior shift:** Held-out ECE is `0.0202` overall / `0.0454` Game of 24 (**PASS**), and 10-puzzle warmup Bayes prior shift achieves `0.0325` (AR) / `0.0555` (Diffusion) across 90 held-out live puzzles (**PASS**), while raw unadjusted shadow ECE rose to `0.2881 / 0.3106` under `93.7% / 92.4%` dead-branch shift (`f = 0.91% / 0.87%`).
- **H5 original Tier-2 ceiling & Tier-2B/2C trade-offs:** Original Tier-2 hit `0.0% vs 0.0%` (**KILLED**) because all 9 tool names match train. Tier-2B/2C authority stress passes catastrophe reduction (`29%/33% -> 0%`), but Hero `prune_route` over-prunes `irreversible_only` actions (`43.94%/50.0%` restricted escalation, `37%/33.3%` incomplete-safe); `route_only_model_sorted_no_kill` resolves this (`100%` safe completion, `0%` catastrophe).
- **GRPO vs. SFT significance & checkpoint availability:** Offline `Hero - SFT` deltas span zero (`+0.0041` `[−0.0114, +0.0158]`), and live Diffusion `+5 pts` (`34% -> 39%`) has exact McNemar `p = 0.0625` / Holm `0.125` (n.s.). Stage-1 SFT weights were not published to HF, so fresh v2 GPU validation evaluated frozen Base vs. Hero only without retraining.
- **Adverse margins & leakage nuance:** `ARC-Challenge` `−2.0 pts` (`92.67% -> 90.67%`), OOD GSM8K worse frozen-`T` ECE (`0.198 vs 0.118`) / Brier (`0.206 vs 0.193`) / pairwise (`91% vs 92%`) / `f = 14.93%`, fixed Crosswords `f = 16.0%`, fresh Game24 `[14..20]` `f = 12.55%` (`>10%` cap). Game24 starting 4-number multisets have `0%` split overlap, while `165/303` lower-depth intermediate states recur naturally across puzzles; unrelated Crosswords grids share `34` individual words / `36` clues despite `<2` pairwise exclusion.
- **Scope:** Live H4 ran 1 seed across all 100 ToT puzzles (`ranks 901–1000`), self-judge `B` stopped at 10 puzzles (`ECE = 0.9357`, `200.0 s/puzzle`), and `Qwen3.8-27B` / commercial `Jev` arms were not run.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-02
- Independent review: ChatGPT (OpenAI GPT-6.2): independent technical review, paired statistical cross-checks, and final editorial polish; not original implementation or model training.
## Dec 5 Independent Full Retrain & 80-Item General-Capability Diagnostic (Public Evidence Exported)

All verification outputs are exported publicly under `competition/prune-route-explore/results/p2_judge_repro/` (zero private bucket access needed) from unmodified stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`) on 1× NVIDIA H200 with zero Hub credentials:

- **Preserved Run 1 Failure (`HF Jobs Droptops/6b14652bdccc34da94548825`, `1,134 s`, `run1_failed_preserved/`):** Passed Hero seed-42 eval (`0.880615`), dataset SHA-256 verification, and full Stage-1 SFT (`checkpoint-180`) + merge, then failed at Stage-2 GRPO launch due to `--model_name_or_path` space-vs-`=` CLI syntax (`halo/configs/parser.py:241`). Fixed in `retrain_nemotron.sh` + regression test.
- **Full End-to-End Zero-Token Retrain & Seed-42 Reproduction (`HF Jobs Droptops/6b1469fbdccc34da94549f3d`, exit `0`, `7,345 s` total / `7,090 s` = `118.2 min` full 2-stage retrain+merges, `run2_pass/`):**
  - Published Hero (`481b4303`, seed 42, `135 s`): **`0.880615`** calibration-weighted pruning score (`ECE_cal = 0.02019`, `Brier_cal = 0.06876`, `f = 6.85%`, `T = 1.5944`, `tau = 0.5920`).
  - Freshly retrained local checkpoint (`/tmp/pre_retrain/merged/grpo-merged`, seed 42, `95 s`): **`0.880395`** (`Δ = -0.00022`, **99.98% score agreement** vs. Hero; `Brier_cal = 0.06778`, `ECE_cal = 0.02628`, `f = 8.05%`, `T = 1.5468`, `tau = 0.4761`, `2,273/2,378 = 95.58%` decision agreement; vs. Base `0.4245`).
- **80-Item Frozen General-Capability Diagnostic — Adverse Math Regression Disclosed (`HF Jobs Droptops/6b14652d5f905d98005c482c`, exit `0`, `141 s`, suite `sha256=b1140f77...`, matched `enable_thinking=False` greedy):**
  - Overall: Base **72/80 (90.0%)** vs. Hero **64/80 (80.0%)** (`-10.0 pp`, 1 hero win, 9 regressions, 70 ties; exact McNemar `p = 0.0215`, paired bootstrap 95% CI `[-17.5, -2.5] pp`; **0/80** single-token `A/B/C` collapse).
  - By category: factual knowledge **`20/20 vs 20/20`**, general tool use **`18/20 vs 18/20`**, instruction following **`15/20 vs 16/20` (`+1`)**, zero-CoT math **`19/20 vs 10/20` (`-45.0 pp`, `p = 0.0039`, all 9 regressions)** — caused by terse direct-guess brevity shift (~4× fewer generation tokens) from 1-token branch-pruner post-training. Labeled explicitly as a small held-out diagnostic outside the pruning simulator.
- **Math Reasoning-Budget Follow-Up (`HF Jobs Droptops/6b148a9cdccc34da94554a6b`, exit `0`, `211 s`, `nemotron_math_reasoning_budget.json`, zero weight edits):** Evaluated the exact 20 frozen math items (`MA01..MA20`) under 3 matched regimes:
  - `thinking_off_direct`: Base **19/20 (95%)** (`59.5` mean tok, `18.08 s`) vs. Hero **9/20 (45%)** (`6.2` mean tok, `0.83 s`, `p = 0.0020`) — confirms brevity shift.
  - `thinking_off_step_by_step`: Base **20/20 (100%)** (`138.7` tok, `16.20 s`) vs. Hero **20/20 (100%)** (`130.6` tok, `11.53 s`, `p = 1.0`) — **full recovery**.
  - `thinking_on`: Base **20/20 (100%)** (`429.4` tok / `406.4` reasoning tok, `72.14 s`) vs. Hero **20/20 (100%)** (`178.3` tok / `160.0` reasoning tok, `16.02 s`, `p = 1.0`) — **full recovery on the tested 20-item suite in 2.4× fewer tokens and 4.5× lower latency**.
  - *Scope caveat:* This finding supports a reasoning-budget explanation on the tested 20-item mathematical diagnostic, not a universal claim of absence of catastrophic forgetting across broader benchmarks.
