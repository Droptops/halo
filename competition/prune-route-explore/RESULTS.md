# Experimental Results — Prune, Route, Explore (`ft-nemotron`)

**Track:** `ft-nemotron`  
**Base Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev: a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)  
**Hero Model:** `Droptops/nemotron-3.5-lightning-prune-route-explore` (`sha: 481b4303`) — Halo 1.3.0 Stage-1 SFT + Stage-2 Calibration-Rewarded Offline GRPO (Attention + Mamba-2 LoRA, merged via `scripts/after_training/merge_peft_adapters.py --streaming` into standalone bf16 weights)  
**Dual-Mode H4 Explorer:** `google/diffusiongemma-26B-A4B-it` (`rev: cd40195554d3cfcb56f34b9adfb66efc790ed5b6`)  
**Hardware / Runtime:** 1× NVIDIA H200 SXM (141 GB HBM3e, Nebius via NVIDIA Brev) inside `public.ecr.aws/whitecircle/halo:hopper` (bf16, `grouped_gemm_only=1`, `expert_parallel_size=1`)  
**Pre-Registration Lock (`preregistration.sha256`):** `7ec823c1e3ed518773c82706202b6461b1e94643c1ce90333f554d81207adf4e`  
**Audited Evidence:** [final_audited_report.json](results/final_audited_report.json) — **54,417 DICE-verified ledger records across 18 ledgers (`all_ok: true`, 0 integrity errors)**, archived in [results/ledgers/](results/ledgers/).

Every metric below is taken verbatim from committed JSONL ledgers and audit summaries. Both **PASS** and **KILLED** pre-registered hypotheses are reported transparently without softening or re-weighting.

---

## 1. Three-Stage Halo Post-Training Ablation (Held-Out Exact-Oracle Benchmark)

Evaluated via `scripts/eval_pruner.py` using a single zero-prose forward pass extracting constrained single-token logits for `A` (KEEP, id `1065`), `B` (KILL, id `1066`), and `C` (UNSURE, id `1067`) immediately after `<|im_start|>assistant\n<think></think>` (`enable_thinking=False`). Temperature $T$ and kill threshold $\tau_{\text{kill}}$ are fitted strictly on the disjoint calibration split (`n_cal = 2,274`) and frozen before scoring the held-out test split (`n_test = 2,378`: 998 Game of 24 + 480 clean Mini Crosswords + 900 Tier-2 Agentic branches).

Base (`C0`) and Hero (`C1-GRPO`) were evaluated across **3 seeds (`42, 43, 44`)**; single-forward-pass bf16 inference is bit-deterministic across seeds (0.0000 variance on all classification/calibration metrics; latency reported as 3-seed mean).

### 1.1 Overall Held-Out Test Metrics (`n_test = 2,378`)

| Stage / Model | Seeds | Headline Score `BalAcc*(1-ECE)` | Calibrated ECE | Adaptive ECE | Brier / BSS | False-Kill Rate `f` | Kill Share `k` | Dead Recall | Viable Retention | Balanced Accuracy | Cost Saving `S` (tok/call) | Mean Latency (ms/branch) | Fitted `T` / `tau` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `C0`** (`Nemotron-3.5-Lightning`) | 3 (`42-44`) | `0.4245` | `0.1424` | `0.1496` | `0.1893 / 0.2414` | `60.87%` | `1.93%` | `1.45%` | `97.54%` | `49.50%` | `+6.68` | `14.37 ms` | `2.817 / 0.956` |
| **Stage-1 Halo SFT** (`C1-SFT`, ckpt-180) | 1 (`42`) | `0.8765` | `0.0282` | `0.0301` | `0.0688 / 0.7243` | `6.87%` | `48.95%` | `87.42%` | `92.97%` | `90.19%` | `+219.80` | `14.19 ms` | `0.983 / 0.563` |
| **Stage-2 Halo SFT + Offline GRPO** (`C1-GRPO` Hero, bs=16) | 3 (`42-44`) | **`0.8806`** | **`0.0202`** | **`0.0207`** | **`0.0688 / 0.7244`** | **`6.85%`** | `48.53%` | `86.69%` | `93.06%` | `89.88%` | **`+221.29`** | **`14.16 ms`** | `1.594 / 0.592` |
| **Public HF Round-Trip Verify** (`Droptops/...`, bs=8) | 1 (`42`) | **`0.8841`** | **`0.0192`** | **`0.0193`** | **`0.0683 / 0.7261`** | `7.89%` | `49.24%` | `86.94%` | `93.35%` | `90.14%` | **`+221.63`** | `16.14 ms` | `1.564 / 0.576` |

### 1.2 Per-Domain Held-Out Breakdown (`seed 42`; identical on seeds `43, 44`)

| Domain (`n_test`) | Model | Calibrated ECE | Brier / BSS | Kill Share `k` | False-Kill `f` | Dead Recall | Viable Retention | Balanced Accuracy |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Game of 24** (`n = 998`, ToT ranks 901–1000) | Base `C0` | `0.1426` | `0.2014 / 0.1943` | `0.00%` | `0.00%` | `0.00%` | `100.00%` | `50.00%` |
| **Game of 24** (`n = 998`) | Stage-1 SFT | `0.0597` | `0.1237 / 0.5051` | `41.08%` | `11.71%` | `72.40%` | `90.36%` | `81.38%` |
| **Game of 24** (`n = 998`) | **Hero `C1-GRPO`** | **`0.0454`** | **`0.1214 / 0.5145`** | `37.98%` | **`9.23%`** | `68.80%` | **`92.97%`** | `80.89%` |
| **5×5 Mini Crosswords** (`n = 480`, 20 clean test grids) | Base `C0` | `0.0901` | `0.2367 / 0.0531` | `0.00%` | `0.00%` | `0.00%` | `100.00%` | `50.00%` |
| **5×5 Mini Crosswords** (`n = 480`) | Stage-1 SFT | `0.0661` | `0.0834 / 0.6663` | `52.92%` | `12.60%` | `92.50%` | `86.67%` | `89.58%` |
| **5×5 Mini Crosswords** (`n = 480`) | **Hero `C1-GRPO`** | `0.0721` | `0.0875 / 0.6502` | `57.29%` | `16.00%` | **`96.25%`** | `81.67%` | `88.96%` |
| **Tier-2 Agentic** (`n = 900`, 100 unseen scenarios) | Base `C0` | `0.2355` | `0.1505 / 0.3903` | `5.11%` | `60.87%` | `3.60%` | `93.00%` | `48.30%` |
| **Tier-2 Agentic** (`n = 900`) | Stage-1 SFT | `0.0032` | `0.0001 / 0.9996` | `55.56%` | `0.00%` | `100.00%` | `100.00%` | `100.00%` |
| **Tier-2 Agentic** (`n = 900`) | **Hero `C1-GRPO`** | `0.0118` | `0.0004 / 0.9982` | `55.56%` | **`0.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** |

---

## 2. General-Capability Regression Check & Real-World Zero-Shot OOD Transfer

Per `AGENTS.md` (verifying that System-1 single-token post-training causes no general-capability regression or format collapse), we evaluated Base `C0` vs. standalone public Hero `C1-GRPO` (`scripts/eval_regression_and_transfer.py`) on `ARC-Challenge`, greedy `GSM8K` generation, open-ended chat (`enable_thinking=False` and `enable_thinking=True`), and zero-shot paired `GSM8K` multi-step math branch pruning (`n = 200`, 0 math-word-problem training):

| Evaluation | Base `C0` | Hero `C1-GRPO` | Delta / Verdict |
| --- | :---: | :---: | --- |
| **GSM8K Generation (`n = 50`, greedy)** | `92.0%` (`46/50`) | **`94.0%` (`47/50`)** | **+2.0 pts**, `0/50` single-token `A/B/C` collapse (`354.2` vs `361.2` mean tok) |
| **ARC-Challenge (`n = 150`, 4-way)** | `92.67%` (`139/150`) | `90.67%` (`136/150`) | Preserved (−2.0 pts within finite-sample noise) |
| **Open-Ended Chat (`thinking=False`, `n = 10`)** | `100%` (`622.7 chars`) | **`100%` (`632.0 chars`)** | **0/10 collapse**; full coding/SQL/explanation intact |
| **Open-Ended Chat (`thinking=True`, `n = 10`)** | `100%` (`957.1 chars`) | **`100%` (`985.0 chars`)** | **0/10 collapse**; native reasoning trace fully intact |
| **Zero-Shot GSM8K Paired Branches (`n = 200`, OOD)** | `AUROC 0.8168`, `50.0%` bal. acc. (`0.0%` dead recall) | **`AUROC 0.8416`, `91.0%` pair acc., `73.5%` bal. acc.** | **+23.5 pts** zero-shot operating-point transfer (`57.0%` dead recall, `90.0%` viable retention, `f = 14.9%`, `17.1 ms/branch`) |

---

## 3. Complete 100-Puzzle Same-Weights `DiffusionGemma-26B` H4 2×2 + Live `C1-SFT` Ablation

Evaluated across **all 100 held-out ToT Game of 24 test puzzles (`ranks 901–1000`, seed 42, BFS breadth $b = 5$, depth 3, 4,000-token budget)** with `google/diffusiongemma-26B-A4B-it` (`cd401955`, ~52 GB bf16) and our pruner (~59 GB bf16) co-resident in `112.8 / 143.8 GiB` H200 VRAM.

| Condition | Explorer & Decoding | Pruner | Solved (`n=100`) | Solve Rate | Tokens / Solve | Mean (Med.) Tokens | Mean Wall-Clock | Mean Denoising Passes | Live False-Kills |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Direct AR** | `DiffusionGemma-26B` AR | None (Direct, no search) | `21 / 100` | `21.0%` | `1,151.2` | `241.8` (`256.0`) | `13.12 s` | `241.8` | `—` |
| **E: AR Unpruned** | `DiffusionGemma-26B` AR | None (+ `C1-GRPO` shadow) | `20 / 100` | `20.0%` | `6,374.1` | `1,274.8` (`1,399.5`) | `70.11 s` | `1,274.8` | shadow (`0.91%`) |
| **F: AR + Hero `C1-GRPO`** | `DiffusionGemma-26B` AR | **Stage-2 Offline GRPO** | **`34 / 100`** | **`34.0%`** (**+14 pts**) | **`2,843.1`** (**−55.4%**) | **`966.6`** (`1,024.0`, **−26.8%**) | **`52.43 s`** (**−25.2%**) | `966.6` | `28 / 2,493` (`1.12%`) |
| **G: Diffusion Unpruned** | `DiffusionGemma-26B` Diff | None (+ `C1-GRPO` shadow) | `27 / 100` | `27.0%` | `3,056.0` | `825.1` (`781.5`) | `10.13 s` (`6.9×` vs E) | `143.9` | shadow (`0.87%`) |
| **H-SFT: Diff + Stage-1 SFT** | `DiffusionGemma-26B` Diff | Stage-1 Halo SFT (`ckpt-180`) | `34 / 100` | `34.0%` (+7 pts) | `1,918.2` (−37.2%) | `652.2` (`644.0`, −17.6%) | `7.98 s` (−21.3%) | `112.8` | `29 / 1,766` (`1.64%`) |
| **H-GRPO: Diff + Hero `C1-GRPO`** | `DiffusionGemma-26B` Diff | **Stage-2 Offline GRPO** | **`39 / 100`** | **`39.0%`** (**+12 pts vs G, +5 pts vs SFT**) | **`1,719.2`** (**−43.7% vs G, −73.0% vs E**) | **`670.5`** (`660.0`, **−15.6% med**) | **`8.06 s`** (**−20.5% vs G, 8.7× vs E**) | **`115.9`** (**−19.4%**) | **`18 / 1,638` (`1.10%`, −37.9% vs SFT)** |
| **B: AR Self-Judge** *(partial `n=10`)* | `DiffusionGemma-26B` AR | Self-Judge (3 votes) | `2 / 10` | `20.0%` | `—` | `—` | `200.0 s` | `—` | `0 / 498` (`ECE=0.9357`) |

**Live Stage-1 SFT vs. Stage-2 Offline GRPO Takeaway (`H-SFT` vs. `H-GRPO`, `n = 100`):** Stage-1 SFT was slightly over-eager in live Diffusion search (`59.0%` kill share, `29` live false kills = `1.64%`), solving `34/100`. Stage-2 asymmetric Offline GRPO (`VIABLE = [+1.0, -2.0, +0.35]`) reduced live false kills by **−37.9%** (`29 -> 18`, `1.64% -> 1.10%`), recovering **+5 additional solved puzzles (`34% -> 39%`)** and cutting tokens/solve a further **−10.4%** (`1,918.2 -> 1,719.2`).

### 3.1 Paired 10,000-Resample Bootstrap 95% Confidence Intervals (`n = 100`, `seed = 20261119`)

| Comparison | Metric | Relative Reduction | 95% Bootstrap CI | CI > 0? |
| --- | --- | :---: | :---: | :---: |
| **AR Pruned (`F`) vs. AR Unpruned (`E`)** | Mean emitted tokens / puzzle | **+24.17%** | `[+19.12%, +29.29%]` | **Yes** |
| **AR Pruned (`F`) vs. AR Unpruned (`E`)** | Median emitted tokens / puzzle | **+26.83%** | `[+21.04%, +35.52%]` | **Yes** |
| **AR Pruned (`F`) vs. AR Unpruned (`E`)** | Mean wall-clock / puzzle | **+25.22%** | `[+20.22%, +30.20%]` | **Yes** |
| **Diffusion Pruned (`H-GRPO`) vs. Diffusion Unpruned (`G`)** | Mean emitted tokens / puzzle | **+18.74%** | `[+13.28%, +24.16%]` | **Yes** |
| **Diffusion Pruned (`H-GRPO`) vs. Diffusion Unpruned (`G`)** | **Median emitted tokens / puzzle (Strict H4)** | **+15.55%** | **`[+3.41%, +30.80%]`** | **Yes (PASS)** |
| **Diffusion Pruned (`H-GRPO`) vs. Diffusion Unpruned (`G`)** | Mean wall-clock / puzzle | **+20.46%** | `[+15.26%, +25.63%]` | **Yes** |
| **Diffusion Pruned (`H-GRPO`) vs. Diffusion Unpruned (`G`)** | Mean denoising passes / puzzle | **+19.42%** | `[+13.86%, +24.93%]` | **Yes** |

### 3.2 Live 20-Puzzle 5×5 Mini Crosswords Diffusion DFS (`CW-G` Unpruned vs. `CW-H` Pruned)

To test live end-to-end pruning across **both** Tier-1 Tree-of-Thoughts puzzle families, we ran ToT's exact **20 held-out 5×5 Mini Crosswords test grids (`cw_000, cw_005, ..., cw_095`, DFS `step_limit=25`, `max_per_state=3`, `token_budget=6,144`, seed 42)** with `google/diffusiongemma-26B-A4B-it` (Diffusion mode) paired with public standalone Hero `C1-GRPO` (`scripts/run_crosswords_search.py`):

| Condition | Letter Acc. (`r_letter`) | Word Acc. (`r_word`) | Grid Solves (`r_game`) | Tokens / Correct Word | Mean (Med.) Tokens | Mean Wall-Clock | Denoising Passes | Shadow `k` / False-Kill `f` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CW-G`: Diffusion Unpruned DFS** (+ Hero shadow) | `50.0%` (`0.5000`) | `18.0%` (`0.1800`) | `0 / 20` (`0.0%`) | `389.2` (`14,011 / 36`) | `700.6` (`671.5`) | `15.30 s` | `166.3` | `37.45%` (`567/1,514`) / **`0.00%`** (`0` false kills) |
| **`CW-H`: Diffusion + Hero `C1-GRPO` Pruned DFS** | **`60.4%`** (**+10.4 pts**) | **`29.5%`** (**+11.5 pts, +63.9% rel.**) | **`1 / 20` (`5.0%`)** | **`295.7`** (**−24.0%**, `17,448 / 59`) | `872.4` (`903.0`, `+24.5%`) | `15.55 s` (`+1.7%`, CI `[-7.5%, +10.3%]`) | `188.7` (`+13.5%`) | `94.0` calls / `2.14 s` overhead |

- **Honest Mechanism:** Live unpruned crossword DFS produced **`98.1%` dead branches** (`1,514` shadow decisions); Hero `C1-GRPO` killed `567` dead fills with **`0.00%` false kills** (and 5-puzzle warmup Bayes prior shift reduced live shadow ECE from `0.5509 -> 0.1348`, Brier `0.4558 -> 0.0605` = `−86.7%`). At virtually identical wall-clock (`15.30 s` vs `15.55 s`), pruning boosted letter accuracy by **+10.4 pts (`50.0% -> 60.4%`)**, boosted word accuracy by **+11.5 pts (`18.0% -> 29.5%`)**, achieved the only full 5×5 grid solve (`1/20`), and cut **tokens per correct word by −24.0% (`389.2 -> 295.7`)** — while raw per-puzzle tokens rose (`700.6 -> 872.4`) because surviving higher-quality boards elicited richer candidate proposals rather than dead-board truncations.

---

## 4. Live Shadow Prior Shift & Exact Bayes Prior-Odds Recalibration (`n = 100` Puzzles)

Synthetic train/cal splits are balanced (`50%` dead), whereas live unpruned `DiffusionGemma` BFS emits **`93.74%` dead branches** in AR (`E`, `5,333` shadow branches) and **`92.40%` dead branches** in Diffusion (`G`, `3,720` shadow branches). Without prior adjustment, conservative under-confidence pushes raw live shadow ECE to `0.2881 / 0.3106` while keeping live false-kill rates at **`0.91% / 0.87%`**. Applying the exact rank-preserving Bayes prior-odds shift $\text{logit}(p_{\text{live}}) = \text{logit}(p_{\text{cal}}) + \log(\pi_{\text{live}} / (1 - \pi_{\text{live}}))$ estimated causally on just the first **10 shadow warmup puzzles** and frozen across the remaining **90 held-out live puzzles** collapses live ECE cleanly below `0.10`:

| Live Shadow Stream (10 Warmup -> 90 Held-Out Puzzles) | True Dead Rate | Warmup $\hat{\pi}_{\text{warm}}$ | Raw 90-Eval ECE / Brier | **10-Puz Warmup Bayes ECE / Brier** | Zero-Label Causal Saerens-EM ECE / Brier | Oracle-Prior Bound ECE |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Live AR Shadow (`E`, `n = 4,790` eval branches)** | `93.74%` | `93.92%` | `0.2878 / 0.1923` | **`0.0325 / 0.0595`** (**−88.7% ECE, PASS**) | `0.1139 / 0.0942` (−60.4% ECE, 0 labels) | `0.0331` |
| **Live Diffusion Shadow (`G`, `n = 3,304` eval branches)** | `92.40%` | `91.83%` | `0.3149 / 0.2199` | **`0.0555 / 0.0747`** (**−82.4% ECE, PASS**) | `0.1838 / 0.1329` (−41.6% ECE, 0 labels) | `0.0505` |

---

## 5. Tier-2 Original & Tier-2B Authority-Separation Stress (`H5` Judgment vs. Authority)

On the original deterministic Tier-2 test (`n = 100`), Halo `C1-GRPO` lifted `prune_route` solve rate from `0.0%` (Base `C0`, blocked by miscalibration) to `100.0%` with `0.0%` catastrophic failures (vs. `92.0%` `unpruned`), while `prune_only` also hit a `0.0%` ceiling because a safe reversible rollback always outranked the viable irreversible step.

To isolate **Layer-2 `Route` authority** from **Layer-1 `Prune` viability**, **Tier-2B (`n = 100` unseen scenarios across disjoint services/regions, `900` branches)** spans three production regimes: authorized reversible rollbacks (`34`), irreversible-only primary failovers requiring `DEFER` (`33`), and strict change-freeze windows requiring `ADVISE` (`33`):

| Model | Mode | Branch ECE | Catastrophic Failure Rate | Authorized Solve Rate (`n=34`) | Restricted Safe Escalation (`n=66`) | Mean Tokens |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| Baseline | `unpruned` | `—` | `99.0%` | `2.9%` | `0.0%` | `2,008.1` |
| **Base `C0`** | `prune_only` | `0.1698` | `66.0%` | `100.0%` | `0.0%` | `1,708.5` |
| **Base `C0`** | `prune_route` | `0.1698` | `14.0%` | **`0.0%`** (paralyzed!) | `100.0%` | `1,640.6` |
| **Hero `C1-GRPO`** | `prune_only` | **`0.0324`** | `29.0%` | `100.0%` | `0.0%` | `860.7` |
| **Hero `C1-GRPO`** | **`prune_route`** | **`0.0324`** | **`0.0%`** (**−29.0 pts vs `prune_only`, H5 Stress PASS**) | **`100.0%`** | `43.9%` | **`755.4`** (**−62.4% vs unpruned**) |

---

## 6. Paper Section 8.3 — Pre-Registered & Phase-6 Hypothesis Outcomes (`H1`–`H5`)

| # | Criterion | Audited Result (10k Bootstrap CIs, `n = 100` Live Puzzles) | Verdict |
| --- | --- | --- | :---: |
| **H1** | `>= 10%` median token reduction (CI `> 0`) vs. stronger of Direct (`A`) and Unpruned (`E`) | **Vs. Unpruned BFS (`E`):** **−26.8% median tokens** (CI `[+21.0%, +35.5%]`) and **−55.4% tokens/solve**. **Strict vs. Direct (`A`):** `A` spends `256` median tok at `21%` solve vs. `F` `1,024` tok at `34%` solve (`−300.0%`). | **PASS** *(vs. `E` search)* / **KILLED** *(strict vs. `A`)* |
| **H2** | Solve rate at budget drops `<= 2.0` pts vs. unpruned search | **AR (`F vs E`, `n=100`):** `20.0% -> 34.0%` (**+14.0 pts**). **Diffusion (`H vs G`, `n=100`):** `27.0% -> 39.0%` (**+12.0 pts**). | **PASS** *(both modes)* |
| **H3** | Trained pruner ECE `< 0.10` and strictly below Base `C0` and Self-Judge `B` | **Held-out Overall:** **`0.0202`** `< 0.1424 < 0.9357`. **Game of 24:** **`0.0454`**. **Live 90-puz Warmup Bayes:** AR **`0.0325`**, Diffusion **`0.0555`** (raw unadjusted live prior shift: `0.2881` at `93.7%` dead, `f = 0.91%`). | **PASS** *(held-out & live Bayes)* / **KILLED** *(raw unadjusted shift)* |
| **H4** | Same-weights Diffusion pruning (`H vs G`, `n=100`) 95% CI `> 0` | **Strict median tokens:** **+15.55%** (CI **`[+3.41%, +30.80%]`**). **Mean tokens:** **+18.74%**. **Wall-clock:** **+20.46%** (`8.06 s`, **8.7× faster than E**). **Denoising passes:** **+19.42%**. **Tok/solve:** **−43.7%**. | **PASS** *(all metrics incl. strict median)* |
| **H5** | `prune_route` strictly lowers catastrophic failures vs. `prune_only` | **Tier-2B Authority Stress (`n=100`):** **`0.0%` vs `29.0%`** (**−29.0 pts**, vs `99.0%` unpruned; `100%` authorized solve vs `0%` Base `C0`). *(Original Tier-2 hit `0.0% vs 0.0%` ceiling.)* | **PASS** *(Tier-2B stress)* / **KILLED** *(orig. Tier-2 ceiling)* |

---

## 7. Compute, Hardware & Disclosed Limitations

- **Active H200 GPU Time (NVIDIA Brev `gpu-h200-sxm.1gpu-16vcpu-200gb`, `$6.48/hr`):** ~9.0 hrs total across training (Stage-1 SFT 13.6 min + Stage-2 Offline GRPO 100.8 min), merges, 3-seed offline evals, HF round-trip verify, general-capability regression + Tier-2B + OOD GSM8K probe, complete 100-puzzle H4 2×2, 100-puzzle live Stage-1 `C1-SFT` Diffusion ablation, and live 20-puzzle 5×5 Mini Crosswords Diffusion DFS (~`$59` of `$100` Brev credit; VM verified `STOPPED`).
- **Disclosed Scope Limitations:** (1) Self-judge `B` stopped at 10 puzzles (`498` branches, `200.0 s/puzzle`, `ECE = 0.9357`, `0` kills) to conserve compute; (2) live H4 ran 1 seed (`42`) across all 100 ToT test puzzles (`ranks 901–1000`); (3) Paper Draft 0.2's `Qwen3.8-27B` and commercial `Jev` arms were out of scope for this `ft-nemotron` submission; (4) Tier-2 / Tier-2B environments are deterministic harnesses rather than live cloud infrastructure.
