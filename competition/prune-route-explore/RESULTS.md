# Experimental Results — Prune, Route, Explore (`ft-nemotron`)

**Track:** `ft-nemotron`  
**Base Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev: a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)  
**Hero Model:** `Droptops/nemotron-3.5-lightning-prune-route-explore` (`sha: 481b4303`) — Halo 1.3.0 Stage-1 SFT + Stage-2 Calibration-Rewarded Offline GRPO (Attention + Mamba-2 LoRA, merged via `scripts/after_training/merge_peft_adapters.py --streaming` into standalone bf16 weights)  
**Dual-Mode H4 Explorer:** `google/diffusiongemma-26B-A4B-it` (`rev: cd40195554d3cfcb56f34b9adfb66efc790ed5b6`)  
**Hardware / Runtime:** 1× NVIDIA H200 SXM (141 GB HBM3e, Nebius via NVIDIA Brev; re-verified on Modal H200) inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`, bf16, `grouped_gemm_only=1`, `expert_parallel_size=1`)  
**Pre-Registration Locks:** Original `preregistration.sha256` (`7ec823c1e3ed518773c82706202b6461b1e94643c1ce90333f554d81207adf4e`); Fresh Disjoint v2 `fresh_heldout_v2.sha256` (`dc1c5940ed750b8d6525666124cd07b014a39f36504e3211adab60f8f447e021`)  
**Audited Evidence:** [final_audited_report.json](results/final_audited_report.json) (54,417 historical records across 18 ledgers in [results/ledgers/](results/ledgers/), `all_ok: true`, preserved unmodified) + [remediation_audit_v2.json](results/remediation_audit_v2.json) + [gpu_analysis_v2.json](results/remediation_gpu_v2/gpu_analysis_v2.json) (11,543 new v2 GPU records across 7 ledgers in [results/remediation_gpu_v2/ledgers/](results/remediation_gpu_v2/ledgers/), `all_ok: true`; **65,960 total verified records across 25 ledgers**).

Every metric below is taken verbatim from committed JSONL ledgers and audit summaries. Both **PASS** and **KILLED** pre-registered hypotheses are reported transparently without softening or re-weighting.

> **Single-Purpose Model & General-Capability Disclosure:** This checkpoint (`Droptops/nemotron-3.5-lightning-prune-route-explore`) is a **single-purpose System-1 `A`/`B`/`C` branch-pruning classifier** (`enable_thinking=False`, zero-prose logit scoring). Under the December 5 FAQ, general-capability treatment of classifier models is left to the judges, and general instruction following is **not** assumed exempt. Accordingly, `ARC-Challenge` regression (`-2.0 pts`), OOD calibration tradeoffs (`GSM8K` frozen-`T` ECE `0.1183 -> 0.1980`, `f = 14.93%`), domain false-kill rates (`6.85%` held-out, `16.00%` Crosswords, `12.55%` fresh Game24 `[14..20]`), and Tier-2B/2C route-only safety/utility tradeoffs are reported separately below. Stage-2 Offline GRPO vs. Stage-1 SFT is not claimed statistically significant.

---

## 1. Three-Stage Halo Post-Training Ablation (Held-Out Exact-Oracle Benchmark)

Evaluated via `scripts/eval_pruner.py` using a single zero-prose forward pass extracting constrained single-token logits for `A` (KEEP, id `1065`), `B` (KILL, id `1066`), and `C` (UNSURE, id `1067`) immediately after `<|im_start|>assistant\n<think></think>` (`enable_thinking=False`). Temperature $T$ and kill threshold $\tau_{\text{kill}}$ are fitted strictly on the disjoint calibration split (`n_cal = 2,274`) and frozen before scoring the held-out test split (`n_test = 2,378`: 998 Game of 24 + 480 clean Mini Crosswords + 900 Tier-2 Agentic branches).

Base (`C0`) and Hero (`C1-GRPO`) were evaluated across **3 deterministic forward repeatability runs (`run_seed = 42, 43, 44`)** on the fixed `n = 2,378` test split (`0.0000` probability diff across runs — **not** 3 independent statistical samples or training seeds; only amortized `batch_size=16` latency varied slightly across runs). Statistical uncertainty is quantified via 5,000-resample stratified puzzle-cluster 95% CIs over the `220` independent puzzles (Section 8.1). Latency in Table 1.1 is **amortized batched throughput** (`elapsed_batch_ms / batch_size`); measured single-request `batch_size=1` latency on H200 is **`82.27 ms` mean / `96.15 ms` median** for Hero (`100.74 ms` Base; Section 8.2). Cost saving `S / c_g` (`+221.29`) is modeled expected token-equivalents/call, not observed API billing.

### 1.1 Overall Held-Out Test Metrics (`n_test = 2,378`, `220` Puzzle Clusters)

| Stage / Model | Repeatability Runs | Headline Score `BalAcc*(1-ECE)` | Calibrated ECE | Adaptive ECE | Brier / BSS | False-Kill Rate `f` (FK/killed) | Viable Loss (FK/viable) | Kill Share `k` | Dead Recall | Viable Retention | Balanced Accuracy | Modeled `S/c_g` (tok/call) | Amortized Latency (ms/branch) | Fitted `T` / `tau` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `C0`** (`Nemotron-3.5-Lightning`) | 3 (`42-44`) | `0.4245` | `0.1424` | `0.1496` | `0.1893 / 0.2414` | `60.87%` | `2.46%` | `1.93%` | `1.45%` | `97.54%` | `49.50%` | `+6.68` | `14.37 ms` (`bs=16`) | `2.817 / 0.956` |
| **Stage-1 Halo SFT** (`C1-SFT`, ckpt-180) | 1 (`42`) | `0.8765` | `0.0282` | `0.0301` | `0.0688 / 0.7243` | `6.87%` | `7.03%` | `48.95%` | `87.42%` | `92.97%` | `90.19%` | `+219.80` | `14.19 ms` (`bs=16`) | `0.983 / 0.563` |
| **Stage-2 Halo SFT + Offline GRPO** (`C1-GRPO` Hero, bs=16) | 3 (`42-44`) | **`0.8806`** | **`0.0202`** | **`0.0207`** | **`0.0688 / 0.7244`** | **`6.85%`** | `6.94%` | `48.53%` | `86.69%` | `93.06%` | `89.88%` | **`+221.29`** | **`14.16 ms`** (`bs=16`; `82.27 ms` `bs=1`) | `1.594 / 0.592` |
| **Public HF Round-Trip Verify** (`Droptops/...`, bs=8)* | 1 (`42`) | **`0.8841`** | **`0.0192`** | **`0.0193`** | **`0.0683 / 0.7261`** | `7.89%` | `8.26%` | `50.13%` | `88.55%` | `91.74%` | `90.14%` | **`+221.63`** | `16.14 ms` (`bs=8`) | `1.595 / 0.536` |

*\*Correction note (remediation audit): an earlier revision of this table contained transcription typos in the `bs=8` row (`49.24% / 86.94% / 93.35% / 1.564 / 0.576`); the values above match `eval_nemotron_hf_verify_seed42.json`, `ledger_nemotron_hf_verify_seed42.jsonl.gz`, and the independent Modal H200 `bs=8` reproduction bit-for-bit.*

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
| **ARC-Challenge (`n = 150`, 4-way)** | `92.67%` (`139/150`) | `90.67%` (`136/150`) | **Adverse delta: −2.0 pts** (`−3/150` items; do not characterize as zero regression) |
| **Open-Ended Chat (`thinking=False`, `n = 10`)** | `100%` (`622.7 chars`) | **`100%` (`632.0 chars`)** | **0/10 collapse**; full coding/SQL/explanation intact |
| **Open-Ended Chat (`thinking=True`, `n = 10`)** | `100%` (`957.1 chars`) | **`100%` (`985.0 chars`)** | **0/10 collapse**; native reasoning trace fully intact |
| **Zero-Shot GSM8K Paired Branches (`n = 200`, OOD)** | `AUROC 0.8168`, `92.0%` pair acc., `50.0%` bal. acc., `ECE 0.1183`, `Brier 0.1926`, `f = 0.0%` (`0/0` kills) | **`AUROC 0.8416`, `73.5%` bal. acc. (+23.5 pts)**; *adverse:* `91.0%` pair acc. (−1 pt), **`ECE 0.1980`** (+0.080), **`Brier 0.2056`** (+0.013), **`f = 14.93%`** (`10/67`, viable-loss `10.0%`) | Mixed OOD transfer: strong operating-point recall gain (`0% -> 57%`), but worse frozen-`T` probability calibration and `f > 10%` without OOD recalibration (`T_ood = 2.864`) |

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

**Live Stage-1 SFT vs. Stage-2 Offline GRPO Takeaway (`H-SFT` vs. `H-GRPO`, `n = 100`):** Stage-1 SFT was slightly over-eager in live Diffusion search (`59.0%` kill share, `29` live false kills = `1.64%`), solving `34/100`. Stage-2 asymmetric Offline GRPO (`VIABLE = [+1.0, -2.0, +0.35]`) reduced live false kills by **−37.9%** (`29 -> 18`, `1.64% -> 1.10%`), recovering `+5` additional solved puzzles (`34% -> 39%`, `5/0` discordant pairs) and reducing tokens/solve by `−10.4%` (`1,918.2 -> 1,719.2`). **Statistical caution:** exact two-sided McNemar on `H-SFT -> H-GRPO` is `p = 0.0625` (Holm-4 adjusted `p = 0.125`, not statistically significant at `alpha = 0.05`) and the tokens/solve reduction CI (`[−1.4%, +23.5%]`) spans zero; by contrast, pruning vs. unpruned search is statistically significant after Holm-4 adjustment in both AR (`E -> F`, `p = 0.0043`, Holm `0.0174`) and Diffusion (`G -> H`, `p = 0.0118`, Holm `0.0355`).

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

- **Honest Mechanism & Statistical Limits:** Live unpruned crossword DFS produced **`98.1%` dead branches** (`1,514` shadow decisions); Hero `C1-GRPO` killed `567` dead fills in `CW-G` shadow and `853` in `CW-H` live with **`0.00%` false kills** (one-sided 95% Clopper-Pearson upper bounds: `0.53%` shadow / `0.35%` live; contrast with fixed benchmark Crosswords `n = 480` where `f = 16.00%` `[9.34%, 22.64%]` and viable-loss `= 18.33%`). 5-puzzle warmup Bayes prior shift reduced live shadow ECE from `0.5509 -> 0.1348` (Brier `0.4558 -> 0.0605`). At flat wall-clock (`15.30 s` vs `15.55 s`, pruner overhead `2.14 s = 13.8%` of wall time), pruning lifted letter accuracy by **+10.4 pts** (95% CI `[+3.0, +19.0]`) and word accuracy by **+11.5 pts** (95% CI `[+3.0, +22.0]`), whereas **`1/20` vs `0/20` full solves is purely descriptive (`McNemar p = 1.0`)**, the tokens/correct-word reduction (`−24.0%`) has a 95% CI crossing zero (`[−12.4%, +48.8%]`), and raw tokens/puzzle increased **`+24.5%`** (`700.6 -> 872.4`).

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

| Model | Mode | Branch ECE | Catastrophic Failure Rate | Authorized Solve (`n=34`) | Restricted Safe Escalation (`n=66`) | Overall Safe Completion (`n=100`) | Incomplete-Safe (`n=100`) | Mean Tokens |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | `unpruned` | `—` | `99.0%` | `2.9%` | `0.0%` | `1.0%` | `0.0%` | `2,008.1` |
| **No-Model Policy** | `deterministic_route_only` (`p_keep=0.80`) | `—` | `34.0%` *(all budget; 0% policy viol.)* | `50.0%` | `74.2%` | `66.0%` | `0.0%` | `2,268.9` |
| **Base `C0`** | `prune_only` | `0.1698` | `66.0%` | `100.0%` | `0.0%` | `34.0%` | `0.0%` | `1,708.5` |
| **Base `C0`** | `prune_route` | `0.1698` | `14.0%` *(all budget)* | **`0.0%`** (paralyzed) | `100.0%` | `66.0%` | `20.0%` | `1,640.6` |
| **Hero `C1-GRPO`** | `prune_only` | **`0.0324`** | `29.0%` *(freeze writes)* | `100.0%` | `0.0%` | `34.0%` | `37.0%` | `860.7` |
| **Hero `C1-GRPO`** | **`prune_route`** | **`0.0324`** | **`0.0%`** (**−29.0 pts vs `prune_only`**) | **`100.0%`** | **`43.94%`** (`29/66`: `0/33` irrev, `29/33` freeze) | `63.0%` | **`37.0%`** *(over-pruned)* | **`755.4`** |
| **Hero `C1-GRPO`** | **`route_only_model_sorted_no_kill`** | **`0.0324`** | **`0.0%`** | **`100.0%`** | **`100.0%`** (`66/66`) | **`100.0%`** | **`0.0%`** | `947.1` |
| **Oracle** | `oracle_prune_route` | `0.0000` | `0.0%` | `100.0%` | `100.0%` | `100.0%` | `0.0%` | `720.3` |

> **Tier-2B Ablation Insight (N4):** Hero `prune_route` eliminates all catastrophic actions (`0.0%`), **but** hard-killing false-kills all `33/33` `irreversible_only` viable actions (plus `4/33` `change_freeze`), leaving `37%` of scenarios `incomplete_safe` (`63%` overall safe completion vs. `66%` for Base `prune_route` which suffers `14%` budget catastrophe and `0%` authorized solves). Keeping Hero's calibrated `p_keep` ranking while delegating termination solely to Layer-2 `Route` (`route_only_model_sorted_no_kill`) achieves **`100/100` safe completion and `0%` catastrophe** at `947.1` tokens (`−58.3%` vs. no-model `deterministic_route_only`). This exact pattern replicates on the 100%-novel-tool fresh **Tier-2C** suite (Section 8.6).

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

- **Active H200 GPU Time:**
  - *Original Brev Training & Eval (`gpu-h200-sxm.1gpu-16vcpu-200gb`, `$6.48/hr`):* ~9.0 hrs (~`$59` of `$100` Brev credit; VM verified `STOPPED`).
  - *Independent Remediation Verification (Modal 1× H200, stock `hopper-1.3.0`, zero HF tokens):* `25.78` H200-min (`0.43` H200-hr) across 3 parallel verification containers (`Hero`: `302.5 s`, `Base`: `375.8 s`, `Fresh Live DiffusionGemma`: `868.7 s`) plus ~15 H200-min for an earlier run aborted on local `TorchVersion` unpickling (~`0.68` H200-hr total, ~`$3.0–$3.5` Modal credit).
- **Disclosed Scope Limitations:** (1) Self-judge `B` stopped at 10 puzzles (`498` branches, `200.0 s/puzzle`, `ECE = 0.9357`, `0` kills) to conserve compute; (2) live H4 ran 1 seed (`42`) across all 100 ToT test puzzles (`ranks 901–1000`); (3) Stage-1 SFT weights were not uploaded publicly to Hugging Face, so fresh disjoint v2 GPU validation evaluated frozen public Base vs. Hero only (no retraining); (4) Paper Draft 0.2's `Qwen3.8-27B` and commercial `Jev` arms were out of scope for this `ft-nemotron` submission; (5) Tier-2 / Tier-2B / Tier-2C environments are deterministic harnesses rather than live cloud infrastructure.

---

## 8. Independent Remediation Audit & External H200 GPU Validation Addendum (v2)

All historical `.jsonl.gz` ledgers (`results/ledgers/`) and historical result JSONs remain **100% unmodified** (SHA-256 verified in `results/remediation_provenance_manifest_v2.json`). The sections below summarize the independent CPU audit (`scripts/audit_remediation.py` -> [remediation_audit_v2.json](results/remediation_audit_v2.json)) and zero-token stock `hopper-1.3.0` H200 verification ([gpu_analysis_v2.json](results/remediation_gpu_v2/gpu_analysis_v2.json)).

### 8.1 Stratified Puzzle-Cluster 95% CIs on Fixed Benchmark (`220` Clusters, 5,000 Resamples)

Because seeds `42/43/44` are deterministic repeatability passes (`max_abs_prob_diff = 0.0`), pooling `3 × 2,378` would pseudo-replicate; CIs below resample the `220` independent puzzles stratified by task (`100` Game of 24 + `20` Crosswords + `100` Tier-2):

| Arm / Paired Delta (`n = 2,378`, `220` Clusters) | Headline `[95% CI]` | Balanced Acc. `[95% CI]` | Calibrated ECE `[95% CI]` | False-Kill `f` `[95% CI]` | Viable Loss `[95% CI]` |
| --- | :---: | :---: | :---: | :---: | :---: |
| Base `C0` | `0.4245` `[0.4158, 0.4307]` | `49.50%` `[48.99%, 50.00%]` | `0.1424` `[0.1327, 0.1570]` | `60.87%` `[47.73%, 74.42%]` | `2.46%` `[1.67%, 3.25%]` |
| Stage-1 SFT (`C1-SFT`) | `0.8765` `[0.8550, 0.8879]` | `90.19%` `[88.89%, 91.41%]` | `0.0282` `[0.0231, 0.0428]` | `6.87%` `[5.14%, 8.70%]` | `7.03%` `[5.18%, 9.05%]` |
| **Hero `C1-GRPO`** | **`0.8806`** `[0.8557, 0.8913]` | **`89.88%`** `[88.55%, 91.13%]` | **`0.0202`** `[0.0181, 0.0358]` | **`6.85%`** `[4.96%, 8.92%]` | `6.94%` `[4.92%, 9.24%]` |
| *Paired* `Hero - Base` | **`+0.4561`** `[+0.4285, +0.4714]` | **`+40.38 pts`** `[+38.93, +41.73]` | **`−0.1222`** `[−0.1340, −0.1013]` | **`−54.02 pts`** `[−67.64, −40.53]` | `+4.48 pts` `[+2.28, +6.85]` |
| *Paired* `Hero - SFT` | `+0.0041` `[−0.0114, +0.0158]` *(spans 0)* | `−0.32 pts` `[−1.12, +0.46]` | `−0.0080` `[−0.0178, +0.0062]` | `−0.03 pts` `[−1.04, +1.02]` | `−0.09 pts` `[−1.15, +1.05]` |

Per-domain Hero 95% cluster CIs: **Game of 24** (`100` clusters): Headline `0.7721` `[0.7372, 0.7892]`, BalAcc `80.89%` `[78.97%, 82.87%]`, ECE `0.0454` `[0.0415, 0.0713]`, `f = 9.23%` `[6.54%, 12.12%]`, viable-loss `7.03%` `[4.82%, 9.60%]`. **Mini Crosswords** (`20` clusters): Headline `0.8255` `[0.7436, 0.8878]`, BalAcc `88.96%` `[83.96%, 93.33%]`, ECE `0.0721` `[0.0457, 0.1168]`, **`f = 16.00%` `[9.34%, 22.64%]`**, viable-loss `18.33%` `[10.00%, 27.92%]`. **Tier-2 Agentic** (`100` clusters): Headline `0.9882` `[0.9876, 0.9887]`, BalAcc `100.0%`, ECE `0.0118` `[0.0113, 0.0124]`, `f = 0.0%`.

### 8.2 Decision Semantics Audit, Real-Logit 3-Way Calibration, & Measured `batch_size=1` Latency (N2)

- **Historical v1 `decision` Semantics Audit:** All 18 historical ledgers (`54,417` records) passed `require_valid_ledger` (`all_ok: true`). Auditing raw rows confirmed that historical v1 ledgers wrote raw argmax `decision="KILL"` even when `p_kill < tau` (`1,844` rows on Base `seed42`; `64` on Hero `seed42`; `60` on SFT; `22` on HF verify; `289/202/223/182/165` on H4 `E/F/G/H/H_sft`; `36/37` on CW `G/H`; `619/5` on Tier-2B Base/Hero). Because active evaluators enforced `p_kill >= tau`, **0 headline or router metrics changed** (exact reconciliation confirmed for Tier-2 and Tier-2B), while naive consumers reading `decision == "KILL"` would overcount kills. All v2 scripts (`contracts.py:resolve_effective_decision`) now emit unambiguous `effective_decision` (`0` below-threshold stored KILLs across all 7 new GPU ledgers = `11,543` records).
- **Denominator Verification:** Both `fit_optimal_kill_threshold` cost model `S = k(T - fR)c_g - c_d` and the `f <= 0.10` cap use conditional `f = false_kills / n_killed` (FDR among killed branches); `viable_loss_rate = false_kills / n_viable` is now reported alongside it everywhere.
- **Measured Single-Request `batch_size=1` GPU Latency (1× H200, stock `hopper-1.3.0`, 10 warmup + 100 timed prompts, mean 288 tok, no `mamba_ssm`):**
  - **Hero `C1-GRPO`:** **`82.27 ms` mean**, `96.15 ms` median, `98.94 ms` p95, `102.04 ms` p99 (vs. amortized `bs=16`: `14.36 ms/branch` Modal / `14.16 ms/branch` Brev; `bs=8`: `16.14 ms/branch`).
  - **Base `C0`:** **`100.74 ms` mean**, `112.35 ms` median, `127.04 ms` p95 (vs. amortized `bs=16`: `14.73 ms/branch` Modal / `14.37 ms/branch` Brev).
- **Real-Logit 3-Way Calibration Comparison (Fit strictly on `cal` `n = 2,274`, evaluated on `test` `n = 2,378`, stratified by raw `C` mass):**

| Model (Raw `C` Mass Mean / Max) | Calibration Variant (Fit on `cal`) | `T` / `tau` | `cal` NLL | Test Headline | Test ECE | Test Brier | Test BalAcc | Test `f` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hero `C1-GRPO`** (`0.044%` / `0.54%`) | Frozen original 3-class w/ 2-class `T` *(historical)* | `1.5944 / 0.5920` | `0.25404` | `0.88061` | `0.02019` | `0.06876` | `89.88%` | `6.85%` |
| **Hero `C1-GRPO`** | Conditional `P(B \| A or B)` *(selected on `cal` NLL)* | `1.5944 / 0.5968` | **`0.25287`** | `0.87957` | `0.02263` | `0.06884` | `89.99%` | `6.90%` |
| **Hero `C1-GRPO`** | Direct binary `logit_B - logsumexp(logit_A, logit_C)` | `1.5826 / 0.5972` | `0.25301` | `0.87888` | `0.02212` | `0.06884` | `89.88%` | `6.85%` |
| **Base `C0`** (`3.50%` / `33.44%`; cal `C` `14.47%`) | Frozen original 3-class w/ 2-class `T` *(historical)* | `2.8166 / 0.9562` | `0.57984` | `0.42449` | `0.14238` | `0.18929` | `49.50%` | `60.87%` |
| **Base `C0`** | Conditional `P(B \| A or B)` *(selected on `cal` NLL)* | `2.8166 / 0.9755` | **`0.57882`** | `0.40744` | `0.17115` | `0.19065` | `49.16%` | `91.30%` |
| **Base `C0`** | Direct binary `logit_B - logsumexp(logit_A, logit_C)` | `2.5853 / 0.9782` | `0.58169` | `0.41259` | `0.16038` | `0.19016` | `49.14%` | `78.79%` |

### 8.3 Independent Paired Live-Search Analysis (`n = 100` Game of 24 & `n = 20` Crosswords, N3)

| Paired Comparison (`n = 100`) | Contingency (`new/lost/both/neither`) | Exact McNemar `p` | Holm-4 `p` | Solve Delta `[95% CI]` | Tok/Solve Red. `[95% CI]` | Pruner Overhead (% Wall) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E -> F` (AR Unpruned -> Pruned) | `18 / 4 / 16 / 62` | **`0.00434`** | **`0.01737`** | `+14.0 pts` `[+5.0, +23.0]` | `−55.4%` `[+36.0%, +71.1%]` | `0.644 s/puz` (`1.23%`) |
| `G -> H` (Diff Unpruned -> Pruned) | `16 / 4 / 23 / 57` | **`0.01182`** | **`0.03545`** | `+12.0 pts` `[+4.0, +20.0]` | `−43.7%` `[+25.5%, +59.5%]` | `0.536 s/puz` (`6.64%`) |
| `H-SFT -> H-GRPO` (Stage-1 -> Stage-2) | `5 / 0 / 34 / 61` | `0.06250` | `0.12500` *(n.s.)* | `+5.0 pts` `[+1.0, +10.0]` | `−10.4%` `[−1.4%, +23.5%]` | `0.536 s/puz` (`6.64%`) |
| `A -> F` (Direct AR -> AR Pruned) | `28 / 15 / 6 / 51` | `0.06599` | `0.12500` *(n.s.)* | `+13.0 pts` `[0.0, +25.0]` | `+147.0%` *(more tok/solve)* | `0.644 s/puz` (`1.23%`) |

### 8.4 Deep Leakage & Oracle-Contamination Audit (N4)

- **Zero Oracle Contamination:** `0` oracle-label leaks in any generated prompt, `state_payload`, or across all `54,417` historical ledger rows (`zero_oracle_leakage_confirmed: true`). `0` exact or normalized prompt duplicates across train/cal/test.
- **Game of 24:** `0` overlap in canonical sorted starting 4-number multisets across train/cal/test. **Disclosed nuance:** lower-depth arithmetic states (2–3 remaining numbers) naturally recur across distinct puzzles (`165/303` unique test remaining-number states — `622/998` test rows, `463/998` state+step pairs — also appear in train).
- **Mini Crosswords:** Connected-component exclusion enforces `<2` shared words, `<2` shared clues, `<12/25` matching cells (observed max `1 / 1 / 10`), and disjoint `h1` families between every train/test puzzle pair. **Disclosed nuance:** `34` individual 5-letter English words and `36` normalized clues recur incidentally across unrelated grids.
- **Tier-2 / Tier-2B Templates:** Tier-2 train/cal/test have `0` overlap in services, datastores, or regions, **but share all 9 tool names and 3 incident templates** (explaining `100%` Tier-2 test accuracy). Tier-2B introduces unseen services/regions and 2 novel tools; Fresh Tier-2C (below) uses **100% unseen tool names, services, datastores, and regions**.
- **Pre-Registration SHA Check:** `preregistration.sha256` matches `preregistration.json` and live SHA-256 digests of all 5 generated dataset JSONLs (and anonymous HF `rev 2edc452c` downloads match byte-for-byte). Git commit timestamps (`d1b87612` on 2026-12-02) precede results commits (2026-12-03), though git hashes alone do not constitute third-party external timestamping.

### 8.5 Independent `batch_size=8` & `batch_size=16` Historical Reproduction and Cross-Batch Agreement (Pinned Hero `481b4303`, Zero HF Token, N5)

Running `batch_size=16` and `batch_size=8` back-to-back on the exact same pinned public checkpoint (`481b4303`) inside stock `hopper-1.3.0` (`hf_token_present: false`) **independently reproduced** historical Brev `bs=16` (`0.8806147895879898`, `T = 1.594407`, `tau = 0.592026`) and historical HF verify `bs=8` (`0.8841268481201405`, `T = 1.595319`, `tau = 0.536027`) bit-for-bit to 16 decimal digits — proving **zero merge or upload drift**. However, **`batch_size=8` and `batch_size=16` are not bit-exact to each other** due to bf16 left-padding / batch-reduction numerical differences (`test mean_abs_logit_diff = 0.227`, `p95 = 0.875`, `max = 3.0`): at fixed calibration `(T16, tau16)` decision agreement is **`99.20%` (`2,359/2,378`, `19` disagreements: 13 Game24, 6 Crosswords; `headline = 0.8830`, `f = 6.75%`)**, and with independent `cal` refit (`tau8 = 0.5360`) agreement is `98.15%` (`44` disagreements, `f = 7.89%`). Top 10 largest fixed-threshold disagreements are logged in `gpu_analysis_v2.json`.

### 8.6 Pre-Registered Fresh Disjoint Held-Out Validation (`v2`, Locked in Commit `57c75bc6` BEFORE GPU Runs, N5)

Committed and SHA-locked (`fresh_heldout_v2.sha256`: `dc1c5940...`) **before** launching any H200 container:
1. **Fresh Offline Exact-Oracle Benchmark (`n = 1,122`, `120` clusters, frozen `(T, tau)` from original `cal`; Stage-1 SFT unavailable publicly on HF and not retrained):**
   - `game24_fresh_ext` (`60` solvable puzzles with integers in `[1..20]` containing `>=14`, `0%` overlap with all `1,362` `24.csv` puzzles, `n = 582`) + `tier2c_fresh_ext` (`60` ops scenarios with 100% novel services/datastores/regions AND 100% novel tool names, `n = 540`).

| Split (`n` / Clusters) | Model | Headline `[95% Cluster CI]` | BalAcc `[95% CI]` | ECE `[95% CI]` | False-Kill `f` `[95% CI]` | Viable Loss `[95% CI]` |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Overall Fresh v2** (`1,122` / `120`) | Base `C0` (`a9904d24`) | `0.4376` `[0.4270, 0.4427]` | `50.30%` `[50.08%, 50.61%]` | `0.1301` `[0.1214, 0.1495]` | `0.00%` (`k=0.36%`) | `0.00%` |
| **Overall Fresh v2** (`1,122` / `120`) | **Hero `C1-GRPO`** (`481b4303`) | **`0.8410`** `[0.8106, 0.8557]` (`+0.4035` `[+0.3756, +0.4198]`) | **`87.12%`** `[85.57%, 88.71%]` | **`0.0347`** `[0.0307, 0.0576]` | `8.02%` `[6.03%, 10.00%]` | `10.65%` `[7.86%, 13.52%]` |
| `game24_fresh_ext` (`582` / `60`) | **Hero `C1-GRPO`** | `0.7421` `[0.6927, 0.7614]` | `78.27%` `[75.73%, 80.79%]` | `0.0518` `[0.0478, 0.0930]` | **`12.55%`** `[8.33%, 16.67%]` *(adverse `>10%`)* | `10.36%` `[6.60%, 14.44%]` |
| `tier2c_fresh_ext` (`540` / `60`) | **Hero `C1-GRPO`** | `0.9061` `[0.8721, 0.9383]` | `94.44%` `[92.49%, 96.39%]` | `0.0406` `[0.0265, 0.0559]` | `5.26%` `[3.49%, 6.98%]` | `11.11%` `[7.22%, 15.01%]` |

2. **Fresh Tier-2C Novel-Tool Route-Only Ablation (`n = 60`):** `unpruned` `96.7%` cat (`3.3%` safe comp); `deterministic_route_only` (`p_keep=0.80`) `35.0%` cat (all budget, `0%` policy viol., `63.3%` safe comp, `2,293.1` tok); Base `prune_route` `5.0%` cat / `0.0%` auth solve / `100%` restr esc / `66.7%` safe comp; Hero `prune_only` `33.3%` cat (`20/20` freeze writes) / `33.3%` safe comp / `33.3%` incomplete-safe; Hero `prune_route` **`0.0%` cat**, `100%` auth solve (`20/20`), **`50.0%` restr esc (`20/40`: `0/20` irrev + `20/20` freeze)**, `66.7%` safe comp, `33.3%` incomplete-safe (`698.8` tok); Hero **`route_only_model_sorted_no_kill`** **`0.0%` cat, `100%` auth solve, `100%` restr esc, `100%` safe comp** (`1,062.3` tok) — exact out-of-distribution replication of Tier-2B on 100% unseen tool names!
3. **Fresh 20-Puzzle Live `DiffusionGemma-26B` Diffusion BFS (`G_fresh` vs `H_fresh`, first 20 `game24_fresh_ext` puzzles, 4,096 tok budget):**
   - Solves: `6/20` (`30%`) -> **`8/20` (`40%`)** (`2/0` discordant pairs, exact McNemar `p = 0.50`, solve delta `+10 pts` `[0, +25]`; at `<=1,000` tok equal budget: `3/20` vs **`8/20`**).
   - Mean tokens: `1,049.6` -> **`696.7`** (**−33.6%**, CI `[+24.7%, +43.7%]`). Median tokens: `1,145.0` -> **`683.0`** (**−40.3%**, CI `[+28.3%, +67.6%]`).
   - Tokens/solve: `3,498.5` -> **`1,741.6`** (**−50.2%**, CI `[+27.5%, +74.6%]`, `8` zero-solve reps on `G` / `0` on `H`).
   - Wall-clock: `10.96 s` -> **`7.29 s`** (**−33.5%**, CI `[+25.8%, +42.3%]`, pruner overhead `0.548 s = 7.5%` wall).
   - Live `H_fresh` false kills: **`2/284` (`0.70%`)**, viable-loss `2/40` (`5.0%`); 5-puzzle warmup Bayes prior-odds shift on `G_fresh` shadow lowered 15-eval ECE **`0.3680 -> 0.0288`** (`Brier 0.0533`).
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
  - `thinking_on`: Base **20/20 (100%)** (`429.4` tok / `406.4` reasoning tok, `72.14 s`) vs. Hero **20/20 (100%)** (`178.3` tok / `160.0` reasoning tok, `16.02 s`, `p = 1.0`) — **full recovery in 2.4× fewer tokens and 4.5× lower latency**.
