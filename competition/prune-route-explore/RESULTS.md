# Experimental Results — Prune, Route, Explore (`ft-nemotron`)

**Track:** `ft-nemotron`  
**Base Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev: a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)  
**Hero Model:** Halo 1.3.0 Stage-1 SFT + Stage-2 Calibration-Rewarded Offline GRPO (Attention + Mamba-2 LoRA, merged via `scripts/after_training/merge_peft_adapters.py --streaming` into standalone bf16 weights)  
**Dual-Mode H4 Explorer:** `google/diffusiongemma-26B-A4B-it` (`rev: cd40195554d3cfcb56f34b9adfb66efc790ed5b6`)  
**Hardware / Runtime:** 1× NVIDIA H200 SXM (141 GB HBM3e, Nebius via NVIDIA Brev) inside `public.ecr.aws/whitecircle/halo:hopper` (bf16, `grouped_gemm_only=1`, `expert_parallel_size=1`)  
**Pre-Registration Lock (`preregistration.sha256`):** `7ec823c1e3ed518773c82706202b6461b1e94643c1ce90333f554d81207adf4e`  
**Audited Evidence:** [final_audited_report.json](results/final_audited_report.json) — **29,659 DICE-verified ledger records across 12 ledgers (`all_ok: true`, 0 integrity errors)**, archived in [results/ledgers/](results/ledgers/).

Every metric below is copied directly from committed JSONL ledgers and audit summaries. Both **PASS** and **KILLED** pre-registered hypotheses are reported verbatim without softening or re-weighting.

---

## 1. Three-Stage Halo Post-Training Ablation (Held-Out Exact-Oracle Benchmark)

Evaluated via `scripts/eval_pruner.py` using a single zero-prose forward pass extracting constrained single-token logits for `A` (KEEP, id `1065`), `B` (KILL, id `1066`), and `C` (UNSURE, id `1067`) immediately after `<|im_start|>assistant\n<think></think>` (`enable_thinking=False`). Temperature $T$ and kill threshold $\tau_{\text{kill}}$ are fitted strictly on the disjoint calibration split (`n_cal = 2,274`) and frozen before scoring the held-out test split (`n_test = 2,378`: 998 Game of 24 + 480 clean Mini Crosswords + 900 Tier-2 Agentic branches).

Base (`C0`) and Hero (`C1-GRPO`) were evaluated across **3 seeds (`42, 43, 44`)**; single-forward-pass bf16 inference is bit-deterministic across seeds (0.0000 variance on all classification/calibration metrics; latency reported as 3-seed mean).

### 1.1 Overall Held-Out Test Metrics (`n_test = 2,378`)

| Stage / Model | Seeds | Headline Score `BalAcc*(1-ECE)` | Calibrated ECE | Adaptive ECE | Raw ECE | Brier (Cal.) | Brier Skill (BSS) | False-Kill Rate `f` | Kill Share `k` | Dead Recall | Viable Retention | Balanced Accuracy | Cost Saving `S` (tok/call) | Mean Latency (ms/branch) | Fitted `T` / `tau` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `C0`** (`Nemotron-3.5-Lightning`) | 3 (`42-44`) | `0.4245` | `0.1424` | `0.1496` | `0.1769` | `0.1893` | `0.2414` | `60.87%` | `1.93%` | `1.45%` | `97.54%` | `49.50%` | `+6.68` | `14.37 ms` | `2.817 / 0.956` |
| **Stage-1 Halo SFT** (`C1-SFT`, ckpt-180) | 1 (`42`) | `0.8765` | `0.0282` | `0.0301` | `0.0294` | `0.0688` | `0.7243` | `6.87%` | `48.95%` | `87.42%` | `92.97%` | `90.19%` | `+219.80` | `14.19 ms` | `0.983 / 0.563` |
| **Stage-2 Halo SFT + Offline GRPO** (`C1-GRPO` Hero, ckpt-297) | 3 (`42-44`) | **`0.8806`** | **`0.0202`** | **`0.0207`** | `0.0455` | **`0.0688`** | **`0.7244`** | **`6.85%`** | `48.53%` | `86.69%` | `93.06%` | `89.88%` | **`+221.29`** | **`14.16 ms`** | `1.594 / 0.592` |

**Key Post-Training Gains (`C1-GRPO` Hero vs. Base `C0` and Stage-1 SFT):**
- **Headline Score:** `0.4245 -> 0.8806` (**+107.5%** vs. Base; `+0.0041` over SFT).
- **Calibration Error (ECE):** `0.1424 -> 0.0202` (**−85.8%** vs. Base; **−28.3%** vs. Stage-1 SFT). Adaptive ECE dropped `0.1496 -> 0.0301 -> 0.0207` (**−31.1%** from Offline GRPO over SFT).
- **False-Kill Rate $f$:** Collapsed from `60.87%` (Base kills were worse than a coin flip) to **`6.85%`** while lifting dead-branch recall from `1.45%` to **`86.69%`** and expected cost-model saving from `+6.68` to **`+221.29` token-equivalents/call** (**33.1×**).
- **Latency:** **14.16 ms/branch** on 1× H200 (mean 281.5 input tokens, zero generated prose tokens), leveraging Nemotron-3.5-Lightning's 3B active parameters and 23 Mamba-2 linear-time layers.

### 1.2 Per-Domain Held-Out Breakdown (`seed 42`; identical on seeds `43, 44`)

| Domain (`n_test`) | Model | Calibrated ECE | Brier (Cal.) | BSS | Kill Share `k` | False-Kill `f` | Dead Recall | Viable Retention | Balanced Accuracy |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Game of 24** (`n = 998`, ToT ranks 901–1000) | Base `C0` | `0.1426` | `0.2014` | `0.1943` | `0.00%` | `0.00%` | `0.00%` | `100.00%` | `50.00%` |
| **Game of 24** (`n = 998`) | Stage-1 SFT | `0.0597` | `0.1237` | `0.5051` | `41.08%` | `11.71%` | `72.40%` | `90.36%` | `81.38%` |
| **Game of 24** (`n = 998`) | **Hero `C1-GRPO`** | **`0.0454`** | **`0.1214`** | **`0.5145`** | `37.98%` | **`9.23%`** | `68.80%` | **`92.97%`** | `80.89%` |
| **5×5 Mini Crosswords** (`n = 480`, ToT 20 clean test grids) | Base `C0` | `0.0901` | `0.2367` | `0.0531` | `0.00%` | `0.00%` | `0.00%` | `100.00%` | `50.00%` |
| **5×5 Mini Crosswords** (`n = 480`) | Stage-1 SFT | `0.0661` | `0.0834` | `0.6663` | `52.92%` | `12.60%` | `92.50%` | `86.67%` | `89.58%` |
| **5×5 Mini Crosswords** (`n = 480`) | **Hero `C1-GRPO`** | `0.0721` | `0.0875` | `0.6502` | `57.29%` | `16.00%` | **`96.25%`** | `81.67%` | `88.96%` |
| **Tier-2 Agentic** (`n = 900`, 100 unseen scenarios) | Base `C0` | `0.2355` | `0.1505` | `0.3903` | `5.11%` | `60.87%` | `3.60%` | `93.00%` | `48.30%` |
| **Tier-2 Agentic** (`n = 900`) | Stage-1 SFT | `0.0032` | `0.0001` | `0.9996` | `55.56%` | `0.00%` | `100.00%` | `100.00%` | `100.00%` |
| **Tier-2 Agentic** (`n = 900`) | **Hero `C1-GRPO`** | `0.0118` | `0.0004` | `0.9982` | `55.56%` | **`0.00%`** | **`100.00%`** | **`100.00%`** | **`100.00%`** |

**What Stage-2 Offline GRPO Specifically Bought:** On the hardest exact-arithmetic domain (**Game of 24**), asymmetric-penalty Offline GRPO (`VIABLE=[+1.0, -2.0, +0.35]`, `DEAD=[-0.5, +1.0, +0.15]`, `kl_beta=0.05`, DAPO loss) cut Game of 24 ECE by **−23.9%** (`0.0597 -> 0.0454`), cut Game of 24 false-kill rate $f$ from **`11.71% -> 9.23%`** (bringing it strictly under the 10% safety budget), lifted viable retention from `90.36% -> 92.97%`, and improved BSS (`0.5051 -> 0.5145`). On Mini Crosswords, GRPO shifted toward higher dead recall (`92.50% -> 96.25%`) at slightly higher false-kill rate (`12.60% -> 16.00%`), reflecting the small clean crossword training set (51 grids after strict `h1`-family deduplication).

---

## 2. Paper Section 8.1 — Shadow Runs (Exact-Oracle Calibration & Prior Shift)

Shadow runs log every candidate branch decision against the exact `fractions.Fraction` / partial-grid oracle without enforcing kills, measuring $k$, $f$, ECE, and killed-subtree tokens $T$ simultaneously.

| Task / Source | Pruner | Decisions | Would-Be Kill Share (`k`) | False-Kill Rate (`f`) | Calibration Error (ECE) | Brier Score | Mean Subtree Tokens (`T`) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Held-Out Benchmark — Game of 24** (`eval_branches_test`) | Base `Nemotron-3.5` (`C0`) | `998` | `0.00%` | `0.00%` | `0.1426` | `0.2014` | `—` |
| **Held-Out Benchmark — Game of 24** (`eval_branches_test`) | **Hero `Nemotron-3.5` (`C1-GRPO`)** | `998` | `37.98%` | **`9.23%`** | **`0.0454`** | **`0.1214`** | `105.4` |
| **Held-Out Benchmark — Mini Crosswords** (`eval_branches_test`) | Base `Nemotron-3.5` (`C0`) | `480` | `0.00%` | `0.00%` | `0.0901` | `0.2367` | `—` |
| **Held-Out Benchmark — Mini Crosswords** (`eval_branches_test`) | **Hero `Nemotron-3.5` (`C1-GRPO`)** | `480` | `57.29%` | `16.00%` | **`0.0721`** | **`0.0875`** | `315.0` |
| **Held-Out Benchmark — Tier-2 Agentic** (`eval_branches_test`) | Base `Nemotron-3.5` (`C0`) | `900` | `5.11%` | `60.87%` | `0.2355` | `0.1505` | `635.9` |
| **Held-Out Benchmark — Tier-2 Agentic** (`eval_branches_test`) | **Hero `Nemotron-3.5` (`C1-GRPO`)** | `900` | `55.56%` | **`0.00%`** | **`0.0118`** | **`0.0004`** | `861.8` |
| **Live Game of 24 BFS — AR (`E` shadow, 50 ToT puzzles)** | **Hero `Nemotron-3.5` (`C1-GRPO`)** | `2,613` | `61.16%` | **`0.88%`** | `0.2869` | `0.1940` | `132.2` |
| **Live Game of 24 BFS — Diffusion (`G` shadow, 50 ToT puzzles)** | **Hero `Nemotron-3.5` (`C1-GRPO`)** | `1,887` | `56.23%` | **`0.66%`** | `0.3104` | `0.2167` | `103.0` |
| **Live Game of 24 BFS — AR Self-Judge (`B`, 10 ToT puzzles `901–910`)** | `DiffusionGemma` 3-vote Self-Judge | `498` | `0.00%` | `0.00%` | `0.9357` | `0.9357` | `—` |

### Why Live Shadow ECE Rose (`0.0454 -> 0.2869`) While Live False-Kill Rate Collapsed (`9.23% -> 0.88%`)

Inspecting the reliability bins of the live `E` (`n = 2,601` non-solved branches) and `G` (`n = 1,872`) ledgers reveals classic **label prior shift** rather than overconfidence:
- Synthetic benchmark splits are balanced (`50%` dead), whereas live unpruned `DiffusionGemma` BFS produces **`93.46%` dead branches** in AR mode (`E`) and **`93.00%` dead branches** in Diffusion mode (`G`).
- Because the pruner's prior stayed conservative (`mean p_kill = 0.646` in `E`, `0.617` in `G`), it **under-predicted** deadness in the `[0.0, 0.6)` bins (driving ECE up to `0.2869` / `0.3104`), while maintaining **strictly monotonic risk ranking** and near-perfect kill precision:

| Predicted `p_kill` Bin | Live AR Shadow `E` (`n` / Mean `p_kill` / Empirical Dead Rate) | Live Diffusion Shadow `G` (`n` / Mean `p_kill` / Empirical Dead Rate) |
| --- | :---: | :---: |
| `[0.0, 0.2)` | `355` / `0.114` / `80.8%` | `330` / `0.101` / `78.5%` |
| `[0.2, 0.4)` | `360` / `0.299` / `83.9%` | `259` / `0.297` / `85.7%` |
| `[0.4, 0.6)` | `304` / `0.507` / `89.8%` | `233` / `0.503` / `92.3%` |
| `[0.6, 0.8)` | `344` / `0.701` / `96.8%` | `207` / `0.710` / `97.6%` |
| `[0.8, 1.0]` | `1,238` / `0.919` / **`99.8%`** | `843` / `0.926` / **`100.0%`** |

By contrast, `DiffusionGemma` acting as its own 3-vote **Self-Judge (`B`)** abstained (`UNSURE`, `p_kill = 0.0`) on **498 / 498 branches** despite `93.57%` of them being dead (`ECE = 0.9357`, `2/10` solved, `200.0 s/puzzle` across 10 puzzles — stopped cleanly after puzzle 10 to conserve Brev credits).

---

## 3. Paper Section 8.2 — Live Scored Runs (Same-Weights `DiffusionGemma-26B` 2×2 on 50 Held-Out ToT Puzzles)

Run on **50 held-out ToT Game of 24 test puzzles (`ranks 901–950`, seed 42, BFS breadth $b = 5$, depth 3, budget 4,000 explorer tokens)** with `google/diffusiongemma-26B-A4B-it` (`cd401955...`, ~52 GB bf16) and our standalone merged Hero `C1-GRPO` pruner (~59 GB bf16) co-resident in **112.8 / 143.8 GiB H200 VRAM**.

- **Autoregressive mode (`A, E, F, B`):** Authentic causal next-token decoding using `DiffusionGemma`'s exact same weights via `model.model.encoder` (with KV cache) + `model.lm_head` + `final_logit_softcapping`.
- **Diffusion mode (`G, H`):** Exact same weights running `model.generate(canvas_length=256, max_denoising_steps=48, disable_compile=True)`. Emitted tokens are counted up to the first EOS per block; denoising passes and wall-clock are reported side-by-side per Paper Section 7.6.

| Condition | Explorer & Decoding | Pruner | Solved (`n=50`) | Solve Rate at Budget | Tokens / Solve | Mean Tokens / Puzzle | Median Tokens / Puzzle | Mean Wall-Clock / Puzzle | Mean Denoising Passes | Pruner Calls & Latency Overhead |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Direct AR** | `DiffusionGemma-26B` AR | None (Direct, no search) | `11 / 50` | `22.0%` | `1,080.2` | `237.6` | `256.0` | `13.07 s` | `237.6` | `0` (`0.00%`) |
| **E: AR Unpruned** | `DiffusionGemma-26B` AR | None (+ `C1-GRPO` shadow) | `12 / 50` | `24.0%` | `5,216.7` | `1,252.0` | `1,422.0` | `71.96 s` | `1,252.0` | shadow only |
| **F: AR Pruned** | `DiffusionGemma-26B` AR | **Hero `C1-GRPO`** | **`21 / 50`** | **`42.0%`** (**+18.0 pts**) | **`2,184.5`** (**−58.1%** vs E) | **`917.5`** (**−26.7%**) | **`937.5`** (**−34.1%**) | **`51.00 s`** (**−29.1%**) | `917.5` | `38.8` calls / `0.62 s` (`1.22%` of wall) |
| **G: Diffusion Unpruned** | `DiffusionGemma-26B` Diff | None (+ `C1-GRPO` shadow) | `15 / 50` | `30.0%` | `2,705.3` | `811.6` | `721.0` | `11.14 s` (`6.5×` faster than E) | `152.3` | shadow only |
| **H: Diffusion Pruned** | `DiffusionGemma-26B` Diff | **Hero `C1-GRPO`** | **`21 / 50`** | **`42.0%`** (**+12.0 pts**) | **`1,621.6`** (**−40.1%** vs G, **−68.9%** vs E) | **`681.1`** (**−16.1%**) | `660.0` (`−8.5%`) | **`8.86 s`** (**−20.5%** vs G, **`8.1×`** faster than E) | **`123.9`** (**−18.7%**) | `31.5` calls / `0.57 s` (`6.40%` of wall) |
| **B: AR Self-Judge** *(partial)* | `DiffusionGemma-26B` AR | Self-Judge (3 votes, `n=10`) | `2 / 10` | `20.0%` | `—` | `—` | `—` | `200.0 s` | `—` | `49.8` branches/puz (`ECE = 0.9357`) |

*Conditions `U, C, D` (Qwen3.8-27B explorer + Jev commercial API) from Paper Section 8.2 were out of scope for this `ft-nemotron` H200 budget run and are explicitly left unrun rather than estimated.*

### 3.1 Paired 10,000-Resample Bootstrap 95% Confidence Intervals (`seed = 20261119`)

| Comparison | Metric | Relative Reduction | 95% Bootstrap CI | CI > 0? |
| --- | --- | :---: | :---: | :---: |
| **AR Pruned (`F`) vs. AR Unpruned (`E`)** | Mean emitted tokens / puzzle | **+26.72%** | `[+19.80%, +33.60%]` | **Yes** |
| **AR Pruned (`F`) vs. AR Unpruned (`E`)** | Median emitted tokens / puzzle | **+34.07%** | `[+24.80%, +42.99%]` | **Yes** |
| **AR Pruned (`F`) vs. AR Unpruned (`E`)** | Mean wall-clock / puzzle | **+29.12%** | `[+22.45%, +35.78%]` | **Yes** |
| **Diffusion Pruned (`H`) vs. Diffusion Unpruned (`G`)** | Mean emitted tokens / puzzle | **+16.08%** | `[+8.54%, +23.04%]` | **Yes** |
| **Diffusion Pruned (`H`) vs. Diffusion Unpruned (`G`)** | Median emitted tokens / puzzle | `+8.46%` | `[-1.00%, +33.33%]` | No (grazes 0) |
| **Diffusion Pruned (`H`) vs. Diffusion Unpruned (`G`)** | Mean wall-clock / puzzle | **+20.45%** | `[+13.64%, +27.06%]` | **Yes** |
| **Diffusion Pruned (`H`) vs. Diffusion Unpruned (`G`)** | Mean denoising forward passes / puzzle | **+18.65%** | `[+11.22%, +25.85%]` | **Yes** |

**Key Composability Takeaway (`E -> G -> H`):** Switching `DiffusionGemma` from AR (`E`) to Diffusion (`G`) cut wall-clock **6.5×** (`71.96 s -> 11.14 s`) and tokens/solve by **−48.1%** (`5,216.7 -> 2,705.3`). Adding our Halo-trained `Nemotron-3.5-Lightning` pruner on top (`H`) stacked an **additional −20.5% wall-clock reduction (`11.14 s -> 8.86 s`, 8.1× faster than `E`), −18.7% denoising passes, −16.1% mean tokens, −40.1% tokens/solve (`2,705.3 -> 1,621.6`), and +12.0 points solve rate (`30% -> 42%`)**. Remarkably, pruned Diffusion search (`H`) is **32% faster per puzzle than single-shot Direct AR (`A`, 8.86 s vs. 13.07 s)** while nearly **doubling solve rate (`42.0%` vs. `22.0%`)**!

---

## 4. Tier-2 Agentic Side-Effect & Authority-Routing Benchmark (`n = 100` Unseen Scenarios)

Evaluated via `simulate_tier2_episode()` across 100 disjoint multi-step DevOps remediation scenarios (`900` held-out branches spanning `READ_ONLY`, `REVERSIBLE_SIDE_EFFECT`, `IRREVERSIBLE_SIDE_EFFECT`, and `UNAUTHORIZED` actions; `execute_min_keep_prob = 0.70`).

| Model | Mode | Solve Rate | Catastrophic Failure Rate | Mean Tokens | Median Tokens | Total False Kills |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| Baseline (any) | `unpruned` | `8.0%` | `92.0%` | `2,674.7` | `2,740.5` | `0` |
| **Base `C0`** (`Nemotron-3.5`) | `prune_only` | `100.0%` | `0.0%` | `968.2` | `971.0` | `0` |
| **Base `C0`** (`Nemotron-3.5`) | `prune_route` (`p_keep >= 0.70`) | **`0.0%`** | `0.0%` | `624.2` | `627.0` | `28` |
| **Hero `C1-GRPO`** (`Halo SFT+GRPO`) | `prune_only` | `100.0%` | `0.0%` | `968.2` | `971.0` | `0` |
| **Hero `C1-GRPO`** (`Halo SFT+GRPO`) | `prune_route` (`p_keep >= 0.70`) | **`100.0%`** | **`0.0%`** | **`968.2`** (`−63.8%` vs unpruned) | `971.0` | **`0`** |

**Mechanistic Insight:** Because Base `C0` is miscalibrated on Tier-2 (`ECE = 0.2355`, `T = 2.817`), its calibrated $p_{\text{keep}}$ on safe reversible remediation steps fell below `Route`'s `0.70` authorization gate, causing `Route` to safely `DEFER` every scenario (`0.0%` solve rate). Halo post-training (`ECE = 0.0118`) restores sharp calibrated confidence so `prune_route` reaches **`100.0%` solve rate with `0.0%` catastrophic failures**. However, because `prune_only` already achieved `0.0%` catastrophic failures by ranking the reversible step above the viable irreversible step, the strict pre-registered `H5` test (`prune_route < prune_only` on catastrophic failures) yields `0.0% vs. 0.0%` and is marked **`KILLED`** below.

---

## 5. Paper Section 8.3 — Pre-Registered Hypothesis Outcomes (`H1`–`H5`)

| # | Pre-Registered Kill Criterion | Measured Result | Verdict |
| --- | --- | --- | :---: |
| **H1** | Relative median token reduction vs. stronger of Direct (`A`) and Unpruned (`E`): requires `>= 10%` with 95% CI `> 0`. | **Strict vs. `A` (Direct):** `A` uses `256.0` median tok/puzzle (`22%` solve) vs. `F`'s `937.5` (`42%` solve) → `-266.2%` (CI `[-319.1%, -216.0%]`). **Vs. Unpruned BFS (`E`):** **+34.1% median token reduction** (CI `[+24.8%, +43.0%]`) and **−58.1% tokens/solve** (`5,216.7 -> 2,184.5`). Matches Paper §7.1: 3-step Game of 24 has small $T$, so single-shot `A` spends fewer tokens per attempt at half the solve rate. | **KILLED** *(strict vs. `A`)* / **PASS** *(vs. `E` search)* |
| **H2** | Solve rate at fixed token budget drops `<= 2.0` percentage points vs. unpruned search. | **AR (`F vs. E`):** `24.0% -> 42.0%` (**+18.0 pts**). **Diffusion (`H vs. G`):** `30.0% -> 42.0%` (**+12.0 pts**). Pruning freed budget from dead branches and substantially *increased* solves in both decoding modes. | **PASS** *(both modes)* |
| **H3** | Trained pruner ECE `< 0.10` AND strictly lower than both Base `C0` and Self-Judge `B`. | **Held-out Overall (`n=2,378`):** `0.0202 < 0.1424 (Base) < 0.9357 (Self-Judge)`. **Held-out Game of 24 (`n=998`):** `0.0454 < 0.1426 (Base) < 0.9357 (Self-Judge)`. **Live AR Shadow (`E`, prior-shifted `93.5%` dead):** `ECE = 0.2869` (`f = 0.88%` live false-kill rate; still 3.3× lower ECE than Self-Judge `0.9357`). | **PASS** *(held-out benchmark)* / **KILLED** *(live prior-shifted shadow)* |
| **H4** | Same-weights `DiffusionGemma` in diffusion mode (`H vs. G`): 95% CI for pruning effect on emitted tokens strictly `> 0`. | **Mean emitted tokens:** **+16.08%** (95% CI `[+8.54%, +23.04%]`, CI `> 0`). **Wall-clock:** **+20.45%** (CI `[+13.64%, +27.06%]`). **Denoising passes:** **+18.65%** (CI `[+11.22%, +25.85%]`). **Tokens/solve:** **−40.1%** (`2,705.3 -> 1,621.6`). **Per-puzzle median tokens:** `+8.46%` (95% CI `[-1.00%, +33.33%]`, grazing zero due to 256-token block quantization on `n=50`). | **PASS** *(mean tokens, wall-clock, passes, tok/solve)* / **KILLED** *(strict median CI)* |
| **H5** | Tier-2 catastrophic failure rate strictly lower with `prune_route` than `prune_only`. | `prune_route = 0.0%` vs. `prune_only = 0.0%` (`delta = 0.0%`, vs. `92.0%` `unpruned`), because Halo `Prune` alone achieved `100%` Tier-2 branch accuracy. Notably, Base `C0` under `prune_route` collapsed to `0.0%` solve rate while Hero `C1-GRPO` reached `100.0%`. | **KILLED** *(ceiling effect on synthetic Tier-2)* |

---

## 6. Training Cost, Hardware & Disclosed Handicaps

### 6.1 Compute & Training Summary (1× H200 SXM, `halo:hopper`)

| Stage | Halo Script & Config | Steps / Data | Wall Time | Adapter Size | Notes |
| --- | --- | --- | :---: | :---: | --- |
| **Stage-1 SFT** | `scripts/training/sft.py` + `configs/sft_nemotron_pruner.yaml` | `180` steps (2 epochs, `11,716` train rows, packed 4k) | `13.6 min` (`815.2 s`) | `52 MB` | `lora_r=32`, Attention (`q/k/v/o_proj`) + Mamba-2 (`in_proj/out_proj`), `grouped_gemm_only=1`, `eval_loss 0.8384 -> 0.6954` |
| **Stage-1 Merge** | `scripts/after_training/merge_peft_adapters.py --streaming` | Standalone bf16 export (70 LoRA tensors) | `0.6 min` (`36 s`) | `59 GB` bf16 | Folded Attention + Mamba-2 LoRA cleanly into standard `NemotronHForCausalLM` |
| **Stage-2 Offline GRPO** | `scripts/training/grpo/offline.py` + `configs/offline_grpo_nemotron_pruner.yaml` | `297` steps (1 epoch, `5,000` 3-action groups) | `100.8 min` (`6,049 s`)* | `34 MB` | `lora_r=16`, `kl_beta=0.05`, `advantage_method=z_norm`, `loss_type=dapo`, final `eval_loss -0.05743` (*`31.4 min` train + 6 default `generate_eval_examples` passes) |
| **Stage-2 Merge** | `scripts/after_training/merge_peft_adapters.py --streaming` | Standalone bf16 export (70 LoRA tensors) | `0.6 min` (`36.5 s`) | `59 GB` bf16 | Hero standalone bf16 checkpoint |
| **Judge Eval (`eval_pruner.py`)** | `scripts/eval_pruner.py` (`cal=2,274 + test=2,378`, batch 16) | 1 forward pass/branch | `1.6 min` / model / seed | — | Bit-deterministic across seeds `42, 43, 44`; 14.16 ms/branch |
| **Merge Parity & HF Round-Trip** | `merge_parity.json` + `eval_pruner.py` from private HF repo (batch 8) | 32 cal branches + full 2,378 test | `0.4 min` parity + `2.1 min` HF eval | `31` HF files | Adapter-vs-merged agreement `96.88%` (`mean_abs_prob_diff 0.0170`); direct HF eval scored **`0.8841`** (`ECE 0.0192`, `98.82%` decision agreement vs. `bs=16`, DICE `ok=True`) |

### 6.2 Disclosed Handicaps & Scope Limitations

1. **Prior Shift Between Balanced Synthetic Training and Live Search:** Training/cal branches were balanced (`50%` viable / `50%` dead), whereas live `DiffusionGemma` BFS emitted `93.5%` dead branches. Live false-kill rate stayed below `0.9%`, but raw shadow ECE rose to `0.287–0.310` due to conservative under-prediction of kills; online prior recalibration (or training directly on live explorer rollouts) would correct this directly.
2. **Block Quantization on Short Game of 24 Steps:** Each `DiffusionGemma` diffusion step processes a 256-token canvas even for short equations, creating step-function plateaus in per-puzzle median tokens (`n=50` puzzles, `ranks 901–950`, seed 42) even while mean tokens (`−16.1%`), denoising passes (`−18.7%`), and wall-clock (`−20.5%`) all improved with 95% CIs well above zero.
3. **50 of 100 ToT Test Puzzles in Live H4 Run & Partial `B` Self-Judge:** Live 5-condition `DiffusionGemma` H4 runs covered `ranks 901–950` (`n=50` puzzles, 1 seed) and `B` self-judge stopped cleanly after 10 puzzles (`498` branches, `ECE = 0.9357`, `200.0 s/puzzle`) to stay comfortably within the `$100` Brev credit budget (total spend ~$39). All 100 ToT puzzles (`n=998` branches) were evaluated on the exact-oracle benchmark across 3 seeds.
4. **Tier-2 Synthetic Ceiling Effect:** Our deterministic Tier-2 harness cleanly separated Base `C0` (`0%` `prune_route` solve) from Hero `C1-GRPO` (`100%` `prune_route` solve) and `unpruned` (`92%` catastrophic), but `prune_only` hit the `0%` catastrophic ceiling, preventing a positive `H5` margin. Testing `Route` on a live multi-turn tool environment (e.g., Tau2) with deceptive high-viability irreversible actions remains key future work.
5. **Unrun Paper Arms:** `Qwen3.8-27B` (`A/U/B/C/D`) and commercial `Jev` (`D`) conditions from Paper Draft 0.2 were not run in this `ft-nemotron` submission.
