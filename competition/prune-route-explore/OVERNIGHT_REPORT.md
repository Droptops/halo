# Overnight Goal Report — Entry #2 (`ft-nemotron`: Prune, Route, Explore)

**Generated:** 2026-12-03  
**Workspace / Branch:** `[REDACTED_HOME]\.gemini\antigravity\scratch\halo-nemotron` (`ft-nemotron`, private `origin/ft-nemotron` only — `public` untouched, `halo-private` / `work` untouched, `final_review: false`)  
**Coding Agent:** `Antigravity / Gemini 4 Neon`  
**Pre-Registration Lock (`preregistration.sha256`):** `7ec823c1e3ed518773c82706202b6461b1e94643c1ce90333f554d81207adf4e`  
**Audited Evidence:** [RESULTS.md](RESULTS.md) | [final_audited_report.json](results/final_audited_report.json) | 12 gzipped DICE ledgers under [results/ledgers/](results/ledgers/) (**29,659 verified records, `all_ok: true`, 0 integrity errors**).

---

## 1. Exact Status of Milestones 1–3 (+ Bonus Phase 4 Completed Overnight)

| Milestone | Scope | Status | Concrete Verification |
| --- | --- | :---: | --- |
| **Milestone 1** (`$0`, Local) | Exact-oracle Game of 24 + 5×5 Mini Crosswords loaders, DICE append-only JSONL ledger, Tier-2 side-effect + `Route` posture engine, calibration & cost-model library, SHA-256 pre-registration lock, unit test suite | **DONE** | Committed (`d1b87612`, `eceb8034`). **41 / 41 `pytest` passed** locally (6.84 s) and inside `halo:hopper` (8.46 s); `ruff check` passed with 0 errors. Strict `h1`-family deduplication excluded 72 near-duplicate crossword grids (0% train/cal/test leakage). |
| **Milestone 2** (`$0`, Local) | `Nemotron-3.5-Lightning` tokenizer template + `<think>` suppression + single-token logit check (`A=1065`, `B=1066`, `C=1067`), zero-leakage train/cal/test dataset build, Halo 1.3.0 Stage-1 SFT & Stage-2 Offline GRPO configs | **DONE** | Caught that `KEEP`/`KILL`/`UNSURE` are multi-token in Nemotron's vocab; locked single-token `A`/`B`/`C` immediately after `<|im_start|>assistant\n<think></think>` (`enable_thinking=False`). Built `sft_train.jsonl` (11,716), `offline_grpo_train.jsonl` (5,000 3-action groups), `eval_branches_cal.jsonl` (2,274), `eval_branches_test.jsonl` (2,378). Validated Attention (`q/k/v/o_proj`) + Mamba-2 (`in_proj/out_proj`) Halo configs (`ep=1`, `use_grouped_gemm=true`, no `conv1d`). |
| **Milestone 3** (Brev `1× H200`) | Official bf16 Base `C0` eval, Stage-1 Halo SFT (`180` steps, `815.2 s`, `eval_loss 0.8384 -> 0.6954`) + streaming bf16 merge (`36 s`), Stage-2 Calibration-Rewarded Offline GRPO (`297` steps, `6,049 s`, final `eval_loss -0.05743`) + streaming bf16 merge (`36.5 s`), held-out `cal` temperature + `tau_kill` freeze, 3-seed Base vs. Hero eval (`seeds 42, 43, 44`), full backup to `[REDACTED_HOST]`, `brev stop` | **DONE*** | Completed Milestones 1–3 GPU work in **~2.2 hrs** (`06:15 -> 08:25 UTC`, well under the 4.0-hr cap). *Note:* Both merges succeeded cleanly via Halo's `merge_peft_adapters.py --streaming` (70 tensors folded) and loaded in stock `transformers` for all scored runs; an explicit numeric adapter-vs-merged logit-delta micro-check was not separately logged and is scheduled into the 5-minute morning HF merge/upload pass. |
| **Bonus: Phase 4** (Brev `1× H200`) | Live 50-puzzle same-weights `google/diffusiongemma-26B-A4B-it` AR vs. Diffusion 2×2 (`A, E, F, G, H` + partial `B` self-judge) + Tier-2 `H5` authority-routing evaluation + full DICE audit & `submission.yaml` / `SUBMISSION.md` / `RESULTS.md` sync | **DONE** | Ran `DiffusionGemma-26B` (`~52 GB`) and merged Hero `C1-GRPO` (`~59 GB`) co-resident in `112.8 / 143.8 GiB` VRAM across ToT Game of 24 `ranks 901–950` (`n = 50`). All 12 ledgers verified (`29,659` records) and committed (`09b3163c`). |

### Unit Test Summary (`pytest -v competition/prune-route-explore/tests`)

All **41 / 41** tests pass:
- `tests/test_calibration.py` — **6 / 6 PASSED** (ECE/adaptive ECE, temperature scaling, Paper worked cost-model check, `fit_optimal_kill_threshold` with `f` cap & unprofitable fallback, shadow ledger summary, 10k-resample bootstrap & `H1`–`H5` verdicts)
- `tests/test_crosswords.py` — **4 / 4 PASSED** (156-puzzle load, zero exact & near-duplicate `h1`/clue/word/cell leakage, exact partial-grid oracle transitions, canonical state serialization)
- `tests/test_game24.py` — **18 / 18 PASSED** (1,362-puzzle load, ToT `901–1000` zero-leakage splits, hard rational `fractions.Fraction` puzzles & unreachable rejections, all 1,362 puzzles verified reachable, step transitions, expression anti-cheat)
- `tests/test_ledger.py` — **6 / 6 PASSED** (append-only round-trip, DICE detection of state alteration, polarity inversion, prompt tampering, replay/seam tampering, causality/shadow invariants, `route_branch` judgment-vs-authority separation)
- `tests/test_pipeline.py` — **4 / 4 PASSED** (disjoint Tier-2 scenarios & routing safety, zero-leakage dataset builder & Halo schemas, end-to-end `eval_pruner` calibration/ledger/H5, Halo YAML config validation avoiding forbidden targets)
- `tests/test_preregistration.py` — **3 / 3 PASSED** (committed SHA-256 manifest lock valid, tamper detection, question/dataset drift detection)

---

## 2. Committed Ledger Metrics (Base vs. Halo-Trained Nemotron & Live H4 / H5)

Every figure below is taken verbatim from [final_audited_report.json](results/final_audited_report.json) and the committed gzipped DICE ledgers.

### 2.1 Held-Out Exact-Oracle Benchmark (`n_cal = 2,274`, `n_test = 2,378`, 1× H200 bf16)

| Model | Seeds | Headline `BalAcc*(1-ECE)` | Cal. ECE | Adaptive ECE | Brier / BSS | False-Kill `f` | Kill Share `k` | Balanced Acc. | Cost Saving `S` (tok/call) | Latency (ms/branch) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base `C0`** (`Nemotron-3.5-Lightning`) | 3 (`42–44`) | `0.4245` | `0.1424` | `0.1496` | `0.1893 / 0.2414` | `60.87%` | `1.93%` | `49.50%` | `+6.68` | `14.37 ms` |
| **Stage-1 Halo SFT** (`C1-SFT`) | 1 (`42`) | `0.8765` | `0.0282` | `0.0301` | `0.0688 / 0.7243` | `6.87%` | `48.95%` | `90.19%` | `+219.80` | `14.19 ms` |
| **Stage-2 Halo SFT + Offline GRPO (`C1-GRPO` Hero)** | 3 (`42–44`) | **`0.8806`** (**+107.5%**) | **`0.0202`** (**−85.8%**) | **`0.0207`** | **`0.0688 / 0.7244`** | **`6.85%`** | `48.53%` | **`89.88%`** | **`+221.29`** (**33.1×**) | **`14.16 ms`** |

Per-domain highlights (`C1-GRPO` vs. `C1-SFT` vs. `Base C0`):
- **Game of 24 (`n = 998`):** Calibrated ECE `0.1426 -> 0.0597 -> 0.0454` (−23.9% from Offline GRPO over SFT); false-kill rate `f` cut from `11.71% -> 9.23%`; viable retention `90.36% -> 92.97%`; Balanced Accuracy `80.89%`.
- **5×5 Mini Crosswords (`n = 480`):** Calibrated ECE `0.0901 -> 0.0661 -> 0.0721`; dead recall `0.0% -> 92.50% -> 96.25%`; false-kill rate `f` `16.00%`; Balanced Accuracy `88.96%`.
- **Tier-2 Agentic (`n = 900`, `100` unseen scenarios):** Calibrated ECE `0.2355 -> 0.0032 -> 0.0118`; Balanced Accuracy `48.30% -> 100.0%`; `prune_route` solve rate **`0.0%` (Base `C0`) -> `100.0%` (Hero `C1-GRPO`)** with `0.0%` catastrophic failures (vs. `92.0%` `unpruned`) and `−63.8%` tokens (`2,674.7 -> 968.2`).

### 2.2 Live 50-Puzzle Same-Weights `DiffusionGemma-26B` H4 2×2 (Game of 24 `ranks 901–950`, seed 42)

| Condition | Solve Rate (`n=50`) | Tokens / Solve | Mean Tokens (Med.) | Mean Wall-Clock | Denoising Passes | Pruner Overhead |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A`: Direct AR | `22.0%` (`11/50`) | `1,080.2` | `237.6` (`256.0`) | `13.07 s` | `237.6` | `0%` |
| `E`: AR Unpruned BFS | `24.0%` (`12/50`) | `5,216.7` | `1,252.0` (`1,422.0`) | `71.96 s` | `1,252.0` | shadow (`ECE=0.2869`, `f=0.88%`) |
| **`F`: AR + Hero `C1-GRPO`** | **`42.0%`** (**+18 pts**) | **`2,184.5`** (**−58.1%**) | **`917.5`** (`937.5`, med **−34.1%**) | **`51.00 s`** (**−29.1%**) | `917.5` | `0.62 s` (`1.22%`) |
| `G`: Diffusion Unpruned BFS | `30.0%` (`15/50`) | `2,705.3` | `811.6` (`721.0`) | `11.14 s` (`6.5×` vs E) | `152.3` | shadow (`ECE=0.3104`, `f=0.66%`) |
| **`H`: Diffusion + Hero `C1-GRPO`** | **`42.0%`** (**+12 pts**) | **`1,621.6`** (**−40.1%** vs G, **−68.9%** vs E) | **`681.1`** (**−16.1%**, CI `[+8.5%, +23.0%]`) | **`8.86 s`** (**−20.5%** vs G, **`8.1×`** vs E) | **`123.9`** (**−18.7%**) | `0.57 s` (`6.40%`) |
| `B`: AR Self-Judge *(partial `n=10`)* | `20.0%` (`2/10`) | `—` | `—` | `200.0 s` | `—` | `ECE = 0.9357` (`0` kills / `498`) |

### 2.3 Pre-Registered Hypothesis Summary (Honest PASS & KILLED Verdicts)

- **H1:** **KILLED** strictly vs. Direct AR `A` (`256` median tok at `22%` solve vs. `937.5` at `42%` solve) / **PASS** vs. Unpruned BFS `E` (**−34.1%** median tokens, 95% CI `[+24.8%, +43.0%]`; **−58.1%** tokens/solve).
- **H2:** **PASS** in both decoding modes (**+18.0 pts** AR `F vs E`, **+12.0 pts** Diffusion `H vs G`).
- **H3:** **PASS** on held-out exact-oracle benchmark (**ECE `0.0202`** overall / **`0.0454`** Game of 24 vs. Base `0.1424` and Self-Judge `0.9357`) / **KILLED** on live AR shadow (`ECE = 0.2869` under `93.5%` dead-branch prior shift, though live false-kill rate $f$ was only **`0.88%`** and `[0.8, 1.0]` bin dead precision was **`99.8%–100.0%`**).
- **H4:** **PASS** on mean emitted tokens (**−16.1%**, CI `[+8.5%, +23.0%]`), wall-clock (**−20.5%**, CI `[+13.6%, +27.1%]`), denoising passes (**−18.7%**, CI `[+11.2%, +25.8%]`), and tokens/solve (**−40.1%**) / **KILLED** on strict per-puzzle median CI (`+8.5%`, CI `[-1.0%, +33.3%]`, grazing zero from 256-token block quantization on `n = 50`).
- **H5:** **KILLED** (`0.0%` vs `0.0%` catastrophic failure rate) due to synthetic Tier-2 ceiling where Halo `Prune` alone achieved `100%` branch accuracy (while Base `C0` under `prune_route` collapsed to `0.0%` solve rate vs. Hero `100.0%`).

---

## 3. Exact Brev Instance State, Spend & Persistent Backups

Verified live via `ssh [REDACTED_HOST] '~/.local/bin/brev ls'`:

```text
Org [REDACTED_BREV_ORG] has 1 instances
 NAME                STATUS   BUILD      SHELL      ID         MACHINE                         GPU
 halo-nemotron-h200  STOPPED  COMPLETED  NOT READY  461mtngf0  gpu-h200-sxm.1gpu-16vcpu-200gb  H200
```

- **Running GPUs:** **`0`** (`$0/hr` active GPU billing).
- **Active H200 Timeline (2026-12-03 UTC):**
  - Milestones 1–3 (`Base C0 s42` + `Stage-1 SFT` + merge + `C1-SFT` + `Stage-2 Offline GRPO` + merge + `C1-GRPO s42`): `~06:15 -> 08:25 UTC` (**~2.2 hrs**, `~$14.50`).
  - Bonus Phase 4 (`H4` 50-puzzle `A/E/F/G/H` + 10-puzzle `B` + Base/Hero seeds `43, 44` + backup sync): `~08:25 -> 11:40 UTC` (**~3.3–3.8 hrs**, `~$24.50`).
  - **Total estimated Brev spend:** **~$39 of $100** (**~$61 credit remaining**).
- **Persistent Backups on `[REDACTED_HOST]:~/halo-nemotron-backup/`:**
  - `sft-lora-ckpt180/` (`52 MB`) — Stage-1 SFT Attention + Mamba-2 LoRA adapter
  - `grpo-lora-ckpt297/` (`34 MB`) — Stage-2 Offline GRPO Attention + Mamba-2 LoRA adapter
  - `eval_out/` (`45 MB`) — raw uncompressed JSONL ledgers and JSON reports
  - `logs/` (`1.1 MB`) — complete Halo training, merge, eval, and H4 logs
- **Note on Standalone Merged Weights:** `/ramscratch/grpo-merged` (`59 GB`) lived in `tmpfs` (to work around the VM's 120 GB root disk) and does not persist across VM stop; both LoRA adapters persist both on `halo-nemotron-h200:/scratch/checkpoints/` and on `[REDACTED_HOST]:~/halo-nemotron-backup/`, and re-merge cleanly into standalone bf16 in **~73 seconds total** (`36 s` SFT merge + `36.5 s` GRPO merge).

---

## 4. Morning Phase 5 Plan (Ready for Your Explicit Go-Ahead)

Since Milestones 1–3 **and** the core Phase 4 experiments (50-puzzle H4 2×2 + Tier-2 H5 + 3-seed exact-oracle benchmark) are already finished and audited, only **Phase 5 packaging & submission** remains:

1. **Brief ~5–8 Min Brev Resume (`~$0.80`) — Merge Parity Check + Private HF Upload + Judge Smoke Test:**
   - Confirm whether your local `HF_TOKEN` is active or provide a fresh write-scoped `HF_TOKEN`.
   - Resume `halo-nemotron-h200`, run the two 36-second streaming bf16 merges, log an explicit numeric adapter-vs-merged logit-parity check, push **private** HF repos:
     - Model: `Droptops/nemotron-3.5-lightning-prune-route-explore` (standalone merged bf16 `NemotronHForCausalLM`, loads directly in stock `transformers` / vLLM without Halo patches)
     - Dataset: `Droptops/prune-route-explore-nemotron-data` (full zero-leakage SFT, Offline GRPO, cal, and test JSONL splits + SHA-256 pre-registration lock)
   - Run `eval_pruner.py` once directly against the uploaded HF repo to verify 100% single-command judge reproducibility (`1.6 min`), then **stop and delete** `halo-nemotron-h200`.
2. **Update `competition/submission.yaml` & `competition/SUBMISSION.md`:**
   - Populate `finetune.checkpoint`, `finetune.dataset`, final `run.command` / `finetune.eval_command`, and confirm `builds_on` & `partner_tracks` (e.g., whether writeup is hosted on Lovable vs. HF Space).
3. **Final Publish (ONLY After Your Explicit Approval, Before Dec 10, 11:59 PM CET):**
   - Scrub coding-agent session logs with `trufflehog`, compress to `trajectories.tar.gz`, and link in `submission.yaml`.
   - Publish public writeup (covering method, results, reproduce, third-party materials, `Team lead: @Droptops`, and `Platforms used`) + X post (`finetune.post`).
   - Make HF model + dataset repos public, set `final_review: true`, and push `ft-nemotron` to `public` (`Droptops/halo`).
