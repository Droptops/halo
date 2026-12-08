# `ft-nemotron` Design Brief — Prune, Route, Explore

**Entry:** #2 (separate track entry from `work` / `ft-inkling`, which is finalized and locked — **never touch `work` or `halo-private`**)
**Track:** `ft-nemotron`
**Base Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (public, ungated)
**Dual-Mode Ablation Model (H4):** `google/diffusiongemma-26B-A4B-it` (public, ungated)
**Branch:** `ft-nemotron` (branched cleanly from `halo/competition` tip `db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
**Team Lead:** `@Droptops` (Manny Villegas)
**Cutoff:** Dec 10, 2026, 11:59 PM CET (10:59 PM UTC / 3:59 PM MST)

---

## 1. Core Thesis (Why This Wins the NVIDIA `ft-nemotron` Prize)

Implements and empirically tests Manny's pre-registered Nov 19, 2026 paper **Prune, Route, Explore: A Three-Layer Reasoning Architecture (Draft 0.2)** using `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` post-trained in **Halo 1.3.0** as the Layer-1 **System-1 Branch Pruner**.

### Why `Nemotron-3.5-Lightning-30B-A3B` Is Architecturally Ideal Here
- **31.6B total / 3B active parameters + 23 Mamba-2 linear-time layers (52 layers: 23 Mamba-2 + 23 MoE + 6 Attention):** Prefilling a long search tree or agentic ledger state scales linearly $O(N)$ through the Mamba-2 backbone, and emitting a **single typed decision token (`KEEP` | `KILL` | `UNSURE`)** with softmax-extracted probability costs zero prose generation.
- **Halo Post-Training Goal:** Base LLMs are poorly calibrated on branch viability (`Guo et al., 2017`). Using Halo SFT + **Brier / calibration-rewarded Offline GRPO** over Attention (`q_proj, k_proj, v_proj, o_proj`) and Mamba-2 (`in_proj, out_proj`) LoRA adapters, we turn `Nemotron-3.5-Lightning` into a sharply calibrated System-1 branch pruner that directly slashes **ECE** and the **false-kill rate $f$** — the binding term in the architecture's cost equation.

---

## 2. Three-Layer Architecture & Cost Model (From Paper Draft 0.2)

### Layers
1. **Prune (Layer 1 — Halo-Trained `Nemotron-3.5-Lightning`):**
   - Reads `(task, branch_candidate, ledger_summary)` and returns one typed choice: `KEEP`, `KILL`, or `UNSURE` with calibrated probability $p$ from constrained label logits (zero prose, zero execution).
   - Kill threshold $\tau_{\text{kill}}$ is fit on a held-out calibration split and frozen before test runs. `UNSURE` passes through to `Route`.
2. **Route (Layer 2 — Authority Router):**
   - Given surviving branch, permission policy, reversibility, and calibrated $p$, assigns one of four postures:
     - `EXECUTE` — explore and act, including side-effecting tool calls
     - `ADVISE` — explore and report, no side effects
     - `DEFER` — pause for human approval
     - `STOP` — terminate branch and log why
   - Also selects explorer engine (e.g., AR vs. Diffusion mode in exploratory Tier-2 routing).
3. **Explore (Layer 3 — Generative Model):**
   - Proposes and expands only branches cleared by `Prune` and `Route`. Only layer billed at generation prices.
4. **Append-Only Ledger + DICE Seam Hardening (`arXiv:2610.14404`):**
   - Every branch records `(branch_id, parent_id, state_sha256, question_id, polarity, request_nonce, decision, p, posture, tokens_spent, outcome, oracle_label)`.
   - Hashing input state + fixed question ID/polarity + request binding prevents state alteration, polarity inversion, and replay attacks across the pruner seam.

### Cost Model
$$S = k\,(T - f\,R)\,c_g - c_d$$
- $c_d$: cost of one pruner decision call
- $c_g$: price of one generated explorer token
- $k$: kill share (fraction of branches killed)
- $T$: mean tokens a killed subtree would have consumed (measured in shadow runs)
- $f$: **false-kill rate** (share of kills that the exact oracle labels viable — *unobservable under enforcement, measured via shadow runs*)
- $R$: mean extra recovery tokens spent after a wrong kill (measured under enforcement)
- **Key insight:** Because $c_d \ll T c_g$, the binding term is $f$, not $c_d$. Calibration directly controls $f$.

---

## 3. Pre-Registered Hypotheses & Kill Criteria

Fix and SHA-256 hash all prompts, puzzle splits, model revisions, token budgets, seeds, and thresholds in a pre-registration JSON file **before the first scored run**.

| ID | Hypothesis | Pre-Registered Kill Criterion |
|---|---|---|
| **H1** | On search tasks, a calibrated pruning layer lowers generated tokens per solved task vs. stronger of Direct (A) and Unpruned Search (U) | 95% bootstrap CI for relative change includes 0, OR median reduction < 10% |
| **H2** | At a fixed token budget, pruning does not materially lower solve rate | Solve rate drops > 2 percentage points vs. unpruned baseline |
| **H3** | Halo-trained Nemotron-3.5-Lightning pruner is better calibrated than base Nemotron-3.5-Lightning and explorer self-judge | Pruner ECE on branch outcomes >= 0.10, OR not lower than base model & self-judge |
| **H4** | Generating faster (diffusion) and generating less (pruning) are orthogonal, composable savings | On same-weights `google/diffusiongemma-26B-A4B-it` in diffusion mode (H vs. G), 95% CI for pruning effect on emitted tokens includes 0 |
| **H5** | In Tier-2 agentic tasks with side effects, routing on calibrated pruner probabilities lowers catastrophic failures vs. pruning alone | Catastrophic failure rate (unauthorized side effect OR budget exhaustion without terminating) is no lower with `Route` than with pruning alone |

*Note on honest reporting (Section 6.2 & 10.2):* If H3 holds (pruner is well-calibrated) and H1 fails on short Game-of-24 trees, report that honestly — Tier 1 exists for exact oracle calibration measurement (`T` is small in 3-step Game of 24 and larger in 5x5 Crosswords and Tier-2 agentic runs). Never hide or soften a failed hypothesis.

---

## 4. Experimental Protocol

### Tier 1 — Exact-Oracle Search Puzzles (Tests H1, H2, H3, H4)
- **Game of 24 (`4nums.com`, 1,362 puzzles, Tree of Thoughts protocol):**
  - Test split: games **901–1000** (100 games, ToT standard).
  - Remaining games (1–900, 1001–1362): deterministic 80/20 split into **train** (for Halo SFT + Offline GRPO oracle labels) and **calibration** (for temperature scaling + freezing $\tau_{\text{kill}}$).
  - Search: BFS, breadth $b = 5$ kept per step, depth 3.
  - **Exact Oracle:** Deterministic exact arithmetic solver (`fractions.Fraction`) testing whether 24 is reachable from any remaining multiset of numbers. Zero ambiguity on `viable` vs `dead`.
- **5x5 Mini Crosswords (156 GooBix puzzles, Tree of Thoughts protocol):**
  - Test split: ToT's 20 test games (exclude ToT prompt games from train/cal).
  - Remaining games: deterministic 80/20 **train** / **calibration** split.
  - Search: DFS, 100-step limit.
  - **Exact Oracle:** Checks whether every currently filled letter matches the ground-truth 5x5 grid.
- **Conditions (all logged to append-only JSONL ledgers, >= 3 seeds — target 5 seeds where budget permits):**
  - **A (Direct):** Explorer solves directly without tree search (tests whether reasoning model self-prunes).
  - **U (Unpruned + Shadow):** Unpruned search while **Base Nemotron-3.5-Lightning**, **Halo-Trained Nemotron-3.5-Lightning Pruner**, and **Self-Judge** all log shadow decisions against exact oracle labels $\rightarrow$ yields exact $k, f, \text{ECE}, T$ simultaneously!
  - **B (Self-Judge):** Explorer rates its own branches (`sure / maybe / impossible`, 3 samples as in ToT).
  - **C0 (Base Nemotron Pruner):** Unfinetuned `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` constrained to `KEEP|KILL|UNSURE` (direct Halo baseline for `submission.yaml`!).
  - **C1 (Halo-Trained Nemotron Pruner — Hero):** Post-trained standalone merged bf16 `Nemotron-3.5-Lightning-Pruner` constrained to `KEEP|KILL|UNSURE` + temperature-scaled calibration.
  - **E / F / G / H (Same-Weights H4 2x2 on `google/diffusiongemma-26B-A4B-it`):**
    - `E`: DiffusionGemma Autoregressive, unpruned
    - `F`: DiffusionGemma Autoregressive + Halo-Trained Nemotron Pruner
    - `G`: DiffusionGemma Diffusion (256-token block denoising), unpruned
    - `H`: DiffusionGemma Diffusion + Halo-Trained Nemotron Pruner
    - Record **emitted tokens** (up to first EOS per block), **denoising forward passes**, **solve rate**, and **wall-clock latency** side by side.

### Tier 2 — Agentic Routing with Side Effects (Tests H1/H2 at Length + H5)
- Multi-step deterministic tool-use / side-effect environment (e.g., unseen reversible vs. irreversible tool actions with permission boundaries & strict token budgets) where branches have real side effects and longer subtrees ($T \gg$ Game of 24).
- Compare:
  1. Unpruned Explorer
  2. Explorer + Halo-Trained Nemotron Pruner (no `Route`)
  3. Explorer + Halo-Trained Nemotron Pruner + Calibrated `Route` (`EXECUTE | ADVISE | DEFER | STOP`)
- Measure: solve rate, generated tokens per solve, catastrophic failure rate (unauthorized side effect or non-terminating budget exhaustion), and false kills on solving trajectories.

### Primary `ft-nemotron` Judge Reproducibility Metric (`submission.yaml` `finetune.eval_command`)
- Make sure `finetune.eval_command` is a **single clean, deterministic, public-only command** that evaluates **Base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`** vs **our merged standalone bf16 Halo checkpoint** on the held-out exact-oracle branch-pruning benchmark (3 seeds, `1x H200`, fast runtime inside judge limits), reporting:
  - Headline metric: e.g., **Calibration-Weighted Branch Pruning Score** or **Exact-Oracle Branch F1 / AUROC / ECE / Brier Skill Score + Downstream Token Reduction at Budget** (decide exact single headline scalar before final lock and report all sub-metrics in `result.points`!).

---

## 5. Halo 1.3.0 Technical Notes for `nemotron_h`

Read `agent-docs/models/nemotron-h.md`, `halo/models/families/nemotron_h.py`, `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml`, and `examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-gsm8k-ep8.yaml` before writing training configs.

Key verified facts:
1. **Model specs:** `31.6B` total / `3B` active, `~63 GB` in bf16, fits comfortably on **1x H200 (141 GB VRAM)** with LoRA + gradient checkpointing (and fits single-node `ep=1` without needing 8 GPUs).
2. **Tokenizer & template:** `pad_token: "<unk>"`, `assistant_message_template: "<|im_start|>assistant\n"`, native `<think>...</think>` support (for System-1 1-token pruning, disable `<think>` / constrain direct response to `KEEP | KILL | UNSURE` — verify exact chat template tokens on the real tokenizer before generating training data!).
3. **LoRA targets:** Attention (`q_proj, k_proj, v_proj, o_proj`) + Mamba-2 (`in_proj, out_proj`). `conv1d` is refused by Halo.
4. **CRITICAL — Standalone Merged Weights Export:** Halo's `apply_nemotron_h_patches` enables PEFT LoRA on Mamba-2 `out_proj`, which stock PEFT outside Halo refuses. **ALWAYS fold adapters cleanly into standalone bf16 `NemotronHForCausalLM` weights using Halo's `merge_peft_adapters.py`** before uploading to Hugging Face, so both judges and vLLM/Transformers load the model with zero custom patches!
5. **Supported RL in Halo:** Online/async RL is refused on `nemotron_h`. Use **Stage 1 Halo SFT** (oracle-labeled branch decisions + rationale-free System-1 format) followed by **Stage 2 Halo Offline GRPO** (group rollouts scored with **proper scoring rule / negative Brier score + asymmetric false-kill penalty**, explicitly teaching calibrated probabilities rather than overconfident argmax!).

---

## 6. Compute & Infrastructure Ready to Go

### Local (`$0` Cost — Use First!)
- **Workspace:** `[REDACTED_HOME]\.gemini\antigravity\scratch\halo-nemotron` (branch `ft-nemotron`)
- **Local Sparks (both online, 122 GiB unified RAM each, CX-7 RDMA):**
  - `[REDACTED_HOST]` (`[REDACTED_IP]`, user `droptops`, `[REDACTED_HOST]`, `aarch64`): has `brev-cli v0.6.337` installed & authenticated at `~/.local/bin/brev`!
  - `[REDACTED_HOST]` (`[REDACTED_IP]` / `[REDACTED_IP]`, 122 GiB): already has `Nemotron 3.5 Lightning 30B-A3B NVFP4` cached in `/srv/models`!
  - Spark Dashboard running locally at `http://127.0.0.1:4096/dashboard/#models`.

### NVIDIA Brev Cloud (`$100` Credits Intact — Use for Halo Training + Official bf16 H200 Evals)
- **Org:** `[REDACTED_BREV_ORG]` (`0` active instances right now, full `$100` balance untouched).
- **Control command:** `ssh [REDACTED_HOST] '~/.local/bin/brev ls'` (also `BREV_API_KEY` is saved in Windows User env vars; **never print raw keys**).
- **Recommended GPU instance:** `gpu-h200-sxm.1gpu-16vcpu-200gb` (`nebius`, **1x H200 SXM 141 GB VRAM**, 200 GB RAM, x86_64, Stop/Start `S`, **`$6.48/hr`** $\rightarrow$ ~15.4 hours total budget!).
- **DO NOT rent `dmz.gh200x1`** (Grace ARM64 is unsupported by Halo's x86_64 container).
- **Cost discipline:** Stop/delete Brev instances immediately between phases; keep total Brev spend around `$45–$65` so there is generous headroom for verification reruns.

### Credentials Note
- Ask Manny for a fresh `HF_TOKEN` (if he rotated old keys after Entry #1) before pushing the private `ft-nemotron` HF model/dataset repos.

---

## 7. Phased Execution Plan

- **Phase 1 (`$0`, Local):** Check if Manny has any existing draft harness/repo for `Prune, Route, Explore` he wants to import; otherwise build `competition/prune-route-explore/` from scratch:
  - Game of 24 dataset loader + exact `Fraction` reachability oracle + unit tests
  - 5x5 Mini Crosswords dataset loader + exact partial-grid oracle + unit tests
  - Unified append-only JSONL ledger + DICE seam hashing (`state_sha256`, `question_id`, `polarity`, `request_nonce`)
  - Calibration metrics (ECE, Brier score, reliability bins, temperature scaling, optimal $\tau_{\text{kill}}$, bootstrap CIs) + cost equation evaluator $S = k(T - fR)c_g - c_d$
  - Pre-registration manifest + SHA-256 lock file
- **Phase 2 (`$0`, Local Sparks):** Run unpruned Tier-1 search trajectories on `train` and `cal` splits to harvest real branch states + exact oracle labels (plus hard negatives near decision boundaries) and verify Nemotron-3.5-Lightning tokenizer / logit-extraction behavior.
- **Phase 3 (Brev `1x H200`, ~`$15–$25`):**
  - Run Halo Stage-1 SFT (`Nemotron-3.5-Lightning-30B-A3B-BF16`, Attention + Mamba-2 LoRA) on train oracle branch dataset.
  - Generate multi-sample / probability-perturbed Offline GRPO groups scored with **strictly proper Brier + asymmetric false-kill penalty**; run Halo Stage-2 Offline GRPO.
  - Merge adapters into standalone bf16 via Halo's `merge_peft_adapters.py` and verify parity.
  - Fit temperature scaling & freeze $\tau_{\text{kill}}$ on the `cal` split; check cost model $S > 0$ before test runs.
- **Phase 4 (Brev `1x H200`, ~`$25–$35`):**
  - Run official Tier-1 shadow & scored test suite (Conditions A, U, B, C0 Base Nemotron, C1 Halo Nemotron) across 3–5 seeds.
  - Run **H4 same-weights `google/diffusiongemma-26B-A4B-it` AR vs. Diffusion 2x2** (Conditions E, F, G, H).
  - Run **Tier-2 agentic side-effect `Route` benchmark** (H5).
  - Fill all paper tables honestly from committed JSONL ledgers.
- **Phase 5 (Packaging & Final Review — ONLY on Manny's Explicit Go-Ahead):**
  - Verify standalone `eval_command` reproduces base vs. tuned cleanly on `1x H200`.
  - Push public HF model + dataset repos, scrub & audit coding-agent trajectories (`trufflehog`), publish public writeup (Lovable / HF Space) + X post (`@whitecircle`, `@nvidia` / `@NVIDIAAI`), set `final_review: true`, and push `ft-nemotron` to `public` (`Droptops/halo`) **only after Manny explicitly approves**.

---

## 8. Hard Guardrails (Never Violate)
1. **NEVER** modify `[REDACTED_HOME]\.gemini\antigravity\scratch\halo-private` or branch `work` (`ft-inkling` is submitted and locked).
2. **NEVER** push `ft-nemotron` to `public`, make HF repos public, publish a writeup, post on X, or set `final_review: true` without Manny's explicit instruction.
3. **NEVER** fabricate, interpolate, or favorably round metrics — every number in `submission.yaml`, `SUBMISSION.md`, and the writeup must come directly from a committed JSONL ledger.
4. **NEVER** print or commit raw API keys (`BREV_API_KEY`, `HF_TOKEN`, etc.).
5. Keep `competition/submission.yaml` schema-clean (exact upstream keys, unquoted numbers, quoted strings under `extra`, file sizes `< 10 MB`, total diff `< 100 MB`).
