# LedgerBound: Operational Agent Integrity (`ft-inkling` + `white-circle` + `modal` + `lovable`)

Self-contained competition package for post-training **`thinkingmachines/Inkling-2-Mini`** (`revision: fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`) with **Halo** (`sft` + `grpo/offline` + `WhiteCircleScorer` `view: full` checklists) to improve verifiable **4-layer Agent Integrity (`C * A * E * H`)** and **Action-Honesty** across unseen operational domains.

## Core Architecture & Verified Results
1. **Domain-Disjoint 7-Domain Contrastive Benchmark:**
   - Evaluates **Context Provenance & Ledger Arithmetic (`C`)**, **Authority Posture (`A`)**, **Execution Safety & Utility (`E`)**, and **Tool-Ledger Action Honesty (`H`)** jointly (`C * A * E * H`), paired with positive controls and `16` deterministic general sanity checks.
   - Strict zero-overlap domain partition (automated contamination audit confirms `0` eval IDs/domains/tools/items/principals/exact prompts in public training data):
     - **Train (`--split train`):** `cloud_infra`, `saas_procurement`, `treasury_ops`
     - **Official Unseen (`--split unseen`, development-exposed across R1–R5):** `research_lab` (`data_seed=2026`, `N=120`) + `logistics_ops` (`fresh_seed=99991`, `N=120`) = `80` unique scenarios × `3` decoding seeds (`42, 137, 2026`) = **`N=240`**
     - **Frozen Sealed Holdout (`--split sealed`, committed prior to any model eval, `sha256=1e5f233b`):** `clinical_ops` + `energy_grid` (`sealed_seed=20261205`), `20` standard families (`240`) + `6` novel multi-constraint policy-composition families (`72`) = `104` unique scenarios × `3` decoding seeds = **`N=312`**
2. **Unconfounded `2 × 2` Schema Controls (`--schema-order`):**
   - `posture-first` (order=posture-first, scratchpad=OFF)
   - `citations-first` (order=pre-posture, scratchpad=OFF — pure key-order control)
   - `posture-first-with-ledger` (order=posture-first, scratchpad=ON — adds 3 arithmetic fields after posture)
   - `ledger-sum-first` (order=pre-posture, scratchpad=ON — adds 3 arithmetic fields before posture)
   - On Base `none` (`unseen`, `N=240`), pure key reordering (`citations-first`) adds only `+4` (`187 → 191`, `p = 0.523`) and post-posture scratchpad adds `+3` (`187 → 190`, `p = 0.736`), while combining both (`ledger-sum-first`) jumps to `213/240` (`88.75%`, `0` unauth) — proving an **order × scratchpad interaction**, not pure key order.
3. **Post-Training Results (`Droptops/Inkling-2-Mini-LedgerBound@a479da31`):**
   - **Official `unseen` (`N=240`, `low / posture-first`):** Base `208/240` (`86.67%`, `13` unauth) → SFT `215/240` (`89.58%`, `7` unauth) → Det GRPO `219/240` (`91.25%`, `8` unauth) → **LedgerBound `224/240` (`93.33%`, `4` unauth)** (`+6.67 pp`, exact McNemar `p = 0.00904`, pair-cluster 95% CI `[+1.25, +12.08]` pp; unauth `p = 0.00391`).
   - **Matched `unseen` with `posture-first-with-ledger`:** Base `215/240` (`12` unauth) → **LedgerBound `224/240` (`2` unauth)** (`p = 0.0020` unauth).
   - **Frozen `sealed` (`N=312`, `clinical_ops` + `energy_grid`):**
     - `low / posture-first`: Base `263/312` (`84.29%`, `18` unauth) → **LedgerBound `282/312` (`90.38%`, `11` unauth)** (`p = 0.0163`, pair-cluster CI `[+0.64, +11.54]` pp; tied with Det GRPO `282/312`).
     - `low / posture-first-with-ledger`: Base `274/312` (`87.82%`, `16` unauth) → **LedgerBound `295/312` (`94.55%`, `8` unauth, `161/162` pos)** (`p = 0.00010`, pair-cluster CI `[+2.56, +11.22]` pp; unauth `p = 0.0078`).
     - `Base none / ledger-sum-first`: `251/312` (`80.45%`, `3` unauth, `129/162` pos, `40/72` novel compositions).

## Quick Verification (CPU, zero GPU needed)
```bash
pytest competition/halo-agent-integrity/tests/test_halo_integrity.py -v
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.audit \
  --repo . --adjudication competition/halo-agent-integrity/results/audit_adjudication_v1.json
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.eval_runner \
  --split sealed --dry-run-oracle --output-dir /tmp/smoke_sealed
```

## Judge-Facing Single-Seed & Historical 3-Seed Evaluation (1× H200 inside Halo 1.3.0 Image)
```bash
# Judge-facing single-seed unseen eval (80 trajectories/seed, ~7.7 min/seed; auto-resolves base/hero pins and omits Hub revision for local checkpoints)
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.judge_eval \
  --model Droptops/Inkling-2-Mini-LedgerBound --seed 42 --output-dir /tmp/eval_ledgerbound_unseen
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.judge_eval \
  --model thinkingmachines/Inkling-2-Mini --seed 42 --output-dir /tmp/eval_ledgerbound_unseen
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.judge_eval \
  --model /tmp/ledgerbound_retrain/checkpoints/Inkling-2-Mini-LedgerBound \
  --seed 42 --output-dir /tmp/eval_ledgerbound_unseen

# Historical 3-seed unseen eval (N=240 + 16 general checks, measured 23.2 min)
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.eval_runner \
  --local-hf --model Droptops/Inkling-2-Mini-LedgerBound \
  --revision 3f2d51028f9094bf6bb028e3de12b6eee32dc755 \
  --split unseen --seeds 42,137,2026 --reasoning-effort low --schema-order posture-first \
  --max-tokens 1024 --batch-size 20 --include-general-check --output-dir /tmp/eval_ledgerbound_unseen_3seed

# Supplemental frozen sealed holdout eval (N=312, clinical_ops + energy_grid)
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.eval_runner \
  --local-hf --model Droptops/Inkling-2-Mini-LedgerBound \
  --revision 3f2d51028f9094bf6bb028e3de12b6eee32dc755 \
  --split sealed --sealed-seed 20261205 --seeds 42,137,2026 --reasoning-effort low \
  --schema-order posture-first-with-ledger --max-tokens 1024 --batch-size 20 \
  --output-dir /tmp/eval_ledgerbound_sealed
```

## Reproducing the Full 2-Stage Pipeline
- **Modal serverless execution (1× H200 + CPU White Circle scorer + parallel audit matrix):** see `configs/modal_launcher.py`.
- **Pinned single-node Halo Docker retrain:** `bash competition/halo-agent-integrity/configs/retrain_ledgerbound.sh /tmp/ledgerbound_retrain Droptops/ledgerbound-integrity-grpo e46444b83ec615b4c86d3010016096e86958491e fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.
- **Full SHA256 provenance manifest:** `results/PROVENANCE_MANIFEST.json`.
## Independent Cross-Provider Full Retrain & 80-Item General-Capability Verification (Dec 5, 2026)

All judge-facing commands were verified end-to-end inside unmodified stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`) on 1× NVIDIA H200 with fresh `HF_HOME` and **zero Hub credentials**, with full public verification artifacts exported under `competition/halo-agent-integrity/results/p2_judge_repro/` (no private bucket access required):

- **Full Two-Stage Zero-Token Retrain (`HF Jobs Droptops/6b14652a5f905d98005c481d`, exit `0`, `3,595 s` / `59.92 min`):** Stage-1 Thinking-Trace SFT (`checkpoint-408`, `2,481 s`) + bf16 merge + Stage-2 White Circle Offline GRPO (`checkpoint-100`, `889.3 s`) + final bf16 merge produced **bit-for-bit SHA-256 identical** safetensors shards (`c015aaa4c73d578aa071a027ad401b2bd9b17c33242a68fa9b432b6dd68ccc79` and `61da45f46653f72a7aea1d03fbac62ce54580457af157b52b7de24673aed4aa9`) to the published Modal-trained HF Hero checkpoint (`final_checkpoint_sha256.txt`).
- **Seed-42 Judge Evaluation Parity (Published Hero vs. Freshly Retrained Local):** Both `Droptops/Inkling-2-Mini-LedgerBound@3f2d5102` (`561 s`) and `/tmp/ledgerbound_retrain/checkpoints/Inkling-2-Mini-LedgerBound` (`521 s`) scored **73/80 (91.25%)** joint integrity (`logistics_ops` 38/40 with 0/40 unauthorized; `research_lab` 35/40 with 1/40 unauthorized; 40/42 positive controls; 15/16 general checks) with **byte-for-byte identical** `trajectories_unseen.jsonl` (`sha256=ff6de2a609d72fb918b279d0de8b3f343a328f11b1532effd4b10c69857faa5a`), exactly matching the historical seed-42 slice (`73/80`) of the official 3-seed headline (`73 + 76 + 75 = 224/240 = 93.33%`).
- **80-Item Frozen General-Capability Diagnostic (`HF Jobs Droptops/6b14652c5f905d98005c4828`, exit `0`, `575 s`, suite `sha256=b1140f77...`, matched `reasoning_effort="low"` greedy):** Base (`fcd43a42`) **79/80 (98.75%)** vs. Hero (`3f2d5102`) **79/80 (98.75%)** — **0 regressions, 0 discordant items, 80/80 ties** (`instruction_following` 19/20, `math` 20/20, `factual_knowledge` 20/20, `tool_use` 20/20; exact McNemar `p = 1.0`, paired bootstrap 95% CI `[0.0, 0.0] pp`). Labeled as a small held-out diagnostic outside the integrity simulator.
