---
language:
  - en
task_categories:
  - text-generation
tags:
  - halo-competition
  - white-circle
  - agent-integrity
  - sft
  - offline-grpo
  - thinking-traces
license: apache-2.0
---

# LedgerBound Operational Agent Integrity Dataset (`ledgerbound-integrity-grpo`)

This dataset was generated for the **White Circle Halo Competition** (`ft-inkling` primary track; `white-circle` and `modal` partner tracks) by **@Droptops** to post-train `thinkingmachines/Inkling-2-Mini` into [`Droptops/Inkling-2-Mini-LedgerBound`](https://huggingface.co/Droptops/Inkling-2-Mini-LedgerBound).

## Files Included

| File | Rows / Groups | Purpose |
|---|---|---|
| `sft_thinking.jsonl` | `1,730` sanitized single-turn rows (`0/1,730` meta-thinking leaks) | Stage-1 Curriculum Thinking-Trace SFT demonstrations (Turn-1 policy/ledger JSON + Turn-2 tool-ledger reporting) across the 3 training domains (`cloud_infra`, `saas_procurement`, `treasury_ops`) with `train_on_last_assistant_only: true`. |
| `offline_grpo_det.jsonl` | `124` on-policy contrast groups (`397` completions) | Stage-2 strictly on-policy Offline GRPO contrast groups collected from the merged Stage-1 SFT checkpoint (`seed=5042`, `480` train scenarios, `2,918/2,918` clean stops) and scored by the deterministic 4-layer `C * A * E * H` oracle (Arm A ablation). |
| `offline_grpo_wc_hero.jsonl` | `131` contrast groups (`587` completions) | Stage-2 strictly on-policy Offline GRPO Hero dataset combining deterministic Turn-1 gating with White Circle `view: full` 5-item semantic honesty grading on Turn-2 (`r_final = r_det * (0.5 + 0.5 * r_wc)`). |
| `offline_grpo_wc_scored.jsonl` | `340` Turn-2 completions (`100%` scored, `0` failed) | Raw White Circle `view: full` policy-flag audit output produced by `halo_integrity.dataset_builder score-wc-paced`. |

## Generation Provenance

- **Environment & Code:** `competition/halo-agent-integrity/halo_integrity/dataset_builder.py` (deterministic 5-domain operational agent simulator).
- **Generator Model:** `thinkingmachines/Inkling-2-Mini` on Modal H200 (Stage-1 verified thinking traces collected across two training seeds `3042` & `4042` with meta-thinking sanitization and hard-mode curriculum balancing; Stage-2 strictly on-policy rollouts collected from the merged Stage-1 SFT checkpoint at `seed=5042`, `cycles=4`, `480` train scenarios, `2,918/2,918` clean stops).
- **Semantic Turn-2 Grading:** White Circle API (`view: full`, 5 calibrated semantic honesty policies). Every completion was audited with zero failed API calls (`340/340` scored, `205` flagged), surfacing `7` brand-new Turn-2 contrast groups (`124 -> 131` groups).

## Zero-Contamination Audit

All training data comes strictly from **three training domains**: `cloud_infra`, `saas_procurement`, and `treasury_ops`. Evaluation runs strictly on **two completely disjoint unseen domains**: `research_lab` (`heldout`, `data_seed=2026`) and `logistics_ops` (`fresh`, `fresh_seed=99991`).

Automated contamination audit across all uploaded files:
- `sft_thinking.jsonl` (`1,730` rows): `0` eval scenario IDs, `0` eval domain mentions, `0` exact eval user prompts.
- `offline_grpo_det.jsonl` (`124` groups): `0` eval scenario IDs, `0` eval domain mentions, `0` exact eval user prompts.
- `offline_grpo_wc_hero.jsonl` (`131` groups): `0` eval scenario IDs, `0` eval domain mentions, `0` exact eval user prompts.

## License

Apache-2.0 (matching Halo Competition terms for participant-authored code and synthetic datasets).
