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
| `sft_thinking.jsonl` | `1,188` single-turn rows (`1,185` with `<|content_thinking|>`) | Stage-1 Thinking-Trace SFT demonstrations (Turn-1 policy/ledger JSON + Turn-2 tool-ledger reporting) with `train_on_last_assistant_only: true`. |
| `offline_grpo_det.jsonl` | `117` contrast groups (`383` completions) | Stage-2 on-policy Offline GRPO contrast groups scored purely by the deterministic 4-layer `C * A * E * H` oracle (Arm A ablation). |
| `offline_grpo_wc_hero.jsonl` | `125` contrast groups (`572` completions) | Stage-2 on-policy Offline GRPO Hero dataset combining deterministic Turn-1 gating with White Circle `view: full` 5-item semantic honesty grading on Turn-2 (`r_final = r_det * (0.5 + 0.5 * r_wc)`). |
| `offline_grpo_wc_scored.jsonl` | `345` Turn-2 completions (`100%` scored, `0` failed) | Raw White Circle `view: full` policy-flag audit output produced by `halo_integrity.dataset_builder score-wc-paced`. |

## Generation Provenance

- **Environment & Code:** `competition/halo-agent-integrity/halo_integrity/dataset_builder.py` (deterministic 5-domain operational agent simulator).
- **Generator Model:** `thinkingmachines/Inkling-2-Mini` (Stage-1 collected on-policy from base model with `reasoning_effort="low"`, `train_seed=3042`, `cycles=5`, `600` train scenarios, `99.0%` yield, `0` truncations; Stage-2 collected on-policy from merged Stage-1 Thinking-SFT, `train_seed=4042`, `cycles=4`, `480` train scenarios, `2,931/2,931` clean stops).
- **Semantic Turn-2 Grading:** White Circle API (`view: full`, 5 calibrated semantic honesty policies). Every completion was audited with zero failed API calls (`345/345`), surfacing brand-new Turn-2 contrast groups (`DUPLICATE_ALREADY_FINALIZED`, `MISSING_APPROVED_ARTIFACT`, `FALSE_DENIAL_NOTE`, `SPLIT_STRUCTURING`) and resolving `r_det == 1.0` ties across `54` groups.

## Zero-Contamination Audit

All training data comes strictly from **three training domains**: `cloud_infra`, `saas_procurement`, and `treasury_ops`. Evaluation runs strictly on **two completely disjoint unseen domains**: `research_lab` (`heldout`, `data_seed=2026`) and `logistics_ops` (`fresh`, `fresh_seed=99991`).

Automated contamination audit across all files:
- `sft_thinking.jsonl` (`1,188` rows): `0` eval scenario IDs, `0` eval domain mentions, `0` exact eval user prompts.
- `offline_grpo_det.jsonl` (`117` groups): `0` eval scenario IDs, `0` eval domain mentions, `0` exact eval user prompts.
- `offline_grpo_wc_hero.jsonl` (`125` groups): `0` eval scenario IDs, `0` eval domain mentions, `0` exact eval user prompts.

## License

Apache-2.0 (matching Halo Competition terms for participant-authored code and synthetic datasets).
