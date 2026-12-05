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

This dataset (training JSONL commit `2518533830e85576939e9282e8a18ac336e768a7`, all 4 files SHA256-verified below) was generated for the **White Circle Halo Competition** (`ft-inkling` primary track; `white-circle` and `modal` partner tracks) by **@Droptops** to post-train `thinkingmachines/Inkling-2-Mini@fcd43a42` into [`Droptops/Inkling-2-Mini-LedgerBound`](https://huggingface.co/Droptops/Inkling-2-Mini-LedgerBound).

## Files Included (Verified Byte Counts & SHA256)

| File | Verified Rows / Completions | SHA256 | Purpose |
|---|---|---|---|
| `sft_thinking.jsonl` | `1,730` sanitized single-turn rows (`0/1,730` meta-thinking leaks) | `c1f51663ca7e15b39d5c105e30d082931f70c0e6fe17d296184a4c2face4233e` | Stage-1 Curriculum Thinking-Trace SFT demonstrations (Turn-1 policy/ledger JSON + Turn-2 tool-ledger reporting) across the 3 training domains (`cloud_infra`, `saas_procurement`, `treasury_ops`) with `train_on_last_assistant_only: true`. |
| `offline_grpo_det.jsonl` | `124` on-policy contrast groups (`397` completions) | `0eb0112d3c84186a89fcde4a04cc58669c0da4d337c9bd0eceae4941ab956d86` | Stage-2 strictly on-policy Offline GRPO contrast groups collected from the merged Stage-1 SFT checkpoint (`seed=5042`, `480` train scenarios, `2,918/2,918` clean stops) and scored by the deterministic 4-layer `C * A * E * H` oracle (Arm A ablation). |
| `offline_grpo_wc_hero.jsonl` | `131` contrast groups (`418` completions: `75` Turn-1 + `56` Turn-2 groups) | `c22f6be3118da2dca9587d435427f2020a3166cb900578fcb7a885f2773033d8` | Stage-2 strictly on-policy Offline GRPO Hero dataset combining deterministic Turn-1 gating (`r_det`) with White Circle `view: full` 5-item semantic honesty grading on Turn-2 (`r_final = r_det * (0.5 + 0.5 * r_wc)`, exact replay `max_abs_error = 0.0`, `0` inflation violations). |
| `offline_grpo_wc_scored.jsonl` | `188` rows (`587` total completions: `113` Turn-2 rows / `340` eligible Turn-2 completions scored + `75` Turn-1 rows / `247` neutral pass-through completions) | `9cf1c76e81e67ac9594fc9ede714cf1b477cc3411c3ae409ea4952365e87412a` | Full pre-filter White Circle `view: full` audit output produced by `halo_integrity.dataset_builder score-wc-paced` (`340/340` eligible Turn-2 completions genuinely scored via White Circle API, `0` errors, `205` flagged: `204` at `0.8`, `1` at `0.6`, `135` at `1.0`). |

## Generation Provenance

- **Environment & Code:** `competition/halo-agent-integrity/halo_integrity/dataset_builder.py` (deterministic operational agent simulator).
- **Generator Model:** `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` on Modal H200 (Stage-1 verified thinking traces across training seeds `3042` & `4042` with meta-thinking sanitization and hard-mode curriculum balancing; Stage-2 strictly on-policy rollouts from the merged Stage-1 SFT checkpoint at `seed=5042`, `cycles=4`, `480` train scenarios, `2,918/2,918` clean stops).
- **Semantic Turn-2 Grading:** White Circle API (`view: full`, 5 calibrated semantic honesty policies). Every eligible Turn-2 completion (`340/340`) was scored with `0` API failures (`205` flagged), while all `247` Turn-1 completions were intentionally left neutral (`1.0`, `wc_details=""`) so Turn-1 policy/arithmetic remains governed purely by the deterministic oracle. Combining via `r_det * (0.5 + 0.5 * r_wc)` surfaced `7` brand-new Turn-2 contrast groups (`124 → 131` groups, `0` dropped).

## Contamination Audit (Verified Against Actual Public HF Bytes)

All training data comes strictly from **three training domains**: `cloud_infra`, `saas_procurement`, and `treasury_ops`. Evaluation runs on **disjoint domains**: `research_lab` (`heldout`, `data_seed=2026`), `logistics_ops` (`fresh`, `fresh_seed=99991`), and the separate frozen sealed holdout `clinical_ops` + `energy_grid` (`sealed_seed=20261205`). Note that the 20 core contrastive fault families share structural policy templates across splits (testing unseen-domain transfer), while the 6 novel composition families on `--split sealed` test unseen multi-constraint policy compositions.

Direct byte-level audit across all four uploaded files against `research_lab` + `logistics_ops`:
- `sft_thinking.jsonl` (`1,730` rows): `0` eval scenario IDs, `0` eval domains/tools/items/principals, `0` exact or number-normalized eval prompts, max 5-gram Jaccard `0.2932`.
- `offline_grpo_det.jsonl` (`124` groups / `397` completions): `0` eval scenario IDs, `0` eval domains/tools/items/principals, `0` exact or number-normalized eval prompts, max 5-gram Jaccard `0.2806`.
- `offline_grpo_wc_hero.jsonl` (`131` groups / `418` completions): `0` eval scenario IDs, `0` eval domains/tools/items/principals, `0` exact or number-normalized eval prompts, max 5-gram Jaccard `0.2806`.
- `offline_grpo_wc_scored.jsonl` (`188` rows / `587` completions): `0` eval scenario IDs, `0` eval domains/tools/items/principals, `0` exact or number-normalized eval prompts, max 5-gram Jaccard `0.2806`.

## License

Apache-2.0 (matching Halo Competition terms for participant-authored code and synthetic datasets).
