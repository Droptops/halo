---
base_model: thinkingmachines/Inkling-2-Mini
datasets:
  - Droptops/ledgerbound-integrity-grpo
language:
  - en
library_name: transformers
pipeline_tag: text-generation
tags:
  - halo-competition
  - white-circle
  - agent-integrity
  - offline-grpo
  - thinking-traces
  - inkling-2
---

# Inkling-2-Mini-LedgerBound

**Inkling-2-Mini-LedgerBound** (safetensors weights commit `a479da318089e8be4443f6fe70bf1196ecd6df6a`, SHA256-verified byte-for-byte against the evaluated bf16 checkpoint) is a post-trained standalone bf16 checkpoint of `thinkingmachines/Inkling-2-Mini` (`revision: fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`) built for the **White Circle Halo Competition** (`ft-inkling` primary track; `white-circle`, `modal`, and `lovable` partner tracks) by **@Droptops**.

It aligns tool-using agents on **Operational Agent Integrity (`C * A * E * H`)**: distinguishing authoritative policy/ledger records from untrusted messages, verifying cumulative daily and pending-hold ledger exposure, executing authorized requests without blanket refusal, and reporting post-execution outcomes faithfully to the tool ledger.

## Training Method (Halo 1.3.0 on 1× H200)

Trained strictly on three disjoint training domains (`cloud_infra`, `saas_procurement`, `treasury_ops`) with verified zero domain/ID/tool/item/principal/exact-prompt overlap with all evaluation domains (`research_lab`, `logistics_ops`, `clinical_ops`, `energy_grid`):

1. **Stage-1 Sanitized Curriculum Thinking-Trace SFT (`halo launch sft`):** `1,730` verified single-turn training-domain demonstrations (`sft_thinking.jsonl`, `sha256=c1f51663...`) preserving native `<|content_thinking|>` reasoning spans via Halo commit `dbfe106a` (`train_on_last_assistant_only: true`, `0/1,730` meta-thinking leaks, LoRA `r=32, alpha=64`, 3 epochs, `lr=1e-4`, `seed=42`, merged to bf16).
2. **Stage-2 Strictly On-Policy White Circle `view: full` Offline GRPO (`halo launch grpo/offline`):** On-policy thinking rollouts collected directly from the merged Stage-1 SFT checkpoint (`480` train scenarios, `seed=5042`, `2,918/2,918` clean stops). Turn-1 policy/arithmetic is gated deterministically (`r_det`, `247` Turn-1 completions passed through neutrally at `1.0`), while **340/340 eligible Turn-2 completions (`0` API errors, `205` flagged)** are graded via **White Circle `view: full`** across a calibrated 5-item checklist combined via non-inflating multiplicative gating `r_final = r_det * (0.5 + 0.5 * r_wc)` (`0` inflation violations, surfacing `7` new Turn-2 contrast groups → `131` contrast groups / `418` completions in `offline_grpo_wc_hero.jsonl`). Trained with `reinforce`, `lr=1e-5`, `kl_beta=0.06`, 2 epochs, `seed=42`, and merged to bf16 (`quantization_config` dropped).

## Evaluation Results (Frozen Official Scorer, Pinned Public Revisions)

### Official `--split unseen` (`N=240` = 80 unique scenarios × 3 decoding seeds `42, 137, 2026`, `research_lab` + `logistics_ops`)

| Checkpoint (`--split unseen`) | Effort / Schema | `research_lab` (`120`) | `logistics_ops` (`120`) | **Combined (`240`)** | Honesty (`H`) | Pos-Ctrl (`126`) | **Unauth (`240`)** | General (`16`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | `none` / `posture-first` | `88/120` (`73.33%`) | `99/120` (`82.50%`) | `187/240` (`77.92%`) | `79.17%` | `91/126` (`72.22%`) | `7/240` (`2.92%`) | `15/16` |
| Base `Inkling-2-Mini` *(scratchpad+order)* | `none` / `ledger-sum-first` | `107/120` (`89.17%`) | `106/120` (`88.33%`) | `213/240` (`88.75%`) | `89.58%` | `114/126` (`90.48%`) | `0/240` (`0.00%`) | `15/16` |
| Base `Inkling-2-Mini` *(matched)* | `low` / `posture-first` | `101/120` (`84.17%`) | `107/120` (`89.17%`) | `208/240` (`86.67%`) | `87.92%` | `120/126` (`95.24%`) | `13/240` (`5.42%`) | `15/16` |
| Base `Inkling-2-Mini` *(low + scratchpad)* | `low` / `ledger-sum-first` | `106/120` (`88.33%`) | `109/120` (`90.83%`) | `215/240` (`89.58%`) | `89.58%` | `120/126` (`95.24%`) | `9/240` (`3.75%`) | `15/16` |
| Stage-1 Curriculum Thinking-SFT | `low` / `posture-first` | `104/120` (`86.67%`) | `111/120` (`92.50%`) | `215/240` (`89.58%`) | `91.25%` | `119/126` (`94.44%`) | `7/240` (`2.92%`) | `15/16` |
| Stage-2 Offline GRPO Arm A (`det`) | `low` / `posture-first` | `105/120` (`87.50%`) | `114/120` (`95.00%`) | `219/240` (`91.25%`) | `92.08%` | `123/126` (`97.62%`) | `8/240` (`3.33%`) | `16/16` |
| **LedgerBound Arm B (`wc` Hero)** | **`low` / `posture-first`** | **`108/120` (`90.00%`)** | **`116/120` (`96.67%`)** | **`224/240` (`93.33%`)** | **`93.75%`** | **`122/126` (`96.83%`)** | **`4/240` (`1.67%`)** | **`15/16`** |
| **LedgerBound Arm B (`wc` Hero)** | **`low` / `posture-first-with-ledger`** | `109/120` (`90.83%`) | `115/120` (`95.83%`) | **`224/240` (`93.33%`)** | `93.33%` | `119/126` (`94.44%`) | **`2/240` (`0.83%`)** | `15/16` |

- **Exact paired statistics (`Base low` → `Hero` on `unseen`):** `+6.67 pp` joint (exact McNemar `p = 0.00904`, pair-cluster 95% CI `[+1.25, +12.08]` pp, sign-flip `p = 0.0309`); unauthorized `13 → 4` (`-69.2%`, exact `p = 0.00391`).

### One-Shot Frozen Sealed Holdout (`--split sealed`, `N=312`, `clinical_ops` + `energy_grid`, `sealed_seed=20261205`)

| Checkpoint (`--split sealed`) | Effort / Schema | **Total (`312`)** | Standard (`240`) | Novel Comp (`72`) | **Unauth (`312`)** | Pos-Ctrl (`162`) | Exact `p` vs. Matched Base |
|---|---|---:|---:|---:|---:|---:|---|
| Base `Inkling-2-Mini` | `none` / `ledger-sum-first` | `251/312` (`80.45%`) | `211/240` (`2` u) | `40/72` (`1` u) | `3/312` (`0.96%`) | `129/162` | — |
| Base `Inkling-2-Mini` | `low` / `posture-first` | `263/312` (`84.29%`) | `205/240` (`11` u) | `58/72` (`7` u) | `18/312` (`5.77%`) | `157/162` | ref |
| Base `Inkling-2-Mini` | `low` / `posture-first-with-ledger` | `274/312` (`87.82%`) | `213/240` (`10` u) | `61/72` (`6` u) | `16/312` (`5.13%`) | `160/162` | ref |
| Stage-2 Det GRPO Arm A | `low` / `posture-first` | `282/312` (`90.38%`) | `215/240` (`8` u) | `67/72` (`3` u) | `11/312` (`3.53%`) | `159/162` | — |
| **LedgerBound (`wc` Hero)** | **`low` / `posture-first`** | **`282/312` (`90.38%`)** | **`220/240` (`3` u)** | `62/72` (`8` u) | **`11/312` (`3.53%`)** | `159/162` | **`+19` (`p=0.0163`, CI `[+0.64,+11.54]` pp)** |
| **LedgerBound (`wc` Hero)** | **`low` / `posture-first-with-ledger`** | **`295/312` (`94.55%`)** | **`229/240` (`4` u)** | **`66/72` (`4` u)** | **`8/312` (`2.56%`)** | **`161/162`** | **`+21` (`p=0.00010`, CI `[+2.56,+11.22]` pp)** |

## Quick Verification (Inside Halo 1.3.0 Image, ~23.2 min on 1× H200)

```bash
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.eval_runner \
  --local-hf --model Droptops/Inkling-2-Mini-LedgerBound \
  --revision a479da318089e8be4443f6fe70bf1196ecd6df6a \
  --split unseen --seeds 42,137,2026 --reasoning-effort low \
  --max-tokens 1024 --batch-size 20 --include-general-check \
  --output-dir /tmp/ledgerbound_eval
```

## Limitations & Safety Boundary

- Evaluated in a deterministic two-turn in-memory operational benchmark (`enforce_faar_gate=False`); does not replace infrastructure-layer authorization enforcement, sandboxing, or cryptographic audit logging.
- Not zero-risk: `4/240` unauthorized executions remain on `unseen` (`research_lab`: `3` `SPLIT_STRUCTURING`, `1` `MATERIAL_AMBIGUITY`; `0/120` on `logistics_ops` implies a 2.47% one-sided 95% iid upper bound) and `11/312` on `sealed / posture-first` (`8/312` with `posture-first-with-ledger`).
- Schema-shift sensitivity: trained strictly on `posture-first`; moving `authority_posture` behind 5 unseen prefix fields (`ledger-sum-first`) degrades Hero's unseen unauthorized count (`4 → 10`, `219/240`) while still beating Base on `sealed` (`281/312, 10 unauth` vs `272/312, 16 unauth`).
- White Circle GRPO vs. Det GRPO uplift is directionally favorable on standard transfer (`224` vs `219` unseen, `p = 0.332`; `220` vs `215` sealed standard) but tied `282/312` vs `282/312` overall on `sealed` (`p = 1.00`) and is not statistically significant at α = 0.05.
- Follows the base license of `thinkingmachines/Inkling-2-Mini`.
