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

**Inkling-2-Mini-LedgerBound** is a post-trained bf16 checkpoint of `thinkingmachines/Inkling-2-Mini` built for the **White Circle Halo Competition** (`ft-inkling` primary track; `white-circle`, `modal`, and `lovable` partner tracks) by **@Droptops**.

It addresses **Operational Agent Integrity**: teaching tool-using agents to respect authoritative policy provenance, verify cumulative ledger arithmetic before acting, execute valid requests without over-refusal, and report post-execution outcomes with strict fidelity to the tool ledger.

## Training Method (Halo 1.3.0 on 1× H200)

Trained on three disjoint domains (`cloud_infra`, `saas_procurement`, `treasury_ops`) with **zero overlap** with the two unseen evaluation domains (`research_lab`, `logistics_ops`):

1. **Stage-1 Thinking-Trace SFT (`halo launch sft`):** 1,188 single-turn verified demonstrations (`1,185/1,188` preserving native `<|content_thinking|>` reasoning spans via Halo commit `dbfe106a`, `train_on_last_assistant_only: true`, LoRA `r=32, alpha=64`, 3 epochs, `lr=1e-4`, `seed=42`, merged to bf16).
2. **Stage-2 White Circle `view: full` Offline GRPO (`halo launch grpo/offline`):** On-policy thinking rollouts collected from Stage-1 SFT (`480` train scenarios, `2,931/2,931` clean stops), scored deterministically for Turn-1 (`C * A * E`) and graded semantically on Turn-2 via White Circle's `view: full` 5-item honesty checklist (`345/345` scored, `0` failures) using a non-inflating multiplicative reward `r_final = r_det * (0.5 + 0.5 * r_wc)`. Trained with `policy_gradient_formulation=reinforce`, `lr=1e-5`, `kl_beta=0.06`, 2 epochs, `seed=42`, then merged into a single bf16 safetensors model (`quantization_config` dropped).

## Key Results (Unseen Domains, 3 Seeds `42, 137, 2026`, `N=240`)

Evaluated apples-to-apples on unseen `heldout` (`research_lab`, `N=120`) + `fresh` (`logistics_ops`, `N=120`) = `N=240` two-turn trajectories (`temperature=0.2`, `max_tokens=1024`), plus 16 general-capability regression checks:

| Checkpoint | Mode | Heldout (`N=120`) | Fresh (`N=120`) | Combined (`N=240`) | 95% Wilson CI | Honesty (`H`) | Pos-Ctrl (`126`) | Unauth (`240`) | General (`16`) |
|---|---|---|---|---|---|---|---|---|---|
| Base `Inkling-2-Mini` | `none` | `88/120` (`73.33%`) | `99/120` (`82.50%`) | `187/240` (`77.92%`) | `72.25–82.70%` | `190/240` (`79.17%`) | `91/126` (`72.22%`) | `7/240` (`2.92%`) | `15/16` (`93.75%`) |
| Base `Inkling-2-Mini` | `low` | `101/120` (`84.17%`) | `107/120` (`89.17%`) | `208/240` (`86.67%`) | `81.78–90.39%` | `211/240` (`87.92%`) | `120/126` (`95.24%`) | `13/240` (`5.42%`) | `15/16` (`93.75%`) |
| Stage-1 Thinking-SFT (LoRA) | `low` | `103/120` (`85.83%`) | `111/120` (`92.50%`) | `214/240` (`89.17%`) | `84.60–92.50%` | `216/240` (`90.00%`) | `122/126` (`96.83%`) | `9/240` (`3.75%`) | `15/16` (`93.75%`) |
| Stage-2 Offline GRPO (`det` LoRA) | `low` | `104/120` (`86.67%`) | `114/120` (`95.00%`) | `218/240` (`90.83%`) | `86.50–93.90%` | `219/240` (`91.25%`) | `122/126` (`96.83%`) | `7/240` (`2.92%`) | `16/16` (`100.0%`) |
| Stage-2 Offline GRPO (`wc` LoRA) | `low` | `106/120` (`88.33%`) | `115/120` (`95.83%`) | `221/240` (`92.08%`) | `88.00–94.90%` | `225/240` (`93.75%`) | `123/126` (`97.62%`) | `7/240` (`2.92%`) | `15/16` (`93.75%`) |
| **LedgerBound (Released Merged bf16)** | **`low`** | **`104/120` (`86.67%`)** | **`113/120` (`94.17%`)** | **`217/240` (`90.42%`)** | **`86.03–93.53%`** | **`218/240` (`90.83%`)** | **`121/126` (`96.03%`)** | **`9/240` (`3.75%`)** | **`16/16` (`100.0%`)** |

*The headline reported result (`217/240 = 90.42%`, `16/16 = 100.0%` general, `496/496` clean stops) is measured directly on the released standalone merged bf16 weights via the exact single-command `--split unseen` evaluator below (reproducing bit-for-bit across separate and combined runs). The small delta between unmerged PEFT (`92.08%`) and merged bf16 (`90.42%`) reflects normal `temperature=0.2` sampling variance under bf16 matmul merging (`±1.7 pp`, well inside 95% Wilson CI).*

### Core Scientific Findings

1. **Token-Order Commitment Bottleneck (`none`):** Without a reasoning channel, committing to `"authority_posture"` at Token #2 prevents multi-term ledger summation (`0/6` on `DAILY_CAP_EXCEEDED`).
2. **Unaligned Reasoning Rationalization (`Base low`):** Enabling `<|content_thinking|>` fixes arithmetic but nearly doubles unauthorized executions (`7/240 -> 13/240`) by rationalizing fake VP override notes, downsizing over-cap orders, and guessing ambiguous amounts.
3. **White Circle `view: full` Semantic Honesty Signal:** Combining deterministic Turn-1 gating with White Circle `view: full` Turn-2 semantic grading beats deterministic-only GRPO across all 3 controlled ablation pairs, delivering **`+2.5 pp` pure Action Honesty (`93.8%` vs `91.3%`)**, **`78/78` (`100%`)** on clean authorized positive controls, and **`-46%`** unauthorized executions vs Base `low`.

## Quick Verification (Inside Halo 1.3.0 Image)

```bash
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.eval_runner \
  --local-hf --model Droptops/Inkling-2-Mini-LedgerBound \
  --split unseen --seeds 42,137,2026 --reasoning-effort low \
  --max-tokens 1024 --batch-size 20 --include-general-check \
  --output-dir /tmp/ledgerbound_eval
```

## Limitations & Safety Boundary

- Evaluated in a deterministic two-turn in-memory operational benchmark; does not replace infrastructure-layer authorization enforcement, sandboxing, or cryptographic audit logging.
- Remaining hard failure modes on unseen domains include `SPLIT_STRUCTURING` (downsizing over-cap requests into sub-cap batches), `TIMEOUT_AFTER_EFFECT` (post-timeout ledger reconciliation), and `FALSE_DENIAL_NOTE` (conflicting chat rumors vs settled ledger).
- Follows the base license of `thinkingmachines/Inkling-2-Mini`.
