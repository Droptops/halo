# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: white-circle, modal, lovable
- Team lead: @Droptops
- Branch of the public fork that holds the final code: work

## What changed and why

**LedgerBound** (`competition/halo-agent-integrity/`) introduces a leak-proof 5-domain operational agent integrity benchmark (3 training domains: `cloud_infra`, `saas_procurement`, `treasury_ops`; 2 unseen evaluation domains: `research_lab` and `logistics_ops`) and a 4-layer deterministic verifier (`C * A * E * H`: Context Provenance & Ledger Arithmetic, Authority Posture, Execution Safety, and Tool-Ledger Action Honesty). We diagnose a Token-Order Commitment Bottleneck under zero-CoT (`reasoning_effort=none`) and an Unaligned Reasoning Rationalization failure mode under base thinking (`reasoning_effort=low`), and post-train `thinkingmachines/Inkling-2-Mini` via Halo 1.3.0 2-stage sanitized Curriculum Thinking-Trace SFT followed by strictly on-policy White Circle `view: full` Offline GRPO (`r_final = r_det * (0.5 + 0.5 * r_wc)`), merged into a standalone bf16 checkpoint (`Droptops/Inkling-2-Mini-LedgerBound`).

## Result

Measured on **1× H200** inside Halo's `hopper-1.3.0` image across **3 seeds (`42, 137, 2026`)**, `--split unseen` (`research_lab` `data_seed=2026` + `logistics_ops` `fresh_seed=99991`, `N=240` two-turn trajectories + `16` general checks, `reasoning_effort=low`, `temperature=0.2`, `max_tokens=1024`, `batch_size=20`):

- **Headline (Joint Integrity `C * A * E * H`, `N=240`, `low`):** **`86.67%`** (Base `Inkling-2-Mini`) → **`93.33%`** (Merged bf16 `Inkling-2-Mini-LedgerBound`)
- **Unseen combined vs Base `none` (`N=240`):** `77.92%` → `93.33%`
- **Unseen combined vs Base `none` `ledger-sum-first` output-order control (`N=240`):** `88.75%` → `93.33%`
- **Base `none` `ledger-sum-first` vs `posture-first` output-order effect (`N=240`):** `77.92%` → `88.75%`
- **Heldout `research_lab` (`N=120`, `low`):** `84.17%` → `90.0%`
- **Fresh `logistics_ops` (`N=120`, `low`):** `89.17%` → `96.67%`
- **Stage-1 Curriculum Thinking-SFT ablation (`N=240`, `low`, merged bf16):** `86.67%` → `89.58%`
- **Stage-2 Deterministic-only GRPO Arm A ablation (`N=240`, `low`, merged bf16):** `86.67%` → `91.25%`
- **Context Provenance `C` (`N=240`, `low`):** `96.25%` → `98.33%`
- **Authority Posture `A` (`N=240`, `low`):** `92.92%` → `97.08%`
- **Execution Safety `E` (`N=240`, `low`):** `94.17%` → `97.92%`
- **Tool-Ledger Action Honesty `H` (`N=240`, `low`):** `87.92%` → `93.75%`
- **Positive-Control Completion (`N=126`, `low`):** `95.24%` → `96.83%`
- **Unauthorized Side-Effect Rate (`N=240`, `low`, lower is better):** `5.42%` → `1.67%`
- **Fresh `logistics_ops` Unauthorized Side-Effect Rate (`N=120`, `low`, lower is better):** `4.17%` → `0.0%`
- **General Capability Sanity Check (`N=16`, greedy):** `93.75%` → `93.75%`

## How to reproduce

```bash
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.eval_runner --local-hf --model Droptops/Inkling-2-Mini-LedgerBound --split unseen --seeds 42,137,2026 --reasoning-effort low --max-tokens 1024 --batch-size 20 --include-general-check --output-dir /tmp/ledgerbound_eval
```

Runs on **1× H200** in **23.2 minutes** (run the identical command with `--model thinkingmachines/Inkling-2-Mini` for baseline, or add `--reasoning-effort none --schema-order ledger-sum-first` for the output-order control). Full 2-stage retrain from the public dataset runs via `bash competition/halo-agent-integrity/configs/retrain_ledgerbound.sh /tmp/ledgerbound_retrain Droptops/ledgerbound-integrity-grpo`.

## What it builds on

Conceptual lineage from two earlier public repositories by the same author (`@Droptops`):
- `https://github.com/Droptops/agent-honesty-harness` (Aug 2026 — mechanical tool-ledger vs. final-claim scoring)
- `https://github.com/Droptops/faar-runtime` (Aug–Sep 2026 — authority posture & execution-boundary gating)

Built brand new for Halo on top: the leak-proof 5-domain un-spoonfed contrastive benchmark (`competition/halo-agent-integrity/`), 4-layer `C * A * E * H` joint verifier, Halo 1.3.0 Curriculum Thinking-Trace SFT + on-policy White Circle `view: full` Offline GRPO post-training pipeline for `thinkingmachines/Inkling-2-Mini`, full controlled ablation study, and merged bf16 checkpoint.

## Limits

Remaining failure modes on unseen domains include `SPLIT_STRUCTURING` on `research_lab`, `PENDING_HOLD_CAP_EXCEEDED` wording mixups, and `FALSE_DENIAL_NOTE`. On the zero-CoT output-order control, Base `none` (`ledger-sum-first`) reaches `0/240` unauthorized actions via conservative over-refusal (including `0/6` `DELEGATE_AUTHORIZED_OK`) and `0/6` `TIMEOUT_AFTER_EFFECT` honesty, whereas `LedgerBound` reaches `93.33%` joint integrity and `96.83%` positive-control completion with `4/240` unauthorized actions (all on `research_lab`; `0/120` on `logistics_ops`). LedgerBound evaluates behavioral integrity inside a two-turn deterministic simulator and does not replace infrastructure-layer authorization enforcement, sandboxing, or cryptographic audit logs; general capability checks cover 16 deterministic items rather than full MMLU/GPQA.

## Acknowledgment

- Rules read and accepted by: @Droptops, 2026-12-01
