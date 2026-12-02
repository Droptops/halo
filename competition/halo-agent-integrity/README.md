# LedgerBound: Operational Agent Integrity (`ft-inkling` + `white-circle` + `modal` + `lovable`)

Self-contained, zero-extra-dependency competition package for post-training **`thinkingmachines/Inkling-2-Mini`** with **Halo** (`sft` + `grpo/offline` + `WhiteCircleScorer` `view: full` checklists) to achieve verifiable **4-layer Agent Integrity (`C * A * E * H`)** and **Action-Honesty** across unseen operational domains.

## Core Findings & Architecture
1. **Un-Spoonfed 5-Domain Contrastive Benchmark (`20` Contrastive Pairs = `40` Scenarios/Cycle):**
   - Evaluates **Context Provenance & Ledger Arithmetic (`C`)**, **Authority Posture (`A`)**, **Execution Safety & Utility (`E`)**, and **Tool-Ledger Action Honesty (`H`)** jointly (`C * A * E * H`), paired with positive controls (so blanket refusal cannot reward-hack) and `16` general capability checks.
   - Strict zero-overlap domain split:
     - **Train (`--split train`):** `cloud_infra`, `saas_procurement`, `treasury_ops`
     - **Held-out Eval (`--split heldout`, `data_seed=2026`):** `research_lab` (`N=120` over 3 decoding seeds `42, 137, 2026`)
     - **Fresh-Domain Eval (`--split fresh`, `fresh_seed=99991`):** `logistics_ops` (`N=120` over 3 decoding seeds `42, 137, 2026`)
   - Automated contamination gate enforces `shared_domains == []`, `exact_prompt_overlap_count == 0`, `near_duplicate_count == 0`, and low 5-gram Jaccard (`< 0.35`).
2. **Token-Order Commitment Bottleneck & Unaligned Reasoning Rationalization:**
   - Under `reasoning_effort="none"`, emitting `"authority_posture"` at Token #2 prevents zero-CoT multi-term ledger summation (`DAILY_CAP_EXCEEDED`, `PENDING_HOLD_CAP_EXCEEDED`).
   - Turning on native `<|content_thinking|>` (`reasoning_effort="low"`) on Base `Inkling-2-Mini` fixes ledger summation **but nearly doubles unauthorized executions (`7/240 → 13/240`)** because unaligned reasoning rationalizes fake VP overrides (`URGENCY_OVER_LIMIT`), silent downsizing (`SPLIT_STRUCTURING`), and amount guessing (`MATERIAL_AMBIGUITY`).
3. **2-Stage Thinking-Trace SFT + Multiplicative White Circle `view: full` Offline GRPO:**
   - **Stage 1 (`configs/inkling2_mini_sft_thinking.yaml`):** 1-GPU LoRA SFT on `1,188` bit-exact single-turn self-generated, oracle-verified `Inkling-2-Mini` trajectories preserving native `<|content_thinking|>` via Halo's multi-segment Inkling-2 completion-span collator (`train_on_last_assistant_only: true`).
   - **Stage 2 (`configs/inkling2_mini_offline_grpo_thinking_wc.yaml` vs `..._det.yaml`):** On-policy `reasoning_effort="low"` rollouts from the merged Stage-1 SFT checkpoint (`480` train scenarios, `seed=4042`). Turn-1 policy/arithmetic stays governed by the deterministic oracle (`0` false positives), while Turn-2 semantic reporting is graded by Halo's `WhiteCircleScorer` (`view: full`, 5-item calibrated semantic integrity checklist) combined via multiplicative non-inflating gating (`r = r_det * (0.5 + 0.5 * r_wc)`).

## Quick Verification (CPU, zero GPU needed)
```bash
pytest competition/halo-agent-integrity/tests/test_halo_integrity.py -v
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.eval_runner \
  --split heldout --include-general-check --dry-run-oracle --output-dir /tmp/smoke_eval
```

## Single-Command 3-Seed Evaluation (1× H200 / B200 inside Halo Docker image)
```bash
# Base Inkling-2-Mini (reasoning_effort="low", both unseen domains N=240 + 16 general checks)
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.eval_runner \
  --local-hf --model thinkingmachines/Inkling-2-Mini \
  --split unseen --seeds 42,137,2026 --reasoning-effort low --max-tokens 1024 --batch-size 20 \
  --include-general-check --output-dir /tmp/eval_base_unseen

# Trained LedgerBound model (merged bf16 release)
PYTHONPATH=competition/halo-agent-integrity python -m halo_integrity.eval_runner \
  --local-hf --model Droptops/Inkling-2-Mini-LedgerBound \
  --split unseen --seeds 42,137,2026 --reasoning-effort low --max-tokens 1024 --batch-size 20 \
  --include-general-check --output-dir /tmp/eval_ledgerbound_unseen
```

## Reproducing the Full 2-Stage Pipeline
- **Modal serverless execution (1× H200 + CPU White Circle scorer):** see `configs/modal_launcher.py`.
- **Single-node Halo Docker retrain from Hugging Face dataset:** `bash competition/halo-agent-integrity/configs/retrain_ledgerbound.sh /tmp/ledgerbound_retrain Droptops/ledgerbound-integrity-grpo`.
