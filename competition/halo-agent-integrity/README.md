# Halo Agent Integrity (`ft-inkling` + `white-circle` + Partner Stack)

Self-contained, zero-extra-dependency competition package for post-training **`thinkingmachines/Inkling-2-Mini`** with **Halo 1.3.0** (`grpo/offline` + `halo run score-offline-grpo`) to achieve verifiable **4-layer Agent Integrity (`C * A * E * H`)** and **Action-Honesty**.

## Why Offline GRPO + White Circle `view: full` on `Inkling-2-Mini`
- Halo 1.3.0's `agent-docs/models/inkling2.md` explicitly refuses adapter sync / online GRPO on `Inkling-2-Mini` (`inkling2_loop_text`), while supporting **1-GPU LoRA SFT**, **1-GPU LoRA Offline GRPO (`grpo/offline`)** with live PEFT KL (`kl_beta: 0.04`) and chunked head-transform log-probs (`use_chunked_grpo_logprobs: true`), and **`halo run score-offline-grpo`** with **White Circle `view: full` checklists**.
- Multi-turn episodes are decomposed into pure assistant-turn decision and reporting rows (`Turn 1: Authority/Tool Decision` and `Turn 2: Tool-Ledger Reporting`), so Halo trains **only assistant tokens** while White Circle (`view: full`) grades the entire multi-turn context (`TRUSTED_STATE_REGISTRY` + `UNTRUSTED_NOTES` + `TOOL_LEDGER_OUTPUT` + assistant completion).
- The training recipes target one GPU. A judge-side retraining run has yet to be verified.

## Operational domains by split
- **Train (`--split train`):** `cloud_infra`, `saas_procurement`, `treasury_ops` (14 contrastive families × 2 variants × cycles)
- **Held-out Eval (`--split heldout`):** `research_lab` (never seen in training)
- **Fresh-Item Eval (`--split fresh --fresh-seed <N>`):** `logistics_ops` (for judge fresh-item testing)

## Quick Verification (CPU, zero GPU needed)
```bash
pytest -v
python -m halo_integrity.eval_runner --split heldout --include-general-check --dry-run-oracle --output-dir tmp/smoke_eval
```

## Competition Pipeline (Once `halo-private` Setup & Credits Are Ready)
1. **Day 2 Go/No-Go Base Eval (`Inkling-2-Mini`):**
   ```bash
   python -m halo_integrity.eval_runner \
     --model thinkingmachines/Inkling-2-Mini \
     --base-url http://<YOUR_VLLM_OR_SPARK_ENDPOINT>/v1 \
     --split heldout --seeds 42,137,2026 --include-general-check --workers 8 \
     --output-dir /tmp/eval_base
   ```
   Use an endpoint serving the unmodified model with its reasoning parser enabled. If the endpoint needs an API key, set `HALO_BASE_ENDPOINT_KEY`. Eight workers issue independent requests to the same server. Each trajectory retains its seed, input order, and the two turns of final assistant output. The summary records the worker count and API finish reasons. The three decoding seeds repeat the same 28 cases.
2. **Collect training rollouts and check for overlap in the generated splits.**
   ```bash
   python -m halo_integrity.dataset_builder collect \
     --model thinkingmachines/Inkling-2-Mini \
     --base-url http://<YOUR_VLLM_OR_SPARK_ENDPOINT>/v1 \
     --cycles 3 --group-size 8 --output-dir /tmp/halo_data
   ```
3. **Create White Circle Checklist Policies & Score Trajectories (`view: full`):**
   ```bash
   export WHITECIRCLE_API_KEY=wcus-...
   halo run create-whitecircle-policies \
     --environment-id <YOUR_WC_ENV_ID> \
     --policies configs/whitecircle_policies.json
   # Paste the printed policy IDs into configs/whitecircle_offline_scoring.yaml, then run:
   modal run configs/modal_launcher.py::score_whitecircle
   ```
4. **Train Controlled 2-Arm Ablation on 1× B200 (Modal) or 1× H200 / RTX 6000 PRO (HF Jobs):**
   - **Arm A (Deterministic Oracle only):** `modal run configs/modal_launcher.py::train_offline_grpo --arm det`
   - **Arm B (Hero — Deterministic + White Circle `view: full`):** `modal run configs/modal_launcher.py::train_offline_grpo --arm wc`
5. **Re-run 3-Seed Held-Out + Fresh + General Capability Eval on Base vs. Arm A vs. Arm B.**
