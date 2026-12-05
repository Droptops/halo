#!/usr/bin/env bash
# End-to-end 1-GPU deterministic retrain script for Prune, Route, Explore (ft-nemotron).
# Executes inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x H200 (141 GB VRAM)
# with zero Hugging Face auth tokens required.
#
# Pipeline:
#   1. Deterministic dataset build (data_seed=20261119) + SHA-256 verification against public HF dataset
#   2. Stage-1 Halo SFT (configs/sft_nemotron_pruner.yaml, base rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9, seed 42)
#   3. Exact Stage-1 final checkpoint selection (checkpoint-180) + streaming bf16 merge
#   4. Stage-2 Halo Offline GRPO (configs/offline_grpo_nemotron_pruner.yaml, local Stage-1 merged checkpoint, seed 42)
#   5. Exact Stage-2 final checkpoint selection (checkpoint-297) + streaming bf16 merge
#
# Measured 1x H200 training + merge duration (Brev logs):
#   Stage-1 SFT (180 steps): 815.2 s (13.6 min) + streaming merge: 36.0 s (0.6 min)
#   Stage-2 Offline GRPO (297 steps): 6,049.0 s (100.8 min) + streaming merge: 36.5 s (0.6 min)
#   Total measured training + merges: 6,936.7 s (115.6 min; ~116 min incl. deterministic dataset build).
#
# Usage:
#   bash competition/prune-route-explore/scripts/retrain_nemotron.sh [OUT_ROOT]
set -euo pipefail

OUT_ROOT="${1:-/tmp/pre_retrain}"
BASE_MODEL_ID="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
BASE_MODEL_REVISION="a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
DATA_SEED="20261119"
EXPECTED_SFT_STEP="180"
EXPECTED_GRPO_STEP="297"
CFG_DIR="competition/prune-route-explore/configs"

mkdir -p "${OUT_ROOT}/data" "${OUT_ROOT}/checkpoints" "${OUT_ROOT}/merged"
OUT_ROOT="$(cd "${OUT_ROOT}" && pwd)"
DATA_DIR="${OUT_ROOT}/data"
SFT_LORA_DIR="${OUT_ROOT}/checkpoints/nemotron-pruner-sft-lora"
SFT_MERGED_DIR="${OUT_ROOT}/merged/sft-merged"
GRPO_LORA_DIR="${OUT_ROOT}/checkpoints/nemotron-pruner-grpo-lora"
GRPO_MERGED_DIR="${OUT_ROOT}/merged/grpo-merged"
SFT_CFG_GEN="${OUT_ROOT}/sft_nemotron_pruner.generated.yaml"
GRPO_CFG_GEN="${OUT_ROOT}/offline_grpo_nemotron_pruner.generated.yaml"

echo "[1/5] Building deterministic zero-leakage datasets (data_seed=${DATA_SEED}) into ${DATA_DIR}..."
python competition/prune-route-explore/scripts/build_datasets.py \
  --output-dir "${DATA_DIR}" \
  --seed "${DATA_SEED}"

python - "${DATA_DIR}" <<'PY'
import hashlib, sys
from pathlib import Path

data_dir = Path(sys.argv[1])
# Expected canonical LF SHA-256 digests matching public Droptops/prune-route-explore-nemotron-data@2edc452c
expected = {
    "sft_train.jsonl": "03e9619f2293fa745ec0c13f9cb1caebab7c29e265290f4580f8dcc1d64e02a9",
    "offline_grpo_train.jsonl": "e37251bb225163161dd5cc37ad11747c6e4f6843f45fc9bd90335b91bf101144",
    "eval_branches_cal.jsonl": "9e2c6585cda3aba7b0dd0bbe9eb0d8dfb923dfbf8a69393e330bfbf152d348a7",
    "eval_branches_test.jsonl": "2d0390b90639ae0e7048626193eb8050d0c2124ee4033823ffe8af2b1ca1c127",
}
for fname, want in expected.items():
    p = data_dir / fname
    if not p.is_file():
        raise SystemExit(f"ERROR: Expected generated dataset file missing: {p}")
    got = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if got != want:
        raise SystemExit(
            f"ERROR: Dataset SHA-256 mismatch for {fname}: got {got}, expected {want}. "
            "Refusing to silently train on different data."
        )
    print(f"Verified {fname} sha256={got}")
PY

echo "[2/5] Preparing Stage-1 SFT config (base=${BASE_MODEL_ID}@${BASE_MODEL_REVISION}, seed=42) and running Halo SFT..."
python - "${CFG_DIR}/sft_nemotron_pruner.yaml" "${DATA_DIR}/sft_train.jsonl" "${SFT_LORA_DIR}" "${SFT_CFG_GEN}" "${BASE_MODEL_ID}" "${BASE_MODEL_REVISION}" <<'PY'
import sys, yaml
from pathlib import Path

src_cfg, sft_jsonl, sft_out, dst_cfg, base_id, base_rev = sys.argv[1:7]
cfg = yaml.safe_load(Path(src_cfg).read_text(encoding="utf-8"))
if cfg.get("model_name_or_path") != base_id:
    raise SystemExit(f"Unexpected Stage-1 base model: {cfg.get('model_name_or_path')!r}")
if cfg.get("model_revision") != base_rev:
    raise SystemExit(f"Unexpected Stage-1 base revision: {cfg.get('model_revision')!r}")
if cfg.get("seed") != 42:
    raise SystemExit(f"Expected Stage-1 seed=42, got {cfg.get('seed')!r}")
cfg["dataset"] = [sft_jsonl]
cfg["output_dir"] = sft_out
Path(dst_cfg).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY

python scripts/training/sft.py "${SFT_CFG_GEN}" --report_to=none

echo "[3/5] Verifying Stage-1 final adapter checkpoint (checkpoint-${EXPECTED_SFT_STEP}) and running streaming bf16 merge..."
SFT_ADAPTER_DIR="$(python - "${SFT_LORA_DIR}" "${EXPECTED_SFT_STEP}" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
step = sys.argv[2]
expected = root / f"checkpoint-{step}"
for candidate in (expected, root):
    if (candidate / "adapter_config.json").is_file() and (candidate / "adapter_model.safetensors").is_file():
        print(candidate.as_posix())
        raise SystemExit(0)
found = sorted(p.name for p in root.iterdir()) if root.exists() else []
raise SystemExit(
    f"ERROR: Expected Stage-1 final LoRA adapter at {expected} (or final root {root}) "
    f"with adapter_config.json and adapter_model.safetensors, but none was found. Present: {found}"
)
PY
)"
echo "Selected Stage-1 adapter: ${SFT_ADAPTER_DIR}"

python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "${SFT_ADAPTER_DIR}" \
  --output_dir "${SFT_MERGED_DIR}" \
  --base_revision "${BASE_MODEL_REVISION}" \
  --streaming

if [ ! -f "${SFT_MERGED_DIR}/config.json" ]; then
  echo "ERROR: Stage-1 merged bf16 checkpoint missing config.json at ${SFT_MERGED_DIR}" >&2
  exit 1
fi

echo "[4/5] Preparing Stage-2 Offline GRPO config (local Stage-1 merged checkpoint, seed=42) and running Halo Offline GRPO..."
python - "${CFG_DIR}/offline_grpo_nemotron_pruner.yaml" "${DATA_DIR}/offline_grpo_train.jsonl" "${SFT_MERGED_DIR}" "${GRPO_LORA_DIR}" "${GRPO_CFG_GEN}" <<'PY'
import sys, yaml
from pathlib import Path

src_cfg, grpo_jsonl, sft_merged_dir, grpo_out, dst_cfg = sys.argv[1:6]
cfg = yaml.safe_load(Path(src_cfg).read_text(encoding="utf-8"))
if cfg.get("seed") != 42:
    raise SystemExit(f"Expected Stage-2 seed=42, got {cfg.get('seed')!r}")
cfg["model_name_or_path"] = sft_merged_dir
cfg.pop("model_revision", None)
cfg["dataset"] = [grpo_jsonl]
cfg["output_dir"] = grpo_out
Path(dst_cfg).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY

python scripts/training/grpo/offline.py "${GRPO_CFG_GEN}" \
  --model_name_or_path "${SFT_MERGED_DIR}" \
  --report_to=none

echo "[5/5] Verifying Stage-2 final adapter checkpoint (checkpoint-${EXPECTED_GRPO_STEP}) and running streaming bf16 merge..."
GRPO_ADAPTER_DIR="$(python - "${GRPO_LORA_DIR}" "${EXPECTED_GRPO_STEP}" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
step = sys.argv[2]
expected = root / f"checkpoint-{step}"
for candidate in (expected, root):
    if (candidate / "adapter_config.json").is_file() and (candidate / "adapter_model.safetensors").is_file():
        print(candidate.as_posix())
        raise SystemExit(0)
found = sorted(p.name for p in root.iterdir()) if root.exists() else []
raise SystemExit(
    f"ERROR: Expected Stage-2 final LoRA adapter at {expected} (or final root {root}) "
    f"with adapter_config.json and adapter_model.safetensors, but none was found. Present: {found}"
)
PY
)"
echo "Selected Stage-2 adapter: ${GRPO_ADAPTER_DIR}"

python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "${GRPO_ADAPTER_DIR}" \
  --output_dir "${GRPO_MERGED_DIR}" \
  --streaming

if [ ! -f "${GRPO_MERGED_DIR}/config.json" ]; then
  echo "ERROR: Stage-2 merged bf16 checkpoint missing config.json at ${GRPO_MERGED_DIR}" >&2
  exit 1
fi

echo "Retrain complete. Final standalone merged bf16 checkpoint saved to: ${GRPO_MERGED_DIR}"
