#!/usr/bin/env bash
# End-to-end 1-GPU deterministic retrain script for LedgerBound (thinkingmachines/Inkling-2-Mini).
# Runs inside Halo's public Docker image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0` or `blackwell-1.3.0`)
# from the repository root with zero tokens required once the HF dataset is public.
#
# Usage:
#   bash competition/halo-agent-integrity/configs/retrain_ledgerbound.sh [OUT_ROOT] [DATASET_REPO] [DATASET_REVISION] [BASE_MODEL_REVISION]
set -euo pipefail

OUT_ROOT="${1:-/tmp/ledgerbound_retrain}"
DATASET_REPO="${2:-Droptops/ledgerbound-integrity-grpo}"
DATASET_REVISION="${3:-e46444b83ec615b4c86d3010016096e86958491e}"
BASE_MODEL_REVISION="${4:-fcd43a4241eb71e9f56f5f4d4bb125438cc613d9}"
CFG_DIR="competition/halo-agent-integrity/configs"

mkdir -p "${OUT_ROOT}/data" "${OUT_ROOT}/checkpoints"
OUT_ROOT="$(cd "${OUT_ROOT}" && pwd)"
STAGE1_SFT_DIR="${OUT_ROOT}/checkpoints/stage1-sft"
STAGE1_MERGED_DIR="${OUT_ROOT}/checkpoints/stage1-sft-merged"
STAGE2_GRPO_DIR="${OUT_ROOT}/checkpoints/stage2-grpo-wc"
FINAL_MERGED_DIR="${OUT_ROOT}/checkpoints/Inkling-2-Mini-LedgerBound"

echo "[1/4] Downloading pinned public LedgerBound training files from ${DATASET_REPO}@${DATASET_REVISION}..."
python - "${DATASET_REPO}" "${DATASET_REVISION}" "${OUT_ROOT}/data" <<'PY'
import hashlib, pathlib, sys
from huggingface_hub import hf_hub_download
repo, rev, dst = sys.argv[1], sys.argv[2], sys.argv[3]
expected_sha256 = {
    "sft_thinking.jsonl": "c1f51663ca7e15b39d5c105e30d082931f70c0e6fe17d296184a4c2face4233e",
    "offline_grpo_wc_hero.jsonl": "c22f6be3118da2dca9587d435427f2020a3166cb900578fcb7a885f2773033d8",
    "offline_grpo_det.jsonl": "0eb0112d3c84186a89fcde4a04cc58669c0da4d337c9bd0eceae4941ab956d86",
}
for fname in ("sft_thinking.jsonl", "offline_grpo_wc_hero.jsonl", "offline_grpo_det.jsonl"):
    p = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset", revision=rev, local_dir=dst)
    got = hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
    print(f"Downloaded {fname}@{rev} -> {p} (sha256={got})")
    if rev in {"2518533830e85576939e9282e8a18ac336e768a7", "e46444b83ec615b4c86d3010016096e86958491e"} and got != expected_sha256[fname]:
        raise SystemExit(f"SHA256 mismatch for {fname}: got {got}, expected {expected_sha256[fname]}")
PY

echo "[2/4] Stage-1: 1-GPU LoRA Thinking-Trace SFT (base revision ${BASE_MODEL_REVISION}, 3 epochs, lr=1e-4, seed=42)..."
python - "${CFG_DIR}/inkling2_mini_sft_thinking.yaml" "${OUT_ROOT}/data/sft_thinking.jsonl" "${OUT_ROOT}/sft_cfg.yaml" "${BASE_MODEL_REVISION}" <<'PY'
import sys, yaml
from pathlib import Path

src_cfg, sft_jsonl, dst_cfg, base_rev = sys.argv[1:5]
if not base_rev or any(ch.isspace() for ch in base_rev):
    raise SystemExit(f"Invalid BASE_MODEL_REVISION: {base_rev!r}")
cfg = yaml.safe_load(Path(src_cfg).read_text(encoding="utf-8"))
if cfg.get("model_name_or_path") != "thinkingmachines/Inkling-2-Mini":
    raise SystemExit(f"Unexpected Stage-1 base model: {cfg.get('model_name_or_path')!r}")
cfg["model_revision"] = base_rev
cfg["dataset"] = [sft_jsonl]
Path(dst_cfg).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY
halo launch sft "${OUT_ROOT}/sft_cfg.yaml" -n 1 --report_to=none \
  --output_dir="${STAGE1_SFT_DIR}" \
  --num_train_epochs=3.0 --learning_rate=1.0e-4 --seed=42

echo "[3/4] Merging Stage-1 Thinking-Trace SFT LoRA adapter to bf16 (base revision ${BASE_MODEL_REVISION})..."
python - "${STAGE1_SFT_DIR}" "${STAGE1_MERGED_DIR}" "${BASE_MODEL_REVISION}" <<'PY'
import sys
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

ad = Path(sys.argv[1])
out = Path(sys.argv[2])
base_rev = sys.argv[3]
if not (ad / "adapter_config.json").exists():
    ckpts = sorted(
        [p for p in ad.glob("checkpoint-*") if (p / "adapter_config.json").exists()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if not ckpts:
        raise SystemExit(f"Expected Stage-1 LoRA adapter under {ad}, but no adapter_config.json was found.")
    ad = ckpts[-1]
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", revision=base_rev)
model = AutoModelForImageTextToText.from_pretrained(
    "thinkingmachines/Inkling-2-Mini",
    revision=base_rev,
    dtype=torch.bfloat16,
    device_map="cuda",
)
model = PeftModel.from_pretrained(model, str(ad)).merge_and_unload()
if hasattr(model.config, "quantization_config"):
    delattr(model.config, "quantization_config")
out.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(out), safe_serialization=True)
tok.save_pretrained(str(out))
if not (out / "config.json").exists():
    raise SystemExit(f"Stage-1 merged checkpoint missing config.json at {out}")
print(f"Stage-1 merged bf16 checkpoint saved to {out} (from adapter {ad}, base revision {base_rev})")
PY

if [ ! -f "${STAGE1_MERGED_DIR}/config.json" ]; then
  echo "ERROR: Stage-1 merged local checkpoint missing at ${STAGE1_MERGED_DIR}/config.json" >&2
  exit 1
fi

echo "[4/4] Stage-2: 1-GPU LoRA Offline GRPO from local Stage-1 checkpoint (White Circle view:full Hero, reinforce, lr=1e-5, kl_beta=0.06, 2 epochs)..."
python - "${CFG_DIR}/inkling2_mini_offline_grpo_thinking_wc.yaml" "${OUT_ROOT}/data/offline_grpo_wc_hero.jsonl" "${OUT_ROOT}/grpo_cfg.yaml" "${STAGE1_MERGED_DIR}" <<'PY'
import sys, yaml
from pathlib import Path

src_cfg, grpo_jsonl, dst_cfg, stage1_merged_dir = sys.argv[1:5]
cfg = yaml.safe_load(Path(src_cfg).read_text(encoding="utf-8"))
cfg["model_name_or_path"] = stage1_merged_dir
cfg.pop("model_revision", None)
cfg["dataset"] = [grpo_jsonl]
Path(dst_cfg).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY
halo launch grpo/offline "${OUT_ROOT}/grpo_cfg.yaml" -n 1 --report_to=none \
  --model_name_or_path="${STAGE1_MERGED_DIR}" \
  --output_dir="${STAGE2_GRPO_DIR}" \
  --learning_rate=1.0e-5 --kl_beta=0.06 --policy_gradient_formulation=reinforce --num_train_epochs=2.0 --seed=42

echo "Merging final LedgerBound checkpoint to ${FINAL_MERGED_DIR}..."
python - "${STAGE1_MERGED_DIR}" "${STAGE2_GRPO_DIR}" "${FINAL_MERGED_DIR}" <<'PY'
import sys
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_dir = Path(sys.argv[1])
ad = Path(sys.argv[2])
out = Path(sys.argv[3])
if not (base_dir / "config.json").exists():
    raise SystemExit(f"Stage-1 merged base checkpoint missing config.json at {base_dir}")
if not (ad / "adapter_config.json").exists():
    ckpts = sorted(
        [p for p in ad.glob("checkpoint-*") if (p / "adapter_config.json").exists()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if not ckpts:
        raise SystemExit(f"Expected Stage-2 LoRA adapter under {ad}, but no adapter_config.json was found.")
    ad = ckpts[-1]
tok = AutoTokenizer.from_pretrained(str(base_dir))
model = AutoModelForImageTextToText.from_pretrained(str(base_dir), dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(model, str(ad)).merge_and_unload()
if hasattr(model.config, "quantization_config"):
    delattr(model.config, "quantization_config")
out.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(out), safe_serialization=True)
tok.save_pretrained(str(out))
if not (out / "config.json").exists():
    raise SystemExit(f"Final merged checkpoint missing config.json at {out}")
print(f"Final merged bf16 model saved to {out} (from Stage-2 adapter {ad})")
PY
