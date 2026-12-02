#!/usr/bin/env bash
# Hugging Face Jobs launcher for Halo 1.3.0 Inkling-2-Mini LoRA Offline GRPO.
# Mirrors human-docs/huggingface-jobs.md.
#
# One-time setup:
#   hf auth login
#   hf buckets create halo-integrity-runs --private
#
# Usage:
#   export HF_TOKEN=hf_...
#   export HF_USER=Droptops
#   bash configs/hf_jobs_launch.sh det h200 --dry-run
#   bash configs/hf_jobs_launch.sh wc  h200 --detach

set -euo pipefail

ARM="${1:-wc}"          # det | wc | sft
FLAVOR="${2:-h200}"     # h200 ($5.00/hr, 141 GB) | rtx-pro-6000 ($2.75/hr, 96 GB)
MODE="${3:---dry-run}"  # --dry-run | --detach
HF_USER="${HF_USER:-Droptops}"

if [ "$FLAVOR" = "rtx-pro-6000" ]; then
  IMAGE="public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
  EXTRA_FLAGS="--attn_implementation=sdpa"
else
  IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
  EXTRA_FLAGS=""
fi

case "$ARM" in
  sft)
    METHOD="sft"
    CFG="/configs/inkling2_mini_sft_lora.yaml"
    OUT="/mnt/halo/checkpoints/inkling2-mini-integrity-sft"
    ;;
  det)
    METHOD="grpo/offline"
    CFG="/configs/inkling2_mini_offline_grpo_det.yaml"
    OUT="/mnt/halo/checkpoints/inkling2-mini-offline-grpo-det"
    ;;
  wc)
    METHOD="grpo/offline"
    CFG="/configs/inkling2_mini_offline_grpo_wc.yaml"
    OUT="/mnt/halo/checkpoints/inkling2-mini-offline-grpo-wc-hero"
    ;;
  *)
    echo "Unknown arm: $ARM (expected sft | det | wc)" >&2
    exit 2
    ;;
esac

hf jobs run "$MODE" \
  --name "halo-integrity-${ARM}-${FLAVOR}" \
  --flavor "$FLAVOR" \
  --timeout 4h \
  --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/mnt/halo/hf \
  -e HALO_IN_CONTAINER=1 \
  -v ./configs:/configs:ro \
  -v "hf://buckets/${HF_USER}/halo-integrity-runs:/mnt/halo" \
  "$IMAGE" -- \
  uvx whitehalo==1.3.0 launch "$METHOD" "$CFG" -- \
    --output_dir="$OUT" \
    --report_to=none \
    $EXTRA_FLAGS
