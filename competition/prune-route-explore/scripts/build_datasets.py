"""CLI to generate zero-leakage SFT, Offline GRPO, calibration, and test JSONL datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from prune_route_explore.dataset_builder import build_all_datasets  # noqa: E402


def main() -> None:
    """Build deterministic exact-oracle training, calibration, and test datasets."""
    parser = argparse.ArgumentParser(description="Generate zero-leakage Prune, Route, Explore datasets.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for output JSONL files.")
    parser.add_argument("--seed", type=int, default=20261119, help="Deterministic split and sampling seed.")
    parser.add_argument("--g24-train-per-puzzle", type=int, default=8)
    parser.add_argument("--g24-cal-per-puzzle", type=int, default=6)
    parser.add_argument("--g24-test-per-puzzle", type=int, default=10)
    parser.add_argument("--cw-train-per-puzzle", type=int, default=36)
    parser.add_argument("--cw-cal-per-puzzle", type=int, default=24)
    parser.add_argument("--cw-test-per-puzzle", type=int, default=24)
    args = parser.parse_args()

    summary = build_all_datasets(
        args.output_dir,
        seed=args.seed,
        g24_train_per_puzzle=args.g24_train_per_puzzle,
        g24_cal_per_puzzle=args.g24_cal_per_puzzle,
        g24_test_per_puzzle=args.g24_test_per_puzzle,
        cw_train_per_puzzle=args.cw_train_per_puzzle,
        cw_cal_per_puzzle=args.cw_cal_per_puzzle,
        cw_test_per_puzzle=args.cw_test_per_puzzle,
    )
    payload = {
        "sft_train_path": str(summary.sft_train_path),
        "sft_cal_path": str(summary.sft_cal_path),
        "offline_grpo_train_path": str(summary.offline_grpo_train_path),
        "eval_cal_path": str(summary.eval_cal_path),
        "eval_test_path": str(summary.eval_test_path),
        "counts": summary.counts,
    }
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
