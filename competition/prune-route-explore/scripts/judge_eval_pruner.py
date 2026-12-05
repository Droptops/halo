"""Judge-facing single-seed evaluation wrapper for Prune, Route, Explore (ft-nemotron).

Wraps `scripts/eval_pruner.py` with:
- Exact model-ID revision pinning for the official base and published Hero checkpoints
- Automatic omission of Hub revision for local retrained checkpoints
- Cross-model SHA protection (refuses passing the Hero SHA for Base or Base SHA for Hero)
- Support for `--run-seed` and documented `--seed` alias
- Isolated per-(model, run-seed) output directories (never clobbering across models or seeds)
- Frozen official benchmark defaults (`--batch-size 16`, `--data-seed 20261119`; fits calibration
  strictly on the disjoint `cal` split n=2,274 and evaluates frozen on `test` n=2,378; never refits on test)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_pruner  # noqa: E402

BASE_MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
BASE_MODEL_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"

HERO_MODEL_ID = "Droptops/nemotron-3.5-lightning-prune-route-explore"
HERO_MODEL_REVISION = "481b43031a2a547ca6dc91d97e512b8d0210eb83"

PINNED_MODEL_REVISIONS: dict[str, str] = {
    BASE_MODEL_ID: BASE_MODEL_REVISION,
    HERO_MODEL_ID: HERO_MODEL_REVISION,
}

KNOWN_REVISION_OWNERS: dict[str, str] = {
    BASE_MODEL_REVISION: BASE_MODEL_ID,
    HERO_MODEL_REVISION: HERO_MODEL_ID,
}

OFFICIAL_BATCH_SIZE = 16
OFFICIAL_DATA_SEED = 20261119
_VALID_REV_RE = re.compile(r"^[A-Za-z0-9._/\-]+$")


def is_local_checkpoint(model: str) -> bool:
    """Return True if `model` refers to a local filesystem path rather than a Hub repo ID."""
    if not model:
        return False
    if Path(model).exists():
        return True
    if model.startswith(("/", "./", "../", "~", "\\")):
        return True
    if "\\" in model:
        return True
    if len(model) >= 2 and model[1] == ":":
        return True
    return False


def resolve_model_revision(model: str, explicit_revision: str | None = None) -> str | None:
    """Resolve the Hub revision for `model` with strict base/hero/local validation."""
    model = (model or "").strip()
    if not model:
        raise ValueError("--model must be a non-empty Hub repo ID or local checkpoint path.")

    rev = (explicit_revision or "").strip() or None
    if is_local_checkpoint(model):
        if rev is not None:
            raise ValueError(
                f"Do not pass --revision ({rev!r}) when evaluating a local checkpoint ({model!r}); "
                "omit --revision for local model directories."
            )
        return None

    if rev is not None:
        if not _VALID_REV_RE.fullmatch(rev):
            raise ValueError(f"Invalid --revision value {rev!r}: must be a valid git ref or commit SHA.")
        owner = KNOWN_REVISION_OWNERS.get(rev)
        if owner is not None and owner != model:
            raise ValueError(
                f"Refusing mismatched --revision {rev!r} for model {model!r}: "
                f"that revision is pinned to {owner!r}. Omit --revision to use the pinned default."
            )
        return rev

    return PINNED_MODEL_REVISIONS.get(model)


def model_output_slug(model: str) -> str:
    """Return a deterministic filesystem-safe label for output isolation and report naming."""
    if is_local_checkpoint(model):
        name = Path(model).name or "local_checkpoint"
        base = f"local__{name}"
    else:
        base = model.replace("/", "__")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_")
    return slug or "model"


def resolve_effective_run_seed(seed: int | None, run_seed: int | None) -> int:
    """Resolve runtime seed from `--run-seed` or `--seed` alias; reject conflicting values."""
    if seed is not None and run_seed is not None and seed != run_seed:
        raise ValueError(f"Conflicting --seed ({seed}) and --run-seed ({run_seed}); specify one value.")
    if run_seed is not None:
        return int(run_seed)
    if seed is not None:
        return int(seed)
    return 42


def resolve_isolated_output_dir(
    output_dir: str | Path,
    model: str,
    run_seed: int,
    run_name: str,
    *,
    overwrite: bool = False,
) -> Path:
    """Isolate outputs under `<output_dir>/<model_slug>_seed<run_seed>/` and prevent silent overwrites."""
    run_dir = Path(output_dir) / f"{model_output_slug(model)}_seed{run_seed}"
    report_path = run_dir / f"eval_{run_name}_seed{run_seed}.json"
    ledger_path = run_dir / f"ledger_{run_name}_seed{run_seed}.jsonl"
    if not overwrite and (report_path.exists() or ledger_path.exists()):
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation output in {run_dir}. "
            "Use a different --output-dir or pass --overwrite explicitly."
        )
    return run_dir


def build_eval_pruner_argv(args: argparse.Namespace) -> list[str]:
    """Resolve judge CLI arguments into the exact `eval_pruner.py` argv."""
    run_seed = resolve_effective_run_seed(args.seed, args.run_seed)
    resolved_revision = resolve_model_revision(args.model, args.revision)
    if is_local_checkpoint(args.model) and not Path(args.model).is_dir():
        raise FileNotFoundError(f"Local checkpoint directory does not exist: {args.model}")

    run_name = (args.name or "").strip() or model_output_slug(args.model)
    isolated_dir = resolve_isolated_output_dir(
        args.output_dir,
        args.model,
        run_seed,
        run_name,
        overwrite=bool(args.overwrite),
    )

    argv: list[str] = [
        "--model", args.model,
        "--name", run_name,
        "--output-dir", str(isolated_dir),
        "--batch-size", str(args.batch_size),
        "--max-length", str(args.max_length),
        "--run-seed", str(run_seed),
        "--data-seed", str(args.data_seed),
    ]
    if resolved_revision is not None:
        argv.extend(["--revision", resolved_revision])
    if args.data_dir is not None:
        argv.extend(["--data-dir", str(args.data_dir)])
    if args.deterministic:
        argv.append("--deterministic")
    if args.trust_remote_code:
        argv.append("--trust-remote-code")
    if args.measure_batch1_n > 0:
        argv.extend(["--measure-batch1-n", str(args.measure_batch1_n)])
    return argv


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Judge-facing single-seed Nemotron System-1 pruner evaluator (ft-nemotron). "
            "Resolves pinned base/hero revisions automatically, omits Hub revision for local checkpoints, "
            "isolates outputs per (model, run-seed), and preserves official calibration-on-cal / frozen-on-test "
            "semantics (batch_size=16, data_seed=20261119, n_cal=2,274, n_test=2,378)."
        )
    )
    p.add_argument(
        "--model",
        default=HERO_MODEL_ID,
        help=(
            f"HF repo ID or local merged checkpoint path. Pinned defaults: "
            f"base={BASE_MODEL_ID}@{BASE_MODEL_REVISION}, "
            f"hero={HERO_MODEL_ID}@{HERO_MODEL_REVISION}. "
            "Local checkpoints omit Hub revision automatically."
        ),
    )
    p.add_argument(
        "--revision",
        default="",
        help="Optional Hub revision override (rejected for local checkpoints or cross-model pinned SHAs).",
    )
    p.add_argument(
        "--run-seed",
        type=int,
        default=None,
        help="Single runtime repeatability RNG seed (default: 42; historical repeatability passes: 42, 43, 44).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Documented alias for --run-seed.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/pre_eval"),
        help="Parent output directory; writes into isolated <output-dir>/<model_slug>_seed<run_seed>/.",
    )
    p.add_argument(
        "--name",
        default="",
        help="Optional run label recorded in ledger and report (defaults to filesystem-safe model slug).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=OFFICIAL_BATCH_SIZE,
        help=f"Evaluation batch size (default: {OFFICIAL_BATCH_SIZE} for official benchmark).",
    )
    p.add_argument(
        "--max-length",
        type=int,
        default=1024,
        help="Maximum prompt length in tokens (default: 1024).",
    )
    p.add_argument(
        "--data-seed",
        type=int,
        default=OFFICIAL_DATA_SEED,
        help=f"Fixed official dataset split seed (default: {OFFICIAL_DATA_SEED}; do not alter to inflate sample size).",
    )
    p.add_argument("--data-dir", type=Path, default=None, help="Optional pre-built dataset directory.")
    p.add_argument("--deterministic", action="store_true", help="Enable torch deterministic algorithms.")
    p.add_argument("--measure-batch1-n", type=int, default=0, help="Optional batch_size=1 latency probe count.")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing isolated output directory for the same (model, run-seed).",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    forwarded_argv = build_eval_pruner_argv(args)
    old_argv = sys.argv
    try:
        sys.argv = ["eval_pruner.py", *forwarded_argv]
        eval_pruner.main()
    finally:
        sys.argv = old_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
