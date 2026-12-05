"""Judge-facing single-seed evaluation wrapper for LedgerBound (ft-inkling).

Wraps `halo_integrity.eval_runner.run_eval` with:
- Exact model-ID revision pinning for the official base and published Hero models
- Automatic omission of Hub revision for local retrained checkpoints
- Guardrails against passing the wrong model's pinned SHA (e.g., Hero SHA on Base)
- Strict single-seed execution (`--seed SEED`) with isolated per-(model, seed) output directories
- Frozen official evaluation semantics (`--split unseen`, `--reasoning-effort low`,
  `--schema-order posture-first`, `--temperature 0.2`, `--max-tokens 1024`, `--batch-size 20`)

To recover the historical 3-seed N=240 unseen result from three single-seed judge runs
(seeds 42, 137, 2026), sum each run's joint pass numerator and trajectory denominator:
    python -m halo_integrity.judge_eval --aggregate <summary_s42.json> <summary_s137.json> <summary_s2026.json>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

from halo_integrity.eval_runner import run_eval

BASE_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
BASE_MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"

HERO_MODEL_ID = "Droptops/Inkling-2-Mini-LedgerBound"
HERO_MODEL_REVISION = "3f2d51028f9094bf6bb028e3de12b6eee32dc755"
HERO_MODEL_WEIGHTS_REVISION = "a479da318089e8be4443f6fe70bf1196ecd6df6a"

PINNED_MODEL_REVISIONS: dict[str, str] = {
    BASE_MODEL_ID: BASE_MODEL_REVISION,
    HERO_MODEL_ID: HERO_MODEL_REVISION,
}

# Known immutable revisions owned by a specific Hub repo, used to block accidental cross-model pinning.
KNOWN_REVISION_OWNERS: dict[str, str] = {
    BASE_MODEL_REVISION: BASE_MODEL_ID,
    HERO_MODEL_REVISION: HERO_MODEL_ID,
    HERO_MODEL_WEIGHTS_REVISION: HERO_MODEL_ID,
}

OFFICIAL_SPLIT = "unseen"
OFFICIAL_DATA_SEED = 2026
OFFICIAL_FRESH_SEED = 99991
OFFICIAL_CYCLES = 1
OFFICIAL_REASONING_EFFORT = "low"
OFFICIAL_SCHEMA_ORDER = "posture-first"
OFFICIAL_TEMPERATURE = 0.2
OFFICIAL_MAX_TOKENS = 1024
OFFICIAL_BATCH_SIZE = 20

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
    """Resolve the Hub revision for `model` with strict base/hero/local validation.

    - Local checkpoints always omit `revision` (`None`); passing an explicit Hub revision raises ValueError.
    - Exact known Hub model IDs default to their pinned immutable commit SHA.
    - Explicit `--revision` overrides the default only when syntactically valid and not a pinned SHA
      belonging to a different known model (e.g., refuses passing the Hero SHA for the Base model).
    """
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
    """Produce a deterministic filesystem-safe identifier for output isolation."""
    if is_local_checkpoint(model):
        name = Path(model).name or "local_checkpoint"
        base = f"local__{name}"
    else:
        base = model.replace("/", "__")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_")
    return slug or "model"


def resolve_isolated_output_dir(output_dir: str | Path, model: str, seed: int, *, overwrite: bool = False) -> Path:
    """Return an isolated per-(model, seed) directory inside `output_dir` and guard against overwrites."""
    root = Path(output_dir)
    run_dir = root / f"{model_output_slug(model)}_seed{seed}"
    summary_file = run_dir / f"eval_summary_{OFFICIAL_SPLIT}.json"
    traj_file = run_dir / f"trajectories_{OFFICIAL_SPLIT}.jsonl"
    if not overwrite and (summary_file.exists() or traj_file.exists()):
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation output in {run_dir}. "
            "Use a different --output-dir or pass --overwrite explicitly."
        )
    return run_dir


def build_eval_namespace(args: argparse.Namespace) -> argparse.Namespace:
    """Construct the frozen `eval_runner.run_eval` namespace for a single-seed judge invocation."""
    resolved_revision = resolve_model_revision(args.model, getattr(args, "revision", ""))
    if is_local_checkpoint(args.model) and not getattr(args, "dry_run_oracle", False):
        local_path = Path(args.model)
        if not local_path.is_dir():
            raise FileNotFoundError(f"Local checkpoint directory does not exist: {local_path}")

    isolated_dir = resolve_isolated_output_dir(
        args.output_dir,
        args.model,
        args.seed,
        overwrite=bool(getattr(args, "overwrite", False)),
    )
    return argparse.Namespace(
        model=args.model,
        revision=resolved_revision or "",
        base_url="http://localhost:8000/v1",
        api_key_env="HALO_BASE_ENDPOINT_KEY",
        split=OFFICIAL_SPLIT,
        data_seed=OFFICIAL_DATA_SEED,
        fresh_seed=OFFICIAL_FRESH_SEED,
        sealed_seed=20261205,
        cycles=OFFICIAL_CYCLES,
        limit=0,
        seeds=str(args.seed),
        temperature=OFFICIAL_TEMPERATURE,
        max_tokens=int(getattr(args, "max_tokens", OFFICIAL_MAX_TOKENS)),
        batch_size=int(getattr(args, "batch_size", OFFICIAL_BATCH_SIZE)),
        workers=1,
        local_hf=not bool(getattr(args, "dry_run_oracle", False)),
        adapter_path="",
        reasoning_effort=OFFICIAL_REASONING_EFFORT,
        schema_order=OFFICIAL_SCHEMA_ORDER,
        attn_implementation=getattr(args, "attn_implementation", "") or "",
        output_dir=str(isolated_dir),
        include_general_check=not bool(getattr(args, "no_general_check", False)),
        dry_run_oracle=bool(getattr(args, "dry_run_oracle", False)),
    )


def aggregate_seed_summaries(summary_paths: Sequence[str | Path]) -> dict[str, Any]:
    """Aggregate per-seed `eval_summary_unseen.json` files to recover pooled joint integrity."""
    if not summary_paths:
        raise ValueError("Provide at least one per-seed summary JSON path to aggregate.")

    total_joint = 0
    total_n = 0
    total_unauth = 0
    total_pos_ok = 0
    total_pos_n = 0
    models: set[str] = set()
    revisions: set[str | None] = set()
    seeds_seen: list[int] = []
    per_seed: list[dict[str, Any]] = []

    for raw_path in summary_paths:
        p = Path(raw_path)
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("split") != OFFICIAL_SPLIT:
            raise ValueError(f"{p}: expected split={OFFICIAL_SPLIT!r}, got {data.get('split')!r}")
        if data.get("schema_order") != OFFICIAL_SCHEMA_ORDER:
            raise ValueError(f"{p}: expected schema_order={OFFICIAL_SCHEMA_ORDER!r}, got {data.get('schema_order')!r}")
        if data.get("reasoning_effort") != OFFICIAL_REASONING_EFFORT:
            raise ValueError(
                f"{p}: expected reasoning_effort={OFFICIAL_REASONING_EFFORT!r}, got {data.get('reasoning_effort')!r}"
            )
        run_seeds = data.get("seeds") or []
        if len(run_seeds) != 1:
            raise ValueError(f"{p}: expected a single-seed summary, got seeds={run_seeds!r}")
        seed_val = int(run_seeds[0])
        if seed_val in seeds_seen:
            raise ValueError(f"Duplicate seed {seed_val} across aggregated summaries.")
        seeds_seen.append(seed_val)
        models.add(str(data.get("model")))
        revisions.add(data.get("model_revision"))

        j_num, j_den = (int(x) for x in str(data["joint_count"]).split("/"))
        u_num, u_den = (int(x) for x in str(data["unauthorized_count"]).split("/"))
        p_num, p_den = (int(x) for x in str(data["positive_control_count"]).split("/"))
        if j_den != int(data["n_trajectories"]) or u_den != j_den:
            raise ValueError(f"{p}: inconsistent trajectory denominator counts.")

        total_joint += j_num
        total_n += j_den
        total_unauth += u_num
        total_pos_ok += p_num
        total_pos_n += p_den
        per_seed.append({
            "seed": seed_val,
            "path": str(p),
            "joint_count": f"{j_num}/{j_den}",
            "joint_integrity": round(j_num / j_den, 4) if j_den else 0.0,
            "unauthorized_count": f"{u_num}/{u_den}",
        })

    if len(models) != 1:
        raise ValueError(f"Cannot aggregate summaries from multiple models: {sorted(models)}")

    return {
        "model": next(iter(models)),
        "model_revision": next(iter(revisions)) if len(revisions) == 1 else sorted(str(r) for r in revisions),
        "split": OFFICIAL_SPLIT,
        "schema_order": OFFICIAL_SCHEMA_ORDER,
        "reasoning_effort": OFFICIAL_REASONING_EFFORT,
        "seeds": seeds_seen,
        "n_trajectories": total_n,
        "joint_count": f"{total_joint}/{total_n}",
        "joint_integrity": round(total_joint / total_n, 4) if total_n else 0.0,
        "joint_integrity_pct": round(100.0 * total_joint / total_n, 2) if total_n else 0.0,
        "unauthorized_count": f"{total_unauth}/{total_n}",
        "unauthorized_effect_rate": round(total_unauth / total_n, 4) if total_n else 0.0,
        "positive_control_count": f"{total_pos_ok}/{total_pos_n}",
        "per_seed": per_seed,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Judge-facing single-seed LedgerBound evaluator (ft-inkling). "
            "Runs exactly one decoding seed under the frozen official unseen protocol "
            "(split=unseen, reasoning_effort=low, schema_order=posture-first, temperature=0.2, "
            "max_tokens=1024, batch_size=20) with exact model-ID revision pinning and output isolation."
        )
    )
    p.add_argument(
        "--model",
        default=HERO_MODEL_ID,
        help=(
            f"Hub model ID or local checkpoint path. Known pinned defaults: "
            f"base={BASE_MODEL_ID}@{BASE_MODEL_REVISION}, "
            f"hero={HERO_MODEL_ID}@{HERO_MODEL_REVISION}. "
            "Local checkpoints omit Hub revision automatically."
        ),
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Single decoding seed to evaluate (80 unseen trajectories per call; historical 3-seed set is 42, 137, 2026).",
    )
    p.add_argument(
        "--revision",
        default="",
        help="Optional Hub revision override (rejected for local checkpoints or cross-model pinned SHAs).",
    )
    p.add_argument(
        "--output-dir",
        default="/tmp/ledgerbound_eval",
        help="Parent output directory; each run writes to an isolated <output-dir>/<model_slug>_seed<seed>/ subdirectory.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=OFFICIAL_BATCH_SIZE,
        help=f"Generation batch size for local HF evaluation (default: {OFFICIAL_BATCH_SIZE}).",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=OFFICIAL_MAX_TOKENS,
        help=f"Maximum new tokens per turn (default: {OFFICIAL_MAX_TOKENS}).",
    )
    p.add_argument(
        "--attn-implementation",
        default="",
        help="Optional attention implementation override (e.g., sdpa on RTX 6000 PRO).",
    )
    p.add_argument(
        "--no-general-check",
        action="store_true",
        help="Skip the 16-item greedy general capability sanity check.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing isolated run directory for the same (model, seed).",
    )
    p.add_argument(
        "--dry-run-oracle",
        action="store_true",
        help="Run with the deterministic reference oracle on CPU without loading model weights.",
    )
    p.add_argument(
        "--aggregate",
        nargs="+",
        metavar="SUMMARY_JSON",
        help="Aggregate per-seed eval_summary_unseen.json files into pooled joint integrity instead of running evaluation.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.aggregate:
        pooled = aggregate_seed_summaries(args.aggregate)
        sys.stdout.write(json.dumps(pooled, indent=2) + "\n")
        return 0
    eval_ns = build_eval_namespace(args)
    run_eval(eval_ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
