"""Pre-registration manifest generator and SHA-256 lock verifier."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prune_route_explore.calibration import (
    DEFAULT_BOOTSTRAP_ALPHA,
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    H1_MIN_MEDIAN_REDUCTION,
    H2_MAX_SOLVE_RATE_DROP,
    H3_MAX_ECE,
)
from prune_route_explore.crosswords import (
    DEFAULT_SPLIT_SEED as CW_DEFAULT_SPLIT_SEED,
)
from prune_route_explore.crosswords import (
    DEFAULT_TRAIN_FRACTION as CW_DEFAULT_TRAIN_FRACTION,
)
from prune_route_explore.crosswords import (
    NEAR_DUP_MAX_SHARED_CELLS,
    NEAR_DUP_MAX_SHARED_CLUES,
    NEAR_DUP_MAX_SHARED_WORDS,
    TOT_PROMPT_INDICES,
    TOT_TEST_INDICES,
    build_crossword_splits,
    default_crosswords_path,
    load_crossword_puzzles,
)
from prune_route_explore.game24 import (
    DEFAULT_SPLIT_SEED as G24_DEFAULT_SPLIT_SEED,
)
from prune_route_explore.game24 import (
    DEFAULT_TRAIN_FRACTION as G24_DEFAULT_TRAIN_FRACTION,
)
from prune_route_explore.game24 import (
    TOT_TEST_RANK_END,
    TOT_TEST_RANK_START,
    build_game24_splits,
    default_game24_path,
    load_game24_puzzles,
)
from prune_route_explore.ledger import QUESTION_REGISTRY, QuestionSpec, compute_payload_sha256

PREREGISTRATION_SCHEMA_VERSION = 1
DEFAULT_MANIFEST_FILENAME = "preregistration.json"
DEFAULT_LOCK_FILENAME = "preregistration.sha256"


@dataclass(frozen=True, slots=True)
class PreregistrationCheckResult:
    """Outcome of verifying a locked pre-registration manifest against live artifacts."""

    ok: bool
    manifest_sha256: str
    errors: tuple[str, ...]


def default_preregistration_dir() -> Path:
    """Return the default preregistration directory inside competition/prune-route-explore."""
    return Path(__file__).resolve().parent.parent / "preregistration"


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file's raw bytes."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def serialize_manifest(manifest: Mapping[str, Any]) -> str:
    """Render manifest deterministically as pretty-printed canonical JSON."""
    return json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


PINNED_MODEL_REVISIONS: Mapping[str, str] = {
    "hero_pruner": "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
    "dual_mode_h4_explorer": "cd40195554d3cfcb56f34b9adfb66efc790ed5b6",
    "autoregressive_explorer": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
}


def build_preregistration_manifest(
    *,
    game24_csv: Path | None = None,
    crosswords_json: Path | None = None,
    split_seed: int = G24_DEFAULT_SPLIT_SEED,
    train_fraction: float = G24_DEFAULT_TRAIN_FRACTION,
    question_registry: Mapping[str, QuestionSpec] = QUESTION_REGISTRY,
    model_revisions: Mapping[str, str] | None = None,
    frozen_thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the complete pre-registration manifest covering splits, prompts, and kill criteria."""
    g24_path = game24_csv if game24_csv is not None else default_game24_path()
    cw_path = crosswords_json if crosswords_json is not None else default_crosswords_path()

    g24_puzzles = load_game24_puzzles(g24_path)
    g24_splits = build_game24_splits(g24_puzzles, seed=split_seed, train_fraction=train_fraction)

    cw_puzzles = load_crossword_puzzles(cw_path)
    cw_splits = build_crossword_splits(cw_puzzles, seed=split_seed, train_fraction=train_fraction)

    revisions = dict(PINNED_MODEL_REVISIONS)
    if model_revisions is not None:
        revisions.update(model_revisions)
    questions_block = {
        qid: {
            "polarity": spec.polarity,
            "choices": list(spec.choices),
            "prompt_template": spec.prompt_template,
            "question_sha256": spec.sha256(),
        }
        for qid, spec in sorted(question_registry.items())
    }

    g24_train_ids = [p.puzzle_id for p in g24_splits.train]
    g24_cal_ids = [p.puzzle_id for p in g24_splits.cal]
    g24_test_ids = [p.puzzle_id for p in g24_splits.test]

    cw_train_ids = [p.puzzle_id for p in cw_splits.train]
    cw_cal_ids = [p.puzzle_id for p in cw_splits.cal]
    cw_test_ids = [p.puzzle_id for p in cw_splits.test]
    cw_excluded = [
        {
            "puzzle_id": ex.puzzle_id,
            "index": ex.index,
            "reason": ex.reason,
            "matched_reference_indices": list(ex.matched_reference_indices),
        }
        for ex in cw_splits.excluded
    ]

    return {
        "schema_version": PREREGISTRATION_SCHEMA_VERSION,
        "protocol_name": "Prune, Route, Explore — Pre-Registered Evaluation Protocol",
        "paper_draft": "Draft 0.2 (2026-11-19)",
        "competition_track": "ft-nemotron",
        "models": {
            "hero_pruner": {
                "hub_id": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
                "revision": revisions.get("hero_pruner", "PENDING_PIN_BEFORE_SCORED_RUN"),
            },
            "dual_mode_h4_explorer": {
                "hub_id": "google/diffusiongemma-26B-A4B-it",
                "revision": revisions.get("dual_mode_h4_explorer", "PENDING_PIN_BEFORE_SCORED_RUN"),
            },
            "autoregressive_explorer": {
                "hub_id": "Qwen/Qwen3.8-27B",
                "revision": revisions.get("autoregressive_explorer", "PENDING_PIN_BEFORE_SCORED_RUN"),
            },
        },
        "datasets": {
            "game24": {
                "filename": g24_path.name,
                "sha256": compute_file_sha256(g24_path),
                "total_puzzles": len(g24_puzzles),
                "tot_test_ranks": [TOT_TEST_RANK_START, TOT_TEST_RANK_END],
                "split_seed": split_seed,
                "train_fraction": train_fraction,
                "counts": {
                    "train": len(g24_train_ids),
                    "cal": len(g24_cal_ids),
                    "test": len(g24_test_ids),
                },
                "split_digests_sha256": {
                    "train": compute_payload_sha256(g24_train_ids),
                    "cal": compute_payload_sha256(g24_cal_ids),
                    "test": compute_payload_sha256(g24_test_ids),
                },
                "test_puzzle_ids": g24_test_ids,
            },
            "mini_crosswords": {
                "filename": cw_path.name,
                "sha256": compute_file_sha256(cw_path),
                "total_puzzles": len(cw_puzzles),
                "tot_test_indices": list(TOT_TEST_INDICES),
                "tot_prompt_indices_excluded": list(TOT_PROMPT_INDICES),
                "near_duplicate_filter": {
                    "exclude_same_h1_family": True,
                    "max_shared_words_exclusive": NEAR_DUP_MAX_SHARED_WORDS,
                    "max_shared_clues_exclusive": NEAR_DUP_MAX_SHARED_CLUES,
                    "max_shared_cells_exclusive": NEAR_DUP_MAX_SHARED_CELLS,
                    "group_split_connected_components": True,
                },
                "split_seed": split_seed,
                "train_fraction": train_fraction,
                "counts": {
                    "train": len(cw_train_ids),
                    "cal": len(cw_cal_ids),
                    "test": len(cw_test_ids),
                    "excluded": len(cw_excluded),
                },
                "split_digests_sha256": {
                    "train": compute_payload_sha256(cw_train_ids),
                    "cal": compute_payload_sha256(cw_cal_ids),
                    "test": compute_payload_sha256(cw_test_ids),
                    "excluded": compute_payload_sha256(cw_excluded),
                },
                "test_puzzle_ids": cw_test_ids,
                "excluded_puzzles": cw_excluded,
            },
        },
        "question_registry": questions_block,
        "hypotheses_and_kill_criteria": {
            "H1": {
                "description": "Calibrated pruning lowers generated tokens per solve vs stronger of A (Direct) and U (Unpruned).",
                "min_median_reduction": H1_MIN_MEDIAN_REDUCTION,
                "require_95ci_above_zero": True,
            },
            "H2": {
                "description": "At fixed token budget, pruning does not lower solve rate by more than 2 percentage points.",
                "max_solve_rate_drop": H2_MAX_SOLVE_RATE_DROP,
            },
            "H3": {
                "description": "Halo-trained Nemotron-3.5-Lightning pruner achieves ECE < 0.10 and beats base model and self-judge.",
                "max_ece": H3_MAX_ECE,
                "require_strictly_below_base_and_self_judge": True,
            },
            "H4": {
                "description": "In diffusion mode on same-weights DiffusionGemma (H vs G), pruning still lowers emitted tokens.",
                "require_95ci_above_zero": True,
            },
            "H5": {
                "description": "In Tier-2 agentic tasks with side effects, routing lowers catastrophic failures vs pruning alone.",
                "require_strict_reduction": True,
            },
        },
        "statistics_and_search": {
            "bootstrap_resamples": DEFAULT_BOOTSTRAP_RESAMPLES,
            "bootstrap_alpha": DEFAULT_BOOTSTRAP_ALPHA,
            "bootstrap_seed": DEFAULT_BOOTSTRAP_SEED,
            "min_eval_seeds": 3,
            "target_eval_seeds": 5,
            "game24_search": {"method": "bfs", "breadth": 5, "max_depth": 3},
            "mini_crosswords_search": {"method": "dfs", "step_limit": 100, "max_per_state": 3},
        },
        "calibration_lock": dict(frozen_thresholds)
        if frozen_thresholds is not None
        else {
            "status": "UNFIT_BEFORE_CAL_RUN",
            "temperature": None,
            "kill_threshold": None,
        },
    }


def write_preregistration_lock(
    manifest: Mapping[str, Any],
    *,
    output_dir: Path | None = None,
    manifest_filename: str = DEFAULT_MANIFEST_FILENAME,
    lock_filename: str = DEFAULT_LOCK_FILENAME,
) -> tuple[Path, Path, str]:
    """Write canonical preregistration.json and matching SHA-256 lock file."""
    target_dir = output_dir if output_dir is not None else default_preregistration_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = target_dir / manifest_filename
    lock_path = target_dir / lock_filename

    rendered = serialize_manifest(manifest)
    manifest_path.write_text(rendered, encoding="utf-8", newline="\n")
    digest = compute_file_sha256(manifest_path)
    lock_path.write_text(f"{digest}  {manifest_filename}\n", encoding="utf-8", newline="\n")
    return manifest_path, lock_path, digest


def verify_preregistration_lock(
    *,
    manifest_path: Path | None = None,
    lock_path: Path | None = None,
    game24_csv: Path | None = None,
    crosswords_json: Path | None = None,
    question_registry: Mapping[str, QuestionSpec] = QUESTION_REGISTRY,
) -> PreregistrationCheckResult:
    """Verify SHA-256 lock, raw data digests, split reproducibility, and question registry."""
    base_dir = default_preregistration_dir()
    m_path = manifest_path if manifest_path is not None else base_dir / DEFAULT_MANIFEST_FILENAME
    l_path = lock_path if lock_path is not None else base_dir / DEFAULT_LOCK_FILENAME

    errors: list[str] = []
    if not m_path.exists():
        return PreregistrationCheckResult(ok=False, manifest_sha256="", errors=(f"Missing manifest: {m_path}",))
    if not l_path.exists():
        return PreregistrationCheckResult(ok=False, manifest_sha256="", errors=(f"Missing lock file: {l_path}",))

    actual_manifest_sha = compute_file_sha256(m_path)
    lock_line = l_path.read_text(encoding="utf-8").strip()
    lock_parts = lock_line.split()
    if len(lock_parts) < 1:
        errors.append(f"Malformed lock file {l_path}.")
    elif lock_parts[0] != actual_manifest_sha:
        errors.append(
            f"Manifest SHA-256 mismatch: lock={lock_parts[0][:16]}, actual={actual_manifest_sha[:16]}."
        )

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    ds = manifest.get("datasets", {})
    g24_cfg = ds.get("game24", {})
    cw_cfg = ds.get("mini_crosswords", {})

    rebuilt = build_preregistration_manifest(
        game24_csv=game24_csv,
        crosswords_json=crosswords_json,
        split_seed=int(g24_cfg.get("split_seed", G24_DEFAULT_SPLIT_SEED)),
        train_fraction=float(g24_cfg.get("train_fraction", G24_DEFAULT_TRAIN_FRACTION)),
        question_registry=question_registry,
    )

    if g24_cfg.get("sha256") != rebuilt["datasets"]["game24"]["sha256"]:
        errors.append("Game of 24 raw CSV SHA-256 does not match locked manifest.")
    if g24_cfg.get("split_digests_sha256") != rebuilt["datasets"]["game24"]["split_digests_sha256"]:
        errors.append("Game of 24 split digests do not match locked manifest.")

    rebuilt_cw = build_preregistration_manifest(
        game24_csv=game24_csv,
        crosswords_json=crosswords_json,
        split_seed=int(cw_cfg.get("split_seed", CW_DEFAULT_SPLIT_SEED)),
        train_fraction=float(cw_cfg.get("train_fraction", CW_DEFAULT_TRAIN_FRACTION)),
        question_registry=question_registry,
    )["datasets"]["mini_crosswords"]
    if cw_cfg.get("sha256") != rebuilt_cw["sha256"]:
        errors.append("Mini Crosswords raw JSON SHA-256 does not match locked manifest.")
    if cw_cfg.get("split_digests_sha256") != rebuilt_cw["split_digests_sha256"]:
        errors.append("Mini Crosswords split digests do not match locked manifest.")

    if manifest.get("question_registry") != rebuilt["question_registry"]:
        errors.append("Frozen QUESTION_REGISTRY does not match locked manifest.")
    if manifest.get("hypotheses_and_kill_criteria") != rebuilt["hypotheses_and_kill_criteria"]:
        errors.append("Hypotheses and kill criteria in manifest drifted from code constants.")

    return PreregistrationCheckResult(
        ok=len(errors) == 0,
        manifest_sha256=actual_manifest_sha,
        errors=tuple(errors),
    )
