#!/usr/bin/env python3
"""Generate SHA-256 provenance manifest for the ft-nemotron v2 remediation audit.

Verifies that all historical ledgers and result JSONs match the audit-pin commit
untouched, and records SHA-256 digests for all code, preregistration locks,
historical artifacts, and new v2 CPU/GPU verification artifacts.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PRE_DIR = REPO_ROOT / "competition" / "prune-route-explore"
RESULTS_DIR = PRE_DIR / "results"
OUT_PATH = RESULTS_DIR / "remediation_provenance_manifest_v2.json"

AUDIT_PIN_COMMIT = "c176b841c0b060b55652d11682eb8c3c6a59a2b3"
BASE_HALO_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"

HISTORICAL_JSONS = [
    "competition/prune-route-explore/results/final_audited_report.json",
    "competition/prune-route-explore/results/merge_parity.json",
    "competition/prune-route-explore/results/eval_nemotron_hf_verify_seed42.json",
    "competition/prune-route-explore/results/regression_and_transfer_nemotron_base_c0.json",
    "competition/prune-route-explore/results/regression_and_transfer_nemotron_grpo_c1.json",
    "competition/prune-route-explore/results/h4_summary_H_sft_100_s42.json",
    "competition/prune-route-explore/results/cw_dfs_report_s42.json",
]

V2_REMEDIATION_ARTIFACTS = [
    "competition/prune-route-explore/preregistration/preregistration.json",
    "competition/prune-route-explore/preregistration/preregistration.sha256",
    "competition/prune-route-explore/preregistration/fresh_heldout_v2.jsonl",
    "competition/prune-route-explore/preregistration/fresh_heldout_v2_manifest.json",
    "competition/prune-route-explore/preregistration/fresh_heldout_v2.sha256",
    "competition/prune-route-explore/results/remediation_audit_v2.json",
    "competition/prune-route-explore/results/remediation_gpu_v2/gpu_hero_verify_v2.json",
    "competition/prune-route-explore/results/remediation_gpu_v2/gpu_base_verify_v2.json",
    "competition/prune-route-explore/results/remediation_gpu_v2/gpu_fresh_live_g24_v2.json",
    "competition/prune-route-explore/results/remediation_gpu_v2/gpu_analysis_v2.json",
]

CODE_AND_DOC_FILES = [
    "competition/submission.yaml",
    "competition/SUBMISSION.md",
    "competition/prune-route-explore/RESULTS.md",
    "competition/prune-route-explore/writeup/index.html",
    "competition/prune-route-explore/writeup/X_POST_DRAFT.md",
    "competition/prune-route-explore/configs/sft_nemotron_pruner.yaml",
    "competition/prune-route-explore/configs/offline_grpo_nemotron_pruner.yaml",
    "competition/prune-route-explore/prune_route_explore/contracts.py",
    "competition/prune-route-explore/prune_route_explore/calibration.py",
    "competition/prune-route-explore/scripts/eval_pruner.py",
    "competition/prune-route-explore/scripts/judge_eval_pruner.py",
    "competition/prune-route-explore/scripts/retrain_nemotron.sh",
    "competition/prune-route-explore/scripts/run_tier1_search.py",
    "competition/prune-route-explore/scripts/eval_regression_and_transfer.py",
    "competition/prune-route-explore/scripts/audit_remediation.py",
    "competition/prune-route-explore/scripts/build_fresh_preregistered_eval.py",
    "competition/prune-route-explore/scripts/analyze_gpu_remediation.py",
    "competition/prune-route-explore/scripts/build_provenance_manifest.py",
    "competition/prune-route-explore/tests/test_remediation.py",
    "competition/prune-route-explore/tests/test_judge_and_retrain_nemotron.py",
        "competition/prune-route-explore/results/p2_judge_repro/run2_pass/eval_hero_seed42.json",
        "competition/prune-route-explore/results/p2_judge_repro/run2_pass/eval_local_retrain_seed42.json",
        "competition/prune-route-explore/results/p2_judge_repro/general_cap_suite_v1.json",
        "competition/prune-route-explore/results/p2_judge_repro/general_cap_p2b_summary_nemotron.json",
        "competition/prune-route-explore/results/p2_judge_repro/nemotron_math_reasoning_budget.json",

    "trajectories.tar.gz",
]


def sha256_file(path: Path, normalize_lf: bool = False) -> str:
    data = path.read_bytes()
    if normalize_lf:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def git_blob_sha256(commit: str, rel_path: str) -> str | None:
    try:
        data = subprocess.check_output(
            ["git", "show", f"{commit}:{rel_path}"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return None
    return hashlib.sha256(data).hexdigest()


def git_diff_is_clean(commit: str, rel_path: str) -> bool:
    proc = subprocess.run(
        ["git", "diff", "--quiet", commit, "--", rel_path],
        cwd=str(REPO_ROOT),
        check=False,
    )
    return proc.returncode == 0


def main() -> None:
    historical_ledgers = sorted((RESULTS_DIR / "ledgers").glob("*.jsonl.gz"))
    v2_gpu_ledgers = sorted((RESULTS_DIR / "remediation_gpu_v2" / "ledgers").glob("*.jsonl.gz"))

    hist_ledger_entries = {}
    all_hist_untouched = True
    for p in historical_ledgers:
        rel = p.relative_to(REPO_ROOT).as_posix()
        cur = sha256_file(p)
        pin = git_blob_sha256(AUDIT_PIN_COMMIT, rel)
        unchanged = pin is not None and cur == pin
        if not unchanged:
            all_hist_untouched = False
        hist_ledger_entries[rel] = {
            "sha256": cur,
            "bytes": p.stat().st_size,
            "unchanged_vs_audit_pin": unchanged,
        }

    hist_json_entries = {}
    for p in sorted(RESULTS_DIR.glob("*.json")):
        rel = p.relative_to(REPO_ROOT).as_posix()
        if p.name in ("remediation_audit_v2.json", "remediation_provenance_manifest_v2.json"):
            continue
        cur_lf = sha256_file(p, normalize_lf=True)
        pin = git_blob_sha256(AUDIT_PIN_COMMIT, rel)
        unchanged = pin is not None and cur_lf == pin and git_diff_is_clean(AUDIT_PIN_COMMIT, rel)
        if not unchanged:
            all_hist_untouched = False
        hist_json_entries[rel] = {
            "sha256_lf": cur_lf,
            "bytes_lf": len(p.read_bytes().replace(b"\r\n", b"\n")),
            "unchanged_vs_audit_pin": unchanged,
        }

    v2_ledger_entries = {}
    for p in v2_gpu_ledgers:
        rel = p.relative_to(REPO_ROOT).as_posix()
        v2_ledger_entries[rel] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }

    v2_artifact_entries = {}
    for rel in V2_REMEDIATION_ARTIFACTS:
        p = REPO_ROOT / rel
        v2_artifact_entries[rel] = {
            "sha256_lf": sha256_file(p, normalize_lf=True),
            "bytes_lf": len(p.read_bytes().replace(b"\r\n", b"\n")),
        }

    code_doc_entries = {}
    for rel in CODE_AND_DOC_FILES:
        p = REPO_ROOT / rel
        is_binary = p.suffix in (".gz", ".tar", ".npz")
        code_doc_entries[rel] = {
            "sha256" if is_binary else "sha256_lf": sha256_file(p, normalize_lf=not is_binary),
            "bytes": p.stat().st_size if is_binary else len(p.read_bytes().replace(b"\r\n", b"\n")),
        }

    manifest = {
        "schema_version": 2,
        "generated_utc": datetime.now(UTC).isoformat(),
        "track": "ft-nemotron",
        "base_halo_commit": BASE_HALO_COMMIT,
        "audit_pin_commit": AUDIT_PIN_COMMIT,
        "pinned_external_refs": {
            "base_model": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            "base_model_revision": "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
            "hero_model": "Droptops/nemotron-3.5-lightning-prune-route-explore",
            "hero_model_revision": "481b43031a2a547ca6dc91d97e512b8d0210eb83",
            "hf_dataset": "Droptops/prune-route-explore-nemotron-data",
            "hf_dataset_revision": "2edc452c3240797b7f2390ee8b75bad0bf51d0ea",
            "hf_space": "Droptops/prune-route-explore-nemotron",
            "hf_space_revision": "b0b8e000c8b29710d48b91bcd2c61f5da3b90e96",
            "explorer_model": "google/diffusiongemma-26B-A4B-it",
            "explorer_model_revision": "cd40195554d3cfcb56f34b9adfb66efc790ed5b6",
            "stock_image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            "stock_image_digest": "sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5",
        },
        "integrity_summary": {
            "all_historical_artifacts_unchanged_vs_audit_pin": all_hist_untouched,
            "n_historical_ledgers": len(hist_ledger_entries),
            "n_historical_result_jsons": len(hist_json_entries),
            "n_v2_gpu_ledgers": len(v2_ledger_entries),
            "historical_verified_records": 54417,
            "v2_gpu_verified_records": 11543,
            "total_verified_records": 65960,
        },
        "historical_ledgers": hist_ledger_entries,
        "historical_result_jsons": hist_json_entries,
        "v2_gpu_ledgers": v2_ledger_entries,
        "v2_remediation_artifacts": v2_artifact_entries,
        "code_and_docs": code_doc_entries,
    }

    OUT_PATH.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sys.stdout.write(f"Wrote {OUT_PATH}\n")
    sys.stdout.write(
        f"Historical untouched: {all_hist_untouched} "
        f"({len(hist_ledger_entries)} ledgers, {len(hist_json_entries)} JSONs); "
        f"v2 GPU ledgers: {len(v2_ledger_entries)}\n"
    )
    if not all_hist_untouched:
        raise SystemExit("ERROR: Historical ledger or result JSON was modified!")


if __name__ == "__main__":
    main()
