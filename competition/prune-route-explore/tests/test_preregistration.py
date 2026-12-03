"""Tests for pre-registration manifest generation, SHA-256 locking, and tamper detection."""

from __future__ import annotations

import shutil
from pathlib import Path

from prune_route_explore.ledger import QUESTION_REGISTRY, QuestionSpec
from prune_route_explore.preregistration import (
    build_preregistration_manifest,
    verify_preregistration_lock,
    write_preregistration_lock,
)


def test_committed_preregistration_lock_is_valid() -> None:
    result = verify_preregistration_lock()
    assert result.ok, f"Committed pre-registration failed verification: {result.errors}"
    assert len(result.manifest_sha256) == 64


def test_preregistration_detects_manifest_tampering(tmp_path: Path) -> None:
    manifest = build_preregistration_manifest()
    m_path, l_path, digest = write_preregistration_lock(manifest, output_dir=tmp_path)

    ok_res = verify_preregistration_lock(manifest_path=m_path, lock_path=l_path)
    assert ok_res.ok
    assert ok_res.manifest_sha256 == digest

    # Alter one threshold inside preregistration.json without updating the lock file.
    original_text = m_path.read_text(encoding="utf-8")
    tampered_text = original_text.replace('"min_median_reduction": 0.1', '"min_median_reduction": 0.01')
    assert tampered_text != original_text
    m_path.write_text(tampered_text, encoding="utf-8")

    bad_res = verify_preregistration_lock(manifest_path=m_path, lock_path=l_path)
    assert not bad_res.ok
    assert any("Manifest SHA-256 mismatch" in err for err in bad_res.errors)


def test_preregistration_detects_question_or_dataset_drift(tmp_path: Path) -> None:
    manifest = build_preregistration_manifest()
    m_path, l_path, _ = write_preregistration_lock(manifest, output_dir=tmp_path)

    # Drift in QUESTION_REGISTRY (e.g., inverted polarity).
    altered_registry = dict(QUESTION_REGISTRY)
    altered_registry["tier1_game24_viability_v1"] = QuestionSpec(
        question_id="tier1_game24_viability_v1",
        polarity="KILL_IF_VIABLE",
        prompt_template=QUESTION_REGISTRY["tier1_game24_viability_v1"].prompt_template,
    )
    q_drift = verify_preregistration_lock(
        manifest_path=m_path,
        lock_path=l_path,
        question_registry=altered_registry,
    )
    assert not q_drift.ok
    assert any("QUESTION_REGISTRY" in err for err in q_drift.errors)

    # Drift in raw dataset file.
    fake_csv = tmp_path / "24.csv"
    src_csv = Path(__file__).resolve().parent.parent / "data" / "raw" / "24.csv"
    shutil.copy2(src_csv, fake_csv)
    with fake_csv.open("a", encoding="utf-8") as handle:
        handle.write("\n")

    ds_drift = verify_preregistration_lock(
        manifest_path=m_path,
        lock_path=l_path,
        game24_csv=fake_csv,
    )
    assert not ds_drift.ok
    assert any("Game of 24 raw CSV SHA-256" in err for err in ds_drift.errors)
