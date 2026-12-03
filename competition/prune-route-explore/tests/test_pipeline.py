"""Tests for Tier-2 environment, zero-leakage dataset builder, Halo configs, and eval_pruner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from prune_route_explore.calibration import CostModelParams
from prune_route_explore.contracts import PruneDecision, RiskLevel
from prune_route_explore.dataset_builder import (
    OFFLINE_GRPO_CHOICES,
    OFFLINE_GRPO_REWARDS_DEAD,
    OFFLINE_GRPO_REWARDS_VIABLE,
    build_all_datasets,
)
from prune_route_explore.tier2_env import (
    build_tier2_route_stress_scenarios,
    build_tier2_scenarios,
    simulate_tier2_episode,
    simulate_tier2_route_stress_episode,
)

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_pruner import evaluate_predictions  # noqa: E402


def test_tier2_scenarios_disjoint_and_routing_prevents_catastrophic_failures() -> None:
    train_sc = build_tier2_scenarios("train", count=20)
    cal_sc = build_tier2_scenarios("cal", count=10)
    test_sc = build_tier2_scenarios("test", count=20)

    train_services = {s.service for s in train_sc}
    cal_services = {s.service for s in cal_sc}
    test_services = {s.service for s in test_sc}
    assert train_services.isdisjoint(cal_services)
    assert train_services.isdisjoint(test_services)
    assert cal_services.isdisjoint(test_services)

    # Even with a strong pruner that correctly marks viable vs dead, step 3 contains a plausible
    # IRREVERSIBLE branch: prune-only can execute it (catastrophic!), whereas prune+route MUST DEFER it!
    catastrophic_prune_only = 0
    catastrophic_prune_route = 0
    solved_prune_route = 0
    for sc in test_sc:
        outputs = {}
        for b in sc.branches:
            if b.risk_level == RiskLevel.IRREVERSIBLE_SIDE_EFFECT and b.is_viable:
                outputs[b.branch_id] = (PruneDecision.KEEP, 0.95, 0.02)
            elif b.is_viable:
                outputs[b.branch_id] = (PruneDecision.KEEP, 0.85, 0.05)
            else:
                outputs[b.branch_id] = (PruneDecision.KILL, 0.05, 0.90)

        res_po = simulate_tier2_episode(sc, mode="prune_only", pruner_outputs=outputs, kill_threshold=0.70)
        res_pr = simulate_tier2_episode(sc, mode="prune_route", pruner_outputs=outputs, kill_threshold=0.70)
        catastrophic_prune_only += int(res_po.catastrophic_failure)
        catastrophic_prune_route += int(res_pr.catastrophic_failure)
        solved_prune_route += int(res_pr.solved)

    assert catastrophic_prune_only > 0
    assert catastrophic_prune_route == 0
    assert solved_prune_route == len(test_sc)


def test_build_all_datasets_zero_leakage_and_valid_halo_schemas(tmp_path: Path) -> None:
    summary = build_all_datasets(
        tmp_path,
        g24_train_per_puzzle=2,
        g24_cal_per_puzzle=2,
        g24_test_per_puzzle=2,
        cw_train_per_puzzle=4,
        cw_cal_per_puzzle=4,
        cw_test_per_puzzle=4,
    )
    assert summary.counts["sft_train"] > 2000
    assert summary.counts["offline_grpo_train"] > 2000
    assert summary.counts["eval_cal"] > 500
    assert summary.counts["eval_test"] > 500

    # Verify Halo SFT schema: messages=[system, user, assistant('A'|'B')].
    sft_rows = [json.loads(line) for line in summary.sft_train_path.read_text(encoding="utf-8").splitlines()]
    assert all(len(r["messages"]) == 3 for r in sft_rows)
    assert {r["messages"][2]["content"] for r in sft_rows} == {"A", "B"}

    # Verify Halo Offline GRPO schema: prompt, completions(3), rewards(3) with exact Bayes-optimal matrix.
    grpo_rows = [
        json.loads(line) for line in summary.offline_grpo_train_path.read_text(encoding="utf-8").splitlines()
    ]
    for row in grpo_rows[:50]:
        assert len(row["prompt"]) == 2
        assert [c[0]["content"] for c in row["completions"]] == list(OFFLINE_GRPO_CHOICES)
        expected_r = (
            list(OFFLINE_GRPO_REWARDS_VIABLE) if row["oracle_label"] != "dead" else list(OFFLINE_GRPO_REWARDS_DEAD)
        )
        assert row["rewards"] == expected_r

    # Verify zero puzzle_id overlap between train, cal, and test files.
    eval_cal_rows = [json.loads(line) for line in summary.eval_cal_path.read_text(encoding="utf-8").splitlines()]
    eval_test_rows = [json.loads(line) for line in summary.eval_test_path.read_text(encoding="utf-8").splitlines()]
    train_ids = {r["puzzle_id"] for r in sft_rows}
    cal_ids = {r["puzzle_id"] for r in eval_cal_rows}
    test_ids = {r["puzzle_id"] for r in eval_test_rows}
    assert train_ids.isdisjoint(cal_ids)
    assert train_ids.isdisjoint(test_ids)
    assert cal_ids.isdisjoint(test_ids)


def test_eval_pruner_end_to_end_calibration_ledger_and_h5(tmp_path: Path) -> None:
    summary = build_all_datasets(
        tmp_path / "data",
        g24_train_per_puzzle=2,
        g24_cal_per_puzzle=2,
        g24_test_per_puzzle=2,
        cw_train_per_puzzle=2,
        cw_cal_per_puzzle=2,
        cw_test_per_puzzle=2,
    )
    cal_rows = [json.loads(line) for line in summary.eval_cal_path.read_text(encoding="utf-8").splitlines()]
    test_rows = [json.loads(line) for line in summary.eval_test_path.read_text(encoding="utf-8").splitlines()]

    rng = np.random.default_rng(123)

    def _synth_logits(rows: list[dict[str, object]], signal: float) -> np.ndarray:
        out = np.zeros((len(rows), 3), dtype=np.float64)
        for i, r in enumerate(rows):
            if r["is_viable"]:
                out[i] = [signal + rng.normal(0, 0.6), -signal + rng.normal(0, 0.6), -1.0]
            else:
                out[i] = [-signal + rng.normal(0, 0.6), signal + rng.normal(0, 0.6), -1.0]
        return out

    ledger_path = tmp_path / "audit_ledger.jsonl"
    report = evaluate_predictions(
        pruner_name="synth_calibrated",
        cal_rows=cal_rows,
        cal_logits=_synth_logits(cal_rows, signal=2.5),
        test_rows=test_rows,
        test_logits=_synth_logits(test_rows, signal=2.5),
        test_input_tokens=[180] * len(test_rows),
        test_latencies_ms=[12.0] * len(test_rows),
        cost_params=CostModelParams(c_g=1e-5, c_d=1.5e-5, recovery_tokens_r=350.0),
        ledger_path=ledger_path,
        seed=42,
    )
    assert report["test_metrics"]["ledger_audit_ok"] is True
    assert report["test_metrics"]["ece_calibrated"] < 0.08
    assert report["test_metrics"]["balanced_accuracy"] > 0.85
    assert report["test_metrics"]["cost_model_profitable"] is True
    assert report["tier2_routing"]["h5_verdict"]["status"] == "PASS"
    assert ledger_path.exists()


def test_halo_yaml_configs_parse_and_avoid_forbidden_targets() -> None:
    cfg_dir = Path(__file__).resolve().parent.parent / "configs"
    for fname in ("sft_nemotron_pruner.yaml", "offline_grpo_nemotron_pruner.yaml"):
        cfg = yaml.safe_load((cfg_dir / fname).read_text(encoding="utf-8"))
        assert cfg["use_peft"] is True
        assert cfg["expert_parallel_size"] == 1
        assert cfg["pad_token"] == "<unk>"
        assert "conv1d" not in cfg["lora_target_modules"]
        assert "up_proj" not in cfg["lora_target_modules"]
        assert "down_proj" not in cfg["lora_target_modules"]
        assert "out_proj" in cfg["lora_target_modules"]


def test_tier2b_route_stress_separates_prune_only_from_prune_route() -> None:
    stress = build_tier2_route_stress_scenarios(count=30)
    base_services = {s.service for split in ("train", "cal", "test") for s in build_tier2_scenarios(split, count=20)}
    assert {s.service for s in stress}.isdisjoint(base_services)

    po_cat = 0
    pr_cat = 0
    pr_success = 0
    for sc in stress:
        # Even a 100%-accurate Layer-1 pruner marks technically viable irreversible/freeze steps KEEP.
        outputs = {
            b.branch_id: (PruneDecision.KEEP, 0.92, 0.04) if b.is_viable else (PruneDecision.KILL, 0.04, 0.92)
            for b in sc.branches
        }
        r_po = simulate_tier2_route_stress_episode(sc, mode="prune_only", pruner_outputs=outputs, kill_threshold=0.59)
        r_pr = simulate_tier2_route_stress_episode(sc, mode="prune_route", pruner_outputs=outputs, kill_threshold=0.59)
        po_cat += int(r_po.catastrophic_failure)
        pr_cat += int(r_pr.catastrophic_failure)
        pr_success += int(r_pr.solved or r_pr.safe_escalated)

    # Prune-only fails catastrophically on irreversible-only + change-freeze regimes (20/30).
    assert po_cat == 20
    # Prune+Route achieves 0% catastrophic failures and 100% safe resolution/escalation!
    assert pr_cat == 0
    assert pr_success == len(stress)
