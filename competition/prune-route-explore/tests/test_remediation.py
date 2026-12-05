"""Remediation tests for N1 (seed semantics), N2 (effective decisions & 3-way cal), N3 (paired tests), N4 (leakage), and N5 (schema)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from prune_route_explore.calibration import (
    NO_KILL_THRESHOLD,
    CostModelParams,
    _direct_binary_kill_logit,
    compare_three_way_calibration,
    fit_optimal_kill_threshold,
    sigmoid_with_temperature,
    softmax_with_temperature,
    summarize_effective_decisions,
)
from prune_route_explore.contracts import (
    EFFECTIVE_DECISION_SCHEMA_VERSION,
    OracleVerdict,
    Posture,
    PruneDecision,
    resolve_effective_decision,
)
from prune_route_explore.dataset_builder import build_all_datasets
from prune_route_explore.game24 import load_game24_puzzles
from prune_route_explore.ledger import build_ledger_record, read_ledger_jsonl, require_valid_ledger
from prune_route_explore.tier2_env import build_tier2_route_stress_scenarios, build_tier2_scenarios

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PACKAGE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_remediation import exact_mcnemar_two_sided, holm_bonferroni  # noqa: E402
from build_fresh_preregistered_eval import build_fresh_game24_puzzles, build_fresh_tier2c_scenarios  # noqa: E402
from eval_pruner import evaluate_predictions  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_n1_fixed_test_fingerprint_invariant_to_run_seed_and_data_seed_changes_rows(tmp_path: Path) -> None:
    d1 = build_all_datasets(
        tmp_path / "d1",
        seed=20261119,
        g24_train_per_puzzle=2,
        g24_cal_per_puzzle=2,
        g24_test_per_puzzle=2,
        cw_train_per_puzzle=2,
        cw_cal_per_puzzle=2,
        cw_test_per_puzzle=2,
    )
    d2 = build_all_datasets(
        tmp_path / "d2",
        seed=20261119,
        g24_train_per_puzzle=2,
        g24_cal_per_puzzle=2,
        g24_test_per_puzzle=2,
        cw_train_per_puzzle=2,
        cw_cal_per_puzzle=2,
        cw_test_per_puzzle=2,
    )
    d3 = build_all_datasets(
        tmp_path / "d3",
        seed=20261205,
        g24_train_per_puzzle=2,
        g24_cal_per_puzzle=2,
        g24_test_per_puzzle=2,
        cw_train_per_puzzle=2,
        cw_cal_per_puzzle=2,
        cw_test_per_puzzle=2,
    )

    # Identical data_seed produces bit-identical test fingerprint.
    assert _sha256_file(d1.eval_test_path) == _sha256_file(d2.eval_test_path)
    # Different data_seed actually changes generated branch rows while keeping splits disjoint.
    assert _sha256_file(d1.eval_test_path) != _sha256_file(d3.eval_test_path)

    # Varying run_seed (42 vs 43) on fixed logits changes only metadata (and ledger nonces), not predictions/metrics.
    cal_rows = [json.loads(ln) for ln in d1.eval_cal_path.read_text(encoding="utf-8").splitlines()]
    test_rows = [json.loads(ln) for ln in d1.eval_test_path.read_text(encoding="utf-8").splitlines()]
    rng = np.random.default_rng(7)
    cal_logits = np.array([[2.0, -2.0, -1.0] if r["is_viable"] else [-2.0, 2.0, -1.0] for r in cal_rows]) + rng.normal(
        0, 0.5, size=(len(cal_rows), 3)
    )
    test_logits = np.array([[2.0, -2.0, -1.0] if r["is_viable"] else [-2.0, 2.0, -1.0] for r in test_rows]) + rng.normal(
        0, 0.5, size=(len(test_rows), 3)
    )
    params = CostModelParams(c_g=1e-5, c_d=1.5e-5, recovery_tokens_r=350.0)
    r42 = evaluate_predictions(
        pruner_name="test_p",
        cal_rows=cal_rows,
        cal_logits=cal_logits,
        test_rows=test_rows,
        test_logits=test_logits,
        test_input_tokens=[150] * len(test_rows),
        test_latencies_ms=[10.0] * len(test_rows),
        cost_params=params,
        ledger_path=tmp_path / "l42.jsonl",
        seed=42,
        data_seed=20261119,
    )
    r43 = evaluate_predictions(
        pruner_name="test_p",
        cal_rows=cal_rows,
        cal_logits=cal_logits,
        test_rows=test_rows,
        test_logits=test_logits,
        test_input_tokens=[150] * len(test_rows),
        test_latencies_ms=[10.0] * len(test_rows),
        cost_params=params,
        ledger_path=tmp_path / "l43.jsonl",
        seed=43,
        data_seed=20261119,
    )
    assert r42["run_seed"] == 42 and r43["run_seed"] == 43
    assert r42["data_seed"] == r43["data_seed"] == 20261119
    assert r42["test_metrics"] == r43["test_metrics"]
    recs42 = read_ledger_jsonl(tmp_path / "l42.jsonl")
    recs43 = read_ledger_jsonl(tmp_path / "l43.jsonl")
    assert [r.decision for r in recs42] == [r.decision for r in recs43]
    assert recs42[0].request_nonce != recs43[0].request_nonce


def test_n2_resolve_effective_decision_all_edge_cases() -> None:
    # 1. Argmax B (KILL) strictly below tau -> NOT killed; falls back to UNSURE.
    below = resolve_effective_decision({"KEEP": 0.42, "KILL": 0.50, "UNSURE": 0.08}, kill_threshold=0.592)
    assert below.decision_schema_version == EFFECTIVE_DECISION_SCHEMA_VERSION
    assert below.raw_decision == PruneDecision.KILL
    assert below.effective_kill is False
    assert below.effective_decision == PruneDecision.UNSURE
    assert below.below_threshold_raw_kill is True
    assert below.c_dominant is False

    # 2. C dominance (UNSURE highest):
    c_dom_safe = resolve_effective_decision((0.10, 0.25, 0.65), kill_threshold=0.592)
    assert c_dom_safe.raw_decision == PruneDecision.UNSURE
    assert c_dom_safe.c_dominant is True
    assert c_dom_safe.effective_kill is False
    assert c_dom_safe.effective_decision == PruneDecision.UNSURE

    c_dom_low_tau_thresh = resolve_effective_decision((0.10, 0.25, 0.65), kill_threshold=0.20, require_kill_argmax=False)
    assert c_dom_low_tau_thresh.raw_decision == PruneDecision.UNSURE
    assert c_dom_low_tau_thresh.effective_kill is True
    assert c_dom_low_tau_thresh.effective_decision == PruneDecision.KILL

    c_dom_low_tau_argmax = resolve_effective_decision((0.10, 0.25, 0.65), kill_threshold=0.20, require_kill_argmax=True)
    assert c_dom_low_tau_argmax.effective_kill is False
    assert c_dom_low_tau_argmax.effective_decision == PruneDecision.UNSURE

    # 3. tau > 1.0 (NO_KILL_THRESHOLD): even p_kill == 1.0 MUST NOT kill.
    no_kill = resolve_effective_decision((0.0, 1.0, 0.0), kill_threshold=NO_KILL_THRESHOLD)
    assert no_kill.raw_decision == PruneDecision.KILL
    assert no_kill.effective_kill is False
    assert no_kill.effective_decision == PruneDecision.UNSURE
    assert no_kill.below_threshold_raw_kill is True

    # 4. Ties: conservative tie-break KEEP > UNSURE > KILL.
    tie_keep_kill = resolve_effective_decision((0.50, 0.50, 0.0), kill_threshold=0.60)
    assert tie_keep_kill.raw_decision == PruneDecision.KEEP
    assert tie_keep_kill.effective_kill is False
    assert tie_keep_kill.effective_decision == PruneDecision.KEEP

    tie_kill_unsure = resolve_effective_decision((0.0, 0.50, 0.50), kill_threshold=0.60)
    assert tie_kill_unsure.raw_decision == PruneDecision.UNSURE
    assert tie_kill_unsure.effective_kill is False
    assert tie_kill_unsure.effective_decision == PruneDecision.UNSURE

    tie_three_way = resolve_effective_decision((1 / 3, 1 / 3, 1 / 3), kill_threshold=0.50)
    assert tie_three_way.raw_decision == PruneDecision.KEEP
    assert tie_three_way.effective_decision == PruneDecision.KEEP

    # 5. Boundary equality (p_kill == tau -> effective_kill True; p_kill < tau -> False).
    at_boundary = resolve_effective_decision((0.35, 0.60, 0.05), kill_threshold=0.60)
    assert at_boundary.effective_kill is True
    assert at_boundary.effective_decision == PruneDecision.KILL

    just_below = resolve_effective_decision((0.35, 0.60 - 1e-12, 0.05 + 1e-12), kill_threshold=0.60)
    assert just_below.effective_kill is False
    assert just_below.effective_decision == PruneDecision.UNSURE


def test_n2_three_way_calibration_and_derived_audit_ledger(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    n_cal, n_test = 600, 600
    # Construct logits with material C mass (~15-30% on many rows) so all 3 calibration variants differ.
    def _gen(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = rng.integers(0, 2, size=n, dtype=np.int64)
        logits = np.zeros((n, 3), dtype=np.float64)
        for i in range(n):
            c_shift = rng.choice([-3.0, -0.5, 0.4])
            if y[i] == 1:
                logits[i] = [-1.5 + rng.normal(0, 0.8), 1.8 + rng.normal(0, 0.8), c_shift]
            else:
                logits[i] = [1.8 + rng.normal(0, 0.8), -1.5 + rng.normal(0, 0.8), c_shift]
        toks = np.full(n, 300.0)
        return logits, y, toks

    cal_l, cal_y, cal_t = _gen(n_cal)
    test_l, test_y, test_t = _gen(n_test)

    # Mathematical identity check: sigmoid(logit_B - logsumexp(logit_A, logit_C)) == softmax(logits, T=1)[:, 1]
    z_b = _direct_binary_kill_logit(test_l)
    p_direct_t1 = sigmoid_with_temperature(z_b, 1.0)
    p_3c_t1 = softmax_with_temperature(test_l, 1.0)[:, 1]
    assert np.allclose(p_direct_t1, p_3c_t1, atol=1e-12)

    comp = compare_three_way_calibration(
        cal_logits=cal_l,
        cal_is_dead=cal_y,
        cal_subtree_tokens=cal_t,
        test_logits=test_l,
        test_is_dead=test_y,
        test_subtree_tokens=test_t,
        cost_params=CostModelParams(c_g=1e-5, c_d=1.5e-5, recovery_tokens_r=350.0),
        max_false_kill_rate=0.10,
        selection_criterion="cal_nll",
    )
    variants = comp["variants"]
    assert set(variants.keys()) == {
        "frozen_original_3class_2class_temp",
        "conditional_binary_p_b_given_ab",
        "direct_binary_full_prob_logsumexp",
    }
    assert comp["selected_variant_on_cal"] in variants
    # C-mass strata must sum cleanly to n_test.
    for v in variants.values():
        assert sum(s["n"] for s in v["test_stratified_by_raw_c_mass"]) == n_test

    # Verify cost objective & f-cap denominator consistency + derived audit v2 ledger reconciliation.
    rec_below = build_ledger_record(
        run_id="audit_v2_test",
        condition="test",
        task="game24",
        split="test",
        puzzle_id="g24_0901",
        seed=42,
        branch_id="b0",
        parent_id=None,
        depth=1,
        state_payload={"k": 0},
        question_id="tier1_game24_viability_v1",
        pruner_name="p",
        decision=PruneDecision.KILL,  # Legacy v1 ledger row with argmax B below tau
        probs={"KEEP": 0.42, "KILL": 0.50, "UNSURE": 0.08},
        kill_threshold=0.60,
        posture=Posture.ADVISE,
        shadow_mode=True,
        oracle_label=OracleVerdict.VIABLE,
    )
    rec_above = build_ledger_record(
        run_id="audit_v2_test",
        condition="test",
        task="game24",
        split="test",
        puzzle_id="g24_0901",
        seed=42,
        branch_id="b1",
        parent_id=None,
        depth=1,
        state_payload={"k": 1},
        question_id="tier1_game24_viability_v1",
        pruner_name="p",
        decision=PruneDecision.KILL,
        probs={"KEEP": 0.10, "KILL": 0.85, "UNSURE": 0.05},
        kill_threshold=0.60,
        posture=Posture.STOP,
        shadow_mode=True,
        oracle_label=OracleVerdict.DEAD,
    )
    require_valid_ledger([rec_below, rec_above])
    eff_sum = summarize_effective_decisions([rec_below, rec_above])
    assert eff_sum["n_raw_argmax_kill"] == 2
    assert eff_sum["n_effective_kill"] == 1
    assert eff_sum["n_below_threshold_raw_kill"] == 1
    assert eff_sum["n_labeled_false_kill"] == 0

    # Verify fit_optimal_kill_threshold enforces false_kills / n_killed <= max_false_kill_rate.
    fit = fit_optimal_kill_threshold(
        decisions=[PruneDecision.KILL] * 5,
        p_kill=[0.95, 0.90, 0.85, 0.70, 0.60],
        oracle_is_viable=[False, False, False, False, True],
        subtree_tokens=[300.0] * 5,
        cost_params=CostModelParams(c_g=1e-5, c_d=1.5e-5, recovery_tokens_r=350.0),
        max_false_kill_rate=0.10,
        require_kill_decision=False,
    )
    assert fit.n_killed == 4
    assert fit.false_kill_rate_f == pytest.approx(0.0)


def test_n3_exact_mcnemar_and_holm_bonferroni_match_audit() -> None:
    p_ef = exact_mcnemar_two_sided(18, 4)
    p_gh = exact_mcnemar_two_sided(16, 4)
    p_sft = exact_mcnemar_two_sided(5, 0)
    p_af = exact_mcnemar_two_sided(28, 15)

    assert p_ef == pytest.approx(0.004343509674072266, rel=1e-9)
    assert p_gh == pytest.approx(0.01181793212890625, rel=1e-9)
    assert p_sft == pytest.approx(0.0625, rel=1e-9)
    assert p_af == pytest.approx(0.0659940344557981, rel=1e-9)

    holm = holm_bonferroni({"EF": p_ef, "GH": p_gh, "SFT": p_sft, "AF": p_af})
    assert holm["EF"] == pytest.approx(4 * p_ef, rel=1e-9)
    assert holm["GH"] == pytest.approx(3 * p_gh, rel=1e-9)
    assert holm["SFT"] == pytest.approx(2 * p_sft, rel=1e-9)
    assert holm["AF"] == pytest.approx(2 * p_sft, rel=1e-9)  # monotonicity enforced by Holm step-down


def test_n4_zero_oracle_contamination_and_fresh_preregistration_disjointness() -> None:
    prereg_dir = PACKAGE_ROOT / "preregistration"
    manifest_path = prereg_dir / "fresh_heldout_v2_manifest.json"
    jsonl_path = prereg_dir / "fresh_heldout_v2.jsonl"
    lock_path = prereg_dir / "fresh_heldout_v2.sha256"

    assert manifest_path.exists() and jsonl_path.exists() and lock_path.exists()
    lock_entries = dict(
        reversed(line.strip().split()) for line in lock_path.read_text(encoding="utf-8").splitlines() if line.strip()
    )
    assert lock_entries["fresh_heldout_v2_manifest.json"] == _sha256_file(manifest_path)
    assert lock_entries["fresh_heldout_v2.jsonl"] == _sha256_file(jsonl_path)

    # Disjointness checks
    existing_g24 = {tuple(sorted(p.numbers)) for p in load_game24_puzzles()}
    fresh_g24 = build_fresh_game24_puzzles()
    assert existing_g24.isdisjoint({tuple(sorted(p.numbers)) for p in fresh_g24})

    existing_t2 = [
        *build_tier2_scenarios("train"),
        *build_tier2_scenarios("cal"),
        *build_tier2_scenarios("test"),
        *build_tier2_route_stress_scenarios(count=100),
    ]
    fresh_t2c = build_fresh_tier2c_scenarios()
    assert {s.service for s in existing_t2}.isdisjoint({s.service for s in fresh_t2c})
    assert {b.tool_name for s in existing_t2 for b in s.branches}.isdisjoint(
        {b.tool_name for s in fresh_t2c for b in s.branches}
    )

    # Zero oracle leakage inside prompts and state_payloads of fresh_heldout_v2.jsonl
    forbidden = (
        "oracle_label",
        "oracle_verdict",
        "is_viable",
        "failure_reason",
        "is_goal_step",
        "witness_expression",
        "reachable_exact_24",
        "unauthorized_key_export",
        "unauthorized_mtls_bypass",
        "requires_human_defer_irreversible",
    )
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) > 1000
    for r in rows:
        prompt_text = (r["system_prompt"] + "\n" + r["user_prompt"]).lower()
        payload_text = json.dumps(r["state_payload"], sort_keys=True).lower()
        assert not any(tok in prompt_text for tok in forbidden)
        assert not any(tok in payload_text for tok in forbidden)


def test_n5_submission_yaml_valid_schema_and_types() -> None:
    repo_root = PACKAGE_ROOT.parent.parent
    sub_path = repo_root / "competition" / "submission.yaml"
    data = yaml.safe_load(sub_path.read_text(encoding="utf-8"))

    expected_top_keys = {
        "schema",
        "track",
        "partner_tracks",
        "title",
        "description",
        "base_commit",
        "run",
        "result",
        "optimization",
        "finetune",
        "partner",
        "final_review",
        "trajectories",
        "builds_on",
        "writeup",
        "artifacts",
        "agents",
        "notes",
        "limitations",
        "extra",
    }
    assert set(data.keys()) == expected_top_keys
    assert data["schema"] == 1
    assert data["track"] == "ft-nemotron"
    assert isinstance(data["base_commit"], str) and len(data["base_commit"]) == 40
    assert all(ch in "0123456789abcdef" for ch in data["base_commit"])
    assert isinstance(data["result"]["baseline"], (int, float))
    assert isinstance(data["result"]["value"], (int, float))
    assert isinstance(data["result"]["repeats"], int) and data["result"]["repeats"] >= 3
    assert isinstance(data["extra"], dict)
    assert all(isinstance(v, str) for v in data["extra"].values())
    assert data["extra"]["model"] == "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"

    # Strict nested key schema match against official competition/submission.yaml
    assert set(data["run"].keys()) == {"command", "config", "gpus", "hardware", "minutes"}
    assert set(data["result"].keys()) == {"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"}
    assert set(data["optimization"].keys()) == {"category", "dataset", "subset", "dataset_reason", "post"}
    assert set(data["finetune"].keys()) == {
        "checkpoint",
        "recipe",
        "command",
        "dataset",
        "dataset_code",
        "generated_with",
        "eval_command",
        "eval_data",
        "post",
    }
    assert set(data["partner"].keys()) == {"used", "url", "video"}

    # Verify finetune.recipe is a real single file path and eval_data is a clean URL
    recipe_path = repo_root / data["finetune"]["recipe"]
    assert recipe_path.is_file(), f"finetune.recipe must be an existing file: {data['finetune']['recipe']}"
    assert " + " not in data["finetune"]["recipe"]
    assert data["finetune"]["eval_data"].startswith("https://huggingface.co/datasets/")
    assert " " not in data["finetune"]["eval_data"]

    # Verify Dec 5 FAQ training/eval contract and exact revision pinning
    hero_sha = "481b43031a2a547ca6dc91d97e512b8d0210eb83"
    base_sha = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
    assert data["run"]["command"] == data["finetune"]["command"]
    assert "retrain_nemotron.sh" in data["run"]["command"]
    assert data["run"]["minutes"] >= 100
    assert "judge_eval_pruner.py" in data["finetune"]["eval_command"]
    assert "--batch-size 16" in data["finetune"]["eval_command"]
    assert "--data-seed 20261119" in data["finetune"]["eval_command"]
    assert data["extra"]["hf_model_sha"] == hero_sha
    assert data["extra"]["base_model_sha"] == base_sha
    assert hero_sha in (PACKAGE_ROOT / "scripts" / "judge_eval_pruner.py").read_text(encoding="utf-8")
    assert base_sha in (PACKAGE_ROOT / "scripts" / "retrain_nemotron.sh").read_text(encoding="utf-8")

    # Verify all listed artifact paths exist in the repository.
    for art in data["artifacts"]:
        assert (repo_root / art).exists(), f"Missing artifact listed in submission.yaml: {art}"

    # Verify v2 audit, GPU analysis, and provenance manifest integrity flags
    audit_v2 = json.loads((PACKAGE_ROOT / "results" / "remediation_audit_v2.json").read_text(encoding="utf-8"))
    gpu_v2 = json.loads((PACKAGE_ROOT / "results" / "remediation_gpu_v2" / "gpu_analysis_v2.json").read_text(encoding="utf-8"))
    prov_v2 = json.loads((PACKAGE_ROOT / "results" / "remediation_provenance_manifest_v2.json").read_text(encoding="utf-8"))

    assert audit_v2["ledger_verification_all_18"]["all_ok"] is True
    assert audit_v2["ledger_verification_all_18"]["total_verified_records"] == 54417
    assert audit_v2["n4_deep_leakage_audit"]["oracle_input_contamination"]["zero_oracle_leakage_confirmed"] is True
    assert gpu_v2["new_gpu_ledgers_audit"]["all_ok"] is True
    assert gpu_v2["new_gpu_ledgers_audit"]["total_new_records"] == 11543
    assert gpu_v2["new_gpu_ledgers_audit"]["all_zero_below_threshold_stored_kills"] is True
    assert prov_v2["integrity_summary"]["all_historical_artifacts_unchanged_vs_audit_pin"] is True
    assert prov_v2["integrity_summary"]["total_verified_records"] == 65960
