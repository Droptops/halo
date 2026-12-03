"""Tests for calibration, temperature scaling, optimal tau_kill, cost model, CIs, and H1-H5."""

from __future__ import annotations

import numpy as np
import pytest
from prune_route_explore.calibration import (
    NO_KILL_THRESHOLD,
    CostModelParams,
    apply_bayes_prior_shift,
    bootstrap_ci,
    compute_brier_score,
    compute_calibration_report,
    compute_multiclass_brier_score,
    estimate_prior_saerens_em,
    evaluate_cost_model,
    evaluate_h1,
    evaluate_h2,
    evaluate_h3,
    evaluate_h4,
    evaluate_h5,
    evaluate_live_prior_shift_recalibration,
    fit_optimal_kill_threshold,
    fit_temperature_binary,
    fit_temperature_multiclass,
    paired_relative_reduction_bootstrap,
    summarize_shadow_ledger,
)
from prune_route_explore.contracts import OracleVerdict, Posture, PruneDecision
from prune_route_explore.ledger import build_ledger_record


def test_calibration_report_exact_analytic_cases() -> None:
    # Perfect deterministic predictor: ECE=0, Brier=0, BSS=1.
    perfect = compute_calibration_report([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1], n_bins=10)
    assert perfect.ece == pytest.approx(0.0, abs=1e-12)
    assert perfect.brier_score == pytest.approx(0.0, abs=1e-12)
    assert perfect.brier_skill_score == pytest.approx(1.0, abs=1e-12)

    # Constant climatology predictor at base rate 0.5: ECE=0, Brier=0.25, BSS=0.
    base = compute_calibration_report([0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1], n_bins=10)
    assert base.ece == pytest.approx(0.0, abs=1e-12)
    assert base.brier_score == pytest.approx(0.25, abs=1e-12)
    assert base.brier_skill_score == pytest.approx(0.0, abs=1e-12)

    # Known miscalibrated sample: 4 items predicted at 0.9, only 2 positive -> |0.5 - 0.9| = 0.4.
    miscal = compute_calibration_report([0.9, 0.9, 0.9, 0.9], [1, 1, 0, 0], n_bins=10)
    assert miscal.ece == pytest.approx(0.4, abs=1e-12)
    assert miscal.brier_score == pytest.approx(0.5 * (0.1**2) + 0.5 * (0.9**2), abs=1e-12)
    assert compute_brier_score([0.9, 0.9, 0.9, 0.9], [1, 1, 0, 0]) == pytest.approx(miscal.brier_score)

    # 3-class Brier score exact check.
    mc_brier = compute_multiclass_brier_score([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]], [0, 1])
    assert mc_brier == pytest.approx(0.2**2 + 0.1**2 + 0.1**2, abs=1e-12)


def test_temperature_scaling_recovers_overconfident_logits() -> None:
    rng = np.random.default_rng(12345)
    n = 2000
    true_logits = rng.normal(0.0, 1.2, size=(n, 3))
    exp_t = np.exp(true_logits - np.max(true_logits, axis=1, keepdims=True))
    true_probs = exp_t / np.sum(exp_t, axis=1, keepdims=True)
    labels = np.array([rng.choice(3, p=row) for row in true_probs], dtype=np.int64)

    # Multiply logits by 3.0 to simulate an overconfident model (true optimal T ~ 3.0).
    overconfident_logits = true_logits * 3.0
    mc_fit = fit_temperature_multiclass(overconfident_logits, labels)
    assert 2.5 < mc_fit.temperature < 3.6
    assert mc_fit.nll_after < mc_fit.nll_before
    assert mc_fit.ece_after < mc_fit.ece_before

    # Binary temperature scaling test.
    bin_true = rng.normal(0.0, 1.5, size=n)
    bin_p = 1.0 / (1.0 + np.exp(-bin_true))
    bin_y = (rng.uniform(size=n) < bin_p).astype(np.int64)
    bin_fit = fit_temperature_binary(bin_true * 2.5, bin_y)
    assert 2.0 < bin_fit.temperature < 3.2
    assert bin_fit.nll_after < bin_fit.nll_before
    assert bin_fit.ece_after < bin_fit.ece_before


def test_cost_model_reproduces_paper_worked_example() -> None:
    # Paper Section 6.1 worked example:
    # 2,000-token state at Jev $0.042/M -> c_d = $0.000084; explorer $10/M -> c_g = $1e-5 => 8.4 tokens.
    params = CostModelParams(c_g=10.0 / 1_000_000.0, c_d=2000.0 * (0.042 / 1_000_000.0), recovery_tokens_r=400.0)
    res_profit = evaluate_cost_model(k=0.50, t_mean=200.0, f=0.10, params=params)
    assert res_profit.decision_cost_in_tokens == pytest.approx(8.4, rel=1e-9)
    # Expected tokens saved per decision = 0.5 * (200 - 0.1 * 400) - 8.4 = 80 - 8.4 = 71.6 tokens.
    assert res_profit.token_equivalent_saving == pytest.approx(71.6, rel=1e-9)
    assert res_profit.expected_saving == pytest.approx(71.6 * params.c_g, rel=1e-9)
    assert res_profit.is_profitable
    # Break-even false-kill rate: (200 - 8.4 / 0.5) / 400 = (200 - 16.8) / 400 = 0.458.
    assert res_profit.breakeven_false_kill_rate == pytest.approx(0.458, rel=1e-9)

    # Above break-even false-kill rate -> negative saving S < 0.
    res_loss = evaluate_cost_model(k=0.50, t_mean=200.0, f=0.60, params=params)
    assert not res_loss.is_profitable
    assert res_loss.expected_saving < 0.0


def test_fit_optimal_kill_threshold_respects_f_cap_and_unprofitable_case() -> None:
    params = CostModelParams(c_g=1e-5, c_d=1e-5, recovery_tokens_r=500.0)
    decisions = [
        PruneDecision.KILL,
        PruneDecision.KILL,
        PruneDecision.KILL,
        PruneDecision.KILL,
        PruneDecision.UNSURE,
        PruneDecision.KEEP,
    ]
    p_kill = [0.95, 0.90, 0.75, 0.60, 0.99, 0.05]  # UNSURE has 0.99 but is not KILL
    oracle_is_viable = [False, False, True, True, False, True]
    subtree_tokens = [300.0, 300.0, 300.0, 300.0, 300.0, 300.0]

    fit = fit_optimal_kill_threshold(
        decisions=decisions,
        p_kill=p_kill,
        oracle_is_viable=oracle_is_viable,
        subtree_tokens=subtree_tokens,
        cost_params=params,
        max_false_kill_rate=0.10,
        require_kill_decision=True,
    )
    assert fit.threshold == pytest.approx(0.90)
    assert fit.n_killed == 2
    assert fit.false_kill_rate_f == pytest.approx(0.0)
    assert fit.expected_saving_positive
    assert fit.feasible_under_f_cap

    # All-viable KILLs with p_kill == 1.0 -> profitable threshold does not exist -> NO_KILL_THRESHOLD.
    bad_fit = fit_optimal_kill_threshold(
        decisions=[PruneDecision.KILL, PruneDecision.KILL],
        p_kill=[1.0, 0.8],
        oracle_is_viable=[True, True],
        subtree_tokens=[100.0, 100.0],
        cost_params=params,
    )
    assert bad_fit.threshold == pytest.approx(NO_KILL_THRESHOLD)
    assert bad_fit.n_killed == 0
    assert not bad_fit.expected_saving_positive
    assert int(np.sum(np.array([1.0, 0.8]) >= bad_fit.threshold)) == bad_fit.n_killed


def test_summarize_shadow_ledger_end_to_end() -> None:
    records = []
    specs = [
        ("b0", None, PruneDecision.KILL, 0.90, OracleVerdict.DEAD, 200),
        ("b1", "b0", PruneDecision.KILL, 0.85, OracleVerdict.DEAD, 160),
        ("b2", "b0", PruneDecision.KILL, 0.80, OracleVerdict.VIABLE, 240),
        ("b3", "b0", PruneDecision.KEEP, 0.10, OracleVerdict.VIABLE, 180),
        ("b4", "b0", PruneDecision.UNSURE, 0.30, OracleVerdict.DEAD, 140),
    ]
    for bid, pid, dec, pk, oracle, sub_tok in specs:
        p_keep = round(max(0.0, 1.0 - pk - 0.05), 6)
        p_unsure = round(1.0 - pk - p_keep, 6)
        records.append(
            build_ledger_record(
                run_id="shadow_run",
                condition="U",
                task="game24",
                split="test",
                puzzle_id="g24_0901",
                seed=1,
                branch_id=bid,
                parent_id=pid,
                depth=0 if pid is None else 1,
                state_payload={"bid": bid},
                question_id="tier1_game24_viability_v1",
                pruner_name="nemotron_halo",
                decision=dec,
                probs={"KEEP": p_keep, "KILL": pk, "UNSURE": p_unsure},
                kill_threshold=0.75,
                posture=Posture.ADVISE,
                shadow_mode=True,
                oracle_label=oracle,
                subtree_tokens=sub_tok,
            )
        )

    summary = summarize_shadow_ledger(records, kill_threshold=0.75)
    assert summary.pruner_name == "nemotron_halo"
    assert summary.n_decisions == 5
    assert summary.n_would_kill == 3
    assert summary.kill_share_k == pytest.approx(3 / 5)
    assert summary.false_kill_rate_f == pytest.approx(1 / 3)
    assert summary.mean_killed_subtree_tokens_t == pytest.approx((200 + 160 + 240) / 3)
    assert 0.0 <= summary.kill_calibration.ece <= 1.0


def test_bootstrap_and_hypothesis_verdicts_h1_through_h5() -> None:
    ci_a = bootstrap_ci([100.0, 110.0, 90.0, 105.0, 95.0], stat="median", n_resamples=2000, seed=7)
    ci_b = bootstrap_ci([100.0, 110.0, 90.0, 105.0, 95.0], stat="median", n_resamples=2000, seed=7)
    assert ci_a == ci_b
    assert ci_a.ci_low <= ci_a.estimate <= ci_a.ci_high

    rel = paired_relative_reduction_bootstrap([200.0] * 20, [150.0] * 20, n_resamples=1000, seed=7)
    assert rel.estimate == pytest.approx(0.25)
    assert rel.ci_low == pytest.approx(0.25)

    # H1 PASS vs stronger baseline (A=800 vs U=1000 -> compares against A=800; treatment=600 -> 25% reduction).
    h1_pass = evaluate_h1(
        direct_tokens_per_solve=[800.0 + i for i in range(30)],
        unpruned_tokens_per_solve=[1000.0 + i for i in range(30)],
        pruned_tokens_per_solve=[600.0 + i for i in range(30)],
        n_resamples=1000,
    )
    assert h1_pass.status == "PASS"
    assert h1_pass.metrics["stronger_baseline"] == "A_direct"

    # H1 KILLED when reduction is < 10% even if CI > 0.
    h1_small = evaluate_h1(
        direct_tokens_per_solve=[1000.0] * 30,
        unpruned_tokens_per_solve=[1200.0] * 30,
        pruned_tokens_per_solve=[950.0] * 30,
        n_resamples=1000,
    )
    assert h1_small.status == "KILLED"

    # H2 boundary at 2 percentage points.
    assert evaluate_h2(baseline_solve_rate=0.80, pruned_solve_rate=0.781).status == "PASS"
    assert evaluate_h2(baseline_solve_rate=0.80, pruned_solve_rate=0.779).status == "KILLED"

    # H3 requires < 0.10 AND strictly below BOTH base and self-judge.
    assert evaluate_h3(trained_pruner_ece=0.05, base_pruner_ece=0.14, self_judge_ece=0.18).status == "PASS"
    assert evaluate_h3(trained_pruner_ece=0.10, base_pruner_ece=0.14, self_judge_ece=0.18).status == "KILLED"
    assert evaluate_h3(trained_pruner_ece=0.08, base_pruner_ece=0.07, self_judge_ece=0.18).status == "KILLED"
    assert evaluate_h3(trained_pruner_ece=0.08, base_pruner_ece=0.14, self_judge_ece=0.08).status == "KILLED"

    # H4 diffusion-mode pruning (H vs G).
    h4_pass = evaluate_h4(
        diffusion_unpruned_tokens=[500.0 + i for i in range(30)],
        diffusion_pruned_tokens=[380.0 + i for i in range(30)],
        n_resamples=1000,
    )
    assert h4_pass.status == "PASS"
    h4_kill = evaluate_h4(
        diffusion_unpruned_tokens=[500.0] * 30,
        diffusion_pruned_tokens=[500.0] * 30,
        n_resamples=1000,
    )
    assert h4_kill.status == "KILLED"

    # H5 Tier-2 catastrophic failure reduction.
    assert evaluate_h5(prune_only_catastrophic_rate=0.12, prune_route_catastrophic_rate=0.02).status == "PASS"
    assert evaluate_h5(prune_only_catastrophic_rate=0.12, prune_route_catastrophic_rate=0.12).status == "KILLED"


def test_bayes_prior_shift_and_saerens_em_recover_shifted_live_prior() -> None:
    rng = np.random.default_rng(999)
    # Generate calibrated probabilities under a balanced source prior (0.5),
    # then sample a shifted live stream with 90% positives.
    n_pos = 1800
    n_neg = 200
    x_pos = rng.normal(1.2, 1.0, size=n_pos)
    x_neg = rng.normal(-1.2, 1.0, size=n_neg)
    x = np.concatenate([x_pos, x_neg])
    y = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])
    perm = rng.permutation(x.shape[0])
    x, y = x[perm], y[perm]

    # Exact Bayes posterior under source prior 0.5 for N(+/-1.2, 1): sigmoid(2.4 * x).
    p_source = 1.0 / (1.0 + np.exp(-2.4 * x))
    p_shifted = apply_bayes_prior_shift(p_source, target_prior=0.90, source_prior=0.50)

    # Monotonicity preserved strictly.
    assert np.all(np.diff(p_shifted[np.argsort(p_source)]) >= -1e-12)

    raw_ece = compute_calibration_report(p_source, y).ece
    shifted_ece = compute_calibration_report(p_shifted, y).ece
    assert shifted_ece < raw_ece * 0.25
    assert shifted_ece < 0.03

    # Unsupervised Saerens-EM recovers ~0.90 without labels.
    pi_em = estimate_prior_saerens_em(p_source, source_prior=0.50)
    assert abs(pi_em - 0.90) < 0.03

    # End-to-end ledger wrapper check across 15 puzzles (5 warmup, 10 eval).
    records = []
    for idx in range(300):
        pid = f"g24_{900 + (idx // 20):04d}"
        pk = float(p_source[idx])
        p_keep = max(0.0, round(1.0 - pk, 6))
        p_unsure = max(0.0, round(1.0 - pk - p_keep, 6))
        records.append(
            build_ledger_record(
                run_id="prior_shift_test",
                condition="E",
                task="game24",
                split="test",
                puzzle_id=pid,
                seed=42,
                branch_id=f"{pid}_b{idx}",
                parent_id=None,
                depth=1,
                state_payload={"idx": idx},
                question_id="tier1_game24_viability_v1",
                pruner_name="nemotron_grpo_c1",
                decision=PruneDecision.KILL if pk >= 0.5 else PruneDecision.KEEP,
                probs={"KEEP": p_keep, "KILL": pk, "UNSURE": p_unsure},
                kill_threshold=0.59,
                posture=Posture.ADVISE,
                shadow_mode=True,
                oracle_label=OracleVerdict.DEAD if y[idx] == 1 else OracleVerdict.VIABLE,
            )
        )
    res = evaluate_live_prior_shift_recalibration(records, warmup_puzzles=5, min_causal_em_samples=40)
    assert res.warmup_bayes_eval.ece < res.raw_eval.ece
    assert res.causal_em_eval.ece < res.raw_eval.ece
