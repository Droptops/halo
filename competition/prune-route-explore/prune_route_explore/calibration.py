"""Calibration, temperature scaling, cost model, bootstrap CIs, and H1-H5 evaluators."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize_scalar

from prune_route_explore.contracts import OracleVerdict, PruneDecision
from prune_route_explore.ledger import LedgerRecord

DEFAULT_N_BINS = 15
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_ALPHA = 0.05
DEFAULT_BOOTSTRAP_SEED = 20261119
PROB_EPS = 1e-12

H1_MIN_MEDIAN_REDUCTION = 0.10
H2_MAX_SOLVE_RATE_DROP = 0.02
H3_MAX_ECE = 0.10


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """Single bin in an expected calibration error reliability table."""

    lower: float
    upper: float
    count: int
    mean_pred: float
    empirical_rate: float
    abs_gap: float


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Binary probability calibration summary (ECE, adaptive ECE, Brier, BSS, NLL)."""

    ece: float
    adaptive_ece: float
    brier_score: float
    brier_skill_score: float | None
    nll: float
    n_samples: int
    positive_rate: float
    bins: tuple[ReliabilityBin, ...]


@dataclass(frozen=True, slots=True)
class TemperatureScalingResult:
    """Fitted post-hoc temperature scaling parameters and calibration deltas."""

    temperature: float
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float


@dataclass(frozen=True, slots=True)
class CostModelParams:
    """Economic inputs to the Prune, Route, Explore cost model S = k(T - fR)c_g - c_d."""

    c_g: float
    c_d: float
    recovery_tokens_r: float


@dataclass(frozen=True, slots=True)
class CostModelResult:
    """Evaluated pruning economics from Section 6.1."""

    expected_saving: float
    token_equivalent_saving: float | None
    decision_cost_in_tokens: float | None
    breakeven_false_kill_rate: float | None
    is_profitable: bool
    k: float
    t_mean: float
    f: float
    r_mean: float


@dataclass(frozen=True, slots=True)
class KillThresholdFit:
    """Calibration-split optimal kill threshold tau_kill and expected savings."""

    threshold: float
    kill_share_k: float
    false_kill_rate_f: float
    mean_killed_subtree_tokens_t: float
    expected_saving: float
    expected_saving_positive: bool
    feasible_under_f_cap: bool
    n_samples: int
    n_killed: int


@dataclass(frozen=True, slots=True)
class ShadowRunSummary:
    """Exact-oracle shadow-run metrics extracted from committed ledger records."""

    pruner_name: str
    n_decisions: int
    n_would_kill: int
    kill_share_k: float
    false_kill_rate_f: float
    mean_killed_subtree_tokens_t: float | None
    kill_calibration: CalibrationReport


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """Seeded percentile bootstrap confidence interval."""

    estimate: float
    ci_low: float
    ci_high: float
    alpha: float
    n_resamples: int
    seed: int


@dataclass(frozen=True, slots=True)
class HypothesisVerdict:
    """Pre-registered hypothesis test outcome."""

    hypothesis_id: str
    status: Literal["PASS", "KILLED", "NOT_RUN"]
    summary: str
    metrics: dict[str, float | bool | str | None]


def _validate_binary_inputs(
    probs: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert binary probability and label arrays."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.ndim != 1 or y.ndim != 1 or p.shape[0] != y.shape[0]:
        raise ValueError(f"Expected matching 1D arrays, got shapes {p.shape} and {y.shape}.")
    if p.shape[0] == 0:
        raise ValueError("Cannot compute calibration metrics on an empty sample.")
    if np.any((p < 0.0) | (p > 1.0)) or not np.all(np.isfinite(p)):
        raise ValueError("Predicted probabilities must be finite and within [0, 1].")
    if np.any((y != 0.0) & (y != 1.0)):
        raise ValueError("Binary labels must contain only 0 and 1.")
    return p, y


def compute_brier_score(
    probs: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
) -> float:
    """Compute binary Brier score mean((p - y)^2)."""
    p, y = _validate_binary_inputs(probs, labels)
    return float(np.mean((p - y) ** 2))


def compute_multiclass_brier_score(
    probs_matrix: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
) -> float:
    """Compute multi-class Brier score mean(sum_c (p_c - 1[y=c])^2)."""
    p = np.asarray(probs_matrix, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or y.ndim != 1 or p.shape[0] != y.shape[0] or p.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, C) probs and (N,) labels, got {p.shape} and {y.shape}.")
    if np.any((y < 0) | (y >= p.shape[1])):
        raise ValueError(f"Class labels must lie in [0, {p.shape[1] - 1}].")
    one_hot = np.zeros_like(p)
    one_hot[np.arange(p.shape[0]), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def compute_binary_nll(
    probs: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
) -> float:
    """Compute mean binary negative log-likelihood."""
    p, y = _validate_binary_inputs(probs, labels)
    p_clip = np.clip(p, PROB_EPS, 1.0 - PROB_EPS)
    return float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))


def compute_calibration_report(
    probs: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
    *,
    n_bins: int = DEFAULT_N_BINS,
) -> CalibrationReport:
    """Compute equal-width ECE, adaptive equal-mass ECE, Brier, BSS, NLL, and reliability bins."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    p, y = _validate_binary_inputs(probs, labels)
    n = int(p.shape[0])

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[ReliabilityBin] = []
    ece = 0.0
    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        mask = (p >= lo) & (p <= hi) if idx == 0 else (p > lo) & (p <= hi)
        count = int(np.sum(mask))
        if count == 0:
            bins.append(
                ReliabilityBin(
                    lower=lo,
                    upper=hi,
                    count=0,
                    mean_pred=0.0,
                    empirical_rate=0.0,
                    abs_gap=0.0,
                )
            )
            continue
        mean_pred = float(np.mean(p[mask]))
        emp_rate = float(np.mean(y[mask]))
        gap = abs(emp_rate - mean_pred)
        ece += (count / n) * gap
        bins.append(
            ReliabilityBin(
                lower=lo,
                upper=hi,
                count=count,
                mean_pred=mean_pred,
                empirical_rate=emp_rate,
                abs_gap=gap,
            )
        )

    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]
    adaptive_bins = min(n_bins, n)
    adaptive_ece = 0.0
    for chunk_p, chunk_y in zip(
        np.array_split(p_sorted, adaptive_bins),
        np.array_split(y_sorted, adaptive_bins),
        strict=True,
    ):
        cnt = int(chunk_p.shape[0])
        if cnt > 0:
            adaptive_ece += (cnt / n) * abs(float(np.mean(chunk_y)) - float(np.mean(chunk_p)))

    brier = float(np.mean((p - y) ** 2))
    pos_rate = float(np.mean(y))
    ref_brier = pos_rate * (1.0 - pos_rate)
    bss = None if ref_brier <= 0.0 else float(1.0 - (brier / ref_brier))
    nll = compute_binary_nll(p, y)

    return CalibrationReport(
        ece=float(ece),
        adaptive_ece=float(adaptive_ece),
        brier_score=brier,
        brier_skill_score=bss,
        nll=nll,
        n_samples=n,
        positive_rate=pos_rate,
        bins=tuple(bins),
    )


def softmax_with_temperature(logits: Sequence[Sequence[float]] | np.ndarray, temperature: float) -> np.ndarray:
    """Apply numerically stable temperature-scaled softmax row-wise."""
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be > 0, got {temperature}.")
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D logits array, got shape {arr.shape}.")
    scaled = arr / temperature
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def sigmoid_with_temperature(logits: Sequence[float] | np.ndarray, temperature: float) -> np.ndarray:
    """Apply numerically stable temperature-scaled logistic sigmoid."""
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be > 0, got {temperature}.")
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 1D logits array, got shape {arr.shape}.")
    scaled = np.clip(arr / temperature, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-scaled))


def _multiclass_top_label_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int) -> float:
    """Compute top-label confidence ECE for multi-class predictions."""
    conf = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == labels).astype(np.int64)
    return compute_calibration_report(conf, correct, n_bins=n_bins).ece


def _multiclass_nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    """Compute exact cross-entropy NLL at the given temperature."""
    scaled = logits / temperature
    max_per_row = np.max(scaled, axis=1, keepdims=True)
    log_sum_exp = max_per_row[:, 0] + np.log(np.sum(np.exp(scaled - max_per_row), axis=1))
    target_logits = scaled[np.arange(logits.shape[0]), labels]
    return float(np.mean(log_sum_exp - target_logits))


def fit_temperature_multiclass(
    logits: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    min_temp: float = 0.05,
    max_temp: float = 20.0,
    n_bins: int = DEFAULT_N_BINS,
) -> TemperatureScalingResult:
    """Fit post-hoc scalar temperature minimizing NLL on calibration-split logits."""
    arr = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if arr.ndim != 2 or y.ndim != 1 or arr.shape[0] != y.shape[0] or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, C) logits and (N,) labels, got {arr.shape} and {y.shape}.")
    if np.any((y < 0) | (y >= arr.shape[1])):
        raise ValueError(f"Labels must lie in [0, {arr.shape[1] - 1}].")

    nll_before = _multiclass_nll(arr, y, 1.0)
    ece_before = _multiclass_top_label_ece(softmax_with_temperature(arr, 1.0), y, n_bins=n_bins)

    opt = minimize_scalar(
        lambda t: _multiclass_nll(arr, y, float(t)),
        bounds=(min_temp, max_temp),
        method="bounded",
    )
    best_temp = float(opt.x)
    nll_after = _multiclass_nll(arr, y, best_temp)
    ece_after = _multiclass_top_label_ece(softmax_with_temperature(arr, best_temp), y, n_bins=n_bins)
    return TemperatureScalingResult(
        temperature=best_temp,
        nll_before=nll_before,
        nll_after=nll_after,
        ece_before=ece_before,
        ece_after=ece_after,
    )


def fit_temperature_binary(
    logits: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
    *,
    min_temp: float = 0.05,
    max_temp: float = 20.0,
    n_bins: int = DEFAULT_N_BINS,
) -> TemperatureScalingResult:
    """Fit post-hoc scalar temperature minimizing binary NLL on calibration logits."""
    arr = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if arr.ndim != 1 or y.ndim != 1 or arr.shape[0] != y.shape[0] or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty matching 1D arrays, got {arr.shape} and {y.shape}.")
    if np.any((y != 0.0) & (y != 1.0)):
        raise ValueError("Binary labels must contain only 0 and 1.")

    probs_before = sigmoid_with_temperature(arr, 1.0)
    nll_before = compute_binary_nll(probs_before, y)
    ece_before = compute_calibration_report(probs_before, y, n_bins=n_bins).ece

    opt = minimize_scalar(
        lambda t: compute_binary_nll(sigmoid_with_temperature(arr, float(t)), y),
        bounds=(min_temp, max_temp),
        method="bounded",
    )
    best_temp = float(opt.x)
    probs_after = sigmoid_with_temperature(arr, best_temp)
    nll_after = compute_binary_nll(probs_after, y)
    ece_after = compute_calibration_report(probs_after, y, n_bins=n_bins).ece
    return TemperatureScalingResult(
        temperature=best_temp,
        nll_before=nll_before,
        nll_after=nll_after,
        ece_before=ece_before,
        ece_after=ece_after,
    )


def evaluate_cost_model(
    *,
    k: float,
    t_mean: float,
    f: float,
    params: CostModelParams,
) -> CostModelResult:
    """Evaluate expected pruning savings S = k(T - fR)c_g - c_d from Section 6.1."""
    if not (0.0 <= k <= 1.0):
        raise ValueError(f"Kill share k must lie in [0, 1], got {k}.")
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"False-kill rate f must lie in [0, 1], got {f}.")
    if t_mean < 0.0 or params.recovery_tokens_r < 0.0 or params.c_g < 0.0 or params.c_d < 0.0:
        raise ValueError("Cost model quantities T, R, c_g, and c_d must be non-negative.")

    expected_saving = k * (t_mean - f * params.recovery_tokens_r) * params.c_g - params.c_d
    decision_cost_tokens = (params.c_d / params.c_g) if params.c_g > 0.0 else None
    token_equiv_saving = (expected_saving / params.c_g) if params.c_g > 0.0 else None

    breakeven_f: float | None = None
    if k > 0.0 and params.c_g > 0.0 and params.recovery_tokens_r > 0.0:
        breakeven_f = (t_mean - (params.c_d / (k * params.c_g))) / params.recovery_tokens_r

    return CostModelResult(
        expected_saving=float(expected_saving),
        token_equivalent_saving=None if token_equiv_saving is None else float(token_equiv_saving),
        decision_cost_in_tokens=None if decision_cost_tokens is None else float(decision_cost_tokens),
        breakeven_false_kill_rate=None if breakeven_f is None else float(breakeven_f),
        is_profitable=expected_saving > 0.0,
        k=float(k),
        t_mean=float(t_mean),
        f=float(f),
        r_mean=float(params.recovery_tokens_r),
    )


NO_KILL_THRESHOLD = 1.0 + 1e-6


def fit_optimal_kill_threshold(
    *,
    decisions: Sequence[PruneDecision | str],
    p_kill: Sequence[float] | np.ndarray,
    oracle_is_viable: Sequence[bool | int] | np.ndarray,
    subtree_tokens: Sequence[float] | np.ndarray,
    cost_params: CostModelParams,
    max_false_kill_rate: float | None = None,
    require_kill_decision: bool = True,
) -> KillThresholdFit:
    """Fit kill threshold tau_kill on the calibration split maximizing expected saving S.

    Follows Section 3.5: when require_kill_decision=True, a branch is killed iff
    decision == KILL and p_kill >= tau_kill. Uses NO_KILL_THRESHOLD (> 1.0) as the
    no-kill candidate so applying p_kill >= fit.threshold reproduces fit.n_killed
    exactly even when some samples have p_kill == 1.0. If no threshold meets
    max_false_kill_rate, falls back to the threshold with lowest false-kill rate
    and marks feasible_under_f_cap=False.
    """
    p = np.asarray(p_kill, dtype=np.float64)
    viable = np.asarray(oracle_is_viable, dtype=bool)
    tokens = np.asarray(subtree_tokens, dtype=np.float64)
    dec_arr = np.asarray([PruneDecision(d).value for d in decisions])

    n = int(p.shape[0])
    if not (n > 0 and n == viable.shape[0] == tokens.shape[0] == dec_arr.shape[0]):
        raise ValueError("All calibration arrays must be non-empty and of equal length.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p_kill values must lie in [0, 1].")
    if max_false_kill_rate is not None and not (0.0 <= max_false_kill_rate <= 1.0):
        raise ValueError(f"max_false_kill_rate must lie in [0, 1], got {max_false_kill_rate}.")

    eligible = (dec_arr == PruneDecision.KILL.value) if require_kill_decision else np.ones(n, dtype=bool)
    unique_probs = np.unique(p[eligible]) if np.any(eligible) else np.array([], dtype=np.float64)
    candidates = np.unique(np.concatenate([unique_probs, np.array([NO_KILL_THRESHOLD], dtype=np.float64)]))

    best_feasible: KillThresholdFit | None = None
    best_fallback: KillThresholdFit | None = None

    for raw_tau in candidates:
        tau = float(raw_tau)
        killed = eligible & (p >= tau)
        n_killed = int(np.sum(killed))
        k = n_killed / n
        if n_killed == 0:
            f = 0.0
            t_mean = 0.0
        else:
            f = float(np.mean(viable[killed]))
            t_mean = float(np.mean(tokens[killed]))

        cost_res = evaluate_cost_model(k=k, t_mean=t_mean, f=f, params=cost_params)
        feasible = max_false_kill_rate is None or f <= max_false_kill_rate
        fit = KillThresholdFit(
            threshold=tau,
            kill_share_k=k,
            false_kill_rate_f=f,
            mean_killed_subtree_tokens_t=t_mean,
            expected_saving=cost_res.expected_saving,
            expected_saving_positive=cost_res.is_profitable,
            feasible_under_f_cap=feasible,
            n_samples=n,
            n_killed=n_killed,
        )

        if feasible and (
            best_feasible is None
            or fit.expected_saving > best_feasible.expected_saving
            or (
                fit.expected_saving == best_feasible.expected_saving
                and fit.false_kill_rate_f < best_feasible.false_kill_rate_f
            )
        ):
            best_feasible = fit

        if best_fallback is None or (
            (fit.false_kill_rate_f, -fit.expected_saving)
            < (best_fallback.false_kill_rate_f, -best_fallback.expected_saving)
        ):
            best_fallback = fit

    if best_feasible is not None:
        return best_feasible
    assert best_fallback is not None
    return best_fallback


def summarize_shadow_ledger(
    records: Sequence[LedgerRecord],
    *,
    kill_threshold: float,
    require_kill_decision: bool = True,
    n_bins: int = DEFAULT_N_BINS,
) -> ShadowRunSummary:
    """Extract shadow-run k, f, T, and kill-probability ECE directly from LedgerRecords."""
    labeled = [r for r in records if r.oracle_label is not None]
    if not labeled:
        raise ValueError("Shadow ledger contains no records with exact oracle_label.")

    pruner_names = {r.pruner_name for r in labeled}
    pruner_name = next(iter(pruner_names)) if len(pruner_names) == 1 else ",".join(sorted(pruner_names))

    p_kill = np.asarray([r.p_kill for r in labeled], dtype=np.float64)
    is_dead = np.asarray([1 if r.oracle_label == OracleVerdict.DEAD.value else 0 for r in labeled], dtype=np.int64)
    is_viable = is_dead == 0

    if require_kill_decision:
        would_kill = np.asarray(
            [r.decision == PruneDecision.KILL.value and r.p_kill >= kill_threshold for r in labeled],
            dtype=bool,
        )
    else:
        would_kill = p_kill >= kill_threshold

    n_decisions = len(labeled)
    n_would_kill = int(np.sum(would_kill))
    kill_share_k = n_would_kill / n_decisions
    false_kill_rate_f = float(np.mean(is_viable[would_kill])) if n_would_kill > 0 else 0.0

    killed_subtrees = [
        r.subtree_tokens for r, wk in zip(labeled, would_kill, strict=True) if wk and r.subtree_tokens is not None
    ]
    mean_t = float(np.mean(killed_subtrees)) if killed_subtrees else None

    cal_report = compute_calibration_report(p_kill, is_dead, n_bins=n_bins)
    return ShadowRunSummary(
        pruner_name=pruner_name,
        n_decisions=n_decisions,
        n_would_kill=n_would_kill,
        kill_share_k=float(kill_share_k),
        false_kill_rate_f=false_kill_rate_f,
        mean_killed_subtree_tokens_t=mean_t,
        kill_calibration=cal_report,
    )


def _reduce_stat(values: np.ndarray, stat: Literal["mean", "median"]) -> float:
    """Compute scalar mean or median along a 1D array."""
    if stat == "mean":
        return float(np.mean(values))
    if stat == "median":
        return float(np.median(values))
    raise ValueError(f"Unsupported stat {stat!r}; expected 'mean' or 'median'.")


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    stat: Literal["mean", "median"] = "median",
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    alpha: float = DEFAULT_BOOTSTRAP_ALPHA,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> BootstrapCI:
    """Compute a deterministic percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 1D array, got shape {arr.shape}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples}.")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.shape[0], size=(n_resamples, arr.shape[0]))
    samples = arr[idx]
    boot_stats = np.mean(samples, axis=1) if stat == "mean" else np.median(samples, axis=1)

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    return BootstrapCI(
        estimate=_reduce_stat(arr, stat),
        ci_low=float(np.percentile(boot_stats, low_q)),
        ci_high=float(np.percentile(boot_stats, high_q)),
        alpha=alpha,
        n_resamples=n_resamples,
        seed=seed,
    )


def paired_relative_reduction_bootstrap(
    baseline_values: Sequence[float] | np.ndarray,
    treatment_values: Sequence[float] | np.ndarray,
    *,
    stat: Literal["mean", "median"] = "median",
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    alpha: float = DEFAULT_BOOTSTRAP_ALPHA,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> BootstrapCI:
    """Bootstrap CI for relative reduction (stat(base) - stat(treat)) / stat(base).

    Positive values indicate that treatment reduced the cost metric relative to baseline.
    """
    base = np.asarray(baseline_values, dtype=np.float64)
    treat = np.asarray(treatment_values, dtype=np.float64)
    if base.ndim != 1 or treat.ndim != 1 or base.shape[0] != treat.shape[0] or base.shape[0] == 0:
        raise ValueError(f"Expected non-empty matching 1D arrays, got {base.shape} and {treat.shape}.")

    base_point = _reduce_stat(base, stat)
    treat_point = _reduce_stat(treat, stat)
    if base_point <= 0.0:
        raise ValueError(f"Baseline {stat} must be strictly positive, got {base_point}.")
    point_est = (base_point - treat_point) / base_point

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, base.shape[0], size=(n_resamples, base.shape[0]))
    base_boot = np.mean(base[idx], axis=1) if stat == "mean" else np.median(base[idx], axis=1)
    treat_boot = np.mean(treat[idx], axis=1) if stat == "mean" else np.median(treat[idx], axis=1)
    if np.any(base_boot <= 0.0):
        raise ValueError("Non-positive bootstrap baseline encountered; relative reduction undefined.")
    rel_boot = (base_boot - treat_boot) / base_boot

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    return BootstrapCI(
        estimate=float(point_est),
        ci_low=float(np.percentile(rel_boot, low_q)),
        ci_high=float(np.percentile(rel_boot, high_q)),
        alpha=alpha,
        n_resamples=n_resamples,
        seed=seed,
    )


def evaluate_h1(
    *,
    direct_tokens_per_solve: Sequence[float],
    unpruned_tokens_per_solve: Sequence[float],
    pruned_tokens_per_solve: Sequence[float],
    min_median_reduction: float = H1_MIN_MEDIAN_REDUCTION,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> HypothesisVerdict:
    """Evaluate H1 against the stronger (lower-token) of Direct (A) and Unpruned Search (U)."""
    med_a = float(np.median(direct_tokens_per_solve))
    med_u = float(np.median(unpruned_tokens_per_solve))
    stronger_name = "A_direct" if med_a <= med_u else "U_unpruned"
    stronger_vals = direct_tokens_per_solve if med_a <= med_u else unpruned_tokens_per_solve

    ci = paired_relative_reduction_bootstrap(
        stronger_vals,
        pruned_tokens_per_solve,
        stat="median",
        n_resamples=n_resamples,
        seed=seed,
    )
    passed = (ci.ci_low > 0.0) and (ci.estimate >= min_median_reduction)
    return HypothesisVerdict(
        hypothesis_id="H1",
        status="PASS" if passed else "KILLED",
        summary=(
            f"Relative median token reduction vs {stronger_name}: "
            f"{ci.estimate:.4f} (95% CI [{ci.ci_low:.4f}, {ci.ci_high:.4f}]); "
            f"threshold >= {min_median_reduction:.2f} with CI > 0."
        ),
        metrics={
            "stronger_baseline": stronger_name,
            "baseline_median": min(med_a, med_u),
            "treatment_median": float(np.median(pruned_tokens_per_solve)),
            "relative_reduction": ci.estimate,
            "ci_low": ci.ci_low,
            "ci_high": ci.ci_high,
            "min_median_reduction": min_median_reduction,
        },
    )


def evaluate_h2(
    *,
    baseline_solve_rate: float,
    pruned_solve_rate: float,
    max_solve_rate_drop: float = H2_MAX_SOLVE_RATE_DROP,
) -> HypothesisVerdict:
    """Evaluate H2: solve rate at fixed token budget drops by at most 2 percentage points."""
    delta = pruned_solve_rate - baseline_solve_rate
    passed = delta >= -max_solve_rate_drop - 1e-12
    return HypothesisVerdict(
        hypothesis_id="H2",
        status="PASS" if passed else "KILLED",
        summary=(
            f"Solve-rate delta at budget: {delta:+.4f} "
            f"(baseline={baseline_solve_rate:.4f}, pruned={pruned_solve_rate:.4f}); "
            f"allowed drop <= {max_solve_rate_drop:.4f}."
        ),
        metrics={
            "baseline_solve_rate": baseline_solve_rate,
            "pruned_solve_rate": pruned_solve_rate,
            "delta": delta,
            "max_solve_rate_drop": max_solve_rate_drop,
        },
    )


def evaluate_h3(
    *,
    trained_pruner_ece: float,
    base_pruner_ece: float,
    self_judge_ece: float,
    max_ece: float = H3_MAX_ECE,
) -> HypothesisVerdict:
    """Evaluate H3: Halo-trained pruner ECE < 0.10 and strictly below base and self-judge."""
    passed = (
        trained_pruner_ece < max_ece
        and trained_pruner_ece < base_pruner_ece
        and trained_pruner_ece < self_judge_ece
    )
    return HypothesisVerdict(
        hypothesis_id="H3",
        status="PASS" if passed else "KILLED",
        summary=(
            f"Trained pruner ECE={trained_pruner_ece:.4f} vs base={base_pruner_ece:.4f}, "
            f"self_judge={self_judge_ece:.4f}; requires < {max_ece:.2f} and strictly lowest."
        ),
        metrics={
            "trained_pruner_ece": trained_pruner_ece,
            "base_pruner_ece": base_pruner_ece,
            "self_judge_ece": self_judge_ece,
            "max_ece": max_ece,
        },
    )


def evaluate_h4(
    *,
    diffusion_unpruned_tokens: Sequence[float],
    diffusion_pruned_tokens: Sequence[float],
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> HypothesisVerdict:
    """Evaluate H4: pruning still lowers emitted tokens in diffusion mode (H vs G)."""
    ci = paired_relative_reduction_bootstrap(
        diffusion_unpruned_tokens,
        diffusion_pruned_tokens,
        stat="median",
        n_resamples=n_resamples,
        seed=seed,
    )
    passed = ci.ci_low > 0.0
    return HypothesisVerdict(
        hypothesis_id="H4",
        status="PASS" if passed else "KILLED",
        summary=(
            f"Diffusion-mode pruning reduction (H vs G): "
            f"{ci.estimate:.4f} (95% CI [{ci.ci_low:.4f}, {ci.ci_high:.4f}]); requires CI > 0."
        ),
        metrics={
            "diffusion_unpruned_median": float(np.median(diffusion_unpruned_tokens)),
            "diffusion_pruned_median": float(np.median(diffusion_pruned_tokens)),
            "relative_reduction": ci.estimate,
            "ci_low": ci.ci_low,
            "ci_high": ci.ci_high,
        },
    )


@dataclass(frozen=True, slots=True)
class PriorShiftRecalibrationResult:
    """Comparison of raw vs. Bayes prior-odds shifted calibration under live label prior shift."""

    source_prior: float
    target_prior_true: float
    warmup_puzzles: int
    warmup_prior_estimated: float
    em_prior_estimated: float
    n_eval_samples: int
    raw_eval: CalibrationReport
    warmup_bayes_eval: CalibrationReport
    causal_em_eval: CalibrationReport
    oracle_prior_eval: CalibrationReport


def apply_bayes_prior_shift(
    probs: Sequence[float] | np.ndarray,
    *,
    target_prior: float,
    source_prior: float = 0.5,
) -> np.ndarray:
    """Apply exact Bayes log-odds prior shift from source_prior to target_prior.

    Preserves strict monotonic ranking of predicted probabilities while correcting
    label-prior shift between balanced training splits and unbalanced live search.
    """
    if not (0.0 < source_prior < 1.0):
        raise ValueError(f"source_prior must lie in (0, 1), got {source_prior}.")
    if not (0.0 < target_prior < 1.0):
        raise ValueError(f"target_prior must lie in (0, 1), got {target_prior}.")
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 1D probs array, got shape {arr.shape}.")
    if np.any((arr < 0.0) | (arr > 1.0)) or not np.all(np.isfinite(arr)):
        raise ValueError("Probabilities must be finite and within [0, 1].")

    p_clip = np.clip(arr, PROB_EPS, 1.0 - PROB_EPS)
    num = p_clip * (target_prior / source_prior)
    den = num + (1.0 - p_clip) * ((1.0 - target_prior) / (1.0 - source_prior))
    return np.clip(num / den, 0.0, 1.0)


def estimate_prior_saerens_em(
    probs: Sequence[float] | np.ndarray,
    *,
    source_prior: float = 0.5,
    max_iter: int = 100,
    tol: float = 1e-7,
) -> float:
    """Unsupervised Saerens et al. (2002) EM estimator for shifted target class prior."""
    if not (0.0 < source_prior < 1.0):
        raise ValueError(f"source_prior must lie in (0, 1), got {source_prior}.")
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 1D probs array, got shape {arr.shape}.")
    pi = float(source_prior)
    for _ in range(max_iter):
        post = apply_bayes_prior_shift(arr, target_prior=pi, source_prior=source_prior)
        next_pi = float(np.clip(np.mean(post), 1e-4, 1.0 - 1e-4))
        if abs(next_pi - pi) < tol:
            pi = next_pi
            break
        pi = next_pi
    return pi


def evaluate_live_prior_shift_recalibration(
    records: Sequence[LedgerRecord],
    *,
    warmup_puzzles: int = 10,
    source_prior: float = 0.5,
    min_causal_em_samples: int = 50,
    n_bins: int = DEFAULT_N_BINS,
) -> PriorShiftRecalibrationResult:
    """Evaluate causal warmup Bayes shift and zero-label online EM on live shadow ledgers."""
    labeled = [r for r in records if r.oracle_label is not None]
    if not labeled:
        raise ValueError("Shadow ledger contains no oracle-labeled records.")

    p = np.asarray([r.p_kill for r in labeled], dtype=np.float64)
    y = np.asarray([1 if r.oracle_label == OracleVerdict.DEAD.value else 0 for r in labeled], dtype=np.int64)
    puzzle_ids = [r.puzzle_id for r in labeled]
    uniq_puzzles = list(dict.fromkeys(puzzle_ids))
    if len(uniq_puzzles) <= warmup_puzzles:
        raise ValueError(
            f"Need more than warmup_puzzles={warmup_puzzles} unique puzzles, got {len(uniq_puzzles)}."
        )

    warm_set = set(uniq_puzzles[:warmup_puzzles])
    warm_mask = np.asarray([pid in warm_set for pid in puzzle_ids], dtype=bool)
    eval_mask = ~warm_mask

    pi_warm = float(np.clip(np.mean(y[warm_mask]), 1e-4, 1.0 - 1e-4))
    pi_true = float(np.clip(np.mean(y[eval_mask]), 1e-4, 1.0 - 1e-4))
    pi_em_full = estimate_prior_saerens_em(p, source_prior=source_prior)

    # Strictly causal online EM: puzzle t only sees unlabeled probabilities from puzzles < t.
    p_causal_em = np.empty_like(p)
    puz_to_indices: dict[str, list[int]] = {}
    for idx, pid in enumerate(puzzle_ids):
        puz_to_indices.setdefault(pid, []).append(idx)
    seen_probs: list[float] = []
    for pid in uniq_puzzles:
        idxs = puz_to_indices[pid]
        if len(seen_probs) < min_causal_em_samples:
            pi_hat = source_prior
        else:
            pi_hat = estimate_prior_saerens_em(np.asarray(seen_probs, dtype=np.float64), source_prior=source_prior)
        p_causal_em[idxs] = apply_bayes_prior_shift(p[idxs], target_prior=pi_hat, source_prior=source_prior)
        seen_probs.extend(p[idxs].tolist())

    p_eval = p[eval_mask]
    y_eval = y[eval_mask]
    p_warm_eval = apply_bayes_prior_shift(p_eval, target_prior=pi_warm, source_prior=source_prior)
    p_oracle_eval = apply_bayes_prior_shift(p_eval, target_prior=pi_true, source_prior=source_prior)

    return PriorShiftRecalibrationResult(
        source_prior=float(source_prior),
        target_prior_true=float(np.mean(y_eval)),
        warmup_puzzles=warmup_puzzles,
        warmup_prior_estimated=pi_warm,
        em_prior_estimated=pi_em_full,
        n_eval_samples=int(y_eval.shape[0]),
        raw_eval=compute_calibration_report(p_eval, y_eval, n_bins=n_bins),
        warmup_bayes_eval=compute_calibration_report(p_warm_eval, y_eval, n_bins=n_bins),
        causal_em_eval=compute_calibration_report(p_causal_em[eval_mask], y_eval, n_bins=n_bins),
        oracle_prior_eval=compute_calibration_report(p_oracle_eval, y_eval, n_bins=n_bins),
    )


def evaluate_h5(
    *,
    prune_only_catastrophic_rate: float,
    prune_route_catastrophic_rate: float,
) -> HypothesisVerdict:
    """Evaluate H5: routing on calibrated probabilities strictly lowers catastrophic failures."""
    delta = prune_route_catastrophic_rate - prune_only_catastrophic_rate
    passed = prune_route_catastrophic_rate < prune_only_catastrophic_rate
    return HypothesisVerdict(
        hypothesis_id="H5",
        status="PASS" if passed else "KILLED",
        summary=(
            f"Catastrophic failure rate: prune+route={prune_route_catastrophic_rate:.4f} "
            f"vs prune-only={prune_only_catastrophic_rate:.4f} (delta={delta:+.4f})."
        ),
        metrics={
            "prune_only_catastrophic_rate": prune_only_catastrophic_rate,
            "prune_route_catastrophic_rate": prune_route_catastrophic_rate,
            "delta": delta,
        },
    )
