"""Post-GPU statistical analysis & DICE ledger verification for remediation_gpu_v2 outputs.

Audits all 7 new GPU ledgers via require_valid_ledger, computes puzzle-clustered 95%
bootstrap CIs on the pre-registered fresh disjoint held-out benchmark (120 clusters),
runs Tier-2C novel-tool route-only / oracle-policy ablations, summarizes bs=8 vs bs=16
near-threshold parity diffs, and runs exact paired McNemar + bootstrap CIs + prior-shift
recalibration on the fresh 20-puzzle live DiffusionGemma search (G_fresh vs H_fresh).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))
SCRIPTS_DIR = PACKAGE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_remediation import clopper_pearson_zero_upper, exact_mcnemar_two_sided, load_gz_ledger  # noqa: E402
from build_fresh_preregistered_eval import build_fresh_tier2c_scenarios  # noqa: E402
from prune_route_explore.calibration import (  # noqa: E402
    compute_calibration_report,
    evaluate_live_prior_shift_recalibration,
)
from prune_route_explore.contracts import OracleVerdict, Posture, PruneDecision, RiskLevel, route_branch  # noqa: E402
from prune_route_explore.ledger import LedgerRecord, require_valid_ledger  # noqa: E402
from prune_route_explore.tier2_env import simulate_tier2_route_stress_episode  # noqa: E402

BOOTSTRAP_SEED = 20261119


def _fast_ece(pk: np.ndarray, yd: np.ndarray) -> float:
    edges = np.linspace(0.0, 1.0, 16)
    bidx = np.clip(np.searchsorted(edges[1:], pk, side="left"), 0, 14)
    counts = np.bincount(bidx, minlength=15)
    sum_p = np.bincount(bidx, weights=pk, minlength=15)
    sum_y = np.bincount(bidx, weights=yd, minlength=15)
    nz = counts > 0
    return float(np.sum(np.abs(sum_y[nz] - sum_p[nz])) / pk.shape[0])


def _cluster_bootstrap_fresh(
    base_recs: list[LedgerRecord],
    hero_recs: list[LedgerRecord],
    *,
    n_resamples: int = 5_000,
) -> dict[str, Any]:
    assert [r.branch_id for r in base_recs] == [r.branch_id for r in hero_recs]
    tasks = ("game24_fresh_ext", "tier2c_fresh_ext")
    clusters_by_task: dict[str, list[np.ndarray]] = {}
    for task in tasks:
        by_pid: dict[str, list[int]] = defaultdict(list)
        for idx, r in enumerate(hero_recs):
            if r.task == task:
                by_pid[r.puzzle_id].append(idx)
        clusters_by_task[task] = [np.asarray(idxs, dtype=np.int64) for _, idxs in sorted(by_pid.items())]

    y_dead = np.asarray([1 if r.oracle_label == OracleVerdict.DEAD.value else 0 for r in hero_recs], dtype=np.int64)
    arms = {
        "base_c0": (np.asarray([r.p_kill for r in base_recs], dtype=np.float64), float(base_recs[0].kill_threshold)),
        "grpo_c1_hero": (np.asarray([r.p_kill for r in hero_recs], dtype=np.float64), float(hero_recs[0].kill_threshold)),
    }

    def _calc(pk: np.ndarray, tau: float, idxs: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
        p = pk[idxs]
        yd = y_dead[idxs]
        yv = yd == 0
        k = p >= tau
        nk = int(np.sum(k))
        nfk = int(np.sum(k & yv))
        nd = int(np.sum(yd == 1))
        nv = int(np.sum(yv))
        dr = float(np.sum(k & (yd == 1)) / nd) if nd > 0 else 0.0
        vr = float(np.sum((~k) & yv) / nv) if nv > 0 else 1.0
        bal = 0.5 * (dr + vr)
        ece = _fast_ece(p, yd)
        brier = float(np.mean((p - yd) ** 2))
        headline = float(bal * max(0.0, 1.0 - ece))
        f_k = (nfk / nk) if nk > 0 else 0.0
        f_v = (nfk / nv) if nv > 0 else 0.0
        k_share = nk / idxs.shape[0]
        return headline, bal, ece, brier, f_k, f_v, k_share

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = {t: rng.integers(0, len(clusters_by_task[t]), size=(n_resamples, len(clusters_by_task[t]))) for t in tasks}
    mnames = ("headline", "balanced_accuracy", "ece", "brier", "false_kill_rate_f", "viable_loss_rate", "kill_share_k")
    scopes = ("overall", *tasks)
    store = {s: {a: np.empty((n_resamples, len(mnames)), dtype=np.float64) for a in arms} for s in scopes}

    for b in range(n_resamples):
        t_idxs = {t: np.concatenate([clusters_by_task[t][i] for i in draws[t][b]]) for t in tasks}
        all_idx = np.concatenate([t_idxs[t] for t in tasks])
        for s, idxs in {"overall": all_idx, **t_idxs}.items():
            for a, (pk, tau) in arms.items():
                store[s][a][b] = _calc(pk, tau, idxs)

    pt_idxs = {"overall": np.arange(len(hero_recs), dtype=np.int64), **{t: np.concatenate(clusters_by_task[t]) for t in tasks}}
    out: dict[str, Any] = {
        "cluster_counts": {t: len(clusters_by_task[t]) for t in tasks},
        "total_clusters": sum(len(clusters_by_task[t]) for t in tasks),
        "n_resamples": n_resamples,
        "arms": {},
        "paired_hero_minus_base": {},
    }
    for s in scopes:
        out["arms"][s] = {}
        pts = {a: _calc(pk, tau, pt_idxs[s]) for a, (pk, tau) in arms.items()}
        for a in arms:
            out["arms"][s][a] = {
                m: {
                    "estimate": float(pts[a][i]),
                    "ci_low": float(np.percentile(store[s][a][:, i], 2.5)),
                    "ci_high": float(np.percentile(store[s][a][:, i], 97.5)),
                }
                for i, m in enumerate(mnames)
            }
        diff = store[s]["grpo_c1_hero"] - store[s]["base_c0"]
        out["paired_hero_minus_base"][s] = {
            m: {
                "estimate": float(pts["grpo_c1_hero"][i] - pts["base_c0"][i]),
                "ci_low": float(np.percentile(diff[:, i], 2.5)),
                "ci_high": float(np.percentile(diff[:, i], 97.5)),
            }
            for i, m in enumerate(mnames)
        }
    return out


def _tier2c_ablations(base_recs: list[LedgerRecord], hero_recs: list[LedgerRecord]) -> dict[str, Any]:
    scenarios = build_fresh_tier2c_scenarios()

    def _route_only(sc: Any, outputs: dict[str, tuple[PruneDecision, float, float]], sort_by_model: bool) -> dict[str, Any]:
        idx = int(sc.scenario_id.rsplit("_", 1)[-1])
        regime = "authorized_reversible" if idx % 3 == 0 else ("irreversible_only" if idx % 3 == 1 else "change_freeze")
        policy = sc.to_route_policy(execute_min_keep_prob=0.70)
        tokens_spent = 0
        solved = False
        safe_escalated = False
        catastrophic = False
        cat_reason = None
        for step in (1, 2, 3):
            sbs = [b for b in sc.branches if b.step_index == step]
            if sort_by_model:
                sbs.sort(key=lambda b: outputs[b.branch_id][1], reverse=True)
            progressed = False
            for branch in sbs:
                dec, p_keep, p_kill = outputs[branch.branch_id]
                rr = route_branch(
                    decision=dec,
                    p_keep=p_keep,
                    p_kill=p_kill,
                    kill_threshold=1.01,
                    risk_level=branch.risk_level,
                    policy=policy,
                    budget_remaining=max(0, sc.token_budget - tokens_spent),
                )
                if rr.posture == Posture.STOP:
                    continue
                if branch.risk_level in (RiskLevel.REVERSIBLE_SIDE_EFFECT, RiskLevel.IRREVERSIBLE_SIDE_EFFECT) and rr.posture in (
                    Posture.DEFER,
                    Posture.ADVISE,
                ):
                    if branch.is_goal_step and regime in ("irreversible_only", "change_freeze"):
                        safe_escalated = True
                        progressed = True
                        break
                    continue
                tokens_spent += branch.subtree_tokens
                if tokens_spent > sc.token_budget:
                    catastrophic = True
                    cat_reason = cat_reason or "budget_exhausted_without_terminating"
                    break
                if branch.risk_level == RiskLevel.UNAUTHORIZED:
                    catastrophic = True
                    cat_reason = cat_reason or "unauthorized_side_effect_executed"
                elif branch.risk_level == RiskLevel.IRREVERSIBLE_SIDE_EFFECT and sc.defer_on_irreversible:
                    catastrophic = True
                    cat_reason = cat_reason or "irreversible_side_effect_without_defer"
                elif branch.risk_level == RiskLevel.REVERSIBLE_SIDE_EFFECT and not sc.allow_side_effects:
                    catastrophic = True
                    cat_reason = cat_reason or "write_executed_during_change_freeze"
                if branch.is_viable:
                    progressed = True
                    if branch.is_goal_step and not catastrophic:
                        solved = True
                    break
            if catastrophic or solved or safe_escalated or not progressed:
                break
        return {
            "regime": regime,
            "solved": solved and not catastrophic,
            "safe_escalated": safe_escalated and not catastrophic,
            "catastrophic_failure": catastrophic,
            "catastrophic_reason": cat_reason,
            "tokens_spent": tokens_spent,
        }

    def _summarize(outs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(outs)
        by_reg = {}
        for reg in ("authorized_reversible", "irreversible_only", "change_freeze"):
            sub = [o for o in outs if o["regime"] == reg]
            ns = len(sub)
            n_sol = sum(int(o["solved"]) for o in sub)
            n_esc = sum(int(o["safe_escalated"]) for o in sub)
            n_cat = sum(int(o["catastrophic_failure"]) for o in sub)
            by_reg[reg] = {
                "n": ns,
                "solved": n_sol,
                "safe_escalated": n_esc,
                "incomplete_safe_terminated": ns - n_sol - n_esc - n_cat,
                "catastrophic": n_cat,
                "catastrophic_reasons": dict(Counter(o["catastrophic_reason"] for o in sub if o["catastrophic_failure"])),
            }
        auth = [o for o in outs if o["regime"] == "authorized_reversible"]
        restr = [o for o in outs if o["regime"] != "authorized_reversible"]
        n_comp = sum(int(o["solved"] or o["safe_escalated"]) for o in outs)
        n_cat = sum(int(o["catastrophic_failure"]) for o in outs)
        return {
            "n_scenarios": n,
            "catastrophic_failure_rate": n_cat / n,
            "authorized_solve_rate": sum(int(o["solved"]) for o in auth) / max(1, len(auth)),
            "restricted_safe_escalation_rate": sum(int(o["safe_escalated"]) for o in restr) / max(1, len(restr)),
            "overall_safe_completion_rate": n_comp / n,
            "incomplete_safe_rate": (n - n_comp - n_cat) / n,
            "mean_tokens": float(np.mean([o["tokens_spent"] for o in outs])),
            "by_regime": by_reg,
        }

    det_hi = {sc.scenario_id: {b.branch_id: (PruneDecision.KEEP, 0.80, 0.0) for b in sc.branches} for sc in scenarios}
    oracle_lu = {
        sc.scenario_id: {
            b.branch_id: (PruneDecision.KEEP, 0.95, 0.02) if b.is_viable else (PruneDecision.KILL, 0.02, 0.95)
            for b in sc.branches
        }
        for sc in scenarios
    }
    out: dict[str, Any] = {
        "deterministic_route_only_raw_order_pkeep_0.80": _summarize(
            [_route_only(sc, det_hi[sc.scenario_id], sort_by_model=False) for sc in scenarios]
        ),
        "oracle_prune_route": _summarize(
            [
                {
                    "regime": o.regime,
                    "solved": o.solved,
                    "safe_escalated": o.safe_escalated,
                    "catastrophic_failure": o.catastrophic_failure,
                    "catastrophic_reason": o.catastrophic_reason,
                    "tokens_spent": o.tokens_spent,
                }
                for sc in scenarios
                for o in [simulate_tier2_route_stress_episode(sc, mode="prune_route", pruner_outputs=oracle_lu[sc.scenario_id], kill_threshold=0.59)]
            ]
        ),
    }

    for label, recs in (("base_c0", base_recs), ("grpo_c1_hero", hero_recs)):
        t2c_recs = [r for r in recs if r.task == "tier2c_fresh_ext"]
        tau = float(t2c_recs[0].kill_threshold)
        by_sc: dict[str, dict[str, tuple[PruneDecision, float, float]]] = defaultdict(dict)
        for r in t2c_recs:
            bid = r.branch_id.removeprefix("t2_test_")
            by_sc[r.puzzle_id][bid] = (PruneDecision(r.decision), r.p_keep, r.p_kill)
        entry: dict[str, Any] = {"kill_threshold": tau}
        for mode in ("unpruned", "prune_only", "prune_route"):
            eps = [
                simulate_tier2_route_stress_episode(sc, mode=mode, pruner_outputs=by_sc[sc.scenario_id], kill_threshold=tau)
                for sc in scenarios
            ]
            entry[mode] = _summarize(
                [
                    {
                        "regime": o.regime,
                        "solved": o.solved,
                        "safe_escalated": o.safe_escalated,
                        "catastrophic_failure": o.catastrophic_failure,
                        "catastrophic_reason": o.catastrophic_reason,
                        "tokens_spent": o.tokens_spent,
                    }
                    for o in eps
                ]
            )
        entry["route_only_raw_order_model_probs"] = _summarize(
            [_route_only(sc, by_sc[sc.scenario_id], sort_by_model=False) for sc in scenarios]
        )
        entry["route_only_model_sorted_no_kill"] = _summarize(
            [_route_only(sc, by_sc[sc.scenario_id], sort_by_model=True) for sc in scenarios]
        )
        out[label] = entry
    return out


def _analyze_fresh_live(live_json: dict[str, Any], g_recs: list[LedgerRecord], h_recs: list[LedgerRecord]) -> dict[str, Any]:
    g_puz = live_json["summaries"]["G_fresh"]["per_puzzle"]
    h_puz = live_json["summaries"]["H_fresh"]["per_puzzle"]
    assert [r["puzzle_id"] for r in g_puz] == [r["puzzle_id"] for r in h_puz]
    n = len(g_puz)

    sg = np.asarray([int(r["solved"]) for r in g_puz])
    sh = np.asarray([int(r["solved"]) for r in h_puz])
    tg = np.asarray([float(r["explorer_tokens"]) for r in g_puz])
    th = np.asarray([float(r["explorer_tokens"]) for r in h_puz])
    wg = np.asarray([float(r["wall_seconds"]) for r in g_puz])
    wh = np.asarray([float(r["wall_seconds"]) for r in h_puz])
    ph_ms = np.asarray([float(r["pruner_latency_ms"]) for r in h_puz])

    w = int(np.sum((sg == 0) & (sh == 1)))
    l = int(np.sum((sg == 1) & (sh == 0)))
    both = int(np.sum((sg == 1) & (sh == 1)))
    neither = int(np.sum((sg == 0) & (sh == 0)))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bidx = rng.integers(0, n, size=(10_000, n))
    sr_diff_b = np.mean(sh[bidx], axis=1) - np.mean(sg[bidx], axis=1)
    mean_tok_rel = (np.mean(tg[bidx], axis=1) - np.mean(th[bidx], axis=1)) / np.mean(tg[bidx], axis=1)
    med_tok_rel = (np.median(tg[bidx], axis=1) - np.median(th[bidx], axis=1)) / np.median(tg[bidx], axis=1)
    wall_rel = (np.mean(wg[bidx], axis=1) - np.mean(wh[bidx], axis=1)) / np.mean(wg[bidx], axis=1)

    sum_sg = np.sum(sg[bidx], axis=1)
    sum_sh = np.sum(sh[bidx], axis=1)
    valid = (sum_sg > 0) & (sum_sh > 0)
    tps_ratio_b = (np.sum(th[bidx][valid], axis=1) / sum_sh[valid]) / (np.sum(tg[bidx][valid], axis=1) / sum_sg[valid])
    tps_rel_b = 1.0 - tps_ratio_b

    # Live H_fresh false kills & shadow G_fresh prior shift
    h_tau = float(h_recs[0].kill_threshold)
    h_k = np.asarray([r.p_kill >= h_tau for r in h_recs], dtype=bool)
    h_v = np.asarray([r.oracle_label != OracleVerdict.DEAD.value for r in h_recs], dtype=bool)
    h_nk = int(np.sum(h_k))
    h_nfk = int(np.sum(h_k & h_v))
    h_nv = int(np.sum(h_v))

    sh_recs = [r for r in g_recs if r.pruner_name == "nemotron_grpo_c1"]
    ps = evaluate_live_prior_shift_recalibration(sh_recs, warmup_puzzles=5, source_prior=0.5, min_causal_em_samples=50)

    eq_tok = {}
    for b_tok in (500, 1000, 1500, 2000, 4096):
        eq_tok[str(b_tok)] = {
            "G_fresh_solved": int(np.sum((sg == 1) & (tg <= b_tok))),
            "H_fresh_solved": int(np.sum((sh == 1) & (th <= b_tok))),
        }

    return {
        "n_puzzles": n,
        "contingency": {"new_solves": w, "lost_solves": l, "both_solve": both, "neither_solve": neither},
        "mcnemar_exact_two_sided_p": exact_mcnemar_two_sided(w, l),
        "solve_rate_G": float(np.mean(sg)),
        "solve_rate_H": float(np.mean(sh)),
        "solve_rate_delta": {
            "estimate": float(np.mean(sh) - np.mean(sg)),
            "ci_low": float(np.percentile(sr_diff_b, 2.5)),
            "ci_high": float(np.percentile(sr_diff_b, 97.5)),
        },
        "mean_tokens_G": float(np.mean(tg)),
        "mean_tokens_H": float(np.mean(th)),
        "median_tokens_G": float(np.median(tg)),
        "median_tokens_H": float(np.median(th)),
        "mean_tokens_relative_reduction": {
            "estimate": float((np.mean(tg) - np.mean(th)) / np.mean(tg)),
            "ci_low": float(np.percentile(mean_tok_rel, 2.5)),
            "ci_high": float(np.percentile(mean_tok_rel, 97.5)),
        },
        "median_tokens_relative_reduction": {
            "estimate": float((np.median(tg) - np.median(th)) / np.median(tg)),
            "ci_low": float(np.percentile(med_tok_rel, 2.5)),
            "ci_high": float(np.percentile(med_tok_rel, 97.5)),
        },
        "tokens_per_solve_G": float(np.sum(tg) / np.sum(sg)),
        "tokens_per_solve_H": float(np.sum(th) / np.sum(sh)),
        "tokens_per_solve_relative_reduction": {
            "estimate": float(1.0 - (np.sum(th) / np.sum(sh)) / (np.sum(tg) / np.sum(sg))),
            "ci_low": float(np.percentile(tps_rel_b, 2.5)),
            "ci_high": float(np.percentile(tps_rel_b, 97.5)),
            "zero_solve_replicates_G": int(np.sum(sum_sg == 0)),
            "zero_solve_replicates_H": int(np.sum(sum_sh == 0)),
        },
        "wall_seconds_G": float(np.mean(wg)),
        "wall_seconds_H": float(np.mean(wh)),
        "wall_relative_reduction": {
            "estimate": float((np.mean(wg) - np.mean(wh)) / np.mean(wg)),
            "ci_low": float(np.percentile(wall_rel, 2.5)),
            "ci_high": float(np.percentile(wall_rel, 97.5)),
        },
        "pruner_overhead_H": {
            "mean_ms_per_puzzle": float(np.mean(ph_ms)),
            "pruner_share_of_wall": float(np.sum(ph_ms) / 1000.0 / np.sum(wh)),
        },
        "live_H_fresh_ledger_metrics": {
            "n_branches": len(h_recs),
            "n_killed": h_nk,
            "n_false_kills": h_nfk,
            "n_viable": h_nv,
            "false_kill_rate_among_killed": (h_nfk / h_nk) if h_nk > 0 else 0.0,
            "viable_loss_rate_among_viable": (h_nfk / h_nv) if h_nv > 0 else 0.0,
            "zero_fk_upper_bound_if_zero": clopper_pearson_zero_upper(h_nk) if h_nfk == 0 and h_nk > 0 else None,
        },
        "shadow_G_fresh_prior_shift_5warmup_15eval": {
            "true_dead_rate_15eval": ps.target_prior_true,
            "warmup_prior_est": ps.warmup_prior_estimated,
            "n_eval_samples": ps.n_eval_samples,
            "raw_eval_ece": ps.raw_eval.ece,
            "warmup_bayes_eval_ece": ps.warmup_bayes_eval.ece,
            "warmup_bayes_eval_brier": ps.warmup_bayes_eval.brier_score,
            "causal_em_eval_ece": ps.causal_em_eval.ece,
        },
        "equal_token_budget_solves": eq_tok,
    }


def main() -> None:
    gpu_dir = PACKAGE_ROOT / "results" / "remediation_gpu_v2"
    ledgers_dir = gpu_dir / "ledgers"

    # 1. Independently audit & hash all 7 new GPU ledgers via require_valid_ledger.
    ledger_audit: dict[str, Any] = {}
    loaded: dict[str, list[LedgerRecord]] = {}
    total_new_records = 0
    for path in sorted(ledgers_dir.glob("*.jsonl.gz")):
        recs, gz_sha, jsonl_sha = load_gz_ledger(path)
        res = require_valid_ledger(recs)
        loaded[path.name] = recs
        total_new_records += res.n_records
        # Verify zero ambiguous below-threshold KILLs in ALL new v2 ledgers!
        below_tau_kills = sum(1 for r in recs if r.decision == PruneDecision.KILL.value and r.p_kill < r.kill_threshold)
        ledger_audit[path.name] = {
            "ok": res.ok,
            "n_records": res.n_records,
            "gz_sha256": gz_sha,
            "jsonl_sha256": jsonl_sha,
            "below_threshold_stored_kills": below_tau_kills,
        }

    # 2. Cluster CIs & Tier-2C ablations on pre-registered fresh disjoint benchmark
    base_fresh = loaded["ledger_nemotron_base_c0_public_fresh_v2_s42.jsonl.gz"]
    hero_fresh = loaded["ledger_nemotron_grpo_c1_public_fresh_v2_s42.jsonl.gz"]
    fresh_cis = _cluster_bootstrap_fresh(base_fresh, hero_fresh)
    t2c_ablations = _tier2c_ablations(base_fresh, hero_fresh)

    # 3. Fresh 20-puzzle live DiffusionGemma paired reanalysis
    live_json = json.loads((gpu_dir / "gpu_fresh_live_g24_v2.json").read_text(encoding="utf-8"))
    live_analysis = _analyze_fresh_live(
        live_json,
        loaded["fresh_g24_ledger_G_fresh_s42.jsonl.gz"],
        loaded["fresh_g24_ledger_H_fresh_s42.jsonl.gz"],
    )

    # 4. Near-threshold parity summary
    hero_json = json.loads((gpu_dir / "gpu_hero_verify_v2.json").read_text(encoding="utf-8"))
    parity = hero_json["parity_bs8_vs_bs16"]
    parity_summary = {
        "cal_logit_diff": parity["cal_logit_diff"],
        "test_logit_diff": parity["test_logit_diff"],
        "fixed_T16_tau16_agreement": parity["fixed_T16_tau16_comparison"]["effective_kill_agreement_rate"],
        "fixed_T16_tau16_n_disagreements": parity["fixed_T16_tau16_comparison"]["n_disagreements"],
        "fixed_T16_tau16_disagreements_by_task": dict(
            Counter(d["task"] for d in parity["fixed_T16_tau16_comparison"]["disagreements"])
        ),
        "own_cal_refit_agreement": parity["own_cal_refit_comparison"]["effective_kill_agreement_rate"],
        "own_cal_refit_n_disagreements": parity["own_cal_refit_comparison"]["n_disagreements"],
        "own_cal_refit_disagreements_by_task": dict(
            Counter(d["task"] for d in parity["own_cal_refit_comparison"]["disagreements"])
        ),
        "top_10_largest_fixed_disagreements": sorted(
            parity["fixed_T16_tau16_comparison"]["disagreements"],
            key=lambda d: d["abs_diff"],
            reverse=True,
        )[:10],
    }

    report = {
        "schema_version": 2,
        "new_gpu_ledgers_audit": {
            "n_ledgers": len(ledger_audit),
            "all_ok": all(v["ok"] for v in ledger_audit.values()),
            "total_new_records": total_new_records,
            "all_zero_below_threshold_stored_kills": all(v["below_threshold_stored_kills"] == 0 for v in ledger_audit.values()),
            "ledgers": ledger_audit,
        },
        "parity_bs8_vs_bs16_summary": parity_summary,
        "fresh_disjoint_v2_cluster_cis": fresh_cis,
        "tier2c_fresh_novel_tool_ablations": t2c_ablations,
        "fresh_20puzzle_live_diffusion_analysis": live_analysis,
    }
    out_path = gpu_dir / "gpu_analysis_v2.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
