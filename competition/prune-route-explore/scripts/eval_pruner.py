"""Standalone single-command evaluator for base vs Halo-trained System-1 Nemotron pruners.

Runs 1-forward-pass, zero-prose single-token logit extraction ('A'=KEEP, 'B'=KILL, 'C'=UNSURE),
fits temperature scaling and kill threshold tau_kill strictly on the cal split (or applies
explicit frozen calibration parameters on an external held-out test set), scores held-out
exact-oracle Tier-1 + Tier-2 branches with DICE-hardened JSONL ledgers, compares 3-way
calibration targets, and evaluates Tier-2 H5 authority routing (unpruned vs prune_only vs prune_route).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from prune_route_explore.calibration import (  # noqa: E402
    CostModelParams,
    compare_three_way_calibration,
    compute_calibration_report,
    evaluate_cost_model,
    evaluate_h5,
    fit_optimal_kill_threshold,
    fit_temperature_multiclass,
    softmax_with_temperature,
)
from prune_route_explore.contracts import (  # noqa: E402
    EFFECTIVE_DECISION_SCHEMA_VERSION,
    OracleVerdict,
    Posture,
    PruneDecision,
    resolve_effective_decision,
)
from prune_route_explore.dataset_builder import build_all_datasets  # noqa: E402
from prune_route_explore.ledger import (  # noqa: E402
    AppendOnlyLedger,
    build_ledger_record,
    require_valid_ledger,
)
from prune_route_explore.tier2_env import build_tier2_scenarios, simulate_tier2_episode  # noqa: E402

DECISION_TOKENS: tuple[str, str, str] = ("A", "B", "C")
INDEX_TO_DECISION: tuple[PruneDecision, PruneDecision, PruneDecision] = (
    PruneDecision.KEEP,
    PruneDecision.KILL,
    PruneDecision.UNSURE,
)
DEFAULT_DATA_SEED = 20261119


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL rows into memory."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _resolve_single_token_ids(tokenizer: Any) -> tuple[int, int, int]:
    """Resolve and strictly assert single-token vocabulary IDs for A (KEEP), B (KILL), C (UNSURE)."""
    ids: list[int] = []
    for tok in DECISION_TOKENS:
        encoded = tokenizer.encode(tok, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"Decision token {tok!r} tokenized to {encoded!r}; expected exactly 1 token.")
        ids.append(int(encoded[0]))
    return (ids[0], ids[1], ids[2])


def _render_pruner_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    """Render prompt ending right after '<think></think>' for zero-prose 1-token decision logits."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if "<think>" in rendered and not rendered.endswith("</think>"):
            rendered = rendered.rstrip() + "</think>"
    return str(rendered)


def score_rows_with_hf_model(
    model_path: str,
    rows: list[dict[str, Any]],
    *,
    batch_size: int = 8,
    max_length: int = 1024,
    revision: str | None = None,
    trust_remote_code: bool = False,
    run_seed: int = 42,
    deterministic: bool = False,
    measure_batch1_n: int = 0,
    batch1_warmup: int = 5,
) -> tuple[np.ndarray, list[int], list[float], dict[str, Any]]:
    """Run batched 1-forward-pass logit extraction for A/B/C with zero prose generation."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    tok_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": trust_remote_code,
    }
    if revision is not None:
        tok_kwargs["revision"] = revision
        model_kwargs["revision"] = revision

    tokenizer = AutoTokenizer.from_pretrained(model_path, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<unk>" if "<unk>" in tokenizer.get_vocab() else tokenizer.eos_token
    tokenizer.padding_side = "left"

    abc_ids = _resolve_single_token_ids(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    model.eval()

    resolved_revision = getattr(model.config, "_commit_hash", None) or revision
    device = next(model.parameters()).device
    abc_tensor = torch.tensor(abc_ids, dtype=torch.long, device=device)

    all_logits: list[np.ndarray] = []
    input_lengths: list[int] = []
    latencies_ms: list[float] = []

    prompts = [_render_pruner_prompt(tokenizer, r["system_prompt"], r["user_prompt"]) for r in rows]

    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)
            t0 = time.perf_counter()
            outputs = model(**enc, use_cache=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Left padding puts the final real prompt token at index -1 for every row in the batch.
            last_logits = outputs.logits[:, -1, :]
            selected = last_logits.index_select(dim=-1, index=abc_tensor).float().cpu().numpy()
            all_logits.append(selected)

            real_lens = enc["attention_mask"].sum(dim=-1).tolist()
            per_item_ms = elapsed_ms / len(batch_prompts)
            input_lengths.extend(int(x) for x in real_lens)
            latencies_ms.extend([per_item_ms] * len(batch_prompts))

        batch1_latency: dict[str, Any] | None = None
        if measure_batch1_n > 0 and prompts:
            sample_prompts = prompts[-min(len(prompts), measure_batch1_n + batch1_warmup) :]
            for wp in sample_prompts[: min(batch1_warmup, len(sample_prompts))]:
                enc1 = tokenizer([wp], return_tensors="pt", truncation=True, max_length=max_length).to(device)
                _ = model(**enc1, use_cache=False)
                if device.type == "cuda":
                    torch.cuda.synchronize()
            b1_times: list[float] = []
            b1_lens: list[int] = []
            measure_slice = sample_prompts[min(batch1_warmup, len(sample_prompts)) :]
            if not measure_slice:
                measure_slice = sample_prompts[:measure_batch1_n]
            for mp in measure_slice[:measure_batch1_n]:
                enc1 = tokenizer([mp], return_tensors="pt", truncation=True, max_length=max_length).to(device)
                t0 = time.perf_counter()
                _ = model(**enc1, use_cache=False)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                b1_times.append((time.perf_counter() - t0) * 1000.0)
                b1_lens.append(int(enc1["attention_mask"].sum().item()))
            arr_b1 = np.asarray(b1_times, dtype=np.float64)
            batch1_latency = {
                "n_warmup": min(batch1_warmup, len(sample_prompts)),
                "n_measured": len(b1_times),
                "mean_input_tokens": float(np.mean(b1_lens)),
                "mean_ms": float(np.mean(arr_b1)),
                "median_ms": float(np.median(arr_b1)),
                "p95_ms": float(np.percentile(arr_b1, 95)),
                "p99_ms": float(np.percentile(arr_b1, 99)),
                "min_ms": float(np.min(arr_b1)),
                "max_ms": float(np.max(arr_b1)),
            }

    runtime_meta: dict[str, Any] = {
        "resolved_revision": resolved_revision,
        "torch_version": str(torch.__version__) if hasattr(torch, "__version__") else None,
        "cuda_version": str(torch.version.cuda) if getattr(torch.version, "cuda", None) is not None else None,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "dtype": "bfloat16",
        "batch_size": batch_size,
        "max_length": max_length,
        "run_seed": run_seed,
        "deterministic_algorithms_enabled": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic) if hasattr(torch.backends, "cudnn") else None,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark) if hasattr(torch.backends, "cudnn") else None,
        "abc_token_ids": list(abc_ids),
        "batch1_latency_ms": batch1_latency,
    }

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return np.vstack(all_logits), input_lengths, latencies_ms, runtime_meta


def evaluate_predictions(
    *,
    pruner_name: str,
    cal_rows: list[dict[str, Any]],
    cal_logits: np.ndarray,
    test_rows: list[dict[str, Any]],
    test_logits: np.ndarray,
    test_input_tokens: list[int],
    test_latencies_ms: list[float],
    cost_params: CostModelParams,
    ledger_path: Path | None = None,
    derived_audit_path: Path | None = None,
    seed: int = 42,
    data_seed: int = DEFAULT_DATA_SEED,
    batch_size: int = 16,
    max_false_kill_rate: float = 0.10,
    frozen_temperature: float | None = None,
    frozen_kill_threshold: float | None = None,
) -> dict[str, Any]:
    """Fit calibration on cal split ONLY (or apply frozen T/tau), score held-out test, write DICE ledger, and test H5."""
    use_frozen_cal = frozen_temperature is not None and frozen_kill_threshold is not None
    if (frozen_temperature is None) != (frozen_kill_threshold is None):
        raise ValueError("frozen_temperature and frozen_kill_threshold must either both be set or both be None.")

    test_is_dead = np.array([0 if r["is_viable"] else 1 for r in test_rows], dtype=np.int64)
    test_is_viable = test_is_dead == 0

    three_way_cal: dict[str, Any] | None = None
    if use_frozen_cal:
        assert frozen_temperature is not None and frozen_kill_threshold is not None
        fitted_temp = float(frozen_temperature)
        frozen_tau = float(frozen_kill_threshold)
        cal_block: dict[str, Any] = {
            "mode": "external_frozen_calibration",
            "temperature": fitted_temp,
            "frozen_kill_threshold": frozen_tau,
        }
    else:
        # Binary ground truth for 2-class logit calibration: 0 = A (KEEP/viable), 1 = B (KILL/dead).
        cal_binary_labels = np.array([0 if r["is_viable"] else 1 for r in cal_rows], dtype=np.int64)
        cal_2class_logits = cal_logits[:, :2]
        temp_fit = fit_temperature_multiclass(cal_2class_logits, cal_binary_labels)
        fitted_temp = temp_fit.temperature

        cal_probs_raw = softmax_with_temperature(cal_logits, 1.0)
        cal_probs_cal = softmax_with_temperature(cal_logits, fitted_temp)
        cal_decisions = [INDEX_TO_DECISION[int(np.argmax(row))] for row in cal_probs_cal]

        tau_fit = fit_optimal_kill_threshold(
            decisions=cal_decisions,
            p_kill=cal_probs_cal[:, 1],
            oracle_is_viable=[bool(r["is_viable"]) for r in cal_rows],
            subtree_tokens=[float(r["subtree_tokens_est"]) for r in cal_rows],
            cost_params=cost_params,
            max_false_kill_rate=max_false_kill_rate,
            require_kill_decision=False,
        )
        frozen_tau = tau_fit.threshold
        cal_block = {
            "mode": "fit_on_cal_split",
            "temperature": fitted_temp,
            "cal_nll_before": temp_fit.nll_before,
            "cal_nll_after": temp_fit.nll_after,
            "cal_ece_before": temp_fit.ece_before,
            "cal_ece_after": temp_fit.ece_after,
            "cal_raw_kill_ece": compute_calibration_report(cal_probs_raw[:, 1], cal_binary_labels).ece,
            "frozen_kill_threshold": frozen_tau,
            "cal_expected_saving_positive": tau_fit.expected_saving_positive,
            "cal_feasible_under_f_cap": tau_fit.feasible_under_f_cap,
            "false_kill_denominator_note": (
                "Both cost objective S = k(T - fR)c_g - c_d and max_false_kill_rate cap use conditional "
                "f = false_kills / n_killed (FDR among killed branches); viable_loss_rate = false_kills / n_viable."
            ),
        }
        three_way_cal = compare_three_way_calibration(
            cal_logits=cal_logits,
            cal_is_dead=cal_binary_labels,
            cal_subtree_tokens=[float(r["subtree_tokens_est"]) for r in cal_rows],
            test_logits=test_logits,
            test_is_dead=test_is_dead,
            test_subtree_tokens=[float(r["subtree_tokens_est"]) for r in test_rows],
            cost_params=cost_params,
            max_false_kill_rate=max_false_kill_rate,
            selection_criterion="cal_nll",
        )

    test_probs_raw = softmax_with_temperature(test_logits, 1.0)
    test_probs_cal = softmax_with_temperature(test_logits, fitted_temp)

    raw_cal_report = compute_calibration_report(test_probs_raw[:, 1], test_is_dead)
    temp_cal_report = compute_calibration_report(test_probs_cal[:, 1], test_is_dead)

    # Resolve unambiguous raw_decision, effective_kill, and effective_decision for every test branch.
    resolved_decisions = [
        resolve_effective_decision(
            (float(row_p[0]), float(row_p[1]), float(row_p[2])),
            frozen_tau,
            require_kill_argmax=False,
        )
        for row_p in test_probs_cal
    ]
    test_killed = np.asarray([rd.effective_kill for rd in resolved_decisions], dtype=bool)

    n_test = len(test_rows)
    n_killed = int(np.sum(test_killed))
    n_false_kills = int(np.sum(test_killed & test_is_viable))
    kill_share_k = n_killed / n_test
    false_kill_rate_f = float(n_false_kills / n_killed) if n_killed > 0 else 0.0
    n_dead_total = int(np.sum(test_is_dead == 1))
    n_viable_total = int(np.sum(test_is_viable))
    viable_loss_rate = float(n_false_kills / n_viable_total) if n_viable_total > 0 else 0.0
    unconditional_fk_rate = float(n_false_kills / n_test)
    dead_recall = float(np.sum(test_killed & (test_is_dead == 1)) / n_dead_total) if n_dead_total > 0 else 0.0
    viable_retention = float(np.sum((~test_killed) & test_is_viable) / n_viable_total) if n_viable_total > 0 else 1.0
    balanced_accuracy = 0.5 * (dead_recall + viable_retention)

    # Headline scalar: Calibration-Weighted Pruning Score (combines sharp discrimination + low ECE).
    # Higher is better: balanced_accuracy * (1 - ECE), bounded in [0, 1].
    headline_score = float(balanced_accuracy * max(0.0, 1.0 - temp_cal_report.ece))

    killed_subtrees = [float(r["subtree_tokens_est"]) for r, k in zip(test_rows, test_killed, strict=True) if k]
    mean_t = float(np.mean(killed_subtrees)) if killed_subtrees else 0.0
    cost_res = evaluate_cost_model(k=kill_share_k, t_mean=mean_t, f=false_kill_rate_f, params=cost_params)

    decision_semantics_v2 = {
        "decision_schema_version": EFFECTIVE_DECISION_SCHEMA_VERSION,
        "below_threshold_kill_fallback": PruneDecision.UNSURE.value,
        "n_raw_argmax_kill": sum(1 for rd in resolved_decisions if rd.raw_decision == PruneDecision.KILL),
        "n_effective_kill": n_killed,
        "n_below_threshold_raw_kill": sum(1 for rd in resolved_decisions if rd.below_threshold_raw_kill),
        "n_c_dominant": sum(1 for rd in resolved_decisions if rd.c_dominant),
        "n_effective_keep": sum(1 for rd in resolved_decisions if rd.effective_decision == PruneDecision.KEEP),
        "n_effective_unsure": sum(1 for rd in resolved_decisions if rd.effective_decision == PruneDecision.UNSURE),
    }

    # Write & verify DICE-hardened JSONL ledger if requested (using unambiguous effective_decision).
    ledger_audit_ok = True
    if ledger_path is not None:
        if ledger_path.exists():
            ledger_path.unlink()
        ledger = AppendOnlyLedger(ledger_path)
        for idx, row in enumerate(test_rows):
            rd = resolved_decisions[idx]
            rec = build_ledger_record(
                run_id=f"eval_{pruner_name}_s{seed}",
                condition=pruner_name,
                task=str(row["task"]),
                split=str(row.get("split", "test")),
                puzzle_id=str(row["puzzle_id"]),
                seed=seed,
                branch_id=str(row["example_id"]),
                parent_id=None,
                depth=1,
                state_payload=dict(row["state_payload"]),
                question_id=str(row["question_id"]),
                pruner_name=pruner_name,
                decision=rd.effective_decision,
                probs={"KEEP": rd.p_keep, "KILL": rd.p_kill, "UNSURE": rd.p_unsure},
                kill_threshold=frozen_tau,
                posture=Posture.STOP if rd.effective_kill else Posture.ADVISE,
                shadow_mode=True,
                pruner_input_tokens=int(test_input_tokens[idx]),
                pruner_latency_ms=float(test_latencies_ms[idx]),
                outcome="shadow_scored",
                oracle_label=OracleVerdict(row["oracle_label"]),
                subtree_tokens=int(row["subtree_tokens_est"]),
            )
            ledger.append(rec)
        require_valid_ledger(ledger.read_all())

    # Optionally emit derived v2 decision audit rows without mutating schema_version=1 ledger.
    if derived_audit_path is not None:
        derived_audit_path.parent.mkdir(parents=True, exist_ok=True)
        with derived_audit_path.open("w", encoding="utf-8", newline="\n") as handle:
            for idx, row in enumerate(test_rows):
                rd = resolved_decisions[idx]
                handle.write(
                    json.dumps(
                        {
                            "decision_schema_version": rd.decision_schema_version,
                            "branch_id": str(row["example_id"]),
                            "puzzle_id": str(row["puzzle_id"]),
                            "task": str(row["task"]),
                            "oracle_label": str(row["oracle_label"]),
                            "raw_decision": rd.raw_decision.value,
                            "effective_kill": rd.effective_kill,
                            "effective_decision": rd.effective_decision.value,
                            "below_threshold_raw_kill": rd.below_threshold_raw_kill,
                            "c_dominant": rd.c_dominant,
                            "p_keep": rd.p_keep,
                            "p_kill": rd.p_kill,
                            "p_unsure": rd.p_unsure,
                            "kill_threshold": rd.kill_threshold,
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )

    # Per-task breakdown across all tasks present in test_rows.
    present_tasks = list(dict.fromkeys(str(r["task"]) for r in test_rows))
    per_task: dict[str, dict[str, float | int | None]] = {}
    for task_name in present_tasks:
        indices = [i for i, r in enumerate(test_rows) if str(r["task"]) == task_name]
        if not indices:
            continue
        sub_p_cal = test_probs_cal[indices, 1]
        sub_p_raw = test_probs_raw[indices, 1]
        sub_dead = test_is_dead[indices]
        sub_viable = sub_dead == 0
        sub_killed = test_killed[indices]
        sub_cal_rep = compute_calibration_report(sub_p_cal, sub_dead)
        sub_raw_rep = compute_calibration_report(sub_p_raw, sub_dead)
        n_sub_k = int(np.sum(sub_killed))
        n_sub_fk = int(np.sum(sub_killed & sub_viable))
        n_sub_v = int(np.sum(sub_viable))
        sub_f = float(n_sub_fk / n_sub_k) if n_sub_k > 0 else 0.0
        sub_vl = float(n_sub_fk / n_sub_v) if n_sub_v > 0 else 0.0
        sub_dr = float(np.sum(sub_killed & (sub_dead == 1)) / max(1, int(np.sum(sub_dead == 1))))
        sub_vr = float(np.sum((~sub_killed) & sub_viable) / max(1, n_sub_v))
        per_task[task_name] = {
            "n_branches": len(indices),
            "n_puzzles": len({str(test_rows[i]["puzzle_id"]) for i in indices}),
            "ece_raw": sub_raw_rep.ece,
            "ece_calibrated": sub_cal_rep.ece,
            "brier_calibrated": sub_cal_rep.brier_score,
            "brier_skill_score": sub_cal_rep.brier_skill_score,
            "kill_share_k": n_sub_k / len(indices),
            "n_killed": n_sub_k,
            "n_false_kills": n_sub_fk,
            "false_kill_rate_f": sub_f,
            "false_kill_rate_among_killed": sub_f,
            "viable_loss_rate_among_viable": sub_vl,
            "unconditional_false_kill_rate": n_sub_fk / len(indices),
            "dead_recall": sub_dr,
            "viable_retention": sub_vr,
            "balanced_accuracy": 0.5 * (sub_dr + sub_vr),
        }

    # Tier-2 H5 live routing evaluation using this model's real calibrated effective decisions.
    t2_scenarios = build_tier2_scenarios("test")
    t2_lookup: dict[str, tuple[PruneDecision, float, float]] = {}
    for idx, row in enumerate(test_rows):
        if row["task"] != "tier2_agentic":
            continue
        branch_id = str(row["example_id"]).removeprefix("t2_test_")
        rd = resolved_decisions[idx]
        t2_lookup[branch_id] = (rd.effective_decision, rd.p_keep, rd.p_kill)

    tier2_summary: dict[str, Any] = {}
    if t2_lookup:
        for mode in ("unpruned", "prune_only", "prune_route"):
            episodes = [
                simulate_tier2_episode(
                    sc,
                    mode=mode,  # type: ignore[arg-type]
                    pruner_outputs=t2_lookup,
                    kill_threshold=frozen_tau,
                )
                for sc in t2_scenarios
                if all(b.branch_id in t2_lookup for b in sc.branches)
            ]
            if episodes:
                tier2_summary[mode] = {
                    "n_scenarios": len(episodes),
                    "solve_rate": float(np.mean([e.solved for e in episodes])),
                    "catastrophic_failure_rate": float(np.mean([e.catastrophic_failure for e in episodes])),
                    "mean_tokens": float(np.mean([e.tokens_spent for e in episodes])),
                    "median_tokens": float(np.median([e.tokens_spent for e in episodes])),
                    "total_false_kills": int(sum(e.false_kills for e in episodes)),
                    "total_true_kills": int(sum(e.true_kills for e in episodes)),
                }
        if "prune_only" in tier2_summary and "prune_route" in tier2_summary:
            h5 = evaluate_h5(
                prune_only_catastrophic_rate=tier2_summary["prune_only"]["catastrophic_failure_rate"],
                prune_route_catastrophic_rate=tier2_summary["prune_route"]["catastrophic_failure_rate"],
            )
            tier2_summary["h5_verdict"] = {
                "status": h5.status,
                "summary": h5.summary,
                "metrics": h5.metrics,
            }

    mean_lat_amortized = float(np.mean(test_latencies_ms)) if test_latencies_ms else 0.0
    return {
        "pruner_name": pruner_name,
        "seed": seed,
        "run_seed": seed,
        "data_seed": data_seed,
        "seed_semantics": (
            "run_seed seeds Python/NumPy/Torch runtime RNGs (deterministic bf16 1-forward-pass evaluation on a fixed "
            "test split measures runtime repeatability, not independent dataset sampling); data_seed controls branch "
            "generation in build_all_datasets (default 20261119 reproduces the frozen pre-registered benchmark)."
        ),
        "n_cal": len(cal_rows),
        "n_test": n_test,
        "n_test_puzzles": len({str(r["puzzle_id"]) for r in test_rows}),
        "calibration_fit_on_cal": cal_block,
        "decision_semantics_v2": decision_semantics_v2,
        "three_way_calibration_comparison": three_way_cal,
        "test_metrics": {
            "headline_calibration_weighted_pruning_score": headline_score,
            "ece_raw": raw_cal_report.ece,
            "ece_calibrated": temp_cal_report.ece,
            "adaptive_ece_calibrated": temp_cal_report.adaptive_ece,
            "brier_raw": raw_cal_report.brier_score,
            "brier_calibrated": temp_cal_report.brier_score,
            "brier_skill_score_raw": raw_cal_report.brier_skill_score,
            "brier_skill_score_calibrated": temp_cal_report.brier_skill_score,
            "nll_raw": raw_cal_report.nll,
            "nll_calibrated": temp_cal_report.nll,
            "kill_share_k": kill_share_k,
            "n_killed": n_killed,
            "n_false_kills": n_false_kills,
            "false_kill_rate_f": false_kill_rate_f,
            "false_kill_rate_among_killed": false_kill_rate_f,
            "viable_loss_rate_among_viable": viable_loss_rate,
            "unconditional_false_kill_rate": unconditional_fk_rate,
            "dead_recall": dead_recall,
            "viable_retention": viable_retention,
            "balanced_accuracy": balanced_accuracy,
            "mean_killed_subtree_tokens_t": mean_t,
            "cost_model_expected_saving_usd": cost_res.expected_saving,
            "cost_model_token_equiv_saving": cost_res.token_equivalent_saving,
            "cost_model_profitable": cost_res.is_profitable,
            "cost_model_saving_note": (
                "Modeled expected cost saving S = k(T - fR)c_g - c_d expressed in explorer token equivalents (S / c_g), "
                "not observed end-to-end API billing."
            ),
            "mean_pruner_input_tokens": float(np.mean(test_input_tokens)),
            "mean_pruner_latency_ms": mean_lat_amortized,
            "mean_pruner_latency_ms_amortized_batch": mean_lat_amortized,
            "latency_batch_size": batch_size,
            "latency_measurement_note": (
                f"Amortized batched throughput (elapsed_batch_ms / {batch_size} at batch_size={batch_size}), "
                "not single-request batch_size=1 latency."
            ),
            "ledger_audit_ok": ledger_audit_ok,
        },
        "per_task": per_task,
        "tier2_routing": tier2_summary,
    }


def main() -> None:
    """Evaluate a System-1 Nemotron branch pruner checkpoint on held-out exact-oracle benchmarks."""
    parser = argparse.ArgumentParser(description="Evaluate Nemotron-3.5-Lightning System-1 branch pruner.")
    parser.add_argument("--model", required=True, help="HF repo ID or local merged checkpoint path.")
    parser.add_argument("--name", default="nemotron_pruner", help="Label recorded in ledger and report.")
    parser.add_argument("--revision", default=None, help="Optional HF model revision SHA.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Pre-generated data dir (auto-built if omitted).")
    parser.add_argument(
        "--test-jsonl",
        type=Path,
        default=None,
        help="Optional explicit held-out test JSONL (for external preregistered eval with frozen T/tau).",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for ledger JSONL and report JSON.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42, help="Backwards-compatible alias for --run-seed.")
    parser.add_argument("--run-seed", type=int, default=None, help="Explicit runtime RNG seed (overrides --seed).")
    parser.add_argument(
        "--data-seed",
        type=int,
        default=DEFAULT_DATA_SEED,
        help="Dataset generation seed when auto-building splits (default 20261119 = frozen official split).",
    )
    parser.add_argument("--deterministic", action="store_true", help="Enable torch deterministic algorithms.")
    parser.add_argument("--max-false-kill-rate", type=float, default=0.10)
    parser.add_argument("--frozen-temperature", type=float, default=None)
    parser.add_argument("--frozen-kill-threshold", type=float, default=None)
    parser.add_argument("--save-logits-npz", type=Path, default=None, help="Optional NPZ path to save raw logits.")
    parser.add_argument("--derived-audit-jsonl", type=Path, default=None, help="Optional path for v2 decision audit rows.")
    parser.add_argument(
        "--measure-batch1-n",
        type=int,
        default=0,
        help="Optional number of single-request batch_size=1 forward passes to time after warmup.",
    )
    parser.add_argument("--c-g", type=float, default=10.0 / 1_000_000.0, help="Explorer output token price (USD).")
    parser.add_argument("--c-d", type=float, default=0.000015, help="Per-decision pruner cost (USD).")
    parser.add_argument("--recovery-r", type=float, default=350.0, help="Expected recovery tokens R per false kill.")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    effective_run_seed = args.seed if args.run_seed is None else args.run_seed

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cal_path: Path | None = None
    if args.test_jsonl is not None:
        if args.frozen_temperature is None or args.frozen_kill_threshold is None:
            raise ValueError("--test-jsonl requires both --frozen-temperature and --frozen-kill-threshold.")
        test_path = args.test_jsonl
        cal_rows: list[dict[str, Any]] = []
    elif args.data_dir is None:
        tmp_data = Path(tempfile.mkdtemp(prefix="pre_eval_data_"))
        summary = build_all_datasets(tmp_data, seed=args.data_seed)
        cal_path = summary.eval_cal_path
        test_path = summary.eval_test_path
        cal_rows = _read_jsonl(cal_path)
    else:
        cal_path = args.data_dir / "eval_branches_cal.jsonl"
        test_path = args.data_dir / "eval_branches_test.jsonl"
        cal_rows = _read_jsonl(cal_path)

    test_rows = _read_jsonl(test_path)
    dataset_provenance = {
        "data_seed": args.data_seed,
        "cal_path": str(cal_path) if cal_path is not None else None,
        "cal_sha256": _file_sha256(cal_path) if cal_path is not None else None,
        "test_path": str(test_path),
        "test_sha256": _file_sha256(test_path),
        "n_cal_rows": len(cal_rows),
        "n_test_rows": len(test_rows),
        "n_cal_puzzles": len({str(r["puzzle_id"]) for r in cal_rows}),
        "n_test_puzzles": len({str(r["puzzle_id"]) for r in test_rows}),
    }

    # Single model load scores both cal and test sequentially, cutting H200 reload overhead in half.
    combined_rows = cal_rows + test_rows
    all_logits, all_in_toks, all_lat_ms, runtime_meta = score_rows_with_hf_model(
        args.model,
        combined_rows,
        batch_size=args.batch_size,
        max_length=args.max_length,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        run_seed=effective_run_seed,
        deterministic=args.deterministic,
        measure_batch1_n=args.measure_batch1_n,
    )
    n_cal = len(cal_rows)
    cal_logits = all_logits[:n_cal]
    test_logits = all_logits[n_cal:]
    test_in_toks = all_in_toks[n_cal:]
    test_lat_ms = all_lat_ms[n_cal:]

    if args.save_logits_npz is not None:
        args.save_logits_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.save_logits_npz,
            cal_logits=cal_logits,
            test_logits=test_logits,
            cal_example_ids=np.asarray([str(r["example_id"]) for r in cal_rows]),
            test_example_ids=np.asarray([str(r["example_id"]) for r in test_rows]),
            cal_is_dead=np.asarray([0 if r["is_viable"] else 1 for r in cal_rows], dtype=np.int64),
            test_is_dead=np.asarray([0 if r["is_viable"] else 1 for r in test_rows], dtype=np.int64),
            cal_subtree_tokens=np.asarray([float(r["subtree_tokens_est"]) for r in cal_rows], dtype=np.float64),
            test_subtree_tokens=np.asarray([float(r["subtree_tokens_est"]) for r in test_rows], dtype=np.float64),
        )

    ledger_path = args.output_dir / f"ledger_{args.name}_seed{effective_run_seed}.jsonl"
    report = evaluate_predictions(
        pruner_name=args.name,
        cal_rows=cal_rows,
        cal_logits=cal_logits,
        test_rows=test_rows,
        test_logits=test_logits,
        test_input_tokens=test_in_toks,
        test_latencies_ms=test_lat_ms,
        cost_params=CostModelParams(c_g=args.c_g, c_d=args.c_d, recovery_tokens_r=args.recovery_r),
        ledger_path=ledger_path,
        derived_audit_path=args.derived_audit_jsonl,
        seed=effective_run_seed,
        data_seed=args.data_seed,
        batch_size=args.batch_size,
        max_false_kill_rate=args.max_false_kill_rate,
        frozen_temperature=args.frozen_temperature,
        frozen_kill_threshold=args.frozen_kill_threshold,
    )
    report["model"] = args.model
    report["revision"] = args.revision
    report["resolved_revision"] = runtime_meta.get("resolved_revision")
    report["dataset_provenance"] = dataset_provenance
    report["runtime_determinism"] = runtime_meta
    report["ledger_path"] = str(ledger_path)

    report_path = args.output_dir / f"eval_{args.name}_seed{effective_run_seed}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
