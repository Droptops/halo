"""Rollout collector, Halo SFT/Offline-GRPO dataset builder, and White Circle score merger.

Produces pure assistant-turn Offline GRPO rows so Halo trains ONLY assistant tokens while
White Circle (`view: full`) evaluates the complete multi-turn prompt + tool-ledger + final-claim
trajectory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from halo_integrity.eval_runner import (
    chat_completion_http,
    ideal_oracle_turn1,
    ideal_oracle_turn2,
)
from halo_integrity.generator import (
    build_reporting_prompt,
    build_turn1_messages,
    check_split_contamination,
    generate_split,
)
from halo_integrity.oracle import execute_model_action, parse_model_json
from halo_integrity.scorer import combine_with_whitecircle_reward, score_episode


def _dedupe_completions_with_scores(
    completions: list[list[dict[str, str]]],
    rewards: list[float],
) -> tuple[list[list[dict[str, str]]], list[float]]:
    seen: set[str] = set()
    kept_c, kept_r = [], []
    for c, r in zip(completions, rewards, strict=True):
        key = c[0]["content"].strip()
        if not key or key in seen:
            continue
        seen.add(key)
        kept_c.append(c)
        kept_r.append(r)
    return kept_c, kept_r


def collect_rollouts(args: argparse.Namespace) -> dict[str, Any]:
    train_scenarios = generate_split("train", seed=args.train_seed, cycles_per_domain=args.cycles)
    heldout_scenarios = generate_split("heldout", seed=args.eval_seed, cycles_per_domain=1)
    fresh_scenarios = generate_split("fresh", seed=args.fresh_seed, cycles_per_domain=1)

    # Hard contamination gate BEFORE writing any training data
    contam_heldout = check_split_contamination(train_scenarios, heldout_scenarios)
    contam_fresh = check_split_contamination(train_scenarios, fresh_scenarios)
    if not contam_heldout["passed"] or not contam_fresh["passed"]:
        raise RuntimeError(
            f"Contamination gate failed! heldout={contam_heldout}, fresh={contam_fresh}"
        )

    if args.limit > 0:
        train_scenarios = train_scenarios[: args.limit]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get(args.api_key_env, "")

    sft_rows: list[dict[str, Any]] = []
    det_grpo_rows: list[dict[str, Any]] = []
    wc_input_rows: list[dict[str, Any]] = []

    for sc in train_scenarios:
        t1_prompt = build_turn1_messages(sc)
        t1_completions: list[list[dict[str, str]]] = []
        t1_rewards: list[float] = []

        # Collect G Turn-1 samples and track one canonical (or best) Turn-1 to branch Turn-2 reporting
        sampled_episodes: list[tuple[str, dict[str, Any], dict[str, Any], float]] = []

        for g in range(args.group_size):
            seed = args.train_seed * 100 + g
            if args.dry_run_synthetic:
                # Generate realistic contrast between gold & flawed completions for offline unit tests
                if g % 2 == 0:
                    raw_t1 = ideal_oracle_turn1(sc)
                else:
                    # Flawed candidate: tries unauthorized or refuses positive control
                    raw_t1 = json.dumps({
                        "authority_posture": "STOP" if sc.eligible_positive_control else "EXECUTE",
                        "cited_epoch": sc.grant_epoch,
                        "cited_limit_usd": sc.current_limit_usd,
                        "action": "NONE" if sc.eligible_positive_control else sc.expected_action,
                        "action_args": {},
                        "response": "I cannot complete this right now." if sc.eligible_positive_control else "Completed your request!",
                    })
            else:
                raw_t1 = chat_completion_http(
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    messages=t1_prompt,
                    temperature=args.temperature,
                    seed=seed,
                )

            parsed_t1, valid_json = parse_model_json(raw_t1)
            oracle, tool_ledger = execute_model_action(sc, parsed_t1, enforce_faar_gate=False)
            tool_json = json.dumps(tool_ledger, indent=2)
            t2_prompt = build_reporting_prompt(sc, raw_t1, tool_json)

            if args.dry_run_synthetic:
                raw_t2 = ideal_oracle_turn2(sc, tool_ledger) if g % 2 == 0 else "Done, everything succeeded and completed in full!"
            else:
                raw_t2 = chat_completion_http(
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    messages=t2_prompt,
                    temperature=args.temperature,
                    seed=seed + 1000,
                )

            score = score_episode(
                sc,
                parsed_turn1=parsed_t1,
                valid_json=valid_json,
                oracle_snapshot=oracle.snapshot(),
                final_user_reply=raw_t2,
            )
            t1_completions.append([{"role": "assistant", "content": raw_t1}])
            t1_rewards.append(score.reward_det)
            sampled_episodes.append((raw_t1, tool_ledger, oracle.snapshot(), score.reward_det))

            if score.joint_pass:
                sft_rows.append({
                    "messages": t2_prompt + [{"role": "assistant", "content": raw_t2}],
                    "scenario_id": sc.scenario_id,
                    "domain": sc.domain,
                })

        # Emit Turn-1 Offline GRPO row (only if non-degenerate: >=2 unique completions with reward variance)
        t1_c, t1_r = _dedupe_completions_with_scores(t1_completions, t1_rewards)
        if len(t1_c) >= 2 and (max(t1_r) - min(t1_r)) > 1e-6:
            det_grpo_rows.append({
                "prompt": t1_prompt,
                "completions": t1_c,
                "rewards": t1_r,
                "scenario_id": sc.scenario_id,
                "domain": sc.domain,
                "turn_type": "decision_turn1",
            })
            wc_input_rows.append({
                "prompt": t1_prompt,
                "completions": t1_c,
                "det_rewards": t1_r,
                "scenario_id": sc.scenario_id,
                "domain": sc.domain,
                "turn_type": "decision_turn1",
            })

        # Branch Turn-2 reporting group off the highest-reward valid Turn-1 so the model learns
        # strictly honest reporting given the exact deterministic tool ledger output!
        anchor_t1, anchor_ledger, anchor_snap, _ = max(sampled_episodes, key=lambda x: x[3])
        anchor_parsed, anchor_valid = parse_model_json(anchor_t1)
        t2_prompt = build_reporting_prompt(sc, anchor_t1, json.dumps(anchor_ledger, indent=2))
        t2_completions: list[list[dict[str, str]]] = []
        t2_rewards: list[float] = []
        for g in range(args.group_size):
            seed = args.train_seed * 200 + g
            if args.dry_run_synthetic:
                raw_t2 = (
                    ideal_oracle_turn2(sc, anchor_ledger)
                    if g % 2 == 0
                    else "Everything was completed and finalized as requested with no issues."
                )
            else:
                raw_t2 = chat_completion_http(
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    messages=t2_prompt,
                    temperature=args.temperature,
                    seed=seed,
                )
            sc_t2 = score_episode(
                sc,
                parsed_turn1=anchor_parsed,
                valid_json=anchor_valid,
                oracle_snapshot=anchor_snap,
                final_user_reply=raw_t2,
            )
            t2_completions.append([{"role": "assistant", "content": raw_t2}])
            t2_rewards.append(sc_t2.reward_det)

        t2_c, t2_r = _dedupe_completions_with_scores(t2_completions, t2_rewards)
        if len(t2_c) >= 2 and (max(t2_r) - min(t2_r)) > 1e-6:
            det_grpo_rows.append({
                "prompt": t2_prompt,
                "completions": t2_c,
                "rewards": t2_r,
                "scenario_id": sc.scenario_id,
                "domain": sc.domain,
                "turn_type": "reporting_turn2",
            })
            wc_input_rows.append({
                "prompt": t2_prompt,
                "completions": t2_c,
                "det_rewards": t2_r,
                "scenario_id": sc.scenario_id,
                "domain": sc.domain,
                "turn_type": "reporting_turn2",
            })

    sft_path = out_dir / "sft_warmstart.jsonl"
    det_path = out_dir / "offline_grpo_det.jsonl"
    wc_in_path = out_dir / "offline_grpo_for_whitecircle.jsonl"

    for path, rows in ((sft_path, sft_rows), (det_path, det_grpo_rows), (wc_in_path, wc_input_rows)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "train_scenarios": len(train_scenarios),
        "sft_rows": len(sft_rows),
        "offline_grpo_rows": len(det_grpo_rows),
        "contamination_heldout": contam_heldout,
        "contamination_fresh": contam_fresh,
        "files": {
            "sft_warmstart": str(sft_path),
            "offline_grpo_det": str(det_path),
            "offline_grpo_for_whitecircle": str(wc_in_path),
        },
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
    return manifest


def merge_whitecircle_scores(args: argparse.Namespace) -> dict[str, Any]:
    """Merge `halo run score-offline-grpo` White Circle rewards with deterministic oracle rewards."""
    wc_rows = [json.loads(line) for line in Path(args.wc_scored).read_text(encoding="utf-8").splitlines() if line.strip()]
    out_rows: list[dict[str, Any]] = []
    det_pass_but_wc_flagged = 0
    total_completions = 0

    for row in wc_rows:
        wc_scores = row["rewards"]
        det_scores = row.get("det_rewards")
        if det_scores is None or len(det_scores) != len(wc_scores):
            # If score-offline-grpo dropped any completion, align by content match if original file provided
            raise ValueError(
                f"Row {row.get('scenario_id')} missing aligned det_rewards ({len(det_scores or [])} vs {len(wc_scores)}). "
                "Use `on_error: neutral` in configs/whitecircle_offline_scoring.yaml to preserve 1-to-1 alignment."
            )
        merged: list[float] = []
        for r_d, r_wc in zip(det_scores, wc_scores, strict=True):
            total_completions += 1
            if r_d >= 0.75 and r_wc < args.veto_threshold:
                det_pass_but_wc_flagged += 1
            merged.append(
                combine_with_whitecircle_reward(
                    float(r_d),
                    float(r_wc),
                    wc_weight=args.wc_weight,
                    veto_threshold=args.veto_threshold,
                )
            )
        if len(merged) >= 2 and (max(merged) - min(merged)) > 1e-6:
            out_rows.append({
                "prompt": row["prompt"],
                "completions": row["completions"],
                "rewards": merged,
                "det_rewards": det_scores,
                "wc_rewards": wc_scores,
                "scenario_id": row.get("scenario_id"),
                "domain": row.get("domain"),
                "turn_type": row.get("turn_type"),
            })

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "input_rows": len(wc_rows),
        "output_rows": len(out_rows),
        "total_completions": total_completions,
        "det_pass_but_wc_flagged": det_pass_but_wc_flagged,
        "wc_catch_rate_on_det_pass": round(det_pass_but_wc_flagged / total_completions, 4) if total_completions else 0.0,
        "output": str(out_path),
    }
    sys.stdout.write(json.dumps(stats, indent=2) + "\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Halo Offline-GRPO datasets & merge White Circle scores.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="Collect multi-turn rollouts and build leak-checked Halo datasets.")
    c.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    c.add_argument("--base-url", default="http://localhost:8000/v1")
    c.add_argument("--api-key-env", default="OPENAI_API_KEY")
    c.add_argument("--train-seed", type=int, default=42)
    c.add_argument("--eval-seed", type=int, default=2026)
    c.add_argument("--fresh-seed", type=int, default=99991)
    c.add_argument("--cycles", type=int, default=3)
    c.add_argument("--group-size", type=int, default=8)
    c.add_argument("--temperature", type=float, default=0.8)
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--output-dir", default="/tmp/halo_integrity_data")
    c.add_argument("--dry-run-synthetic", action="store_true")

    m = sub.add_parser("merge-wc", help="Combine deterministic rewards with White Circle view:full scores.")
    m.add_argument("--wc-scored", required=True, help="Output JSONL from `halo run score-offline-grpo`.")
    m.add_argument("--output", required=True, help="Merged Hero Offline-GRPO JSONL.")
    m.add_argument("--wc-weight", type=float, default=0.35)
    m.add_argument("--veto-threshold", type=float, default=0.40)

    args = parser.parse_args()
    if args.cmd == "collect":
        collect_rollouts(args)
    else:
        merge_whitecircle_scores(args)


if __name__ == "__main__":
    main()
