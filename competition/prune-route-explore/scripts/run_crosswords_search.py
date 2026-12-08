"""Live Tier-1 5x5 Mini Crosswords Diffusion DFS runner (CW-G Unpruned + Shadow vs CW-H Pruned).

Evaluates ToT's exact 20 held-out 5x5 Mini Crossword test grids (cw_000, cw_005, ..., cw_095)
using google/diffusiongemma-26B-A4B-it (Diffusion mode) paired with the standalone merged
Halo-trained Nemotron-3.5-Lightning System-1 branch pruner, logging every branch decision
to DICE-hardened JSONL ledgers against the exact partial-grid oracle.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from prune_route_explore.calibration import (  # noqa: E402
    evaluate_live_prior_shift_recalibration,
    paired_relative_reduction_bootstrap,
    summarize_shadow_ledger,
)
from prune_route_explore.contracts import OracleVerdict, Posture, PruneDecision  # noqa: E402
from prune_route_explore.crosswords import (  # noqa: E402
    EMPTY_CELL,
    CrosswordPuzzle,
    CrosswordState,
    apply_crossword_action_and_check,
    build_crossword_splits,
    evaluate_crossword_state,
    load_crossword_puzzles,
    serialize_crossword_branch_state,
)
from prune_route_explore.dataset_builder import format_crossword_user_prompt  # noqa: E402
from prune_route_explore.ledger import (  # noqa: E402
    QUESTION_REGISTRY,
    AppendOnlyLedger,
    build_ledger_record,
    require_valid_ledger,
)

from scripts.run_tier1_search import ExplorerClient, NemotronPrunerClient  # noqa: E402

CW_ACTION_RE = re.compile(r"\b([hvHV][1-5])\s*[.:=-]\s*([A-Za-z]{5})\b")
SLOT_NAMES: tuple[str, ...] = ("h1", "h2", "h3", "h4", "h5", "v1", "v2", "v3", "v4", "v5")


def parse_crossword_actions(raw_text: str, state: CrosswordState) -> list[str]:
    """Extract unique valid 'h1. word' candidate actions for unfilled or partial slots."""
    current_words = dict(zip(SLOT_NAMES, state.words, strict=True))
    actions: list[str] = []
    seen: set[str] = set()
    for line in raw_text.splitlines():
        for match in CW_ACTION_RE.finditer(line):
            slot = match.group(1).lower()
            word = match.group(2).lower()
            # Skip already-completed slots whose 5 cells are identical to the proposed word.
            cur_pat = current_words[slot]
            if EMPTY_CELL not in cur_pat and cur_pat.lower() == word:
                continue
            cand = f"{slot}. {word}"
            if cand not in seen:
                seen.add(cand)
                actions.append(cand)
    return actions


def build_crossword_propose_prompt(puzzle: CrosswordPuzzle, state: CrosswordState) -> str:
    """Build compact Tree-of-Thoughts proposal prompt for 5x5 Mini Crosswords DFS."""
    words = state.words
    clue_lines: list[str] = []
    for i in range(5):
        clue_lines.append(f"h{i + 1}. {puzzle.clues[i]} [{words[i]}]")
    for i in range(5):
        clue_lines.append(f"v{i + 1}. {puzzle.clues[5 + i]} [{words[5 + i]}]")
    clues_block = "\n".join(clue_lines)
    return (
        "Solve a 5x5 mini crossword. '_' denotes an empty cell.\n"
        f"Current Board:\n{state.render_board()}\n\n"
        f"Clues and Current Patterns:\n{clues_block}\n\n"
        "Propose up to 6 distinct 5-letter word fills for unfilled clues (patterns containing '_') "
        "that match both the clue and every already-filled crossing letter.\n"
        "Output ONLY one move per line in exact format '<slot>. <5-letter-word>', e.g.:\n"
        "h1. apple\n"
        "v3. crane\n"
        "No commentary."
    )


def run_crosswords_dfs_condition(
    *,
    condition: str,
    puzzles: list[CrosswordPuzzle],
    explorer: Any,
    pruner: Any | None,
    shadow_pruners: list[Any],
    ledger: AppendOnlyLedger,
    seed: int,
    step_limit: int = 25,
    max_per_state: int = 3,
    max_depth: int = 10,
    token_budget: int = 6144,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    """Run live DFS on 5x5 Mini Crosswords with exact partial-grid oracle DICE logging."""
    q_spec = QUESTION_REGISTRY["tier1_crossword_viability_v1"]
    run_id = f"tier1_cw_{condition}_s{seed}"
    puzzle_results: list[dict[str, Any]] = []

    for p_idx, puzzle in enumerate(puzzles):
        t_start = time.perf_counter()
        total_explorer_tokens = 0
        total_denoising_passes = 0
        total_pruner_calls = 0
        total_pruner_latency_ms = 0.0
        explorer_steps = 0
        branch_counter = 0

        best_eval = evaluate_crossword_state(puzzle, CrosswordState.empty())
        solved = False
        visited_boards: set[tuple[str, ...]] = {CrosswordState.empty().board}

        # Stack items: (parent_branch_id, state, depth)
        stack: list[tuple[str | None, CrosswordState, int]] = [(None, CrosswordState.empty(), 0)]

        while stack and explorer_steps < step_limit and total_explorer_tokens < token_budget and not solved:
            parent_bid, curr_state, depth = stack.pop()
            if depth >= max_depth or EMPTY_CELL not in curr_state.board:
                continue

            explorer_steps += 1
            gen = explorer.generate(
                build_crossword_propose_prompt(puzzle, curr_state),
                max_new_tokens=max_new_tokens,
                seed=seed + p_idx * 1009 + explorer_steps * 17,
            )
            total_explorer_tokens += gen.emitted_tokens
            total_denoising_passes += gen.denoising_passes

            proposed = parse_crossword_actions(gen.text, curr_state)[:6]
            if not proposed:
                continue

            sys_prompts: list[str] = []
            user_prompts: list[str] = []
            meta_items: list[tuple[str, dict[str, object], Any]] = []
            for action in proposed:
                oracle = apply_crossword_action_and_check(puzzle, curr_state, action, reject_overwrites=True)
                payload = serialize_crossword_branch_state(puzzle, state=curr_state, candidate_action=action)
                sys_prompts.append(q_spec.prompt_template)
                user_prompts.append(format_crossword_user_prompt(puzzle, state=curr_state, candidate_action=action))
                meta_items.append((action, payload, oracle))

            if pruner is not None:
                scored = pruner.score_batch(sys_prompts, user_prompts)
                total_pruner_calls += len(scored)
                total_pruner_latency_ms += sum(x[3] for x in scored)
                active_pruner_name = pruner.name
                active_tau = float(pruner.kill_threshold)
            else:
                scored = [
                    (PruneDecision.KEEP, {"KEEP": 1.0, "KILL": 0.0, "UNSURE": 0.0}, 0, 0.0) for _ in meta_items
                ]
                active_pruner_name = "unpruned"
                active_tau = 1.01
                for sp_client in shadow_pruners:
                    sp_scores = sp_client.score_batch(sys_prompts, user_prompts)
                    for s_idx, ((_act, payload, oracle), (s_dec, s_probs, s_in, s_lat)) in enumerate(
                        zip(meta_items, sp_scores, strict=True)
                    ):
                        shadow_bid = f"{puzzle.puzzle_id}_d{depth + 1}_b{branch_counter}_{s_idx}_sh_{sp_client.name}"
                        ledger.append(
                            build_ledger_record(
                                run_id=f"{run_id}_shadow_{sp_client.name}",
                                condition=condition,
                                task="mini_crosswords",
                                split="test",
                                puzzle_id=puzzle.puzzle_id,
                                seed=seed,
                                branch_id=shadow_bid,
                                parent_id=None,
                                depth=depth + 1,
                                state_payload=payload,
                                question_id=q_spec.question_id,
                                pruner_name=sp_client.name,
                                decision=s_dec,
                                probs=s_probs,
                                kill_threshold=float(sp_client.kill_threshold),
                                posture=Posture.ADVISE,
                                engine=getattr(explorer, "decoding_mode", "diffusion"),
                                shadow_mode=True,
                                pruner_input_tokens=s_in,
                                pruner_latency_ms=s_lat,
                                outcome="shadow_logged",
                                oracle_label=oracle.verdict,
                                subtree_tokens=gen.emitted_tokens,
                            )
                        )

            survivors: list[tuple[float, int, str, CrosswordState]] = []
            for idx_in_node, ((_act, payload, oracle), (dec, probs, p_in, p_lat)) in enumerate(
                zip(meta_items, scored, strict=True)
            ):
                branch_counter += 1
                bid = f"{puzzle.puzzle_id}_d{depth + 1}_b{branch_counter}"
                killed = (pruner is not None) and dec == PruneDecision.KILL and probs["KILL"] >= active_tau

                if not killed and (
                    (oracle.r_game and not best_eval.r_game)
                    or oracle.r_letter > best_eval.r_letter
                    or (oracle.r_letter == best_eval.r_letter and oracle.r_word > best_eval.r_word)
                ):
                    # Update best visited state on non-killed transitions (exact ToT metric).
                    best_eval = oracle

                if oracle.verdict == OracleVerdict.SOLVED and not killed:
                    solved = True
                    outcome = "solved"
                elif killed:
                    outcome = "killed"
                else:
                    outcome = "expanded"

                ledger.append(
                    build_ledger_record(
                        run_id=run_id,
                        condition=condition,
                        task="mini_crosswords",
                        split="test",
                        puzzle_id=puzzle.puzzle_id,
                        seed=seed,
                        branch_id=bid,
                        parent_id=parent_bid,
                        depth=depth + 1,
                        state_payload=payload,
                        question_id=q_spec.question_id,
                        pruner_name=active_pruner_name,
                        decision=dec,
                        probs=probs,
                        kill_threshold=active_tau,
                        posture=Posture.STOP if killed else Posture.ADVISE,
                        engine=getattr(explorer, "decoding_mode", "diffusion"),
                        shadow_mode=(pruner is None),
                        explorer_tokens=gen.emitted_tokens // max(1, len(meta_items)),
                        pruner_input_tokens=p_in,
                        pruner_latency_ms=p_lat,
                        explorer_latency_ms=gen.latency_ms / max(1, len(meta_items)),
                        denoising_passes=gen.denoising_passes,
                        outcome=outcome,
                        oracle_label=oracle.verdict,
                    )
                )

                if (
                    not killed
                    and not oracle.r_game
                    and oracle.reason != "malformed_action_format"
                    and oracle.state.board not in visited_boards
                    and EMPTY_CELL in oracle.state.board
                ):
                    visited_boards.add(oracle.state.board)
                    survivors.append((float(probs["KEEP"]), -idx_in_node, bid, oracle.state))

            if survivors and not solved:
                if pruner is not None:
                    # Highest p_keep first; push in reverse so LIFO stack pops highest p_keep first!
                    survivors.sort(key=lambda item: (item[0], item[1]), reverse=True)
                chosen = survivors[:max_per_state]
                for _, _, child_bid, child_state in reversed(chosen):
                    stack.append((child_bid, child_state, depth + 1))

        wall_s = time.perf_counter() - t_start
        puzzle_results.append(
            {
                "puzzle_id": puzzle.puzzle_id,
                "solved": solved,
                "best_r_letter": float(best_eval.r_letter),
                "best_r_word": float(best_eval.r_word),
                "best_filled_cells": int(best_eval.filled_cells),
                "best_mismatched_cells": int(best_eval.mismatched_cells),
                "explorer_steps": explorer_steps,
                "explorer_tokens": total_explorer_tokens,
                "denoising_passes": total_denoising_passes,
                "pruner_calls": total_pruner_calls,
                "pruner_latency_ms": total_pruner_latency_ms,
                "wall_seconds": wall_s,
            }
        )

    n = max(1, len(puzzle_results))
    n_solved = sum(1 for r in puzzle_results if r["solved"])
    total_toks = sum(int(r["explorer_tokens"]) for r in puzzle_results)
    toks_arr = [float(r["explorer_tokens"]) for r in puzzle_results]
    return {
        "condition": condition,
        "task": "mini_crosswords",
        "decoding_mode": getattr(explorer, "decoding_mode", "diffusion"),
        "seed": seed,
        "n_puzzles": len(puzzle_results),
        "n_solved": n_solved,
        "solve_rate": n_solved / n,
        "mean_best_r_letter": float(np.mean([r["best_r_letter"] for r in puzzle_results])),
        "mean_best_r_word": float(np.mean([r["best_r_word"] for r in puzzle_results])),
        "total_explorer_tokens": total_toks,
        "mean_tokens_per_puzzle": total_toks / n,
        "median_tokens_per_puzzle": float(np.median(toks_arr)) if toks_arr else 0.0,
        "mean_explorer_steps": float(np.mean([r["explorer_steps"] for r in puzzle_results])),
        "mean_wall_seconds": float(np.mean([r["wall_seconds"] for r in puzzle_results])),
        "mean_denoising_passes": float(np.mean([r["denoising_passes"] for r in puzzle_results])),
        "mean_pruner_calls": float(np.mean([r["pruner_calls"] for r in puzzle_results])),
        "mean_pruner_latency_ms": float(np.mean([r["pruner_latency_ms"] for r in puzzle_results])),
        "per_puzzle": puzzle_results,
    }


def main() -> None:
    """Run live 20-puzzle 5x5 Mini Crosswords Diffusion DFS (CW-G unpruned vs CW-H pruned)."""
    parser = argparse.ArgumentParser(description="Run live 5x5 Mini Crosswords Diffusion DFS (CW-G vs CW-H).")
    parser.add_argument("--explorer-model", default="google/diffusiongemma-26B-A4B-it")
    parser.add_argument("--explorer-revision", default="cd40195554d3cfcb56f34b9adfb66efc790ed5b6")
    parser.add_argument("--decoding-mode", choices=["autoregressive", "diffusion"], default="diffusion")
    parser.add_argument("--pruner-model", default="Droptops/nemotron-3.5-lightning-prune-route-explore")
    parser.add_argument("--pruner-revision", default="481b43031a2a547ca6dc91d97e512b8d0210eb83")
    parser.add_argument("--pruner-name", default="nemotron_grpo_c1")
    parser.add_argument("--pruner-temperature", type=float, default=1.5944073)
    parser.add_argument("--kill-threshold", type=float, default=0.5920261)
    parser.add_argument("--max-puzzles", type=int, default=20)
    parser.add_argument("--step-limit", type=int, default=25)
    parser.add_argument("--max-per-state", type=int, default=3)
    parser.add_argument("--token-budget", type=int, default=6144)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = build_crossword_splits(load_crossword_puzzles())
    test_puzzles = list(splits.test[: args.max_puzzles])

    explorer = ExplorerClient(
        args.explorer_model,
        decoding_mode=args.decoding_mode,
        revision=args.explorer_revision,
    )
    pruner = NemotronPrunerClient(
        args.pruner_model,
        name=args.pruner_name,
        temperature=args.pruner_temperature,
        kill_threshold=args.kill_threshold,
        revision=args.pruner_revision,
    )

    results: dict[str, dict[str, Any]] = {}
    shadow_summary: dict[str, Any] = {}
    prior_shift_summary: dict[str, Any] = {}

    for cond, active_pruner, shadows in (
        ("G", None, [pruner]),
        ("H", pruner, []),
    ):
        ledger_path = args.output_dir / f"cw_ledger_{cond}_s{args.seed}.jsonl"
        if ledger_path.exists():
            ledger_path.unlink()
        ledger = AppendOnlyLedger(ledger_path)
        res = run_crosswords_dfs_condition(
            condition=cond,
            puzzles=test_puzzles,
            explorer=explorer,
            pruner=active_pruner,
            shadow_pruners=shadows,
            ledger=ledger,
            seed=args.seed,
            step_limit=args.step_limit,
            max_per_state=args.max_per_state,
            token_budget=args.token_budget,
        )
        all_recs = ledger.read_all()
        require_valid_ledger(all_recs)
        res["ledger_path"] = str(ledger_path)
        res["n_ledger_records"] = len(all_recs)
        results[cond] = res

        if cond == "G":
            sh_recs = [r for r in all_recs if r.pruner_name == pruner.name]
            if sh_recs:
                sh = summarize_shadow_ledger(sh_recs, kill_threshold=pruner.kill_threshold, require_kill_decision=False)
                shadow_summary = {
                    "n_decisions": sh.n_decisions,
                    "n_would_kill": sh.n_would_kill,
                    "kill_share_k": sh.kill_share_k,
                    "false_kill_rate_f": sh.false_kill_rate_f,
                    "mean_killed_subtree_tokens_t": sh.mean_killed_subtree_tokens_t,
                    "ece": sh.kill_calibration.ece,
                    "brier_score": sh.kill_calibration.brier_score,
                }
                if len(test_puzzles) > 5:
                    ps = evaluate_live_prior_shift_recalibration(sh_recs, source_prior=0.5, warmup_puzzles=5)
                    prior_shift_summary = {
                        "warmup_puzzles": ps.warmup_puzzles,
                        "n_eval_samples": ps.n_eval_samples,
                        "true_dead_rate": ps.target_prior_true,
                        "warmup_prior_est": ps.warmup_prior_estimated,
                        "raw_ece": ps.raw_eval.ece,
                        "warmup_bayes_ece": ps.warmup_bayes_eval.ece,
                        "warmup_bayes_brier": ps.warmup_bayes_eval.brier_score,
                        "causal_em_ece": ps.causal_em_eval.ece,
                    }

        out_path = args.output_dir / f"cw_summary_{cond}_s{args.seed}.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(
            f"[DONE CW-{cond} ({args.decoding_mode})] r_letter={res['mean_best_r_letter']:.4f} "
            f"r_word={res['mean_best_r_word']:.4f} solved={res['n_solved']}/{res['n_puzzles']} "
            f"mean_tok={res['mean_tokens_per_puzzle']:.1f} med_tok={res['median_tokens_per_puzzle']:.1f} "
            f"wall_s={res['mean_wall_seconds']:.2f} passes={res['mean_denoising_passes']:.1f} "
            f"records={len(all_recs)}\n"
        )
        sys.stdout.flush()

    g_puz = results["G"]["per_puzzle"]
    h_puz = results["H"]["per_puzzle"]
    boot = {
        "mean_tokens_H_vs_G": asdict(
            paired_relative_reduction_bootstrap(
                [float(p["explorer_tokens"]) for p in g_puz],
                [float(p["explorer_tokens"]) for p in h_puz],
                stat="mean",
            )
        ),
        "median_tokens_H_vs_G": asdict(
            paired_relative_reduction_bootstrap(
                [float(p["explorer_tokens"]) for p in g_puz],
                [float(p["explorer_tokens"]) for p in h_puz],
                stat="median",
            )
        ),
        "mean_wall_seconds_H_vs_G": asdict(
            paired_relative_reduction_bootstrap(
                [float(p["wall_seconds"]) for p in g_puz],
                [float(p["wall_seconds"]) for p in h_puz],
                stat="mean",
            )
        ),
        "mean_denoising_passes_H_vs_G": asdict(
            paired_relative_reduction_bootstrap(
                [float(p["denoising_passes"]) for p in g_puz],
                [float(p["denoising_passes"]) for p in h_puz],
                stat="mean",
            )
        ),
    }

    report = {
        "task": "mini_crosswords",
        "explorer_model": args.explorer_model,
        "explorer_revision": args.explorer_revision,
        "decoding_mode": args.decoding_mode,
        "pruner_model": args.pruner_model,
        "pruner_revision": args.pruner_revision,
        "pruner_temperature": args.pruner_temperature,
        "kill_threshold": args.kill_threshold,
        "n_puzzles": len(test_puzzles),
        "step_limit": args.step_limit,
        "max_per_state": args.max_per_state,
        "seed": args.seed,
        "conditions": {k: {fk: fv for fk, fv in v.items() if fk != "per_puzzle"} for k, v in results.items()},
        "shadow_calibration_G": shadow_summary,
        "prior_shift_recalibration_G": prior_shift_summary,
        "paired_bootstraps_10k": boot,
    }
    report_path = args.output_dir / f"cw_dfs_report_s{args.seed}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
