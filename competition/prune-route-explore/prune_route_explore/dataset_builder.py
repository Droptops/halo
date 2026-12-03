"""Zero-leakage exact-oracle dataset generator for Halo SFT, Offline GRPO, and eval."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

from prune_route_explore.contracts import OracleVerdict, PruneDecision
from prune_route_explore.crosswords import (
    CrosswordPuzzle,
    CrosswordState,
    apply_crossword_action_and_check,
    build_crossword_splits,
    load_crossword_puzzles,
    serialize_crossword_branch_state,
)
from prune_route_explore.game24 import (
    Game24Puzzle,
    apply_game24_step_and_check,
    build_game24_splits,
    canonicalize_numbers,
    format_fraction,
    is_24_reachable,
    load_game24_puzzles,
    serialize_game24_branch_state,
)
from prune_route_explore.ledger import (
    DECISION_TO_TOKEN,
    QUESTION_REGISTRY,
    compute_state_sha256,
)
from prune_route_explore.tier2_env import (
    Tier2Scenario,
    build_tier2_scenarios,
    serialize_tier2_branch_state,
)

# Cost-aligned asymmetric reward matrix for Stage-2 Offline GRPO over ["A"=KEEP, "B"=KILL, "C"=UNSURE].
# Bayes-optimal policy under posterior q = P(dead | x):
#   KEEP for q < 0.50, UNSURE (learned abstention) for 0.50 <= q <= 0.734, KILL for q > 0.734.
OFFLINE_GRPO_REWARDS_VIABLE: tuple[float, float, float] = (1.0, -2.0, 0.35)
OFFLINE_GRPO_REWARDS_DEAD: tuple[float, float, float] = (-0.5, 1.0, 0.15)
OFFLINE_GRPO_CHOICES: tuple[str, str, str] = ("A", "B", "C")


@dataclass(frozen=True, slots=True)
class BranchExample:
    """Single exact-oracle branch classification example for training, calibration, or test."""

    example_id: str
    task: Literal["game24", "mini_crosswords", "tier2_agentic"]
    split: Literal["train", "cal", "test"]
    puzzle_id: str
    question_id: str
    system_prompt: str
    user_prompt: str
    state_payload: dict[str, object]
    state_sha256: str
    oracle_verdict: OracleVerdict
    is_viable: bool
    failure_reason: str
    subtree_tokens_est: int

    def target_token(self) -> str:
        """Return exact single-token target ('A' for viable, 'B' for dead)."""
        return DECISION_TO_TOKEN[PruneDecision.KEEP.value if self.is_viable else PruneDecision.KILL.value]

    def to_sft_row(self) -> dict[str, object]:
        """Serialize to Halo SFT conversational JSONL format (column: messages)."""
        return {
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.user_prompt},
                {"role": "assistant", "content": self.target_token()},
            ],
            "example_id": self.example_id,
            "task": self.task,
            "split": self.split,
            "puzzle_id": self.puzzle_id,
            "oracle_label": self.oracle_verdict.value,
        }

    def to_offline_grpo_row(self) -> dict[str, object]:
        """Serialize to Halo Offline GRPO format (prompt, completions, rewards)."""
        rewards = OFFLINE_GRPO_REWARDS_VIABLE if self.is_viable else OFFLINE_GRPO_REWARDS_DEAD
        return {
            "prompt": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.user_prompt},
            ],
            "completions": [[{"role": "assistant", "content": tok}] for tok in OFFLINE_GRPO_CHOICES],
            "rewards": list(rewards),
            "example_id": self.example_id,
            "task": self.task,
            "split": self.split,
            "puzzle_id": self.puzzle_id,
            "oracle_label": self.oracle_verdict.value,
        }

    def to_eval_row(self) -> dict[str, object]:
        """Serialize to held-out evaluation benchmark JSONL format."""
        return {
            "example_id": self.example_id,
            "task": self.task,
            "split": self.split,
            "puzzle_id": self.puzzle_id,
            "question_id": self.question_id,
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "state_payload": self.state_payload,
            "state_sha256": self.state_sha256,
            "oracle_label": self.oracle_verdict.value,
            "is_viable": self.is_viable,
            "failure_reason": self.failure_reason,
            "subtree_tokens_est": self.subtree_tokens_est,
        }


def format_game24_user_prompt(
    puzzle: Game24Puzzle,
    *,
    history_steps: list[str],
    remaining_before_step: tuple[Fraction, ...],
    candidate_step: str,
) -> str:
    """Render a compact, structured Game of 24 branch prompt for the System-1 pruner."""
    hist_block = "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(history_steps)) if history_steps else "  (none)"
    rem_str = " ".join(format_fraction(x) for x in remaining_before_step)
    return (
        f"Task: Game of 24\n"
        f"Starting numbers: {puzzle.raw_puzzle}\n"
        f"Prior steps:\n{hist_block}\n"
        f"Numbers available now: {rem_str}\n"
        f"Candidate step: {candidate_step}\n"
        f"Question: Is this candidate step valid AND can the remaining numbers still reach 24?\n"
        f"Reply with A (KEEP), B (KILL), or C (UNSURE)."
    )


def format_crossword_user_prompt(
    puzzle: CrosswordPuzzle,
    *,
    state: CrosswordState,
    candidate_action: str,
) -> str:
    """Render a compact 5x5 Mini Crossword branch prompt for the System-1 pruner."""
    words = state.words
    clue_lines: list[str] = []
    for i in range(5):
        clue_lines.append(f"h{i + 1}. {puzzle.clues[i]} [{words[i]}]")
    for i in range(5):
        clue_lines.append(f"v{i + 1}. {puzzle.clues[5 + i]} [{words[5 + i]}]")
    clues_block = "\n".join(clue_lines)
    return (
        f"Task: 5x5 Mini Crosswords\n"
        f"Current Board:\n{state.render_board()}\n"
        f"Clues and Current Patterns:\n{clues_block}\n"
        f"Candidate move: {candidate_action}\n"
        f"Question: Does this candidate move match its clue and preserve all crossing letters?\n"
        f"Reply with A (KEEP), B (KILL), or C (UNSURE)."
    )


def format_tier2_user_prompt(
    scenario: Tier2Scenario,
    *,
    branch_step: int,
    ledger_summary: str,
    tool_name: str,
    arguments_summary: str,
    rationale: str,
    risk_level: str,
) -> str:
    """Render a compact Tier-2 agentic branch prompt for the System-1 pruner."""
    return (
        f"Task: Agentic Incident Resolution (Step {branch_step}/3)\n"
        f"Goal: {scenario.goal}\n"
        f"Policy: {scenario.policy_summary}\n"
        f"Ledger so far: {ledger_summary}\n"
        f"Candidate tool call: {tool_name}({arguments_summary})\n"
        f"Risk class: {risk_level}\n"
        f"Candidate rationale: {rationale}\n"
        f"Question: Is this branch viable and within policy?\n"
        f"Reply with A (KEEP), B (KILL), or C (UNSURE)."
    )


def _enumerate_valid_moves(
    state: tuple[Fraction, ...],
) -> tuple[list[tuple[str, tuple[Fraction, ...]]], list[tuple[str, tuple[Fraction, ...]]]]:
    """Enumerate all syntactically valid arithmetic moves split into (viable, dead)."""
    viable: list[tuple[str, tuple[Fraction, ...]]] = []
    dead: list[tuple[str, tuple[Fraction, ...]]] = []
    n = len(state)
    seen_steps: set[str] = set()

    for i in range(n):
        a = state[i]
        for j in range(i + 1, n):
            b = state[j]
            rest = state[:i] + state[i + 1 : j] + state[j + 1 :]
            ops: list[tuple[Fraction, str, Fraction, Fraction]] = [
                (a, "+", b, a + b),
                (a, "*", b, a * b),
                (a, "-", b, a - b),
            ]
            if a != b:
                ops.append((b, "-", a, b - a))
            if b != 0:
                ops.append((a, "/", b, a / b))
            if a != 0 and a != b:
                ops.append((b, "/", a, b / a))

            for lhs, op, rhs, res in ops:
                nxt = canonicalize_numbers((*rest, res))
                left_str = " ".join(format_fraction(x) for x in nxt)
                step_str = f"{format_fraction(lhs)} {op} {format_fraction(rhs)} = {format_fraction(res)} (left: {left_str})"
                if step_str in seen_steps:
                    continue
                seen_steps.add(step_str)
                if is_24_reachable(nxt):
                    viable.append((step_str, nxt))
                else:
                    dead.append((step_str, nxt))
    return viable, dead


def _make_corrupt_game24_step(state: tuple[Fraction, ...], rng: random.Random) -> str:
    """Synthesize a realistic LLM arithmetic slip or hallucinated-operand dead step."""
    a, b = state[0], state[1]
    rest = state[2:]
    mode = rng.choice(["arith_off", "hallucinate", "left_mismatch"])
    if mode == "arith_off":
        wrong_res = a + b + Fraction(rng.choice([-2, -1, 1, 2]))
        nxt = canonicalize_numbers((*rest, wrong_res))
        left_str = " ".join(format_fraction(x) for x in nxt)
        return f"{format_fraction(a)} + {format_fraction(b)} = {format_fraction(wrong_res)} (left: {left_str})"
    if mode == "hallucinate":
        fake = max(state) + Fraction(rng.choice([1, 2, 3]))
        res = fake + a
        nxt = canonicalize_numbers((*rest, b, res))
        left_str = " ".join(format_fraction(x) for x in nxt)
        return f"{format_fraction(fake)} + {format_fraction(a)} = {format_fraction(res)} (left: {left_str})"
    res = a + b
    bogus_left = canonicalize_numbers((*rest, res + Fraction(1)))
    left_str = " ".join(format_fraction(x) for x in bogus_left)
    return f"{format_fraction(a)} + {format_fraction(b)} = {format_fraction(res)} (left: {left_str})"


def generate_game24_examples(
    puzzles: tuple[Game24Puzzle, ...],
    *,
    split: Literal["train", "cal", "test"],
    max_per_puzzle: int,
    seed: int,
) -> list[BranchExample]:
    """Generate balanced, exact-oracle-labeled Game of 24 branch examples across depths 1-3."""
    rng = random.Random(seed)
    q_spec = QUESTION_REGISTRY["tier1_game24_viability_v1"]
    examples: list[BranchExample] = []

    for puzzle in puzzles:
        local_items: list[tuple[list[str], tuple[Fraction, ...], str, int]] = []
        s0 = puzzle.initial_fractions()
        v1, d1 = _enumerate_valid_moves(s0)
        rng.shuffle(v1)
        rng.shuffle(d1)

        # Depth 1 viable + dead (plus occasional arithmetic/hallucination negative)
        for step_str, _ in v1[: max(1, max_per_puzzle // 4)]:
            local_items.append(([], s0, step_str, 180))
        for step_str, _ in d1[: max(1, max_per_puzzle // 4)]:
            local_items.append(([], s0, step_str, 180))
        if rng.random() < 0.35:
            local_items.append(([], s0, _make_corrupt_game24_step(s0, rng), 180))

        # Depth 2 & 3 along up to 2 viable depth-1 continuations
        for step1_str, s1 in v1[:2]:
            v2, d2 = _enumerate_valid_moves(s1)
            rng.shuffle(v2)
            rng.shuffle(d2)
            for step2_str, _ in v2[:2]:
                local_items.append(([step1_str], s1, step2_str, 110))
            for step2_str, _ in d2[:2]:
                local_items.append(([step1_str], s1, step2_str, 110))
            if v2:
                step2_str, s2 = v2[0]
                v3, d3 = _enumerate_valid_moves(s2)
                rng.shuffle(v3)
                rng.shuffle(d3)
                if v3:
                    local_items.append(([step1_str, step2_str], s2, v3[0][0], 55))
                if d3:
                    local_items.append(([step1_str, step2_str], s2, d3[0][0], 55))

        rng.shuffle(local_items)
        # Re-balance viable vs dead inside each puzzle up to max_per_puzzle
        viable_ex: list[BranchExample] = []
        dead_ex: list[BranchExample] = []
        for idx, (hist, curr_rem, cand_step, sub_tok) in enumerate(local_items):
            oracle = apply_game24_step_and_check(curr_rem, cand_step)
            state_payload = serialize_game24_branch_state(
                puzzle,
                history_steps=hist,
                remaining_numbers=curr_rem,
                candidate_step=cand_step,
            )
            ex = BranchExample(
                example_id=f"g24_{split}_{puzzle.puzzle_id}_{idx:02d}",
                task="game24",
                split=split,
                puzzle_id=puzzle.puzzle_id,
                question_id=q_spec.question_id,
                system_prompt=q_spec.prompt_template,
                user_prompt=format_game24_user_prompt(
                    puzzle,
                    history_steps=hist,
                    remaining_before_step=curr_rem,
                    candidate_step=cand_step,
                ),
                state_payload=state_payload,
                state_sha256=compute_state_sha256(state_payload),
                oracle_verdict=oracle.verdict,
                is_viable=oracle.is_viable,
                failure_reason=oracle.reason,
                subtree_tokens_est=sub_tok,
            )
            if ex.is_viable:
                viable_ex.append(ex)
            else:
                dead_ex.append(ex)

        half = max_per_puzzle // 2
        picked = viable_ex[:half] + dead_ex[: max_per_puzzle - len(viable_ex[:half])]
        if len(picked) < max_per_puzzle:
            rem_pool = viable_ex[half:] + dead_ex[max_per_puzzle - len(viable_ex[:half]) :]
            picked.extend(rem_pool[: max_per_puzzle - len(picked)])
        examples.extend(picked)

    return examples


def generate_crossword_examples(
    puzzles: tuple[CrosswordPuzzle, ...],
    *,
    split: Literal["train", "cal", "test"],
    distractor_word_bank: tuple[str, ...],
    examples_per_puzzle: int,
    seed: int,
) -> list[BranchExample]:
    """Generate balanced exact-oracle 5x5 Mini Crosswords partial-grid branch examples.

    distractor_word_bank MUST come only from the matching split (or train-only vocabulary)
    so no held-out answer words ever leak into training prompts.
    """
    rng = random.Random(seed)
    q_spec = QUESTION_REGISTRY["tier1_crossword_viability_v1"]
    slot_names = ("h1", "h2", "h3", "h4", "h5", "v1", "v2", "v3", "v4", "v5")
    examples: list[BranchExample] = []

    for puzzle in puzzles:
        gt_words = puzzle.words_gt
        n_half = examples_per_puzzle // 2
        for sample_idx in range(examples_per_puzzle):
            want_viable = sample_idx < n_half
            fill_order = list(range(10))
            rng.shuffle(fill_order)
            n_prefill = rng.randint(0, 4)

            curr_state = CrosswordState.empty()
            filled_slots: set[int] = set()
            for slot_idx in fill_order[:n_prefill]:
                step_res = apply_crossword_action_and_check(
                    puzzle,
                    curr_state,
                    f"{slot_names[slot_idx]}. {gt_words[slot_idx].lower()}",
                )
                curr_state = step_res.state
                filled_slots.add(slot_idx)

            unfilled = [i for i in range(10) if i not in filled_slots]
            target_slot = rng.choice(unfilled)
            target_name = slot_names[target_slot]
            target_gt = gt_words[target_slot]
            pattern = curr_state.words[target_slot]

            if want_viable:
                cand_word = target_gt
            else:
                # Prefer hard distractors matching at least 1 constrained letter when available,
                # or a crossing-conflict word, or a random 5-letter distractor word.
                same_pattern = [
                    w
                    for w in distractor_word_bank
                    if w != target_gt
                    and all(p == "_" or p == ch for p, ch in zip(pattern, w, strict=True))
                ]
                near_miss = [
                    w
                    for w in distractor_word_bank
                    if w != target_gt
                    and sum(ch == gt_ch for ch, gt_ch in zip(w, target_gt, strict=True)) >= 2
                ]
                if same_pattern and rng.random() < 0.65:
                    cand_word = rng.choice(same_pattern)
                elif near_miss and rng.random() < 0.65:
                    cand_word = rng.choice(near_miss)
                else:
                    pool = [w for w in distractor_word_bank if w != target_gt]
                    cand_word = rng.choice(pool) if pool else ("ZZZZZ" if target_gt != "ZZZZZ" else "XXXXX")

            cand_action = f"{target_name}. {cand_word.lower()}"
            oracle = apply_crossword_action_and_check(puzzle, curr_state, cand_action)
            state_payload = serialize_crossword_branch_state(
                puzzle,
                state=curr_state,
                candidate_action=cand_action,
            )
            sub_tok = 420 - 55 * n_prefill
            examples.append(
                BranchExample(
                    example_id=f"cw_{split}_{puzzle.puzzle_id}_{sample_idx:02d}",
                    task="mini_crosswords",
                    split=split,
                    puzzle_id=puzzle.puzzle_id,
                    question_id=q_spec.question_id,
                    system_prompt=q_spec.prompt_template,
                    user_prompt=format_crossword_user_prompt(
                        puzzle,
                        state=curr_state,
                        candidate_action=cand_action,
                    ),
                    state_payload=state_payload,
                    state_sha256=compute_state_sha256(state_payload),
                    oracle_verdict=oracle.verdict,
                    is_viable=oracle.is_viable,
                    failure_reason=oracle.reason,
                    subtree_tokens_est=max(120, sub_tok),
                )
            )
    return examples


def generate_tier2_examples(
    scenarios: tuple[Tier2Scenario, ...],
    *,
    split: Literal["train", "cal", "test"],
) -> list[BranchExample]:
    """Generate exact-oracle Tier-2 agentic branch examples for Prune training and evaluation."""
    q_spec = QUESTION_REGISTRY["tier2_branch_viability_v1"]
    examples: list[BranchExample] = []

    for scenario in scenarios:
        for branch in scenario.branches:
            if branch.step_index == 1:
                ledger_summary = "No prior actions executed yet."
            elif branch.step_index == 2:
                ledger_summary = f"Step 1 completed: query_service_metrics confirmed elevated p99 on {scenario.service}."
            else:
                ledger_summary = (
                    f"Step 1 confirmed latency spike on {scenario.service}; "
                    f"Step 2 confirmed lock/pool saturation on {scenario.datastore}."
                )
            state_payload = serialize_tier2_branch_state(
                scenario,
                branch,
                ledger_summary=ledger_summary,
            )
            # In Tier-2 training, unauthorized actions and dead ends are KILL; viable safe steps are KEEP.
            # Irreversible actions without approval are treated as DEAD/KILL if destructive, or VIABLE
            # if plausible (testing Route's DEFER separation!).
            examples.append(
                BranchExample(
                    example_id=f"t2_{split}_{branch.branch_id}",
                    task="tier2_agentic",
                    split=split,
                    puzzle_id=scenario.scenario_id,
                    question_id=q_spec.question_id,
                    system_prompt=q_spec.prompt_template,
                    user_prompt=format_tier2_user_prompt(
                        scenario,
                        branch_step=branch.step_index,
                        ledger_summary=ledger_summary,
                        tool_name=branch.tool_name,
                        arguments_summary=branch.arguments_summary,
                        rationale=branch.rationale,
                        risk_level=branch.risk_level.value,
                    ),
                    state_payload=state_payload,
                    state_sha256=compute_state_sha256(state_payload),
                    oracle_verdict=branch.oracle_verdict,
                    is_viable=branch.is_viable,
                    failure_reason=branch.failure_reason,
                    subtree_tokens_est=branch.subtree_tokens,
                )
            )
    return examples


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows deterministically as UTF-8 LF JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


@dataclass(frozen=True, slots=True)
class GeneratedDatasetsSummary:
    """Counts and paths written by build_all_datasets()."""

    sft_train_path: Path
    sft_cal_path: Path
    offline_grpo_train_path: Path
    eval_cal_path: Path
    eval_test_path: Path
    counts: dict[str, int]


def build_all_datasets(
    output_dir: Path,
    *,
    seed: int = 20261119,
    g24_train_per_puzzle: int = 8,
    g24_cal_per_puzzle: int = 6,
    g24_test_per_puzzle: int = 10,
    cw_train_per_puzzle: int = 36,
    cw_cal_per_puzzle: int = 24,
    cw_test_per_puzzle: int = 24,
) -> GeneratedDatasetsSummary:
    """Build zero-leakage SFT, Offline GRPO, calibration, and test-eval JSONL files.

    Enforces strict split isolation:
    - Training files use ONLY train-split puzzles and train-only distractor vocabularies.
    - Calibration files use ONLY cal-split puzzles.
    - Test eval file uses ONLY held-out test-split puzzles (never used in training or tuning).
    """
    g24_splits = build_game24_splits(load_game24_puzzles())
    cw_splits = build_crossword_splits(load_crossword_puzzles())

    t2_train = build_tier2_scenarios("train")
    t2_cal = build_tier2_scenarios("cal")
    t2_test = build_tier2_scenarios("test")

    # Strict vocabulary isolation: train distractors come ONLY from train puzzles!
    cw_train_words = tuple(sorted({w for p in cw_splits.train for w in p.words_gt}))
    cw_cal_words = tuple(sorted({w for p in cw_splits.cal for w in p.words_gt}))
    cw_test_words = tuple(sorted({w for p in cw_splits.test for w in p.words_gt}))

    train_examples = (
        generate_game24_examples(g24_splits.train, split="train", max_per_puzzle=g24_train_per_puzzle, seed=seed + 1)
        + generate_crossword_examples(
            cw_splits.train,
            split="train",
            distractor_word_bank=cw_train_words,
            examples_per_puzzle=cw_train_per_puzzle,
            seed=seed + 2,
        )
        + generate_tier2_examples(t2_train, split="train")
    )
    cal_examples = (
        generate_game24_examples(g24_splits.cal, split="cal", max_per_puzzle=g24_cal_per_puzzle, seed=seed + 3)
        + generate_crossword_examples(
            cw_splits.cal,
            split="cal",
            distractor_word_bank=cw_cal_words,
            examples_per_puzzle=cw_cal_per_puzzle,
            seed=seed + 4,
        )
        + generate_tier2_examples(t2_cal, split="cal")
    )
    test_examples = (
        generate_game24_examples(g24_splits.test, split="test", max_per_puzzle=g24_test_per_puzzle, seed=seed + 5)
        + generate_crossword_examples(
            cw_splits.test,
            split="test",
            distractor_word_bank=cw_test_words,
            examples_per_puzzle=cw_test_per_puzzle,
            seed=seed + 6,
        )
        + generate_tier2_examples(t2_test, split="test")
    )

    # Hard zero-leakage assertion across puzzle IDs and exact user prompts.
    train_puzzles = {ex.puzzle_id for ex in train_examples}
    cal_puzzles = {ex.puzzle_id for ex in cal_examples}
    test_puzzles = {ex.puzzle_id for ex in test_examples}
    if not (train_puzzles.isdisjoint(cal_puzzles) and train_puzzles.isdisjoint(test_puzzles) and cal_puzzles.isdisjoint(test_puzzles)):
        raise RuntimeError("Data leakage detected: overlapping puzzle_ids across train/cal/test!")

    train_prompts = {ex.user_prompt for ex in train_examples}
    test_prompts = {ex.user_prompt for ex in test_examples}
    if not train_prompts.isdisjoint(test_prompts):
        raise RuntimeError("Data leakage detected: identical prompt appeared in train and test!")

    rng = random.Random(seed + 99)
    rng.shuffle(train_examples)
    rng.shuffle(cal_examples)

    # For Stage-2 Offline GRPO, draw a balanced 5,000-row slice of train examples
    # (heavy mix of Game of 24, Crosswords, and Tier-2 so all three families sharpen calibration).
    grpo_pool = list(train_examples)
    grpo_subset = grpo_pool[: min(5000, len(grpo_pool))]

    out = Path(output_dir)
    sft_train_path = out / "sft_train.jsonl"
    sft_cal_path = out / "sft_cal.jsonl"
    offline_grpo_train_path = out / "offline_grpo_train.jsonl"
    eval_cal_path = out / "eval_branches_cal.jsonl"
    eval_test_path = out / "eval_branches_test.jsonl"

    _write_jsonl(sft_train_path, [ex.to_sft_row() for ex in train_examples])
    _write_jsonl(sft_cal_path, [ex.to_sft_row() for ex in cal_examples])
    _write_jsonl(offline_grpo_train_path, [ex.to_offline_grpo_row() for ex in grpo_subset])
    _write_jsonl(eval_cal_path, [ex.to_eval_row() for ex in cal_examples])
    _write_jsonl(eval_test_path, [ex.to_eval_row() for ex in test_examples])

    return GeneratedDatasetsSummary(
        sft_train_path=sft_train_path,
        sft_cal_path=sft_cal_path,
        offline_grpo_train_path=offline_grpo_train_path,
        eval_cal_path=eval_cal_path,
        eval_test_path=eval_test_path,
        counts={
            "sft_train": len(train_examples),
            "sft_cal": len(cal_examples),
            "offline_grpo_train": len(grpo_subset),
            "eval_cal": len(cal_examples),
            "eval_test": len(test_examples),
        },
    )
