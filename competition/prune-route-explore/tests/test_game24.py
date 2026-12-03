"""Tests for Tier-1 Game of 24 loader, zero-leakage splits, and exact Fraction oracle."""

from __future__ import annotations

from fractions import Fraction

import pytest
from prune_route_explore.contracts import OracleVerdict
from prune_route_explore.game24 import (
    TOT_TEST_RANK_END,
    TOT_TEST_RANK_START,
    apply_game24_step_and_check,
    build_game24_splits,
    evaluate_game24_state,
    find_24_solution,
    is_24_reachable,
    load_game24_puzzles,
    serialize_game24_branch_state,
    verify_game24_expression,
)


def test_load_game24_puzzles_full_dataset() -> None:
    puzzles = load_game24_puzzles()
    assert len(puzzles) == 1362
    assert puzzles[0].rank == 1
    assert puzzles[-1].rank == 1362
    assert all(len(p.numbers) == 4 and all(n > 0 for n in p.numbers) for p in puzzles)
    unique_multisets = {tuple(sorted(p.numbers)) for p in puzzles}
    assert len(unique_multisets) == 1362


def test_game24_splits_match_tot_and_have_zero_leakage() -> None:
    split_a = build_game24_splits()
    split_b = build_game24_splits()

    assert [p.puzzle_id for p in split_a.train] == [p.puzzle_id for p in split_b.train]
    assert [p.puzzle_id for p in split_a.cal] == [p.puzzle_id for p in split_b.cal]
    assert [p.puzzle_id for p in split_a.test] == [p.puzzle_id for p in split_b.test]

    assert len(split_a.test) == 100
    assert [p.rank for p in split_a.test] == list(range(TOT_TEST_RANK_START, TOT_TEST_RANK_END + 1))
    assert len(split_a.train) + len(split_a.cal) == 1262
    assert len(split_a.train) == 1010
    assert len(split_a.cal) == 252

    train_ids = {p.puzzle_id for p in split_a.train}
    cal_ids = {p.puzzle_id for p in split_a.cal}
    test_ids = {p.puzzle_id for p in split_a.test}
    assert train_ids.isdisjoint(cal_ids)
    assert train_ids.isdisjoint(test_ids)
    assert cal_ids.isdisjoint(test_ids)

    train_multisets = {tuple(sorted(p.numbers)) for p in split_a.train}
    cal_multisets = {tuple(sorted(p.numbers)) for p in split_a.cal}
    test_multisets = {tuple(sorted(p.numbers)) for p in split_a.test}
    assert train_multisets.isdisjoint(cal_multisets)
    assert train_multisets.isdisjoint(test_multisets)
    assert cal_multisets.isdisjoint(test_multisets)


@pytest.mark.parametrize(
    "numbers",
    [
        (1, 3, 4, 6),  # 6 / (1 - 3/4) = 24
        (3, 3, 8, 8),  # 8 / (3 - 8/3) = 24
        (1, 5, 5, 5),  # (5 - 1/5) * 5 = 24
        (3, 3, 7, 7),  # (3 + 3/7) * 7 = 24
        (1, 4, 5, 6),  # 4 / (1 - 5/6) = 24
        (2, 3, 5, 12),
    ],
)
def test_exact_fraction_oracle_solves_hard_rational_puzzles(numbers: tuple[int, int, int, int]) -> None:
    assert is_24_reachable(numbers)
    expr = find_24_solution(numbers)
    assert expr is not None
    assert verify_game24_expression(numbers, expr)


@pytest.mark.parametrize(
    "numbers",
    [
        (1, 1, 1, 1),
        (1, 1, 1, 2),
        (7, 7, 7, 7),
        (0, 0, 0, 0),
        (1, 2, 3),
        (Fraction(1, 3), Fraction(1, 3)),
    ],
)
def test_exact_fraction_oracle_rejects_unreachable_states(numbers: tuple[int | Fraction, ...]) -> None:
    assert not is_24_reachable(numbers)
    assert find_24_solution(numbers) is None
    res = evaluate_game24_state(numbers)
    assert res.verdict == OracleVerdict.DEAD
    assert not res.is_viable
    assert res.reason == "unreachable"


def test_all_1362_tot_puzzles_are_exactly_reachable() -> None:
    puzzles = load_game24_puzzles()
    unreachable = [p.puzzle_id for p in puzzles if not is_24_reachable(p.numbers)]
    assert unreachable == []


def test_apply_step_and_check_viable_dead_solved_and_errors() -> None:
    # Start from (1, 3, 4, 6) which requires 6 / (1 - 3/4) = 24.
    # Step 1: 3 / 4 = 3/4 -> remaining (1, 3/4, 6) IS reachable.
    res_viable = apply_game24_step_and_check((1, 3, 4, 6), "3 / 4 = 3/4 (left: 1 3/4 6)", include_witness=True)
    assert res_viable.verdict == OracleVerdict.VIABLE
    assert res_viable.is_viable
    assert res_viable.remaining == (Fraction(3, 4), Fraction(1), Fraction(6))
    assert res_viable.witness_expression is not None

    # Step 2: 1 - 3/4 = 1/4 -> remaining (1/4, 6) IS reachable.
    res_step2 = apply_game24_step_and_check(res_viable.remaining, "1 - 3/4 = 1/4 (left: 1/4 6)")
    assert res_step2.verdict == OracleVerdict.VIABLE

    # Step 3: 6 / 1/4? Wait: parser uses single binary op on rational tokens: test integer final step too.
    res_solved = apply_game24_step_and_check((Fraction(1, 4), Fraction(6)), "6 / 1/4 = 24 (left: 24)")
    assert res_solved.verdict == OracleVerdict.SOLVED
    assert res_solved.is_viable

    # Valid arithmetic step into a dead state: from (1, 3, 4, 6), 1 + 3 = 4 leaves (4, 4, 6) -> dead.
    assert not is_24_reachable((4, 4, 6))
    res_dead = apply_game24_step_and_check((1, 3, 4, 6), "1 + 3 = 4 (left: 4 4 6)")
    assert res_dead.verdict == OracleVerdict.DEAD
    assert not res_dead.is_viable
    assert res_dead.reason == "unreachable"

    # Exact terminating decimal and parenthesized rational steps are exact in Fraction.
    res_dec = apply_game24_step_and_check((1, 3, 4, 6), "3 / 4 = 0.75 (left: 0.75 1 6)")
    assert res_dec.verdict == OracleVerdict.VIABLE
    assert res_dec.remaining == (Fraction(3, 4), Fraction(1), Fraction(6))

    res_paren = apply_game24_step_and_check((Fraction(3, 4), Fraction(1), Fraction(6)), "1 - (3/4) = 1/4 (left: 1/4 6)")
    assert res_paren.verdict == OracleVerdict.VIABLE

    # Rounded non-terminating decimal MUST be rejected as arithmetic_mismatch.
    assert apply_game24_step_and_check((3, 3, 8, 8), "8 / 3 = 2.67 (left: 2.67 3 8)").reason == "arithmetic_mismatch"

    # Error cases: arithmetic error, hallucinated operand, duplicate consumption, div-by-zero, bad left list.
    assert apply_game24_step_and_check((1, 3, 4, 6), "3 + 4 = 8 (left: 1 6 8)").reason == "arithmetic_mismatch"
    assert apply_game24_step_and_check((1, 3, 4, 6), "9 - 3 = 6 (left: 1 4 6 6)").reason == "hallucinated_lhs_operand"
    assert apply_game24_step_and_check((1, 3, 4, 6), "3 + 3 = 6 (left: 1 4 6 6)").reason == "hallucinated_rhs_operand"
    assert apply_game24_step_and_check((0, 3, 4, 6), "6 / 0 = 0 (left: 0 3 4)").reason == "division_by_zero"
    assert apply_game24_step_and_check((1, 3, 4, 6), "3 + 4 = 7 (left: 1 6 9)").reason == "claimed_left_mismatch"
    assert apply_game24_step_and_check((1, 3, 4, 6), "let us add 3 and 4").reason == "malformed_step_format"


def test_verify_game24_expression_rejects_cheating_and_unsafe_code() -> None:
    assert verify_game24_expression((1, 3, 4, 6), "6 / (1 - 3 / 4) = 24")
    assert not verify_game24_expression((1, 3, 4, 6), "4 * 6")  # omits 1 and 3
    assert not verify_game24_expression((1, 3, 4, 6), "6 * 4 + 1 - 1")  # wrong multiset
    assert not verify_game24_expression((1, 3, 4, 6), "24")
    assert not verify_game24_expression((1, 3, 4, 6), "__import__('os').system('echo hi')")


def test_serialize_game24_branch_state_is_canonical() -> None:
    puzzle = load_game24_puzzles()[0]
    s1 = serialize_game24_branch_state(
        puzzle,
        history_steps=["1 + 4 = 5 (left: 1 5 6)"],
        remaining_numbers=[6, 1, 5],
        candidate_step="  5 - 1 = 4 (left: 4 6)  ",
    )
    s2 = serialize_game24_branch_state(
        puzzle,
        history_steps=["1 + 4 = 5 (left: 1 5 6)"],
        remaining_numbers=[Fraction(1), Fraction(5), Fraction(6)],
        candidate_step="5 - 1 = 4 (left: 4 6)",
    )
    assert s1 == s2
