"""Tests for Tier-1 5x5 Mini Crosswords loader, zero-leakage splits, and exact partial-grid oracle."""

from __future__ import annotations

from prune_route_explore.contracts import OracleVerdict
from prune_route_explore.crosswords import (
    NEAR_DUP_MAX_SHARED_CELLS,
    NEAR_DUP_MAX_SHARED_CLUES,
    NEAR_DUP_MAX_SHARED_WORDS,
    TOT_PROMPT_INDICES,
    TOT_TEST_INDICES,
    CrosswordState,
    apply_crossword_action_and_check,
    build_crossword_splits,
    evaluate_crossword_state,
    load_crossword_puzzles,
    measure_puzzle_overlap,
    serialize_crossword_branch_state,
)


def test_load_crossword_puzzles_full_dataset() -> None:
    puzzles = load_crossword_puzzles()
    assert len(puzzles) == 156
    for idx, p in enumerate(puzzles):
        assert p.index == idx
        assert len(p.clues) == 10
        assert len(p.board_gt) == 25
        assert len(p.words_gt) == 10
        assert all(len(w) == 5 and w.isalpha() and w.isupper() for w in p.words_gt)


def test_crossword_splits_enforce_zero_exact_and_near_duplicate_leakage() -> None:
    puzzles = load_crossword_puzzles()
    split_a = build_crossword_splits(puzzles)
    split_b = build_crossword_splits(puzzles)

    assert [p.puzzle_id for p in split_a.train] == [p.puzzle_id for p in split_b.train]
    assert [p.puzzle_id for p in split_a.cal] == [p.puzzle_id for p in split_b.cal]
    assert [p.puzzle_id for p in split_a.test] == [p.puzzle_id for p in split_b.test]
    assert [e.puzzle_id for e in split_a.excluded] == [e.puzzle_id for e in split_b.excluded]

    assert [p.index for p in split_a.test] == list(TOT_TEST_INDICES)
    assert len(split_a.test) == 20
    assert len(split_a.train) > 0
    assert len(split_a.cal) > 0

    excluded_indices = {e.index for e in split_a.excluded}
    assert set(TOT_PROMPT_INDICES).issubset(excluded_indices)

    train_idx = {p.index for p in split_a.train}
    cal_idx = {p.index for p in split_a.cal}
    test_idx = {p.index for p in split_a.test}
    assert train_idx.isdisjoint(cal_idx)
    assert train_idx.isdisjoint(test_idx)
    assert train_idx.isdisjoint(excluded_indices)
    assert cal_idx.isdisjoint(test_idx)
    assert cal_idx.isdisjoint(excluded_indices)
    assert test_idx.isdisjoint(excluded_indices)
    assert len(train_idx) + len(cal_idx) + len(test_idx) + len(excluded_indices) == 156

    # Verify zero exact or near-duplicate overlap between (train U cal) and (test U prompt).
    by_idx = {p.index: p for p in puzzles}
    refs = [by_idx[i] for i in (*TOT_TEST_INDICES, *TOT_PROMPT_INDICES)]
    for candidate in (*split_a.train, *split_a.cal):
        for ref in refs:
            shared_w, shared_c, same_cells, same_h1 = measure_puzzle_overlap(candidate, ref)
            assert not same_h1, f"{candidate.puzzle_id} shares h1 with reference {ref.puzzle_id}"
            assert shared_w < NEAR_DUP_MAX_SHARED_WORDS, (
                f"{candidate.puzzle_id} shares {shared_w} words with {ref.puzzle_id}"
            )
            assert shared_c < NEAR_DUP_MAX_SHARED_CLUES, (
                f"{candidate.puzzle_id} shares {shared_c} clues with {ref.puzzle_id}"
            )
            assert same_cells < NEAR_DUP_MAX_SHARED_CELLS, (
                f"{candidate.puzzle_id} shares {same_cells}/25 cells with {ref.puzzle_id}"
            )

    # Verify train and cal share no near-duplicate connected components either.
    for tr in split_a.train:
        for cal in split_a.cal:
            shared_w, shared_c, same_cells, same_h1 = measure_puzzle_overlap(tr, cal)
            assert not same_h1
            assert shared_w < NEAR_DUP_MAX_SHARED_WORDS
            assert shared_c < NEAR_DUP_MAX_SHARED_CLUES
            assert same_cells < NEAR_DUP_MAX_SHARED_CELLS


def test_crossword_exact_partial_grid_oracle_transitions() -> None:
    puzzle = load_crossword_puzzles()[0]
    gt_words = puzzle.words_gt  # h1..h5, v1..v5

    empty = CrosswordState.empty()
    res0 = evaluate_crossword_state(puzzle, empty)
    assert res0.verdict == OracleVerdict.VIABLE
    assert res0.is_viable
    assert res0.filled_cells == 0
    assert res0.mismatched_cells == 0

    # Fill correct h1.
    res1 = apply_crossword_action_and_check(puzzle, empty, f"h1. {gt_words[0].lower()}")
    assert res1.verdict == OracleVerdict.VIABLE
    assert res1.is_viable
    assert res1.filled_cells == 5
    assert res1.mismatched_cells == 0
    assert res1.r_letter == 5 / 25
    assert res1.r_word == 1 / 10
    assert not res1.overwrote_existing_letter

    # Fill crossing correct v1 (intersects h1[0] with identical letter -> NOT an overwrite).
    res2 = apply_crossword_action_and_check(puzzle, res1.state, f"v1. {gt_words[5].lower()}")
    assert res2.verdict == OracleVerdict.VIABLE
    assert res2.is_viable
    assert res2.filled_cells == 9
    assert res2.mismatched_cells == 0
    assert res2.r_word == 2 / 10
    assert not res2.overwrote_existing_letter

    # Fill wrong word on h2 -> DEAD due to ground-truth mismatch.
    wrong_h2 = "ZZZZZ" if gt_words[1] != "ZZZZZ" else "XXXXX"
    res_wrong = apply_crossword_action_and_check(puzzle, res1.state, f"h2. {wrong_h2.lower()}")
    assert res_wrong.verdict == OracleVerdict.DEAD
    assert not res_wrong.is_viable
    assert res_wrong.mismatched_cells > 0
    assert res_wrong.reason == "ground_truth_letter_mismatch"

    # Conflicting overwrite on v1 (different letter at cell 0) -> DEAD and slot h1 marked changed (status 2).
    bad_first_letter = "Z" if gt_words[5][0] != "Z" else "Q"
    conflict_v1 = bad_first_letter + gt_words[5][1:]
    res_conflict = apply_crossword_action_and_check(puzzle, res1.state, f"v1. {conflict_v1.lower()}")
    assert res_conflict.verdict == OracleVerdict.DEAD
    assert not res_conflict.is_viable
    assert res_conflict.overwrote_existing_letter
    assert res_conflict.state.slot_status[0] == 2

    # Malformed actions are DEAD without mutating state.
    res_bad = apply_crossword_action_and_check(puzzle, res1.state, "h9. apple")
    assert res_bad.verdict == OracleVerdict.DEAD
    assert res_bad.reason == "malformed_action_format"
    assert res_bad.state == res1.state

    # Fill all 5 ground-truth horizontal rows -> SOLVED.
    curr = CrosswordState.empty()
    for i in range(5):
        step_res = apply_crossword_action_and_check(puzzle, curr, f"h{i + 1}. {gt_words[i].lower()}")
        curr = step_res.state
        if i < 4:
            assert step_res.verdict == OracleVerdict.VIABLE
        else:
            assert step_res.verdict == OracleVerdict.SOLVED
            assert step_res.is_viable
            assert step_res.r_letter == 1.0
            assert step_res.r_word == 1.0
            assert step_res.r_game


def test_serialize_crossword_branch_state_is_deterministic() -> None:
    puzzle = load_crossword_puzzles()[5]
    state = CrosswordState.empty()
    payload = serialize_crossword_branch_state(puzzle, state=state, candidate_action="  H1. AREFY ")
    assert payload["puzzle_id"] == "cw_005"
    assert payload["board"] == "_" * 25
    assert payload["candidate_action"] == "h1. arefy"
