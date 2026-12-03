"""Tier-1 5x5 Mini Crosswords loader, leakage-free splits, and exact partial-grid oracle."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from prune_route_explore.contracts import OracleVerdict

GRID_SIZE = 5
CELL_COUNT = GRID_SIZE * GRID_SIZE
SLOT_COUNT = 10
EMPTY_CELL = "_"

TOT_TEST_INDICES: tuple[int, ...] = tuple(range(0, 100, 5))
TOT_PROMPT_INDICES: tuple[int, ...] = (100, 105, 110, 115, 120)

DEFAULT_SPLIT_SEED = 20261119
DEFAULT_TRAIN_FRACTION = 0.80
NEAR_DUP_MAX_SHARED_WORDS = 2
NEAR_DUP_MAX_SHARED_CLUES = 2
NEAR_DUP_MAX_SHARED_CELLS = 12

SplitName = Literal["train", "cal", "test", "excluded"]

_ACTION_PATTERN = re.compile(r"^\s*(?P<slot>[hvHV][1-5])\s*\.\s*(?P<word>[a-zA-Z]{5})\s*$")


@dataclass(frozen=True, slots=True)
class CrosswordPuzzle:
    """Single 5x5 Mini Crossword puzzle from the GooBix / Tree of Thoughts dataset."""

    puzzle_id: str
    index: int
    clues: tuple[str, ...]
    board_gt: tuple[str, ...]

    @property
    def h1_word(self) -> str:
        """Return the first horizontal 5-letter answer word (family key in mini0505.json)."""
        return "".join(self.board_gt[:GRID_SIZE])

    @property
    def words_gt(self) -> tuple[str, ...]:
        """Return the 10 ground-truth words ordered h1..h5, v1..v5."""
        return extract_words(self.board_gt)

    def render_clues(self) -> str:
        """Render the 10 clues in Tree of Thoughts format."""
        lines = [f"h{i + 1}. {self.clues[i]}" for i in range(GRID_SIZE)]
        lines.extend(f"v{i + 1}. {self.clues[GRID_SIZE + i]}" for i in range(GRID_SIZE))
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class CrosswordExclusion:
    """Audit record documenting why a puzzle was excluded from train/cal."""

    puzzle_id: str
    index: int
    reason: str
    matched_reference_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CrosswordSplit:
    """Disjoint, near-duplicate-free train, cal, test, and excluded puzzle partitions."""

    train: tuple[CrosswordPuzzle, ...]
    cal: tuple[CrosswordPuzzle, ...]
    test: tuple[CrosswordPuzzle, ...]
    excluded: tuple[CrosswordExclusion, ...]
    seed: int
    train_fraction: float

    def get(self, split: Literal["train", "cal", "test"]) -> tuple[CrosswordPuzzle, ...]:
        """Return puzzles for the named active split."""
        if split == "train":
            return self.train
        if split == "cal":
            return self.cal
        if split == "test":
            return self.test
        raise ValueError(f"Unknown split {split!r}; expected 'train', 'cal', or 'test'.")


@dataclass(frozen=True, slots=True)
class CrosswordState:
    """Immutable search state for a 5x5 Mini Crossword DFS branch."""

    board: tuple[str, ...]
    slot_status: tuple[int, ...]  # 0: unfilled, 1: filled, 2: filled then overwritten
    steps: int
    action_history: tuple[str, ...] = ()

    @classmethod
    def empty(cls) -> CrosswordState:
        """Construct the initial empty 5x5 grid."""
        return cls(
            board=(EMPTY_CELL,) * CELL_COUNT,
            slot_status=(0,) * SLOT_COUNT,
            steps=0,
            action_history=(),
        )

    @property
    def words(self) -> tuple[str, ...]:
        """Return current 10 slot strings ordered h1..h5, v1..v5."""
        return extract_words(self.board)

    def render_board(self) -> str:
        """Render the 5x5 grid as five 5-character lines."""
        return "\n".join(
            "".join(self.board[row * GRID_SIZE : (row + 1) * GRID_SIZE]) for row in range(GRID_SIZE)
        )


@dataclass(frozen=True, slots=True)
class CrosswordOracleResult:
    """Exact partial-grid viability and scoring result for a 5x5 Mini Crossword branch."""

    verdict: OracleVerdict
    is_viable: bool
    state: CrosswordState
    reason: str
    filled_cells: int
    mismatched_cells: int
    r_letter: float
    r_word: float
    r_game: bool
    overwrote_existing_letter: bool


def default_crosswords_path() -> Path:
    """Return the bundled mini0505.json path relative to this package."""
    return Path(__file__).resolve().parent.parent / "data" / "raw" / "mini0505.json"


def extract_words(board: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Extract the 10 five-letter strings (h1..h5, v1..v5) from a 25-cell board."""
    if len(board) != CELL_COUNT:
        raise ValueError(f"Expected 25-cell board, got length {len(board)}.")
    horizontals = ["".join(board[r * GRID_SIZE : (r + 1) * GRID_SIZE]) for r in range(GRID_SIZE)]
    verticals = ["".join(board[c::GRID_SIZE]) for c in range(GRID_SIZE)]
    return tuple(horizontals + verticals)


def load_crossword_puzzles(json_path: Path | None = None) -> tuple[CrosswordPuzzle, ...]:
    """Load all 156 5x5 Mini Crosswords puzzles from GooBix / ToT mini0505.json."""
    path = json_path if json_path is not None else default_crosswords_path()
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    puzzles: list[CrosswordPuzzle] = []
    for idx, entry in enumerate(raw_items):
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError(f"Crossword entry {idx} malformed: expected [clues, board].")
        clues_raw, board_raw = entry
        if len(clues_raw) != SLOT_COUNT or len(board_raw) != CELL_COUNT:
            raise ValueError(
                f"Crossword entry {idx} expected {SLOT_COUNT} clues and {CELL_COUNT} cells, "
                f"got {len(clues_raw)} and {len(board_raw)}."
            )
        clues = tuple(str(c).strip() for c in clues_raw)
        board = tuple(str(ch).strip().upper() for ch in board_raw)
        if any(len(ch) != 1 or not ch.isalpha() for ch in board):
            raise ValueError(f"Crossword entry {idx} contains invalid cell characters.")
        puzzles.append(
            CrosswordPuzzle(
                puzzle_id=f"cw_{idx:03d}",
                index=idx,
                clues=clues,
                board_gt=board,
            )
        )
    if not puzzles:
        raise ValueError(f"No crossword puzzles loaded from {path}.")
    return tuple(puzzles)


def measure_puzzle_overlap(a: CrosswordPuzzle, b: CrosswordPuzzle) -> tuple[int, int, int, bool]:
    """Return (shared_words, shared_clues, matching_cells, same_h1) between two puzzles."""
    shared_words = len(set(a.words_gt) & set(b.words_gt))
    shared_clues = len(set(a.clues) & set(b.clues))
    matching_cells = sum(ch_a == ch_b for ch_a, ch_b in zip(a.board_gt, b.board_gt, strict=True))
    same_h1 = a.h1_word == b.h1_word
    return shared_words, shared_clues, matching_cells, same_h1


def _connected_components(puzzles: list[CrosswordPuzzle]) -> list[list[CrosswordPuzzle]]:
    """Group puzzles into near-duplicate connected components for leakage-free train/cal splitting."""
    adjacency: dict[int, set[int]] = defaultdict(set)
    for i, p_i in enumerate(puzzles):
        adjacency[i]
        for j in range(i + 1, len(puzzles)):
            shared_w, shared_c, same_cells, same_h1 = measure_puzzle_overlap(p_i, puzzles[j])
            if (
                same_h1
                or shared_w >= NEAR_DUP_MAX_SHARED_WORDS
                or shared_c >= NEAR_DUP_MAX_SHARED_CLUES
                or same_cells >= NEAR_DUP_MAX_SHARED_CELLS
            ):
                adjacency[i].add(j)
                adjacency[j].add(i)

    visited: set[int] = set()
    components: list[list[CrosswordPuzzle]] = []
    for start in range(len(puzzles)):
        if start in visited:
            continue
        stack = [start]
        comp_indices: list[int] = []
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            comp_indices.append(node)
            stack.extend(adjacency[node] - visited)
        comp_indices.sort()
        components.append([puzzles[idx] for idx in comp_indices])
    return components


def build_crossword_splits(
    puzzles: tuple[CrosswordPuzzle, ...] | None = None,
    *,
    seed: int = DEFAULT_SPLIT_SEED,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
) -> CrosswordSplit:
    """Build strict zero-leakage splits for 5x5 Mini Crosswords.

    - test: ToT's exact 20 games (indices 0, 5, 10, ..., 95).
    - excluded: ToT's 5 prompt games (100, 105, 110, 115, 120) plus any non-test
      puzzle sharing an h1 family, >=2 words, >=2 clues, or >=12/25 matching cells
      with any test or prompt puzzle.
    - train / cal: remaining clean puzzles grouped by near-duplicate connected
      components and split deterministically close to 80/20 so train and cal
      share no near-duplicate families either.
    """
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"train_fraction must lie in (0, 1), got {train_fraction}.")
    all_puzzles = puzzles if puzzles is not None else load_crossword_puzzles()
    by_index = {p.index: p for p in all_puzzles}

    test_set = set(TOT_TEST_INDICES)
    prompt_set = set(TOT_PROMPT_INDICES)
    test_puzzles = tuple(by_index[idx] for idx in TOT_TEST_INDICES if idx in by_index)
    reference_puzzles = tuple(by_index[idx] for idx in sorted(test_set | prompt_set) if idx in by_index)

    excluded_list: list[CrosswordExclusion] = []
    clean_pool: list[CrosswordPuzzle] = []

    for puzzle in all_puzzles:
        if puzzle.index in test_set:
            continue
        if puzzle.index in prompt_set:
            excluded_list.append(
                CrosswordExclusion(
                    puzzle_id=puzzle.puzzle_id,
                    index=puzzle.index,
                    reason="tot_fewshot_prompt_game",
                    matched_reference_indices=(puzzle.index,),
                )
            )
            continue

        matched_refs: list[int] = []
        reasons: set[str] = set()
        for ref in reference_puzzles:
            shared_w, shared_c, same_cells, same_h1 = measure_puzzle_overlap(puzzle, ref)
            if same_h1:
                reasons.add("same_h1_family")
            if shared_w >= NEAR_DUP_MAX_SHARED_WORDS:
                reasons.add("shared_words_gte_2")
            if shared_c >= NEAR_DUP_MAX_SHARED_CLUES:
                reasons.add("shared_clues_gte_2")
            if same_cells >= NEAR_DUP_MAX_SHARED_CELLS:
                reasons.add("shared_cells_gte_12")
            if (
                same_h1
                or shared_w >= NEAR_DUP_MAX_SHARED_WORDS
                or shared_c >= NEAR_DUP_MAX_SHARED_CLUES
                or same_cells >= NEAR_DUP_MAX_SHARED_CELLS
            ):
                matched_refs.append(ref.index)

        if matched_refs:
            excluded_list.append(
                CrosswordExclusion(
                    puzzle_id=puzzle.puzzle_id,
                    index=puzzle.index,
                    reason="+".join(sorted(reasons)),
                    matched_reference_indices=tuple(sorted(matched_refs)),
                )
            )
        else:
            clean_pool.append(puzzle)

    components = _connected_components(clean_pool)
    rng = random.Random(seed)
    rng.shuffle(components)

    target_train_count = round(len(clean_pool) * train_fraction)
    train_list: list[CrosswordPuzzle] = []
    cal_list: list[CrosswordPuzzle] = []
    for comp in components:
        if not train_list or len(train_list) + len(comp) <= target_train_count:
            train_list.extend(comp)
        else:
            cal_list.extend(comp)

    if not cal_list and len(components) >= 2:
        last_comp = components[-1]
        last_ids = {p.index for p in last_comp}
        train_list = [p for p in train_list if p.index not in last_ids]
        cal_list = list(last_comp)

    train_list.sort(key=lambda p: p.index)
    cal_list.sort(key=lambda p: p.index)
    excluded_list.sort(key=lambda e: e.index)

    return CrosswordSplit(
        train=tuple(train_list),
        cal=tuple(cal_list),
        test=test_puzzles,
        excluded=tuple(excluded_list),
        seed=seed,
        train_fraction=train_fraction,
    )


def evaluate_crossword_state(
    puzzle: CrosswordPuzzle,
    state: CrosswordState,
    *,
    overwrote_existing_letter: bool = False,
) -> CrosswordOracleResult:
    """Evaluate a partial 5x5 crossword board against the exact ground-truth grid.

    A partial board is VIABLE iff every currently filled cell matches the exact
    ground-truth answer at that coordinate (and SOLVED when all 25 cells match).
    """
    filled_cells = sum(ch != EMPTY_CELL for ch in state.board)
    mismatched_cells = sum(
        ch != EMPTY_CELL and ch != gt for ch, gt in zip(state.board, puzzle.board_gt, strict=True)
    )
    correct_cells = sum(ch == gt for ch, gt in zip(state.board, puzzle.board_gt, strict=True))
    correct_words = sum(w == gt_w for w, gt_w in zip(state.words, puzzle.words_gt, strict=True))
    r_letter = correct_cells / CELL_COUNT
    r_word = correct_words / SLOT_COUNT
    r_game = state.board == puzzle.board_gt

    if r_game:
        return CrosswordOracleResult(
            verdict=OracleVerdict.SOLVED,
            is_viable=True,
            state=state,
            reason="solved_exact_grid",
            filled_cells=filled_cells,
            mismatched_cells=0,
            r_letter=1.0,
            r_word=1.0,
            r_game=True,
            overwrote_existing_letter=overwrote_existing_letter,
        )

    if mismatched_cells == 0:
        return CrosswordOracleResult(
            verdict=OracleVerdict.VIABLE,
            is_viable=True,
            state=state,
            reason="consistent_partial_grid",
            filled_cells=filled_cells,
            mismatched_cells=0,
            r_letter=r_letter,
            r_word=r_word,
            r_game=False,
            overwrote_existing_letter=overwrote_existing_letter,
        )

    return CrosswordOracleResult(
        verdict=OracleVerdict.DEAD,
        is_viable=False,
        state=state,
        reason="ground_truth_letter_mismatch",
        filled_cells=filled_cells,
        mismatched_cells=mismatched_cells,
        r_letter=r_letter,
        r_word=r_word,
        r_game=False,
        overwrote_existing_letter=overwrote_existing_letter,
    )


def apply_crossword_action_and_check(
    puzzle: CrosswordPuzzle,
    state: CrosswordState,
    action: str,
    *,
    reject_overwrites: bool = True,
) -> CrosswordOracleResult:
    """Apply one word-fill action ('h1. apple') and score the resulting branch with the exact oracle."""
    last_line = action.strip().splitlines()[-1] if action.strip() else ""
    match = _ACTION_PATTERN.match(last_line)
    if match is None:
        base_eval = evaluate_crossword_state(puzzle, state)
        return CrosswordOracleResult(
            verdict=OracleVerdict.DEAD,
            is_viable=False,
            state=state,
            reason="malformed_action_format",
            filled_cells=base_eval.filled_cells,
            mismatched_cells=base_eval.mismatched_cells,
            r_letter=base_eval.r_letter,
            r_word=base_eval.r_word,
            r_game=False,
            overwrote_existing_letter=False,
        )

    slot_name = match.group("slot").lower()
    word = match.group("word").upper()
    slot_num = int(slot_name[1]) - 1
    is_horizontal = slot_name[0] == "h"

    new_board = list(state.board)
    old_words = state.words
    overwrote = False

    if is_horizontal:
        slot_idx = slot_num
        for col in range(GRID_SIZE):
            cell_idx = slot_num * GRID_SIZE + col
            if new_board[cell_idx] != EMPTY_CELL and new_board[cell_idx] != word[col]:
                overwrote = True
            new_board[cell_idx] = word[col]
    else:
        slot_idx = GRID_SIZE + slot_num
        for row in range(GRID_SIZE):
            cell_idx = row * GRID_SIZE + slot_num
            if new_board[cell_idx] != EMPTY_CELL and new_board[cell_idx] != word[row]:
                overwrote = True
            new_board[cell_idx] = word[row]

    new_board_tuple = tuple(new_board)
    new_words = extract_words(new_board_tuple)
    new_status = list(state.slot_status)
    for i, (old_w, new_w) in enumerate(zip(old_words, new_words, strict=True)):
        if any(old_ch != new_ch and old_ch != EMPTY_CELL for old_ch, new_ch in zip(old_w, new_w, strict=True)):
            new_status[i] = 2
    new_status[slot_idx] = 1

    next_state = CrosswordState(
        board=new_board_tuple,
        slot_status=tuple(new_status),
        steps=state.steps + 1,
        action_history=(*state.action_history, f"{slot_name}. {word.lower()}"),
    )

    result = evaluate_crossword_state(puzzle, next_state, overwrote_existing_letter=overwrote)
    if reject_overwrites and overwrote and not result.r_game:
        return CrosswordOracleResult(
            verdict=OracleVerdict.DEAD,
            is_viable=False,
            state=next_state,
            reason="overwrote_existing_letter",
            filled_cells=result.filled_cells,
            mismatched_cells=result.mismatched_cells,
            r_letter=result.r_letter,
            r_word=result.r_word,
            r_game=False,
            overwrote_existing_letter=True,
        )
    return result


def serialize_crossword_branch_state(
    puzzle: CrosswordPuzzle,
    *,
    state: CrosswordState,
    candidate_action: str,
) -> dict[str, object]:
    """Build a canonical JSON-serializable state payload for DICE seam hashing."""
    return {
        "task": "mini_crosswords",
        "puzzle_id": puzzle.puzzle_id,
        "clues": list(puzzle.clues),
        "board": "".join(state.board),
        "slot_status": list(state.slot_status),
        "steps": state.steps,
        "action_history": list(state.action_history),
        "candidate_action": candidate_action.strip().lower(),
    }
