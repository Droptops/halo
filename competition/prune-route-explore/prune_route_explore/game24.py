"""Tier-1 Game of 24 dataset loader, zero-leakage splits, and exact Fraction oracle."""

from __future__ import annotations

import ast
import csv
import functools
import random
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

from prune_route_explore.contracts import OracleVerdict

TARGET_VALUE = Fraction(24)
TOT_TEST_RANK_START = 901
TOT_TEST_RANK_END = 1000
DEFAULT_SPLIT_SEED = 20261119
DEFAULT_TRAIN_FRACTION = 0.80

SplitName = Literal["train", "cal", "test"]

_NUM_TOKEN = r"\(?-?\d+(?:/\d+|\.\d+)?\)?"
_STEP_PATTERN = re.compile(
    rf"^\s*(?P<lhs>{_NUM_TOKEN})\s*(?P<op>[+\-*/])\s*(?P<rhs>{_NUM_TOKEN})\s*=\s*(?P<res>{_NUM_TOKEN})"
    r"(?:\s*\(left:\s*(?P<left>[^)]+)\))?\s*$"
)
_STRICT_NUMBER_PATTERN = re.compile(r"^-?\d+(?:/\d+|\.\d+)?$")
_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)


@dataclass(frozen=True, slots=True)
class Game24Puzzle:
    """Single Game of 24 instance from the 4nums.com / Tree of Thoughts dataset."""

    puzzle_id: str
    rank: int
    numbers: tuple[int, int, int, int]
    raw_puzzle: str
    amt_seconds: float | None
    solved_rate: str

    def initial_fractions(self) -> tuple[Fraction, ...]:
        """Return canonical sorted exact Fractions for the starting numbers."""
        return canonicalize_numbers(self.numbers)


@dataclass(frozen=True, slots=True)
class Game24Split:
    """Disjoint train, calibration, and Tree-of-Thoughts test splits."""

    train: tuple[Game24Puzzle, ...]
    cal: tuple[Game24Puzzle, ...]
    test: tuple[Game24Puzzle, ...]
    seed: int
    train_fraction: float

    def get(self, split: SplitName) -> tuple[Game24Puzzle, ...]:
        """Return puzzles for the named split."""
        if split == "train":
            return self.train
        if split == "cal":
            return self.cal
        if split == "test":
            return self.test
        raise ValueError(f"Unknown split {split!r}; expected 'train', 'cal', or 'test'.")


@dataclass(frozen=True, slots=True)
class Game24OracleResult:
    """Exact reachability assessment for a Game of 24 branch state."""

    verdict: OracleVerdict
    is_viable: bool
    remaining: tuple[Fraction, ...]
    reason: str
    witness_expression: str | None = None


def default_game24_path() -> Path:
    """Return the bundled 24.csv path relative to this package."""
    return Path(__file__).resolve().parent.parent / "data" / "raw" / "24.csv"


def canonicalize_numbers(numbers: tuple[int | Fraction, ...] | list[int | Fraction]) -> tuple[Fraction, ...]:
    """Convert numbers to exact Fractions sorted in ascending canonical order."""
    return tuple(sorted(Fraction(n) for n in numbers))


def format_fraction(value: Fraction) -> str:
    """Format an exact Fraction cleanly (integer when denominator is 1)."""
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def parse_fraction_token(token: str) -> Fraction:
    """Parse an integer, exact 'p/q' rational, or exact terminating decimal string into a Fraction."""
    cleaned = token.strip()
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = cleaned[1:-1].strip()
    if not _STRICT_NUMBER_PATTERN.match(cleaned):
        raise ValueError(f"Invalid exact numeric token {token!r}.")
    return Fraction(cleaned)


def load_game24_puzzles(csv_path: Path | None = None) -> tuple[Game24Puzzle, ...]:
    """Load all 1,362 Game of 24 puzzles from the 4nums.com / ToT CSV."""
    path = csv_path if csv_path is not None else default_game24_path()
    puzzles: list[Game24Puzzle] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rank = int(row["Rank"].strip())
            raw_puzzle = row["Puzzles"].strip()
            parts = [int(tok) for tok in raw_puzzle.split()]
            if len(parts) != 4:
                raise ValueError(f"Game of 24 rank {rank} expected 4 integers, got {parts!r}.")
            amt_str = row.get("AMT (s)", "").strip()
            amt_seconds = float(amt_str) if amt_str else None
            puzzles.append(
                Game24Puzzle(
                    puzzle_id=f"g24_{rank:04d}",
                    rank=rank,
                    numbers=(parts[0], parts[1], parts[2], parts[3]),
                    raw_puzzle=raw_puzzle,
                    amt_seconds=amt_seconds,
                    solved_rate=row.get("Solved rate", "").strip(),
                )
            )
    if not puzzles:
        raise ValueError(f"No Game of 24 puzzles loaded from {path}.")
    return tuple(puzzles)


def build_game24_splits(
    puzzles: tuple[Game24Puzzle, ...] | None = None,
    *,
    seed: int = DEFAULT_SPLIT_SEED,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
) -> Game24Split:
    """Partition Game of 24 into ToT test (ranks 901-1000) and seeded 80/20 train/cal."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"train_fraction must lie in (0, 1), got {train_fraction}.")
    all_puzzles = puzzles if puzzles is not None else load_game24_puzzles()

    test_list = [p for p in all_puzzles if TOT_TEST_RANK_START <= p.rank <= TOT_TEST_RANK_END]
    pool = [p for p in all_puzzles if not (TOT_TEST_RANK_START <= p.rank <= TOT_TEST_RANK_END)]

    rng = random.Random(seed)
    shuffled_pool = list(pool)
    rng.shuffle(shuffled_pool)

    split_idx = int(round(len(shuffled_pool) * train_fraction))
    train_list = sorted(shuffled_pool[:split_idx], key=lambda p: p.rank)
    cal_list = sorted(shuffled_pool[split_idx:], key=lambda p: p.rank)
    test_sorted = sorted(test_list, key=lambda p: p.rank)

    return Game24Split(
        train=tuple(train_list),
        cal=tuple(cal_list),
        test=tuple(test_sorted),
        seed=seed,
        train_fraction=train_fraction,
    )


@functools.lru_cache(maxsize=262_144)
def _is_target_reachable_cached(state: tuple[Fraction, ...], target: Fraction) -> bool:
    """Exact recursive memoized solver over canonical sorted Fraction multisets."""
    n = len(state)
    if n == 0:
        return False
    if n == 1:
        return state[0] == target

    seen_pairs: set[tuple[Fraction, Fraction]] = set()
    for i in range(n):
        a = state[i]
        for j in range(i + 1, n):
            b = state[j]
            pair = (a, b)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            rest = state[:i] + state[i + 1 : j] + state[j + 1 :]
            candidates: list[Fraction] = [a + b, a * b, a - b]
            if a != b:
                candidates.append(b - a)
            if b != 0:
                candidates.append(a / b)
            if a != 0 and a != b:
                candidates.append(b / a)

            for val in candidates:
                next_state = tuple(sorted((*rest, val)))
                if _is_target_reachable_cached(next_state, target):
                    return True
    return False


def is_24_reachable(
    numbers: tuple[int | Fraction, ...] | list[int | Fraction],
    *,
    target: Fraction = TARGET_VALUE,
) -> bool:
    """Return True iff target (default 24) is exactly reachable using +, -, *, /."""
    canonical = canonicalize_numbers(numbers)
    return _is_target_reachable_cached(canonical, Fraction(target))


def find_24_solution(
    numbers: tuple[int | Fraction, ...] | list[int | Fraction],
    *,
    target: Fraction = TARGET_VALUE,
) -> str | None:
    """Return one exact arithmetic expression reaching target, or None if unreachable."""
    items = tuple((Fraction(n), format_fraction(Fraction(n))) for n in numbers)
    if not items:
        return None

    target_frac = Fraction(target)
    visited_dead: set[tuple[Fraction, ...]] = set()

    def _search(curr: tuple[tuple[Fraction, str], ...]) -> str | None:
        if len(curr) == 1:
            return curr[0][1] if curr[0][0] == target_frac else None

        key = tuple(sorted(v for v, _ in curr))
        if key in visited_dead:
            return None

        n = len(curr)
        seen_pairs: set[tuple[Fraction, Fraction]] = set()
        for i in range(n):
            a_val, a_expr = curr[i]
            for j in range(i + 1, n):
                b_val, b_expr = curr[j]
                pair = (a_val, b_val) if a_val <= b_val else (b_val, a_val)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                rest = curr[:i] + curr[i + 1 : j] + curr[j + 1 :]
                next_items: list[tuple[Fraction, str]] = [
                    (a_val + b_val, f"({a_expr} + {b_expr})"),
                    (a_val * b_val, f"({a_expr} * {b_expr})"),
                    (a_val - b_val, f"({a_expr} - {b_expr})"),
                ]
                if a_val != b_val:
                    next_items.append((b_val - a_val, f"({b_expr} - {a_expr})"))
                if b_val != 0:
                    next_items.append((a_val / b_val, f"({a_expr} / {b_expr})"))
                if a_val != 0 and a_val != b_val:
                    next_items.append((b_val / a_val, f"({b_expr} / {a_expr})"))

                for item in next_items:
                    found = _search((*rest, item))
                    if found is not None:
                        return found

        visited_dead.add(key)
        return None

    return _search(items)


def evaluate_game24_state(
    remaining_numbers: tuple[int | Fraction, ...] | list[int | Fraction],
    *,
    include_witness: bool = False,
) -> Game24OracleResult:
    """Evaluate a Game of 24 multiset with the exact Fraction reachability oracle."""
    canonical = canonicalize_numbers(remaining_numbers)
    if len(canonical) == 1 and canonical[0] == TARGET_VALUE:
        return Game24OracleResult(
            verdict=OracleVerdict.SOLVED,
            is_viable=True,
            remaining=canonical,
            reason="solved_exact_24",
            witness_expression="24" if include_witness else None,
        )

    reachable = _is_target_reachable_cached(canonical, TARGET_VALUE)
    if reachable:
        witness = find_24_solution(canonical) if include_witness else None
        return Game24OracleResult(
            verdict=OracleVerdict.VIABLE,
            is_viable=True,
            remaining=canonical,
            reason="reachable_exact_24",
            witness_expression=witness,
        )
    return Game24OracleResult(
        verdict=OracleVerdict.DEAD,
        is_viable=False,
        remaining=canonical,
        reason="unreachable",
        witness_expression=None,
    )


def apply_game24_step_and_check(
    current_numbers: tuple[int | Fraction, ...] | list[int | Fraction],
    step_text: str,
    *,
    include_witness: bool = False,
) -> Game24OracleResult:
    """Validate one explorer step ('a op b = c (left: ...)') and run the exact oracle.

    Catches malformed steps, division by zero, hallucinated operands, arithmetic
    errors, and mismatched '(left: ...)' lists in addition to dead arithmetic states.
    """
    canonical_curr = canonicalize_numbers(current_numbers)
    match = _STEP_PATTERN.match(step_text)
    if match is None:
        return Game24OracleResult(
            verdict=OracleVerdict.DEAD,
            is_viable=False,
            remaining=canonical_curr,
            reason="malformed_step_format",
        )

    try:
        lhs = parse_fraction_token(match.group("lhs"))
        rhs = parse_fraction_token(match.group("rhs"))
        claimed_res = parse_fraction_token(match.group("res"))
    except (ValueError, ZeroDivisionError):
        return Game24OracleResult(
            verdict=OracleVerdict.DEAD,
            is_viable=False,
            remaining=canonical_curr,
            reason="invalid_number_token",
        )

    op = match.group("op")
    if op == "+":
        actual_res = lhs + rhs
    elif op == "-":
        actual_res = lhs - rhs
    elif op == "*":
        actual_res = lhs * rhs
    else:
        if rhs == 0:
            return Game24OracleResult(
                verdict=OracleVerdict.DEAD,
                is_viable=False,
                remaining=canonical_curr,
                reason="division_by_zero",
            )
        actual_res = lhs / rhs

    if actual_res != claimed_res:
        return Game24OracleResult(
            verdict=OracleVerdict.DEAD,
            is_viable=False,
            remaining=canonical_curr,
            reason="arithmetic_mismatch",
        )

    counts = Counter(canonical_curr)
    if counts[lhs] < 1:
        return Game24OracleResult(
            verdict=OracleVerdict.DEAD,
            is_viable=False,
            remaining=canonical_curr,
            reason="hallucinated_lhs_operand",
        )
    counts[lhs] -= 1
    if counts[rhs] < 1:
        return Game24OracleResult(
            verdict=OracleVerdict.DEAD,
            is_viable=False,
            remaining=canonical_curr,
            reason="hallucinated_rhs_operand",
        )
    counts[rhs] -= 1
    counts[actual_res] += 1

    next_numbers: list[Fraction] = []
    for val, cnt in counts.items():
        next_numbers.extend([val] * cnt)
    next_canonical = tuple(sorted(next_numbers))

    claimed_left = match.group("left")
    if claimed_left is not None:
        left_tokens = claimed_left.replace(",", " ").split()
        try:
            parsed_left = tuple(sorted(parse_fraction_token(tok) for tok in left_tokens))
        except (ValueError, ZeroDivisionError):
            return Game24OracleResult(
                verdict=OracleVerdict.DEAD,
                is_viable=False,
                remaining=next_canonical,
                reason="invalid_left_token",
            )
        if parsed_left != next_canonical:
            return Game24OracleResult(
                verdict=OracleVerdict.DEAD,
                is_viable=False,
                remaining=next_canonical,
                reason="claimed_left_mismatch",
            )

    return evaluate_game24_state(next_canonical, include_witness=include_witness)


def _eval_ast_fraction(node: ast.AST, leaves: list[Fraction]) -> Fraction:
    """Safely evaluate a pure arithmetic AST in exact Fractions and collect leaf numbers."""
    if isinstance(node, ast.Expression):
        return _eval_ast_fraction(node.body, leaves)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        val = Fraction(node.value)
        leaves.append(val)
        return val
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_ast_fraction(node.operand, leaves)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_ast_fraction(node.operand, leaves)
    if isinstance(node, ast.BinOp) and isinstance(node.op, _ALLOWED_BINOPS):
        left = _eval_ast_fraction(node.left, leaves)
        right = _eval_ast_fraction(node.right, leaves)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            raise ZeroDivisionError("Division by zero in expression.")
        return left / right
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def verify_game24_expression(
    starting_numbers: tuple[int, int, int, int] | list[int],
    expression_text: str,
    *,
    target: Fraction = TARGET_VALUE,
) -> bool:
    """Verify that a final arithmetic expression uses starting_numbers exactly once and equals 24."""
    cleaned = expression_text.strip()
    if "=" in cleaned:
        cleaned = cleaned.split("=", 1)[0].strip()
    if not cleaned:
        return False
    try:
        tree = ast.parse(cleaned, mode="eval")
        leaves: list[Fraction] = []
        value = _eval_ast_fraction(tree, leaves)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return False
    expected = tuple(sorted(Fraction(n) for n in starting_numbers))
    return tuple(sorted(leaves)) == expected and value == Fraction(target)


def serialize_game24_branch_state(
    puzzle: Game24Puzzle,
    *,
    history_steps: tuple[str, ...] | list[str],
    remaining_numbers: tuple[int | Fraction, ...] | list[int | Fraction],
    candidate_step: str,
) -> dict[str, object]:
    """Build a canonical JSON-serializable state payload for DICE seam hashing."""
    return {
        "task": "game24",
        "puzzle_id": puzzle.puzzle_id,
        "initial_numbers": list(puzzle.numbers),
        "history_steps": list(history_steps),
        "remaining_numbers": [format_fraction(x) for x in canonicalize_numbers(remaining_numbers)],
        "candidate_step": candidate_step.strip(),
    }
