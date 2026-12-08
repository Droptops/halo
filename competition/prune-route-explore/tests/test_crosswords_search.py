"""Unit tests for the live 5x5 Mini Crosswords Diffusion DFS runner."""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from prune_route_explore.contracts import PruneDecision  # noqa: E402
from prune_route_explore.crosswords import (  # noqa: E402
    CrosswordState,
    build_crossword_splits,
    load_crossword_puzzles,
)
from prune_route_explore.ledger import AppendOnlyLedger, require_valid_ledger  # noqa: E402

from scripts.run_crosswords_search import (  # noqa: E402
    parse_crossword_actions,
    run_crosswords_dfs_condition,
)
from scripts.run_tier1_search import GenerationResult  # noqa: E402


class _MockCrosswordExplorer:
    """Deterministic mock explorer emitting both true and wrong 5-letter moves."""

    def __init__(self, target_words: tuple[str, ...]) -> None:
        self.decoding_mode = "diffusion"
        self.target_words = target_words
        self.calls = 0

    def generate(self, prompt: str, *, max_new_tokens: int = 160, seed: int = 42, temperature: float = 0.7) -> GenerationResult:
        _ = (prompt, max_new_tokens, seed, temperature)
        self.calls += 1
        row_idx = min(4, self.calls - 1)
        gt = self.target_words[row_idx].lower()
        # Emit two decoy words first and the ground-truth word third so pruning + ranking matters.
        text = f"h{row_idx + 1}. zzzzz\nh{row_idx + 1}. qqqqq\nh{row_idx + 1}. {gt}\n"
        return GenerationResult(text=text, emitted_tokens=32, denoising_passes=6, latency_ms=12.0)


class _MockOracleAlignedPruner:
    """Mock pruner that scores ground-truth words KEEP and decoys KILL."""

    def __init__(self, target_words: tuple[str, ...]) -> None:
        self.name = "mock_nemotron_pruner"
        self.kill_threshold = 0.60
        self.gt_set = {w.lower() for w in target_words}

    def score_batch(
        self, system_prompts: list[str], user_prompts: list[str]
    ) -> list[tuple[PruneDecision, dict[str, float], int, float]]:
        _ = system_prompts
        out = []
        for up in user_prompts:
            cand_line = [ln for ln in up.splitlines() if ln.startswith("Candidate move:")][0]
            word = cand_line.split(".")[-1].strip().lower()
            if word in self.gt_set:
                out.append((PruneDecision.KEEP, {"KEEP": 0.92, "KILL": 0.05, "UNSURE": 0.03}, 180, 14.0))
            else:
                out.append((PruneDecision.KILL, {"KEEP": 0.04, "KILL": 0.93, "UNSURE": 0.03}, 180, 14.0))
        return out


def test_parse_crossword_actions_extracts_and_deduplicates() -> None:
    raw = "h1. APPLE\nh1. apple\nv2: crane\ninvalid line\nh3 = 12345\nv5-stone"
    parsed = parse_crossword_actions(raw, CrosswordState.empty())
    assert parsed == ["h1. apple", "v2. crane", "v5. stone"]


def test_crosswords_dfs_pruning_solves_and_passes_dice_audit(tmp_path: Path) -> None:
    splits = build_crossword_splits(load_crossword_puzzles())
    puzzle = splits.test[0]

    # Condition G: Unpruned + shadow
    g_ledger = AppendOnlyLedger(tmp_path / "cw_g.jsonl")
    g_explorer = _MockCrosswordExplorer(puzzle.words_gt)
    pruner = _MockOracleAlignedPruner(puzzle.words_gt)
    g_res = run_crosswords_dfs_condition(
        condition="G",
        puzzles=[puzzle],
        explorer=g_explorer,
        pruner=None,
        shadow_pruners=[pruner],
        ledger=g_ledger,
        seed=42,
        step_limit=8,
        max_per_state=3,
    )
    require_valid_ledger(g_ledger.read_all())
    assert g_res["n_puzzles"] == 1
    assert g_res["mean_explorer_steps"] == 8.0

    # Condition H: Pruned DFS kills decoys and solves exact 5x5 grid in 5 steps!
    h_ledger = AppendOnlyLedger(tmp_path / "cw_h.jsonl")
    h_explorer = _MockCrosswordExplorer(puzzle.words_gt)
    h_res = run_crosswords_dfs_condition(
        condition="H",
        puzzles=[puzzle],
        explorer=h_explorer,
        pruner=pruner,
        shadow_pruners=[],
        ledger=h_ledger,
        seed=42,
        step_limit=8,
        max_per_state=3,
    )
    require_valid_ledger(h_ledger.read_all())
    assert h_res["n_solved"] == 1
    assert h_res["mean_best_r_letter"] == 1.0
    assert h_res["mean_best_r_word"] == 1.0
    assert h_res["total_explorer_tokens"] < g_res["total_explorer_tokens"]
