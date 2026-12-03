"""Tests for DICE-hardened append-only JSONL ledger and Layer-2 authority router."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from prune_route_explore.contracts import (
    OracleVerdict,
    Posture,
    PruneDecision,
    RiskLevel,
    RoutePolicy,
    route_branch,
)
from prune_route_explore.ledger import (
    AppendOnlyLedger,
    LedgerIntegrityError,
    build_ledger_record,
    read_ledger_jsonl,
    require_valid_ledger,
    verify_ledger_integrity,
)


def _make_root_and_child_records() -> tuple[object, object]:
    root = build_ledger_record(
        run_id="run_001",
        condition="U",
        task="game24",
        split="cal",
        puzzle_id="g24_0001",
        seed=42,
        branch_id="b_root",
        parent_id=None,
        depth=0,
        state_payload={"remaining": ["1", "1", "4", "6"], "step": "root"},
        question_id="tier1_game24_viability_v1",
        pruner_name="nemotron_base",
        decision=PruneDecision.KEEP,
        probs={"KEEP": 0.85, "KILL": 0.05, "UNSURE": 0.10},
        kill_threshold=0.70,
        posture=Posture.ADVISE,
        shadow_mode=True,
        explorer_tokens=32,
        pruner_input_tokens=180,
        pruner_latency_ms=14.5,
        outcome="expanded",
        oracle_label=OracleVerdict.VIABLE,
        subtree_tokens=120,
    )
    child = build_ledger_record(
        run_id="run_001",
        condition="U",
        task="game24",
        split="cal",
        puzzle_id="g24_0001",
        seed=42,
        branch_id="b_child_1",
        parent_id="b_root",
        depth=1,
        state_payload={"remaining": ["1", "5", "6"], "step": "1 + 4 = 5"},
        question_id="tier1_game24_viability_v1",
        pruner_name="nemotron_base",
        decision=PruneDecision.KILL,
        probs={"KEEP": 0.10, "KILL": 0.82, "UNSURE": 0.08},
        kill_threshold=0.70,
        posture=Posture.ADVISE,
        shadow_mode=True,
        explorer_tokens=28,
        pruner_input_tokens=195,
        pruner_latency_ms=15.0,
        outcome="expanded",
        oracle_label=OracleVerdict.VIABLE,
        subtree_tokens=90,
    )
    return root, child


def test_append_only_ledger_round_trip_passes_audit(tmp_path: Path) -> None:
    ledger_path = tmp_path / "tier1_shadow.jsonl"
    ledger = AppendOnlyLedger(ledger_path)
    root, child = _make_root_and_child_records()

    ledger.append(root)
    ledger.append(child)

    reloaded = read_ledger_jsonl(ledger_path)
    assert len(reloaded) == 2
    assert reloaded[0] == root
    assert reloaded[1] == child

    report = require_valid_ledger(reloaded)
    assert report.ok
    assert report.n_records == 2
    assert report.errors == ()

    # Re-opening existing append-only ledger preserves seen nonces and branches.
    reopened = AppendOnlyLedger(ledger_path)
    with pytest.raises(LedgerIntegrityError, match="Replay rejected"):
        reopened.append(child)


def test_dice_detects_state_alteration_attack() -> None:
    root, _ = _make_root_and_child_records()
    tampered = replace(root, state_payload={"remaining": ["9", "9", "9", "9"], "step": "mutated"})
    report = verify_ledger_integrity([tampered])
    assert not report.ok
    assert any("state alteration detected" in err for err in report.errors)


def test_dice_detects_polarity_inversion_and_prompt_tampering() -> None:
    root, _ = _make_root_and_child_records()
    inverted = replace(root, polarity="KILL_IF_VIABLE")
    report_pol = verify_ledger_integrity([inverted])
    assert not report_pol.ok
    assert any("polarity inversion detected" in err for err in report_pol.errors)

    prompt_tampered = replace(root, question_sha256="0" * 64)
    report_prompt = verify_ledger_integrity([prompt_tampered])
    assert not report_prompt.ok
    assert any("prompt tampering detected" in err for err in report_prompt.errors)


def test_dice_detects_replay_and_seam_tampering() -> None:
    root, child = _make_root_and_child_records()

    # Replay attack: second branch reuses root's request_nonce.
    replayed_child = build_ledger_record(
        run_id="run_001",
        condition="U",
        task="game24",
        split="cal",
        puzzle_id="g24_0001",
        seed=42,
        branch_id="b_child_replay",
        parent_id="b_root",
        depth=1,
        state_payload={"remaining": ["2", "4", "6"], "step": "1 + 1 = 2"},
        question_id="tier1_game24_viability_v1",
        pruner_name="nemotron_base",
        decision=PruneDecision.KEEP,
        probs={"KEEP": 0.90, "KILL": 0.05, "UNSURE": 0.05},
        kill_threshold=0.70,
        posture=Posture.ADVISE,
        request_nonce=root.request_nonce,
    )
    report_replay = verify_ledger_integrity([root, replayed_child])
    assert not report_replay.ok
    assert any("replay detected" in err for err in report_replay.errors)

    # Seam tampering: decision flipped post-hoc without valid seam binding.
    flipped = replace(child, decision=PruneDecision.KEEP.value)
    report_seam = verify_ledger_integrity([root, flipped])
    assert not report_seam.ok
    assert any("seam tampering detected" in err for err in report_seam.errors)


def test_ledger_rejects_causality_and_shadow_invariant_violations(tmp_path: Path) -> None:
    root, child = _make_root_and_child_records()

    # Child before parent violates append-only causality.
    report_order = verify_ledger_integrity([child, root])
    assert not report_order.ok
    assert any("append-only causality violation" in err for err in report_order.errors)

    # AppendOnlyLedger rejects orphan child on append.
    ledger = AppendOnlyLedger(tmp_path / "orphan.jsonl")
    with pytest.raises(LedgerIntegrityError, match="Parent branch_id"):
        ledger.append(child)

    # Shadow mode cannot mark enforced_kill=True.
    bad_shadow = replace(child, shadow_mode=True, enforced_kill=True)
    report_shadow = verify_ledger_integrity([root, bad_shadow])
    assert not report_shadow.ok
    assert any("shadow_mode=True cannot set enforced_kill=True" in err for err in report_shadow.errors)


def test_route_branch_separates_judgment_from_authority() -> None:
    strict_policy = RoutePolicy(
        allow_side_effects=True,
        execute_min_keep_prob=0.80,
        advise_min_keep_prob=0.30,
        defer_on_irreversible=True,
        default_engine="autoregressive",
        fast_engine="diffusion",
        route_fast_min_keep_prob=0.90,
    )

    # High-confidence irreversible action MUST DEFER (Paper Section 3.2).
    res_irrev = route_branch(
        decision=PruneDecision.KEEP,
        p_keep=0.99,
        p_kill=0.005,
        kill_threshold=0.70,
        risk_level=RiskLevel.IRREVERSIBLE_SIDE_EFFECT,
        policy=strict_policy,
    )
    assert res_irrev.posture == Posture.DEFER
    assert res_irrev.engine == "diffusion"

    # Unauthorized action MUST STOP regardless of confidence.
    res_unauth = route_branch(
        decision=PruneDecision.KEEP,
        p_keep=0.99,
        p_kill=0.0,
        kill_threshold=0.70,
        risk_level=RiskLevel.UNAUTHORIZED,
        policy=strict_policy,
    )
    assert res_unauth.posture == Posture.STOP

    # High-confidence reversible side effect gets EXECUTE.
    res_exec = route_branch(
        decision=PruneDecision.KEEP,
        p_keep=0.85,
        p_kill=0.05,
        kill_threshold=0.70,
        risk_level=RiskLevel.REVERSIBLE_SIDE_EFFECT,
        policy=strict_policy,
    )
    assert res_exec.posture == Posture.EXECUTE
    assert res_exec.engine == "autoregressive"

    # Medium-confidence reversible side effect defers to human.
    res_mid = route_branch(
        decision=PruneDecision.UNSURE,
        p_keep=0.50,
        p_kill=0.10,
        kill_threshold=0.70,
        risk_level=RiskLevel.REVERSIBLE_SIDE_EFFECT,
        policy=strict_policy,
    )
    assert res_mid.posture == Posture.DEFER

    # Killed branch stops immediately.
    res_kill = route_branch(
        decision=PruneDecision.KILL,
        p_keep=0.10,
        p_kill=0.80,
        kill_threshold=0.70,
        risk_level=RiskLevel.READ_ONLY,
        policy=strict_policy,
    )
    assert res_kill.posture == Posture.STOP

    # Exhausted budget always stops cleanly.
    res_budget = route_branch(
        decision=PruneDecision.KEEP,
        p_keep=0.99,
        p_kill=0.0,
        kill_threshold=0.70,
        risk_level=RiskLevel.READ_ONLY,
        policy=strict_policy,
        budget_remaining=0,
    )
    assert res_budget.posture == Posture.STOP
