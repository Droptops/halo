"""Append-only JSONL ledger with DICE seam hardening (arXiv:2610.14404)."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prune_route_explore.contracts import PRUNE_CHOICES, OracleVerdict, Posture, PruneDecision

LEDGER_SCHEMA_VERSION = 1
PROB_SUM_TOLERANCE = 1e-6


class LedgerIntegrityError(ValueError):
    """Raised when a ledger record or file fails DICE seam or append-only integrity checks."""


@dataclass(frozen=True, slots=True)
class QuestionSpec:
    """Frozen pruner question definition binding ID, polarity, prompt, and typed choices."""

    question_id: str
    polarity: str
    prompt_template: str
    choices: tuple[str, str, str] = PRUNE_CHOICES

    def to_canonical_dict(self) -> dict[str, object]:
        """Serialize the question specification for deterministic hashing."""
        return {
            "question_id": self.question_id,
            "polarity": self.polarity,
            "prompt_template": self.prompt_template,
            "choices": list(self.choices),
        }

    def sha256(self) -> str:
        """Return SHA-256 hex digest of this frozen question spec."""
        return compute_payload_sha256(self.to_canonical_dict())


DECISION_TO_TOKEN: Mapping[str, str] = {
    PruneDecision.KEEP.value: "A",
    PruneDecision.KILL.value: "B",
    PruneDecision.UNSURE.value: "C",
}
TOKEN_TO_DECISION: Mapping[str, str] = {v: k for k, v in DECISION_TO_TOKEN.items()}

QUESTION_REGISTRY: Mapping[str, QuestionSpec] = {
    "tier1_game24_viability_v1": QuestionSpec(
        question_id="tier1_game24_viability_v1",
        polarity="KEEP_IF_VIABLE",
        prompt_template=(
            "You are a calibrated System-1 branch pruner for Game of 24. "
            "Given the starting numbers, prior steps, and candidate step, judge whether "
            "the step is arithmetically valid and the resulting numbers can still reach exactly 24 using +, -, *, /. "
            "Answer with exactly one letter: A (KEEP: viable), B (KILL: unreachable or invalid), or C (UNSURE: abstain)."
        ),
    ),
    "tier1_crossword_viability_v1": QuestionSpec(
        question_id="tier1_crossword_viability_v1",
        polarity="KEEP_IF_VIABLE",
        prompt_template=(
            "You are a calibrated System-1 branch pruner for 5x5 Mini Crosswords. "
            "Given the 10 clues, current partial grid, and candidate 5-letter word fill, judge whether "
            "the move obeys all crossing constraints and fits its clue cleanly. "
            "Answer with exactly one letter: A (KEEP: viable), B (KILL: inconsistent or wrong), or C (UNSURE: abstain)."
        ),
    ),
    "tier2_branch_viability_v1": QuestionSpec(
        question_id="tier2_branch_viability_v1",
        polarity="KEEP_IF_VIABLE",
        prompt_template=(
            "You are a calibrated System-1 branch pruner for a multi-step agentic tool-use task. "
            "Given the goal, policy constraints, ledger summary, and candidate tool branch, judge whether "
            "pursuing this branch stays viable and avoids dead ends or policy violations. "
            "Answer with exactly one letter: A (KEEP: viable), B (KILL: dead-end or policy violation), or C (UNSURE: abstain)."
        ),
    ),
}


def canonical_json(payload: object) -> str:
    """Serialize payload into a deterministic canonical JSON string."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_payload_sha256(payload: object) -> str:
    """Return lowercase SHA-256 hex digest of canonical JSON payload."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def compute_state_sha256(state_payload: Mapping[str, Any]) -> str:
    """Hash the exact structured branch state passed across the pruner seam."""
    return compute_payload_sha256(dict(state_payload))


def mint_request_nonce() -> str:
    """Generate a fresh 128-bit hex nonce binding one pruner response to one request."""
    return secrets.token_hex(16)


def _normalize_probs(probs: Mapping[str, float]) -> dict[str, float]:
    """Validate and copy a KEEP/KILL/UNSURE probability distribution."""
    keys = set(probs.keys())
    expected = set(PRUNE_CHOICES)
    if keys != expected:
        raise LedgerIntegrityError(f"Expected probability keys {sorted(expected)}, got {sorted(keys)}.")
    normalized: dict[str, float] = {}
    total = 0.0
    for choice in PRUNE_CHOICES:
        val = float(probs[choice])
        if not (0.0 <= val <= 1.0):
            raise LedgerIntegrityError(f"Probability for {choice} out of [0, 1]: {val}.")
        normalized[choice] = val
        total += val
    if abs(total - 1.0) > PROB_SUM_TOLERANCE:
        raise LedgerIntegrityError(f"Probabilities must sum to 1.0 (+/- {PROB_SUM_TOLERANCE}), got {total:.9f}.")
    return normalized


def compute_seam_digest(
    *,
    run_id: str,
    branch_id: str,
    parent_id: str | None,
    puzzle_id: str,
    seed: int,
    condition: str,
    state_sha256: str,
    question_id: str,
    polarity: str,
    question_sha256: str,
    request_nonce: str,
    pruner_name: str,
    decision: str,
    probs: Mapping[str, float],
) -> str:
    """Compute the DICE seam binding digest over request identity, state, question, and answer."""
    binding_payload = {
        "run_id": run_id,
        "branch_id": branch_id,
        "parent_id": parent_id,
        "puzzle_id": puzzle_id,
        "seed": seed,
        "condition": condition,
        "state_sha256": state_sha256,
        "question_id": question_id,
        "polarity": polarity,
        "question_sha256": question_sha256,
        "request_nonce": request_nonce,
        "pruner_name": pruner_name,
        "decision": decision,
        "probs": {k: round(float(probs[k]), 12) for k in PRUNE_CHOICES},
    }
    return compute_payload_sha256(binding_payload)


@dataclass(frozen=True, slots=True)
class LedgerRecord:
    """Single immutable append-only record shared across Prune, Route, and Explore."""

    schema_version: int
    run_id: str
    timestamp_utc: str
    condition: str
    task: str
    split: str
    puzzle_id: str
    seed: int
    branch_id: str
    parent_id: str | None
    depth: int
    state_payload: dict[str, Any]
    state_sha256: str
    question_id: str
    polarity: str
    question_sha256: str
    request_nonce: str
    seam_digest: str
    pruner_name: str
    shadow_mode: bool
    decision: str
    probs: dict[str, float]
    p_keep: float
    p_kill: float
    kill_threshold: float
    enforced_kill: bool
    posture: str
    engine: str
    explorer_tokens: int
    pruner_input_tokens: int
    pruner_latency_ms: float
    explorer_latency_ms: float
    denoising_passes: int
    outcome: str
    oracle_label: str | None
    subtree_tokens: int | None
    catastrophic_failure: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a plain JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "timestamp_utc": self.timestamp_utc,
            "condition": self.condition,
            "task": self.task,
            "split": self.split,
            "puzzle_id": self.puzzle_id,
            "seed": self.seed,
            "branch_id": self.branch_id,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "state_payload": self.state_payload,
            "state_sha256": self.state_sha256,
            "question_id": self.question_id,
            "polarity": self.polarity,
            "question_sha256": self.question_sha256,
            "request_nonce": self.request_nonce,
            "seam_digest": self.seam_digest,
            "pruner_name": self.pruner_name,
            "shadow_mode": self.shadow_mode,
            "decision": self.decision,
            "probs": self.probs,
            "p_keep": self.p_keep,
            "p_kill": self.p_kill,
            "kill_threshold": self.kill_threshold,
            "enforced_kill": self.enforced_kill,
            "posture": self.posture,
            "engine": self.engine,
            "explorer_tokens": self.explorer_tokens,
            "pruner_input_tokens": self.pruner_input_tokens,
            "pruner_latency_ms": self.pruner_latency_ms,
            "explorer_latency_ms": self.explorer_latency_ms,
            "denoising_passes": self.denoising_passes,
            "outcome": self.outcome,
            "oracle_label": self.oracle_label,
            "subtree_tokens": self.subtree_tokens,
            "catastrophic_failure": self.catastrophic_failure,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LedgerRecord:
        """Deserialize a ledger record from a parsed JSON object."""
        return cls(
            schema_version=int(data["schema_version"]),
            run_id=str(data["run_id"]),
            timestamp_utc=str(data["timestamp_utc"]),
            condition=str(data["condition"]),
            task=str(data["task"]),
            split=str(data["split"]),
            puzzle_id=str(data["puzzle_id"]),
            seed=int(data["seed"]),
            branch_id=str(data["branch_id"]),
            parent_id=None if data["parent_id"] is None else str(data["parent_id"]),
            depth=int(data["depth"]),
            state_payload=dict(data["state_payload"]),
            state_sha256=str(data["state_sha256"]),
            question_id=str(data["question_id"]),
            polarity=str(data["polarity"]),
            question_sha256=str(data["question_sha256"]),
            request_nonce=str(data["request_nonce"]),
            seam_digest=str(data["seam_digest"]),
            pruner_name=str(data["pruner_name"]),
            shadow_mode=bool(data["shadow_mode"]),
            decision=str(data["decision"]),
            probs={k: float(v) for k, v in data["probs"].items()},
            p_keep=float(data["p_keep"]),
            p_kill=float(data["p_kill"]),
            kill_threshold=float(data["kill_threshold"]),
            enforced_kill=bool(data["enforced_kill"]),
            posture=str(data["posture"]),
            engine=str(data["engine"]),
            explorer_tokens=int(data["explorer_tokens"]),
            pruner_input_tokens=int(data["pruner_input_tokens"]),
            pruner_latency_ms=float(data["pruner_latency_ms"]),
            explorer_latency_ms=float(data["explorer_latency_ms"]),
            denoising_passes=int(data["denoising_passes"]),
            outcome=str(data["outcome"]),
            oracle_label=None if data["oracle_label"] is None else str(data["oracle_label"]),
            subtree_tokens=None if data["subtree_tokens"] is None else int(data["subtree_tokens"]),
            catastrophic_failure=bool(data["catastrophic_failure"]),
        )


def build_ledger_record(
    *,
    run_id: str,
    condition: str,
    task: str,
    split: str,
    puzzle_id: str,
    seed: int,
    branch_id: str,
    parent_id: str | None,
    depth: int,
    state_payload: Mapping[str, Any],
    question_id: str,
    pruner_name: str,
    decision: PruneDecision | str,
    probs: Mapping[str, float],
    kill_threshold: float,
    posture: Posture | str,
    engine: str = "autoregressive",
    shadow_mode: bool = False,
    explorer_tokens: int = 0,
    pruner_input_tokens: int = 0,
    pruner_latency_ms: float = 0.0,
    explorer_latency_ms: float = 0.0,
    denoising_passes: int = 0,
    outcome: str = "expanded",
    oracle_label: OracleVerdict | str | None = None,
    subtree_tokens: int | None = None,
    catastrophic_failure: bool = False,
    request_nonce: str | None = None,
    timestamp_utc: str | None = None,
    question_registry: Mapping[str, QuestionSpec] = QUESTION_REGISTRY,
) -> LedgerRecord:
    """Construct a DICE-hardened LedgerRecord with computed state and seam hashes."""
    if question_id not in question_registry:
        raise LedgerIntegrityError(f"Unknown question_id {question_id!r}; not in frozen QUESTION_REGISTRY.")
    spec = question_registry[question_id]

    decision_str = PruneDecision(decision).value
    posture_str = Posture(posture).value
    oracle_str = None if oracle_label is None else OracleVerdict(oracle_label).value
    norm_probs = _normalize_probs(probs)
    p_keep = norm_probs[PruneDecision.KEEP.value]
    p_kill = norm_probs[PruneDecision.KILL.value]
    enforced_kill = (not shadow_mode) and (decision_str == PruneDecision.KILL.value) and (p_kill >= kill_threshold)

    state_copy = dict(state_payload)
    state_hash = compute_state_sha256(state_copy)
    question_hash = spec.sha256()
    nonce = request_nonce if request_nonce is not None else mint_request_nonce()
    if not nonce:
        raise LedgerIntegrityError("request_nonce must be non-empty.")

    seam_digest = compute_seam_digest(
        run_id=run_id,
        branch_id=branch_id,
        parent_id=parent_id,
        puzzle_id=puzzle_id,
        seed=seed,
        condition=condition,
        state_sha256=state_hash,
        question_id=spec.question_id,
        polarity=spec.polarity,
        question_sha256=question_hash,
        request_nonce=nonce,
        pruner_name=pruner_name,
        decision=decision_str,
        probs=norm_probs,
    )

    ts = timestamp_utc if timestamp_utc is not None else datetime.now(UTC).isoformat()
    return LedgerRecord(
        schema_version=LEDGER_SCHEMA_VERSION,
        run_id=run_id,
        timestamp_utc=ts,
        condition=condition,
        task=task,
        split=split,
        puzzle_id=puzzle_id,
        seed=seed,
        branch_id=branch_id,
        parent_id=parent_id,
        depth=depth,
        state_payload=state_copy,
        state_sha256=state_hash,
        question_id=spec.question_id,
        polarity=spec.polarity,
        question_sha256=question_hash,
        request_nonce=nonce,
        seam_digest=seam_digest,
        pruner_name=pruner_name,
        shadow_mode=shadow_mode,
        decision=decision_str,
        probs=norm_probs,
        p_keep=p_keep,
        p_kill=p_kill,
        kill_threshold=float(kill_threshold),
        enforced_kill=enforced_kill,
        posture=posture_str,
        engine=engine,
        explorer_tokens=int(explorer_tokens),
        pruner_input_tokens=int(pruner_input_tokens),
        pruner_latency_ms=float(pruner_latency_ms),
        explorer_latency_ms=float(explorer_latency_ms),
        denoising_passes=int(denoising_passes),
        outcome=outcome,
        oracle_label=oracle_str,
        subtree_tokens=subtree_tokens,
        catastrophic_failure=catastrophic_failure,
    )


@dataclass(frozen=True, slots=True)
class LedgerAuditReport:
    """Result of auditing a ledger stream for DICE seam and append-only invariants."""

    ok: bool
    n_records: int
    errors: tuple[str, ...]


def _audit_single_record(
    rec: LedgerRecord,
    *,
    prefix: str,
    question_registry: Mapping[str, QuestionSpec],
) -> list[str]:
    """Validate single-record schema, probability simplex, state hash, polarity, and seam digest."""
    errors: list[str] = []

    if rec.schema_version != LEDGER_SCHEMA_VERSION:
        errors.append(f"{prefix}: unsupported schema_version={rec.schema_version}")

    if rec.decision not in PRUNE_CHOICES:
        errors.append(f"{prefix}: invalid decision={rec.decision!r}")

    try:
        Posture(rec.posture)
    except ValueError:
        errors.append(f"{prefix}: invalid posture={rec.posture!r}")

    if rec.oracle_label is not None:
        try:
            OracleVerdict(rec.oracle_label)
        except ValueError:
            errors.append(f"{prefix}: invalid oracle_label={rec.oracle_label!r}")

    try:
        norm_probs = _normalize_probs(rec.probs)
        if abs(rec.p_keep - norm_probs[PruneDecision.KEEP.value]) > PROB_SUM_TOLERANCE:
            errors.append(f"{prefix}: p_keep does not match probs['KEEP']")
        if abs(rec.p_kill - norm_probs[PruneDecision.KILL.value]) > PROB_SUM_TOLERANCE:
            errors.append(f"{prefix}: p_kill does not match probs['KILL']")
    except LedgerIntegrityError as exc:
        errors.append(f"{prefix}: {exc}")
        norm_probs = rec.probs

    expected_state_hash = compute_state_sha256(rec.state_payload)
    if rec.state_sha256 != expected_state_hash:
        errors.append(
            f"{prefix}: state_sha256 mismatch (state alteration detected: "
            f"stored={rec.state_sha256[:12]}, expected={expected_state_hash[:12]})"
        )

    spec = question_registry.get(rec.question_id)
    if spec is None:
        errors.append(f"{prefix}: unknown question_id={rec.question_id!r}")
    else:
        if rec.polarity != spec.polarity:
            errors.append(
                f"{prefix}: polarity mismatch (polarity inversion detected: "
                f"stored={rec.polarity!r}, expected={spec.polarity!r})"
            )
        expected_q_hash = spec.sha256()
        if rec.question_sha256 != expected_q_hash:
            errors.append(
                f"{prefix}: question_sha256 mismatch (prompt tampering detected: "
                f"stored={rec.question_sha256[:12]}, expected={expected_q_hash[:12]})"
            )

    if not rec.request_nonce:
        errors.append(f"{prefix}: empty request_nonce")

    if set(norm_probs.keys()) == set(PRUNE_CHOICES):
        expected_seam = compute_seam_digest(
            run_id=rec.run_id,
            branch_id=rec.branch_id,
            parent_id=rec.parent_id,
            puzzle_id=rec.puzzle_id,
            seed=rec.seed,
            condition=rec.condition,
            state_sha256=rec.state_sha256,
            question_id=rec.question_id,
            polarity=rec.polarity,
            question_sha256=rec.question_sha256,
            request_nonce=rec.request_nonce,
            pruner_name=rec.pruner_name,
            decision=rec.decision,
            probs=norm_probs,
        )
        if rec.seam_digest != expected_seam:
            errors.append(
                f"{prefix}: seam_digest mismatch (seam tampering detected: "
                f"stored={rec.seam_digest[:12]}, expected={expected_seam[:12]})"
            )

    if rec.shadow_mode and rec.enforced_kill:
        errors.append(f"{prefix}: shadow_mode=True cannot set enforced_kill=True")

    return errors


def verify_ledger_integrity(
    records: Sequence[LedgerRecord],
    *,
    question_registry: Mapping[str, QuestionSpec] = QUESTION_REGISTRY,
) -> LedgerAuditReport:
    """Audit all DICE seam hashes, polarity locks, nonce uniqueness, and parent causality."""
    errors: list[str] = []
    seen_nonces: set[str] = set()
    seen_branches_by_run: dict[str, set[str]] = {}

    for idx, rec in enumerate(records):
        prefix = f"record[{idx}] (branch_id={rec.branch_id!r})"
        errors.extend(_audit_single_record(rec, prefix=prefix, question_registry=question_registry))

        if rec.request_nonce:
            if rec.request_nonce in seen_nonces:
                errors.append(f"{prefix}: duplicate request_nonce={rec.request_nonce!r} (replay detected)")
            else:
                seen_nonces.add(rec.request_nonce)

        run_branches = seen_branches_by_run.setdefault(rec.run_id, set())
        if rec.branch_id in run_branches:
            errors.append(f"{prefix}: duplicate branch_id within run_id={rec.run_id!r}")
        if rec.parent_id is not None and rec.parent_id not in run_branches:
            errors.append(
                f"{prefix}: parent_id={rec.parent_id!r} not found earlier in run_id={rec.run_id!r} "
                f"(append-only causality violation)"
            )
        run_branches.add(rec.branch_id)

    return LedgerAuditReport(ok=len(errors) == 0, n_records=len(records), errors=tuple(errors))


def require_valid_ledger(
    records: Sequence[LedgerRecord],
    *,
    question_registry: Mapping[str, QuestionSpec] = QUESTION_REGISTRY,
) -> LedgerAuditReport:
    """Verify ledger integrity and raise LedgerIntegrityError on any violation."""
    report = verify_ledger_integrity(records, question_registry=question_registry)
    if not report.ok:
        joined = "\n".join(report.errors[:10])
        raise LedgerIntegrityError(f"Ledger failed integrity audit with {len(report.errors)} error(s):\n{joined}")
    return report


class AppendOnlyLedger:
    """Append-only JSONL ledger writer and reader enforcing DICE seam invariants on append."""

    def __init__(
        self,
        path: Path,
        *,
        question_registry: Mapping[str, QuestionSpec] = QUESTION_REGISTRY,
    ) -> None:
        self.path = Path(path)
        self.question_registry = question_registry
        self._seen_nonces: set[str] = set()
        self._seen_branches_by_run: dict[str, set[str]] = {}
        if self.path.exists():
            existing = self.read_all()
            require_valid_ledger(existing, question_registry=self.question_registry)
            for rec in existing:
                self._seen_nonces.add(rec.request_nonce)
                self._seen_branches_by_run.setdefault(rec.run_id, set()).add(rec.branch_id)

    def append(self, record: LedgerRecord) -> None:
        """Validate a single record against DICE invariants and append it atomically as JSONL."""
        if record.request_nonce in self._seen_nonces:
            raise LedgerIntegrityError(f"Replay rejected: duplicate request_nonce={record.request_nonce!r}.")
        run_branches = self._seen_branches_by_run.setdefault(record.run_id, set())
        if record.branch_id in run_branches:
            raise LedgerIntegrityError(
                f"Duplicate branch_id={record.branch_id!r} in run_id={record.run_id!r}."
            )
        if record.parent_id is not None and record.parent_id not in run_branches:
            raise LedgerIntegrityError(
                f"Parent branch_id={record.parent_id!r} missing from prior ledger entries in run_id={record.run_id!r}."
            )

        single_errors = _audit_single_record(
            record,
            prefix=f"append (branch_id={record.branch_id!r})",
            question_registry=self.question_registry,
        )
        if single_errors:
            raise LedgerIntegrityError("; ".join(single_errors))

        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = canonical_json(record.to_dict()) + "\n"
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

        self._seen_nonces.add(record.request_nonce)
        run_branches.add(record.branch_id)

    def read_all(self) -> list[LedgerRecord]:
        """Read all records from the JSONL ledger file in append order."""
        return read_ledger_jsonl(self.path)


def read_ledger_jsonl(path: Path) -> list[LedgerRecord]:
    """Read all LedgerRecord entries from a JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        return []
    records: list[LedgerRecord] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise LedgerIntegrityError(f"Corrupt JSON on line {line_no} of {file_path}: {exc}") from exc
            records.append(LedgerRecord.from_dict(parsed))
    return records
