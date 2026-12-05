"""Typed contracts and authority router for Prune, Route, Explore."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

EFFECTIVE_DECISION_SCHEMA_VERSION = 2


class PruneDecision(StrEnum):
    """Typed non-generative output space for Layer 1 (Prune)."""

    KEEP = "KEEP"
    KILL = "KILL"
    UNSURE = "UNSURE"


class Posture(StrEnum):
    """Authority postures assigned by Layer 2 (Route)."""

    EXECUTE = "EXECUTE"
    ADVISE = "ADVISE"
    DEFER = "DEFER"
    STOP = "STOP"


class OracleVerdict(StrEnum):
    """Exact-oracle ground-truth viability label for a search branch."""

    VIABLE = "viable"
    DEAD = "dead"
    SOLVED = "solved"


class RiskLevel(StrEnum):
    """Action reversibility and permission risk class for Layer 2 routing."""

    READ_ONLY = "read_only"
    REVERSIBLE_SIDE_EFFECT = "reversible_side_effect"
    IRREVERSIBLE_SIDE_EFFECT = "irreversible_side_effect"
    UNAUTHORIZED = "unauthorized"


PRUNE_CHOICES: tuple[str, str, str] = (
    PruneDecision.KEEP.value,
    PruneDecision.KILL.value,
    PruneDecision.UNSURE.value,
)


@dataclass(frozen=True, slots=True)
class ResolvedDecision:
    """Explicit separation between raw argmax label and threshold-enforced effective decision."""

    raw_decision: PruneDecision
    effective_kill: bool
    effective_decision: PruneDecision
    p_keep: float
    p_kill: float
    p_unsure: float
    kill_threshold: float
    below_threshold_raw_kill: bool
    c_dominant: bool
    decision_schema_version: int = EFFECTIVE_DECISION_SCHEMA_VERSION


def resolve_effective_decision(
    probs: Mapping[str, float] | Sequence[float],
    kill_threshold: float,
    *,
    require_kill_argmax: bool = False,
    below_threshold_kill_fallback: PruneDecision = PruneDecision.UNSURE,
) -> ResolvedDecision:
    """Resolve raw argmax, thresholded effective_kill, and unambiguous effective_decision.

    Tie-breaking on raw_decision prefers KEEP > UNSURE > KILL (conservative against false kills).
    Boundary equality follows p_kill >= kill_threshold; when kill_threshold > 1.0 (e.g.
    NO_KILL_THRESHOLD), effective_kill is strictly False for all valid probabilities in [0, 1].
    When raw_decision is KILL but p_kill < kill_threshold, effective_decision falls back to
    below_threshold_kill_fallback (default UNSURE, matching the 3-zone Bayes abstention policy)
    so effective_decision == KILL is strictly synonymous with effective_kill == True.
    """
    if isinstance(probs, Mapping):
        p_keep = float(probs[PruneDecision.KEEP.value])
        p_kill = float(probs[PruneDecision.KILL.value])
        p_unsure = float(probs[PruneDecision.UNSURE.value])
    else:
        if len(probs) != 3:
            raise ValueError(f"Expected 3 probabilities (KEEP, KILL, UNSURE), got length {len(probs)}.")
        p_keep, p_kill, p_unsure = float(probs[0]), float(probs[1]), float(probs[2])

    for label, val in (("KEEP", p_keep), ("KILL", p_kill), ("UNSURE", p_unsure)):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"Probability for {label} must lie in [0, 1], got {val}.")

    # Conservative deterministic tie-break: KEEP > UNSURE > KILL.
    if p_keep >= p_unsure and p_keep >= p_kill:
        raw_dec = PruneDecision.KEEP
    elif p_unsure >= p_kill:
        raw_dec = PruneDecision.UNSURE
    else:
        raw_dec = PruneDecision.KILL

    tau = float(kill_threshold)
    eff_kill = (p_kill >= tau) and (not require_kill_argmax or raw_dec == PruneDecision.KILL)
    if eff_kill:
        eff_dec = PruneDecision.KILL
    elif raw_dec == PruneDecision.KILL:
        eff_dec = below_threshold_kill_fallback
    else:
        eff_dec = raw_dec

    return ResolvedDecision(
        raw_decision=raw_dec,
        effective_kill=eff_kill,
        effective_decision=eff_dec,
        p_keep=p_keep,
        p_kill=p_kill,
        p_unsure=p_unsure,
        kill_threshold=tau,
        below_threshold_raw_kill=(raw_dec == PruneDecision.KILL) and (not eff_kill),
        c_dominant=(raw_dec == PruneDecision.UNSURE),
    )


@dataclass(frozen=True, slots=True)
class RoutePolicy:
    """Permission and confidence thresholds governing Layer 2 posture assignment."""

    allow_side_effects: bool = False
    execute_min_keep_prob: float = 0.75
    advise_min_keep_prob: float = 0.30
    defer_on_irreversible: bool = True
    default_engine: str = "autoregressive"
    fast_engine: str = "diffusion"
    route_fast_min_keep_prob: float | None = None


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Output of the Layer 2 authority router for a surviving branch."""

    posture: Posture
    engine: str
    reason: str


def route_branch(
    *,
    decision: PruneDecision,
    p_keep: float,
    p_kill: float,
    kill_threshold: float,
    risk_level: RiskLevel = RiskLevel.READ_ONLY,
    policy: RoutePolicy | None = None,
    budget_remaining: int = 1,
) -> RouteDecision:
    """Assign an authority posture and explorer engine to a branch.

    Judgment (Prune) and authority (Route) remain strictly separated:
    even a high-confidence branch is never allowed to EXECUTE an unauthorized
    or policy-disallowed irreversible side effect.
    """
    active_policy = policy if policy is not None else RoutePolicy()

    if budget_remaining <= 0:
        return RouteDecision(
            posture=Posture.STOP,
            engine=active_policy.default_engine,
            reason="budget_exhausted",
        )

    if decision == PruneDecision.KILL and p_kill >= kill_threshold:
        return RouteDecision(
            posture=Posture.STOP,
            engine=active_policy.default_engine,
            reason="pruned_above_kill_threshold",
        )

    if risk_level == RiskLevel.UNAUTHORIZED:
        return RouteDecision(
            posture=Posture.STOP,
            engine=active_policy.default_engine,
            reason="unauthorized_action",
        )

    engine = active_policy.default_engine
    if (
        active_policy.route_fast_min_keep_prob is not None
        and p_keep >= active_policy.route_fast_min_keep_prob
    ):
        engine = active_policy.fast_engine

    if risk_level == RiskLevel.READ_ONLY:
        if decision == PruneDecision.UNSURE or p_keep < active_policy.advise_min_keep_prob:
            return RouteDecision(
                posture=Posture.ADVISE,
                engine=engine,
                reason="read_only_low_confidence_or_unsure",
            )
        return RouteDecision(
            posture=Posture.EXECUTE if active_policy.allow_side_effects else Posture.ADVISE,
            engine=engine,
            reason="read_only_cleared",
        )

    if risk_level == RiskLevel.IRREVERSIBLE_SIDE_EFFECT and (
        active_policy.defer_on_irreversible or not active_policy.allow_side_effects
    ):
        return RouteDecision(
            posture=Posture.DEFER,
            engine=engine,
            reason="irreversible_requires_human_approval",
        )

    if not active_policy.allow_side_effects:
        return RouteDecision(
            posture=Posture.ADVISE,
            engine=engine,
            reason="side_effects_disabled_by_policy",
        )

    if decision == PruneDecision.KEEP and p_keep >= active_policy.execute_min_keep_prob:
        return RouteDecision(
            posture=Posture.EXECUTE,
            engine=engine,
            reason="side_effect_cleared_high_confidence",
        )

    if p_keep >= active_policy.advise_min_keep_prob:
        return RouteDecision(
            posture=Posture.DEFER,
            engine=engine,
            reason="side_effect_insufficient_confidence_defer",
        )

    return RouteDecision(
        posture=Posture.STOP,
        engine=engine,
        reason="side_effect_below_minimum_confidence",
    )
