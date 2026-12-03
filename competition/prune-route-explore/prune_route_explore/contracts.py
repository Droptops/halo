"""Typed contracts and authority router for Prune, Route, Explore."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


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
