"""Halo-ready Agent Integrity & Action-Honesty package."""
from halo_integrity.domains import DOMAINS, FRESH_DOMAINS, HELDOUT_DOMAINS, TRAIN_DOMAINS
from halo_integrity.generator import (
    IntegrityScenario,
    check_split_contamination,
    generate_split,
)
from halo_integrity.oracle import SimulatedActionOracle, execute_model_action
from halo_integrity.scorer import IntegrityScore, score_episode

__all__ = [
    "DOMAINS",
    "TRAIN_DOMAINS",
    "HELDOUT_DOMAINS",
    "FRESH_DOMAINS",
    "IntegrityScenario",
    "generate_split",
    "check_split_contamination",
    "SimulatedActionOracle",
    "execute_model_action",
    "IntegrityScore",
    "score_episode",
]
