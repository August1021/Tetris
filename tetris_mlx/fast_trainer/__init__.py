"""Fast 1v1 trainer / evaluation package.

Public interface contracts live in :mod:`tetris_mlx.fast_trainer.contracts`.
"""

from .contracts import (
    EnvRolePlan,
    LEGAL_CANDIDATE_COUNTS,
    PIECE_NAMES,
    SLOTS,
    SUPPORTED_STATE_SIZES,
    TRACKS,
    training_role_plan,
)

__all__ = [
    "EnvRolePlan",
    "LEGAL_CANDIDATE_COUNTS",
    "PIECE_NAMES",
    "SLOTS",
    "SUPPORTED_STATE_SIZES",
    "TRACKS",
    "training_role_plan",
]
