"""Frozen M1 interface contracts shared by the fast trainer modules.

This module is owned by Lead and deliberately has no MLX dependency, so it can
be imported by static checks and CPU-only tests without touching the GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

PIECE_NAMES = ("I", "O", "T", "S", "Z", "J", "L")

# Number of legal move-table slots per piece (I, O, T, S, Z, J, L).
LEGAL_CANDIDATE_COUNTS = (17, 9, 34, 17, 17, 34, 34)

SLOTS = 40
TRACKS = 2
SUPPORTED_STATE_SIZES = (62, 68, 74, 78)


@dataclass(frozen=True)
class EnvRolePlan:
    """Static training roles for one run.

    In pair ``p`` the even env is always a learner seat; the odd env is the
    learner for self-play pairs and the frozen sparring partner for pairs in
    ``sparring_pairs``.
    """

    batch_size: int
    num_pairs: int
    sparring_pairs: tuple[int, ...]
    learner_envs: tuple[int, ...]
    sparring_envs: tuple[int, ...]

    def env_is_sparring(self) -> tuple[bool, ...]:
        mask = [False] * self.batch_size
        for env in self.sparring_envs:
            mask[env] = True
        return tuple(mask)


def training_role_plan(batch_size: int) -> EnvRolePlan:
    """Return the legacy-B role split for a (valid) even batch size."""
    batch_size = int(batch_size)
    if batch_size < 2 or batch_size % 2 != 0:
        raise ValueError(
            f"batch_size must be an even integer >= 2, got {batch_size!r}"
        )
    num_pairs = batch_size // 2
    # Preserve the legacy floor semantics exactly: B=128 -> 51 self-play + 13
    # sparring pairs; B=32 -> 12 self-play + 4 sparring pairs.
    sparring_pairs = tuple(range(int(num_pairs * 0.8), num_pairs))
    sparring_env_set = {2 * p + 1 for p in sparring_pairs}
    sparring_envs = tuple(sorted(sparring_env_set))
    learner_envs = tuple(i for i in range(batch_size) if i not in sparring_env_set)
    return EnvRolePlan(
        batch_size=batch_size,
        num_pairs=num_pairs,
        sparring_pairs=sparring_pairs,
        learner_envs=learner_envs,
        sparring_envs=sparring_envs,
    )
