"""State-feature construction for the fast trainer (M1 reference paths).

Layout (identical to ``tools/train_mlx_selfplay.py``)::

    [board20][ctx24][hold8][feat10][battle6 or battle12][cf4]
    62D = 20+24+8+10
    68D = 62 + battle6
    74D = 62 + battle12
    78D = 74 + cf4

Semantics that must not be "cleaned up":

* Features are built for the **complete arena batch**.  Battle features use
  ``opp = arange(B) ^ 1`` (or an explicit ``TrackInputs.opponent``); learner
  and sparring envs are each other's opponents, so env sub-setting may only
  happen at scoring time, never before this module.
* ``TrackInputs`` describes ONE track.  For T=2 the caller builds a current
  track and a swap track; the swap track's ``ctx``/``hold_onehot`` are not
  copies of the current track's (see contract §4.4.1).
* Training 78D uses the legacy device path (``battle_features_mx`` +
  ``counterfactual_features_mx``); training 68D/74D keeps the legacy CPU
  battle-feature path; all legacy eval paths use CPU battle + CPU cf.
* Illegal slots are NOT zeroed.  The legacy cf functions gate on
  ``lines >= 0`` while Metal ``step_compact`` returns ``lines=0`` and
  ``landing=-1`` for illegal slots, so illegal-slot cf is generally **not**
  zero.  ``valid`` is only used by the scorer (``inference.py``); it must not
  be applied to features here.
* ``landing`` must come from the Metal ``step_compact``; the CPU fallback in
  ``MLXBatchEngine.step_compact`` returns all-zero landing and would silently
  change cf4.

Host-side helpers ``candidate_upper`` / ``bucket_ladder`` / ``bucket_capacity``
support the M2 compaction plan; M1 only needs ``candidate_upper``'s logic to
stay available for the capacity hint.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..battle_engine import (
    battle_features_mx,
    compute_action_counterfactual_features,
    compute_battle_features_batch,
    counterfactual_features_mx,
)
from .contracts import (
    LEGAL_CANDIDATE_COUNTS,
    SLOTS,
    SUPPORTED_STATE_SIZES,
    TRACKS,
)

__all__ = [
    "TrackInputs",
    "build_train_states",
    "build_eval_states",
    "build_eval_states_reference",
    "candidate_upper",
    "bucket_ladder",
    "bucket_capacity",
    "compact_capacity",
    "SUPPORTED_STATE_SIZES",
]

_CTX_DIM = 24
_HOLD_DIM = 8
_BOARD_FEAT_DIM = 30


@dataclass(frozen=True)
class TrackInputs:
    """Inputs for one candidate track of a complete arena batch.

    ``boards``/``board_feat``/``valid``/``lines``/``landing``/``ctx``/
    ``hold_onehot`` are MLX arrays in the device paths.  ``boards`` may be host
    NumPy for the legacy CPU battle-feature paths (68D/74D training) to avoid
    an extra device sync.  ``pending_garbage``/``b2b``/``attacks_sent`` are
    usually host arena arrays; both host and MLX inputs are accepted.
    """

    state_size: int
    boards: Any
    board_feat: Any
    valid: Any
    lines: Any
    landing: Any
    ctx: Any
    hold_onehot: Any
    pending_garbage: Any
    b2b: Any
    attacks_sent: Any
    attack_multiplier: float
    opponent: Any | None = None


def _is_mlx(x: Any) -> bool:
    return type(x).__module__.startswith("mlx")


def _mx():
    # Deliberately lazy: CPU-only static checks and the reference CPU feature
    # builders must not import MLX or initialize a device.
    import mlx.core as mx

    return mx


def _shape(x: Any) -> tuple[int, ...]:
    if hasattr(x, "shape"):
        return tuple(int(v) for v in x.shape)
    return tuple(int(v) for v in np.asarray(x).shape)


def _validate_track(track: TrackInputs) -> int:
    if not isinstance(track, TrackInputs):
        raise TypeError(f"expected TrackInputs, got {type(track).__name__}")
    size = int(track.state_size)
    if size not in SUPPORTED_STATE_SIZES:
        raise ValueError(
            f"state_size must be one of {SUPPORTED_STATE_SIZES}, got {size}"
        )
    feat_shape = _shape(track.board_feat)
    if len(feat_shape) != 3 or feat_shape[1:] != (SLOTS, _BOARD_FEAT_DIM):
        raise ValueError(
            f"board_feat must be (B,{SLOTS},{_BOARD_FEAT_DIM}), got {feat_shape}"
        )
    B = feat_shape[0]
    if _shape(track.boards) != (B, 20, 10):
        raise ValueError(
            f"boards must be ({B},20,10), got {_shape(track.boards)}"
        )
    if _shape(track.ctx) != (B, _CTX_DIM):
        raise ValueError(f"ctx must be ({B},{_CTX_DIM}), got {_shape(track.ctx)}")
    if _shape(track.hold_onehot) != (B, _HOLD_DIM):
        raise ValueError(
            f"hold_onehot must be ({B},{_HOLD_DIM}), got {_shape(track.hold_onehot)}"
        )
    if _shape(track.valid) != (B, SLOTS):
        raise ValueError(f"valid must be ({B},{SLOTS}), got {_shape(track.valid)}")
    if _shape(track.lines) != (B, SLOTS):
        raise ValueError(f"lines must be ({B},{SLOTS}), got {_shape(track.lines)}")
    if _shape(track.landing) != (B, SLOTS):
        raise ValueError(
            f"landing must be ({B},{SLOTS}), got {_shape(track.landing)}"
        )
    for name in ("pending_garbage", "b2b", "attacks_sent"):
        if _shape(getattr(track, name)) != (B,):
            raise ValueError(
                f"{name} must be ({B},), got {_shape(getattr(track, name))}"
            )
    if track.opponent is not None and _shape(track.opponent) != (B,):
        raise ValueError(
            f"opponent must be ({B},), got {_shape(track.opponent)}"
        )
    return B


def _opponent_np(track: TrackInputs, B: int) -> np.ndarray:
    """Return the opponent index per env as host int32.

    Legal candidates use ``opponent=None`` -> legacy ``arange(B) ^ 1``.  An
    explicit opponent is host data; passing an MLX array will synchronize.
    """

    if track.opponent is None:
        if B % 2 != 0:
            raise ValueError(
                "battle features need an even batch size when opponent is None "
                f"(got B={B}); pass TrackInputs.opponent for non-paired batches"
            )
        return np.arange(B, dtype=np.int32) ^ np.int32(1)
    opp = np.asarray(track.opponent, dtype=np.int32).reshape(-1)
    if opp.shape != (B,):
        raise ValueError(f"opponent must have shape ({B},), got {opp.shape}")
    if B and (opp.min() < 0 or opp.max() >= B):
        raise ValueError("opponent indices out of range")
    return opp


def _is_default_opponent(opp: np.ndarray, B: int) -> bool:
    return bool(np.array_equal(opp, np.arange(B, dtype=np.int32) ^ np.int32(1)))


def _to_mx(mx, x: Any, dtype):
    """Convert a host or device array to ``dtype`` on the device."""

    if _is_mlx(x):
        return x if x.dtype == dtype else x.astype(dtype)
    np_dtype = np.float32 if dtype == mx.float32 else np.int32
    return mx.array(np.asarray(x, dtype=np_dtype))


def _battle_cpu_with(
    track: TrackInputs,
    boards_np: np.ndarray,
    pending: np.ndarray,
    b2b: np.ndarray,
    attacks: np.ndarray,
    *,
    include_downstack: bool,
) -> np.ndarray:
    """CPU battle features; reuses the legacy function for the default pairing."""

    B = boards_np.shape[0]
    opp = _opponent_np(track, B)
    if _is_default_opponent(opp, B):
        return compute_battle_features_batch(
            pending,
            b2b,
            attacks,
            boards_np,
            include_downstack=include_downstack,
        )
    return _battle_features_np(
        pending, b2b, attacks, boards_np, include_downstack, opp
    )


def _battle_features_np(
    pending_garbage: np.ndarray,
    b2b: np.ndarray,
    attacks_sent: np.ndarray,
    boards_np: np.ndarray,
    include_downstack: bool,
    opp: np.ndarray,
) -> np.ndarray:
    """Exact copy of ``compute_battle_features_batch`` with configurable opp."""

    B = len(pending_garbage)
    dim = 12 if include_downstack else 6
    feats = np.zeros((B, dim), dtype=np.float32)

    has_blocks = boards_np > 0
    any_block = np.any(has_blocks, axis=1)
    first_row = np.argmax(has_blocks, axis=1)
    col_heights = np.where(any_block, 20 - first_row, 0)
    max_heights = np.max(col_heights, axis=1)

    cum_blocks = np.cumsum(has_blocks, axis=1)
    is_hole = (cum_blocks > 0) & (~has_blocks)
    holes = np.sum(is_hole, axis=(1, 2))

    feats[:, 0] = np.minimum(pending_garbage, 20.0) / 20.0
    feats[:, 1] = np.minimum(pending_garbage[opp], 20.0) / 20.0
    feats[:, 2] = np.minimum(max_heights[opp], 20.0) / 20.0
    feats[:, 3] = np.minimum(holes[opp], 10.0) / 10.0
    feats[:, 4] = (np.asarray(b2b) != 0).astype(np.float32)
    feats[:, 5] = np.clip(
        (attacks_sent - attacks_sent[opp]) / 20.0, -1.0, 1.0
    )

    if include_downstack:
        is_garbage = boards_np == 8
        garbage_rows = np.sum(np.any(is_garbage, axis=2), axis=1)
        feats[:, 6] = garbage_rows / 20.0
        feats[:, 7] = np.minimum(holes / 10.0, 1.0)

        has_col_holes = np.any(is_hole, axis=1)
        first_hole_row = np.where(has_col_holes, np.argmax(is_hole, axis=1), 20)
        surface_row = np.where(any_block, first_row, 20)
        waste_depth = np.maximum(0, first_hole_row - surface_row)

        feats[:, 8] = np.max(waste_depth, axis=1) / 20.0
        feats[:, 9] = np.minimum(np.sum(waste_depth, axis=1) / 40.0, 1.0)

        min_waste = np.where(has_col_holes, waste_depth, 99)
        shallowest = np.min(min_waste, axis=1)
        shallowest = np.where(shallowest == 99, 0, shallowest)
        feats[:, 10] = shallowest / 20.0

        diffs = np.abs(np.diff(col_heights, axis=1))
        feats[:, 11] = np.minimum(np.sum(diffs, axis=1) / 20.0, 1.0)

    return feats


def _battle_features_mx_local(
    mx,
    pending_garbage,
    b2b,
    attacks_sent,
    boards,
    include_downstack: bool,
    opp: np.ndarray,
):
    """Device twin of ``battle_features_mx`` with an explicit opponent.

    The column-cumsum is evaluated along a transposed (B,10,20) view because
    MLX 0.32.2 has a wrong/non-deterministic ``cumsum(..., axis=1)`` kernel
    for the ``(4,20,10)`` board shape on Metal (Agent 4 fuzz):
    ``transpose(0,2,1) -> cumsum(axis=2) -> transpose(0,2,1)`` is correct for
    every batch size, including B=4.  ``_device_battle_mx`` routes B=4 to
    this implementation (and keeps the legacy ``battle_features_mx`` call for
    the already-validated other batch sizes, to preserve M1/M2 bitwise
    reproducibility).
    """

    B = boards.shape[0]
    dim = 12 if include_downstack else 6
    has_blocks = boards > 0
    any_block = mx.any(has_blocks, axis=1)
    first_row = mx.argmax(has_blocks, axis=1).astype(mx.int32)
    col_heights = mx.where(any_block, 20 - first_row, 0).astype(mx.int32)
    max_heights = mx.max(col_heights, axis=1)
    # See docstring: avoid the (4,20,10) axis=1 cumsum kernel; this transposed
    # form is equivalent to np.cumsum(has_blocks, axis=1) for all batch sizes.
    cum_blocks = mx.transpose(
        mx.cumsum(
            mx.transpose(has_blocks.astype(mx.int32), (0, 2, 1)), axis=2
        ),
        (0, 2, 1),
    )
    is_hole = (cum_blocks > 0) & (~has_blocks)
    holes = mx.sum(is_hole.astype(mx.int32), axis=(1, 2))
    opp_arr = mx.array(np.asarray(opp, dtype=np.int32))

    feats = [
        mx.minimum(pending_garbage, 20.0) / 20.0,
        mx.minimum(mx.take(pending_garbage, opp_arr), 20.0) / 20.0,
        mx.minimum(mx.take(max_heights, opp_arr), 20.0) / 20.0,
        mx.minimum(mx.take(holes, opp_arr), 10.0) / 10.0,
        (b2b != 0).astype(mx.float32),
        mx.clip(
            (attacks_sent - mx.take(attacks_sent, opp_arr)) / 20.0,
            -1.0,
            1.0,
        ),
    ]

    if include_downstack:
        is_garbage = boards == 8
        garbage_rows = mx.sum(mx.any(is_garbage, axis=2).astype(mx.int32), axis=1)
        feats.append(garbage_rows / 20.0)
        feats.append(mx.minimum(holes / 10.0, 1.0))

        has_col_holes = mx.any(is_hole, axis=1)
        first_hole_row = mx.where(
            has_col_holes, mx.argmax(is_hole, axis=1).astype(mx.int32), 20
        ).astype(mx.int32)
        surface_row = mx.where(any_block, first_row, 20).astype(mx.int32)
        waste_depth = mx.maximum(0, first_hole_row - surface_row)
        feats.append(mx.max(waste_depth, axis=1) / 20.0)
        feats.append(mx.minimum(mx.sum(waste_depth, axis=1) / 40.0, 1.0))

        min_waste = mx.where(has_col_holes, waste_depth, 99)
        shallowest = mx.min(min_waste, axis=1)
        feats.append(mx.where(shallowest == 99, 0, shallowest) / 20.0)

        diffs = mx.abs(col_heights[:, 1:] - col_heights[:, :-1])
        feats.append(mx.minimum(mx.sum(diffs, axis=1) / 20.0, 1.0))

    return mx.stack(feats, axis=-1).astype(mx.float32)


def _device_inputs(mx, track: TrackInputs):
    """Pre-step arena snapshots on device, matching the legacy 78D path."""

    pending = _to_mx(mx, track.pending_garbage, mx.float32)
    b2b = _to_mx(mx, track.b2b, mx.int32)
    atk = _to_mx(mx, track.attacks_sent, mx.float32)
    boards = _to_mx(mx, track.boards, mx.int32)
    return pending, b2b, atk, boards


def _device_battle_mx(
    mx, pending, b2b, atk, boards, include_downstack: bool, track: TrackInputs
):
    """Device battle features with the B=4 cumsum workaround.

    MLX 0.32.2's ``cumsum`` along axis 1 of ``(4,20,10)`` is wrong and
    non-deterministic (Agent 4: self-varied 6/10, maxdiff 56 vs NumPy),
    corrupting holes/waste features for batch size 4.  B=4 therefore uses the
    transposed-cumsum local twin; all other batch sizes keep the legacy
    ``battle_features_mx`` call that M1/M2 equivalence was validated against
    (the local twin is used for explicit non-default opponents regardless).
    """

    B = int(boards.shape[0])
    opp = _opponent_np(track, B)
    if B != 4 and _is_default_opponent(opp, B):
        return battle_features_mx(
            mx, pending, b2b, atk, boards, include_downstack
        )
    return _battle_features_mx_local(
        mx, pending, b2b, atk, boards, include_downstack, opp
    )


def _device_battle(mx, track, *, include_downstack: bool):
    pending, b2b, atk, boards = _device_inputs(mx, track)
    return _device_battle_mx(
        mx, pending, b2b, atk, boards, include_downstack, track
    )


def _device_78_features(mx, track: TrackInputs):
    pending, b2b, atk, boards = _device_inputs(mx, track)
    battle = _device_battle_mx(
        mx, pending, b2b, atk, boards, True, track
    )
    lines = _to_mx(mx, track.lines, mx.int32)
    landing = _to_mx(mx, track.landing, mx.int32)
    cf = counterfactual_features_mx(
        mx,
        boards,
        lines,
        pending,
        b2b,
        float(track.attack_multiplier),
        landing_cand=landing,
    )
    return battle, cf


def _device_cf_allowed(multiplier: float) -> bool:
    """Whether the device cf path is provably bit-identical to the CPU path.

    Integer multipliers make every ``base * multiplier`` an exact integer, so
    the float32 ``mx.round`` vs float64 ``np.round`` tie mode cannot matter.
    Non-integer multipliers stay on the CPU reference until Agent 4 probes
    ``mx.round``'s tie rule (M3 1000-state gate).  The canonical eval value is
    2.0 and the external tournament hardcodes 2.0.
    """

    try:
        m = float(multiplier)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(m) and m.is_integer())


def _assemble_np(track: TrackInputs, battle, cf) -> np.ndarray:
    size = int(track.state_size)
    bf = np.asarray(track.board_feat, dtype=np.float32)
    B = bf.shape[0]
    ctx = np.asarray(track.ctx, dtype=np.float32)
    hold = np.asarray(track.hold_onehot, dtype=np.float32)
    parts = [
        bf[:, :, :20],
        np.broadcast_to(ctx[:, None, :], (B, SLOTS, _CTX_DIM)),
        np.broadcast_to(hold[:, None, :], (B, SLOTS, _HOLD_DIM)),
        bf[:, :, 20:30],
    ]
    if size >= 68:
        b = np.asarray(battle, dtype=np.float32)
        parts.append(np.broadcast_to(b[:, None, :], (B, SLOTS, b.shape[1])))
    if size == 78:
        parts.append(np.asarray(cf, dtype=np.float32))
    out = np.concatenate(parts, axis=-1)
    if out.shape != (B, SLOTS, size):
        raise AssertionError(
            f"assembled state shape {out.shape} != ({B},{SLOTS},{size})"
        )
    return np.ascontiguousarray(out, dtype=np.float32)


def _assemble_mx(track: TrackInputs, mx, battle, cf):
    size = int(track.state_size)
    bf = track.board_feat
    if not _is_mlx(bf):
        bf = mx.array(np.asarray(bf, dtype=np.float32))
    ctx = track.ctx
    if not _is_mlx(ctx):
        ctx = mx.array(np.asarray(ctx, dtype=np.float32))
    hold = track.hold_onehot
    if not _is_mlx(hold):
        hold = mx.array(np.asarray(hold, dtype=np.float32))
    B = bf.shape[0]
    parts = [
        bf[:, :, :20],
        mx.broadcast_to(ctx[:, None, :], (B, SLOTS, _CTX_DIM)),
        mx.broadcast_to(hold[:, None, :], (B, SLOTS, _HOLD_DIM)),
        bf[:, :, 20:30],
    ]
    if size >= 68:
        if not _is_mlx(battle):
            battle = mx.array(np.asarray(battle, dtype=np.float32))
        parts.append(
            mx.broadcast_to(battle[:, None, :], (B, SLOTS, battle.shape[1]))
        )
    if size == 78:
        if not _is_mlx(cf):
            cf = mx.array(np.asarray(cf, dtype=np.float32))
        parts.append(cf)
    return mx.concatenate(parts, axis=-1)


def build_train_states(track: TrackInputs) -> Any:
    """Build ``(B, 40, state_size)`` states for the training rollout.

    * 78D: legacy **device** path (requires MLX ``board_feat``).
    * 68D/74D: legacy **CPU** battle-feature path (``boards`` should be host
      NumPy to avoid a new sync; an MLX ``boards`` is converted, exactly as the
      old trainer's ``np.asarray(boards)`` did).
    * 62D: board/context blocks only.
    """

    size = int(track.state_size)
    _validate_track(track)
    core_is_mlx = _is_mlx(track.board_feat)

    if size == 62:
        if core_is_mlx:
            return _assemble_mx(track, _mx(), None, None)
        return _assemble_np(track, None, None)

    if size == 78:
        if not core_is_mlx:
            raise TypeError(
                "build_train_states(78D) follows the legacy training device "
                "path and requires MLX board_feat/arrays; use "
                "build_eval_states_reference for CPU 78D features"
            )
        mx = _mx()
        battle, cf = _device_78_features(mx, track)
        return _assemble_mx(track, mx, battle, cf)

    # 68D / 74D training: legacy CPU battle features.
    boards_np = np.asarray(track.boards, dtype=np.int32)
    pending = np.asarray(track.pending_garbage, dtype=np.int32)
    b2b = np.asarray(track.b2b).astype(bool)
    attacks = np.asarray(track.attacks_sent, dtype=np.int32)
    battle = _battle_cpu_with(
        track,
        boards_np,
        pending,
        b2b,
        attacks,
        include_downstack=(size == 74),
    )
    if core_is_mlx:
        return _assemble_mx(track, _mx(), battle, None)
    return _assemble_np(track, battle, None)


def build_eval_states_reference(track: TrackInputs) -> Any:
    """Legacy-eval CPU feature path, usable for M3 1000-state comparison.

    68D: CPU battle6 (``include_downstack=False``); 74D: CPU battle12; 78D:
    CPU battle12 + CPU cf4 with ``legal = lines >= 0`` (illegal slots are not
    zeroed).  If the core feature arrays are MLX, the result is an MLX state
    tensor (the conversions of the CPU battle/cf result are host->device);
    with NumPy inputs the result is NumPy.
    """

    size = int(track.state_size)
    _validate_track(track)

    battle = None
    cf = None
    if size >= 68:
        boards_np = np.asarray(track.boards, dtype=np.int32)
        pending = np.asarray(track.pending_garbage, dtype=np.int32)
        b2b = np.asarray(track.b2b).astype(bool)
        attacks = np.asarray(track.attacks_sent, dtype=np.int32)
        battle = _battle_cpu_with(
            track,
            boards_np,
            pending,
            b2b,
            attacks,
            include_downstack=(size != 68),
        )
        if size == 78:
            lines_np = np.asarray(track.lines, dtype=np.int32)
            landing_np = np.asarray(track.landing, dtype=np.int32)
            cf = compute_action_counterfactual_features(
                boards_np,
                lines_np,
                pending,
                b2b,
                attack_multiplier=float(track.attack_multiplier),
                landing_cand=landing_np,
            )

    if _is_mlx(track.board_feat):
        return _assemble_mx(track, _mx(), battle, cf)
    return _assemble_np(track, battle, cf)


def build_eval_states(track: TrackInputs) -> Any:
    """Fast evaluation features (M3 candidate; gate by 1000-state comparison).

    With MLX core inputs this uses the device twins
    (``battle_features_mx``; 78D also ``counterfactual_features_mx``).  78D
    cf falls back to the CPU reference for non-integer ``attack_multiplier``
    because the ``mx.round`` tie behaviour is not yet verified (see
    ``_device_cf_allowed``).  With NumPy core inputs this is the reference
    path, so pure-CPU checks can exercise it too.
    """

    size = int(track.state_size)
    _validate_track(track)
    if not _is_mlx(track.board_feat):
        return build_eval_states_reference(track)

    mx = _mx()
    if size == 62:
        return _assemble_mx(track, mx, None, None)
    if size in (68, 74):
        battle = _device_battle(
            mx, track, include_downstack=(size == 74)
        )
        return _assemble_mx(track, mx, battle, None)
    if not _device_cf_allowed(track.attack_multiplier):
        return build_eval_states_reference(track)
    battle, cf = _device_78_features(mx, track)
    return _assemble_mx(track, mx, battle, cf)


# ---------------------------------------------------------------------------
# Host-side candidate-count helpers (M2 compaction plan)
# ---------------------------------------------------------------------------

_LEGAL_COUNTS = np.asarray(LEGAL_CANDIDATE_COUNTS, dtype=np.int64)
_MAX_LEGAL_PER_PIECE = int(_LEGAL_COUNTS.max())
# Experimental denser rung set for the host capacity ladder (M2 follow-up).
# It covers the empirically observed candidate-upper range (mean ~0.638*max,
# p99 ~0.70*max, structural max = max legal count * n_envs * tracks) while
# keeping the top rung >= the structural maximum.  Enabled only when
# ``FAST_TRAINER_LADDER=dense`` is set in the environment; the default ladder
# is unchanged so existing tests/behaviour are unaffected.
_DENSE_LADDER_RATIOS = (0.62, 0.65, 0.687, 0.72, 1.0)


def _as_mask(mask: Any, B: int, name: str) -> np.ndarray:
    if mask is None:
        return np.ones(B, dtype=bool)
    arr = np.asarray(mask, dtype=bool).reshape(-1)
    if arr.shape != (B,):
        raise ValueError(f"{name} must have shape ({B},), got {arr.shape}")
    return arr


def _as_piece_ids(piece_ids: Any, B: int, name: str) -> np.ndarray:
    arr = np.asarray(piece_ids, dtype=np.int64).reshape(-1)
    if arr.shape != (B,):
        raise ValueError(f"{name} must have shape ({B},), got {arr.shape}")
    if B and (arr.min() < 0 or arr.max() >= len(LEGAL_CANDIDATE_COUNTS)):
        raise ValueError(f"{name} contains invalid piece ids")
    return arr


def candidate_upper(
    piece_ids: Any,
    env_mask: Any | None = None,
    *,
    swap_piece_ids: Any | None = None,
    swap_mask: Any | None = None,
    legal_counts: Sequence[int] = LEGAL_CANDIDATE_COUNTS,
) -> int:
    """Host-side upper bound on the number of legal candidate rows.

    ``piece_ids`` are the current-track piece ids (0..6) for the complete
    arena batch.  ``swap_piece_ids`` (optional) are the swap-track piece ids;
    ``swap_mask`` optionally selects the envs whose swap track is active
    (e.g. ``can_hold`` in the external tournament; default = ``env_mask``).
    The upper bound is exact whenever a piece's spawn is not blocked (the
    normal case) and is always safe: top-out can only reduce the number of
    legal move-table slots.

    All inputs are host data (NumPy/list); do not pass device arrays here.
    """

    ids = np.asarray(piece_ids, dtype=np.int64).reshape(-1)
    B = ids.shape[0]
    counts = np.asarray(legal_counts, dtype=np.int64).reshape(-1)
    if counts.shape != (len(LEGAL_CANDIDATE_COUNTS),):
        raise ValueError("legal_counts must have 7 entries")
    ids = _as_piece_ids(ids, B, "piece_ids")
    sel = _as_mask(env_mask, B, "env_mask")
    total = int(counts[ids][sel].sum())
    if swap_piece_ids is not None:
        sids = _as_piece_ids(swap_piece_ids, B, "swap_piece_ids")
        sm = sel if swap_mask is None else (sel & _as_mask(swap_mask, B, "swap_mask"))
        total += int(counts[sids][sm].sum())
    return total


def bucket_ladder(
    n_envs: int,
    tracks: int = TRACKS,
    *,
    align: int = 128,
    low_ratio: float = 0.72,
    mid_ratio: float = 0.88,
) -> tuple[int, ...]:
    """Fixed compile-shape capacities for a role of ``n_envs`` x ``tracks``.

    ``max_rows = max(legal_counts) * n_envs * tracks`` is the structural upper
    bound.  The ladder is ``{ceil(0.72*max_rows), ceil(0.88*max_rows),
    ceil(max_rows)}`` rounded up to ``align`` and de-duplicated.  Canonical
    results (B=128, T=2): learner n=115 -> (5632, 6912, 7936); sparring n=13
    -> (640, 896); eval role n=64 -> (3200, 3840, 4352); full n=128 ->
    (6272, 7680, 8704).  These ratios were picked by Monte Carlo on the
    piece-count distribution (see M0 report); they are just a ladder, not a
    correctness contract.

    With ``FAST_TRAINER_LADDER=dense`` the ladder instead uses the rung
    ratios ``(0.62, 0.65, 0.687, 0.72, 1.0)``, giving canonical learner n=115
    -> (4864, 5120, 5376, 5632, 7936), sparring n=13 -> (640, 896), eval
    role n=64 -> (2816, 2944, 3072, 3200, 4352).  Every rung is still a
    capacity >= the actual candidate-upper when selected, and the top rung
    is still >= the structural maximum, so safety/exactness is unchanged;
    only padding and the compile-shape set change.  This is an experiment
    hook for A/B measurements; the default ladder stays unchanged.
    """

    n_envs = int(n_envs)
    tracks = int(tracks)
    align = int(align)
    if n_envs <= 0:
        raise ValueError(f"n_envs must be positive, got {n_envs}")
    if tracks not in (1, 2):
        raise ValueError(f"tracks must be 1 or 2, got {tracks}")
    if align <= 0:
        raise ValueError(f"align must be positive, got {align}")
    if not (0.0 < low_ratio <= mid_ratio <= 1.0):
        raise ValueError("ratios must satisfy 0 < low <= mid <= 1")
    max_rows = _MAX_LEGAL_PER_PIECE * n_envs * tracks

    def _up(ratio: float) -> int:
        return int(np.ceil(ratio * max_rows / align)) * align

    dense = os.environ.get("FAST_TRAINER_LADDER", "default").strip().lower() in (
        "dense",
        "tight",
        "1",
        "true",
    )
    if dense:
        caps = {_up(r) for r in _DENSE_LADDER_RATIOS}
    else:
        caps = {_up(low_ratio), _up(mid_ratio), _up(1.0)}
    return tuple(sorted(int(c) for c in caps))


def bucket_capacity(
    upper: int, n_envs: int, tracks: int = TRACKS
) -> int:
    """Smallest fixed ladder capacity >= ``upper`` for this role shape."""

    upper = int(upper)
    if upper < 0:
        raise ValueError(f"upper must be non-negative, got {upper}")
    if int(n_envs) <= 0:
        return 0
    ladder = bucket_ladder(n_envs, tracks)
    if upper <= ladder[0]:
        return ladder[0]
    for cap in ladder:
        if upper <= cap:
            return int(cap)
    raise ValueError(
        f"candidate upper {upper} exceeds ladder maximum {ladder[-1]} for "
        f"n_envs={n_envs}, tracks={tracks}"
    )


def compact_capacity(
    piece_ids: Any,
    env_mask: Any | None = None,
    *,
    swap_piece_ids: Any | None = None,
    swap_mask: Any | None = None,
    tracks: int = TRACKS,
    legal_counts: Sequence[int] = LEGAL_CANDIDATE_COUNTS,
) -> int:
    """Fixed-ladder bucket capacity for one ``score_tracks(mode='compact')`` call.

    Convenience wrapper around ``candidate_upper`` + ``bucket_capacity`` so a
    caller can pre-compute (and log) the exact bucket that ``score_tracks``
    will use.  For the canonical training split with ``tracks=2``:
    learner (n=115) -> one of (5632, 6912, 7936); sparring (n=13) -> one of
    (640, 896).  Returns 0 when the env selection is empty.
    """

    ids = np.asarray(piece_ids, dtype=np.int64).reshape(-1)
    B = ids.shape[0]
    sel = _as_mask(env_mask, B, "env_mask")
    n_envs = int(sel.sum())
    if n_envs == 0:
        return 0
    upper = candidate_upper(
        ids,
        sel,
        swap_piece_ids=swap_piece_ids,
        swap_mask=swap_mask,
        legal_counts=legal_counts,
    )
    return bucket_capacity(upper, n_envs, tracks)
