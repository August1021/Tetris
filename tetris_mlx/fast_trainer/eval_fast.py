"""Evaluation and tournament interfaces for the fast trainer rewrite.

M1 reference + M3 fast paths
----------------------------
``mode="reference"`` mirrors the legacy evaluation/tournament semantics
exactly.  ``mode="fast"`` adds the M3 device-feature / compact-inference and
batched paths behind the same interfaces and record/JSON contracts.  Both
modes preserve the same semantic invariants; only the execution strategy
changes.  The reference path remains available as the parity oracle and the
rollback switch.

Two different hold semantics are preserved on purpose:

* Internal evaluation (``evaluate_battle_vs_baseline``) computes both the
  current and swap tracks (T=2), allows a hold on every step (there is no
  ``can_hold`` gate), and advances every environment's pointer by exactly one
  each step.  Its ``BattleArena`` is never reset before the first step and is
  shared by all pairs in a batch; a pair that finishes early keeps stepping as
  a "zombie" (arena state is reset by ``process_step``, but board / hold /
  pointer are not) and keeps consuming the shared arena RNG.  Only the first
  completion of each pair is recorded.
* External tournament (``run_tournament_fast``) creates a fresh engine, arena,
  piece stream and match state for every match.  Arena RNG is always
  ``default_rng(20260904)``; the piece stream is ``default_rng(seed)`` with one
  shared raw stream per match.  ``can_hold`` locks a hold for one step,
  ``advance_stream`` consumes an extra piece on the first (empty-slot) hold,
  and a top-out placement does not lock a board.

The reference implementation reuses the legacy CPU feature functions and
``MLXValueModel``; the fast path uses Agent 1's ``build_eval_states`` and
``score_tracks``.  MLX-dependent imports are lazy: importing this module only
imports NumPy and pure-NumPy helpers.

Cross78d / cross78d_wp / board2d_cross78d checkpoints
-----------------------------------------------------
``_load_model`` (used by ``run_tournament_fast`` and therefore
``tools/tournament_battle_fast.py``) reads ``meta_arch`` from the checkpoint
and loads ``meta_arch='cross78d'`` / ``'cross78d_wp'`` archives as
``CrossActionValueNet`` (the model restores an optional win-prob head from the
archive) and ``meta_arch='board2d_cross78d'`` archives as
``Board2DCrossActionValueNet``; the standard MLP loader is untouched for every
other archive.  ``load_weights`` / ``score_tracks`` carry and dispatch the
special models: cross values come from ``values_mlx``; board2d values need
bitpacked afterstate boards and are scored as S12 base + valid-only spatial
ΔQ (+ optional wp).  Fast internal evaluation and fast tournament therefore
evaluate the complete model; ``_eval_one_batch_reference`` and
``play_match_reference`` use cross/board2d-aware forwards for the same
checkpoints.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

# Internal evaluation seeds (tools/train_mlx_selfplay.py:_eval_one_batch).
EVAL_ARENA_SEED_BASE = 1000
EVAL_STREAM_SEED_BASE = 2000
# The internal evaluator does not pass attack_multiplier to BattleArena; the
# constructor default is 2.0 and must stay 2.0 regardless of training flags.
EVAL_ATTACK_MULTIPLIER = 2.0

# External tournament constants (tools/tournament_battle.py).
TOURNAMENT_ARENA_SEED = 20260904
TOURNAMENT_SEED_STEP = 103
TOURNAMENT_SCHEMA = "tetris.tournament_fast.v1"


# ---------------------------------------------------------------------------
# Pure-Python / NumPy helpers (CPU-only, no MLX import)
# ---------------------------------------------------------------------------


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval, identical to the legacy helpers.

    Returns a ``(low, high)`` pair in the 0..1 range.  ``n == 0`` returns the
    uninformative ``(0.0, 1.0)`` interval, matching the legacy code.
    """
    if n <= 0:
        return (0.0, 1.0)
    p = wins / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = (z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


# The legacy tournament module calls this function ``wilson``.  Keep the alias
# available to tests and scripts that mirror that naming.
wilson = wilson_interval


def _check_batch_size(batch_size: int) -> int:
    batch_size = int(batch_size)
    if batch_size < 2 or batch_size % 2 != 0:
        raise ValueError(
            f"batch_size must be an even integer >= 2, got {batch_size!r}"
        )
    return batch_size


def eval_num_batches(batch_size: int, num_matches: int) -> int:
    """Exact legacy ``n_batches`` formula.

    The legacy code uses ``batch_pairs = B // 2`` and therefore:

        n_batches = max(1, ceil(num_matches / (2 * batch_pairs)))

    For even B this equals ``max(1, ceil(num_matches / B))``.
    """
    batch_size = _check_batch_size(batch_size)
    batch_pairs = batch_size // 2
    return max(1, int(np.ceil(num_matches / (2 * batch_pairs))))


def eval_match_count(batch_size: int, num_matches: int) -> int:
    """Actual number of matches run by the internal evaluator (never clipped)."""
    batch_size = _check_batch_size(batch_size)
    batch_pairs = batch_size // 2
    return eval_num_batches(batch_size, num_matches) * 2 * batch_pairs


def iter_eval_batch_specs(batch_size: int, num_matches: int) -> Iterable[dict[str, Any]]:
    """Yield ``(batch_index, swap, arena_seed, stream_seed)`` specifications.

    The order matches the legacy nested loop: for each batch i, swap=False is
    run first, then swap=True.  ``swap=False`` puts the learner in the even
    (left) seats; ``swap=True`` puts the learner in the odd (right) seats.
    """
    batch_size = _check_batch_size(batch_size)
    batch_pairs = batch_size // 2
    n_batches = eval_num_batches(batch_size, num_matches)
    for batch_index in range(n_batches):
        for swap in (False, True):
            yield {
                "batch_index": batch_index,
                "swap": swap,
                "arena_seed": EVAL_ARENA_SEED_BASE + 2 * batch_index + int(swap),
                "stream_seed": EVAL_STREAM_SEED_BASE + 2 * batch_index + int(swap),
                "batch_pairs": batch_pairs,
                "batch_size": batch_size,
            }


def _encode_hold_onehot_batch(hold_ids: Sequence[Any]) -> np.ndarray:
    """Vectorised 8D hold one-hot, matching the legacy helper exactly.

    Slot 0 is the "empty hold" indicator (1.0 when there is no held piece);
    slot 1+piece is the one-hot for a held piece 0..6.
    """
    b = len(hold_ids)
    vec = np.zeros((b, 8), dtype=np.float32)
    for i, hid in enumerate(hold_ids):
        if hid is None or hid < 0:
            vec[i, 0] = 1.0
        else:
            vec[i, 1 + int(hid)] = 1.0
    return vec


def resolve_model_path(path: Any) -> Path:
    """Resolve a checkpoint path the way the legacy tournament tool does.

    Relative paths are resolved against the repository root (old tools use
    ``ROOT / p1_path``); absolute paths are kept as-is.
    """
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def tournament_seed(base_seed: int, seed_index: int) -> int:
    """Seed recurrence used by the legacy tournament."""
    return int(base_seed) + int(seed_index) * TOURNAMENT_SEED_STEP


def _build_tournament_work_items(
    matches: int, base_seed: int
) -> list[tuple[int, int]]:
    """All ``(seed, seat)`` work items in legacy loop order."""
    items: list[tuple[int, int]] = []
    for i in range(int(matches)):
        seed = tournament_seed(base_seed, i)
        items.append((seed, 0))
        items.append((seed, 1))
    return items


def _batch_work_items(
    items: Sequence[tuple[int, int]], batch_matches: int
) -> list[list[tuple[int, int]]]:
    """Split work items into batches without reordering or dropping any item."""
    batch_matches = int(batch_matches)
    if batch_matches < 1:
        raise ValueError(f"batch_matches must be >= 1, got {batch_matches!r}")
    items = list(items)
    return [
        items[pos:pos + batch_matches]
        for pos in range(0, len(items), batch_matches)
    ]


def _match_can_step(
    raw_len: int, ptr_left: int, ptr_right: int, step: int, max_steps: int
) -> bool:
    """Legacy ``play_match`` while-condition, with per-match counters."""
    return (
        int(step) < int(max_steps)
        and int(ptr_left) < int(raw_len) - 5
        and int(ptr_right) < int(raw_len) - 5
    )


def _effective_tournament_slots(item_count: int, batch_matches: int) -> int:
    """Concurrent match slots for the batched tournament runner."""
    return min(int(batch_matches), int(item_count))


def _fast_engine_envs(slots_per_batch: int) -> int:
    """Engine batch size for the batched tournament runner.

    M3 QA isolated an upstream device-feature/engine nondeterminism at B=4
    (n_envs=4): repeated ``build_eval_states`` on the same B=4 TrackInputs can
    drift to 1.0/1.7e38/NaN even with identical score modes.  Pad the engine
    batch to at least 8 envs; extra env rows are always inactive/zero, never
    own an arena, never consume RNG and never enter records.  This leaves all
    runs with >=4 concurrent matches (including 20/100/1200-match benchmarks)
    unchanged, while bm=1/2/3/4 use the proven B=8 shape.
    """
    return max(2 * int(slots_per_batch), 8)


def _hold_transition(
    hold_piece: int | None,
    can_hold: bool,
    use_hold: bool,
    p_curr: int,
) -> tuple[int | None, bool, bool]:
    """Legacy ``step_agent`` hold/pointer transition.

    Returns ``(new_hold, new_can_hold, advance_stream)``.  A hold is only
    applied when ``can_hold`` is true.  The caller advances ``ptr`` by
    ``1 + int(advance_stream)``, matching the old ``if adv: ptr += 1; ptr += 1``.
    """
    if bool(use_hold) and bool(can_hold):
        return int(p_curr), False, hold_piece is None
    return hold_piece, True, False


def _ensure_compact_capacity(capacity: int, n_selected: int) -> int:
    """Conservative capacity floor for the tiny n_selected=2 model groups.

    ``bucket_ladder(2, 2)`` is ``(128, 256)`` while the structural upper bound
    is ``2 * 2 * 34 = 136``.  The argsort compact path has no host-side
    under-capacity check, so keep the n_selected=2 group on the 256 bucket
    (covers the structural maximum) instead of ever selecting the 128 rung.
    Other group sizes are unchanged; the canonical n_selected=64 path is not
    affected.
    """
    cap = int(capacity)
    if int(n_selected) == 2:
        cap = max(cap, 256)
    return cap


def _fast_score_mode(default: str, env_name: str) -> str:
    """Resolve an optional M3 bisection override from the environment.

    Production defaults stay ``compact``.  The environment switches exist only
    so QA can bisect a compact-only mismatch (e.g. use ``subset``/``reference``
    scoring while keeping the batched engine/features/arena path identical).
    """
    value = os.environ.get(env_name, "").strip().lower()
    if not value:
        return default
    if value not in ("reference", "subset", "compact"):
        raise ValueError(
            f"{env_name} must be reference, subset or compact, got {value!r}"
        )
    return value


def normalize_winner(seat: int, raw_winner: int | None) -> int | None:
    """Normalize a legacy left-seat winner to p1/p2 coordinates.

    Legacy ``play_match`` returns a winner in ``{0, 1, None}`` relative to the
    *left* seat.  Seat 0 has p1 on the left; seat 1 has p2 on the left.
    """
    seat = int(seat)
    if seat not in (0, 1):
        raise ValueError(f"seat must be 0 or 1, got {seat!r}")
    if raw_winner is None:
        return None
    raw_winner = int(raw_winner)
    if raw_winner not in (0, 1):
        raise ValueError(f"raw_winner must be None, 0 or 1, got {raw_winner!r}")
    return raw_winner if seat == 0 else 1 - raw_winner


def normalize_attacks(
    seat: int, left_attacks: int, right_attacks: int
) -> tuple[int, int]:
    """Normalize left/right attack totals to ``(p1_attacks, p2_attacks)``."""
    seat = int(seat)
    if seat not in (0, 1):
        raise ValueError(f"seat must be 0 or 1, got {seat!r}")
    left_attacks = int(left_attacks)
    right_attacks = int(right_attacks)
    if seat == 0:
        return left_attacks, right_attacks
    return right_attacks, left_attacks


@dataclass(frozen=True)
class MatchRecord:
    """One tournament match in normalized p1/p2 coordinates."""

    seed: int
    seat: int           # 0: p1 on the left; 1: p2 on the left
    winner: int | None  # 0=p1, 1=p2, None=draw
    steps: int
    atk1: int           # p1's total attacks_sent
    atk2: int           # p2's total attacks_sent

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _summarize_records(records: Sequence[MatchRecord]) -> dict[str, Any]:
    """Derive old-tool summary statistics from normalized records.

    ``w1``/``w2`` are p1/p2 wins.  ``lo``/``hi`` are 0..1 Wilson bounds over
    decisive matches only.  ``avg_*`` denominators include draws (old tool's
    ``n = w1 + w2 + draws``).  For an empty record set, ``avg_steps`` is NaN to
    mirror the legacy ``np.mean([])`` behavior while attack means are 0.
    """
    records = list(records)
    w1 = sum(1 for r in records if r.winner == 0)
    w2 = sum(1 for r in records if r.winner == 1)
    draws = sum(1 for r in records if r.winner is None)
    n = len(records)
    decisive = w1 + w2
    lo, hi = wilson_interval(w1, decisive) if decisive else (0.0, 1.0)
    if n:
        avg_atk1 = sum(int(r.atk1) for r in records) / n
        avg_atk2 = sum(int(r.atk2) for r in records) / n
        avg_steps = sum(int(r.steps) for r in records) / n
    else:
        avg_atk1 = 0.0
        avg_atk2 = 0.0
        avg_steps = float("nan")
    return {
        "w1": int(w1),
        "w2": int(w2),
        "draws": int(draws),
        "decisive": int(decisive),
        "n": int(n),
        "lo": float(lo),
        "hi": float(hi),
        "avg_atk1": float(avg_atk1),
        "avg_atk2": float(avg_atk2),
        "avg_steps": float(avg_steps),
    }


def _sort_and_validate_records(records: Iterable[MatchRecord]) -> list[MatchRecord]:
    """Return records sorted by ``(seed, seat)`` after uniqueness/field checks."""
    out = list(records)
    for rec in out:
        if not isinstance(rec, MatchRecord):
            raise TypeError(f"expected MatchRecord, got {type(rec)!r}")
        if int(rec.seat) not in (0, 1):
            raise ValueError(f"invalid seat {rec.seat!r} for seed {rec.seed!r}")
        if rec.winner is not None and int(rec.winner) not in (0, 1):
            raise ValueError(
                f"invalid winner {rec.winner!r} for seed {rec.seed!r}, seat {rec.seat!r}"
            )
    out.sort(key=lambda r: (int(r.seed), int(r.seat)))
    keys = [(int(r.seed), int(r.seat)) for r in out]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (seed, seat) MatchRecord entries")
    return out


def _record_json_dict(rec: MatchRecord) -> dict[str, Any]:
    """JSON-friendly record with native Python ints / None."""
    return {
        "seed": int(rec.seed),
        "seat": int(rec.seat),
        "winner": None if rec.winner is None else int(rec.winner),
        "steps": int(rec.steps),
        "atk1": int(rec.atk1),
        "atk2": int(rec.atk2),
    }


def _build_tournament_json_payload(
    meta: dict[str, Any],
    records: Sequence[MatchRecord],
    summary: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        "schema": TOURNAMENT_SCHEMA,
        "meta": meta,
        "records": [_record_json_dict(r) for r in records],
        "summary": summary,
    }
    return payload


# ---------------------------------------------------------------------------
# Internal evaluation (M1 reference path)
# ---------------------------------------------------------------------------


def _eval_one_batch_reference(
    learner,
    baseline,
    engine,
    state_size: int,
    max_steps: int,
    arena_seed: int,
    stream_seed: int,
    swap_seats: bool = False,
    *,
    collect_records: list[dict[str, Any]] | None = None,
    batch_index: int = 0,
):
    """Exact M1 reference of the legacy ``_eval_one_batch``.

    This is a line-by-line semantic port of ``tools/train_mlx_selfplay.py``'s
    ``_eval_one_batch`` with optional per-match debug records.  It deliberately
    does not use Agent 1's fast/device features yet; M3 will switch to the
    feature/inference backend after parity is established.
    """
    import mlx.core as mx
    from src.ai.mlx_model import MLXValueModel
    from tetris_mlx.battle_engine import (
        BattleArena,
        compute_action_counterfactual_features,
        compute_battle_features_batch,
    )
    from tetris_mlx.context import compute_lookahead_context
    from tetris_mlx.fast_trainer.inference import is_board2d_model, load_weights
    from tools.train_mlx_probe import SevenBagStream

    if is_board2d_model(learner) or is_board2d_model(baseline):
        # Board2D checkpoints need afterstate bitpacked boards for both tracks
        # simultaneously (cross-action pooling); the batched fast evaluator is
        # the reference-equivalent implementation for this architecture.
        return _eval_one_batch_fast(
            learner,
            baseline,
            engine,
            state_size,
            max_steps,
            arena_seed,
            stream_seed,
            swap_seats=swap_seats,
            collect_records=collect_records,
            batch_index=batch_index,
        )

    B = int(engine.batch_size)
    _check_batch_size(B)
    num_matches = B // 2

    # NOTE: no initial reset_pair/reset_all here.  The legacy evaluator starts
    # with pending_hole_col == 0 and does not consume arena RNG before the first
    # process_step.  attack_multiplier is fixed at 2.0 (constructor default in
    # the legacy evaluator), independent of the training CLI flag.
    arena = BattleArena(
        batch_size=B,
        max_steps=max_steps,
        rng=np.random.default_rng(arena_seed),
        attack_multiplier=EVAL_ATTACK_MULTIPLIER,
    )
    eval_stream = SevenBagStream(np.random.default_rng(stream_seed), num_matches)

    # Fair pairing: pair k has learner at 2k, baseline at 2k+1, sharing an
    # identical piece stream.  Each pair gets its own column from the batched
    # SevenBagStream call (do not replace this with per-pair RNGs).
    raw_pieces = eval_stream.next(max_steps + 20)
    paired_pieces = np.zeros((max_steps + 20, B), dtype=np.int32)
    for p in range(num_matches):
        paired_pieces[:, p * 2] = raw_pieces[:, p]
        paired_pieces[:, p * 2 + 1] = raw_pieces[:, p]

    ctx_np = np.zeros((max_steps + 7, B, 24), dtype=np.float32)
    for b_i in range(B):
        ctx_np[:, b_i, :] = compute_lookahead_context(
            paired_pieces[:, b_i:b_i + 1], steps=max_steps + 7
        )[:, 0, :]

    boards = mx.zeros((B, 20, 10), dtype=mx.int32)
    hold_pieces = [None] * B
    ptrs = np.zeros(B, dtype=np.int32)

    learner_snapshot = load_weights(learner)
    baseline_snapshot = load_weights(baseline)
    learner_cross = learner_snapshot.cross_model
    baseline_cross = baseline_snapshot.cross_model
    learner_weights = learner_snapshot.arrays
    baseline_weights = baseline_snapshot.arrays

    step = 0
    learner_wins = 0
    baseline_wins = 0
    draws = 0
    match_finished = np.zeros(num_matches, dtype=bool)
    learner_attacks = np.zeros(num_matches, dtype=np.int32)
    learner_offsets = np.zeros(num_matches, dtype=np.int32)
    learner_in_even = not swap_seats

    while not np.all(match_finished) and step < max_steps:
        step += 1
        _cols = np.arange(B)
        p_curr = paired_pieces[ptrs, _cols].astype(np.int32)
        p_next = paired_pieces[ptrs + 1, _cols].astype(np.int32)
        ctx_curr = ctx_np[ptrs, _cols].astype(np.float32)

        # Track 1: current piece.
        f_curr, v_curr, l_curr, m_curr, off_curr, land_curr = engine.step_compact(
            boards, mx.array(p_curr, dtype=mx.int32)
        )
        ctx_40 = mx.broadcast_to(
            mx.array(ctx_curr, dtype=mx.float32)[:, None, :], (B, 40, 24)
        )
        h_vec = _encode_hold_onehot_batch(hold_pieces)
        h_40 = mx.broadcast_to(
            mx.array(h_vec, dtype=mx.float32)[:, None, :], (B, 40, 8)
        )

        boards_np = np.asarray(boards, dtype=np.int32)
        if state_size == 78:
            b_feats = compute_battle_features_batch(
                arena.pending_garbage,
                arena.b2b,
                arena.attacks_sent,
                boards_np,
                include_downstack=True,
            )
            b_40 = mx.broadcast_to(
                mx.array(b_feats, dtype=mx.float32)[:, None, :], (B, 40, 12)
            )
            cf_feats = compute_action_counterfactual_features(
                boards_np,
                np.asarray(l_curr, dtype=np.int32),
                arena.pending_garbage,
                arena.b2b,
                attack_multiplier=arena.attack_multiplier,
                landing_cand=np.asarray(land_curr),
                off_cand=np.asarray(off_curr),
            )
            cf_40 = mx.array(cf_feats, dtype=mx.float32)
            all_curr = mx.concatenate(
                [f_curr[:, :, :20], ctx_40, h_40, f_curr[:, :, 20:30], b_40, cf_40],
                axis=-1,
            )
        elif state_size == 74:
            b_feats = compute_battle_features_batch(
                arena.pending_garbage,
                arena.b2b,
                arena.attacks_sent,
                boards_np,
                include_downstack=True,
            )
            b_40 = mx.broadcast_to(
                mx.array(b_feats, dtype=mx.float32)[:, None, :], (B, 40, 12)
            )
            all_curr = mx.concatenate(
                [f_curr[:, :, :20], ctx_40, h_40, f_curr[:, :, 20:30], b_40],
                axis=-1,
            )
        elif state_size == 68:
            b_feats = compute_battle_features_batch(
                arena.pending_garbage,
                arena.b2b,
                arena.attacks_sent,
                boards_np,
                include_downstack=False,
            )
            b_40 = mx.broadcast_to(
                mx.array(b_feats, dtype=mx.float32)[:, None, :], (B, 40, 6)
            )
            all_curr = mx.concatenate(
                [f_curr[:, :, :20], ctx_40, h_40, f_curr[:, :, 20:30], b_40],
                axis=-1,
            )
        else:
            all_curr = mx.concatenate(
                [f_curr[:, :, :20], ctx_40, h_40, f_curr[:, :, 20:30]], axis=-1
            )
        flat_curr = all_curr.reshape((B * 40, state_size))

        # Evaluate learner and baseline on the full batch exactly as the legacy
        # evaluator does; the seat mask below selects the relevant values.
        if learner_cross is not None:
            # Cross78d: base + residual via the model (never drop the branch).
            vals_learner = learner_cross.values_mlx(
                all_curr[..., : learner_snapshot.state_size]
            ).reshape((B, 40))
        else:
            in_learner = (
                flat_curr
                if learner_weights[0].shape[0] == state_size
                else flat_curr[:, :learner_weights[0].shape[0]]
            )
            vals_learner = MLXValueModel.values_from_weights(
                mx, in_learner, learner_weights
            ).reshape((B, 40))
        if baseline_cross is not None:
            vals_baseline = baseline_cross.values_mlx(
                all_curr[..., : baseline_snapshot.state_size]
            ).reshape((B, 40))
        else:
            in_baseline = flat_curr[:, :baseline_weights[0].shape[0]]
            vals_baseline = MLXValueModel.values_from_weights(
                mx, in_baseline, baseline_weights
            ).reshape((B, 40))

        even_mask = mx.arange(B)[:, None] % 2 == 0
        learner_in_even = not swap_seats
        if learner_in_even:
            vals_curr = mx.where(even_mask, vals_learner, vals_baseline)
        else:
            vals_curr = mx.where(even_mask, vals_baseline, vals_learner)
        vals_curr = mx.where(v_curr, vals_curr, mx.array(-1e30, dtype=mx.float32))

        best_pick_curr = mx.argmax(vals_curr, axis=1)
        best_val_curr = mx.take_along_axis(
            vals_curr, best_pick_curr[:, None], axis=1
        )[:, 0]

        # Track 2: swap/hold piece.  The legacy evaluator always computes this
        # track and has no can_hold lock; use_hold is a strict comparison.
        p_swap = np.array(
            [
                (p_next[b_i] if hold_pieces[b_i] is None else hold_pieces[b_i])
                for b_i in range(B)
            ],
            dtype=np.int32,
        )
        swap_ctx = np.array(
            [
                (ctx_np[ptrs[b_i] + 1, b_i] if hold_pieces[b_i] is None else ctx_curr[b_i])
                for b_i in range(B)
            ],
            dtype=np.float32,
        )

        f_swap, v_swap, l_swap, m_swap, off_swap, land_swap = engine.step_compact(
            boards, mx.array(p_swap, dtype=mx.int32)
        )
        ctx_40_s = mx.broadcast_to(
            mx.array(swap_ctx, dtype=mx.float32)[:, None, :], (B, 40, 24)
        )
        h_vec_s = _encode_hold_onehot_batch([p_curr[b_i] for b_i in range(B)])
        h_40_s = mx.broadcast_to(
            mx.array(h_vec_s, dtype=mx.float32)[:, None, :], (B, 40, 8)
        )
        if state_size == 78:
            cf_swap_feats = compute_action_counterfactual_features(
                boards_np,
                np.asarray(l_swap, dtype=np.int32),
                arena.pending_garbage,
                arena.b2b,
                attack_multiplier=arena.attack_multiplier,
                landing_cand=np.asarray(land_swap),
                off_cand=np.asarray(off_swap),
            )
            cf_40_s = mx.array(cf_swap_feats, dtype=mx.float32)
            all_swap = mx.concatenate(
                [f_swap[:, :, :20], ctx_40_s, h_40_s, f_swap[:, :, 20:30], b_40, cf_40_s],
                axis=-1,
            )
        elif state_size == 74:
            all_swap = mx.concatenate(
                [f_swap[:, :, :20], ctx_40_s, h_40_s, f_swap[:, :, 20:30], b_40],
                axis=-1,
            )
        elif state_size == 68:
            all_swap = mx.concatenate(
                [f_swap[:, :, :20], ctx_40_s, h_40_s, f_swap[:, :, 20:30], b_40],
                axis=-1,
            )
        else:
            all_swap = mx.concatenate(
                [f_swap[:, :, :20], ctx_40_s, h_40_s, f_swap[:, :, 20:30]],
                axis=-1,
            )
        flat_swap = all_swap.reshape((B * 40, state_size))

        if learner_cross is not None:
            vals_l_swap = learner_cross.values_mlx(
                all_swap[..., : learner_snapshot.state_size]
            ).reshape((B, 40))
        else:
            in_l_swap = (
                flat_swap
                if learner_weights[0].shape[0] == state_size
                else flat_swap[:, :learner_weights[0].shape[0]]
            )
            vals_l_swap = MLXValueModel.values_from_weights(
                mx, in_l_swap, learner_weights
            ).reshape((B, 40))
        if baseline_cross is not None:
            vals_b_swap = baseline_cross.values_mlx(
                all_swap[..., : baseline_snapshot.state_size]
            ).reshape((B, 40))
        else:
            in_b_swap = flat_swap[:, :baseline_weights[0].shape[0]]
            vals_b_swap = MLXValueModel.values_from_weights(
                mx, in_b_swap, baseline_weights
            ).reshape((B, 40))
        if learner_in_even:
            vals_swap = mx.where(even_mask, vals_l_swap, vals_b_swap)
        else:
            vals_swap = mx.where(even_mask, vals_b_swap, vals_l_swap)
        vals_swap = mx.where(v_swap, vals_swap, mx.array(-1e30, dtype=mx.float32))

        best_pick_swap = mx.argmax(vals_swap, axis=1)
        best_val_swap = mx.take_along_axis(
            vals_swap, best_pick_swap[:, None], axis=1
        )[:, 0]

        use_hold = best_val_swap > best_val_curr
        use_hold_np = np.asarray(use_hold, dtype=bool)

        chosen_picks = mx.where(use_hold, best_pick_swap, best_pick_curr)
        placed_pieces = mx.where(
            use_hold, mx.array(p_swap, dtype=mx.int32), mx.array(p_curr, dtype=mx.int32)
        )
        m_used = mx.where(use_hold[:, None, None], m_swap, m_curr)
        off_used = mx.where(use_hold[:, None, None, None], off_swap, off_curr)
        land_used = mx.where(use_hold[:, None], land_swap, land_curr)
        v_used = mx.where(use_hold[:, None], v_swap, v_curr)

        next_boards, _, _ = engine.select_board(
            boards, placed_pieces, chosen_picks, m_used, off_used, land_used, v_used
        )
        mx.eval(next_boards)

        l_chosen = mx.where(use_hold[:, None], l_swap, l_curr)
        lines_cleared = np.asarray(
            mx.take_along_axis(l_chosen, chosen_picks[:, None], axis=1)[:, 0],
            dtype=np.int32,
        )
        f_chosen = mx.where(use_hold[:, None, None], f_swap, f_curr)
        total_filled = np.asarray(
            mx.take_along_axis(f_chosen[:, :, 3], chosen_picks[:, None], axis=1)[:, 0],
            dtype=np.float32,
        )
        is_pc = (lines_cleared > 0) & (total_filled == 0.0)

        v_chosen = np.asarray(
            mx.take_along_axis(v_used, chosen_picks[:, None], axis=1)[:, 0], dtype=bool
        )
        top_outs = ~v_chosen

        # Legacy hold/pointer update.  The old `if hold_pieces[b] is None`
        # branch inside the assignment was unreachable; net behavior is:
        # record the current piece for use_hold envs and advance every ptr +1.
        for b_i in range(B):
            if use_hold_np[b_i]:
                hold_pieces[b_i] = int(p_curr[b_i])
        ptrs += 1

        # Process battle step in the shared arena.  This may mutate top_outs
        # in place (garbage push kills a player) and may reset completed pairs.
        boards_np = np.asarray(next_boards, dtype=np.int32)
        updated_boards, atks, dredged, match_dones, _ = arena.process_step(
            boards_np, lines_cleared, is_pc, top_outs
        )

        boards = mx.array(updated_boards, dtype=mx.int32)

        for p in range(num_matches):
            if not match_finished[p] and match_dones[p * 2]:
                match_finished[p] = True
                p_a = p * 2
                p_b = p * 2 + 1
                # top_outs is post-process_step here, matching legacy.
                dead_a = bool(top_outs[p_a])
                dead_b = bool(top_outs[p_b])
                if learner_in_even:
                    dead_learner, dead_other = dead_a, dead_b
                    seat_learner = p_a
                else:
                    dead_learner, dead_other = dead_b, dead_a
                    seat_learner = p_b
                if dead_learner and not dead_other:
                    baseline_wins += 1
                    outcome = "baseline"
                elif dead_other and not dead_learner:
                    learner_wins += 1
                    outcome = "learner"
                else:
                    draws += 1
                    outcome = "draw"
                learner_attacks[p] = arena.attacks_sent[seat_learner]
                learner_offsets[p] = arena.attacks_offset[seat_learner]
                if collect_records is not None:
                    collect_records.append(
                        {
                            "batch_index": int(batch_index),
                            "swap": bool(swap_seats),
                            "pair": int(p),
                            "arena_seed": int(arena_seed),
                            "stream_seed": int(stream_seed),
                            "learner_seat": int(seat_learner),
                            "winner": outcome,
                            "steps": int(step),
                            "attacks": int(learner_attacks[p]),
                            "offsets": int(learner_offsets[p]),
                            "finished": True,
                        }
                    )

    # Legacy fallback: pairs still unfinished at the loop bound are draws.
    # In the normal path every first match finishes by max_steps.
    for p in range(num_matches):
        if not match_finished[p]:
            draws += 1
            seat_learner = p * 2 if learner_in_even else p * 2 + 1
            learner_attacks[p] = arena.attacks_sent[seat_learner]
            learner_offsets[p] = arena.attacks_offset[seat_learner]
            if collect_records is not None:
                collect_records.append(
                    {
                        "batch_index": int(batch_index),
                        "swap": bool(swap_seats),
                        "pair": int(p),
                        "arena_seed": int(arena_seed),
                        "stream_seed": int(stream_seed),
                        "learner_seat": int(seat_learner),
                        "winner": "draw",
                        "steps": int(step),
                        "attacks": int(learner_attacks[p]),
                        "offsets": int(learner_offsets[p]),
                        "finished": False,
                    }
                )

    return (
        learner_wins,
        baseline_wins,
        draws,
        learner_attacks,
        learner_offsets,
    )


def _eval_one_batch_fast(
    learner,
    baseline,
    engine,
    state_size: int,
    max_steps: int,
    arena_seed: int,
    stream_seed: int,
    swap_seats: bool = False,
    *,
    collect_records: list[dict[str, Any]] | None = None,
    batch_index: int = 0,
):
    """M3 fast internal-eval batch: device features + Agent 1 T=2 compact score.

    All legacy-mandated semantics are kept identical to the M1 reference:
    T=2 current/swap tracks, hold decision on every step (no can_hold lock),
    initial arena state without reset, shared arena RNG, zombie pairs stepping
    after their first result, fixed attack_multiplier=2.0, post-process_step
    top_out accounting, one shared piece stream per pair, and exactly one
    pointer increment per step.

    The acceleration is limited to:
    * Agent 1 device battle/cf features (``build_eval_states``, full B);
    * Agent 1 ``score_tracks(mode="compact")`` for learner/baseline seats with
      host-numpy env masks and ``compact_capacity`` bucket hints;
    * one ``mx.eval`` barrier per step followed by host reads of only the
      values required by arena/record bookkeeping.
    """
    import mlx.core as mx
    from tetris_mlx.battle_engine import BattleArena
    from tetris_mlx.context import compute_lookahead_context
    from tools.train_mlx_probe import SevenBagStream
    from tetris_mlx.fast_trainer.features import (
        TrackInputs,
        build_eval_states,
        compact_capacity,
    )
    from tetris_mlx.fast_trainer.inference import (
        best_actions,
        is_board2d_model,
        load_weights,
        score_tracks,
    )

    B = int(engine.batch_size)
    _check_batch_size(B)
    num_matches = B // 2

    # Same initial arena state as the legacy evaluator: do NOT reset_pair.
    arena = BattleArena(
        batch_size=B,
        max_steps=max_steps,
        rng=np.random.default_rng(arena_seed),
        attack_multiplier=EVAL_ATTACK_MULTIPLIER,
    )
    eval_stream = SevenBagStream(np.random.default_rng(stream_seed), num_matches)
    raw_pieces = eval_stream.next(max_steps + 20)
    paired_pieces = np.zeros((max_steps + 20, B), dtype=np.int32)
    for p in range(num_matches):
        paired_pieces[:, p * 2] = raw_pieces[:, p]
        paired_pieces[:, p * 2 + 1] = raw_pieces[:, p]

    # Context is column-wise; computing it once per identical pair and
    # duplicating is bit-identical to the legacy per-env loop.
    ctx_pairs = np.zeros((max_steps + 7, num_matches, 24), dtype=np.float32)
    for p in range(num_matches):
        ctx_pairs[:, p, :] = compute_lookahead_context(
            raw_pieces[:, p:p + 1], steps=max_steps + 7
        )[:, 0, :]
    ctx_np = np.repeat(ctx_pairs, 2, axis=1)

    boards = mx.zeros((B, 20, 10), dtype=mx.int32)
    hold_pieces: list[int | None] = [None] * B
    ptrs = np.zeros(B, dtype=np.int32)

    # One fresh snapshot per batch, as in the legacy batch implementation.
    learner_weights = load_weights(learner)
    baseline_weights = load_weights(baseline)
    b2d_learner = is_board2d_model(learner_weights)
    b2d_baseline = is_board2d_model(baseline_weights)
    need_b2d = bool(b2d_learner or b2d_baseline)
    if need_b2d:
        from src.ai.board2d_features import afterstates_t2_packed
        moves_np = np.asarray(engine.moves, dtype=np.int32)
        off_np = np.asarray(engine._action_offsets, dtype=np.int32)
    else:
        afterstates_t2_packed = None
        moves_np = off_np = None

    step = 0
    learner_wins = 0
    baseline_wins = 0
    draws = 0
    match_finished = np.zeros(num_matches, dtype=bool)
    learner_attacks = np.zeros(num_matches, dtype=np.int32)
    learner_offsets = np.zeros(num_matches, dtype=np.int32)
    learner_in_even = not swap_seats
    even_mask_np = (np.arange(B) % 2) == 0
    learner_mask = even_mask_np if learner_in_even else ~even_mask_np
    baseline_mask = ~learner_mask
    if need_b2d:
        b2d_envs = (
            np.arange(B, dtype=np.int64)
            if (b2d_learner and b2d_baseline)
            else np.flatnonzero(
                learner_mask if b2d_learner else baseline_mask
            )
        )
    else:
        b2d_envs = np.zeros((0,), dtype=np.int64)
    score_mode = _fast_score_mode("compact", "FAST_TRAINER_EVAL_SCORE_MODE")

    while not np.all(match_finished) and step < max_steps:
        step += 1
        _cols = np.arange(B)
        p_curr = paired_pieces[ptrs, _cols].astype(np.int32)
        p_next = paired_pieces[ptrs + 1, _cols].astype(np.int32)
        ctx_curr = ctx_np[ptrs, _cols].astype(np.float32)
        h_vec = _encode_hold_onehot_batch(hold_pieces)

        # Current track candidates (legacy MLXBatchEngine, same call shape).
        f_curr, v_curr, l_curr, m_curr, off_curr, land_curr = engine.step_compact(
            boards, mx.array(p_curr, dtype=mx.int32)
        )
        curr_track = TrackInputs(
            state_size=state_size,
            boards=boards,
            board_feat=f_curr,
            valid=v_curr,
            lines=l_curr,
            landing=land_curr,
            ctx=ctx_curr,
            hold_onehot=h_vec,
            pending_garbage=arena.pending_garbage,
            b2b=arena.b2b,
            attacks_sent=arena.attacks_sent,
            attack_multiplier=float(arena.attack_multiplier),
        )

        # Swap track: same "empty hold -> next piece" rule as the legacy
        # evaluator; there is no can_hold gate in internal evaluation.
        p_swap = np.array(
            [
                (p_next[b_i] if hold_pieces[b_i] is None else hold_pieces[b_i])
                for b_i in range(B)
            ],
            dtype=np.int32,
        )
        swap_ctx = np.array(
            [
                (ctx_np[ptrs[b_i] + 1, b_i] if hold_pieces[b_i] is None else ctx_curr[b_i])
                for b_i in range(B)
            ],
            dtype=np.float32,
        )
        f_swap, v_swap, l_swap, m_swap, off_swap, land_swap = engine.step_compact(
            boards, mx.array(p_swap, dtype=mx.int32)
        )
        h_vec_s = _encode_hold_onehot_batch([p_curr[b_i] for b_i in range(B)])
        swap_track = TrackInputs(
            state_size=state_size,
            boards=boards,
            board_feat=f_swap,
            valid=v_swap,
            lines=l_swap,
            landing=land_swap,
            ctx=swap_ctx,
            hold_onehot=h_vec_s,
            pending_garbage=arena.pending_garbage,
            b2b=arena.b2b,
            attacks_sent=arena.attacks_sent,
            attack_multiplier=float(arena.attack_multiplier),
        )

        state_curr = build_eval_states(curr_track)
        state_swap = build_eval_states(swap_track)
        states = mx.stack([state_curr, state_swap], axis=0)
        valid = mx.stack([v_curr, v_swap], axis=0)

        b2d_packed = None
        if need_b2d and b2d_envs.size:
            mx.eval(land_curr, land_swap, v_curr, v_swap)
            lc_np = np.asarray(land_curr, dtype=np.int32)
            ls_np = np.asarray(land_swap, dtype=np.int32)
            vc_np = np.asarray(v_curr, dtype=bool)
            vs_np = np.asarray(v_swap, dtype=bool)
            boards_np = np.asarray(boards, dtype=np.int32)
            packed_sel = afterstates_t2_packed(
                boards_np[b2d_envs],
                p_curr[b2d_envs],
                p_swap[b2d_envs],
                lc_np[b2d_envs],
                ls_np[b2d_envs],
                vc_np[b2d_envs],
                vs_np[b2d_envs],
                can_hold=None,
                moves_np=moves_np,
                off_np=off_np,
            )
            packed_full = np.zeros((2, B, 40, 25), dtype=np.uint8)
            packed_full[:, b2d_envs] = packed_sel
            b2d_packed = mx.array(packed_full, dtype=mx.uint8)

        # Each network only scores its own seats.  Features were built on the
        # full B so the opponent features (arange(B) ^ 1) are untouched.
        cap_learner = _ensure_compact_capacity(
            compact_capacity(p_curr, learner_mask, swap_piece_ids=p_swap, tracks=2),
            int(learner_mask.sum()),
        )
        cap_baseline = _ensure_compact_capacity(
            compact_capacity(p_curr, baseline_mask, swap_piece_ids=p_swap, tracks=2),
            int(baseline_mask.sum()),
        )
        if b2d_learner:
            vals_l = score_tracks(
                states, valid, learner_weights, learner_mask,
                mode=score_mode, capacity=cap_learner,
                afterstates=b2d_packed,
            )
        else:
            vals_l = score_tracks(
                states, valid, learner_weights, learner_mask,
                mode=score_mode, capacity=cap_learner,
            )
        if b2d_baseline:
            vals_b = score_tracks(
                states, valid, baseline_weights, baseline_mask,
                mode=score_mode, capacity=cap_baseline,
                afterstates=b2d_packed,
            )
        else:
            vals_b = score_tracks(
                states, valid, baseline_weights, baseline_mask,
                mode=score_mode, capacity=cap_baseline,
            )

        even_mask = mx.arange(B)[:, None] % 2 == 0
        if learner_in_even:
            vals_curr = mx.where(even_mask, vals_l[0], vals_b[0])
            vals_swap = mx.where(even_mask, vals_l[1], vals_b[1])
        else:
            vals_curr = mx.where(even_mask, vals_b[0], vals_l[0])
            vals_swap = mx.where(even_mask, vals_b[1], vals_l[1])
        vals_curr = mx.where(v_curr, vals_curr, mx.array(-1e30, dtype=mx.float32))
        vals_swap = mx.where(v_swap, vals_swap, mx.array(-1e30, dtype=mx.float32))

        picks, best = best_actions(mx.stack([vals_curr, vals_swap], axis=0))
        best_pick_curr, best_pick_swap = picks[0], picks[1]
        best_val_curr, best_val_swap = best[0], best[1]
        use_hold = best_val_swap > best_val_curr

        chosen_picks = mx.where(use_hold, best_pick_swap, best_pick_curr)
        placed_pieces = mx.where(
            use_hold, mx.array(p_swap, dtype=mx.int32), mx.array(p_curr, dtype=mx.int32)
        )
        m_used = mx.where(use_hold[:, None, None], m_swap, m_curr)
        off_used = mx.where(use_hold[:, None, None, None], off_swap, off_curr)
        land_used = mx.where(use_hold[:, None], land_swap, land_curr)
        v_used = mx.where(use_hold[:, None], v_swap, v_curr)

        next_boards, _, _ = engine.select_board(
            boards, placed_pieces, chosen_picks, m_used, off_used, land_used, v_used
        )
        l_all = mx.where(use_hold[:, None], l_swap, l_curr)
        lines_mx = mx.take_along_axis(l_all, chosen_picks[:, None], axis=1)[:, 0]
        f_all = mx.where(use_hold[:, None, None], f_swap, f_curr)
        filled_mx = mx.take_along_axis(
            f_all[:, :, 3], chosen_picks[:, None], axis=1
        )[:, 0]
        v_all = mx.where(use_hold[:, None], v_swap, v_curr)
        v_chosen_mx = mx.take_along_axis(
            v_all, chosen_picks[:, None], axis=1
        )[:, 0]

        # One barrier for every value the host needs this step.  The legacy
        # evaluator evaluated next_boards separately and then triggered extra
        # graph evaluations for lines/filled/valid.
        mx.eval(next_boards, use_hold, lines_mx, filled_mx, v_chosen_mx)
        use_hold_np = np.asarray(use_hold, dtype=bool)
        lines_cleared = np.asarray(lines_mx, dtype=np.int32)
        total_filled = np.asarray(filled_mx, dtype=np.float32)
        v_chosen = np.asarray(v_chosen_mx, dtype=bool)
        is_pc = (lines_cleared > 0) & (total_filled == 0.0)
        top_outs = ~v_chosen

        for b_i in range(B):
            if use_hold_np[b_i]:
                hold_pieces[b_i] = int(p_curr[b_i])
        ptrs += 1

        boards_np = np.asarray(next_boards, dtype=np.int32)
        updated_boards, atks, dredged, match_dones, _ = arena.process_step(
            boards_np, lines_cleared, is_pc, top_outs
        )
        boards = mx.array(updated_boards, dtype=mx.int32)

        for p in range(num_matches):
            if not match_finished[p] and match_dones[p * 2]:
                match_finished[p] = True
                p_a = p * 2
                p_b = p * 2 + 1
                dead_a = bool(top_outs[p_a])
                dead_b = bool(top_outs[p_b])
                if learner_in_even:
                    dead_learner, dead_other = dead_a, dead_b
                    seat_learner = p_a
                else:
                    dead_learner, dead_other = dead_b, dead_a
                    seat_learner = p_b
                if dead_learner and not dead_other:
                    baseline_wins += 1
                    outcome = "baseline"
                elif dead_other and not dead_learner:
                    learner_wins += 1
                    outcome = "learner"
                else:
                    draws += 1
                    outcome = "draw"
                learner_attacks[p] = arena.attacks_sent[seat_learner]
                learner_offsets[p] = arena.attacks_offset[seat_learner]
                if collect_records is not None:
                    collect_records.append(
                        {
                            "batch_index": int(batch_index),
                            "swap": bool(swap_seats),
                            "pair": int(p),
                            "arena_seed": int(arena_seed),
                            "stream_seed": int(stream_seed),
                            "learner_seat": int(seat_learner),
                            "winner": outcome,
                            "steps": int(step),
                            "attacks": int(learner_attacks[p]),
                            "offsets": int(learner_offsets[p]),
                            "finished": True,
                        }
                    )

    for p in range(num_matches):
        if not match_finished[p]:
            draws += 1
            seat_learner = p * 2 if learner_in_even else p * 2 + 1
            learner_attacks[p] = arena.attacks_sent[seat_learner]
            learner_offsets[p] = arena.attacks_offset[seat_learner]
            if collect_records is not None:
                collect_records.append(
                    {
                        "batch_index": int(batch_index),
                        "swap": bool(swap_seats),
                        "pair": int(p),
                        "arena_seed": int(arena_seed),
                        "stream_seed": int(stream_seed),
                        "learner_seat": int(seat_learner),
                        "winner": "draw",
                        "steps": int(step),
                        "attacks": int(learner_attacks[p]),
                        "offsets": int(learner_offsets[p]),
                        "finished": False,
                    }
                )

    return (
        learner_wins,
        baseline_wins,
        draws,
        learner_attacks,
        learner_offsets,
    )


def evaluate_battle_vs_baseline(
    learner,
    baseline,
    engine,
    state_size: int,
    num_matches: int = 32,
    max_steps: int = 300,
    *,
    mode: str = "reference",
    return_meta: bool = False,
    collect_records: bool = False,
) -> dict[str, Any]:
    """Seat-swapped greedy evaluation against a baseline.

    Default return keys are exactly the legacy eight keys:
    ``win_rate, learner_wins, baseline_wins, draws, avg_attacks, avg_offsets,
    win_rate_ci_low, win_rate_ci_high``.

    Important: actual matches are ``2 * (B//2) * n_batches``, not clipped to
    ``num_matches``.  ``B`` is ``engine.batch_size`` and must be even.  The
    reference path mirrors the legacy hold/swap behavior, shared arena RNG,
    zombie pair stepping, and post-process_step outcome logic.

    ``mode="reference"`` is the M1 legacy-CPU-feature / full-forward path.
    ``mode="fast"`` uses Agent 1's device ``build_eval_states`` plus a T=2
    ``score_tracks(mode="compact")`` call per network, with the exact same
    arena lifecycle.  The fast mode must pass the M3 parity gate before the
    training entry point switches its default to it.
    """
    t0 = time.perf_counter()
    if mode not in ("reference", "fast"):
        raise ValueError(f"mode must be 'reference' or 'fast', got {mode!r}")
    B = _check_batch_size(engine.batch_size)
    batch_pairs = B // 2
    n_batches = eval_num_batches(B, num_matches)
    # M3 QA isolated a device-feature/engine nondeterminism at n_envs=4
    # (B=4) that is independent of scoring/compact.  Keep small B=4 calls on
    # the reference path until Agent 1 fixes the upstream kernel/feature path;
    # the canonical B=128 evaluation and all B!=4 sizes keep using fast mode.
    batch_fn = (
        _eval_one_batch_reference
        if mode == "reference" or B == 4
        else _eval_one_batch_fast
    )

    total_l = total_b = total_d = 0
    atk_parts: list[np.ndarray] = []
    off_parts: list[np.ndarray] = []
    records: list[dict[str, Any]] | None = [] if collect_records else None

    for spec in iter_eval_batch_specs(B, num_matches):
        r = batch_fn(
            learner,
            baseline,
            engine,
            state_size,
            max_steps,
            arena_seed=spec["arena_seed"],
            stream_seed=spec["stream_seed"],
            swap_seats=bool(spec["swap"]),
            collect_records=records,
            batch_index=int(spec["batch_index"]),
        )
        total_l += r[0]
        total_b += r[1]
        total_d += r[2]
        atk_parts.append(r[3])
        off_parts.append(r[4])

    decisive = total_l + total_b
    win_rate = 100.0 * total_l / max(1, total_l + total_b + total_d)
    lo, hi = wilson_interval(total_l, decisive)
    all_atk = np.concatenate(atk_parts) if atk_parts else np.zeros(1)
    all_off = np.concatenate(off_parts) if off_parts else np.zeros(1)

    result: dict[str, Any] = {
        "win_rate": float(win_rate),
        "learner_wins": int(total_l),
        "baseline_wins": int(total_b),
        "draws": int(total_d),
        "avg_attacks": float(np.mean(all_atk)),
        "avg_offsets": float(np.mean(all_off)),
        "win_rate_ci_low": 100.0 * float(lo),
        "win_rate_ci_high": 100.0 * float(hi),
    }

    if return_meta:
        result.update(
            {
                "n_batches": int(n_batches),
                "n_matches": int(total_l + total_b + total_d),
                "requested_matches": int(num_matches),
                "actual_matches_per_batch": int(2 * batch_pairs),
                "batch_size": int(B),
                "max_steps": int(max_steps),
                "mode": mode,
                "elapsed_s": float(time.perf_counter() - t0),
            }
        )

    if collect_records:
        assert records is not None
        records.sort(
            key=lambda rec: (
                int(rec["batch_index"]),
                int(bool(rec["swap"])),
                int(rec["pair"]),
            )
        )
        result["records"] = records

    return result


# ---------------------------------------------------------------------------
# External tournament (M1 reference path + record framework)
# ---------------------------------------------------------------------------


def _step_agent_cross(engine, model, boards_mx, p_curr, p_next, ctx_curr,
                      swap_ctx, hold_piece, can_hold, state_size, battle_feats,
                      arena, env_idx=0):
    """Cross78d / board2d-aware mirror of ``tools.eval_s9_gates.step_agent``.

    Identical feature construction, hold logic and board locking as the
    reference ``step_agent``, but action values come from
    ``CrossActionValueNet.values_mlx`` (base + residual) or
    ``Board2DCrossActionValueNet.values_mlx`` (plus spatial ΔQ from packed
    afterstate boards) instead of the base MLP weights alone.  Only used for
    cross/board2d checkpoints; the standard MLP reference path still calls
    the original ``step_agent`` unchanged.
    """

    import mlx.core as mx
    from tetris_mlx.fast_trainer.inference import is_board2d_model
    from tetris_mlx.battle_engine import compute_action_counterfactual_features

    boards_np = np.asarray(boards_mx, dtype=np.int32)
    cross_state_size = int(getattr(model, "STATE_SIZE", 78))
    is_b2d = is_board2d_model(model)

    f_c, v_c, l_c, m_c, off_c, land_c = engine.step_compact(
        boards_mx, mx.array([p_curr], dtype=mx.int32)
    )
    ctx_40 = mx.broadcast_to(
        mx.array(ctx_curr, dtype=mx.float32)[None, None, :], (1, 40, 24)
    )
    h_vec = _encode_hold_onehot_batch([hold_piece])
    h_40 = mx.broadcast_to(
        mx.array(h_vec, dtype=mx.float32)[:, None, :], (1, 40, 8)
    )
    if state_size == 78:
        b_40 = mx.broadcast_to(
            mx.array(battle_feats, dtype=mx.float32)[None, None, :],
            (1, 40, 12),
        )
        cf = compute_action_counterfactual_features(
            boards_np,
            np.asarray(l_c, dtype=np.int32),
            arena.pending_garbage[env_idx:env_idx + 1],
            arena.b2b[env_idx:env_idx + 1],
            attack_multiplier=arena.attack_multiplier,
            landing_cand=np.asarray(land_c),
            off_cand=np.asarray(off_c),
        )
        cf_40 = mx.array(cf, dtype=mx.float32)
        all_c = mx.concatenate(
            [f_c[:, :, :20], ctx_40, h_40, f_c[:, :, 20:30], b_40, cf_40],
            axis=-1,
        )
    elif state_size == 74:
        b_40 = mx.broadcast_to(
            mx.array(battle_feats, dtype=mx.float32)[None, None, :],
            (1, 40, 12),
        )
        all_c = mx.concatenate(
            [f_c[:, :, :20], ctx_40, h_40, f_c[:, :, 20:30], b_40], axis=-1
        )
    elif state_size == 68:
        b_40 = mx.broadcast_to(
            mx.array(battle_feats[:6], dtype=mx.float32)[None, None, :],
            (1, 40, 6),
        )
        all_c = mx.concatenate(
            [f_c[:, :, :20], ctx_40, h_40, f_c[:, :, 20:30], b_40], axis=-1
        )
    else:
        all_c = mx.concatenate(
            [f_c[:, :, :20], ctx_40, h_40, f_c[:, :, 20:30]], axis=-1
        )

    have_swap = bool(can_hold or is_b2d)
    if have_swap:
        p_sw = p_next if hold_piece is None else hold_piece
        f_sw, v_sw, l_sw, m_sw, off_sw, land_sw = engine.step_compact(
            boards_mx, mx.array([p_sw], dtype=mx.int32)
        )
        ctx_40_sw = mx.broadcast_to(
            mx.array(swap_ctx, dtype=mx.float32)[None, None, :], (1, 40, 24)
        )
        h_vec_sw = _encode_hold_onehot_batch([p_curr])
        h_40_sw = mx.broadcast_to(
            mx.array(h_vec_sw, dtype=mx.float32)[:, None, :], (1, 40, 8)
        )
        if state_size == 78:
            cf_sw = compute_action_counterfactual_features(
                boards_np,
                np.asarray(l_sw, dtype=np.int32),
                arena.pending_garbage[env_idx:env_idx + 1],
                arena.b2b[env_idx:env_idx + 1],
                attack_multiplier=arena.attack_multiplier,
                landing_cand=np.asarray(land_sw),
                off_cand=np.asarray(off_sw),
            )
            cf_40_sw = mx.array(cf_sw, dtype=mx.float32)
            all_sw = mx.concatenate(
                [f_sw[:, :, :20], ctx_40_sw, h_40_sw,
                 f_sw[:, :, 20:30], b_40, cf_40_sw],
                axis=-1,
            )
        elif state_size == 74:
            all_sw = mx.concatenate(
                [f_sw[:, :, :20], ctx_40_sw, h_40_sw,
                 f_sw[:, :, 20:30], b_40],
                axis=-1,
            )
        elif state_size == 68:
            all_sw = mx.concatenate(
                [f_sw[:, :, :20], ctx_40_sw, h_40_sw,
                 f_sw[:, :, 20:30], b_40],
                axis=-1,
            )
        else:
            all_sw = mx.concatenate(
                [f_sw[:, :, :20], ctx_40_sw, h_40_sw, f_sw[:, :, 20:30]],
                axis=-1,
            )

    if is_b2d:
        from src.ai.board2d_features import afterstates_t2_packed

        moves_np = np.asarray(engine.moves, dtype=np.int32)
        off_np = np.asarray(engine._action_offsets, dtype=np.int32)
        mx.eval(land_c, land_sw, v_c, v_sw)
        lc_np = np.asarray(land_c, dtype=np.int32)
        ls_np = np.asarray(land_sw, dtype=np.int32)
        vc_np = np.asarray(v_c, dtype=bool)
        vs_np = np.asarray(v_sw, dtype=bool)
        can_hold_arr = np.array([bool(can_hold)], dtype=bool)
        packed = afterstates_t2_packed(
            boards_np,
            np.array([int(p_curr)], dtype=np.int32),
            np.array([int(p_sw)], dtype=np.int32),
            lc_np,
            ls_np,
            vc_np,
            vs_np,
            can_hold=can_hold_arr,
            moves_np=moves_np,
            off_np=off_np,
        )
        states2 = mx.stack([all_c, all_sw], axis=0)
        valid2 = np.stack([vc_np, vs_np & can_hold_arr[:, None]], axis=0)
        vals2 = model.values_mlx(
            states2, mx.array(packed, dtype=mx.uint8), valid2
        )
        vals_c = mx.where(
            v_c, vals2[0], mx.array(-1e30, dtype=mx.float32)
        )
        best_pick_c = int(mx.argmax(vals_c, axis=1)[0])
        best_val_c = float(vals_c[0, best_pick_c])
        if can_hold:
            vals_sw = mx.where(
                v_sw, vals2[1], mx.array(-1e30, dtype=mx.float32)
            )
            best_pick_sw = int(mx.argmax(vals_sw, axis=1)[0])
            best_val_sw = float(vals_sw[0, best_pick_sw])
        else:
            best_val_sw = -1e30
            best_pick_sw = 0
    else:
        vals_c = model.values_mlx(
            all_c[..., :cross_state_size]
        ).reshape((1, 40))
        vals_c = mx.where(v_c, vals_c, mx.array(-1e30, dtype=mx.float32))
        best_pick_c = int(mx.argmax(vals_c, axis=1)[0])
        best_val_c = float(vals_c[0, best_pick_c])
        if can_hold:
            vals_sw = model.values_mlx(
                all_sw[..., :cross_state_size]
            ).reshape((1, 40))
            vals_sw = mx.where(
                v_sw, vals_sw, mx.array(-1e30, dtype=mx.float32)
            )
            best_pick_sw = int(mx.argmax(vals_sw, axis=1)[0])
            best_val_sw = float(vals_sw[0, best_pick_sw])
        else:
            best_val_sw = -1e30
            best_pick_sw = 0

    use_hold = (best_val_sw > best_val_c) and can_hold
    if use_hold:
        chosen_pick = best_pick_sw
        placed_p = p_sw
        m_used, off_used, land_used, v_used, l_used = (
            m_sw, off_sw, land_sw, v_sw, l_sw
        )
        new_hold = p_curr
        new_can_hold = False
        advance_stream = (hold_piece is None)
    else:
        chosen_pick = best_pick_c
        placed_p = p_curr
        m_used, off_used, land_used, v_used, l_used = (
            m_c, off_c, land_c, v_c, l_c
        )
        new_hold = hold_piece
        new_can_hold = True
        advance_stream = False

    top_out = not bool(v_used[0, chosen_pick])
    if not top_out:
        nb, _, _ = engine.select_board(
            boards_mx,
            mx.array([placed_p], dtype=mx.int32),
            mx.array([chosen_pick], dtype=mx.int32),
            m_used, off_used, land_used, v_used,
        )
        mx.eval(nb)
        lines = int(np.asarray(l_used[0, chosen_pick]))
    else:
        nb = boards_mx
        lines = 0

    return nb, lines, top_out, new_hold, new_can_hold, advance_stream


def play_match_reference(
    p1_model,
    p2_model,
    p1_dim: int,
    p2_dim: int,
    seed: int,
    max_steps: int,
):
    """Reference single match, mirroring the legacy ``play_match`` exactly.

    Returns ``(raw_winner, steps, left_attacks, right_attacks)`` where
    ``raw_winner`` is in the *left-seat* frame: 0 = left wins, 1 = right wins,
    None = draw.  Callers must normalize through :func:`normalize_winner` and
    :func:`normalize_attacks` before storing a :class:`MatchRecord`.

    A fresh engine, arena, arena RNG, piece RNG/stream and match state are
    created for every call.  ``arena.reset_pair(0, reset_stats=True)`` consumes
    the first two arena RNG draws.  The shared piece stream and the one-step
    ``can_hold`` lock are inherited from the legacy ``step_agent`` helper.
    """
    import mlx.core as mx
    from tetris_mlx.battle_engine import (
        BattleArena,
        compute_battle_features_batch,
    )
    from tetris_mlx.context import compute_lookahead_context
    from tetris_mlx.engine import MLXBatchEngine
    from tetris_mlx.fast_trainer.inference import is_board2d_model, is_cross_model
    from tools.eval_s9_gates import step_agent
    from tools.train_mlx_probe import SevenBagStream

    p1_cross = is_cross_model(p1_model)
    p2_cross = is_cross_model(p2_model)
    p1_b2d = is_board2d_model(p1_model)
    p2_b2d = is_board2d_model(p2_model)
    engine = MLXBatchEngine(1, feature_size=30)
    arena = BattleArena(
        batch_size=2,
        attack_multiplier=2.0,
        max_steps=max_steps,
        rng=np.random.default_rng(TOURNAMENT_ARENA_SEED),
    )
    rng = np.random.default_rng(seed)
    stream = SevenBagStream(rng, 1)
    chunk = min(max_steps + 100, 10500)
    raw = stream.next(chunk)[:, 0]
    ctx = compute_lookahead_context(raw[:, None], steps=chunk - 10)[:, 0, :]

    arena.reset_pair(0, reset_stats=True)
    b1 = mx.zeros((1, 20, 10), dtype=mx.int32)
    b2 = mx.zeros((1, 20, 10), dtype=mx.int32)
    h1 = h2 = None
    can1 = can2 = True
    ptr1 = ptr2 = 0
    step = 0
    while step < max_steps and ptr1 < len(raw) - 5 and ptr2 < len(raw) - 5:
        step += 1
        pair = np.stack(
            [np.asarray(b1[0], dtype=np.int32), np.asarray(b2[0], dtype=np.int32)]
        )

        bf = compute_battle_features_batch(
            arena.pending_garbage,
            arena.b2b,
            arena.attacks_sent,
            pair,
            include_downstack=True,
        )

        p1c, p1n = int(raw[ptr1]), int(raw[ptr1 + 1])
        c1c = ctx[ptr1]
        c1s = ctx[ptr1 + 1] if h1 is None else c1c
        if p1_cross or p1_b2d:
            b1, nl1, dead1, h1, can1, adv1 = _step_agent_cross(
                engine, p1_model, b1, p1c, p1n, c1c, c1s, h1, can1,
                p1_dim, bf[0], arena, env_idx=0,
            )
        else:
            b1, nl1, dead1, h1, can1, adv1 = step_agent(
                engine,
                p1_model,
                b1,
                p1c,
                p1n,
                c1c,
                c1s,
                h1,
                can1,
                p1_dim,
                bf[0],
                arena,
                env_idx=0,
            )
        if adv1:
            ptr1 += 1
        ptr1 += 1

        p2c, p2n = int(raw[ptr2]), int(raw[ptr2 + 1])
        c2c = ctx[ptr2]
        c2s = ctx[ptr2 + 1] if h2 is None else c2c
        if p2_cross or p2_b2d:
            b2, nl2, dead2, h2, can2, adv2 = _step_agent_cross(
                engine, p2_model, b2, p2c, p2n, c2c, c2s, h2, can2,
                p2_dim, bf[1], arena, env_idx=1,
            )
        else:
            b2, nl2, dead2, h2, can2, adv2 = step_agent(
                engine,
                p2_model,
                b2,
                p2c,
                p2n,
                c2c,
                c2s,
                h2,
                can2,
                p2_dim,
                bf[1],
                arena,
                env_idx=1,
            )
        if adv2:
            ptr2 += 1
        ptr2 += 1

        bs = np.stack([np.asarray(b1[0]), np.asarray(b2[0])])
        lines = np.array([nl1, nl2], dtype=np.int32)
        pcs = np.array(
            [
                nl1 > 0 and np.all(bs[0] == 0),
                nl2 > 0 and np.all(bs[1] == 0),
            ],
            dtype=bool,
        )
        tops = np.array([dead1, dead2], dtype=bool)
        updated, _, _, dones, _ = arena.process_step(bs, lines, pcs, tops)
        b1 = mx.array(updated[0:1], dtype=mx.int32)
        b2 = mx.array(updated[1:2], dtype=mx.int32)

        if dones[0]:
            if arena.wins[0] > 0:
                return (
                    0,
                    step,
                    int(arena.attacks_sent[0]),
                    int(arena.attacks_sent[1]),
                )
            if arena.wins[1] > 0:
                return (
                    1,
                    step,
                    int(arena.attacks_sent[0]),
                    int(arena.attacks_sent[1]),
                )
            return (
                None,
                step,
                int(arena.attacks_sent[0]),
                int(arena.attacks_sent[1]),
            )

    return None, step, int(arena.attacks_sent[0]), int(arena.attacks_sent[1])


class _FastMatchState:
    """Per-match state for the batched tournament runner.

    The arena and its RNG are private to one match; only the engine and the
    feature/scoring tensors are shared across matches.  This keeps every
    per-match random stream (piece stream, arena resets, garbage holes and
    attack draws) independent of batch composition.
    """

    __slots__ = (
        "seed",
        "seat",
        "raw",
        "ctx",
        "arena",
        "boards",
        "holds",
        "can_hold",
        "ptrs",
        "step",
        "finished",
    )

    def __init__(self, seed, seat, raw, ctx, arena):
        self.seed = int(seed)
        self.seat = int(seat)
        self.raw = raw
        self.ctx = ctx
        self.arena = arena
        self.boards = np.zeros((2, 20, 10), dtype=np.int32)
        self.holds: list[int | None] = [None, None]
        self.can_hold: list[bool] = [True, True]
        self.ptrs: list[int] = [0, 0]
        self.step = 0
        self.finished = False

    def can_step(self, max_steps: int) -> bool:
        return _match_can_step(
            len(self.raw),
            self.ptrs[0],
            self.ptrs[1],
            self.step,
            max_steps,
        )


def _finish_fast_match(
    match: _FastMatchState,
    raw_winner: int | None,
    records: list[MatchRecord],
) -> None:
    """Normalize one finished match into p1/p2 coordinates and store it."""
    left_atk = int(match.arena.attacks_sent[0])
    right_atk = int(match.arena.attacks_sent[1])
    winner = normalize_winner(match.seat, raw_winner)
    atk1, atk2 = normalize_attacks(match.seat, left_atk, right_atk)
    records.append(
        MatchRecord(
            seed=match.seed,
            seat=match.seat,
            winner=winner,
            steps=int(match.step),
            atk1=int(atk1),
            atk2=int(atk2),
        )
    )
    match.finished = True


def _run_tournament_batched(
    m1,
    m2,
    d1: int,
    d2: int,
    matches: int,
    max_steps: int,
    base_seed: int,
    label1: str,
    label2: str,
    batch_matches: int,
) -> list[MatchRecord]:
    """M3 batched tournament runner preserving per-match legacy semantics.

    Engine candidate generation, device features and compact scoring are
    batched over up to ``batch_matches`` concurrent matches (2 * batch_matches
    envs).  Each slot runs one match with its own ``BattleArena(batch_size=2)``,
    fresh ``default_rng(20260904)``, initial ``reset_pair(0, reset_stats=True)``
    and its own raw piece stream/pointers/hold/can_hold state.  Arena calls
    happen once per active match, in slot order, with env 0 (left) before env 1
    (right), so every per-match RNG draw sequence is exactly the legacy one.

    Slots are refilled with the next work item as soon as a match finishes, to
    avoid running a whole fixed batch for the longest single match.  Refill only
    changes the row position of a match inside the engine batch; its state and
    RNG are private.  Padding/empty slots never create an arena, consume RNG or
    enter records.
    """
    import mlx.core as mx
    from tetris_mlx.battle_engine import BattleArena
    from tetris_mlx.context import compute_lookahead_context
    from tetris_mlx.engine import MLXBatchEngine
    from tools.train_mlx_probe import SevenBagStream
    from tetris_mlx.fast_trainer.features import (
        TrackInputs,
        build_eval_states,
        compact_capacity,
    )
    from tetris_mlx.fast_trainer.inference import (
        best_actions,
        is_board2d_model,
        load_weights,
        score_tracks,
    )

    items = _build_tournament_work_items(matches, base_seed)
    if not items:
        return []

    # M3 QA found upstream device-feature/engine nondeterminism at n_envs=4
    # (B=4).  ``_fast_engine_envs`` pads small teams to B=8 with dummy env rows
    # that never own an arena, consume RNG or enter records; runs with >=4
    # concurrent matches keep the same n_envs as before.
    slots_per_batch = _effective_tournament_slots(len(items), batch_matches)
    n_envs = _fast_engine_envs(slots_per_batch)
    engine = MLXBatchEngine(n_envs, feature_size=30)
    weights_p1 = load_weights(m1)
    weights_p2 = load_weights(m2)
    b2d_p1 = is_board2d_model(weights_p1)
    b2d_p2 = is_board2d_model(weights_p2)
    need_b2d = bool(b2d_p1 or b2d_p2)
    if need_b2d:
        from src.ai.board2d_features import afterstates_t2_packed
        moves_np = np.asarray(engine.moves, dtype=np.int32)
        off_np = np.asarray(engine._action_offsets, dtype=np.int32)
    else:
        afterstates_t2_packed = None
        moves_np = off_np = None
    dmax = max(int(d1), int(d2))
    chunk = min(int(max_steps) + 100, 10500)

    records: list[MatchRecord] = []
    next_progress = 20
    last_progress_done = 0
    progress_start = time.perf_counter()
    score_mode = _fast_score_mode("compact", "FAST_TRAINER_TOURNAMENT_SCORE_MODE")
    debug_capacity = os.environ.get("FAST_TRAINER_DEBUG_TOURNAMENT_CAPACITY", "").strip() in (
        "1", "true", "TRUE", "yes"
    )

    # Per-seed raw/context cache.  Both seat orders of a seed use identical
    # read-only arrays (old play_match builds them from fresh default_rng(seed)
    # generators); mutable pointers/state remain per match.  ``remaining``
    # tracks the two seats, so the cache holds at most a small constant number
    # of pending seeds even when slots are refilled in completion order.
    raw_cache: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    slots: list[_FastMatchState | None] = [None] * slots_per_batch
    next_item = 0

    def _make_match(seed: int, seat: int) -> _FastMatchState:
        entry = raw_cache.get(seed)
        if entry is None:
            raw = SevenBagStream(np.random.default_rng(seed), 1).next(chunk)[:, 0]
            ctx = compute_lookahead_context(
                raw[:, None], steps=chunk - 10
            )[:, 0, :]
            remaining = 2
        else:
            raw, ctx, remaining = entry
        remaining -= 1
        if remaining > 0:
            raw_cache[seed] = (raw, ctx, remaining)
        else:
            raw_cache.pop(seed, None)
        arena = BattleArena(
            batch_size=2,
            attack_multiplier=2.0,
            max_steps=max_steps,
            rng=np.random.default_rng(TOURNAMENT_ARENA_SEED),
        )
        arena.reset_pair(0, reset_stats=True)
        return _FastMatchState(seed, seat, raw, ctx, arena)

    def _print_progress(done: int) -> None:
        nonlocal last_progress_done, next_progress
        pw1 = sum(1 for r in records if r.winner == 0)
        pw2 = sum(1 for r in records if r.winner == 1)
        pdraws = sum(1 for r in records if r.winner is None)
        elapsed_progress = time.perf_counter() - progress_start
        print(
            f"  {done:4d} matches | {label1} {pw1:3d} - {pw2:3d} {label2} "
            f"| draws {pdraws:3d} | {elapsed_progress:6.1f}s",
            flush=True,
        )
        last_progress_done = done
        next_progress = (done // 20 + 1) * 20

    while True:
        # Matches whose legacy while-condition is exhausted (pointer or step
        # bound) finish as draws with their current per-match step.
        for m in slots:
            if m is not None and not m.finished and not m.can_step(max_steps):
                _finish_fast_match(m, None, records)

        # Refill free slots in ascending slot order; every work item is used
        # exactly once and no dummy slot is materialized as a match.
        for j in range(slots_per_batch):
            if next_item >= len(items):
                break
            m = slots[j]
            if m is None or m.finished:
                seed, seat = items[next_item]
                next_item += 1
                slots[j] = _make_match(seed, seat)

        active_slots = [
            j
            for j, m in enumerate(slots)
            if m is not None and not m.finished and m.can_step(max_steps)
        ]
        if not active_slots:
            # If all slots are finished/empty, all work is done.  Otherwise a
            # freshly refilled match may itself be unable to step (e.g.
            # max_steps=0); loop once more so the top finalizes it.
            if all(m is None or m.finished for m in slots):
                break
            continue

        for j in active_slots:
            slots[j].step += 1

        # Fixed-order env arrays: env 2j = left of match j; 2j+1 = right.
        # Inactive/padding envs stay zero and are excluded from every
        # model env mask and from all arena calls.
        boards_in = np.zeros((n_envs, 20, 10), dtype=np.int32)
        p_curr_all = np.zeros(n_envs, dtype=np.int32)
        p_next_all = np.zeros(n_envs, dtype=np.int32)
        p_swap_all = np.zeros(n_envs, dtype=np.int32)
        ctx_curr_all = np.zeros((n_envs, 24), dtype=np.float32)
        ctx_swap_all = np.zeros((n_envs, 24), dtype=np.float32)
        hold_curr_list: list[int | None] = [None] * n_envs
        hold_swap_codes = np.zeros(n_envs, dtype=np.int32)
        can_hold_all = np.zeros(n_envs, dtype=bool)
        active_env = np.zeros(n_envs, dtype=bool)
        p1_env_mask = np.zeros(n_envs, dtype=bool)
        p2_env_mask = np.zeros(n_envs, dtype=bool)
        pending_all = np.zeros(n_envs, dtype=np.int32)
        b2b_all = np.zeros(n_envs, dtype=bool)
        attacks_all = np.zeros(n_envs, dtype=np.int32)

        for j in active_slots:
            m = slots[j]
            assert m is not None
            base = 2 * j
            boards_in[base:base + 2] = m.boards
            a = m.arena
            pending_all[base:base + 2] = a.pending_garbage
            b2b_all[base:base + 2] = a.b2b
            attacks_all[base:base + 2] = a.attacks_sent
            for side in (0, 1):
                env = base + side
                ptr = int(m.ptrs[side])
                pc = int(m.raw[ptr])
                pn = int(m.raw[ptr + 1])
                hold = m.holds[side]
                p_curr_all[env] = pc
                p_next_all[env] = pn
                p_swap_all[env] = pn if hold is None else int(hold)
                ctx_c = m.ctx[ptr]
                ctx_curr_all[env] = ctx_c
                ctx_swap_all[env] = m.ctx[ptr + 1] if hold is None else ctx_c
                hold_curr_list[env] = hold
                hold_swap_codes[env] = pc
                can_hold_all[env] = bool(m.can_hold[side])
                active_env[env] = True
                is_p1 = (m.seat == 0 and side == 0) or (
                    m.seat == 1 and side == 1
                )
                if is_p1:
                    p1_env_mask[env] = True
                else:
                    p2_env_mask[env] = True

        hold_curr_vec = _encode_hold_onehot_batch(hold_curr_list)
        hold_swap_vec = _encode_hold_onehot_batch(hold_swap_codes.tolist())

        boards_mx = mx.array(boards_in, dtype=mx.int32)
        p_curr_mx = mx.array(p_curr_all, dtype=mx.int32)
        p_swap_mx = mx.array(p_swap_all, dtype=mx.int32)
        f_curr, v_curr, l_curr, m_curr, off_curr, land_curr = engine.step_compact(
            boards_mx, p_curr_mx
        )
        f_swap, v_swap, l_swap, m_swap, off_swap, land_swap = engine.step_compact(
            boards_mx, p_swap_mx
        )

        curr_track = TrackInputs(
            state_size=dmax,
            boards=boards_mx,
            board_feat=f_curr,
            valid=v_curr,
            lines=l_curr,
            landing=land_curr,
            ctx=ctx_curr_all,
            hold_onehot=hold_curr_vec,
            pending_garbage=pending_all,
            b2b=b2b_all,
            attacks_sent=attacks_all,
            attack_multiplier=2.0,
        )
        swap_track = TrackInputs(
            state_size=dmax,
            boards=boards_mx,
            board_feat=f_swap,
            valid=v_swap,
            lines=l_swap,
            landing=land_swap,
            ctx=ctx_swap_all,
            hold_onehot=hold_swap_vec,
            pending_garbage=pending_all,
            b2b=b2b_all,
            attacks_sent=attacks_all,
            attack_multiplier=2.0,
        )
        state_curr = build_eval_states(curr_track)
        state_swap = build_eval_states(swap_track)
        states = mx.stack([state_curr, state_swap], axis=0)

        active_mx = mx.array(active_env)
        can_hold_mx = mx.array(can_hold_all)
        # Placement top_out is computed below from v_used; only active
        # envs can contribute.  Swap rows of can_hold=False envs are
        # invalid, which is the compact-path equivalent of the legacy
        # "skip swap and use -1e30" branch.
        v_curr_eff = v_curr & active_mx[:, None]
        v_swap_eff = v_swap & active_mx[:, None] & can_hold_mx[:, None]
        valid = mx.stack([v_curr_eff, v_swap_eff], axis=0)

        # Board2D: bitpacked afterstates for the board2d player envs only
        # (rows 0:40 current, 40:80 swap; swap gated by can_hold).  The
        # helper exactly mirrors engine lock+clear; invalid rows are zero and
        # the model only runs its spatial tower on valid candidates.
        b2d_packed = None
        if need_b2d:
            if b2d_p1 and b2d_p2:
                b2d_envs = np.flatnonzero(active_env)
            elif b2d_p1:
                b2d_envs = np.flatnonzero(p1_env_mask)
            else:
                b2d_envs = np.flatnonzero(p2_env_mask)
            if b2d_envs.size:
                mx.eval(land_curr, land_swap, v_curr, v_swap)
                lc_np = np.asarray(land_curr, dtype=np.int32)
                ls_np = np.asarray(land_swap, dtype=np.int32)
                vc_np = np.asarray(v_curr, dtype=bool)
                vs_np = np.asarray(v_swap, dtype=bool)
                packed_sel = afterstates_t2_packed(
                    boards_in[b2d_envs],
                    p_curr_all[b2d_envs],
                    p_swap_all[b2d_envs],
                    lc_np[b2d_envs],
                    ls_np[b2d_envs],
                    vc_np[b2d_envs],
                    vs_np[b2d_envs],
                    can_hold=can_hold_all[b2d_envs],
                    moves_np=moves_np,
                    off_np=off_np,
                )
                packed_full = np.zeros(
                    (2, n_envs, 40, 25), dtype=np.uint8
                )
                packed_full[:, b2d_envs] = packed_sel
                b2d_packed = mx.array(packed_full, dtype=mx.uint8)

        p1_nsel = int(p1_env_mask.sum())
        p2_nsel = int(p2_env_mask.sum())
        if p1_env_mask.any():
            cap_p1 = _ensure_compact_capacity(
                compact_capacity(
                    p_curr_all,
                    p1_env_mask,
                    swap_piece_ids=p_swap_all,
                    swap_mask=can_hold_all,
                    tracks=2,
                ),
                p1_nsel,
            )
            if b2d_p1:
                vals_p1 = score_tracks(
                    states,
                    valid,
                    weights_p1,
                    p1_env_mask,
                    mode=score_mode,
                    capacity=cap_p1,
                    afterstates=b2d_packed,
                )
            else:
                vals_p1 = score_tracks(
                    states,
                    valid,
                    weights_p1,
                    p1_env_mask,
                    mode=score_mode,
                    capacity=cap_p1,
                )
        else:
            vals_p1 = mx.full((2, n_envs, 40), -1e30, dtype=mx.float32)
        if p2_env_mask.any():
            cap_p2 = _ensure_compact_capacity(
                compact_capacity(
                    p_curr_all,
                    p2_env_mask,
                    swap_piece_ids=p_swap_all,
                    swap_mask=can_hold_all,
                    tracks=2,
                ),
                p2_nsel,
            )
            if b2d_p2:
                vals_p2 = score_tracks(
                    states,
                    valid,
                    weights_p2,
                    p2_env_mask,
                    mode=score_mode,
                    capacity=cap_p2,
                    afterstates=b2d_packed,
                )
            else:
                vals_p2 = score_tracks(
                    states,
                    valid,
                    weights_p2,
                    p2_env_mask,
                    mode=score_mode,
                    capacity=cap_p2,
                )
        else:
            vals_p2 = mx.full((2, n_envs, 40), -1e30, dtype=mx.float32)
        if debug_capacity:
            valid_np = np.asarray(valid, dtype=bool)
            p1_valid = int(valid_np[:, p1_env_mask, :].sum())
            p2_valid = int(valid_np[:, p2_env_mask, :].sum())
            print(
                f"[CAPDBG] envs={n_envs} slots={slots_per_batch} "
                f"mode={score_mode} p1(nsel={p1_nsel},cap={cap_p1 if p1_env_mask.any() else 0},valid={p1_valid}) "
                f"p2(nsel={p2_nsel},cap={cap_p2 if p2_env_mask.any() else 0},valid={p2_valid})",
                flush=True,
            )

        p1_mask_mx = mx.array(p1_env_mask)
        vals = mx.where(p1_mask_mx[None, :, None], vals_p1, vals_p2)
        picks, best = best_actions(vals)
        pick_curr, pick_swap = picks[0], picks[1]
        best_curr, best_swap = best[0], best[1]
        use_hold = (best_swap > best_curr) & can_hold_mx

        chosen = mx.where(use_hold, pick_swap, pick_curr)
        placed = mx.where(use_hold, p_swap_mx, p_curr_mx)
        m_used = mx.where(use_hold[:, None, None], m_swap, m_curr)
        off_used = mx.where(use_hold[:, None, None, None], off_swap, off_curr)
        land_used = mx.where(use_hold[:, None], land_swap, land_curr)
        v_used = mx.where(use_hold[:, None], v_swap, v_curr)

        next_selected, _, _ = engine.select_board(
            boards_mx, placed, chosen, m_used, off_used, land_used, v_used
        )
        l_used = mx.where(use_hold[:, None], l_swap, l_curr)
        lines_taken = mx.take_along_axis(
            l_used, chosen[:, None], axis=1
        )[:, 0]
        v_chosen = mx.take_along_axis(
            v_used, chosen[:, None], axis=1
        )[:, 0]
        top_out = ~v_chosen
        # Legacy step_agent does not lock a top-out placement (lines=0 and
        # board unchanged); inactive/padding envs also stay at boards_mx.
        keep_board = active_mx[:, None, None] & ~top_out[:, None, None]
        next_boards = mx.where(keep_board, next_selected, boards_mx)
        lines_out = mx.where(
            active_mx & ~top_out,
            lines_taken,
            mx.zeros_like(lines_taken),
        )

        # One barrier per engine step for every host-read value.
        mx.eval(next_boards, use_hold, lines_out, top_out)
        use_hold_np = np.asarray(use_hold, dtype=bool)
        lines_np = np.asarray(lines_out, dtype=np.int32)
        top_out_np = np.asarray(top_out, dtype=bool)
        next_boards_np = np.asarray(next_boards, dtype=np.int32)

        for j in active_slots:
            m = slots[j]
            assert m is not None
            base = 2 * j
            for side in (0, 1):
                env = base + side
                new_hold, new_can_hold, advance = _hold_transition(
                    m.holds[side],
                    m.can_hold[side],
                    bool(use_hold_np[env]),
                    int(p_curr_all[env]),
                )
                m.holds[side] = new_hold
                m.can_hold[side] = new_can_hold
                m.ptrs[side] += 1 + int(advance)

            bs = next_boards_np[base:base + 2].astype(np.int32, copy=True)
            lines = lines_np[base:base + 2].astype(np.int32, copy=True)
            pcs = np.array(
                [
                    lines[0] > 0 and np.all(bs[0] == 0),
                    lines[1] > 0 and np.all(bs[1] == 0),
                ],
                dtype=bool,
            )
            tops = top_out_np[base:base + 2].copy()
            updated, _, _, dones, _ = m.arena.process_step(bs, lines, pcs, tops)
            m.boards = updated.astype(np.int32, copy=True)

            if dones[0]:
                if m.arena.wins[0] > 0:
                    raw_winner: int | None = 0
                elif m.arena.wins[1] > 0:
                    raw_winner = 1
                else:
                    raw_winner = None
                _finish_fast_match(m, raw_winner, records)

        if len(records) >= next_progress:
            _print_progress(len(records))

    if records and last_progress_done < len(records):
        _print_progress(len(records))
    return records


def _load_model(path: Any):
    """Load an official eval/tournament model, detecting special archives.

    Standard 78D/68D/74D MLP checkpoints keep the exact legacy loader.  A
    checkpoint whose ``meta_arch`` is ``cross78d`` or ``cross78d_wp`` (or that
    carries ``cross_*`` branch arrays) is loaded as ``CrossActionValueNet``;
    ``meta_arch='board2d_cross78d'`` (or ``b2d_*`` arrays) is loaded as
    ``Board2DCrossActionValueNet`` so the residual, win-probability and
    spatial-board branches are evaluated rather than silently dropped.
    """

    from tetris_mlx.fast_trainer.inference import (
        BOARD2D_ARCHES,
        CROSS_ARCHES,
        checkpoint_arch,
    )

    resolved = resolve_model_path(path)
    arch = checkpoint_arch(resolved)
    if arch in BOARD2D_ARCHES:
        from src.ai.board2d_model import Board2DCrossActionValueNet

        model = Board2DCrossActionValueNet.from_npz(resolved)
        # Evaluation-only compiled spatial tower (fixed-bucket shapes); the
        # loaded checkpoint weights are frozen for tournament/reference use.
        if hasattr(model, "set_inference_compiled"):
            model.set_inference_compiled(True)
        if hasattr(model, "prewarm_inference"):
            # Compile/cache the standard 64-env bucket rungs during load,
            # outside the tournament match-loop timer.
            model.prewarm_inference()
        return model
    if arch in CROSS_ARCHES:
        from src.ai.mlx_cross_model import CrossActionValueNet

        return CrossActionValueNet.from_npz(resolved)
    from src.ai.mlx_model import MLXValueModel

    return MLXValueModel.from_npz(resolved)


def _model_state_size(model: Any) -> int:
    from tetris_mlx.fast_trainer.inference import model_state_size

    return model_state_size(model)


def _print_tournament_header(
    matches: int, max_steps: int, label1: str, label2: str, d1: int, d2: int
) -> None:
    print(f"\n{'=' * 74}")
    print(f"TOURNAMENT: {label1} ({d1}D)  vs  {label2} ({d2}D)")
    print(f"{'=' * 74}")
    print(
        f"  {matches} seeds x 2 seat orders = {matches * 2} matches, "
        f"max {max_steps} steps each\n",
        flush=True,
    )


def _print_tournament_summary(
    summary: dict[str, Any], label1: str, label2: str
) -> None:
    w1 = summary["w1"]
    w2 = summary["w2"]
    draws = summary["draws"]
    n = summary["n"]
    decisive = summary["decisive"]
    lo = summary["lo"]
    hi = summary["hi"]
    pct = lambda value: 100.0 * value / max(1, n)  # noqa: E731 - matches legacy
    print(f"\n  {'-' * 70}")
    print(f"  {label1} wins : {w1:4d}  ({pct(w1):5.1f}% of all matches)")
    print(f"  {label2} wins : {w2:4d}  ({pct(w2):5.1f}%)")
    print(f"  draws        : {draws:4d}  ({pct(draws):5.1f}%)")
    print(
        f"  avg attacks  : {label1} {summary['avg_atk1']:6.2f}  "
        f"vs  {label2} {summary['avg_atk2']:6.2f}"
    )
    print(f"  avg duration : {summary['avg_steps']:7.1f} steps")
    if decisive:
        print(
            f"\n  {label1} share of DECISIVE matches: "
            f"{100 * w1 / decisive:.1f}%   95% CI "
            f"[{100 * lo:.1f}%, {100 * hi:.1f}%]"
        )
        if lo > 0.5:
            print(f"  VERDICT: {label1} is better; the interval excludes 50%.")
        elif hi < 0.5:
            print(f"  VERDICT: {label2} is better; the interval excludes 50%.")
        else:
            print(
                "  VERDICT: INCONCLUSIVE -- the interval contains 50%, so this "
                "match count cannot separate them."
            )
    else:
        print("\n  VERDICT: no decisive matches.")


def run_tournament_fast(
    p1_path,
    p2_path,
    matches: int,
    max_steps: int = 10000,
    base_seed: int = 20265001,
    label1: str | None = None,
    label2: str | None = None,
    batch_matches: int = 64,
    json_path=None,
    *,
    mode: str = "fast",
) -> dict[str, Any]:
    """Seat-swapped tournament with per-match records and JSON output.

    ``mode="fast"`` (the default since the M3 equivalence gate passed) keeps up
    to ``batch_matches`` concurrent matches through one batched engine, device
    features and compact T=2 scoring; slots are refilled as matches finish,
    while each match's arena, arena RNG, piece stream and state remain
    independent.  ``mode="reference"`` remains the explicit legacy-oracle /
    compatibility switch and plays every match through
    :func:`play_match_reference` sequentially.  In reference mode
    ``batch_matches`` is validated/recorded but does not change execution; in
    fast mode it is the concurrency cap (empty slots never touch RNG or
    records).

    Timing definitions:

    * ``elapsed_s``: wall time of the match loop only (after model loading,
      before summary printing/JSON writing), matching the legacy tool's
      ``started`` timer.
    * ``total_wall_s``: wall time from function entry through the match loop,
      including model loading and per-match preprocessing; excludes summary
      printing and JSON serialization.

    Records are normalized to p1/p2 coordinates, sorted by ``(seed, seat)``,
    and checked for ``(seed, seat)`` uniqueness.  ``json_path`` must not
    already exist; the JSON payload follows ``tetris.tournament_fast.v1``.
    """
    if mode not in ("reference", "fast"):
        raise ValueError(f"mode must be 'reference' or 'fast', got {mode!r}")
    matches = int(matches)
    if matches < 0:
        raise ValueError(f"matches must be >= 0, got {matches!r}")
    max_steps = int(max_steps)
    base_seed = int(base_seed)
    batch_matches = int(batch_matches)
    if batch_matches < 1:
        raise ValueError(f"batch_matches must be >= 1, got {batch_matches!r}")

    out_path = Path(json_path) if json_path is not None else None
    if out_path is not None and out_path.exists():
        raise FileExistsError(f"refusing to overwrite existing JSON output: {out_path}")

    total_wall_start = time.perf_counter()
    m1 = _load_model(p1_path)
    m2 = _load_model(p2_path)
    if mode == "reference":
        # Keep the reference tournament eager (independent slow forwards) so
        # fast (compiled) vs reference (eager) is a meaningful cross-check;
        # the model's compiled/eager outputs are bit-identical.
        for _m in (m1, m2):
            if hasattr(_m, "set_inference_compiled"):
                _m.set_inference_compiled(False)
    d1 = _model_state_size(m1)
    d2 = _model_state_size(m2)
    # Match the legacy CLI's ``args.label1 or Path(...).stem`` behavior.
    l1 = str(label1) if label1 else Path(str(p1_path)).stem
    l2 = str(label2) if label2 else Path(str(p2_path)).stem

    _print_tournament_header(matches, max_steps, l1, l2, d1, d2)

    records: list[MatchRecord] = []
    w1 = w2 = draws = 0
    loop_start = time.perf_counter()

    if mode == "reference":
        for i in range(matches):
            seed = tournament_seed(base_seed, i)

            # Seat 0: p1 on the left, p2 on the right.
            raw_win, steps, left_atk, right_atk = play_match_reference(
                m1, m2, d1, d2, seed, max_steps
            )
            winner = normalize_winner(0, raw_win)
            atk1, atk2 = normalize_attacks(0, left_atk, right_atk)
            records.append(
                MatchRecord(
                    seed=seed,
                    seat=0,
                    winner=winner,
                    steps=int(steps),
                    atk1=int(atk1),
                    atk2=int(atk2),
                )
            )
            if winner == 0:
                w1 += 1
            elif winner == 1:
                w2 += 1
            else:
                draws += 1

            # Seat 1: p2 on the left, p1 on the right.  Fresh match state and
            # the same seed; normalize the left-seat result back to p1/p2.
            raw_win, steps, left_atk, right_atk = play_match_reference(
                m2, m1, d2, d1, seed, max_steps
            )
            winner = normalize_winner(1, raw_win)
            atk1, atk2 = normalize_attacks(1, left_atk, right_atk)
            records.append(
                MatchRecord(
                    seed=seed,
                    seat=1,
                    winner=winner,
                    steps=int(steps),
                    atk1=int(atk1),
                    atk2=int(atk2),
                )
            )
            if winner == 0:
                w1 += 1
            elif winner == 1:
                w2 += 1
            else:
                draws += 1

            done = (i + 1) * 2
            if done % 20 == 0 or i == matches - 1:
                elapsed_progress = time.perf_counter() - loop_start
                print(
                    f"  {done:4d} matches | {l1} {w1:3d} - {w2:3d} {l2} "
                    f"| draws {draws:3d} | {elapsed_progress:6.1f}s",
                    flush=True,
                )
    else:
        records = _run_tournament_batched(
            m1,
            m2,
            d1,
            d2,
            matches,
            max_steps,
            base_seed,
            l1,
            l2,
            batch_matches,
        )

    loop_end = time.perf_counter()
    elapsed_s = float(loop_end - loop_start)
    total_wall_s = float(loop_end - total_wall_start)

    records = _sort_and_validate_records(records)
    summary = _summarize_records(records)
    # Consistency: reference running counters must agree with the summary.
    if mode == "reference":
        if (summary["w1"], summary["w2"], summary["draws"]) != (w1, w2, draws):
            raise RuntimeError("tournament counters disagree with MatchRecord summary")
    if summary["n"] != 2 * matches:
        raise RuntimeError(
            f"expected {2 * matches} records, got {summary['n']}"
        )

    meta: dict[str, Any] = {
        "p1": str(p1_path),
        "p2": str(p2_path),
        "p1_path": str(p1_path),
        "p2_path": str(p2_path),
        "p1_resolved": str(resolve_model_path(p1_path)),
        "p2_resolved": str(resolve_model_path(p2_path)),
        "label1": l1,
        "label2": l2,
        "d1": d1,
        "d2": d2,
        "matches": matches,
        "seeds": matches,
        "total_matches": 2 * matches,
        "base_seed": base_seed,
        "seed_step": TOURNAMENT_SEED_STEP,
        "max_steps": max_steps,
        "batch_matches": batch_matches,
        "mode": mode,
        "arena_seed": TOURNAMENT_ARENA_SEED,
        "timing": (
            "elapsed_s=match loop only; total_wall_s=from entry incl. model load "
            "and per-match preprocessing, excluding summary print/JSON write"
        ),
    }
    timing = {
        "elapsed_s": elapsed_s,
        "total_wall_s": total_wall_s,
    }
    result: dict[str, Any] = {
        "schema": TOURNAMENT_SCHEMA,
        **summary,
        "records": records,
        "elapsed_s": elapsed_s,
        "total_wall_s": total_wall_s,
        "meta": meta,
    }

    _print_tournament_summary(summary, l1, l2)

    if out_path is not None:
        json_summary = {**summary, **timing}
        payload = _build_tournament_json_payload(meta, records, json_summary)
        try:
            with open(out_path, "x", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
        except FileExistsError as exc:
            raise FileExistsError(
                f"refusing to overwrite existing JSON output: {out_path}"
            ) from exc

    return result


__all__ = [
    "MatchRecord",
    "EVAL_ARENA_SEED_BASE",
    "EVAL_STREAM_SEED_BASE",
    "EVAL_ATTACK_MULTIPLIER",
    "TOURNAMENT_ARENA_SEED",
    "TOURNAMENT_SEED_STEP",
    "TOURNAMENT_SCHEMA",
    "wilson",
    "wilson_interval",
    "eval_num_batches",
    "eval_match_count",
    "iter_eval_batch_specs",
    "resolve_model_path",
    "tournament_seed",
    "normalize_winner",
    "normalize_attacks",
    "evaluate_battle_vs_baseline",
    "play_match_reference",
    "run_tournament_fast",
]
