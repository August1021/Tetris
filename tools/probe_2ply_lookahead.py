"""Read-only 2-ply lookahead ceiling probe for the S10 champion.

This script measures how much a fair 2-ply lookahead upgrade of the current
1-ply greedy champion (S10, 78D) would gain in the official seat-swapped
external tournament.  It never trains, never updates weights and never writes
checkpoints; all output goes to stdout (the formal run is tee'd into a log).

Search semantics (``--ply 2 --topk K``)
---------------------------------------
For every decision of a 2-ply player:

1. **First-ply candidates** are exactly 1-ply's candidate set: all valid
   current-piece placements (40 slots) plus, when ``can_hold`` is true, all
   valid swap/hold-track placements (another 40).  They are scored with the
   same S10 features/values and the same ``score_tracks`` call as 1-ply, so
   the candidate values are S10's exact 1-ply values.
2. **Top-K**: candidates are ranked by descending 1-ply value; ties prefer the
   current track over the swap track and lower action index (the same order
   as 1-ply's ``best_actions`` + ``best_swap > best_curr`` rule).  Only the
   best ``K`` valid candidates are expanded.  This is a real limit: ``K=6`` by
   default, never full enumeration.
3. **First-action transition** is the real environment transition: lock the
   chosen piece at its landing row, clear full rows, update hold/can_hold and
   the piece pointer (an empty-hold swap consumes an extra piece), and take
   the next piece and lookahead context from the shared raw stream.
4. **Next-state features** are built from the post-clear board, the next
   piece, the updated hold state and the next context.  For battle/arena
   features we apply only deterministic self-side effects of the trial
   action: ``b2b`` is updated (4-line clear / perfect clear -> True, other
   clears -> False, no clear -> unchanged), ``attacks_sent`` gains the attack
   sent after offsetting the current pending queue, and pending garbage is
   reduced only by that offset when the trial clears lines.  We do not
   simulate the opponent's simultaneous move, new incoming attacks, or the
   end-of-turn garbage push/RNG; on a no-clear trial the current pending
   count is carried, and the opponent board/pending/b2b/attacks stay at the
   current snapshot.  Each trial is paired with a copy of that opponent
   snapshot so the model's 6/12D battle features see a real opponent rather
   than another trial row.
5. **Second ply** evaluates the next piece's 40 placements with S10 on the
   trial board and next-state features.  The trial action's continuation value
   ``V(s_a)`` is the best valid second-ply value; if no next placement is
   valid it is ``-1e30`` (the trial walks into a next-turn top-out).  By
   default only the next piece's current track is searched, matching the
   Step 1 plan's "40 placements".  ``--second-ply-hold`` additionally
   evaluates the next state's swap/hold track when ``can_hold`` is true after
   the first action (making V the exact max over 1-ply's next-turn candidate
   set); it is off by default and was slightly slower/not better in smoke
   ablations.
6. **Rerank / selection** (default ``--rerank r_plus_v2 --gamma 1.0``):

       score(a) = r_immediate(a) + gamma * V(s_a)

   where ``r_immediate(a)`` is the exact self-side immediate reward used by
   S10's training recipe: the s4_hold_v3 placement reward plus the
   BattleArena self-side reward terms (offset*5, clutch +16, attack*4,
   lethal-burst +16, dredge bonus; ``reward_scale=arena_scale=1.0``).
   Terminal win/loss and opponent-side reward terms are not known inside a
   single-agent trial and are excluded.  The reward helper is validated
   against ``src.ai.rewards.s4_hold_v3`` and ``BattleArena.process_step`` in
   the unit tests.  Ties and all-``-1e30`` cases fall back to the earliest
   candidate in the top-K ranking, i.e. 1-ply's choice.

   **Important deviation from the literal plan wording.**  The literal rule
   "choose the first action whose best next-state value is highest" is
   available as ``--rerank v2``.  It is badly crippled in this environment
   because it discards the first action's immediate reward and S10's 1-ply
   Q-value: it systematically trades away line clears (0-line actions chosen
   on ~76% of decisions) and scored 22.5% on a 40-game smoke and 16.2% on a
   200-game held-out smoke.  We therefore made the fair 2-ply return the
   default, consistent with the instruction that ``S10_2ply`` must not be a
   crippled player.  ``--rerank q_plus_v2`` (S10's own Q + next-state value)
   and ``--rerank q_plus_08v2`` are also available.  In short smoke ablations
   (200 games each, ``max_steps=300``, seeds 20265001 / 20266001):
   literal ``v2`` 16.2% (held-out seed); ``r+0.8V`` 69.5% / 72.7%;
   ``r+1.0V`` (default) 74.0% / 75.6%; ``Q+V`` 69.9% / 73.5%;
   second-ply hold at ``r+1.0V`` 72.9% (seed 20265001).  These were short
   smoke runs, not the formal 600-seed result.

The first ply is hold-aware and complete.  The top-K limit is real and
applies to the first ply.  ``--ply 2 --topk 1`` reduces exactly to 1-ply by
construction (top-1 candidate is 1-ply's choice).

1-ply equivalence mode
----------------------
With ``--ply 1 --topk 1`` (both players 1-ply, ``--impl auto``) the script
delegates to ``tetris_mlx.fast_trainer.eval_fast.run_tournament_fast`` -- the
same public runner used by ``tools/tournament_battle_fast.py`` -- so per-game
results are identical by construction.  ``--impl custom`` runs this script's
own batched loop even for 1-ply, which is used to check that the custom loop
(which supplies the 1-ply baseline inside a mixed probe) matches the official
runner game-for-game.  ``--impl official`` always delegates and is only valid
when both players are 1-ply.

The external tournament semantics (per-seed 7-bag raw stream shared by both
seats, independent fresh ``BattleArena``/RNG per match, shared-seat piece
streams, ``can_hold`` lock, top-out/no-lock rule, arena ``process_step`` and
match-finalisation rules) mirror ``tools/tournament_battle_fast.py``.

Formal commands
---------------
Precheck (20 seeds, 40 games; 1-ply path delegates to the official runner)::

  $PY -u tools/probe_2ply_lookahead.py \
    --p1 checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz \
    --p2 checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz \
    --matches 20 --seed 20265001 --ply 1 --topk 1 \
    --label1 S10_1ply --label2 S10_1ply

Formal probe (600 seeds, 1200 games; candidate = p2 = S10 2-ply top-K=6)::

  $PY -u tools/probe_2ply_lookahead.py \
    --p1 checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz \
    --p2 checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz \
    --matches 600 --seed 20265001 --p1-ply 1 --p2-ply 2 --topk 6 \
    --label1 S10_1ply --label2 S10_2ply \
    | tee logs/PROBE_s10_1ply_vs_2ply_k6.log

3-ply beam teacher (``--ply 3 --k2 K2``)
----------------------------------------
With ``--p*-ply 3`` (and ``--p*-cross``) a player uses the batched 3-ply beam
from ``tools/s13_beam3.py``: root 80 candidates -> top K1 (``--topk``);
layer 2 executes a1 and enumerates next_1's 40 current placements -> top K2
per root (``--k2``, no second-ply hold); layer 3 executes a2 and enumerates
next_2's 40 placements.  Reward-aware root score:
``max_a2[r1 + gamma*r2 + gamma^2 * max_a3 Q(s2,a3)]`` with ``gamma=1.0``;
dead/terminal branches are ``-1e30`` and dead roots are excluded from labels.
The 1-ply/2-ply paths are untouched.  ``run_s13_collection`` in
``tools/s13_beam3.py`` wraps this runner with per-decision and game-end hooks
for DAgger collection (teacher self-play or 1-ply actors with teacher labels).

CrossActionValueNet models
--------------------------
``--p1-cross PATH`` / ``--p2-cross PATH`` replace that player's S10 MLP with a
``CrossActionValueNet`` checkpoint for both roles: as a 1-ply actor (first-ply
candidate values) and as a 2-ply teacher (first-ply candidate values *and* the
second-ply ``V(s_a)`` values for the next piece's placements, including the
second-ply hold track when ``--second-ply-hold`` is enabled).  The cross model
is evaluated pointwise on the candidate feature rows; invalid slots are
masked with ``-1e30`` exactly as for the S10 score path.  Cross teachers require
78D states.  ``--impl auto`` selects the custom loop whenever a cross model is
supplied, so ``--impl official`` is rejected with cross flags.

Optional diagnostics: ``PROBE_2PLY_DEBUG=1`` prints aggregate search/hold/rank
counters; ``--json NEW_PATH`` writes a ``tetris.tournament_fast.v1`` payload
(must not already exist; not needed for the formal stdout run).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tetris_mlx.battle_engine import compute_attack_power  # noqa: E402
from tetris_mlx.fast_trainer.eval_fast import (  # noqa: E402
    MatchRecord,
    TOURNAMENT_ARENA_SEED,
    TOURNAMENT_SCHEMA,
    TOURNAMENT_SEED_STEP,
    normalize_attacks,
    normalize_winner,
    resolve_model_path,
    run_tournament_fast,
    tournament_seed,
    wilson_interval,
)

DEFAULT_CHECKPOINT = "checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz"
NEG_INF = -1e30
SLOTS = 40
CTX_DIM = 24
HOLD_DIM = 8


# ---------------------------------------------------------------------------
# Pure Python / NumPy helpers (CPU-only, no MLX import; unit-testable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlayerPolicy:
    """Effective decision policy for one player."""

    ply: int
    topk: int
    label: str


@dataclass(frozen=True)
class NextDecisionState:
    """Pure result of advancing one trial action to the next decision."""

    new_hold: int | None
    new_can_hold: bool
    new_ptr: int
    next_piece: int
    next_ctx: np.ndarray
    pending_garbage: int
    b2b: bool
    attacks_sent: int
    is_pc: bool
    attack: int


def encode_hold_onehot(hold_id: int | None) -> np.ndarray:
    """8D hold one-hot (slot 0 = empty), matching eval_fast's helper."""
    vec = np.zeros(HOLD_DIM, dtype=np.float32)
    if hold_id is None or int(hold_id) < 0:
        vec[0] = 1.0
    else:
        vec[1 + int(hold_id)] = 1.0
    return vec


def encode_hold_onehot_batch(hold_ids: Sequence[Any]) -> np.ndarray:
    """Vectorised 8D hold one-hot, matching eval_fast's helper."""
    vec = np.zeros((len(hold_ids), HOLD_DIM), dtype=np.float32)
    for i, hid in enumerate(hold_ids):
        if hid is None or int(hid) < 0:
            vec[i, 0] = 1.0
        else:
            vec[i, 1 + int(hid)] = 1.0
    return vec


def ensure_compact_capacity(capacity: int, n_selected: int) -> int:
    """Local copy of eval_fast's compact-capacity floor for n_selected=2."""
    cap = int(capacity)
    if int(n_selected) == 2:
        cap = max(cap, 256)
    return cap


def tournament_score_mode() -> str:
    """Resolve FAST_TRAINER_TOURNAMENT_SCORE_MODE exactly like eval_fast."""
    value = os.environ.get("FAST_TRAINER_TOURNAMENT_SCORE_MODE", "").strip().lower()
    if not value:
        return "compact"
    if value not in ("reference", "subset", "compact"):
        raise ValueError(
            "FAST_TRAINER_TOURNAMENT_SCORE_MODE must be reference, subset or "
            f"compact, got {value!r}"
        )
    return value


def hold_transition(
    hold_piece: int | None,
    can_hold: bool,
    use_hold: bool,
    p_curr: int,
) -> tuple[int | None, bool, bool]:
    """Legacy hold/pointer transition.

    Returns ``(new_hold, new_can_hold, advance_stream)`` where
    ``advance_stream`` is 1 only for a swap with an empty hold (the caller
    advances the pointer by ``1 + advance_stream``).
    """
    if bool(use_hold) and bool(can_hold):
        return int(p_curr), False, hold_piece is None
    return hold_piece, True, False


def rank_first_actions(
    values: np.ndarray,
    valid: np.ndarray,
    topk: int,
) -> list[tuple[float, int, int]]:
    """Rank one env's 1-ply candidates and return up to ``topk`` tuples.

    ``values`` / ``valid`` are ``(2, 40)`` for current/swap tracks.  Invalid
    slots are dropped.  Order is descending 1-ply value, then current track
    before swap, then lower action index, matching 1-ply's tie behaviour.
    """
    vals = np.asarray(values, dtype=np.float32)
    vmask = np.asarray(valid, dtype=bool)
    if vals.shape != (2, SLOTS) or vmask.shape != (2, SLOTS):
        raise ValueError(
            f"values/valid must be (2,{SLOTS}), got {vals.shape}/{vmask.shape}"
        )
    k = int(topk)
    if k < 1:
        raise ValueError(f"topk must be >= 1, got {topk!r}")
    cands: list[tuple[float, int, int]] = []
    for track in (0, 1):
        for action in range(SLOTS):
            if vmask[track, action]:
                cands.append((float(vals[track, action]), track, action))
    # Stable, deterministic order: value desc, current track first, action asc.
    cands.sort(key=lambda c: (-c[0], c[1], c[2]))
    return cands[:k]


def select_lookahead_candidate(
    candidates: Sequence[tuple[float, int, int]],
    next_values: Sequence[float],
) -> tuple[float, int, int] | None:
    """Pick the candidate with the highest next-state value.

    ``candidates`` is in top-K ranking order.  Ties (including an all-``-1e30``
    dead set) keep the earliest ranked candidate, i.e. 1-ply's choice.
    """
    if not candidates:
        return None
    if len(candidates) != len(next_values):
        raise ValueError(
            f"candidates/next_values length mismatch: {len(candidates)} vs "
            f"{len(next_values)}"
        )
    if len(candidates) == 1:
        return candidates[0]
    arr = np.asarray(next_values, dtype=np.float32)
    return candidates[int(np.argmax(arr))]


def board_metrics_batch(boards: np.ndarray) -> np.ndarray:
    """Return (Q,4) [holes, bumpiness, total_height, max_height] per board."""
    b = np.asarray(boards, dtype=np.int32)
    if b.ndim != 3 or b.shape[1:] != (20, 10):
        raise ValueError(f"boards must be (Q,20,10), got {b.shape}")
    q = b.shape[0]
    if q == 0:
        return np.zeros((0, 4), dtype=np.float64)
    filled = b > 0
    any_block = filled.any(axis=1)  # column occupancy (Q,10)
    first_row = np.where(any_block, np.argmax(filled, axis=1), 20)
    heights = 20 - first_row
    max_height = heights.max(axis=1)
    total_h = heights.sum(axis=1)
    bump = np.abs(np.diff(heights, axis=1)).sum(axis=1)
    cum = np.cumsum(filled.astype(np.int32), axis=1)
    holes = ((cum > 0) & ~filled).sum(axis=(1, 2))
    return np.stack(
        [
            holes.astype(np.float64),
            bump.astype(np.float64),
            total_h.astype(np.float64),
            max_height.astype(np.float64),
        ],
        axis=1,
    )


def s4_hold_v3_base_batch(
    is_valid: np.ndarray,
    lines_cleared: np.ndarray,
    pre_states: np.ndarray,
    next_states: np.ndarray,
    is_pc: np.ndarray,
    from_hold: np.ndarray,
    piece_is_I: np.ndarray,
) -> np.ndarray:
    """Exact NumPy copy of fast_trainer.rollout._s4_hold_v3_batch.

    ``pre_states``/``next_states`` are (Q,5+) vectors with the legacy layout
    [lines, holes, bump, total_h, max_height, ...].  Only total base reward is
    returned (no terminal/arena components); invalid rows get -75.0.
    """
    q = len(is_valid)
    out = np.full(q, -75.0, dtype=np.float64)
    if q == 0 or not np.any(is_valid):
        return out
    vi = np.flatnonzero(is_valid)
    lines = np.clip(lines_cleared[vi].astype(np.int64), 0, 4)
    mh = next_states[vi, 4].astype(np.float64)
    ha = next_states[vi, 1].astype(np.int64)
    hb = pre_states[vi, 1].astype(np.int64)
    hc = np.maximum(0, hb - ha)
    nh = np.maximum(0, ha - hb)
    hold_i = from_hold[vi] & piece_is_I[vi]
    pc = is_pc[vi] & (lines > 0)

    survival = np.zeros(len(vi), dtype=np.float64)
    lines_part = np.zeros(len(vi), dtype=np.float64)
    shaping = np.zeros(len(vi), dtype=np.float64)

    if np.any(pc):
        survival[pc] = 1.0
        lines_part[pc] = np.where(lines[pc] == 4, 84.0, 60.0)
    safe = (~pc) & (mh < 14.0)
    if np.any(safe):
        survival[safe] = 1.0
        ls = lines[safe]
        vals = np.zeros(ls.shape, dtype=np.float64)
        one = ls == 1
        if np.any(one):
            vals[one] = np.where(hc[safe][one] > 0, 1.0, -0.5)
        vals[ls == 2] = 4.0
        vals[ls == 3] = 10.0
        four = ls == 4
        if np.any(four):
            vals[four] = np.where(hold_i[safe][four], 48.0, 32.0)
        lines_part[safe] = vals
    danger = (~pc) & (mh >= 14.0)
    if np.any(danger):
        ld = lines[danger]
        zero = ld == 0
        survival[danger] = np.where(zero, 0.0, 1.0)
        if np.any(zero):
            shaping[danger] = np.where(
                zero, -5.0 - 1.5 * (mh[danger] - 13.0), 0.0
            )
        lv = np.zeros(ld.shape, dtype=np.float64)
        lv[ld == 1] = 4.0
        lv[ld == 2] = 10.0
        lv[ld == 3] = 20.0
        four = ld == 4
        if np.any(four):
            lv[four] = np.where(hold_i[danger][four], 68.0, 52.0)
        lines_part[danger] = lv

    shaping = shaping - 1.2 * nh.astype(np.float64)
    shaping = np.where(ha > 0, shaping - 0.2, shaping)

    pre = pre_states[vi]
    nxt = next_states[vi]
    h0 = pre[:, 1].astype(np.float64)
    b0 = pre[:, 2].astype(np.float64)
    t0 = pre[:, 3].astype(np.float64)
    h1 = nxt[:, 1].astype(np.float64)
    b1 = nxt[:, 2].astype(np.float64)
    t1 = nxt[:, 3].astype(np.float64)
    phi_pre = -(0.05 * h0 + 0.010 * b0 + 0.005 * t0)
    phi_next = -(0.05 * h1 + 0.010 * b1 + 0.005 * t1)
    raw = 0.95 * phi_next - phi_pre
    ps = np.maximum(-0.5, np.minimum(0.5, raw))
    shaping = shaping + ps

    total = ((0.0 + survival) + lines_part) + shaping
    total = np.maximum(-100.0, np.minimum(100.0, total))
    out[vi] = total
    return out


def immediate_self_arena_reward(
    *,
    lines_cleared: int,
    board_after: np.ndarray,
    is_pc: bool,
    pending_garbage: int,
    b2b: bool,
    attacks_sent: int,
    opponent_board: np.ndarray,
    attack_multiplier: float = 2.0,
) -> float:
    """Self-side immediate battle reward from BattleArena.process_step.

    Mirrors the reward terms for one env: dredge scan on the post-clear board
    (as the fast process step does), offset*5, clutch defense +16, attack*4,
    lethal-burst +16.  Terminal win/loss and opponent-side rewards are not
    included.  ``attacks_sent`` is accepted for signature clarity; cumulative
    counters do not enter the immediate reward.
    """
    lines = int(lines_cleared)
    is_pc = bool(is_pc) and lines > 0
    pending = int(pending_garbage)
    attack = int(
        compute_attack_power(lines, bool(b2b), is_pc, float(attack_multiplier))
    )
    reward = 0.0
    offset = min(attack, pending) if attack > 0 else 0
    if attack > 0 and pending > 0:
        reward += offset * 5.0
        if pending >= 4 and offset >= 2:
            reward += 16.0
    rem = attack - offset
    if rem > 0:
        reward += rem * 4.0
        opp = np.asarray(opponent_board, dtype=np.int32)
        has_b = opp > 0
        any_col = has_b.any(axis=0)
        if bool(any_col.any()):
            first_r = np.argmax(has_b, axis=0)
            opp_h = int(np.max(20 - first_r[any_col]))
            if opp_h >= 14:
                reward += 16.0
    if lines > 0:
        b = np.asarray(board_after, dtype=np.int32)
        full_rows = np.all(b > 0, axis=1)
        had_garbage = np.any(b == 8, axis=1)
        dc = int(np.sum(full_rows & had_garbage))
        if dc > 0:
            reward += {1: 3.0, 2: 8.0, 3: 20.0, 4: 32.0}.get(
                dc, float(dc * 8.0)
            )
    return float(reward)


def rerank_scores(
    mode: str,
    candidates: Sequence[tuple[float, int, int]],
    next_values: Sequence[float],
    lines_cleared: Sequence[int],
    *,
    gamma: float = 0.80,
) -> list[float]:
    """Combine first-ply Q / next-state value into a 2-ply ranking score.

    ``v2`` is the literal plan mode (rank by best next-state value only).
    The other modes are diagnostics for finding a fair 2-ply rule: ``q_plus_v2``
    adds the first-ply value to the next-state value; ``q_plus_08v2`` discounts
    the continuation; ``r_plus_v2`` uses a caller-supplied immediate reward in
    place of Q (``next_values`` are then expected to be immediate rewards).
    """
    v1 = [float(c[0]) for c in candidates]
    v2 = [float(v) for v in next_values]
    lines = [int(x) for x in lines_cleared]
    if len(v1) != len(v2) or len(v2) != len(lines):
        raise ValueError("rerank_scores length mismatch")
    if mode == "v2":
        return v2
    if mode == "q_plus_v2":
        return [a + b for a, b in zip(v1, v2)]
    if mode == "q_plus_08v2":
        return [a + gamma * b for a, b in zip(v1, v2)]
    if mode == "v2_plus_lines":
        return [b + 4.0 * l for b, l in zip(v2, lines)]
    if mode == "q_plus_v2_plus_lines":
        return [a + b + 4.0 * l for a, b, l in zip(v1, v2, lines)]
    raise ValueError(f"unknown rerank mode: {mode!r}")


def reward_plus_v2_scores(
    immediate_rewards: Sequence[float],
    next_values: Sequence[float],
    gamma: float,
) -> list[float]:
    """Two-ply return using exact immediate reward + discounted continuation."""
    if len(immediate_rewards) != len(next_values):
        raise ValueError("reward_plus_v2_scores length mismatch")
    return [
        float(r) + float(gamma) * float(v)
        for r, v in zip(immediate_rewards, next_values)
    ]


def lock_and_clear_boards(
    boards: np.ndarray,
    pieces: np.ndarray,
    actions: np.ndarray,
    landings: np.ndarray,
    moves_np: np.ndarray,
    off_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy replica of the engine's selected-lock + line-clear kernels.

    ``boards`` is ``(Q,20,10)`` int32; ``pieces``/``actions``/``landings`` are
    ``(Q,)``.  ``moves_np`` is ``(7,40,2)`` ``(rot,x)`` and ``off_np`` is
    ``(7,40,4,2)`` cell offsets from ``MLXBatchEngine``.  All inputs are
    expected to be valid placements.  Cells are incremented (+1), full rows
    are removed and surviving rows are compacted toward the bottom, matching
    the fused/lock Metal kernels and ``select_board`` + ``_clear_lines``.
    """
    b = np.array(boards, dtype=np.int32, copy=True)
    q = b.shape[0]
    if q == 0:
        return b, np.zeros((0,), dtype=np.int32)
    pcs = np.asarray(pieces, dtype=np.int64).reshape(q)
    acts = np.asarray(actions, dtype=np.int64).reshape(q)
    lands = np.asarray(landings, dtype=np.int64).reshape(q)
    offs = off_np[pcs, acts]  # (Q,4,2)
    xs = moves_np[pcs, acts, 1]
    rows = lands[:, None] + offs[:, :, 0]
    cols = xs[:, None] + offs[:, :, 1]
    qidx = np.arange(q, dtype=np.int64)[:, None]
    np.add.at(b, (qidx, rows, cols), 1)
    full = np.all(b > 0, axis=2)  # (Q,20)
    lines = full.sum(axis=1).astype(np.int32)
    for qi in np.nonzero(full.any(axis=1))[0]:
        keep = b[qi][~full[qi]]
        out = np.zeros((20, 10), dtype=np.int32)
        if keep.shape[0]:
            out[20 - keep.shape[0]:] = keep
        b[qi] = out
    return b, lines


def advance_next_state(
    *,
    hold: int | None,
    can_hold: bool,
    ptr: int,
    use_hold: bool,
    p_curr: int,
    raw: np.ndarray,
    ctx: np.ndarray,
    lines_cleared: int,
    board_after: np.ndarray,
    pending_garbage: int,
    b2b: bool,
    attacks_sent: int,
    attack_multiplier: float = 2.0,
) -> NextDecisionState:
    """Advance one trial first action to the next decision state.

    Board lock/clear is done by the caller.  This helper applies the hold and
    pointer rules, fetches the next piece/context, and applies the
    deterministic self-side arena effects described in the module docstring
    (no opponent move, no incoming attacks, no garbage push/RNG).
    """
    new_hold, new_can_hold, advance = hold_transition(
        hold, can_hold, use_hold, p_curr
    )
    new_ptr = int(ptr) + 1 + int(advance)
    if new_ptr >= len(raw):
        raise IndexError(
            f"next piece pointer {new_ptr} exceeds raw stream length {len(raw)}"
        )
    next_piece = int(raw[new_ptr])
    if new_ptr < len(ctx):
        next_ctx = np.asarray(ctx[new_ptr], dtype=np.float32).copy()
    else:
        next_ctx = np.zeros(CTX_DIM, dtype=np.float32)
    lines = int(lines_cleared)
    is_pc = bool(lines > 0 and not np.any(board_after))
    pending_t = int(pending_garbage)
    b2b_t = bool(b2b)
    attack = int(
        compute_attack_power(lines, b2b_t, is_pc, float(attack_multiplier))
    )
    offset = min(attack, pending_t) if attack > 0 else 0
    # We do not simulate the end-of-turn garbage push; on a no-clear trial the
    # pending queue (and therefore the pre-push board) is carried as-is.
    pending_next = (pending_t - offset) if lines > 0 else pending_t
    attacks_next = int(attacks_sent) + (attack - offset)
    if lines == 4 or is_pc:
        b2b_next = True
    elif lines > 0:
        b2b_next = False
    else:
        b2b_next = b2b_t
    return NextDecisionState(
        new_hold=new_hold,
        new_can_hold=new_can_hold,
        new_ptr=new_ptr,
        next_piece=next_piece,
        next_ctx=next_ctx,
        pending_garbage=pending_next,
        b2b=b2b_next,
        attacks_sent=attacks_next,
        is_pc=is_pc,
        attack=attack,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Read-only 2-ply lookahead ceiling probe (S10) using the "
            "fast_trainer inference/environment cores."
        )
    )
    ap.add_argument("--p1", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--p2", default=DEFAULT_CHECKPOINT)
    ap.add_argument(
        "--matches",
        type=int,
        default=600,
        help="seeds; each seed is played twice (seat-swapped)",
    )
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20265001)
    ap.add_argument("--label1", default=None)
    ap.add_argument("--label2", default=None)
    ap.add_argument(
        "--ply",
        type=int,
        choices=(1, 2, 3),
        default=2,
        help="default search depth for both players (default: 2; 3 = 3-ply beam teacher)",
    )
    ap.add_argument(
        "--topk",
        type=int,
        default=6,
        help="default first-ply top-K candidate limit (default: 6)",
    )
    ap.add_argument(
        "--k2",
        type=int,
        default=3,
        help="3-ply beam layer-2 width K2 per root (default: 3; used only for ply=3)",
    )
    ap.add_argument(
        "--p1-ply",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help="override --ply for p1",
    )
    ap.add_argument(
        "--p2-ply",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help="override --ply for p2",
    )
    ap.add_argument("--p1-topk", type=int, default=None, help="override --topk for p1")
    ap.add_argument("--p2-topk", type=int, default=None, help="override --topk for p2")
    ap.add_argument(
        "--batch-size",
        type=int,
        default=64,
        dest="batch_size",
        help="concurrent matches in the batched runner (default: 64)",
    )
    ap.add_argument(
        "--rerank",
        choices=(
            "r_plus_v2",
            "v2",
            "q_plus_v2",
            "q_plus_08v2",
            "v2_plus_lines",
            "q_plus_v2_plus_lines",
        ),
        default="r_plus_v2",
        help=(
            "2-ply rerank score (default r_plus_v2: exact immediate reward + "
            "gamma * best next-state value; v2 is the literal plan's "
            "next-state-value-only rule, kept for ablation)"
        ),
    )
    ap.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="continuation weight for --rerank r_plus_v2 (default: 1.0)",
    )
    ap.add_argument(
        "--second-ply-hold",
        action="store_true",
        default=False,
        dest="second_ply_hold",
        help=(
            "also evaluate the hold track at the second ply when can_hold is "
            "true after the first action (default off: plan's 40 current "
            "placements only)"
        ),
    )
    ap.add_argument(
        "--p1-cross",
        default=None,
        dest="p1_cross",
        help=(
            "optional CrossActionValueNet checkpoint used for p1's action "
            "values instead of the S10 MLP: as a 1-ply actor and/or a 2-ply "
            "teacher (first-ply values and second-ply V(s_a)); implies custom loop"
        ),
    )
    ap.add_argument(
        "--p2-cross",
        default=None,
        dest="p2_cross",
        help=(
            "optional CrossActionValueNet checkpoint used for p2's action "
            "values instead of the S10 MLP: as a 1-ply actor and/or a 2-ply "
            "teacher (first-ply values and second-ply V(s_a)); implies custom loop"
        ),
    )
    ap.add_argument(
        "--p1-board2d",
        default=None,
        dest="p1_board2d",
        help=(
            "optional Board2DCrossActionValueNet checkpoint used for p1's "
            "1-ply action values (requires p1 ply=1, implies custom loop)"
        ),
    )
    ap.add_argument(
        "--p2-board2d",
        default=None,
        dest="p2_board2d",
        help=(
            "optional Board2DCrossActionValueNet checkpoint used for p2's "
            "1-ply action values (requires p2 ply=1, implies custom loop)"
        ),
    )
    ap.add_argument(
        "--p1-hybrid-board2d",
        default=None,
        dest="p1_hybrid_board2d",
        help=(
            "Hybrid 3-ply leaf Board2D checkpoint for p1: 78D S12 prunes roots/"
            "layer2 and Board2D scores the layer-3 leaf (requires p1 ply=3 and "
            "--p1-cross)"
        ),
    )
    ap.add_argument(
        "--p2-hybrid-board2d",
        default=None,
        dest="p2_hybrid_board2d",
        help=(
            "Hybrid 3-ply leaf Board2D checkpoint for p2: 78D S12 prunes roots/"
            "layer2 and Board2D scores the layer-3 leaf (requires p2 ply=3 and "
            "--p2-cross)"
        ),
    )
    ap.add_argument(
        "--hybrid-compile-leaf",
        action="store_true",
        default=False,
        dest="hybrid_compile_leaf",
        help="enable Board2D compiled inference for hybrid 3-ply leaves",
    )
    ap.add_argument(
        "--p1-s14-board2d",
        default=None,
        dest="p1_s14_board2d",
        help=(
            "S15 full-stack S14 beam for p1: Board2D checkpoint scores root, "
            "layer 2 and layer 3 (requires p1 ply=3, topk>=2; no --p1-cross)"
        ),
    )
    ap.add_argument(
        "--p2-s14-board2d",
        default=None,
        dest="p2_s14_board2d",
        help=(
            "S15 full-stack S14 beam for p2: Board2D checkpoint scores root, "
            "layer 2 and layer 3 (requires p2 ply=3, topk>=2; no --p2-cross)"
        ),
    )
    ap.add_argument(
        "--p1-s14-depth",
        type=int,
        choices=(2, 3),
        default=3,
        dest="p1_s14_depth",
        help="S14 beam depth for p1 (default 3; 2 = root + layer-2 only)",
    )
    ap.add_argument(
        "--p2-s14-depth",
        type=int,
        choices=(2, 3),
        default=3,
        dest="p2_s14_depth",
        help="S14 beam depth for p2 (default 3; 2 = root + layer-2 only)",
    )
    ap.add_argument(
        "--s14-compile",
        action="store_true",
        default=False,
        dest="s14_compile",
        help="enable compiled Board2D inference for S15 full-stack beam",
    )
    ap.add_argument(
        "--p1-s14-reference",
        action="store_true",
        default=False,
        dest="p1_s14_reference",
        help="use the slow canonical-80 unbatched eager S14 reference labeler (p1)",
    )
    ap.add_argument(
        "--p2-s14-reference",
        action="store_true",
        default=False,
        dest="p2_s14_reference",
        help="use the slow canonical-80 unbatched eager S14 reference labeler (p2)",
    )
    ap.add_argument(
        "--impl",
        choices=("auto", "official", "custom"),
        default="auto",
        help=(
            "auto (default): delegate all-1-ply runs to the official fast "
            "runner, use the custom loop for any 2-ply player; official: "
            "always delegate (requires both players 1-ply); custom: always "
            "use this script's batched loop (for equivalence checks)"
        ),
    )
    ap.add_argument(
        "--json",
        default=None,
        dest="json_path",
        help=(
            "optional new path for a tetris.tournament_fast.v1 payload "
            "(must not exist; not needed for the formal stdout probe)"
        ),
    )
    return ap.parse_args(argv)


def resolve_policies(
    args: argparse.Namespace,
) -> tuple[PlayerPolicy, PlayerPolicy]:
    """Resolve per-player effective ply/topk and validate them."""
    p1_ply = args.ply if args.p1_ply is None else args.p1_ply
    p2_ply = args.ply if args.p2_ply is None else args.p2_ply
    p1_topk = args.topk if args.p1_topk is None else args.p1_topk
    p2_topk = args.topk if args.p2_topk is None else args.p2_topk
    for name, ply in (("p1", p1_ply), ("p2", p2_ply)):
        if int(ply) not in (1, 2, 3):
            raise ValueError(f"{name} ply must be 1, 2 or 3, got {ply!r}")
    for name, topk in (("p1", p1_topk), ("p2", p2_topk)):
        if int(topk) < 1:
            raise ValueError(f"{name} topk must be >= 1, got {topk!r}")
        if int(topk) > 2 * SLOTS:
            raise ValueError(
                f"{name} topk must be <= {2 * SLOTS} (max valid candidates), "
                f"got {topk!r}"
            )
    if int(args.matches) < 0:
        raise ValueError(f"matches must be >= 0, got {args.matches!r}")
    if int(args.max_steps) < 0:
        raise ValueError(f"max-steps must be >= 0, got {args.max_steps!r}")
    if int(args.batch_size) < 1:
        raise ValueError(f"batch-size must be >= 1, got {args.batch_size!r}")
    if args.impl == "official" and (p1_ply != 1 or p2_ply != 1):
        raise ValueError("--impl official requires both players to be 1-ply")
    p1_cross = getattr(args, "p1_cross", None)
    p2_cross = getattr(args, "p2_cross", None)
    # CrossActionValueNet models can serve as 1-ply actors or 2-ply
    # teachers; both first-ply candidates and second-ply V(s_a) use the
    # supplied cross model for that player.
    if (p1_cross or p2_cross) and args.impl == "official":
        raise ValueError("--impl official cannot be used with --p*-cross")
    k2 = int(getattr(args, "k2", 3))
    if k2 < 1 or k2 > SLOTS:
        raise ValueError(f"k2 must be in 1..{SLOTS}, got {k2!r}")
    if p1_ply == 3 and not p1_cross and not getattr(args, "p1_s14_board2d", None):
        raise ValueError("--p1-ply 3 requires --p1-cross (3-ply uses CrossActionValueNet)")
    if p2_ply == 3 and not p2_cross and not getattr(args, "p2_s14_board2d", None):
        raise ValueError("--p2-ply 3 requires --p2-cross (3-ply uses CrossActionValueNet)")
    if p1_ply == 3 and int(p1_topk) < 2:
        raise ValueError("--p1-ply 3 requires p1 topk (K1) >= 2")
    if p2_ply == 3 and int(p2_topk) < 2:
        raise ValueError("--p2-ply 3 requires p2 topk (K1) >= 2")
    p1_b2d = getattr(args, "p1_board2d", None)
    p2_b2d = getattr(args, "p2_board2d", None)
    if p1_b2d and p1_cross:
        raise ValueError("use either --p1-board2d or --p1-cross, not both")
    if p2_b2d and p2_cross:
        raise ValueError("use either --p2-board2d or --p2-cross, not both")
    if p1_b2d and int(p1_ply) != 1:
        raise ValueError("--p1-board2d requires p1 ply=1")
    if p2_b2d and int(p2_ply) != 1:
        raise ValueError("--p2-board2d requires p2 ply=1")
    if (p1_b2d or p2_b2d) and args.impl == "official":
        raise ValueError("--impl official cannot be used with --p*-board2d")
    p1_hyb = getattr(args, "p1_hybrid_board2d", None)
    p2_hyb = getattr(args, "p2_hybrid_board2d", None)
    p1_s14 = getattr(args, "p1_s14_board2d", None)
    p2_s14 = getattr(args, "p2_s14_board2d", None)
    if p1_s14:
        if p1_ply != 3:
            raise ValueError("--p1-s14-board2d requires p1 ply=3")
        if p1_cross or p1_b2d or p1_hyb:
            raise ValueError(
                "--p1-s14-board2d cannot be combined with --p1-cross/"
                "--p1-board2d/--p1-hybrid-board2d"
            )
    if p2_s14:
        if p2_ply != 3:
            raise ValueError("--p2-s14-board2d requires p2 ply=3")
        if p2_cross or p2_b2d or p2_hyb:
            raise ValueError(
                "--p2-s14-board2d cannot be combined with --p2-cross/"
                "--p2-board2d/--p2-hybrid-board2d"
            )
    if p1_hyb and p1_b2d:
        raise ValueError(
            "use either --p1-hybrid-board2d or --p1-board2d, not both"
        )
    if p2_hyb and p2_b2d:
        raise ValueError(
            "use either --p2-hybrid-board2d or --p2-board2d, not both"
        )
    if p1_hyb and int(p1_ply) != 3:
        raise ValueError("--p1-hybrid-board2d requires p1 ply=3")
    if p2_hyb and int(p2_ply) != 3:
        raise ValueError("--p2-hybrid-board2d requires p2 ply=3")
    if p1_hyb and not p1_cross:
        raise ValueError("--p1-hybrid-board2d requires --p1-cross (S12 prune)")
    if p2_hyb and not p2_cross:
        raise ValueError("--p2-hybrid-board2d requires --p2-cross (S12 prune)")
    if (p1_hyb or p2_hyb) and args.impl == "official":
        raise ValueError("--impl official cannot be used with hybrid 3-ply")
    if (p1_s14 or p2_s14) and args.impl == "official":
        raise ValueError("--impl official cannot be used with S14 beam")
    if getattr(args, "p1_s14_reference", False) and not p1_s14:
        raise ValueError("--p1-s14-reference requires --p1-s14-board2d")
    if getattr(args, "p2_s14_reference", False) and not p2_s14:
        raise ValueError("--p2-s14-reference requires --p2-s14-board2d")
    l1 = args.label1 or Path(args.p1).stem
    l2 = args.label2 or Path(args.p2).stem
    return (
        PlayerPolicy(ply=int(p1_ply), topk=int(p1_topk), label=str(l1)),
        PlayerPolicy(ply=int(p2_ply), topk=int(p2_topk), label=str(l2)),
    )


# ---------------------------------------------------------------------------
# Records, summary, and reporting
# ---------------------------------------------------------------------------


def summarize_records(records: Sequence[MatchRecord]) -> dict[str, Any]:
    """Same summary statistics as eval_fast._summarize_records."""
    recs = list(records)
    w1 = sum(1 for r in recs if r.winner == 0)
    w2 = sum(1 for r in recs if r.winner == 1)
    draws = sum(1 for r in recs if r.winner is None)
    n = len(recs)
    decisive = w1 + w2
    lo, hi = wilson_interval(w1, decisive) if decisive else (0.0, 1.0)
    if n:
        avg_atk1 = sum(int(r.atk1) for r in recs) / n
        avg_atk2 = sum(int(r.atk2) for r in recs) / n
        avg_steps = sum(int(r.steps) for r in recs) / n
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


def sort_and_validate_records(
    records: Sequence[MatchRecord],
) -> list[MatchRecord]:
    """Sort by (seed, seat) and enforce the official record invariants."""
    out = list(records)
    for rec in out:
        if not isinstance(rec, MatchRecord):
            raise TypeError(f"expected MatchRecord, got {type(rec)!r}")
        if int(rec.seat) not in (0, 1):
            raise ValueError(f"invalid seat {rec.seat!r} for seed {rec.seed!r}")
        if rec.winner is not None and int(rec.winner) not in (0, 1):
            raise ValueError(
                f"invalid winner {rec.winner!r} for seed {rec.seed!r}, "
                f"seat {rec.seat!r}"
            )
    out.sort(key=lambda r: (int(r.seed), int(r.seat)))
    keys = [(int(r.seed), int(r.seat)) for r in out]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (seed, seat) MatchRecord entries")
    return out


def print_tournament_header(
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


def print_tournament_summary(
    summary: dict[str, Any], label1: str, label2: str
) -> None:
    """Official two-sided summary block (same framing as the fast tool)."""
    w1 = summary["w1"]
    w2 = summary["w2"]
    draws = summary["draws"]
    n = summary["n"]
    decisive = summary["decisive"]
    lo = summary["lo"]
    hi = summary["hi"]
    pct = lambda value: 100.0 * value / max(1, n)  # noqa: E731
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


def print_probe_summary(
    summary: dict[str, Any],
    p1: PlayerPolicy,
    p2: PlayerPolicy,
    *,
    elapsed_s: float,
    total_wall_s: float,
    impl: str,
) -> None:
    """Probe-specific report: candidate is p2; both shares and CIs shown."""
    w1 = int(summary["w1"])
    w2 = int(summary["w2"])
    draws = int(summary["draws"])
    n = int(summary["n"])
    decisive = int(summary["decisive"])
    if decisive:
        lo1, hi1 = wilson_interval(w1, decisive)
        lo2, hi2 = wilson_interval(w2, decisive)
    else:
        lo1, hi1 = 0.0, 1.0
        lo2, hi2 = 0.0, 1.0
    k1 = p1.topk if p1.ply >= 2 else 0
    k2 = p2.topk if p2.ply >= 2 else 0
    print(f"\n{'=' * 74}")
    print("PROBE SUMMARY: 2-ply lookahead ceiling")
    print(f"{'=' * 74}")
    print(
        f"  p1 (opponent/reference): {p1.label}  "
        f"[ply={p1.ply}, topk={k1 if k1 else 'n/a'}]"
    )
    print(
        f"  p2 (candidate/lookahead): {p2.label}  "
        f"[ply={p2.ply}, topk={k2 if k2 else 'n/a'}]"
    )
    print(f"  runner impl: {impl}")
    print(f"  records n={n}  decisive={decisive}  draws={draws}")
    if decisive:
        print(
            f"  candidate (p2 = {p2.label}) wins={w2}: "
            f"share of decisive = {100 * w2 / decisive:.2f}%  "
            f"95% Wilson CI [{100 * lo2:.2f}%, {100 * hi2:.2f}%]"
        )
        print(
            f"  opponent  (p1 = {p1.label}) wins={w1}: "
            f"share of decisive = {100 * w1 / decisive:.2f}%  "
            f"95% Wilson CI [{100 * lo1:.2f}%, {100 * hi1:.2f}%]"
        )
        if lo2 > 0.5:
            verdict = (
                f"{p2.label} (candidate) is better; the interval excludes 50%."
            )
        elif hi2 < 0.5:
            verdict = (
                f"{p1.label} (opponent) is better; the interval excludes 50%."
            )
        else:
            verdict = (
                "INCONCLUSIVE -- the interval contains 50%, so this match "
                "count cannot separate them."
            )
        print(f"  two-sided verdict (candidate = p2): {verdict}")
    else:
        print("  two-sided verdict (candidate = p2): no decisive matches.")
    print(f"  timing: elapsed_s={elapsed_s:.2f}s  total_wall_s={total_wall_s:.2f}s")
    if n:
        print(
            f"  per-game: elapsed={elapsed_s / n:.4f}s  "
            f"total_wall={total_wall_s / n:.4f}s"
        )
    print(f"{'=' * 74}\n", flush=True)


def _build_json_payload(
    meta: dict[str, Any],
    records: Sequence[MatchRecord],
    summary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": TOURNAMENT_SCHEMA,
        "meta": meta,
        "records": [r.as_dict() for r in records],
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Custom batched tournament loop (mixed 1-ply / 2-ply players)
# ---------------------------------------------------------------------------


@dataclass
class ProbeMatchState:
    """Per-match state, mirroring eval_fast._FastMatchState."""

    seed: int
    seat: int
    raw: np.ndarray
    ctx: np.ndarray
    arena: Any
    boards: np.ndarray
    holds: list[int | None]
    can_hold: list[bool]
    ptrs: list[int]
    step: int = 0
    finished: bool = False

    def can_step(self, max_steps: int) -> bool:
        return (
            int(self.step) < int(max_steps)
            and int(self.ptrs[0]) < len(self.raw) - 5
            and int(self.ptrs[1]) < len(self.raw) - 5
        )


def _finish_probe_match(
    match: ProbeMatchState,
    raw_winner: int | None,
    records: list[MatchRecord],
    trajectory_hook: Any = None,
) -> None:
    left_atk = int(match.arena.attacks_sent[0])
    right_atk = int(match.arena.attacks_sent[1])
    winner = normalize_winner(match.seat, raw_winner)
    atk1, atk2 = normalize_attacks(match.seat, left_atk, right_atk)
    records.append(
        MatchRecord(
            seed=int(match.seed),
            seat=int(match.seat),
            winner=winner,
            steps=int(match.step),
            atk1=int(atk1),
            atk2=int(atk2),
        )
    )
    match.finished = True
    if trajectory_hook is not None:
        fn = getattr(trajectory_hook, "on_game_end", None)
        if fn is not None:
            fn((int(match.seed), int(match.seat)), raw_winner)


def _run_custom_tournament(
    p1_path: Any,
    p2_path: Any,
    matches: int,
    max_steps: int,
    base_seed: int,
    label1: str,
    label2: str,
    batch_matches: int,
    p1_ply: int,
    p1_topk: int,
    p2_ply: int,
    p2_topk: int,
    json_path: Any = None,
    second_hold: bool = False,
    rerank_mode: str = "r_plus_v2",
    rerank_gamma: float = 1.0,
    collector: Any = None,
    p1_cross: Any = None,
    p2_cross: Any = None,
    k2: int = 3,
    trajectory_hook: Any = None,
    label_beam3: Any = None,
    p1_board2d: Any = None,
    p2_board2d: Any = None,
    p1_hybrid_board2d: Any = None,
    p2_hybrid_board2d: Any = None,
    hybrid_compile_leaf: bool = False,
    p1_s14_board2d: Any = None,
    p2_s14_board2d: Any = None,
    p1_s14_depth: int = 3,
    p2_s14_depth: int = 3,
    s14_compile: bool = False,
    p1_s14_reference: bool = False,
    p2_s14_reference: bool = False,
) -> dict[str, Any]:
    """Batched seat-swapped tournament with per-player 1-ply/2-ply policies.

    Mirrors ``eval_fast._run_tournament_batched`` for streams, arenas, seats,
    records and timing; adds the top-K 2-ply search for players whose
    effective policy is ``ply >= 2 and topk >= 2``.  Players with ``ply == 1``
    (or ``topk == 1``) take the exact official 1-ply choice.
    """
    out_path = Path(json_path) if json_path is not None else None
    if out_path is not None and out_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing JSON output: {out_path}"
        )

    import mlx.core as mx
    from src.ai.mlx_model import MLXValueModel
    from tetris_mlx.battle_engine import BattleArena
    from tetris_mlx.context import compute_lookahead_context
    from tetris_mlx.engine import MLXBatchEngine
    from tetris_mlx.fast_trainer.features import (
        TrackInputs,
        build_eval_states,
        compact_capacity,
    )
    from tetris_mlx.fast_trainer.inference import (
        best_actions,
        load_weights,
        score_tracks,
    )
    from tools.train_mlx_probe import SevenBagStream

    total_wall_start = time.perf_counter()
    cross_p1 = None
    cross_p2 = None
    s14_p1 = None
    s14_p2 = None
    board2d_p1 = None
    board2d_p2 = None
    if p1_s14_board2d:
        from src.ai.board2d_model import Board2DCrossActionValueNet

        s14_p1 = Board2DCrossActionValueNet.from_npz(
            resolve_model_path(p1_s14_board2d)
        )
        board2d_p1 = s14_p1
        d1 = int(getattr(s14_p1, "STATE_SIZE", 78))
        weights_p1 = None
    elif p1_board2d:
        from src.ai.board2d_model import Board2DCrossActionValueNet

        board2d_p1 = Board2DCrossActionValueNet.from_npz(
            resolve_model_path(p1_board2d)
        )
        d1 = int(getattr(board2d_p1, "STATE_SIZE", 78))
        weights_p1 = None
    elif p1_cross:
        from src.ai.mlx_cross_model import CrossActionValueNet

        cross_p1 = CrossActionValueNet.from_npz(resolve_model_path(p1_cross))
        d1 = int(getattr(cross_p1, "STATE_SIZE", 78))
        weights_p1 = None
    else:
        model1 = MLXValueModel.from_npz(resolve_model_path(p1_path))
        d1 = int(model1.state_size)
        weights_p1 = load_weights(model1)
    if p2_s14_board2d:
        from src.ai.board2d_model import Board2DCrossActionValueNet

        s14_p2 = Board2DCrossActionValueNet.from_npz(
            resolve_model_path(p2_s14_board2d)
        )
        board2d_p2 = s14_p2
        d2 = int(getattr(s14_p2, "STATE_SIZE", 78))
        weights_p2 = None
    elif p2_board2d:
        from src.ai.board2d_model import Board2DCrossActionValueNet

        board2d_p2 = Board2DCrossActionValueNet.from_npz(
            resolve_model_path(p2_board2d)
        )
        d2 = int(getattr(board2d_p2, "STATE_SIZE", 78))
        weights_p2 = None
    elif p2_cross:
        from src.ai.mlx_cross_model import CrossActionValueNet

        cross_p2 = CrossActionValueNet.from_npz(resolve_model_path(p2_cross))
        d2 = int(getattr(cross_p2, "STATE_SIZE", 78))
        weights_p2 = None
    else:
        model2 = MLXValueModel.from_npz(resolve_model_path(p2_path))
        d2 = int(model2.state_size)
        weights_p2 = load_weights(model2)
    dmax = max(d1, d2)
    if (
        cross_p1 is not None
        or cross_p2 is not None
        or board2d_p1 is not None
        or board2d_p2 is not None
    ) and dmax != 78:
        raise ValueError(
            "CrossActionValueNet teachers require 78D states; got "
            f"d1={d1}, d2={d2}"
        )

    print_tournament_header(matches, max_steps, label1, label2, d1, d2)

    items: list[tuple[int, int]] = []
    for i in range(int(matches)):
        seed = tournament_seed(base_seed, i)
        items.append((seed, 0))
        items.append((seed, 1))

    loop_start = time.perf_counter()
    records: list[MatchRecord] = []
    elapsed_s = 0.0
    total_wall_s = 0.0

    if items:
        slots_per_batch = min(int(batch_matches), len(items))
        n_envs = max(2 * slots_per_batch, 8)
        engine = MLXBatchEngine(n_envs, feature_size=30)
        moves_np = np.asarray(engine.moves, dtype=np.int32)
        off_np = np.asarray(engine._action_offsets, dtype=np.int32)

        search2_p1 = bool(p1_ply == 2 and p1_topk >= 2)
        search2_p2 = bool(p2_ply == 2 and p2_topk >= 2)
        search3_p1 = bool(p1_ply >= 3 and p1_topk >= 2)
        search3_p2 = bool(p2_ply >= 3 and p2_topk >= 2)
        trials_per_slot = (int(p1_topk) if search2_p1 else 0) + (
            int(p2_topk) if search2_p2 else 0
        )
        if trials_per_slot > 0:
            trial_capacity = int(max(4, slots_per_batch * trials_per_slot))
            # Pair layout: trial self row at 2q, copied opponent snapshot at
            # 2q+1; padding rows stay inactive/zero.  Minimum engine batch 8.
            engine2 = MLXBatchEngine(2 * trial_capacity, feature_size=30)
        else:
            trial_capacity = 0
            engine2 = None
        beam3_p1 = None
        beam3_p2 = None
        if search3_p1 or search3_p2:
            from tools.s13_beam3 import Beam3Labeler

            if search3_p1:
                if s14_p1 is not None:
                    if p1_s14_reference:
                        from tools.s14_beam3 import S14ReferenceLabeler

                        beam3_p1 = S14ReferenceLabeler(
                            board2d_model=s14_p1,
                            k1=int(p1_topk), k2=int(k2),
                            gamma=float(rerank_gamma), label_k=6,
                            depth=int(p1_s14_depth),
                        )
                    else:
                        from tools.s14_beam3 import S14BeamLabeler

                        beam3_p1 = S14BeamLabeler(
                            board2d_model=s14_p1,
                            k1=int(p1_topk), k2=int(k2),
                            gamma=float(rerank_gamma), label_k=6,
                            max_states=max(1, int(slots_per_batch)),
                            depth=int(p1_s14_depth),
                            compile_model=bool(s14_compile),
                        )
                else:
                    if not p1_cross:
                        raise ValueError("--p1-ply 3 requires --p1-cross")
                    beam3_p1 = Beam3Labeler(
                        p1_cross, k1=int(p1_topk), k2=int(k2),
                        gamma=float(rerank_gamma), label_k=6,
                        max_states=max(1, int(slots_per_batch)),
                        leaf_board2d_path=p1_hybrid_board2d,
                        compile_leaf=bool(hybrid_compile_leaf)
                        if p1_hybrid_board2d
                        else False,
                    )
            if search3_p2:
                if s14_p2 is not None:
                    if p2_s14_reference:
                        from tools.s14_beam3 import S14ReferenceLabeler

                        beam3_p2 = S14ReferenceLabeler(
                            board2d_model=s14_p2,
                            k1=int(p2_topk), k2=int(k2),
                            gamma=float(rerank_gamma), label_k=6,
                            depth=int(p2_s14_depth),
                        )
                    else:
                        from tools.s14_beam3 import S14BeamLabeler

                        beam3_p2 = S14BeamLabeler(
                            board2d_model=s14_p2,
                            k1=int(p2_topk), k2=int(k2),
                            gamma=float(rerank_gamma), label_k=6,
                            max_states=max(1, int(slots_per_batch)),
                            depth=int(p2_s14_depth),
                            compile_model=bool(s14_compile),
                        )
                else:
                    if not p2_cross:
                        raise ValueError("--p2-ply 3 requires --p2-cross")
                    beam3_p2 = Beam3Labeler(
                        p2_cross, k1=int(p2_topk), k2=int(k2),
                        gamma=float(rerank_gamma), label_k=6,
                        max_states=max(1, int(slots_per_batch)),
                        leaf_board2d_path=p2_hybrid_board2d,
                        compile_leaf=bool(hybrid_compile_leaf)
                        if p2_hybrid_board2d
                        else False,
                    )

        chunk = min(int(max_steps) + 100, 10500)
        score_mode = tournament_score_mode()
        debug_enabled = os.environ.get("PROBE_2PLY_DEBUG", "").strip().lower() not in (
            "",
            "0",
            "false",
            "no",
        )
        if rerank_mode not in (
            "v2",
            "q_plus_v2",
            "q_plus_08v2",
            "v2_plus_lines",
            "q_plus_v2_plus_lines",
            "r_plus_v2",
        ):
            raise ValueError(f"invalid rerank mode: {rerank_mode!r}")
        debug: dict[str, Any] = {
            "all_decisions": 0,
            "all_hold": 0,
            "one_ply_hold": 0,
            "search_decisions": 0,
            "search_top1_hold": 0,
            "search_chosen_hold": 0,
            "search_switches": 0,
            "search_dead_next": 0,
            "chosen_rank": {},
            "chosen_lines": {},
            "top1_lines": {},
        }
        raw_cache: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
        slots: list[ProbeMatchState | None] = [None] * slots_per_batch
        next_item = 0
        next_progress = 20
        last_progress_done = 0
        progress_start = time.perf_counter()

        def make_match(seed: int, seat: int) -> ProbeMatchState:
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
            match = ProbeMatchState(
                seed=int(seed),
                seat=int(seat),
                raw=raw,
                ctx=ctx,
                arena=arena,
                boards=np.zeros((2, 20, 10), dtype=np.int32),
                holds=[None, None],
                can_hold=[True, True],
                ptrs=[0, 0],
            )
            return match

        def print_progress(done: int) -> None:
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

        def eval_second_ply_pass(
            boards_q,
            pieces_q,
            ctxs_q,
            hold_codes,
            pending_q,
            b2b_q,
            attacks_q,
            owner_q,
            active_q,
            opp_boards_q,
            opp_pending_q,
            opp_b2b_q,
            opp_attacks_q,
            n_trials,
        ):
            """Evaluate one second-ply track (current or hold) for trials.

            Returns ``(n_trials,)`` best valid S10 value per trial (``-1e30``
            when the trial is inactive in this pass or has no valid second-ply
            placement).  Each trial row is paired with a copy of its actual
            opponent's snapshot so battle features use the real opponent.
            """
            b2 = 2 * trial_capacity
            boards2 = np.zeros((b2, 20, 10), dtype=np.int32)
            next_piece2 = np.zeros(b2, dtype=np.int32)
            ctx2 = np.zeros((b2, CTX_DIM), dtype=np.float32)
            hold2 = np.zeros((b2, HOLD_DIM), dtype=np.float32)
            pending2 = np.zeros(b2, dtype=np.int32)
            b2b2 = np.zeros(b2, dtype=bool)
            attacks2 = np.zeros(b2, dtype=np.int32)
            owner2 = np.full(b2, -1, dtype=np.int8)
            row_active = np.zeros(b2, dtype=bool)
            for qi in np.flatnonzero(active_q):
                r = 2 * qi
                boards2[r] = boards_q[qi]
                next_piece2[r] = pieces_q[qi]
                ctx2[r] = ctxs_q[qi]
                hold2[r] = encode_hold_onehot(hold_codes[qi])
                pending2[r] = pending_q[qi]
                b2b2[r] = b2b_q[qi]
                attacks2[r] = attacks_q[qi]
                owner2[r] = owner_q[qi]
                row_active[r] = True
                boards2[r + 1] = opp_boards_q[qi]
                pending2[r + 1] = opp_pending_q[qi]
                b2b2[r + 1] = opp_b2b_q[qi]
                attacks2[r + 1] = opp_attacks_q[qi]

            boards2_mx = mx.array(boards2, dtype=mx.int32)
            next_piece2_mx = mx.array(next_piece2, dtype=mx.int32)
            f2, v2, l2, m2, off2, land2 = engine2.step_compact(
                boards2_mx, next_piece2_mx
            )
            row_active_mx = mx.array(row_active)
            v2_eff = v2 & row_active_mx[:, None]
            track2 = TrackInputs(
                state_size=dmax,
                boards=boards2_mx,
                board_feat=f2,
                valid=v2_eff,
                lines=l2,
                landing=land2,
                ctx=ctx2,
                hold_onehot=hold2,
                pending_garbage=pending2,
                b2b=b2b2,
                attacks_sent=attacks2,
                attack_multiplier=2.0,
            )
            state2 = build_eval_states(track2)
            valid2 = v2_eff[None]
            mask_p1 = row_active & (owner2 == 0)
            mask_p2 = row_active & (owner2 == 1)
            has_p1 = bool(mask_p1.any())
            has_p2 = bool(mask_p2.any())
            vals2_p1 = None
            vals2_p2 = None
            if has_p1:
                if cross_p1 is not None:
                    _allow21 = mx.logical_and(
                        valid2[0], mx.array(mask_p1)[:, None]
                    )
                    vals2_p1 = mx.where(
                        _allow21,
                        cross_p1(state2),
                        mx.array(NEG_INF, dtype=mx.float32),
                    )[None]
                else:
                    nsel = int(mask_p1.sum())
                    cap = ensure_compact_capacity(
                        compact_capacity(next_piece2, mask_p1, tracks=1), nsel
                    )
                    vals2_p1 = score_tracks(
                        state2[None],
                        valid2,
                        weights_p1,
                        mask_p1,
                        mode=score_mode,
                        capacity=cap,
                    )
            if has_p2:
                if cross_p2 is not None:
                    _allow22 = mx.logical_and(
                        valid2[0], mx.array(mask_p2)[:, None]
                    )
                    vals2_p2 = mx.where(
                        _allow22,
                        cross_p2(state2),
                        mx.array(NEG_INF, dtype=mx.float32),
                    )[None]
                else:
                    nsel = int(mask_p2.sum())
                    cap = ensure_compact_capacity(
                        compact_capacity(next_piece2, mask_p2, tracks=1), nsel
                    )
                    vals2_p2 = score_tracks(
                        state2[None],
                        valid2,
                        weights_p2,
                        mask_p2,
                        mode=score_mode,
                        capacity=cap,
                    )
            if has_p1 and has_p2:
                vals2 = mx.where(
                    mx.array(mask_p1)[None, :, None], vals2_p1, vals2_p2
                )
            elif has_p1:
                vals2 = vals2_p1
            else:
                vals2 = vals2_p2
            assert vals2 is not None
            max2 = mx.max(vals2, axis=-1)[0]
            mx.eval(max2)
            arr = np.asarray(max2, dtype=np.float32)
            return arr[0::2][:n_trials].copy()

        def board2d_player_values(net, env_mask):
            """Score one player's 1-ply candidates with a Board2D model."""
            ids = np.flatnonzero(env_mask & active_env)
            full = np.full((2, n_envs, SLOTS), NEG_INF, dtype=np.float32)
            if ids.size == 0:
                return mx.array(full)
            from src.ai.board2d_features import compute_packed_afterstates_80

            # At first-ply scoring time land_np/valid_np (the host copies made
            # after scoring) do not exist yet; materialise the needed landing
            # rows and effective validity directly.
            land_c = np.asarray(land_curr, dtype=np.int32)
            land_s = np.asarray(land_swap, dtype=np.int32)
            valid_host = np.asarray(valid, dtype=bool)
            packed = compute_packed_afterstates_80(
                boards_in[ids],
                p_curr_all[ids],
                p_swap_all[ids],
                land_c[ids],
                land_s[ids],
                valid_host[0, ids],
                valid_host[1, ids],
                moves_np,
                off_np,
                t_first=True,
            )
            states_sub = mx.take(
                states, mx.array(ids, dtype=mx.int32), axis=1
            )
            valid_sub = mx.array(valid_host[:, ids, :])
            q = net.values_mlx(
                states_sub, mx.array(packed), valid_sub
            )
            mx.eval(q)
            q_np = np.asarray(q, dtype=np.float32)
            full[:, ids, :] = q_np
            full = np.where(
                valid_host & np.isfinite(full), full, NEG_INF
            ).astype(np.float32)
            return mx.array(full)

        while True:
            for m in slots:
                if m is not None and not m.finished and not m.can_step(max_steps):
                    _finish_probe_match(
                        m, None, records, trajectory_hook=trajectory_hook
                    )

            for j in range(slots_per_batch):
                if next_item >= len(items):
                    break
                m = slots[j]
                if m is None or m.finished:
                    seed, seat = items[next_item]
                    next_item += 1
                    slots[j] = make_match(seed, seat)

            active_slots = [
                j
                for j, m in enumerate(slots)
                if m is not None and not m.finished and m.can_step(max_steps)
            ]
            if not active_slots:
                if all(m is None or m.finished for m in slots):
                    break
                continue

            for j in active_slots:
                assert slots[j] is not None
                slots[j].step += 1

            boards_in = np.zeros((n_envs, 20, 10), dtype=np.int32)
            p_curr_all = np.zeros(n_envs, dtype=np.int32)
            p_next_all = np.zeros(n_envs, dtype=np.int32)
            p_swap_all = np.zeros(n_envs, dtype=np.int32)
            ctx_curr_all = np.zeros((n_envs, CTX_DIM), dtype=np.float32)
            ctx_swap_all = np.zeros((n_envs, CTX_DIM), dtype=np.float32)
            hold_curr_list: list[int | None] = [None] * n_envs
            hold_swap_codes = np.zeros(n_envs, dtype=np.int32)
            can_hold_all = np.zeros(n_envs, dtype=bool)
            active_env = np.zeros(n_envs, dtype=bool)
            p1_env_mask = np.zeros(n_envs, dtype=bool)
            p2_env_mask = np.zeros(n_envs, dtype=bool)
            pending_all = np.zeros(n_envs, dtype=np.int32)
            b2b_all = np.zeros(n_envs, dtype=bool)
            attacks_all = np.zeros(n_envs, dtype=np.int32)
            ptrs_all = np.zeros(n_envs, dtype=np.int32)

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
                    ptrs_all[env] = ptr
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

            hold_curr_vec = encode_hold_onehot_batch(hold_curr_list)
            hold_swap_vec = encode_hold_onehot_batch(hold_swap_codes.tolist())

            boards_mx = mx.array(boards_in, dtype=mx.int32)
            p_curr_mx = mx.array(p_curr_all, dtype=mx.int32)
            p_swap_mx = mx.array(p_swap_all, dtype=mx.int32)
            f_curr, v_curr, l_curr, m_curr, off_curr, land_curr = (
                engine.step_compact(boards_mx, p_curr_mx)
            )
            f_swap, v_swap, l_swap, m_swap, off_swap, land_swap = (
                engine.step_compact(boards_mx, p_swap_mx)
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
            v_curr_eff = v_curr & active_mx[:, None]
            v_swap_eff = v_swap & active_mx[:, None] & can_hold_mx[:, None]
            valid = mx.stack([v_curr_eff, v_swap_eff], axis=0)

            p1_nsel = int(p1_env_mask.sum())
            p2_nsel = int(p2_env_mask.sum())
            if p1_nsel:
                if board2d_p1 is not None:
                    vals_p1 = board2d_player_values(board2d_p1, p1_env_mask)
                elif cross_p1 is not None:
                    _allow_p1 = mx.logical_and(
                        valid, mx.array(p1_env_mask)[None, :, None]
                    )
                    vals_p1 = mx.where(
                        _allow_p1,
                        cross_p1(states),
                        mx.array(NEG_INF, dtype=mx.float32),
                    )
                else:
                    cap_p1 = ensure_compact_capacity(
                        compact_capacity(
                            p_curr_all,
                            p1_env_mask,
                            swap_piece_ids=p_swap_all,
                            swap_mask=can_hold_all,
                            tracks=2,
                        ),
                        p1_nsel,
                    )
                    vals_p1 = score_tracks(
                        states,
                        valid,
                        weights_p1,
                        p1_env_mask,
                        mode=score_mode,
                        capacity=cap_p1,
                    )
            else:
                vals_p1 = mx.full((2, n_envs, SLOTS), NEG_INF, dtype=mx.float32)
            if p2_nsel:
                if board2d_p2 is not None:
                    vals_p2 = board2d_player_values(board2d_p2, p2_env_mask)
                elif cross_p2 is not None:
                    _allow_p2 = mx.logical_and(
                        valid, mx.array(p2_env_mask)[None, :, None]
                    )
                    vals_p2 = mx.where(
                        _allow_p2,
                        cross_p2(states),
                        mx.array(NEG_INF, dtype=mx.float32),
                    )
                else:
                    cap_p2 = ensure_compact_capacity(
                        compact_capacity(
                            p_curr_all,
                            p2_env_mask,
                            swap_piece_ids=p_swap_all,
                            swap_mask=can_hold_all,
                            tracks=2,
                        ),
                        p2_nsel,
                    )
                    vals_p2 = score_tracks(
                        states,
                        valid,
                        weights_p2,
                        p2_env_mask,
                        mode=score_mode,
                        capacity=cap_p2,
                    )
            else:
                vals_p2 = mx.full((2, n_envs, SLOTS), NEG_INF, dtype=mx.float32)

            p1_mask_mx = mx.array(p1_env_mask)
            vals = mx.where(p1_mask_mx[None, :, None], vals_p1, vals_p2)
            picks, best = best_actions(vals)
            pick_curr, pick_swap = picks[0], picks[1]
            best_curr, best_swap = best[0], best[1]
            use_hold_1 = (best_swap > best_curr) & can_hold_mx
            pick_1 = mx.where(use_hold_1, pick_swap, pick_curr)

            # One host barrier: all first-ply values/validity/picks and the
            # landing rows needed for the host-side lock+clear transition.
            mx.eval(vals, valid, use_hold_1, pick_1, land_curr, land_swap)
            vals_np = np.asarray(vals, dtype=np.float32)
            valid_np = np.asarray(valid, dtype=bool)
            use_hold_np = np.asarray(use_hold_1, dtype=bool)
            pick1_np = np.asarray(pick_1, dtype=np.int32)
            land_np = np.stack(
                [
                    np.asarray(land_curr, dtype=np.int32),
                    np.asarray(land_swap, dtype=np.int32),
                ],
                axis=0,
            )

            chosen_track = use_hold_np.astype(np.int8)
            chosen_action = pick1_np.astype(np.int32)

            # ---- 2-ply search for selected (player, env) decisions ----
            if engine2 is not None:
                search_envs = [
                    int(e)
                    for e in np.flatnonzero(active_env)
                    if (p1_env_mask[e] and search2_p1)
                    or (p2_env_mask[e] and search2_p2)
                ]
                trial_env: list[int] = []
                trial_track: list[int] = []
                trial_action: list[int] = []
                trial_owner: list[int] = []
                trial_entries: list[tuple[int, list[tuple[float, int, int]], int]] = []
                collect_entries: list[dict[str, Any]] | None = (
                    [] if collector is not None else None
                )
                for e in search_envs:
                    owner_is_p1 = bool(p1_env_mask[e])
                    k = int(p1_topk) if owner_is_p1 else int(p2_topk)
                    cands = rank_first_actions(vals_np[:, e, :], valid_np[:, e, :], k)
                    if not cands:
                        # No valid action at all: keep the official 1-ply
                        # fallback (invalid pick -> top-out), no trial rows.
                        continue
                    # Default/top-1 choice (also the k==1 reduction to 1-ply).
                    chosen_track[e] = cands[0][1]
                    chosen_action[e] = cands[0][2]
                    if len(cands) < 2:
                        continue
                    start = len(trial_env)
                    for _val, tr, act in cands:
                        trial_env.append(e)
                        trial_track.append(tr)
                        trial_action.append(act)
                        trial_owner.append(0 if owner_is_p1 else 1)
                    trial_entries.append((e, cands, start))

                q_trials = len(trial_env)
                if trial_entries:
                    if q_trials > trial_capacity:
                        raise RuntimeError(
                            f"trial capacity exceeded: {q_trials} > {trial_capacity}"
                        )
                    t_env_a = np.asarray(trial_env, dtype=np.int64)
                    t_track_a = np.asarray(trial_track, dtype=np.int64)
                    t_action_a = np.asarray(trial_action, dtype=np.int64)
                    t_owner_a = np.asarray(trial_owner, dtype=np.int64)
                    t_piece = np.where(
                        t_track_a == 0,
                        p_curr_all[t_env_a],
                        p_swap_all[t_env_a],
                    ).astype(np.int32)
                    t_landing = land_np[t_track_a, t_env_a, t_action_a]
                    t_boards, t_lines1 = lock_and_clear_boards(
                        boards_in[t_env_a],
                        t_piece,
                        t_action_a,
                        t_landing,
                        moves_np,
                        off_np,
                    )
                    t_is_pc = (t_lines1 > 0) & ~t_boards.reshape(
                        q_trials, -1
                    ).any(axis=1)

                    # Immediate reward for the principled 2-ply return
                    # (s4_hold_v3 base + self-side arena reward).
                    t_pre_metrics = board_metrics_batch(boards_in[t_env_a])
                    t_post_metrics = board_metrics_batch(t_boards)
                    t_pre_states = np.zeros((q_trials, 5), dtype=np.float64)
                    t_prev_states = np.zeros((q_trials, 5), dtype=np.float64)
                    t_pre_states[:, 1:4] = t_pre_metrics[:, :3]
                    t_prev_states[:, 1:5] = t_post_metrics[:, :4]
                    t_r_base = s4_hold_v3_base_batch(
                        np.ones(q_trials, dtype=bool),
                        t_lines1,
                        t_pre_states,
                        t_prev_states,
                        t_is_pc,
                        t_track_a == 1,
                        t_piece == 0,
                    )
                    t_r_arena = np.zeros(q_trials, dtype=np.float64)
                    for qi in range(q_trials):
                        e = int(t_env_a[qi])
                        t_r_arena[qi] = immediate_self_arena_reward(
                            lines_cleared=int(t_lines1[qi]),
                            board_after=t_boards[qi],
                            is_pc=bool(t_is_pc[qi]),
                            pending_garbage=int(pending_all[e]),
                            b2b=bool(b2b_all[e]),
                            attacks_sent=int(attacks_all[e]),
                            opponent_board=boards_in[e ^ 1],
                            attack_multiplier=float(
                                slots[e // 2].arena.attack_multiplier
                            ),
                        )
                    t_r_immediate = t_r_base + t_r_arena

                    t_next_piece = np.zeros(q_trials, dtype=np.int32)
                    t_next_ctx = np.zeros((q_trials, CTX_DIM), dtype=np.float32)
                    t_swap_piece = np.zeros(q_trials, dtype=np.int32)
                    t_swap_ctx = np.zeros((q_trials, CTX_DIM), dtype=np.float32)
                    t_new_hold: list[int | None] = [None] * q_trials
                    t_new_can_hold = np.zeros(q_trials, dtype=bool)
                    t_pending = np.zeros(q_trials, dtype=np.int32)
                    t_b2b = np.zeros(q_trials, dtype=bool)
                    t_attacks = np.zeros(q_trials, dtype=np.int32)

                    for qi in range(q_trials):
                        e = int(t_env_a[qi])
                        m = slots[e // 2]
                        assert m is not None
                        side = e % 2
                        st = advance_next_state(
                            hold=m.holds[side],
                            can_hold=bool(m.can_hold[side]),
                            ptr=int(ptrs_all[e]),
                            use_hold=bool(t_track_a[qi] == 1),
                            p_curr=int(p_curr_all[e]),
                            raw=m.raw,
                            ctx=m.ctx,
                            lines_cleared=int(t_lines1[qi]),
                            board_after=t_boards[qi],
                            pending_garbage=int(pending_all[e]),
                            b2b=bool(b2b_all[e]),
                            attacks_sent=int(attacks_all[e]),
                            attack_multiplier=float(m.arena.attack_multiplier),
                        )
                        t_next_piece[qi] = st.next_piece
                        t_next_ctx[qi] = st.next_ctx
                        t_new_hold[qi] = st.new_hold
                        t_new_can_hold[qi] = st.new_can_hold
                        t_pending[qi] = st.pending_garbage
                        t_b2b[qi] = st.b2b
                        t_attacks[qi] = st.attacks_sent
                        # Second-ply swap/hold track (if requested): mirror
                        # 1-ply's next-state swap rule.  If new_hold is None the
                        # swap places raw[new_ptr+1] and consumes a second piece;
                        # otherwise it places the held piece and keeps one ptr
                        # advance.  The swap hold one-hot is the current piece.
                        if st.new_can_hold:
                            next_ptr2 = int(st.new_ptr) + 1
                            if next_ptr2 < len(m.raw):
                                p_next2 = int(m.raw[next_ptr2])
                            else:
                                p_next2 = 0
                            t_swap_piece[qi] = (
                                p_next2 if st.new_hold is None else int(st.new_hold)
                            )
                            if st.new_hold is None:
                                if next_ptr2 < len(m.ctx):
                                    t_swap_ctx[qi] = m.ctx[next_ptr2]
                            else:
                                t_swap_ctx[qi] = st.next_ctx

                    opp_e = t_env_a ^ 1
                    opp_boards_q = boards_in[opp_e]
                    opp_pending_q = pending_all[opp_e]
                    opp_b2b_q = b2b_all[opp_e]
                    opp_attacks_q = attacks_all[opp_e]
                    max2_q = eval_second_ply_pass(
                        t_boards,
                        t_next_piece,
                        t_next_ctx,
                        t_new_hold,
                        t_pending,
                        t_b2b,
                        t_attacks,
                        t_owner_a,
                        np.ones(q_trials, dtype=bool),
                        opp_boards_q,
                        opp_pending_q,
                        opp_b2b_q,
                        opp_attacks_q,
                        q_trials,
                    )
                    if second_hold and bool(t_new_can_hold.any()):
                        swap_q = eval_second_ply_pass(
                            t_boards,
                            t_swap_piece,
                            t_swap_ctx,
                            t_next_piece.tolist(),
                            t_pending,
                            t_b2b,
                            t_attacks,
                            t_owner_a,
                            t_new_can_hold,
                            opp_boards_q,
                            opp_pending_q,
                            opp_b2b_q,
                            opp_attacks_q,
                            q_trials,
                        )
                        max2_q = np.maximum(max2_q, swap_q)
                    max2_np = max2_q

                    for e, cands, start in trial_entries:
                        env_next = np.asarray(
                            [max2_np[start + k] for k in range(len(cands))],
                            dtype=np.float32,
                        )
                        cand_lines = [
                            int(t_lines1[start + k]) for k in range(len(cands))
                        ]
                        if rerank_mode == "r_plus_v2":
                            rank_scores = reward_plus_v2_scores(
                                t_r_immediate[start:start + len(cands)],
                                env_next,
                                rerank_gamma,
                            )
                        else:
                            rank_scores = rerank_scores(
                                rerank_mode, cands, env_next, cand_lines
                            )
                        chosen = select_lookahead_candidate(cands, rank_scores)
                        assert chosen is not None
                        best_k = int(np.argmax(np.asarray(rank_scores, dtype=np.float32)))
                        chosen_track[e] = chosen[1]
                        chosen_action[e] = chosen[2]
                        if collect_entries is not None:
                            collect_entries.append(
                                {
                                    "env": int(e),
                                    "cands": cands,
                                    "rank_scores": rank_scores,
                                    "env_next": env_next,
                                    "cand_lines": cand_lines,
                                    "best_k": int(best_k),
                                    "chosen": chosen,
                                    "valid": valid_np[:, e, :],
                                }
                            )
                        if debug_enabled:
                            debug["search_decisions"] += 1
                            debug["search_top1_hold"] += int(cands[0][1] == 1)
                            debug["search_chosen_hold"] += int(chosen[1] == 1)
                            debug["search_switches"] += int(best_k != 0)
                            debug["search_dead_next"] += int(
                                float(env_next[best_k]) <= float(NEG_INF) / 2
                            )
                            rk = str(best_k)
                            debug["chosen_rank"][rk] = debug["chosen_rank"].get(rk, 0) + 1
                            lc = int(t_lines1[start + best_k])
                            lt = int(t_lines1[start])
                            debug["chosen_lines"][str(lc)] = debug["chosen_lines"].get(str(lc), 0) + 1
                            debug["top1_lines"][str(lt)] = debug["top1_lines"].get(str(lt), 0) + 1

                    if collect_entries and collector is not None:
                        if not getattr(collector, "done", False):
                            collector(states, valid_np, collect_entries)

            # ---- 3-ply beam teacher (cross78d) ----
            if beam3_p1 is not None or beam3_p2 is not None:
                states_np = None
                groups: list[tuple[Any, list[int]]] = []
                if beam3_p1 is not None:
                    groups.append(
                        (
                            beam3_p1,
                            [int(e) for e in np.flatnonzero(active_env) if p1_env_mask[e]],
                        )
                    )
                if beam3_p2 is not None:
                    groups.append(
                        (
                            beam3_p2,
                            [int(e) for e in np.flatnonzero(active_env) if p2_env_mask[e]],
                        )
                    )
                for labeler, env_ids in groups:
                    if not env_ids:
                        continue
                    if states_np is None:
                        states_np = np.asarray(states, dtype=np.float32)
                    idx = np.asarray(env_ids, dtype=np.int64)
                    n3 = len(env_ids)
                    pieces = np.zeros((n3, 4), dtype=np.int32)
                    ctx_levels = np.zeros((n3, 4, CTX_DIM), dtype=np.float32)
                    for j, e in enumerate(env_ids):
                        m = slots[e // 2]
                        assert m is not None
                        ptr = int(ptrs_all[e])
                        raw = m.raw
                        ctxm = m.ctx
                        for d in range(4):
                            pos = ptr + d
                            if pos < len(raw):
                                pieces[j, d] = int(raw[pos])
                            if pos < len(ctxm):
                                ctx_levels[j, d] = ctxm[pos]
                    hold_arr = np.asarray(
                        [
                            -1 if hold_curr_list[e] is None else int(hold_curr_list[e])
                            for e in env_ids
                        ],
                        dtype=np.int32,
                    )
                    snapshot = {
                        "boards": boards_in[idx],
                        "hold": hold_arr,
                        "can_hold": can_hold_all[idx],
                        "pending": pending_all[idx],
                        "b2b": b2b_all[idx],
                        "attacks_sent": attacks_all[idx],
                        "opp_boards": boards_in[idx ^ 1],
                        "opp_pending": pending_all[idx ^ 1],
                        "opp_b2b": b2b_all[idx ^ 1],
                        "opp_attacks": attacks_all[idx ^ 1],
                        "pieces": pieces,
                        "ctx_levels": ctx_levels,
                    }
                    root_states = states_np[:, idx, :, :].transpose(1, 0, 2, 3).reshape(
                        n3, 80, states_np.shape[-1]
                    )
                    root_valid = valid_np[:, idx, :].transpose(1, 0, 2).reshape(
                        n3, 80
                    )
                    root_landing = land_np[:, idx, :].transpose(1, 0, 2).reshape(
                        n3, 80
                    )
                    root_values = vals_np[:, idx, :].transpose(1, 0, 2).reshape(
                        n3, 80
                    )
                    lab = labeler.label_states(
                        snapshot, root_states, root_valid, root_landing, root_values
                    )
                    actor = lab["actor_choice"]
                    for j, e in enumerate(env_ids):
                        ci = int(actor[j])
                        if ci < 0:
                            fb = rank_first_actions(
                                vals_np[:, e, :], valid_np[:, e, :], 1
                            )
                            if fb:
                                ci = int(fb[0][1]) * SLOTS + int(fb[0][2])
                        if ci >= 0:
                            chosen_track[e] = ci // SLOTS
                            chosen_action[e] = ci % SLOTS
                    if trajectory_hook is not None:
                        for j, e in enumerate(env_ids):
                            if getattr(trajectory_hook, "done", False):
                                break
                            m = slots[e // 2]
                            assert m is not None

                            def _slice_label(val, jj=j):
                                x = val[jj]
                                if getattr(x, "ndim", 0) > 0:
                                    return x.copy()
                                return x.item() if hasattr(x, "item") else x

                            labels_state = {
                                k: _slice_label(v) for k, v in lab.items()
                            }
                            tr = int(chosen_track[e])
                            ac = int(chosen_action[e])
                            executed = tr * SLOTS + ac if tr in (0, 1) else -1
                            record = {
                                "game_key": (int(m.seed), int(m.seat)),
                                "seat": int(m.seat),
                                "env_side": int(e % 2),
                                "step": int(m.step),
                                "root_states": np.array(
                                    root_states[j], dtype=np.float32, copy=True
                                ),
                                "valid": np.array(
                                    root_valid[j], dtype=bool, copy=True
                                ),
                                "boards_before": np.array(
                                    boards_in[e], dtype=np.int32, copy=True
                                ),
                                "root_landing": np.array(
                                    root_landing[j], dtype=np.int32, copy=True
                                ),
                                "track_pieces": np.array(
                                    [
                                        int(p_curr_all[e]),
                                        int(p_swap_all[e]),
                                    ],
                                    dtype=np.int32,
                                ),
                                "executed_action_idx": int(executed),
                                "labels": labels_state,
                            }
                            fn = getattr(trajectory_hook, "on_decision", None)
                            if fn is not None:
                                fn(record)

                    if collector is not None and not getattr(collector, "done", False):
                        entries: list[dict[str, Any]] = []
                        for j, e in enumerate(env_ids):
                            k_idx = lab["topk_idx"][j]
                            k_sc = lab["topk_scores"][j]
                            cands = []
                            rank_scores = []
                            for a, sc in zip(k_idx, k_sc):
                                if int(a) < 0:
                                    continue
                                cands.append((float(sc), int(a) // SLOTS, int(a) % SLOTS))
                                rank_scores.append(float(sc))
                            if not cands:
                                continue
                            entries.append(
                                {
                                    "env": int(e),
                                    "cands": cands,
                                    "rank_scores": rank_scores,
                                    "env_next": np.zeros(len(cands), dtype=np.float32),
                                    "cand_lines": np.zeros(len(cands), dtype=np.int32),
                                    "best_k": 0,
                                    "chosen": cands[0],
                                    "valid": valid_np[:, e, :],
                                }
                            )
                        if entries:
                            collector(states, valid_np, entries)

            # ---- label-only 3-ply pass (1-ply actor, locked-teacher labels) ----
            if (
                label_beam3 is not None
                and trajectory_hook is not None
                and not getattr(trajectory_hook, "done", False)
            ):
                lbl_envs = [int(e) for e in np.flatnonzero(active_env)]
                if lbl_envs:
                    lbl_states_np = np.asarray(states, dtype=np.float32)
                    idx = np.asarray(lbl_envs, dtype=np.int64)
                    n3 = len(lbl_envs)
                    pieces = np.zeros((n3, 4), dtype=np.int32)
                    ctx_levels = np.zeros((n3, 4, CTX_DIM), dtype=np.float32)
                    for j, e in enumerate(lbl_envs):
                        m = slots[e // 2]
                        assert m is not None
                        ptr = int(ptrs_all[e])
                        raw = m.raw
                        ctxm = m.ctx
                        for d in range(4):
                            pos = ptr + d
                            if pos < len(raw):
                                pieces[j, d] = int(raw[pos])
                            if pos < len(ctxm):
                                ctx_levels[j, d] = ctxm[pos]
                    hold_arr = np.asarray(
                        [
                            -1 if hold_curr_list[e] is None else int(hold_curr_list[e])
                            for e in lbl_envs
                        ],
                        dtype=np.int32,
                    )
                    snapshot = {
                        "boards": boards_in[idx],
                        "hold": hold_arr,
                        "can_hold": can_hold_all[idx],
                        "pending": pending_all[idx],
                        "b2b": b2b_all[idx],
                        "attacks_sent": attacks_all[idx],
                        "opp_boards": boards_in[idx ^ 1],
                        "opp_pending": pending_all[idx ^ 1],
                        "opp_b2b": b2b_all[idx ^ 1],
                        "opp_attacks": attacks_all[idx ^ 1],
                        "pieces": pieces,
                        "ctx_levels": ctx_levels,
                    }
                    root_states = lbl_states_np[:, idx, :, :].transpose(
                        1, 0, 2, 3
                    ).reshape(n3, 80, lbl_states_np.shape[-1])
                    root_valid = valid_np[:, idx, :].transpose(1, 0, 2).reshape(
                        n3, 80
                    )
                    root_landing = land_np[:, idx, :].transpose(1, 0, 2).reshape(
                        n3, 80
                    )
                    root_values = vals_np[:, idx, :].transpose(1, 0, 2).reshape(
                        n3, 80
                    )
                    lab = label_beam3.label_states(
                        snapshot, root_states, root_valid, root_landing, root_values
                    )
                    for j, e in enumerate(lbl_envs):
                        if getattr(trajectory_hook, "done", False):
                            break
                        m = slots[e // 2]
                        assert m is not None

                        def _slice_label(val, jj=j):
                            x = val[jj]
                            if getattr(x, "ndim", 0) > 0:
                                return x.copy()
                            return x.item() if hasattr(x, "item") else x

                        labels_state = {
                            k: _slice_label(v) for k, v in lab.items()
                        }
                        tr = int(chosen_track[e])
                        ac = int(chosen_action[e])
                        executed = tr * SLOTS + ac if tr in (0, 1) else -1
                        record = {
                            "game_key": (int(m.seed), int(m.seat)),
                            "seat": int(m.seat),
                            "env_side": int(e % 2),
                            "step": int(m.step),
                            "root_states": np.array(
                                root_states[j], dtype=np.float32, copy=True
                            ),
                            "valid": np.array(
                                root_valid[j], dtype=bool, copy=True
                            ),
                            "boards_before": np.array(
                                boards_in[e], dtype=np.int32, copy=True
                            ),
                            "root_landing": np.array(
                                root_landing[j], dtype=np.int32, copy=True
                            ),
                            "track_pieces": np.array(
                                [
                                    int(p_curr_all[e]),
                                    int(p_swap_all[e]),
                                ],
                                dtype=np.int32,
                            ),
                            "executed_action_idx": int(executed),
                            "labels": labels_state,
                        }
                        fn = getattr(trajectory_hook, "on_decision", None)
                        if fn is not None:
                            fn(record)

            # ---- Apply the chosen first actions (host lock+clear) ----
            active_env_list = np.flatnonzero(active_env)
            if debug_enabled:
                for e in active_env_list:
                    debug["all_decisions"] += 1
                    debug["all_hold"] += int(chosen_track[e] == 1)
                    debug["one_ply_hold"] += int(bool(use_hold_np[e]))
            chosen_track_a = chosen_track[active_env_list]
            chosen_action_a = chosen_action[active_env_list]
            chosen_valid = valid_np[
                chosen_track_a, active_env_list, chosen_action_a
            ]
            chosen_piece = np.where(
                chosen_track_a == 0,
                p_curr_all[active_env_list],
                p_swap_all[active_env_list],
            ).astype(np.int32)
            chosen_land = land_np[
                chosen_track_a, active_env_list, chosen_action_a
            ]
            next_boards_active = boards_in[active_env_list].copy()
            lines_active = np.zeros(len(active_env_list), dtype=np.int32)
            valid_pos = np.flatnonzero(chosen_valid)
            if valid_pos.size:
                nb, nl = lock_and_clear_boards(
                    boards_in[active_env_list[valid_pos]],
                    chosen_piece[valid_pos],
                    chosen_action_a[valid_pos],
                    chosen_land[valid_pos],
                    moves_np,
                    off_np,
                )
                next_boards_active[valid_pos] = nb
                lines_active[valid_pos] = nl
            top_out_active = ~chosen_valid

            pos = 0
            for j in active_slots:
                m = slots[j]
                assert m is not None
                base = 2 * j
                pbase = pos
                pos += 2
                for side in (0, 1):
                    env = base + side
                    new_hold, new_can_hold, advance = hold_transition(
                        m.holds[side],
                        m.can_hold[side],
                        bool(chosen_track[env] == 1),
                        int(p_curr_all[env]),
                    )
                    m.holds[side] = new_hold
                    m.can_hold[side] = new_can_hold
                    m.ptrs[side] += 1 + int(advance)

                bs = next_boards_active[pbase:pbase + 2].astype(
                    np.int32, copy=True
                )
                lines = lines_active[pbase:pbase + 2].astype(np.int32, copy=True)
                pcs = np.array(
                    [
                        lines[0] > 0 and np.all(bs[0] == 0),
                        lines[1] > 0 and np.all(bs[1] == 0),
                    ],
                    dtype=bool,
                )
                tops = top_out_active[pbase:pbase + 2].copy()
                updated, _, _, dones, _ = m.arena.process_step(
                    bs, lines, pcs, tops
                )
                m.boards = updated.astype(np.int32, copy=True)

                if dones[0]:
                    if m.arena.wins[0] > 0:
                        raw_winner: int | None = 0
                    elif m.arena.wins[1] > 0:
                        raw_winner = 1
                    else:
                        raw_winner = None
                    _finish_probe_match(
                        m, raw_winner, records, trajectory_hook=trajectory_hook
                    )

            if len(records) >= next_progress:
                print_progress(len(records))

        if records and last_progress_done < len(records):
            print_progress(len(records))

        if debug_enabled:
            print(f"[PROBE_2PLY_DEBUG] {json.dumps(debug, sort_keys=True)}", flush=True)

    loop_end = time.perf_counter()
    elapsed_s = float(loop_end - loop_start)
    total_wall_s = float(loop_end - total_wall_start)

    records = sort_and_validate_records(records)
    summary = summarize_records(records)
    if summary["n"] != 2 * int(matches):
        raise RuntimeError(
            f"expected {2 * int(matches)} records, got {summary['n']}"
        )

    meta: dict[str, Any] = {
        "p1": str(p1_path),
        "p2": str(p2_path),
        "p1_path": str(p1_path),
        "p2_path": str(p2_path),
        "p1_resolved": str(resolve_model_path(p1_path)),
        "p2_resolved": str(resolve_model_path(p2_path)),
        "label1": label1,
        "label2": label2,
        "d1": d1,
        "d2": d2,
        "p1_cross": str(p1_cross) if p1_cross else None,
        "p2_cross": str(p2_cross) if p2_cross else None,
        "p1_model_impl": (
            "board2d" if board2d_p1 is not None
            else ("cross" if cross_p1 is not None else "s10_mlp")
        ),
        "p2_model_impl": (
            "board2d" if board2d_p2 is not None
            else ("cross" if cross_p2 is not None else "s10_mlp")
        ),
        "p1_board2d": str(p1_board2d) if p1_board2d else None,
        "p2_board2d": str(p2_board2d) if p2_board2d else None,
        "p1_hybrid_board2d": (
            str(p1_hybrid_board2d) if p1_hybrid_board2d else None
        ),
        "p2_hybrid_board2d": (
            str(p2_hybrid_board2d) if p2_hybrid_board2d else None
        ),
        "hybrid_compile_leaf": bool(hybrid_compile_leaf),
        "matches": int(matches),
        "seeds": int(matches),
        "total_matches": 2 * int(matches),
        "base_seed": int(base_seed),
        "seed_step": TOURNAMENT_SEED_STEP,
        "max_steps": int(max_steps),
        "batch_matches": int(batch_matches),
        "mode": "custom_2ply_probe",
        "arena_seed": TOURNAMENT_ARENA_SEED,
        "p1_ply": int(p1_ply),
        "p1_topk": int(p1_topk) if p1_ply >= 2 else None,
        "p2_ply": int(p2_ply),
        "p2_topk": int(p2_topk) if p2_ply >= 2 else None,
        "second_ply_hold": bool(second_hold),
        "k2": int(k2),
        "rerank_mode": str(rerank_mode),
        "rerank_gamma": float(rerank_gamma),
        "lookahead": (
            "top-K first actions by 1-ply S10 value over current+hold tracks; "
            "real lock+clear transition; next piece 40 placements scored with "
            "S10 on paired next-state features; deterministic self-side arena "
            "update only (no opponent move/incoming/garbage push/RNG)"
        ),
        "timing": (
            "elapsed_s=match loop only; total_wall_s=from entry incl. model "
            "load and per-match preprocessing, excluding summary print/JSON write"
        ),
    }
    timing = {"elapsed_s": elapsed_s, "total_wall_s": total_wall_s}
    result: dict[str, Any] = {
        "schema": TOURNAMENT_SCHEMA,
        **summary,
        "records": records,
        "elapsed_s": elapsed_s,
        "total_wall_s": total_wall_s,
        "meta": meta,
    }

    print_tournament_summary(summary, label1, label2)

    if out_path is not None:
        payload = _build_json_payload(
            meta, records, {**summary, **timing}
        )
        try:
            with open(out_path, "x", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
        except FileExistsError as exc:
            raise FileExistsError(
                f"refusing to overwrite existing JSON output: {out_path}"
            ) from exc

    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        p1, p2 = resolve_policies(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    impl = args.impl
    if impl == "auto":
        if (
            args.p1_cross
            or args.p2_cross
            or args.p1_board2d
            or args.p2_board2d
            or args.p1_hybrid_board2d
            or args.p2_hybrid_board2d
            or getattr(args, "p1_s14_board2d", None)
            or getattr(args, "p2_s14_board2d", None)
        ):
            impl = "custom"
        else:
            impl = "official" if (p1.ply == 1 and p2.ply == 1) else "custom"

    # Effective search actually runs only when ply>=2 and topk>=2.
    p1_search = bool(p1.ply >= 2 and p1.topk >= 2)
    p2_search = bool(p2.ply >= 2 and p2.topk >= 2)

    print(
        f"\nPROBE_2PLY_LOOKAHEAD: p1={p1.label} "
        f"[ply={p1.ply}, topk={p1.topk if p1.ply >= 2 else 'n/a'}]  vs  "
        f"p2={p2.label} [ply={p2.ply}, topk={p2.topk if p2.ply >= 2 else 'n/a'}]"
    )
    print(
        f"  impl={impl}; p1_search={p1_search}, p2_search={p2_search}; "
        f"p1={args.p1}  p2={args.p2}"
    )
    print(
        "  candidate for the probe is p2; 2-ply first ply includes current+hold "
        "tracks, second ply evaluates the next piece's 40 current placements."
    )
    print(
        f"  rerank={args.rerank} gamma={args.gamma} "
        f"second_ply_hold={bool(args.second_ply_hold)} k2={args.k2}"
    )
    if args.p1_cross or args.p2_cross:
        print(
            f"  cross models: p1={args.p1_cross or '-'} "
            f"p2={args.p2_cross or '-'} (1-ply actor / 2-ply teacher)"
        )
    if args.p1_board2d or args.p2_board2d:
        print(
            f"  board2d models: p1={args.p1_board2d or '-'} "
            f"p2={args.p2_board2d or '-'} (1-ply actor)"
        )
    if args.p1_hybrid_board2d or args.p2_hybrid_board2d:
        print(
            f"  hybrid board2d leaves: p1={args.p1_hybrid_board2d or '-'} "
            f"p2={args.p2_hybrid_board2d or '-'} "
            f"(S12 prune 3-ply; compile={bool(args.hybrid_compile_leaf)})"
        )
    if getattr(args, "p1_s14_board2d", None) or getattr(args, "p2_s14_board2d", None):
        print(
            f"  S14 full-stack beams: p1={getattr(args, 'p1_s14_board2d', None) or '-'} "
            f"(depth={getattr(args, 'p1_s14_depth', 3)}), "
            f"p2={getattr(args, 'p2_s14_board2d', None) or '-'} "
            f"(depth={getattr(args, 'p2_s14_depth', 3)}); compile={bool(getattr(args, 's14_compile', False))}"
        )

    if impl == "official":
        if p1_search or p2_search:
            print(
                "error: --impl official cannot run a 2-ply player",
                file=sys.stderr,
            )
            return 2
        result = run_tournament_fast(
            args.p1,
            args.p2,
            args.matches,
            max_steps=args.max_steps,
            base_seed=args.seed,
            label1=p1.label,
            label2=p2.label,
            batch_matches=args.batch_size,
            json_path=args.json_path,
            mode="fast",
        )
    else:
        result = _run_custom_tournament(
            args.p1,
            args.p2,
            args.matches,
            args.max_steps,
            args.seed,
            p1.label,
            p2.label,
            args.batch_size,
            p1.ply,
            p1.topk,
            p2.ply,
            p2.topk,
            json_path=args.json_path,
            second_hold=bool(args.second_ply_hold),
            rerank_mode=str(args.rerank),
            rerank_gamma=float(args.gamma),
            p1_cross=args.p1_cross,
            p2_cross=args.p2_cross,
            k2=int(args.k2),
            p1_board2d=args.p1_board2d,
            p2_board2d=args.p2_board2d,
            p1_hybrid_board2d=args.p1_hybrid_board2d,
            p2_hybrid_board2d=args.p2_hybrid_board2d,
            hybrid_compile_leaf=bool(args.hybrid_compile_leaf),
            p1_s14_board2d=getattr(args, "p1_s14_board2d", None),
            p2_s14_board2d=getattr(args, "p2_s14_board2d", None),
            p1_s14_depth=int(getattr(args, "p1_s14_depth", 3)),
            p2_s14_depth=int(getattr(args, "p2_s14_depth", 3)),
            s14_compile=bool(getattr(args, "s14_compile", False)),
            p1_s14_reference=bool(getattr(args, "p1_s14_reference", False)),
            p2_s14_reference=bool(getattr(args, "p2_s14_reference", False)),
        )

    print_probe_summary(
        result,
        p1,
        p2,
        elapsed_s=float(result.get("elapsed_s", float("nan"))),
        total_wall_s=float(result.get("total_wall_s", float("nan"))),
        impl=impl,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
