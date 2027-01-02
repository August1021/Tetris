"""S13 Step 1: batched 3-ply beam teacher on S12 CrossActionValueNet.

Tree (per decision state):

    root: 80 candidates (current 40 + hold/swap 40), S12 Q -> top K1
    layer 2 (next_1): execute a1 (real lock+clear, hold/ptr transition);
        enumerate next_1's 40 current-track placements, score with S12 ->
        top K2 per root (no second-ply hold)
    layer 3 (next_2): execute a2; enumerate next_2's 40 current-track
        placements, score with S12

Root score (reward-aware, no value-only ranking)::

    score(a1) = max_{a2 in topK2(a1)} [
        r1 + gamma * r2 + gamma^2 * max_{a3 valid} Q_S12(s2, a3)
    ]

``r1``/``r2`` are the exact immediate self-side arena rewards (s4_hold_v3
base + BattleArena self-side terms, as in the S12 2-ply probe); ``Q_S12`` is
the S12 candidate value.  With gamma=1 and Q ~= r3 + gamma V(s3) this is
r1+r2+r3+gamma*max V(s3).  Dead/terminal continuations are ``-1e30``; dead
roots are excluded from labels; no NaN is emitted.

The reusable batch API is :class:`Beam3Labeler`:

    lab = Beam3Labeler(model_path=S12, k1=6, k2=3, gamma=1.0, max_states=64)
    out = lab.label_states(snapshot, root_states, root_valid,
                           root_landing=None, root_values=None)

``snapshot`` keys (host NumPy, batched over N states):
    boards (N,20,10) int32; hold (N,) int (-1 empty); can_hold (N,) bool;
    pending (N,) int; b2b (N,) bool; attacks_sent (N,) int;
    opp_boards (N,20,10); opp_pending; opp_b2b; opp_attacks;
    pieces (N,4) = raw[ptr..ptr+3] OR raw (N,L)+ptr (N,);
    ctx_levels (N,4,24) OR ctx (N,Lc,24)+ptr.
``root_states`` (N,80,78) rows 0:40 current / 40:80 hold, ``root_valid``
(N,80); optional ``root_landing`` (N,80) and ``root_values`` (N,80).

Returns dict:
    topk_idx (N,label_k) int16, topk_scores (N,label_k) float32,
    teacher_choice (N,) int16, teacher_value (N,) float32,
    actor_choice (N,) int16, finite_mask (N,) bool, root_scores (N,80).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tetris_mlx.battle_engine import attack_power_batch  # noqa: E402
from tools import probe_2ply_lookahead as probe  # noqa: E402

DEFAULT_S12 = "checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz"
NEG_INF = -1e30
STATE_DIM = 78
ACTION_DIM = 80
SLOTS = 40


# ---------------------------------------------------------------------------
# Pure NumPy helpers (CPU-only, unit-testable without MLX)
# ---------------------------------------------------------------------------


def drop_landings_numpy(
    boards: np.ndarray,
    pieces: np.ndarray,
    actions: np.ndarray,
    moves_np: np.ndarray,
    off_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised drop/landing for ``(Q,20,10)`` boards and actions.

    Mirrors MLXBatchEngine's drop kernels: first collision row minus one,
    invalid if the piece collides at spawn (y=0).  Returns ``(landing, valid)``.
    """
    b = np.asarray(boards, dtype=np.int32)
    piece = np.asarray(pieces, dtype=np.int64).reshape(-1)
    action = np.asarray(actions, dtype=np.int64).reshape(-1)
    q = b.shape[0]
    if q == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=bool)
    offs = off_np[piece, action]  # (Q,4,2)
    xs = moves_np[piece, action, 1]
    rot = moves_np[piece, action, 0]
    landing = np.full(q, 20, dtype=np.int32)
    valid = np.ones(q, dtype=bool)
    qidx = np.arange(q, dtype=np.int64)[:, None]
    for y in range(21):
        rows = y + offs[:, :, 0]
        cols = xs[:, None] + offs[:, :, 1]
        inb = (rows >= 0) & (rows < 20) & (cols >= 0) & (cols < 10)
        rr = np.clip(rows, 0, 19)
        cc = np.clip(cols, 0, 9)
        occ = b[qidx, rr, cc] > 0
        hit = (~inb).any(axis=1) | (occ & inb).any(axis=1)
        if y == 0:
            valid &= ~hit
        first = hit & (landing == 20)
        if bool(first.any()):
            landing[first] = y - 1
    valid &= rot >= 0
    return landing, valid


def select_topk_per_row(
    values: np.ndarray,
    valid: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-``k`` valid actions per row by descending value (ties lower index)."""
    v = np.asarray(values, dtype=np.float64)
    vm = np.asarray(valid, dtype=bool)
    if v.shape != vm.shape or v.ndim != 2:
        raise ValueError(f"values/valid shape mismatch: {v.shape}/{vm.shape}")
    k = int(k)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    masked = np.where(vm & np.isfinite(v), v, -np.inf)
    order = np.argsort(-masked, axis=1, kind="stable")[:, :k]
    sel_valid = np.take_along_axis(vm, order, axis=1)
    return order.astype(np.int32), sel_valid


def branch_scores_from_v3(
    r1: np.ndarray,
    r2: np.ndarray,
    v3: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Reward-aware 3-ply branch score with dead-branch truncation."""
    r1 = np.asarray(r1, dtype=np.float64)
    r2 = np.asarray(r2, dtype=np.float64)
    v3 = np.asarray(v3, dtype=np.float64)
    g = float(gamma)
    finite = np.isfinite(r1) & np.isfinite(r2) & np.isfinite(v3) & (v3 > NEG_INF / 2)
    out = np.full(r1.shape, NEG_INF, dtype=np.float64)
    out[finite] = r1[finite] + g * r2[finite] + (g * g) * v3[finite]
    return out.astype(np.float32)


def assemble_root_labels(
    root_choices: Sequence[int],
    root_scores: Sequence[float],
    label_k: int = 6,
) -> tuple[np.ndarray, np.ndarray, int, float, int]:
    """Order finite root candidates by 3-ply score and build padded labels.

    Returns ``(topk_idx, topk_scores, teacher_choice, teacher_value,
    actor_choice)``.  Dead roots (score <= -1e30/2 or non-finite) are excluded
    from labels; ``actor_choice`` falls back to the first root candidate when
    every root is dead.  Ties keep the input (first-ply root) order.
    """
    k = int(label_k)
    idx = np.full(k, -1, dtype=np.int16)
    scores = np.full(k, NEG_INF, dtype=np.float32)
    if not root_choices:
        return idx, scores, -1, NEG_INF, -1
    ch = np.asarray(root_choices, dtype=np.int64)
    sc = np.asarray(root_scores, dtype=np.float64)
    finite = np.isfinite(sc) & (sc > NEG_INF / 2)
    order = np.argsort(-np.where(finite, sc, -np.inf), kind="stable")
    finite_order = [int(j) for j in order if finite[j]]
    n = min(k, len(finite_order))
    for t in range(n):
        j = finite_order[t]
        idx[t] = int(ch[j])
        scores[t] = float(sc[j])
    if finite_order:
        best = finite_order[0]
        return idx, scores, int(ch[best]), float(sc[best]), int(ch[best])
    # All roots dead: no teacher label, but the game actor still needs a move.
    return idx, scores, -1, NEG_INF, int(ch[0])


def _engine_action_tables_np() -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy copy of the engine move/action-offset tables (no MLX)."""
    from tetris_mlx.engine import _tables

    pieces, moves = _tables()
    offsets = np.zeros((7, 4, 4, 2), dtype=np.int32)
    for p in range(7):
        for r in range(4):
            rc = np.argwhere(pieces[p, r] > 0)
            offsets[p, r, : len(rc)] = rc[:4]
    rotations = np.maximum(moves[:, :, 0], 0)
    action_offsets = np.zeros((7, 40, 4, 2), dtype=np.int32)
    action_offsets[:] = offsets[np.arange(7)[:, None], rotations]
    return np.asarray(moves, dtype=np.int32), action_offsets


def reconstruct_afterstate_boards(
    record: dict[str, Any],
    indices: Sequence[int] | None = None,
    *,
    moves_np: np.ndarray | None = None,
    off_np: np.ndarray | None = None,
    binary: bool = True,
) -> np.ndarray:
    """Reconstruct post-lock/post-clear afterstate boards from a hook record.

    ``record`` must contain ``boards_before`` (20,10) int32, ``root_landing``
    (80,) int32 and ``track_pieces`` (2,) int32, plus the ``valid`` (80,) mask.
    Candidate row ``idx`` uses piece ``track_pieces[idx // 40]`` and action
    ``idx % 40`` at ``root_landing[idx]`` (rows 0:40 current, 40:80 hold/swap).
    Invalid candidate rows are returned as zero boards.  With ``binary=True``
    (default) the result is a 0/1 int32 board (garbage cells count as 1).
    """
    if not isinstance(record, dict):
        raise TypeError("record must be a dict")
    for key in ("boards_before", "root_landing", "track_pieces"):
        if key not in record:
            raise KeyError(f"record is missing {key!r}")
    boards_before = np.asarray(record["boards_before"], dtype=np.int32)
    if boards_before.shape != (20, 10):
        raise ValueError(f"boards_before must be (20,10), got {boards_before.shape}")
    root_landing = np.asarray(record["root_landing"], dtype=np.int32).reshape(-1)
    if root_landing.shape != (ACTION_DIM,):
        raise ValueError(f"root_landing must be (80,), got {root_landing.shape}")
    track_pieces = np.asarray(record["track_pieces"], dtype=np.int32).reshape(-1)
    if track_pieces.shape != (2,):
        raise ValueError(f"track_pieces must be (2,), got {track_pieces.shape}")
    valid = np.asarray(
        record.get("valid", np.ones(ACTION_DIM, dtype=bool)), dtype=bool
    ).reshape(-1)
    if valid.shape != (ACTION_DIM,):
        raise ValueError(f"valid must be (80,), got {valid.shape}")
    if indices is None:
        idx = np.arange(ACTION_DIM, dtype=np.int64)
    else:
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    out = np.zeros((idx.shape[0], 20, 10), dtype=np.int32)
    sel_valid = valid[idx] if idx.size else np.zeros((0,), dtype=bool)
    if not bool(sel_valid.any()):
        return out
    if moves_np is None or off_np is None:
        moves_np, off_np = _engine_action_tables_np()
    use = idx[sel_valid]
    track = use // SLOTS
    action = use % SLOTS
    pieces = track_pieces[track]
    landings = root_landing[use]
    b_rep = np.repeat(boards_before[None, :, :], use.shape[0], axis=0)
    boards, _lines = probe.lock_and_clear_boards(
        b_rep, pieces, action, landings, moves_np, off_np
    )
    if binary:
        boards = (boards > 0).astype(np.int32)
    out[sel_valid] = boards
    return out


def _max_column_height(boards: np.ndarray) -> np.ndarray:
    filled = np.asarray(boards) > 0
    any_block = filled.any(axis=1)
    first = np.where(any_block, np.argmax(filled, axis=1), 20)
    return (20 - first).max(axis=1)


def _metric_states(metrics: np.ndarray) -> np.ndarray:
    """(Q,4) [holes,bump,total_h,max_h] -> reward input (Q,5)."""
    st = np.zeros((metrics.shape[0], 5), dtype=np.float64)
    st[:, 1:5] = metrics
    return st


def _reward_and_next_arena(
    lines: np.ndarray,
    board_after: np.ndarray,
    pending: np.ndarray,
    b2b: np.ndarray,
    attacks_sent: np.ndarray,
    opponent_max_height: np.ndarray,
    *,
    lines_pre: np.ndarray,
    pre_global_idx: np.ndarray,
    post_global_idx: np.ndarray,
    pre_metrics_all: np.ndarray,
    post_metrics: np.ndarray,
    from_hold: np.ndarray,
    piece_is_I: np.ndarray,
    attack_multiplier: float = 2.0,
):
    """Vectorised self-side immediate reward + arena next state.

    Returns ``(reward, pending_next, b2b_next, attacks_next)`` where reward is
    s4_hold_v3 base + BattleArena self-side terms (same as probe's 2-ply).
    """
    lines = np.asarray(lines, dtype=np.int32)
    b2b = np.asarray(b2b, dtype=bool)
    pending = np.asarray(pending, dtype=np.int32)
    attacks_sent = np.asarray(attacks_sent, dtype=np.int32)
    is_pc = (lines > 0) & ~(np.asarray(board_after) > 0).reshape(
        board_after.shape[0], -1
    ).any(axis=1)
    attack = attack_power_batch(
        lines, b2b, is_pc, multiplier=float(attack_multiplier)
    ).astype(np.int64)
    offset = np.where(attack > 0, np.minimum(attack, np.maximum(pending, 0)), 0)
    pending_next = np.where(lines > 0, pending - offset, pending).astype(np.int32)
    attacks_next = (attacks_sent + (attack - offset)).astype(np.int32)
    b2b_next = np.where(
        (lines == 4) | is_pc, True, np.where(lines > 0, False, b2b)
    ).astype(bool)

    reward = np.zeros(lines.shape[0], dtype=np.float64)
    # BattleArena reward terms (self side).
    has_attack = attack > 0
    reward += np.where(has_attack & (pending > 0), offset * 5.0, 0.0)
    reward += np.where(
        has_attack & (pending >= 4) & (offset >= 2), 16.0, 0.0
    )
    rem = attack - offset
    reward += rem.astype(np.float64) * 4.0
    reward += np.where((rem > 0) & (opponent_max_height >= 14), 16.0, 0.0)
    # Dredge scan on the post-clear board (matches the fast process step).
    b = np.asarray(board_after)
    has_clear = lines > 0
    if bool(has_clear.any()):
        full_rows = np.all(b > 0, axis=2)
        had_garbage = np.any(b == 8, axis=2)
        counts = np.sum(full_rows & had_garbage, axis=1)
        bonus = np.zeros(counts.shape, dtype=np.float64)
        bonus = np.where(counts == 1, 3.0, bonus)
        bonus = np.where(counts == 2, 8.0, bonus)
        bonus = np.where(counts == 3, 20.0, bonus)
        bonus = np.where(counts == 4, 32.0, bonus)
        bonus = np.where(counts > 4, counts * 8.0, bonus)
        reward += np.where(has_clear, bonus, 0.0)

    # s4_hold_v3 base reward.
    pre_states = _metric_states(pre_metrics_all[pre_global_idx])
    post_states = _metric_states(post_metrics)
    r_base = probe.s4_hold_v3_base_batch(
        np.ones(lines.shape[0], dtype=bool),
        lines,
        pre_states,
        post_states,
        is_pc,
        np.asarray(from_hold, dtype=bool),
        np.asarray(piece_is_I, dtype=bool),
    )
    return reward + r_base, pending_next, b2b_next, attacks_next


# ---------------------------------------------------------------------------
# Batched 3-ply labeler
# ---------------------------------------------------------------------------


class Beam3Labeler:
    """Batched S12 3-ply beam teacher (K1 root, K2 layer-2 branches)."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_S12,
        *,
        k1: int = 6,
        k2: int = 3,
        gamma: float = 1.0,
        label_k: int = 6,
        max_states: int = 64,
        leaf_board2d_path: str | Path | None = None,
        leaf_board2d: Any = None,
        compile_leaf: bool = False,
        depth: int = 3,
    ) -> None:
        if int(k1) < 1 or int(k2) < 1:
            raise ValueError("k1 and k2 must be >= 1")
        if int(label_k) < int(k1):
            raise ValueError("label_k must be >= k1")
        if int(max_states) < 1:
            raise ValueError("max_states must be >= 1")
        if int(depth) not in (2, 3):
            raise ValueError(f"depth must be 2 or 3, got {depth!r}")
        self.k1 = int(k1)
        self.k2 = int(k2)
        self.gamma = float(gamma)
        self.label_k = int(label_k)
        self.max_states = int(max_states)
        self.depth = int(depth)
        self.model_path = str(model_path)
        self.leaf_board2d = leaf_board2d
        if leaf_board2d_path is not None:
            from src.ai.board2d_model import Board2DCrossActionValueNet

            self.leaf_board2d = Board2DCrossActionValueNet.from_npz(
                probe.resolve_model_path(leaf_board2d_path)
            )
        self.compile_leaf = bool(compile_leaf)
        if self.compile_leaf and self.leaf_board2d is not None:
            fn = getattr(self.leaf_board2d, "set_inference_compiled", None)
            if fn is not None:
                fn(True)

        import mlx.core as mx
        from src.ai.mlx_cross_model import CrossActionValueNet
        from tetris_mlx.engine import MLXBatchEngine

        self.mx = mx
        self.model = CrossActionValueNet.from_npz(
            probe.resolve_model_path(model_path)
        )
        self.moves_np = None
        self.off_np = None
        # Engines for layer 2 and layer 3 self rows + one opponent row per
        # state in the chunk.
        cap2 = max(8, self.max_states * (self.k1 + 1))
        cap3 = max(8, self.max_states * (self.k1 * self.k2 + 1))
        self.engine2 = MLXBatchEngine(cap2, feature_size=30)
        self.engine3 = MLXBatchEngine(cap3, feature_size=30)
        self.moves_np = np.asarray(self.engine2.moves, dtype=np.int32)
        self.off_np = np.asarray(self.engine2._action_offsets, dtype=np.int32)

    # -- snapshot normalization ------------------------------------------------
    def _normalize_snapshot(
        self, snapshot: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], int]:
        boards = np.asarray(snapshot["boards"], dtype=np.int32)
        n = boards.shape[0]
        if boards.shape != (n, 20, 10):
            raise ValueError(f"boards must be (N,20,10), got {boards.shape}")
        hold_raw = snapshot["hold"]
        hold = np.asarray(
            [-1 if h is None else int(h) for h in hold_raw], dtype=np.int32
        )
        if hold.shape != (n,):
            raise ValueError(f"hold must be (N,), got {hold.shape}")
        can_hold = np.asarray(snapshot["can_hold"], dtype=bool).reshape(n)
        pending = np.asarray(snapshot["pending"], dtype=np.int32).reshape(n)
        b2b = np.asarray(snapshot["b2b"], dtype=bool).reshape(n)
        attacks = np.asarray(snapshot["attacks_sent"], dtype=np.int32).reshape(n)
        opp_boards = np.asarray(snapshot["opp_boards"], dtype=np.int32)
        if opp_boards.shape != (n, 20, 10):
            raise ValueError(f"opp_boards must be (N,20,10), got {opp_boards.shape}")
        opp_pending = np.asarray(snapshot["opp_pending"], dtype=np.int32).reshape(n)
        opp_b2b = np.asarray(snapshot["opp_b2b"], dtype=bool).reshape(n)
        opp_attacks = np.asarray(snapshot["opp_attacks"], dtype=np.int32).reshape(n)

        if "pieces" in snapshot and "ctx_levels" in snapshot:
            pieces = np.asarray(snapshot["pieces"], dtype=np.int32)
            ctx_levels = np.asarray(snapshot["ctx_levels"], dtype=np.float32)
        else:
            raw = np.asarray(snapshot["raw"], dtype=np.int32)
            ptr = np.asarray(snapshot["ptr"], dtype=np.int64).reshape(n)
            ctx = np.asarray(snapshot["ctx"], dtype=np.float32)
            if raw.ndim != 2 or raw.shape[0] != n:
                raise ValueError(f"raw must be (N,L), got {raw.shape}")
            lc = ctx.shape[1] if ctx.ndim == 3 else 0
            pieces = np.zeros((n, 4), dtype=np.int32)
            ctx_levels = np.zeros((n, 4, 24), dtype=np.float32)
            for i in range(n):
                for d in range(4):
                    j = int(ptr[i]) + d
                    if j < raw.shape[1]:
                        pieces[i, d] = raw[i, j]
                    if j < lc:
                        ctx_levels[i, d] = ctx[i, j]
        if pieces.shape != (n, 4):
            raise ValueError(f"pieces must be (N,4), got {pieces.shape}")
        if ctx_levels.shape != (n, 4, 24):
            raise ValueError(f"ctx_levels must be (N,4,24), got {ctx_levels.shape}")
        return (
            {
                "boards": boards,
                "hold": hold,
                "can_hold": can_hold,
                "pending": pending,
                "b2b": b2b,
                "attacks_sent": attacks,
                "opp_boards": opp_boards,
                "opp_pending": opp_pending,
                "opp_b2b": opp_b2b,
                "opp_attacks": opp_attacks,
                "pieces": pieces,
                "ctx_levels": ctx_levels,
            },
            n,
        )

    def _root_landings(
        self,
        snap: dict[str, np.ndarray],
        n: int,
        root_landing: np.ndarray | None,
    ) -> np.ndarray:
        if root_landing is not None:
            arr = np.asarray(root_landing, dtype=np.int32)
            if arr.shape != (n, ACTION_DIM):
                raise ValueError(f"root_landing must be (N,80), got {arr.shape}")
            return arr
        # Compute the 80 root landings with the pure-NumPy drop.
        boards = snap["boards"]
        pieces = snap["pieces"]
        hold = snap["hold"]
        p_curr = pieces[:, 0]
        p_swap = np.where(hold >= 0, hold, pieces[:, 1])
        cand_piece = np.empty((n, ACTION_DIM), dtype=np.int32)
        cand_piece[:, :SLOTS] = p_curr[:, None]
        cand_piece[:, SLOTS:] = p_swap[:, None]
        cand_action = np.tile(np.arange(SLOTS, dtype=np.int32), 2)
        b_rep = np.repeat(boards, ACTION_DIM, axis=0)
        p_flat = cand_piece.reshape(-1)
        a_flat = np.tile(cand_action, n)
        landing, _ = drop_landings_numpy(
            b_rep, p_flat, a_flat, self.moves_np, self.off_np
        )
        return landing.reshape(n, ACTION_DIM)

    # -- layer evaluation ------------------------------------------------------
    def _eval_layer(
        self,
        engine: Any,
        boards: np.ndarray,
        pieces: np.ndarray,
        ctxs: np.ndarray,
        holds: np.ndarray,
        pending: np.ndarray,
        b2b: np.ndarray,
        attacks: np.ndarray,
        opp_boards: np.ndarray,
        opp_pending: np.ndarray,
        opp_b2b: np.ndarray,
        opp_attacks: np.ndarray,
        parent_state_idx: np.ndarray,
        n_states: int,
        return_states: bool = False,
    ):
        """Score 40 current-track placements for each parent row with S12.

        Returns ``(q, valid, lines, landing)`` for the self rows only; values
        are already masked with ``-1e30`` for illegal slots.
        """
        mx = self.mx
        m = int(boards.shape[0])
        if m == 0:
            if return_states:
                empty_state = mx.zeros((0, SLOTS, STATE_DIM), dtype=mx.float32)
                return (
                    empty_state,
                    np.zeros((0, SLOTS), dtype=bool),
                    np.zeros((0, SLOTS), dtype=np.int32),
                    np.zeros((0, SLOTS), dtype=np.int32),
                )
            return (
                np.zeros((0, SLOTS), dtype=np.float32),
                np.zeros((0, SLOTS), dtype=bool),
                np.zeros((0, SLOTS), dtype=np.int32),
                np.zeros((0, SLOTS), dtype=np.int32),
            )
        cap = int(engine.batch_size)
        used = m + n_states
        if used > cap:
            raise ValueError(
                f"layer batch {used} exceeds engine capacity {cap}"
            )
        boards_all = np.zeros((cap, 20, 10), dtype=np.int32)
        pieces_all = np.zeros((cap,), dtype=np.int32)
        ctx_all = np.zeros((cap, 24), dtype=np.float32)
        hold_all = np.zeros((cap, 8), dtype=np.float32)
        pending_all = np.zeros((cap,), dtype=np.int32)
        b2b_all = np.zeros((cap,), dtype=bool)
        attacks_all = np.zeros((cap,), dtype=np.int32)
        active = np.zeros((cap,), dtype=bool)
        opp_map = np.zeros((cap,), dtype=np.int32)

        boards_all[:m] = boards
        pieces_all[:m] = pieces
        ctx_all[:m] = ctxs
        hold_all[:m] = probe.encode_hold_onehot_batch(holds.tolist())
        pending_all[:m] = pending
        b2b_all[:m] = b2b
        attacks_all[:m] = attacks
        active[:m] = True
        opp_map[:m] = m + parent_state_idx.astype(np.int32)
        # Unique opponent snapshot rows appended after self rows.
        boards_all[m:m + n_states] = opp_boards
        pending_all[m:m + n_states] = opp_pending
        b2b_all[m:m + n_states] = opp_b2b
        attacks_all[m:m + n_states] = opp_attacks
        # opp rows' own opponent index just needs to be a valid index.
        opp_map[m:m + n_states] = 0

        boards_mx = mx.array(boards_all, dtype=mx.int32)
        pieces_mx = mx.array(pieces_all, dtype=mx.int32)
        f, v, l, _mv, _off, land = engine.step_compact(boards_mx, pieces_mx)
        active_mx = mx.array(active)
        v_eff = v & active_mx[:, None]
        from tetris_mlx.fast_trainer.features import (
            TrackInputs,
            build_eval_states,
        )

        track = TrackInputs(
            state_size=STATE_DIM,
            boards=boards_mx,
            board_feat=f,
            valid=v_eff,
            lines=l,
            landing=land,
            ctx=ctx_all,
            hold_onehot=hold_all,
            pending_garbage=pending_all,
            b2b=b2b_all,
            attacks_sent=attacks_all,
            attack_multiplier=2.0,
            opponent=opp_map,
        )
        state = build_eval_states(track)
        if return_states:
            mx.eval(v, l, land)
            v_np = np.asarray(v, dtype=bool)[:m]
            l_np = np.asarray(l, dtype=np.int32)[:m]
            land_np = np.asarray(land, dtype=np.int32)[:m]
            return state[:m], v_np, l_np, land_np
        q = self.model(state[:m])
        mx.eval(q, v, l, land)
        q_np = np.asarray(q, dtype=np.float32)
        v_np = np.asarray(v, dtype=bool)[:m]
        l_np = np.asarray(l, dtype=np.int32)[:m]
        land_np = np.asarray(land, dtype=np.int32)[:m]
        q_np = np.where(v_np & np.isfinite(q_np), q_np, NEG_INF).astype(np.float32)
        return q_np, v_np, l_np, land_np

    def _leaf_board2d_q(
        self,
        states3: Any,
        boards_before: np.ndarray,
        pieces: np.ndarray,
        landings: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        """Board2D full Q for the 40 layer-3 candidate placements.

        ``states3`` is the MLX (M,40,78) S12 feature tensor for the terminal
        candidates.  Afterstates are packed from the real pre-placement boards
        and the engine landing rows; Board2D is called on a canonical 80-row
        view (rows 0:40 real, 40:80 dummy invalid) so its public API does not
        need any private layout.  Returns (M,40) float32 with invalid slots
        masked to -1e30.
        """
        from src.ai.board2d_features import compute_packed_afterstates_80

        mx = self.mx
        m = int(states3.shape[0])
        # Only the current track's 40 leaf candidates are real; the second
        # track is unused/invalid here.
        packed_t2 = compute_packed_afterstates_80(
            boards_before,
            pieces,
            pieces,
            landings,
            landings,
            valid,
            np.zeros((m, SLOTS), dtype=bool),
            self.moves_np,
            self.off_np,
            t_first=True,
        )  # (2,m,40,25) uint8
        packed40 = np.asarray(packed_t2[0], dtype=np.uint8)  # (m,40,25)
        states80 = mx.concatenate(
            [states3, mx.zeros_like(states3)], axis=1
        )  # (m,80,78)
        packed80 = np.concatenate(
            [packed40, np.zeros((m, SLOTS, 25), dtype=np.uint8)], axis=1
        )
        valid80 = np.concatenate(
            [np.asarray(valid, dtype=bool), np.zeros((m, SLOTS), dtype=bool)],
            axis=1,
        )
        q = self.leaf_board2d.values_mlx(
            states80, mx.array(packed80), mx.array(valid80)
        )
        q40 = q[:, :SLOTS]
        mx.eval(q40)
        q_np = np.asarray(q40, dtype=np.float32)
        v_np = np.asarray(valid, dtype=bool)
        return np.where(v_np & np.isfinite(q_np), q_np, NEG_INF).astype(np.float32)

    # -- public API ------------------------------------------------------------
    def label_states(
        self,
        snapshot: dict[str, Any],
        root_states: Any,
        root_valid: Any,
        root_landing: Any = None,
        root_values: Any = None,
    ) -> dict[str, np.ndarray]:
        """Label arbitrary batched states with the 3-ply beam teacher."""
        snap, n = self._normalize_snapshot(snapshot)
        if n == 0:
            return {
                "topk_idx": np.zeros((0, self.label_k), dtype=np.int16),
                "topk_scores": np.zeros((0, self.label_k), dtype=np.float32),
                "teacher_choice": np.zeros((0,), dtype=np.int16),
                "teacher_value": np.zeros((0,), dtype=np.float32),
                "actor_choice": np.zeros((0,), dtype=np.int16),
                "finite_mask": np.zeros((0,), dtype=bool),
                "root_scores": np.zeros((0, ACTION_DIM), dtype=np.float32),
            }
        root_states_np = np.asarray(root_states, dtype=np.float32)
        root_valid_np = np.asarray(root_valid, dtype=bool)
        if root_states_np.shape != (n, ACTION_DIM, STATE_DIM):
            raise ValueError(
                f"root_states must be (N,80,78), got {root_states_np.shape}"
            )
        if root_valid_np.shape != (n, ACTION_DIM):
            raise ValueError(
                f"root_valid must be (N,80), got {root_valid_np.shape}"
            )
        # Hold-track legality depends on can_hold; enforce defensively.
        root_valid_np = root_valid_np.copy()
        root_valid_np[:, SLOTS:] &= snap["can_hold"][:, None]
        root_landing_np = self._root_landings(snap, n, root_landing)
        if root_values is None:
            q = self.model(self.mx.array(root_states_np))
            self.mx.eval(q)
            root_values_np = np.asarray(q, dtype=np.float32)
        else:
            root_values_np = np.asarray(root_values, dtype=np.float32)
        root_values_np = np.where(
            np.isfinite(root_values_np), root_values_np, NEG_INF
        ).astype(np.float32)
        if root_values_np.shape != (n, ACTION_DIM):
            raise ValueError(
                f"root_values must be (N,80), got {root_values_np.shape}"
            )

        # Outputs.
        topk_idx = np.full((n, self.label_k), -1, dtype=np.int16)
        topk_scores = np.full((n, self.label_k), NEG_INF, dtype=np.float32)
        teacher_choice = np.full((n,), -1, dtype=np.int16)
        teacher_value = np.full((n,), NEG_INF, dtype=np.float32)
        actor_choice = np.full((n,), -1, dtype=np.int16)
        finite_mask = np.zeros((n,), dtype=bool)
        root_scores_full = np.full((n, ACTION_DIM), NEG_INF, dtype=np.float32)

        # Work in chunks so engine capacities stay bounded.
        for chunk_start in range(0, n, self.max_states):
            chunk_end = min(n, chunk_start + self.max_states)
            nc = chunk_end - chunk_start
            sub = {
                k: v[chunk_start:chunk_end] for k, v in snap.items()
            }
            out = self._label_chunk(
                sub,
                nc,
                root_states_np[chunk_start:chunk_end],
                root_valid_np[chunk_start:chunk_end],
                root_landing_np[chunk_start:chunk_end],
                root_values_np[chunk_start:chunk_end],
            )
            s = slice(chunk_start, chunk_end)
            topk_idx[s] = out["topk_idx"]
            topk_scores[s] = out["topk_scores"]
            teacher_choice[s] = out["teacher_choice"]
            teacher_value[s] = out["teacher_value"]
            actor_choice[s] = out["actor_choice"]
            finite_mask[s] = out["finite_mask"]
            root_scores_full[s] = out["root_scores"]

        return {
            "topk_idx": topk_idx,
            "topk_scores": topk_scores,
            "teacher_choice": teacher_choice,
            "teacher_value": teacher_value,
            "actor_choice": actor_choice,
            "finite_mask": finite_mask,
            "root_scores": root_scores_full,
        }

    def _label_chunk(
        self,
        snap: dict[str, np.ndarray],
        n: int,
        root_states: np.ndarray,
        root_valid: np.ndarray,
        root_landing: np.ndarray,
        root_values: np.ndarray,
    ) -> dict[str, np.ndarray]:
        boards = snap["boards"]
        pieces = snap["pieces"]
        ctx_levels = snap["ctx_levels"]
        hold = snap["hold"]
        can_hold = snap["can_hold"]
        pending = snap["pending"]
        b2b = snap["b2b"]
        attacks = snap["attacks_sent"]
        opp_boards = snap["opp_boards"]
        opp_pending = snap["opp_pending"]
        opp_b2b = snap["opp_b2b"]
        opp_attacks = snap["opp_attacks"]

        topk_idx = np.full((n, self.label_k), -1, dtype=np.int16)
        topk_scores = np.full((n, self.label_k), NEG_INF, dtype=np.float32)
        teacher_choice = np.full((n,), -1, dtype=np.int16)
        teacher_value = np.full((n,), NEG_INF, dtype=np.float32)
        actor_choice = np.full((n,), -1, dtype=np.int16)
        finite_mask = np.zeros((n,), dtype=bool)
        root_scores_full = np.full((n, ACTION_DIM), NEG_INF, dtype=np.float32)

        # 1) Root top-K1 by first-ply S12 value.
        state_root_choices: list[list[int]] = []
        parent_state: list[int] = []
        parent_choice: list[int] = []
        parent_track: list[int] = []
        parent_action: list[int] = []
        parent_landing: list[int] = []
        for i in range(n):
            rank = probe.rank_first_actions(
                root_values[i].reshape(2, SLOTS),
                root_valid[i].reshape(2, SLOTS),
                self.k1,
            )
            choices = []
            for _val, tr, act in rank:
                ci = int(tr) * SLOTS + int(act)
                choices.append(ci)
                parent_state.append(i)
                parent_choice.append(ci)
                parent_track.append(int(tr))
                parent_action.append(int(act))
                parent_landing.append(int(root_landing[i, ci]))
            state_root_choices.append(choices)
        m1 = len(parent_state)
        if m1 == 0:
            return {
                "topk_idx": topk_idx,
                "topk_scores": topk_scores,
                "teacher_choice": teacher_choice,
                "teacher_value": teacher_value,
                "actor_choice": actor_choice,
                "finite_mask": finite_mask,
                "root_scores": root_scores_full,
            }

        p_state = np.asarray(parent_state, dtype=np.int64)
        p_choice = np.asarray(parent_choice, dtype=np.int32)
        p_track = np.asarray(parent_track, dtype=np.int64)
        p_action = np.asarray(parent_action, dtype=np.int64)
        p_landing = np.asarray(parent_landing, dtype=np.int64)

        # 2) Execute a1: lock+clear and hold/ptr transition.
        p_curr = pieces[p_state, 0]
        swap_piece = np.where(hold[p_state] >= 0, hold[p_state], pieces[p_state, 1])
        piece1 = np.where(p_track == 0, p_curr, swap_piece).astype(np.int32)
        board1, lines1 = probe.lock_and_clear_boards(
            boards[p_state], piece1, p_action, p_landing,
            self.moves_np, self.off_np,
        )
        use_hold = p_track == 1
        applied = use_hold & can_hold[p_state]
        new_hold1 = np.where(applied, p_curr, hold[p_state]).astype(np.int32)
        advance1 = (applied & (hold[p_state] < 0)).astype(np.int64)
        level1 = 1 + advance1  # index into pieces/ctx_levels
        p_next1 = pieces[p_state, level1]
        ctx1 = ctx_levels[p_state, level1]

        pre_metrics = probe.board_metrics_batch(boards)
        metrics1 = probe.board_metrics_batch(board1)
        opp_h = _max_column_height(opp_boards)
        r1, pending1, b2b1, attacks1 = _reward_and_next_arena(
            lines1,
            board1,
            pending[p_state],
            b2b[p_state],
            attacks[p_state],
            opp_h[p_state],
            lines_pre=None,
            pre_global_idx=p_state,
            post_global_idx=None,
            pre_metrics_all=pre_metrics,
            post_metrics=metrics1,
            from_hold=use_hold,
            piece_is_I=(piece1 == 0),
        )

        # 3) Layer 2: next_1's 40 current placements, scored by S12.
        q2, v2, l2, land2 = self._eval_layer(
            self.engine2,
            board1,
            p_next1,
            ctx1,
            new_hold1,
            pending1,
            b2b1,
            attacks1,
            opp_boards,
            opp_pending,
            opp_b2b,
            opp_attacks,
            p_state,
            n,
        )
        order2, sel2 = select_topk_per_row(q2, v2, self.k2)
        b_parent = np.repeat(np.arange(m1, dtype=np.int64), self.k2)
        b_a2 = order2.reshape(-1).astype(np.int64)
        b_sel = sel2.reshape(-1)
        keep = b_sel
        if bool(keep.any()):
            b_parent = b_parent[keep]
            b_a2 = b_a2[keep]
        else:
            b_parent = np.zeros((0,), dtype=np.int64)
            b_a2 = np.zeros((0,), dtype=np.int64)

        root_scores = np.full((m1,), NEG_INF, dtype=np.float32)
        if self.depth == 2:
            # S15 S14_2ply: stop after layer 2; best layer-2 S14 Q per root.
            q2m = np.where(v2, q2, NEG_INF)
            v2max = q2m.max(axis=1)
            ok2 = np.isfinite(v2max) & (v2max > NEG_INF / 2)
            root_scores = np.where(
                ok2,
                np.asarray(r1, dtype=np.float64)[:m1]
                + self.gamma * v2max.astype(np.float64),
                NEG_INF,
            ).astype(np.float32)
        elif b_parent.size:
            b_state = p_state[b_parent]
            b_piece2 = p_next1[b_parent]
            b_land2 = land2[b_parent, b_a2]
            board1_b = board1[b_parent]
            board2, lines2 = probe.lock_and_clear_boards(
                board1_b, b_piece2, b_a2, b_land2,
                self.moves_np, self.off_np,
            )
            level2 = level1[b_parent] + 1
            p_next2 = pieces[b_state, level2]
            ctx2 = ctx_levels[b_state, level2]
            hold2 = new_hold1[b_parent]
            metrics2 = probe.board_metrics_batch(board2)
            r2, pending2, b2b2, attacks2 = self._reward_r2_correct(
                lines2, board2, pending1[b_parent], b2b1[b_parent],
                attacks1[b_parent], opp_h[b_state], metrics1[b_parent],
                metrics2, b_piece2,
            )
            if self.leaf_board2d is None:
                q3, v3, _l3, _land3 = self._eval_layer(
                    self.engine3,
                    board2,
                    p_next2,
                    ctx2,
                    hold2,
                    pending2,
                    b2b2,
                    attacks2,
                    opp_boards,
                    opp_pending,
                    opp_b2b,
                    opp_attacks,
                    b_state,
                    n,
                )
            else:
                state3_mx, v3, _l3, land3 = self._eval_layer(
                    self.engine3,
                    board2,
                    p_next2,
                    ctx2,
                    hold2,
                    pending2,
                    b2b2,
                    attacks2,
                    opp_boards,
                    opp_pending,
                    opp_b2b,
                    opp_attacks,
                    b_state,
                    n,
                    return_states=True,
                )
                q3 = self._leaf_board2d_q(
                    state3_mx, board2, p_next2, land3, v3
                )
            q3m = np.where(v3, q3, NEG_INF)
            v3max = q3m.max(axis=1)
            b_score = branch_scores_from_v3(
                r1[b_parent], r2, v3max, self.gamma
            )
            np.maximum.at(root_scores, b_parent, b_score)

        # 4) Assemble labels/action per state.
        pos = 0
        for i in range(n):
            k = len(state_root_choices[i])
            if k == 0:
                continue
            scores = root_scores[pos:pos + k]
            choices = state_root_choices[i]
            pos += k
            idx, sc, tchoice, tvalue, achoice = assemble_root_labels(
                choices, scores, self.label_k
            )
            topk_idx[i] = idx
            topk_scores[i] = sc
            teacher_choice[i] = tchoice
            teacher_value[i] = tvalue
            actor_choice[i] = achoice
            finite_mask[i] = bool(tchoice >= 0)
            for j, ci in enumerate(choices):
                root_scores_full[i, ci] = np.float32(scores[j])
        return {
            "topk_idx": topk_idx,
            "topk_scores": topk_scores,
            "teacher_choice": teacher_choice,
            "teacher_value": teacher_value,
            "actor_choice": actor_choice,
            "finite_mask": finite_mask,
            "root_scores": root_scores_full,
        }

    def _reward_r2_correct(
        self,
        lines2,
        board2,
        pending_before,
        b2b_before,
        attacks_before,
        opp_h,
        metrics1_b,
        metrics2,
        piece2,
    ):
        """r2 with per-branch pre-state board metrics."""
        lines = np.asarray(lines2, dtype=np.int32)
        b2b = np.asarray(b2b_before, dtype=bool)
        pending = np.asarray(pending_before, dtype=np.int32)
        attacks_sent = np.asarray(attacks_before, dtype=np.int32)
        is_pc = (lines > 0) & ~(np.asarray(board2) > 0).reshape(
            board2.shape[0], -1
        ).any(axis=1)
        attack = attack_power_batch(
            lines, b2b, is_pc, multiplier=2.0
        ).astype(np.int64)
        offset = np.where(attack > 0, np.minimum(attack, np.maximum(pending, 0)), 0)
        pending_next = np.where(lines > 0, pending - offset, pending).astype(np.int32)
        attacks_next = (attacks_sent + (attack - offset)).astype(np.int32)
        b2b_next = np.where(
            (lines == 4) | is_pc, True, np.where(lines > 0, False, b2b)
        ).astype(bool)
        reward = np.zeros(lines.shape[0], dtype=np.float64)
        has_attack = attack > 0
        reward += np.where(has_attack & (pending > 0), offset * 5.0, 0.0)
        reward += np.where(has_attack & (pending >= 4) & (offset >= 2), 16.0, 0.0)
        rem = attack - offset
        reward += rem.astype(np.float64) * 4.0
        reward += np.where((rem > 0) & (opp_h >= 14), 16.0, 0.0)
        b = np.asarray(board2)
        if bool((lines > 0).any()):
            full_rows = np.all(b > 0, axis=2)
            had_garbage = np.any(b == 8, axis=2)
            counts = np.sum(full_rows & had_garbage, axis=1)
            bonus = np.zeros(counts.shape, dtype=np.float64)
            bonus = np.where(counts == 1, 3.0, bonus)
            bonus = np.where(counts == 2, 8.0, bonus)
            bonus = np.where(counts == 3, 20.0, bonus)
            bonus = np.where(counts == 4, 32.0, bonus)
            bonus = np.where(counts > 4, counts * 8.0, bonus)
            reward += np.where(lines > 0, bonus, 0.0)
        pre_states = _metric_states(metrics1_b)
        post_states = _metric_states(metrics2)
        r_base = probe.s4_hold_v3_base_batch(
            np.ones(lines.shape[0], dtype=bool),
            lines,
            pre_states,
            post_states,
            is_pc,
            np.zeros(lines.shape[0], dtype=bool),
            np.asarray(piece2 == 0, dtype=bool),
        )
        return reward + r_base, pending_next, b2b_next, attacks_next


# ---------------------------------------------------------------------------
# Collection runner (teacher self-play or 1-ply actors, teacher labels)
# ---------------------------------------------------------------------------


def run_s13_collection(
    actor: str = "teacher",
    teacher_path: str = DEFAULT_S12,
    matches: int = 100,
    max_steps: int = 10000,
    base_seed: int = 20272001,
    batch_matches: int = 64,
    collector: Any = None,
    k1: int = 6,
    k2: int = 3,
    gamma: float = 1.0,
    second_ply_hold: bool = False,
):
    """Run S13 DAgger/teacher games and emit per-decision + game-end hooks.

    ``actor="teacher"``: both seats act by the locked 3-ply teacher argmax.
    ``actor="one_ply"``: both seats act by S12 1-ply argmax (cross Q); every
    active decision state is still labelled by the locked 3-ply teacher.

    Collector protocol (duck-typed):
      * ``collector.on_decision(record)`` per active decision, where record has
        ``game_key=(seed, seat)``, ``seat``, ``env_side`` (0=left/1=right),
        ``step``, ``root_states`` (80,78), ``valid`` (80,), plus the labeler
        output fields (topk_idx, topk_scores, teacher_choice, teacher_value,
        actor_choice, finite_mask, root_scores) and ``labels`` dict.
      * ``collector.on_game_end(game_key, raw_winner)`` exactly once per game
        when it ends (raw_winner left=0/right=1/None draw/truncation), even
        after ``collector.done`` and for games with zero stored states.
      * After ``collector.done``: no on_decision calls; for actor="one_ply"
        the 3-ply labeler is skipped entirely (1-ply acting continues).
    """
    from tools import probe_2ply_lookahead as probe

    if actor not in ("teacher", "one_ply"):
        raise ValueError(f"actor must be 'teacher' or 'one_ply', got {actor!r}")
    if collector is None:
        raise ValueError("run_s13_collection requires a collector")
    if bool(second_ply_hold):
        raise ValueError("S13 locked teacher has no second-ply hold")
    if int(k1) < 2:
        raise ValueError("S13 3-ply teacher requires k1 >= 2")
    if int(k2) < 1:
        raise ValueError("k2 must be >= 1")

    common = dict(
        json_path=None,
        second_hold=False,
        rerank_mode="r_plus_v2",
        rerank_gamma=float(gamma),
        collector=None,
        p1_cross=teacher_path,
        p2_cross=teacher_path,
        k2=int(k2),
        trajectory_hook=collector,
    )
    if actor == "teacher":
        return probe._run_custom_tournament(
            teacher_path,
            teacher_path,
            matches,
            max_steps,
            base_seed,
            "S13_teacher",
            "S13_teacher",
            batch_matches,
            3,
            int(k1),
            3,
            int(k1),
            label_beam3=None,
            **common,
        )
    # actor == "one_ply": S12 1-ply actors, 3-ply teacher labels.
    labeler = Beam3Labeler(
        teacher_path,
        k1=int(k1),
        k2=int(k2),
        gamma=float(gamma),
        label_k=6,
        max_states=min(128, max(1, 2 * int(batch_matches))),
    )
    return probe._run_custom_tournament(
        teacher_path,
        teacher_path,
        matches,
        max_steps,
        base_seed,
        "S13_one_ply_actor",
        "S13_one_ply_actor",
        batch_matches,
        1,
        int(k1),
        1,
        int(k1),
        label_beam3=labeler,
        **common,
    )


__all__ = [
    "Beam3Labeler",
    "DEFAULT_S12",
    "NEG_INF",
    "assemble_root_labels",
    "run_s13_collection",
    "branch_scores_from_v3",
    "drop_landings_numpy",
    "reconstruct_afterstate_boards",
    "select_topk_per_row",
]
