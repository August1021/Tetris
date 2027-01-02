"""S15 full-stack S14 beam search (Board2D full Q at every ply).

``S14BeamLabeler`` extends the S13 ``Beam3Labeler`` transition/beam machinery
and replaces the S12 Q scorer at layers 2 and 3 with the full Board2D Q
(``Q_s12 + ΔQ_2d + wp_scale*logit_wp``).  Roots are scored by the caller
(probe's Board2D player scorer) so root K1 selection is also S14.

``depth=3``: root K1 (S14) -> layer-2 S12 plane K2 (S14 Q) -> layer-3 leaf
(S14 Q, max over 40 current-track placements).  ``depth=2``: root K1 -> layer-2
S14 Q, branch score ``r1 + gamma * max_a2 Q2`` (no layer-3).

The layer-2 / layer-3 Board2D calls use the native A=40 single-track layout
(``states (M,40,78), packed (M,40,25), valid (M,40)``), so the invalid second
track is neither materialised nor included in the S12 base batch.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.s13_beam3 import Beam3Labeler, NEG_INF, SLOTS  # noqa: E402


class S14BeamLabeler(Beam3Labeler):
    """Board2D full-stack 3-ply (or 2-ply) beam actor/labeler."""

    def __init__(
        self,
        board2d_path: str | Path | None = None,
        *,
        board2d_model: Any = None,
        s12_model_path: str | Path = "checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz",
        k1: int = 6,
        k2: int = 3,
        gamma: float = 1.0,
        label_k: int = 6,
        max_states: int = 64,
        depth: int = 3,
        compile_model: bool = False,
        prewarm: bool = True,
    ) -> None:
        if int(depth) not in (2, 3):
            raise ValueError(f"depth must be 2 or 3, got {depth!r}")
        if board2d_model is None:
            if board2d_path is None:
                raise ValueError("board2d_path or board2d_model is required")
            from src.ai.board2d_model import Board2DCrossActionValueNet

            from tools import probe_2ply_lookahead as probe

            board2d_model = Board2DCrossActionValueNet.from_npz(
                probe.resolve_model_path(board2d_path)
            )
        self.board2d = board2d_model
        self.compile_model = bool(compile_model)
        if self.compile_model:
            self.board2d.set_inference_compiled(True)
            if prewarm:
                # The default prewarm covers the common layer-2 buckets; large
                # layer-3 buckets compile lazily.  Prewarming every large
                # bucket was measured slower (compiled-cache pressure) and is
                # deliberately avoided.
                self.board2d.prewarm_inference()
        # Base class loads the S12 cross model for its metadata/transition
        # machinery, but our ``_eval_layer`` override never calls it.  Keep
        # leaf_board2d unset so the base ``_label_chunk`` uses our Q directly.
        super().__init__(
            s12_model_path,
            k1=int(k1),
            k2=int(k2),
            gamma=float(gamma),
            label_k=int(label_k),
            max_states=int(max_states),
            leaf_board2d=None,
            compile_leaf=False,
            depth=int(depth),
        )

    # -- Board2D layer evaluation -------------------------------------------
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
        """Score 40 current-track placements with the Board2D full Q.

        All branches in this call are scored in one Board2D forward (the
        engine already batches the transition/feature computation).  Native
        A=40 layout is used; invalid slots are masked to ``-1e30``.
        """
        mx = self.mx
        m = int(boards.shape[0])
        if m == 0:
            if return_states:
                empty_state = mx.zeros((0, SLOTS, 78), dtype=mx.float32)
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
        # Engine transitions + 78D S14 features (no S12 model call inside).
        states, v, l, land = super()._eval_layer(
            engine,
            boards,
            pieces,
            ctxs,
            holds,
            pending,
            b2b,
            attacks,
            opp_boards,
            opp_pending,
            opp_b2b,
            opp_attacks,
            parent_state_idx,
            n_states,
            return_states=True,
        )
        if return_states:
            return states, v, l, land
        from src.ai.board2d_features import compute_packed_afterstates_80

        m_actual = int(states.shape[0])
        if m_actual == 0:
            return (
                np.zeros((0, SLOTS), dtype=np.float32),
                np.zeros((0, SLOTS), dtype=bool),
                np.zeros((0, SLOTS), dtype=np.int32),
                np.zeros((0, SLOTS), dtype=np.int32),
            )
        # Current-track-only afterstates: (2,m,40,25)[0] -> (m,40,25).
        packed_t2 = compute_packed_afterstates_80(
            boards,
            pieces,
            pieces,
            land,
            land,
            v,
            np.zeros((m_actual, SLOTS), dtype=bool),
            self.moves_np,
            self.off_np,
            t_first=True,
        )
        packed40 = np.asarray(packed_t2[0], dtype=np.uint8)
        q = self.board2d.values_mlx(states, mx.array(packed40), mx.array(v))
        mx.eval(q)
        q_np = np.asarray(q, dtype=np.float32)
        q_np = np.where(v & np.isfinite(q_np), q_np, NEG_INF).astype(np.float32)
        return q_np, v, l, land


class S14ReferenceLabeler(Beam3Labeler):
    """Slow, unbatched-across-states eager reference for S15 equivalence checks.

    Differences from the optimized ``S14BeamLabeler``:
      * processes one state per chunk (``max_states=1``; no cross-state batch);
      * layers 2/3 use the legacy canonical **80-row** Board2D layout (40 real
        current-track candidates + 40 zero/invalid rows), eager, never compiled;
      * root K1 is still scored by the shared Board2D 80-row root scorer.
    This is intentionally slow; it exists to prove the A=40 + cross-branch
    batched fast path produces the same game records.
    """

    def __init__(
        self,
        board2d_path: str | Path | None = None,
        *,
        board2d_model: Any = None,
        s12_model_path: str | Path = "checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz",
        k1: int = 6,
        k2: int = 3,
        gamma: float = 1.0,
        label_k: int = 6,
        depth: int = 3,
    ) -> None:
        if board2d_model is None:
            from src.ai.board2d_model import Board2DCrossActionValueNet
            from tools import probe_2ply_lookahead as probe

            board2d_model = Board2DCrossActionValueNet.from_npz(
                probe.resolve_model_path(board2d_path)
            )
        self.board2d = board2d_model
        super().__init__(
            s12_model_path,
            k1=int(k1),
            k2=int(k2),
            gamma=float(gamma),
            label_k=int(label_k),
            max_states=1,
            leaf_board2d=None,
            compile_leaf=False,
            depth=int(depth),
        )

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
        mx = self.mx
        m = int(boards.shape[0])
        if m == 0:
            if return_states:
                empty_state = mx.zeros((0, SLOTS, 78), dtype=mx.float32)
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
        states, v, l, land = super()._eval_layer(
            engine,
            boards,
            pieces,
            ctxs,
            holds,
            pending,
            b2b,
            attacks,
            opp_boards,
            opp_pending,
            opp_b2b,
            opp_attacks,
            parent_state_idx,
            n_states,
            return_states=True,
        )
        if return_states:
            return states, v, l, land
        if int(states.shape[0]) == 0:
            return (
                np.zeros((0, SLOTS), dtype=np.float32),
                np.zeros((0, SLOTS), dtype=bool),
                np.zeros((0, SLOTS), dtype=np.int32),
                np.zeros((0, SLOTS), dtype=np.int32),
            )
        from src.ai.board2d_features import compute_packed_afterstates_80

        packed_t2 = compute_packed_afterstates_80(
            boards,
            pieces,
            pieces,
            land,
            land,
            v,
            np.zeros((int(states.shape[0]), SLOTS), dtype=bool),
            self.moves_np,
            self.off_np,
            t_first=True,
        )
        packed40 = np.asarray(packed_t2[0], dtype=np.uint8)
        # Legacy canonical 80-row layout: 40 real + 40 dummy invalid rows.
        states80 = mx.concatenate([states, mx.zeros_like(states)], axis=1)
        packed80 = np.concatenate(
            [packed40, np.zeros((int(states.shape[0]), SLOTS, 25), dtype=np.uint8)],
            axis=1,
        )
        valid80 = np.concatenate(
            [np.asarray(v, dtype=bool), np.zeros((int(states.shape[0]), SLOTS), dtype=bool)],
            axis=1,
        )
        q = self.board2d.values_mlx(states80, mx.array(packed80), mx.array(valid80))
        q40 = q[:, :SLOTS]
        mx.eval(q40)
        q_np = np.asarray(q40, dtype=np.float32)
        q_np = np.where(v & np.isfinite(q_np), q_np, NEG_INF).astype(np.float32)
        return q_np, v, l, land


__all__ = ["S14BeamLabeler", "S14ReferenceLabeler"]
