"""Batch Tetris rollout primitives backed by MLX.

This is deliberately independent of Keras and JAX.  The host only supplies a
batch of boards and piece ids; candidate generation, collision/drop, locking,
line clearing, and the 19 board features remain MLX arrays on the selected
device.  The implementation uses fixed shapes so MLX can compile it for
Metal.  A small custom Metal kernel for collision/drop is exposed separately
in :mod:`tetris_mlx.metal_kernels` once the installed MLX version supports the
fast kernel API.
"""

from __future__ import annotations

import numpy as np
from .metal_kernels import (
    build_drop_kernel, run_drop_kernel, build_fused_kernel, build_lock_kernel,
    run_fused_kernel, run_lock_kernel,
)


def _tables():
    # Importing the JAX table would initialize JAX and can force an unwanted
    # backend.  Keep a NumPy copy of the exact v2 masks and legal moves.
    pieces = np.zeros((7, 4, 4, 4), dtype=np.int8)
    pieces[0, 0] = [[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    pieces[0, 1] = [[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]]
    pieces[0, 2] = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]]
    pieces[0, 3] = [[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]
    pieces[1, 0] = [[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    pieces[1, 1] = pieces[1, 0]
    pieces[1, 2] = pieces[1, 0]
    pieces[1, 3] = pieces[1, 0]
    pieces[2, 0] = [[0, 1, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    pieces[2, 1] = [[0, 1, 0, 0], [1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    pieces[2, 2] = [[0, 0, 0, 0], [1, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    pieces[2, 3] = [[0, 1, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    pieces[3, 0] = [[0, 1, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    pieces[3, 1] = [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    pieces[3, 2] = [[0, 0, 0, 0], [0, 1, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]]
    pieces[3, 3] = [[0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
    pieces[4, 0] = [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    pieces[4, 1] = [[0, 1, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]
    pieces[4, 2] = [[0, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0]]
    pieces[4, 3] = [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    pieces[5, 0] = [[0, 1, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]]
    pieces[5, 1] = [[0, 0, 0, 0], [1, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
    pieces[5, 2] = [[0, 1, 1, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    pieces[5, 3] = [[1, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    pieces[6, 0] = [[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0]]
    pieces[6, 1] = [[0, 0, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    pieces[6, 2] = [[1, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    pieces[6, 3] = [[0, 0, 0, 0], [1, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]]
    counts = [2, 1, 4, 2, 2, 4, 4]
    moves = []
    for pid, nrot in enumerate(counts):
        row = []
        for rot in range(nrot):
            used = np.where(np.any(pieces[pid, rot] > 0, axis=0))[0]
            for x in range(-int(used[0]), 10 - int(used[-1])):
                row.append((rot, x))
        row += [(-1, -1)] * (40 - len(row))
        moves.append(row[:40])
    return pieces, np.asarray(moves, dtype=np.int32)


class MLXBatchEngine:
    """Fixed-shape batched candidate generator for MLX GPU/CPU."""

    def __init__(self, batch_size: int, device=None, use_metal_kernel: bool = True,
                 metal_threadgroup_size: int = 32, feature_size: int = 8):
        try:
            import mlx.core as mx
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError('MLX is not installed. Use a Python 3.11/3.12 environment.') from exc
        self.mx = mx
        self.batch_size = int(batch_size)
        self.feature_size = int(feature_size)
        if self.feature_size not in (4, 8, 20, 30):
            raise ValueError('feature_size must be one of 4, 8, 20 or 30')
        self.metal_threadgroup_size = int(metal_threadgroup_size)
        if self.metal_threadgroup_size <= 0:
            raise ValueError('metal_threadgroup_size must be positive')
        if device is not None:
            self.device = device
        else:
            self.device = mx.default_device()
        pieces, moves = _tables()
        self._pieces_np = pieces
        offsets = np.zeros((7, 4, 4, 2), dtype=np.int32)
        for p in range(7):
            for r in range(4):
                rc = np.argwhere(pieces[p, r] > 0)
                offsets[p, r, :len(rc)] = rc[:4]
        # Resolve the rotation lookup once. Per-step one-hot construction was
        # a measurable source of small MLX graphs before the fused kernel.
        action_offsets = np.zeros((7, 40, 4, 2), dtype=np.int32)
        for p in range(7):
            rotations = np.maximum(moves[p, :, 0], 0)
            action_offsets[p] = offsets[p, rotations]
        self._offsets = mx.array(offsets, dtype=mx.int32)
        self._action_offsets = mx.array(action_offsets, dtype=mx.int32)
        self.pieces = mx.array(pieces, dtype=mx.int32)
        self.moves = mx.array(moves, dtype=mx.int32)
        self._rows20 = mx.arange(20, dtype=mx.int32).reshape((1, 1, 20, 1))
        self._cols10 = mx.arange(10, dtype=mx.int32).reshape((1, 1, 1, 10))
        self._ys = mx.arange(21, dtype=mx.int32).reshape((1, 1, 21))
        self.use_metal_kernel = bool(use_metal_kernel and getattr(self.device.type, 'name', '') == 'gpu')
        self._drop_kernel = None
        self._fused_kernel = None
        self._lock_kernel = None
        if self.use_metal_kernel:
            try:
                self._drop_kernel = build_drop_kernel(mx)
                self._fused_kernel = build_fused_kernel(mx)
                self._lock_kernel = build_lock_kernel(mx)
            except (RuntimeError, TypeError):
                self.use_metal_kernel = False

    def _candidate_offsets(self, piece_ids):
        mx = self.mx
        moves = mx.take(self.moves, piece_ids, axis=0)
        off = mx.take(self._action_offsets, piece_ids, axis=0)
        return moves, off

    def _padded(self, boards):
        # Walls are represented by one-filled border cells, matching v2 board.py.
        b = self.mx.zeros((self.batch_size, 28, 18), dtype=self.mx.int32)
        # MLX arrays are immutable; construct the border with concatenation.
        top = self.mx.ones((self.batch_size, 4, 18), dtype=self.mx.int32)
        mid = self.mx.concatenate([
            self.mx.ones((self.batch_size, 20, 4), dtype=self.mx.int32),
            boards,
            self.mx.ones((self.batch_size, 20, 4), dtype=self.mx.int32),
        ], axis=2)
        bottom = self.mx.ones((self.batch_size, 4, 18), dtype=self.mx.int32)
        b = self.mx.concatenate([top, mid, bottom], axis=1)
        return b

    def _drop_rows(self, boards, piece_ids):
        mx = self.mx
        padded = self._padded(boards)
        flat = padded.reshape((-1,))
        env_offsets = (mx.arange(self.batch_size, dtype=mx.int32) * (28 * 18)).reshape((self.batch_size, 1, 1))
        moves = mx.take(self.moves, piece_ids, axis=0)  # B,A,2
        off = mx.take(self._action_offsets, piece_ids, axis=0)
        rot = moves[:, :, 0]
        # off: B,A,4,2; candidate y values: B,A,21.
        x = moves[:, :, 1]
        collision = mx.zeros((self.batch_size, 40, 21), dtype=mx.bool_)
        for k in range(4):
            rr = self._ys + off[:, :, k, 0, None]
            cc = x[:, :, None] + off[:, :, k, 1, None]
            idx = (rr + 4) * 18 + (cc + 4) + env_offsets
            hit = mx.take(flat, idx.reshape((-1,))).reshape((self.batch_size, 40, 21))
            collision = collision | (hit > 0)
        first = mx.argmax(collision, axis=-1).astype(mx.int32)
        has_collision = mx.any(collision, axis=-1)
        landing = mx.where(has_collision, first - 1, 20)
        valid = ~collision[:, :, 0] & (rot >= 0)
        return moves, off, landing, valid

    def _drop_rows_metal(self, boards, piece_ids):
        """Drop/collision through the custom Metal kernel."""
        mx = self.mx
        moves = mx.take(self.moves, piece_ids, axis=0)
        off = mx.take(self._action_offsets, piece_ids, axis=0)
        rot = moves[:, :, 0]
        # Kernel expects one row/col coordinate for each of 4 cells.
        flat_rows = off[:, :, :, 0].reshape((self.batch_size, 160))
        flat_cols = off[:, :, :, 1].reshape((self.batch_size, 160))
        xs = moves[:, :, 1]
        flat_boards = boards.reshape((self.batch_size, 200))
        landing, valid = run_drop_kernel(self._drop_kernel, flat_boards,
                                          flat_rows, flat_cols, xs)
        valid = (valid > 0) & (rot >= 0)
        return moves, off, landing, valid

    def step_compact(self, boards, piece_ids):
        """Return candidate features without materializing 40 candidate boards.

        On Metal this uses one fused kernel per candidate and one small lock
        kernel after action selection. The returned tuple is
        ``(features, valid, lines, moves, offsets, landing)``.
        """
        mx = self.mx
        boards = mx.array(boards, dtype=mx.int32)
        piece_ids = mx.array(piece_ids, dtype=mx.int32).reshape((self.batch_size,))
        moves, off = self._candidate_offsets(piece_ids)
        if self._fused_kernel is None:
            # Fallback still avoids exposing this method to a large candidate
            # board copy by deriving features from the existing step result.
            candidates, features, valid, lines = self.step(boards, piece_ids)
            landing = mx.zeros((self.batch_size, 40), dtype=mx.int32)
            return features, valid, lines, moves, off, landing
        flat_rows = off[:, :, :, 0].reshape((self.batch_size, 160))
        flat_cols = off[:, :, :, 1].reshape((self.batch_size, 160))
        raw_features, landing, valid, lines = run_fused_kernel(
            self._fused_kernel, boards.reshape((self.batch_size, 200)),
            flat_rows, flat_cols, moves[:, :, 1], self.metal_threadgroup_size)
        features = self._format_features(raw_features)
        return features, (valid > 0) & (moves[:, :, 0] >= 0), lines, moves, off, landing

    def select_board(self, boards, piece_ids, picks, moves, off, landing, valid):
        """Lock one selected candidate per environment."""
        mx = self.mx
        boards = mx.array(boards, dtype=mx.int32)
        picks = mx.array(picks, dtype=mx.int32).reshape((self.batch_size,))
        chosen_moves = mx.take_along_axis(moves, picks[:, None, None], axis=1)[:, 0]
        chosen_off = mx.take_along_axis(off, picks[:, None, None, None], axis=1)[:, 0]
        chosen_landing = mx.take_along_axis(landing, picks[:, None], axis=1)[:, 0]
        chosen_valid = mx.take_along_axis(valid, picks[:, None], axis=1)[:, 0].astype(mx.int32)
        if self._lock_kernel is not None:
            rows = chosen_off[:, :, 0]
            cols = chosen_off[:, :, 1]
            out = run_lock_kernel(self._lock_kernel, boards.reshape((self.batch_size, 200)),
                                  rows, cols, chosen_moves[:, 1], chosen_landing,
                                  chosen_valid, self.metal_threadgroup_size)
            return out.reshape((self.batch_size, 20, 10)), chosen_moves, chosen_valid
        # Portable fallback: form only the selected B boards.
        out = boards.copy()
        for k in range(4):
            rr = chosen_landing[:, None] + chosen_off[:, k, 0:1]
            cc = chosen_moves[:, 1:2] + chosen_off[:, k, 1:2]
            cell = (mx.arange(20)[None, :, None] == rr[:, None, :]) & (mx.arange(10)[None, None, :] == cc[:, :, None])
            out = out + cell.astype(mx.int32)
        return out, chosen_moves, chosen_valid

    def _clear_lines(self, locked):
        mx = self.mx
        full = mx.all(locked > 0, axis=-1)  # B,A,20
        lines = mx.sum(full.astype(mx.int32), axis=-1)
        keep = (~full).astype(mx.int32)
        # Rank rows bottom-up, then gather them into a compacted board.
        rev = keep[:, :, ::-1]
        rank = mx.cumsum(rev, axis=-1)[:, :, ::-1]
        outs = []
        row_ids = mx.arange(20, dtype=mx.int32)
        for k in range(20):
            # rank==1 is the bottom-most surviving row, rank==20 the top-most.
            wanted = k + 1
            idx = mx.argmax(mx.where(rank == wanted, row_ids, -1), axis=-1)
            has = mx.any(rank == wanted, axis=-1)
            row = mx.take_along_axis(locked, idx[..., None, None], axis=2)
            outs.append(mx.where(has[..., None], row[:, :, 0], mx.zeros_like(row[:, :, 0])))
        # outs were selected bottom-to-top; restore normal top-to-bottom order.
        return mx.stack(outs[::-1], axis=2), lines

    def step(self, boards, piece_ids):
        """Return candidate boards/features/valid masks for one batch step."""
        mx = self.mx
        boards = mx.array(boards, dtype=mx.int32)
        piece_ids = mx.array(piece_ids, dtype=mx.int32).reshape((self.batch_size,))
        if self._drop_kernel is not None:
            moves, off, landing, valid = self._drop_rows_metal(boards, piece_ids)
        else:
            moves, off, landing, valid = self._drop_rows(boards, piece_ids)
        r = self._rows20
        c = self._cols10
        locked = boards[:, None, :, :]  # B,A,20,10
        for k in range(4):
            pr = landing[:, :, None, None] + off[:, :, k, 0][:, :, None, None]
            pc = moves[:, :, 1, None, None] + off[:, :, k, 1][:, :, None, None]
            cell = (r == pr) & (c == pc)
            locked = locked + cell.astype(mx.int32)
        locked, lines = self._clear_lines(locked)
        feats = self._features(locked, lines)
        # Invalid moves are masked by the caller; expose their board unchanged.
        locked = mx.where(valid[:, :, None, None], locked, boards[:, None, :, :])
        return locked, feats, valid, lines

    def _features(self, boards, lines):
        mx = self.mx
        filled = boards > 0
        first = mx.argmax(filled.astype(mx.int32), axis=2)
        has = mx.any(filled, axis=2)
        heights = mx.where(has, 20 - first, 0).astype(mx.int32)
        total_h = mx.sum(heights, axis=-1)
        diff = mx.abs(heights[:, :, :-1] - heights[:, :, 1:])
        bump = mx.sum(diff, axis=-1)
        h_var = mx.var(heights.astype(mx.float32), axis=-1).astype(mx.int32)
        cum = mx.cumsum(filled.astype(mx.int32), axis=2) > 0
        holes = mx.sum(cum & ~filled, axis=(2, 3)).astype(mx.int32)
        total_filled = mx.sum(filled, axis=(2, 3)).astype(mx.int32)
        row_trans = mx.sum(mx.abs(filled[:, :, :, 1:].astype(mx.int32) - filled[:, :, :, :-1].astype(mx.int32)), axis=(2, 3))
        # Reference counts the left wall transition and adds one for an empty
        # right boundary (equivalent to ``if prev == 0``).
        row_trans = row_trans + mx.sum(filled[:, :, :, 0], axis=2) + mx.sum(~filled[:, :, :, -1], axis=2)
        col_trans = mx.sum(mx.abs(
            filled[:, :, 1:, :].astype(mx.int32) -
            filled[:, :, :-1, :].astype(mx.int32)), axis=(2, 3))
        col_trans = col_trans + mx.sum(
            filled[:, :, 0, :].astype(mx.int32), axis=2)
        col_trans = col_trans + mx.sum(
            (~filled[:, :, -1, :]).astype(mx.int32), axis=2)
        # Per-column hole counts are also enough for the depth/region metrics.
        holes_by_col = mx.sum((cum & ~filled).astype(mx.int32), axis=2)
        cols_with_holes = mx.sum((holes_by_col > 0).astype(mx.int32), axis=2)
        max_hole_depth = mx.max(holes_by_col, axis=2)
        unreachable = mx.maximum(holes - cols_with_holes, 0)
        high_holes = mx.sum((cum & ~filled &
                             (mx.arange(20).reshape((1, 1, 20, 1)) < 10)).astype(mx.int32),
                            axis=(2, 3))
        max_height = mx.max(heights, axis=-1)
        row_ids = mx.arange(20, dtype=mx.int32).reshape((1, 1, 20, 1))
        filled_below = mx.sum(
            filled & (row_ids >= (20 - max_height)[:, :, None, None]),
            axis=(2, 3))
        surface_cov = mx.where(
            max_height > 0,
            (filled_below * 100) / mx.maximum(max_height * 10, 1),
            mx.full(max_height.shape, 100, dtype=mx.int32))
        raw = mx.stack([
            lines, holes, bump, total_h,
            max_height, h_var,
            mx.min(heights, axis=-1), total_filled,
            # Match src.ai.reference._compute_features_numba exactly.
            2 * (mx.sum(heights[:, :, :5], axis=-1) -
                 mx.sum(heights[:, :, 5:], axis=-1)),
            mx.max(mx.abs(heights[:, :, :-1] - heights[:, :, 1:]), axis=-1),
            mx.sum((heights[:, :, :-1] - heights[:, :, 1:]) ** 2, axis=-1),
            row_trans,
            col_trans,
            surface_cov,
            mx.zeros_like(total_h),  # canyon is not needed by the fallback path
            (heights[:, :, 4] + heights[:, :, 5]) // 2,
            max_hole_depth,
            cols_with_holes,
            unreachable,
            high_holes,
            heights[:, :, 0], heights[:, :, 1], heights[:, :, 2], heights[:, :, 3], heights[:, :, 4],
            heights[:, :, 5], heights[:, :, 6], heights[:, :, 7], heights[:, :, 8], heights[:, :, 9],
        ], axis=-1).astype(mx.float32)
        return self._format_features(raw)

    def _format_features(self, raw_features):
        """Convert the raw 20-value kernel contract to a requested width.

        Width 4 is the historical unnormalised contract. Width 8 is the
        function-preserving S1 contract. Width 20 exposes all board-only
        metrics in the same raw units as ``reference.board_props``; contextual
        (next queue, T-spin slots and battle) features are intentionally not
        fabricated here.
        """
        mx = self.mx
        raw_features = raw_features.astype(mx.float32)
        if self.feature_size == 4:
            return raw_features[:, :, :4]
        if self.feature_size == 8:
            return mx.concatenate([
                raw_features[:, :, :4],
                raw_features[:, :, 4:5] / 20.0,
                raw_features[:, :, 5:6] / 400.0,
                raw_features[:, :, 7:8] / 200.0,
                raw_features[:, :, 11:12] / 40.0,
            ], axis=-1)
        if self.feature_size == 20:
            return raw_features[:, :, :20]
        if self.feature_size == 30:
            return raw_features[:, :, :30]
        return raw_features[:, :, :20]

    def evaluate(self, boards, piece_ids):
        """Materialize one step and return NumPy arrays for differential tests."""
        out = self.step(boards, piece_ids)
        self.mx.eval(*out)
        return tuple(np.asarray(x) for x in out)
