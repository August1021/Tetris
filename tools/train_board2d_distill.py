"""S14 Route A (board2d_cross78d) data collection, training and evaluation.

New S14 tool (kept separate from the frozen S13 ``train_mlx_distill.py``).

Data schema (``--schema board2d``)
----------------------------------
Every collected decision state stores the standard S13 arrays plus the
post-lock/post-line-clear afterstate board of every candidate action:

* ``features`` (N, 80, 78) float32 -- S12 78D candidate states
* ``valid`` (N, 80) bool
* ``topk_idx`` (N, 6) int16 / ``topk_scores`` (N, 6) float32
* ``teacher_choice`` (N,) int16 / ``teacher_value`` (N,) float32
* ``outcome_z`` (N,) float32 in {0.0, 0.5, 1.0} (owning side)
* ``chosen_action_idx`` (N,) int32 (actual executed action 0..79)
* ``source`` (N,) uint8 (0=teacher self-play, 1=1-ply DAgger actor)
* ``boards_packed`` (N, 80, 25) uint8 -- bitpacked binary afterstate boards
  (rows 0:40 current track, 40:80 swap track; invalid rows zero).

The afterstate boards are reconstructed from the trajectory hook record
(``boards_before``, ``root_landing``, ``track_pieces``) with
``tools.s13_beam3.reconstruct_afterstate_boards`` and packed with
``np.packbits`` (200 bits -> 25 bytes, C-order rows then columns).
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.train_mlx_distill import (  # noqa: E402
    ACTION_DIM,
    NEG_INF,
    SLOTS,
    _validate_s13_labels,
)

DEFAULT_S12 = "checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz"
DEFAULT_S10 = "checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz"
DEFAULT_S11 = "checkpoints/ACCEPT_S11_CROSS78D_DISTILL_BEST.npz"
DEFAULT_S9 = "checkpoints/ACCEPT_S9_78D_LR1E5_BATTLE_BEST.npz"
BOARD_BITS = 200
BOARD_BYTES = 25
CTX_ZERO_GROUPS = (
    ("ctx_20_52", ((20, 52),)),
    ("ctx_62_74", ((62, 74),)),
    ("ctx_all_shared", ((20, 52), (62, 74))),
)
BOARD2D_METRIC_NAMES = (
    "heights",
    "holes",
    "bump",
    "total_h",
    "max_h",
    "min_h",
    "total_filled",
)


# ---------------------------------------------------------------------------
# Afterstate bitpacking and board-feature alignment
# ---------------------------------------------------------------------------


def pack_afterstate_bits(bits: np.ndarray) -> np.ndarray:
    """Pack binary boards (..., 20, 10) -> (..., 25) uint8 (C-order bits)."""
    arr = np.asarray(bits)
    if arr.shape[-2:] != (20, 10):
        raise ValueError(f"expected boards (...,20,10), got {arr.shape}")
    flat = (arr > 0).astype(np.uint8).reshape(*arr.shape[:-2], BOARD_BITS)
    return np.packbits(flat, axis=-1).astype(np.uint8)


def unpack_afterstate_bits(packed: np.ndarray) -> np.ndarray:
    """Unpack (..., 25) uint8 -> bool boards (..., 20, 10)."""
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.shape[-1] != BOARD_BYTES:
        raise ValueError(f"expected packed boards (...,25), got {arr.shape}")
    flat = np.unpackbits(arr, axis=-1)[..., :BOARD_BITS]
    return flat.reshape(*arr.shape[:-1], 20, 10).astype(bool)


def afterstate_board_metrics(bits: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the 78D board-feature quantities from binary afterstate boards.

    Input ``bits`` has shape (..., 20, 10) (bool/int).  Returns integer arrays
    with the trailing (10,) heights for ``heights`` and scalar trailing shape
    for the rest, matching the engine's 30-value board-feature contract:
    holes, bumpiness, total_height, max_height, min_height, total_filled.
    """
    filled = np.asarray(bits) > 0
    if filled.shape[-2:] != (20, 10):
        raise ValueError(f"expected boards (...,20,10), got {filled.shape}")
    lead = filled.shape[:-2]
    rows = filled.reshape(-1, 20, 10)
    any_block = rows.any(axis=1)
    first_row = np.argmax(rows, axis=1)  # topmost occupied row (0 when empty -> fixed below)
    heights = np.where(any_block, 20 - first_row, 0).astype(np.int32)
    max_h = heights.max(axis=1)
    min_h = heights.min(axis=1)
    total_h = heights.sum(axis=1)
    cum = np.cumsum(rows.astype(np.int32), axis=1)
    holes = ((cum > 0) & (~rows)).sum(axis=(1, 2)).astype(np.int32)
    bump = np.abs(np.diff(heights, axis=1)).sum(axis=1).astype(np.int32)
    total_filled = rows.sum(axis=(1, 2)).astype(np.int32)
    return {
        "heights": heights.reshape(*lead, 10),
        "holes": holes.reshape(*lead),
        "bump": bump.reshape(*lead),
        "total_h": total_h.reshape(*lead),
        "max_h": max_h.reshape(*lead),
        "min_h": min_h.reshape(*lead),
        "total_filled": total_filled.reshape(*lead),
    }


def validate_afterstate_alignment(
    features: np.ndarray,
    valid: np.ndarray,
    boards_packed: np.ndarray,
    *,
    chunk_rows: int = 1024,
) -> dict[str, Any]:
    """Verify afterstate boards exactly reproduce the engine 78D board features.

    Checks, on every valid candidate row, exact equality of:
      * column heights: ``features[..., 52:62]``
      * holes ``[..., 1]``, bump ``[..., 2]``, total_h ``[..., 3]``,
        max_height ``[..., 4]``, min_height ``[..., 6]``,
        total_filled ``[..., 7]``
    and that every invalid candidate row is an all-zero board.
    """
    n = int(features.shape[0])
    if features.shape[1:] != (ACTION_DIM, 78):
        raise ValueError(f"features shape {features.shape} != (N,80,78)")
    if valid.shape != (n, ACTION_DIM):
        raise ValueError(f"valid shape {valid.shape} != ({n},80)")
    if boards_packed.shape != (n, ACTION_DIM, BOARD_BYTES):
        raise ValueError(
            f"boards_packed shape {boards_packed.shape} != ({n},80,{BOARD_BYTES})"
        )
    if boards_packed.dtype != np.uint8:
        raise ValueError(f"boards_packed dtype {boards_packed.dtype} != uint8")
    bad_rows = {name: 0 for name in BOARD2D_METRIC_NAMES}
    max_abs = {name: 0.0 for name in BOARD2D_METRIC_NAMES}
    valid_total = 0
    invalid_rows = 0
    invalid_nonzero = 0
    for start in range(0, n, chunk_rows):
        stop = min(n, start + chunk_rows)
        v = np.asarray(valid[start:stop], dtype=bool)
        f = np.asarray(features[start:stop], dtype=np.float32)
        bits = unpack_afterstate_bits(boards_packed[start:stop])
        inv = ~v
        invalid_rows += int(inv.sum())
        invalid_nonzero += int(bits[inv].any(axis=(1, 2)).sum())
        if not bool(v.any()):
            continue
        valid_total += int(v.sum())
        m = afterstate_board_metrics(bits[v])
        fv = f[v]
        checks = {
            "heights": (fv[:, 52:62], m["heights"]),
            "holes": (fv[:, 1], m["holes"]),
            "bump": (fv[:, 2], m["bump"]),
            "total_h": (fv[:, 3], m["total_h"]),
            "max_h": (fv[:, 4], m["max_h"]),
            "min_h": (fv[:, 6], m["min_h"]),
            "total_filled": (fv[:, 7], m["total_filled"]),
        }
        for name in BOARD2D_METRIC_NAMES:
            actual, expected = checks[name]
            exp = expected.astype(np.float32)
            eq = actual == exp
            row_bad = ~eq if eq.ndim == 1 else (~eq).any(axis=-1)
            bad_rows[name] += int(row_bad.sum())
            if actual.size:
                max_abs[name] = max(
                    max_abs[name], float(np.max(np.abs(actual - exp)))
                )
    metrics = {
        name: {
            "bad_rows": int(bad_rows[name]),
            "exact": bool(bad_rows[name] == 0),
            "max_abs_diff": float(max_abs[name]),
        }
        for name in BOARD2D_METRIC_NAMES
    }
    all_exact = bool(
        invalid_nonzero == 0
        and all(rec["exact"] for rec in metrics.values())
        and valid_total > 0
    )
    return {
        "states": n,
        "valid_candidates": int(valid_total),
        "invalid_rows": int(invalid_rows),
        "invalid_rows_nonzero": int(invalid_nonzero),
        "metrics": metrics,
        "all_exact": all_exact,
    }


# ---------------------------------------------------------------------------
# S14 board2d collector
# ---------------------------------------------------------------------------


class Board2DStateCollector:
    """DAgger collector storing afterstate boards, actions, outcomes, source."""

    def __init__(
        self,
        target_states: int,
        topk: int = 6,
        feature_dim: int = 78,
        source_tag: int = 0,
        source_name: str = "teacher",
        log_every: int = 10000,
        moves_np: np.ndarray | None = None,
        off_np: np.ndarray | None = None,
        align_check_every: int = 0,
    ) -> None:
        self.target = int(target_states)
        self.topk = int(topk)
        self.feature_dim = int(feature_dim)
        self.source_tag = int(source_tag)
        self.source_name = str(source_name)
        self.log_every = int(log_every)
        self.align_check_every = int(align_check_every)
        if self.target <= 0:
            raise ValueError(f"target_states must be > 0, got {target_states!r}")
        if self.topk <= 0:
            raise ValueError(f"topk must be > 0, got {topk!r}")
        from tools.s13_beam3 import _engine_action_tables_np

        if moves_np is None or off_np is None:
            moves_np, off_np = _engine_action_tables_np()
        self.moves_np = np.asarray(moves_np, dtype=np.int32)
        self.off_np = np.asarray(off_np, dtype=np.int32)
        self.features = np.empty(
            (self.target, ACTION_DIM, self.feature_dim), dtype=np.float32
        )
        self.valid = np.empty((self.target, ACTION_DIM), dtype=bool)
        self.topk_idx = np.full((self.target, self.topk), -1, dtype=np.int16)
        self.topk_scores = np.full(
            (self.target, self.topk), NEG_INF, dtype=np.float32
        )
        self.teacher_value = np.empty(self.target, dtype=np.float32)
        self.teacher_choice = np.full(self.target, -1, dtype=np.int16)
        self.chosen_action_idx = np.full(self.target, -1, dtype=np.int32)
        self.outcome_z = np.full(self.target, -1.0, dtype=np.float32)
        self.source = np.zeros(self.target, dtype=np.uint8)
        self.boards_packed = np.zeros(
            (self.target, ACTION_DIM, BOARD_BYTES), dtype=np.uint8
        )
        self.count = 0
        self._pending: dict[Any, list[tuple[int, int]]] = {}
        self.decisions_seen = 0
        self.skipped_done = 0
        self.skipped_no_finite = 0
        self.skipped_invalid_chosen = 0
        self.games_ended = 0
        self._started = time.perf_counter()
        self._last_log = 0

    @property
    def done(self) -> bool:
        return self.count >= self.target

    def on_decision(self, record: dict[str, Any]) -> None:
        from tools.s13_beam3 import reconstruct_afterstate_boards

        if self.done:
            self.skipped_done += 1
            return
        self.decisions_seen += 1
        labels = record.get("labels") or {}
        finite = bool(labels.get("finite_mask", False))
        if not finite:
            self.skipped_no_finite += 1
            return
        root_states = np.asarray(record["root_states"], dtype=np.float32)
        if root_states.shape != (ACTION_DIM, self.feature_dim):
            raise ValueError(
                f"root_states shape {root_states.shape} != "
                f"({ACTION_DIM}, {self.feature_dim})"
            )
        valid_arr = np.asarray(record["valid"], dtype=bool).reshape(ACTION_DIM)
        executed = int(record["executed_action_idx"])
        if not (0 <= executed < ACTION_DIM) or not bool(valid_arr[executed]):
            self.skipped_invalid_chosen += 1
            return
        idx = np.asarray(labels["topk_idx"], dtype=np.int16).reshape(-1)
        scores = np.asarray(labels["topk_scores"], dtype=np.float32).reshape(-1)
        if idx.shape != scores.shape or idx.size == 0:
            raise ValueError("malformed teacher label arrays")
        if idx.size > self.topk:
            idx = idx[: self.topk]
            scores = scores[: self.topk]
        present = idx >= 0
        if not bool(present.any()):
            self.skipped_no_finite += 1
            return
        best = int(np.argmax(np.where(present, scores, -np.inf)))
        t_choice = int(labels.get("teacher_choice", -1))
        if t_choice >= 0 and t_choice != int(idx[best]):
            raise ValueError(
                f"teacher_choice {t_choice} != argmax(topk) {int(idx[best])}"
            )
        t_value = float(labels.get("teacher_value", float("nan")))
        if not np.isfinite(t_value) or abs(t_value - float(scores[best])) > 1e-3:
            raise ValueError(
                f"teacher_value {t_value} != max(topk) {float(scores[best])}"
            )
        # Reconstruct post-lock/post-clear afterstate boards (invalid -> zero).
        boards = reconstruct_afterstate_boards(
            record, moves_np=self.moves_np, off_np=self.off_np, binary=True
        )
        if boards.shape != (ACTION_DIM, 20, 10):
            raise ValueError(f"afterstate shape {boards.shape} != (80,20,10)")
        if bool(boards[~valid_arr].any()):
            raise ValueError("invalid candidate rows have non-zero afterstate boards")
        packed = pack_afterstate_bits(boards)  # (80,25)
        i = self.count
        self.features[i] = root_states
        self.valid[i] = valid_arr
        self.topk_idx[i] = -1
        self.topk_scores[i] = NEG_INF
        self.topk_idx[i, : idx.size] = idx
        self.topk_scores[i, : scores.size] = scores
        self.teacher_choice[i] = int(idx[best])
        self.teacher_value[i] = float(scores[best])
        self.chosen_action_idx[i] = executed
        self.outcome_z[i] = -1.0
        self.source[i] = self.source_tag
        self.boards_packed[i] = packed
        game_key = record["game_key"]
        env_side = int(record["env_side"])
        self._pending.setdefault(tuple(game_key), []).append((i, env_side))
        self.count += 1
        if self.count - self._last_log >= self.log_every or self.done:
            elapsed = time.perf_counter() - self._started
            print(
                f"  [COLLECT] {self.count}/{self.target} states | {elapsed:6.1f}s "
                f"(pending games {len(self._pending)})",
                flush=True,
            )
            self._last_log = self.count

    def on_game_end(self, game_key: Any, raw_winner: int | None) -> None:
        self.games_ended += 1
        items = self._pending.pop(tuple(game_key), None)
        if not items:
            return
        if raw_winner is None:
            for row, _side in items:
                self.outcome_z[row] = 0.5
        else:
            winner = int(raw_winner)
            for row, side in items:
                self.outcome_z[row] = 1.0 if int(side) == winner else 0.0

    def validate(self, *, alignment: bool = True) -> dict[str, Any]:
        n = self.count
        if n == 0:
            raise RuntimeError("no S14 board2d states collected")
        if self._pending:
            raise RuntimeError(
                f"{len(self._pending)} games still pending outcome backfill"
            )
        valid = np.ascontiguousarray(self.valid[:n])
        topk_idx = np.ascontiguousarray(self.topk_idx[:n])
        topk_scores = np.ascontiguousarray(self.topk_scores[:n])
        teacher_value = np.ascontiguousarray(self.teacher_value[:n])
        teacher_choice = np.ascontiguousarray(self.teacher_choice[:n])
        outcome_z = np.ascontiguousarray(self.outcome_z[:n])
        chosen = np.ascontiguousarray(self.chosen_action_idx[:n])
        _validate_s13_labels(
            valid=valid,
            topk_idx=topk_idx,
            topk_scores=topk_scores,
            teacher_value=teacher_value,
            teacher_choice=teacher_choice,
            outcome_z=outcome_z,
            chosen_action_idx=chosen,
        )
        packed = np.ascontiguousarray(self.boards_packed[:n])
        if packed.shape != (n, ACTION_DIM, BOARD_BYTES) or packed.dtype != np.uint8:
            raise ValueError(f"boards_packed malformed: {packed.shape} {packed.dtype}")
        if bool(packed[~valid].any()):
            raise ValueError("invalid candidate rows must have zero packed afterstates")
        align = None
        if alignment:
            align = validate_afterstate_alignment(
                self.features[:n], valid, packed
            )
            if not align["all_exact"]:
                raise ValueError(
                    "afterstate board alignment failed: " + json.dumps(align)
                )
        present = topk_idx >= 0
        agree = float(
            np.mean(
                np.asarray(
                    [
                        c in set(row[row >= 0].tolist())
                        for c, row in zip(chosen, topk_idx)
                    ]
                )
            )
        )
        stats: dict[str, Any] = {
            "states": int(n),
            "outcome_counts": {
                "1.0": int(np.sum(outcome_z == 1.0)),
                "0.5": int(np.sum(outcome_z == 0.5)),
                "0.0": int(np.sum(outcome_z == 0.0)),
            },
            "source_counts": {
                str(int(k)): int(np.sum(self.source[:n] == k))
                for k in np.unique(self.source[:n])
            },
            "labels_present_mean": float(present.sum(axis=1).mean()),
            "labels_present_min": int(present.sum(axis=1).min()),
            "labels_present_lt2": int((present.sum(axis=1) < 2).sum()),
            "chosen_in_teacher_topk_rate": agree,
            "decisions_seen": int(self.decisions_seen),
            "skipped_no_finite_teacher": int(self.skipped_no_finite),
            "skipped_invalid_chosen": int(self.skipped_invalid_chosen),
            "skipped_after_target": int(self.skipped_done),
            "games_ended": int(self.games_ended),
            "boards_packed_shape": list(packed.shape),
            "boards_packed_dtype": str(packed.dtype),
        }
        if align is not None:
            stats["afterstate_alignment"] = align
        return stats

    def save(self, out_dir: str | Path, meta: dict[str, Any]) -> dict[str, Any]:
        out = Path(out_dir)
        if out.exists():
            raise FileExistsError(f"refusing to overwrite existing dataset: {out}")
        stats = self.validate(alignment=True)
        out.mkdir(parents=True)
        n = self.count
        np.save(out / "features.npy", np.ascontiguousarray(self.features[:n]))
        np.save(out / "valid.npy", np.ascontiguousarray(self.valid[:n]))
        np.save(out / "topk_idx.npy", np.ascontiguousarray(self.topk_idx[:n]))
        np.save(out / "topk_scores.npy", np.ascontiguousarray(self.topk_scores[:n]))
        np.save(out / "teacher_value.npy", np.ascontiguousarray(self.teacher_value[:n]))
        np.save(out / "teacher_choice.npy", np.ascontiguousarray(self.teacher_choice[:n]))
        np.save(out / "chosen_action_idx.npy", np.ascontiguousarray(self.chosen_action_idx[:n]))
        np.save(out / "outcome_z.npy", np.ascontiguousarray(self.outcome_z[:n]))
        np.save(out / "source.npy", np.ascontiguousarray(self.source[:n]))
        np.save(out / "boards_packed.npy", np.ascontiguousarray(self.boards_packed[:n]))
        full_meta = dict(meta)
        full_meta.update(
            {
                "states": int(n),
                "target_states": int(self.target),
                "topk": int(self.topk),
                "feature_dim": int(self.feature_dim),
                "action_dim": int(ACTION_DIM),
                "schema": "board2d",
                "source_tag": int(self.source_tag),
                "source_name": str(self.source_name),
                "action_layout": (
                    "rows 0:40 current-track actions; rows 40:80 hold/swap-track "
                    "actions; chosen_action_idx = track*40 + action"
                ),
                "afterstate_layout": (
                    "boards_packed (N,80,25) uint8 = np.packbits of binary "
                    "(20,10) post-lock/post-line-clear boards, C-order "
                    "rows then columns, invalid rows all-zero"
                ),
                "teacher_policy": (
                    "softmax over stored top-K locked-teacher action values "
                    "(3-ply beam K1=6,K2=3 max over layer-2 branches)"
                ),
                "teacher_value": "max over stored top-K locked-teacher labels",
                "outcome_z": (
                    "1.0 if owning side won, 0.0 if it lost, 0.5 for draw/"
                    "truncation; backfilled from game-end raw_winner"
                ),
                "validation": stats,
                "outcome_counts": stats["outcome_counts"],
                "source_counts": stats["source_counts"],
                "afterstate_alignment": stats.get("afterstate_alignment"),
            }
        )
        with open(out / "meta.json", "w", encoding="utf-8") as fh:
            json.dump(full_meta, fh, indent=2, sort_keys=True)
            fh.write("\n")
        return full_meta


# ---------------------------------------------------------------------------
# Dataset loading / validation / merge
# ---------------------------------------------------------------------------


def _load_board2d_dataset(
    data_dir: str | Path, *, validate_alignment: bool = False
) -> dict[str, Any]:
    """Load a validated board2d dataset; dead-label rows are filtered/reported."""
    data = Path(data_dir)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    features = np.load(data / "features.npy")
    valid = np.load(data / "valid.npy").astype(bool)
    topk_idx = np.load(data / "topk_idx.npy").astype(np.int32)
    topk_scores = np.load(data / "topk_scores.npy").astype(np.float32)
    teacher_value = np.load(data / "teacher_value.npy").astype(np.float32)
    teacher_choice = np.load(data / "teacher_choice.npy").astype(np.int32)
    outcome_z = np.load(data / "outcome_z.npy").astype(np.float32)
    chosen = np.load(data / "chosen_action_idx.npy").astype(np.int32)
    source = np.load(data / "source.npy").astype(np.uint8)
    boards_packed = np.load(data / "boards_packed.npy")
    n = int(features.shape[0])
    if features.shape != (n, ACTION_DIM, 78):
        raise ValueError(f"unexpected features shape {features.shape}")
    keep = np.isfinite(teacher_value) & (teacher_value > NEG_INF / 2)
    dropped = int(n - int(keep.sum()))
    if not bool(keep.all()):
        features = features[keep]
        valid = valid[keep]
        topk_idx = topk_idx[keep]
        topk_scores = topk_scores[keep]
        teacher_value = teacher_value[keep]
        teacher_choice = teacher_choice[keep]
        outcome_z = outcome_z[keep]
        chosen = chosen[keep]
        source = source[keep]
        boards_packed = boards_packed[keep]
        n = int(features.shape[0])
    for name, arr in (
        ("valid", valid),
        ("topk_idx", topk_idx),
        ("topk_scores", topk_scores),
        ("teacher_value", teacher_value),
        ("teacher_choice", teacher_choice),
        ("outcome_z", outcome_z),
        ("chosen_action_idx", chosen),
        ("source", source),
        ("boards_packed", boards_packed),
    ):
        if arr.shape[0] != n:
            raise ValueError(f"{name} has {arr.shape[0]} rows, expected {n}")
    if boards_packed.shape != (n, ACTION_DIM, BOARD_BYTES) or boards_packed.dtype != np.uint8:
        raise ValueError(
            f"boards_packed shape/dtype {boards_packed.shape}/{boards_packed.dtype} "
            f"expected ({n},{ACTION_DIM},{BOARD_BYTES}) uint8"
        )
    _validate_s13_labels(
        valid=valid,
        topk_idx=topk_idx,
        topk_scores=topk_scores,
        teacher_value=teacher_value,
        teacher_choice=teacher_choice,
        outcome_z=outcome_z,
        chosen_action_idx=chosen,
    )
    # Invalid rows must be all-zero packed boards (chunked).
    for start in range(0, n, 8192):
        stop = min(n, start + 8192)
        v = valid[start:stop]
        if bool(boards_packed[start:stop][~v].any()):
            raise ValueError("invalid candidate rows must have zero afterstate boards")
    alignment = None
    if validate_alignment:
        alignment = validate_afterstate_alignment(features, valid, boards_packed)
        if not alignment["all_exact"]:
            raise ValueError("afterstate alignment failed: " + json.dumps(alignment))
    return {
        "dir": str(data),
        "meta": meta,
        "features": features,
        "valid": valid,
        "topk_idx": topk_idx,
        "topk_scores": topk_scores,
        "teacher_value": teacher_value,
        "teacher_choice": teacher_choice,
        "outcome_z": outcome_z,
        "chosen_action_idx": chosen,
        "source": source,
        "boards_packed": boards_packed,
        "n": int(n),
        "dropped_dead": dropped,
        "alignment": alignment,
    }


def run_validate(args: argparse.Namespace) -> int:
    print("=" * 78)
    print("S14 BOARD2D DATASET VALIDATION")
    print("=" * 78)
    for p in args.data:
        ds = _load_board2d_dataset(p, validate_alignment=True)
        m = ds["meta"]
        valid = ds["valid"]
        present = ds["topk_idx"] >= 0
        oz = ds["outcome_z"]
        src = ds["source"]
        print(f"== {p}")
        print(
            f"  states={ds['n']} schema={m.get('schema')} teacher={m.get('teacher')} "
            f"actor={m.get('actor')} k1={m.get('beam_k1')} k2={m.get('beam_k2')} "
            f"seed={m.get('data_base_seed')} matches={m.get('matches_per_seed')} "
            f"dropped_dead={ds['dropped_dead']}"
        )
        print(
            "  outcomes: "
            + " ".join(
                f"{float(k)}:{int(v)}"
                for k, v in zip(*np.unique(oz, return_counts=True))
            )
            + f" | sources={ {int(k): int(v) for k, v in zip(*np.unique(src, return_counts=True))} }"
            + f" | labels/state mean={present.sum(1).mean():.4f} min={present.sum(1).min()} lt2={(present.sum(1) < 2).sum()}"
            + f" | chosen_in_teacher_topk={float(np.mean([c in set(r[r>=0].tolist()) for c, r in zip(ds['chosen_action_idx'], ds['topk_idx'])])):.4f}"
        )
        a = ds["alignment"]
        print(
            f"  afterstate alignment: valid_candidates={a['valid_candidates']} "
            f"invalid_rows={a['invalid_rows']} invalid_nonzero={a['invalid_rows_nonzero']} "
            f"all_exact={a['all_exact']}"
        )
        for name in BOARD2D_METRIC_NAMES:
            rec = a["metrics"][name]
            print(
                f"    {name:12s} bad_rows={rec['bad_rows']} exact={rec['exact']} "
                f"max_abs_diff={rec['max_abs_diff']:.6g}"
            )
        print("  integrity: chosen valid 100%, labels valid 100%, outcome 100%, boards exact")
    print("VALIDATION_OK")
    return 0


def run_merge(args: argparse.Namespace) -> int:
    """Concatenate validated board2d datasets (order preserved)."""
    inputs = [Path(p) for p in args.inputs]
    if len(inputs) < 2:
        raise SystemExit("--inputs needs at least 2 dataset directories")
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing dataset: {out}")
    for p in inputs:
        if not (p / "meta.json").exists():
            raise SystemExit(f"missing dataset: {p}")
    tags = list(args.source_tags) if args.source_tags else list(range(len(inputs)))
    if len(tags) != len(inputs):
        raise SystemExit("--source-tags must match --inputs length")
    metas = [json.loads((p / "meta.json").read_text(encoding="utf-8")) for p in inputs]
    counts = [int(m.get("states", -1)) for m in metas]
    if any(c <= 0 for c in counts):
        raise SystemExit(f"invalid states in input metas: {counts}")
    total = int(sum(counts))
    feature_dim = int(metas[0].get("feature_dim", 78))
    topk = int(metas[0].get("topk", 6))
    for m in metas[1:]:
        if int(m.get("feature_dim", 78)) != feature_dim:
            raise SystemExit("feature_dim mismatch across inputs")
        if int(m.get("topk", 6)) != topk:
            raise SystemExit("topk mismatch across inputs")
    print("=" * 78)
    print("MERGE S14 BOARD2D DATASETS")
    for p, m, c, tag in zip(inputs, metas, counts, tags):
        print(
            f"  part {p}: states={c} base_seed={m.get('data_base_seed')} "
            f"schema={m.get('schema')} source_tag={tag}"
        )
    print(
        f"  -> {out}: total states={total} topk={topk} feature_dim={feature_dim} "
        f"boards_packed=({total},80,25)"
    )
    print("=" * 78, flush=True)
    features = np.empty((total, ACTION_DIM, feature_dim), dtype=np.float32)
    valid = np.empty((total, ACTION_DIM), dtype=bool)
    topk_idx = np.full((total, topk), -1, dtype=np.int16)
    topk_scores = np.full((total, topk), NEG_INF, dtype=np.float32)
    teacher_value = np.empty(total, dtype=np.float32)
    teacher_choice = np.full(total, -1, dtype=np.int16)
    outcome_z = np.empty(total, dtype=np.float32)
    chosen_action_idx = np.empty(total, dtype=np.int32)
    source = np.empty(total, dtype=np.uint8)
    boards_packed = np.empty((total, ACTION_DIM, BOARD_BYTES), dtype=np.uint8)
    pos = 0
    for idx, (p, tag) in enumerate(zip(inputs, tags)):
        ds = _load_board2d_dataset(p, validate_alignment=False)
        n = ds["n"]
        if n != counts[idx]:
            raise SystemExit(
                f"{p}: loaded {n} rows != meta states {counts[idx]} "
                "(dead-label rows cannot be merged implicitly)"
            )
        sl = slice(pos, pos + n)
        features[sl] = ds["features"]
        valid[sl] = ds["valid"]
        topk_idx[sl] = ds["topk_idx"].astype(np.int16)
        topk_scores[sl] = ds["topk_scores"].astype(np.float32)
        teacher_value[sl] = ds["teacher_value"].astype(np.float32)
        teacher_choice[sl] = ds["teacher_choice"].astype(np.int16)
        outcome_z[sl] = ds["outcome_z"]
        chosen_action_idx[sl] = ds["chosen_action_idx"]
        source[sl] = ds["source"] if ds["source"] is not None else int(tag)
        boards_packed[sl] = ds["boards_packed"]
        pos += n
        del ds
    _validate_s13_labels(
        valid=valid,
        topk_idx=topk_idx,
        topk_scores=topk_scores,
        teacher_value=teacher_value,
        teacher_choice=teacher_choice,
        outcome_z=outcome_z,
        chosen_action_idx=chosen_action_idx,
    )
    align = validate_afterstate_alignment(features, valid, boards_packed)
    if not align["all_exact"]:
        raise SystemExit("merged afterstate alignment failed: " + json.dumps(align))
    out.mkdir(parents=True)
    np.save(out / "features.npy", features)
    np.save(out / "valid.npy", valid)
    np.save(out / "topk_idx.npy", topk_idx)
    np.save(out / "topk_scores.npy", topk_scores)
    np.save(out / "teacher_value.npy", teacher_value)
    np.save(out / "teacher_choice.npy", teacher_choice)
    np.save(out / "outcome_z.npy", outcome_z)
    np.save(out / "chosen_action_idx.npy", chosen_action_idx)
    np.save(out / "source.npy", source)
    np.save(out / "boards_packed.npy", boards_packed)
    merged_meta: dict[str, Any] = {
        "kind": "merged_board2d_states",
        "schema": "board2d",
        "states": int(total),
        "target_states": int(total),
        "topk": int(topk),
        "feature_dim": int(feature_dim),
        "action_dim": int(ACTION_DIM),
        "parts": [str(p) for p in inputs],
        "part_states": [int(c) for c in counts],
        "data_base_seed": int(metas[0].get("data_base_seed", -1)),
        "data_base_seeds": [int(m.get("data_base_seed", -1)) for m in metas],
        "data_seed_step": 103,
        "teacher": str(metas[0].get("teacher", "")),
        "teacher_arch": str(metas[0].get("teacher_arch", "cross78d")),
        "teacher_ply": 3,
        "beam_k1": int(metas[0].get("beam_k1", 6)),
        "beam_k2": int(metas[0].get("beam_k2", 3)),
        "topk": int(topk),
        "source_counts": {
            str(int(k)): int(np.sum(source == k)) for k in np.unique(source)
        },
        "outcome_counts": {
            "1.0": int(np.sum(outcome_z == 1.0)),
            "0.5": int(np.sum(outcome_z == 0.5)),
            "0.0": int(np.sum(outcome_z == 0.0)),
        },
        "action_layout": metas[0].get("action_layout"),
        "afterstate_layout": metas[0].get("afterstate_layout"),
        "afterstate_alignment": align,
        "note": "concatenation of validated board2d datasets in --inputs order",
    }
    with open(out / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(merged_meta, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"[SAVED MERGED DATASET] {out} states={total}")
    print(
        f"  sources={merged_meta['source_counts']} outcomes={merged_meta['outcome_counts']}"
    )
    print(
        f"  afterstate alignment: valid_candidates={align['valid_candidates']} "
        f"all_exact={align['all_exact']}"
    )
    return 0


# ---------------------------------------------------------------------------
# S14 board2d collection (trajectory hook -> S13 games)
# ---------------------------------------------------------------------------


def run_collect(args: argparse.Namespace) -> int:
    from tools import s13_beam3

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing dataset: {out}")
    actor = str(args.actor)
    if actor not in ("teacher", "one_ply"):
        raise SystemExit(f"unsupported actor: {actor!r}")
    if int(args.topk) != 6:
        raise SystemExit("S14 teacher topK labels must be 6")
    if int(args.beam_k1) != 6 or int(args.beam_k2) != 3:
        raise SystemExit("S14 locked teacher is K1=6, K2=3 (3-ply)")
    if bool(args.second_ply_hold):
        raise SystemExit("S14 locked teacher has no second-ply hold")
    source_tag = (
        int(args.source_tag)
        if args.source_tag is not None
        else (0 if actor == "teacher" else 1)
    )
    collector = Board2DStateCollector(
        args.target_states,
        topk=int(args.topk),
        feature_dim=int(args.feature_dim),
        source_tag=source_tag,
        source_name=actor,
        log_every=int(args.log_every),
    )
    print("=" * 78)
    print("DISTILL S14 BOARD2D STATE COLLECTION")
    print(f"Teacher        : {args.teacher} (locked 3-ply K1=6 K2=3 gamma=1.0)")
    print(f"Actor          : {actor} (source_tag={source_tag})")
    print(
        f"Data base seed : {args.seed} (seeds {args.seed} + i*103, "
        f"i=0..{args.matches - 1})"
    )
    print(f"Matches        : {args.matches} seeds x 2 seats = {2 * args.matches} games")
    print(f"Target states  : {args.target_states} (feature_dim={args.feature_dim})")
    print("Afterstates    : boards_packed (N,80,25) uint8 (post-lock/clear)")
    print(f"Output         : {out}")
    print("=" * 78, flush=True)
    t0 = time.perf_counter()
    run_kwargs: dict[str, Any] = {
        "actor": actor,
        "teacher_path": args.teacher,
        "matches": int(args.matches),
        "max_steps": int(args.max_steps),
        "base_seed": int(args.seed),
        "batch_matches": int(args.batch_size),
        "collector": collector,
        "k1": int(args.beam_k1),
        "k2": int(args.beam_k2),
        "gamma": float(args.gamma),
        "second_ply_hold": False,
    }
    sig = inspect.signature(s13_beam3.run_s13_collection)
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if not has_var_kw:
        run_kwargs = {k: v for k, v in run_kwargs.items() if k in sig.parameters}
    runner_info = s13_beam3.run_s13_collection(**run_kwargs)
    meta = {
        "kind": "s14_board2d_states",
        "schema": "board2d",
        "teacher": str(args.teacher),
        "teacher_arch": "cross78d",
        "teacher_ply": 3,
        "actor": actor,
        "source_tag": int(source_tag),
        "source_name": actor,
        "beam_k1": int(args.beam_k1),
        "beam_k2": int(args.beam_k2),
        "topk": int(args.topk),
        "gamma": float(args.gamma),
        "second_ply_hold": False,
        "data_base_seed": int(args.seed),
        "data_seed_step": 103,
        "matches_per_seed": int(args.matches),
        "games": 2 * int(args.matches),
        "max_steps": int(args.max_steps),
        "batch_matches": int(args.batch_size),
        "collector_wall_s": float(time.perf_counter() - t0),
        "state_selection": (
            "all actor decision states with finite locked-teacher labels and a "
            "valid executed action; skipped decisions counted in validation"
        ),
        "runner_info": (
            json.loads(json.dumps(runner_info, default=str))
            if isinstance(runner_info, dict)
            else str(runner_info)
        ),
    }
    saved = collector.save(out, meta)
    v = saved["validation"]
    a = v["afterstate_alignment"]
    print(f"[SAVED DATASET] {out} states={saved['states']}")
    print(
        f"  outcomes: win={v['outcome_counts']['1.0']} "
        f"draw={v['outcome_counts']['0.5']} loss={v['outcome_counts']['0.0']} | "
        f"sources={v['source_counts']} | labels/state mean="
        f"{v['labels_present_mean']:.3f} min={v['labels_present_min']} "
        f"lt2={v['labels_present_lt2']}"
    )
    print(
        f"  integrity: chosen valid 100% | labels valid 100% | outcome 100% | "
        f"afterstate alignment all_exact={a['all_exact']} "
        f"(valid_candidates={a['valid_candidates']}, invalid_nonzero={a['invalid_rows_nonzero']})"
    )
    for name in BOARD2D_METRIC_NAMES:
        rec = a["metrics"][name]
        print(
            f"    {name:12s} exact={rec['exact']} bad_rows={rec['bad_rows']} "
            f"max_abs_diff={rec['max_abs_diff']:.6g}"
        )
    print(
        f"  skipped no_finite={v['skipped_no_finite_teacher']} "
        f"invalid_chosen={v['skipped_invalid_chosen']} "
        f"after_target={v['skipped_after_target']} games_ended={v['games_ended']}"
    )
    print(f"  meta: {out / 'meta.json'}")
    print(f"  wall: {time.perf_counter() - t0:.1f}s")
    return 0


# ---------------------------------------------------------------------------
# S14 board2d training (Phase 1 gate / Phase 2 A / gentle Stage B / Config B)
# ---------------------------------------------------------------------------

from tools.train_mlx_distill import (  # noqa: E402
    _auc_binary,
    _clip_grads,
    _grad_global_norm,
    _lr_at,
    _teacher_policy_arrays,
    _wp_metrics_from_logits,
    _write_stats,
)


def _s14_final_output_path(output: str | Path) -> Path:
    return Path(str(output).replace(".npz", "_final.npz"))


def _build_board2d_from_s12(
    s12_path: str | Path, *, seed: int, use_wp: bool, c1: int | None = None, c2: int | None = None
):
    from src.ai.board2d_model import Board2DCrossActionValueNet

    kwargs: dict[str, Any] = {"seed": int(seed), "use_winprob_head": bool(use_wp)}
    if c1 is not None:
        kwargs["c1"] = int(c1)
    if c2 is not None:
        kwargs["c2"] = int(c2)
    return Board2DCrossActionValueNet.from_s12(s12_path, **kwargs)


def _load_board2d_model(path: str | Path):
    from src.ai.board2d_model import Board2DCrossActionValueNet

    return Board2DCrossActionValueNet.from_npz(path)


def _model_spatial_dims(net) -> dict[str, int]:
    md = getattr(net, "metadata", {}) or {}
    out: dict[str, int] = {}
    for key in ("c1", "c2"):
        if key in md:
            try:
                out[key] = int(md[key])
            except (TypeError, ValueError):
                pass
    if "c1" not in out:
        # Fall back to attribute names if the model exposes them.
        for name in ("c1", "stem_dim", "C1"):
            if hasattr(net, name):
                out["c1"] = int(getattr(net, name))
                break
    if "c2" not in out:
        for name in ("c2", "C2"):
            if hasattr(net, name):
                out["c2"] = int(getattr(net, name))
                break
    return out


def _s14_loss(
    q,
    mask,
    idx,
    tprob,
    tlogp,
    tval,
    *,
    temperature: float,
    delta: float,
    value_weight: float,
    logits=None,
    chosen=None,
    outcome=None,
    wp_weight: float = 0.0,
):
    """KL(teacher topK@T || student masked softmax@T) + Huber (+ BCE)."""
    import mlx.core as mx

    qmask = mx.where(mask, q, mx.array(-1e9, dtype=mx.float32))
    scaled = qmask / temperature
    lse = mx.logsumexp(scaled, axis=-1)
    logp_all = scaled - lse[:, None]
    idx_safe = mx.maximum(idx, 0)
    student_logp = mx.take_along_axis(logp_all, idx_safe, axis=-1)
    valid_k = idx >= 0
    kl = mx.mean(
        mx.sum(mx.where(valid_k, tprob * (tlogp - student_logp), 0.0), axis=-1)
    )
    sv = mx.max(qmask, axis=-1)
    err = sv - tval
    abs_err = mx.abs(err)
    huber = mx.mean(
        mx.where(
            abs_err <= delta,
            0.5 * err * err,
            delta * (abs_err - 0.5 * delta),
        )
    )
    loss = kl + value_weight * huber
    if wp_weight > 0.0 and logits is not None and chosen is not None and outcome is not None:
        chosen_safe = mx.maximum(chosen, 0)
        chosen_logits = mx.take_along_axis(
            logits, chosen_safe[:, None], axis=-1
        )[:, 0]
        bce = mx.mean(
            mx.logaddexp(mx.array(0.0, dtype=mx.float32), chosen_logits)
            - outcome * chosen_logits
        )
        loss = loss + wp_weight * bce
    return loss


def _predict_board2d(
    model: Any,
    ds: dict[str, Any],
    *,
    batch_size: int = 256,
    base_only: bool = False,
    zero_ranges: Sequence[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (Q_total, wp_logits_or_None) for a board2d heldout dataset."""
    import mlx.core as mx

    features = ds["features"]
    boards = ds["boards_packed"]
    valid = ds["valid"]
    n = features.shape[0]
    out_q = np.empty((n, ACTION_DIM), dtype=np.float32)
    out_logits: np.ndarray | None = None
    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        x = np.array(features[start:stop], dtype=np.float32, copy=True)
        if zero_ranges:
            for lo, hi in zero_ranges:
                x[:, :, int(lo):int(hi)] = 0.0
        if base_only:
            q = model.base_values_mlx(mx.array(x))
            logits = None
        else:
            res = model.forward_all_mlx(
                mx.array(x), mx.array(boards[start:stop]), mx.array(valid[start:stop])
            )
            if len(res) == 3:
                q, _delta, logits = res
            elif len(res) == 2:
                q, logits = res
            else:
                raise RuntimeError(f"unexpected forward_all_mlx result: {len(res)}")
        out_q[start:stop] = np.asarray(q, dtype=np.float32)
        if logits is not None:
            arr = np.asarray(logits, dtype=np.float32)
            if arr.shape != (stop - start, ACTION_DIM):
                raise ValueError(
                    f"wp logits shape {arr.shape} != ({stop - start},{ACTION_DIM})"
                )
            if out_logits is None:
                out_logits = np.empty((n, ACTION_DIM), dtype=np.float32)
            out_logits[start:stop] = arr
    return out_q, out_logits


def _board2d_metrics_from_q(
    q: np.ndarray,
    ds: dict[str, Any],
    *,
    temperature: float,
    logits: np.ndarray | None = None,
    huber_delta: float = 10.0,
) -> dict[str, Any]:
    """Top1/top3/KL@T/MAE/RMSE/Huber (+ WP AUC/Brier/BCE) for board2d."""
    tprob_all, tlogp_all = _teacher_policy_arrays(
        ds["topk_idx"], ds["topk_scores"], temperature
    )
    valid = ds["valid"]
    n = q.shape[0]
    qm = np.where(valid, q, -np.inf)
    act = np.argmax(qm, axis=1)
    teacher_choice = ds["teacher_choice"]
    agree = float(np.mean(act == teacher_choice))
    k3 = min(3, ACTION_DIM)
    top3 = np.argpartition(qm, -k3, axis=1)[:, -k3:]
    top3_agree = float(np.mean(np.any(top3 == teacher_choice[:, None], axis=1)))
    # Student masked log-softmax with the same temperature.
    qs = np.where(valid, q, -1e9).astype(np.float64) / float(temperature)
    mxv = np.max(qs, axis=1, keepdims=True)
    lse = np.log(np.sum(np.exp(qs - mxv), axis=1)) + mxv[:, 0]
    logp = qs - lse[:, None]
    idx = np.clip(ds["topk_idx"], 0, ACTION_DIM - 1)
    student_logp = np.take_along_axis(logp, idx, axis=1)
    present = ds["topk_idx"] >= 0
    kl = np.sum(
        np.where(present, tprob_all * (tlogp_all - student_logp), 0.0), axis=1
    )
    sv = np.max(np.where(valid, q, -np.inf), axis=1)
    err = sv - ds["teacher_value"]
    abs_err = np.abs(err)
    metrics: dict[str, Any] = {
        "teacher_top1_agreement": agree,
        "teacher_top3_agreement": top3_agree,
        "policy_kl": float(np.mean(kl)),
        "value_mae": float(np.mean(np.abs(err))),
        "value_rmse": float(np.sqrt(np.mean(err * err))),
        "value_huber_delta10": float(
            np.mean(
                np.where(
                    abs_err <= huber_delta,
                    0.5 * err * err,
                    huber_delta * (abs_err - 0.5 * huber_delta),
                )
            )
        ),
    }
    if (
        logits is not None
        and "chosen_action_idx" in ds
        and "outcome_z" in ds
    ):
        metrics.update(
            _wp_metrics_from_logits(
                logits, ds["chosen_action_idx"], ds["outcome_z"]
            )
        )
    return metrics


def _heldout_board2d_metrics(
    model: Any,
    ds: dict[str, Any],
    *,
    temperature: float,
    batch_size: int = 256,
    base_only: bool = False,
    split_sources: bool = True,
    huber_delta: float = 10.0,
) -> dict[str, Any]:
    q, logits = _predict_board2d(
        model, ds, batch_size=batch_size, base_only=base_only
    )
    metrics = _board2d_metrics_from_q(
        q, ds, temperature=temperature, logits=logits, huber_delta=huber_delta
    )
    source = ds.get("source")
    if split_sources and source is not None:
        for tag in sorted(int(v) for v in np.unique(source)):
            mask = source == tag
            if bool(mask.all()) or not bool(mask.any()):
                continue
            sub: dict[str, Any] = dict(ds)
            sub["features"] = ds["features"][mask]
            sub["valid"] = ds["valid"][mask]
            sub["topk_idx"] = ds["topk_idx"][mask]
            sub["topk_scores"] = ds["topk_scores"][mask]
            sub["teacher_value"] = ds["teacher_value"][mask]
            sub["teacher_choice"] = ds["teacher_choice"][mask]
            sub["boards_packed"] = ds["boards_packed"][mask]
            sub["chosen_action_idx"] = ds["chosen_action_idx"][mask]
            sub["outcome_z"] = ds["outcome_z"][mask]
            sub["n"] = int(mask.sum())
            metrics[f"source{tag}"] = _board2d_metrics_from_q(
                q[mask],
                sub,
                temperature=temperature,
                logits=(logits[mask] if logits is not None else None),
                huber_delta=huber_delta,
            )
    return metrics


def _print_board2d_metrics(tag: str, m: dict[str, Any]) -> None:
    wp = ""
    if "wp_auc" in m:
        auc = m.get("wp_auc")
        auc_s = "n/a" if auc is None else f"{auc:.4f}"
        wp = (
            f" | WP AUC={auc_s} (n={m.get('wp_auc_n')}) "
            f"Brier={m.get('wp_brier', float('nan')):.4f} "
            f"BCE={m.get('wp_bce', float('nan')):.4f}"
        )
    print(
        f"  [{tag}] heldout top1={m['teacher_top1_agreement']:.4f} "
        f"top3={m['teacher_top3_agreement']:.4f} KL={m['policy_kl']:.4f} "
        f"MAE={m['value_mae']:.3f} RMSE={m['value_rmse']:.3f}{wp}",
        flush=True,
    )
    for key in ("source0", "source1"):
        if key in m:
            sub = m[key]
            wp_sub = ""
            if "wp_auc" in sub:
                auc = sub.get("wp_auc")
                auc_s = "n/a" if auc is None else f"{auc:.4f}"
                wp_sub = (
                    f" | WP AUC={auc_s} (n={sub.get('wp_auc_n')}) "
                    f"Brier={sub.get('wp_brier', float('nan')):.4f}"
                )
            print(
                f"    [{tag}/{key}] top1={sub['teacher_top1_agreement']:.4f} "
                f"top3={sub['teacher_top3_agreement']:.4f} "
                f"KL={sub['policy_kl']:.4f} MAE={sub['value_mae']:.3f} "
                f"RMSE={sub['value_rmse']:.3f}{wp_sub}",
                flush=True,
            )


def _ctx_ablation_board2d(
    model: Any,
    ds: dict[str, Any],
    *,
    batch_size: int = 256,
    base_only: bool = False,
) -> dict[str, Any]:
    q_base, _ = _predict_board2d(
        model, ds, batch_size=batch_size, base_only=base_only
    )
    valid = ds["valid"]
    n = int(ds["n"])
    base_act = np.argmax(np.where(valid, q_base, -np.inf), axis=1)
    base_value = np.max(np.where(valid, q_base, -np.inf), axis=1)
    results: dict[str, Any] = {
        "model": "base_only" if base_only else "",
        "heldout": ds["dir"],
        "states": n,
        "heldout_base_seed": int(ds["meta"].get("data_base_seed", -1)),
        "teacher_top1_agreement_baseline": float(
            np.mean(base_act == ds["teacher_choice"])
        ),
        "ablations": {},
    }
    for name, ranges in CTX_ZERO_GROUPS:
        q_abl, _ = _predict_board2d(
            model,
            ds,
            batch_size=batch_size,
            zero_ranges=ranges,
            base_only=base_only,
        )
        act = np.argmax(np.where(valid, q_abl, -np.inf), axis=1)
        flips = act != base_act
        value_abl = np.max(np.where(valid, q_abl, -np.inf), axis=1)
        results["ablations"][name] = {
            "ranges": [list(r) for r in ranges],
            "flip_rate": float(np.mean(flips)),
            "flips": int(np.sum(flips)),
            "teacher_top1_agreement": float(np.mean(act == ds["teacher_choice"])),
            "mean_abs_maxq_change": float(np.mean(np.abs(value_abl - base_value))),
        }
    return results


def _print_ablation_s14(results: dict[str, Any], title: str) -> None:
    n = int(results["states"])
    print(
        f"  [{title}] baseline top1={results['teacher_top1_agreement_baseline']:.4f}",
        flush=True,
    )
    for name, _ in CTX_ZERO_GROUPS:
        rec = results["ablations"][name]
        print(
            f"  [{title}] {name:16s} flip_rate={rec['flip_rate']*100:6.2f}% "
            f"({rec['flips']}/{n}) | top1={rec['teacher_top1_agreement']:.4f} "
            f"| mean|dmaxQ|={rec['mean_abs_maxq_change']:.2f}",
            flush=True,
        )


def _precompute_s12_values(net, features: np.ndarray, *, batch_size: int = 1024) -> np.ndarray:
    import mlx.core as mx

    n = features.shape[0]
    out = np.empty((n, ACTION_DIM), dtype=np.float32)
    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        out[start:stop] = np.asarray(
            net.base_values_mlx(mx.array(features[start:stop])), dtype=np.float32
        )
    return out


def _s12_base_arrays(path: str | Path) -> list[np.ndarray]:
    with np.load(str(path), allow_pickle=False) as z:
        return [np.asarray(z[f"weight_{i}"], dtype=np.float32) for i in range(8)]


def _current_base_arrays(net) -> list[np.ndarray]:
    base = getattr(net, "base", None)
    if base is not None and hasattr(base, "_base_weights_numpy"):
        return [np.asarray(a, dtype=np.float32) for a in base._base_weights_numpy()]
    if hasattr(net, "base_weights_numpy"):
        arrs = [np.asarray(a, dtype=np.float32) for a in net.base_weights_numpy()]
        if len(arrs) == 8:
            return arrs
    if hasattr(net, "base_layers"):
        arrs = []
        for layer in net.base_layers.layers:
            arrs.append(np.asarray(layer.weight, dtype=np.float32))
            arrs.append(np.asarray(layer.bias, dtype=np.float32))
        return arrs
    raise RuntimeError("cannot extract S12 base weights from model for drift")


def _base_drift_vs_ref(net, ref_arrays: list[np.ndarray]) -> dict[str, float]:
    cur = _current_base_arrays(net)
    if len(cur) != len(ref_arrays):
        raise RuntimeError(
            f"base array count mismatch: {len(cur)} vs {len(ref_arrays)}"
        )
    max_abs = 0.0
    sq = 0.0
    ref_sq = 0.0
    for cur_a, ref_a in zip(cur, ref_arrays):
        r = np.asarray(ref_a, dtype=np.float64)
        c = np.asarray(cur_a, dtype=np.float64)
        if r.shape != c.shape and r.ndim == 2 and r.shape == c.shape[::-1]:
            c = c.T
        if r.shape != c.shape:
            raise RuntimeError(
                f"base weight shape mismatch for drift: ref {r.shape} vs cur {c.shape}"
            )
        d = c - r
        max_abs = max(max_abs, float(np.max(np.abs(d))))
        sq += float(np.sum(d * d))
        ref_sq += float(np.sum(r * r))
    return {
        "max_abs": float(max_abs),
        "rel_fro": float((sq / ref_sq) ** 0.5) if ref_sq > 0 else 0.0,
        "delta_l2": float(sq ** 0.5),
        "ref_l2": float(ref_sq ** 0.5),
    }


def _train_spatial_stage(
    net,
    ds: dict[str, Any],
    base_vals: np.ndarray,
    heldout: dict[str, Any] | None,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    lr_min: float,
    weight_decay: float,
    grad_clip: float,
    seed: int,
    policy_temp: float,
    huber_delta: float,
    value_weight: float,
    wp_weight: float,
    tag: str,
) -> list[dict[str, Any]]:
    """Stage A: train only the board2d spatial tower (S12 base+branch frozen)."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    n = ds["n"]
    features = ds["features"]
    boards = ds["boards_packed"]
    valid = ds["valid"]
    topk_idx = ds["topk_idx"]
    teacher_value = ds["teacher_value"]
    chosen_all = ds["chosen_action_idx"]
    outcome_all = ds["outcome_z"]
    tprob_np, tlogp_np = _teacher_policy_arrays(
        topk_idx, ds["topk_scores"], policy_temp
    )
    spatial = net.spatial
    opt = optim.AdamW(learning_rate=float(lr), weight_decay=float(weight_decay))
    np_rng = np.random.default_rng(int(seed))
    steps_per_epoch = int(math.ceil(n / int(batch_size)))
    total_steps = steps_per_epoch * int(epochs)
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    delta = float(huber_delta)
    weight = float(value_weight)
    clip = float(grad_clip)

    def loss_fn(spatial_obj, x, packed, mask, idx, tprob, tlogp, tval, bval, chosen, outcome):
        res = spatial_obj.forward_all(x, packed, mask)
        if len(res) == 3:
            total_res, _delta, logits = res
        elif len(res) == 2:
            total_res, logits = res
        else:
            raise RuntimeError(f"unexpected spatial.forward_all result: {len(res)}")
        q = bval + total_res
        return _s14_loss(
            q, mask, idx, tprob, tlogp, tval,
            temperature=policy_temp, delta=delta, value_weight=weight,
            logits=logits, chosen=chosen, outcome=outcome, wp_weight=wp_weight,
        )

    value_and_grad = nn.value_and_grad(spatial, loss_fn)

    for epoch in range(1, int(epochs) + 1):
        perm = np_rng.permutation(n)
        ep_loss = 0.0
        steps = 0
        lr_values: list[float] = []
        pre_norms: list[float] = []
        post_norms: list[float] = []
        t_ep = time.perf_counter()
        for start in range(0, n, int(batch_size)):
            sel = perm[start:start + int(batch_size)]
            step = (epoch - 1) * steps_per_epoch + steps
            cur_lr = _lr_at(step, total_steps, float(lr), float(lr_min), "cosine")
            opt.learning_rate = mx.array(cur_lr, dtype=mx.float32)
            lr_values.append(cur_lr)
            x = mx.array(features[sel])
            packed = mx.array(boards[sel])
            mask = mx.array(valid[sel])
            idx = mx.array(topk_idx[sel].astype(np.int32))
            tprob = mx.array(tprob_np[sel])
            tlogp = mx.array(tlogp_np[sel])
            tval = mx.array(teacher_value[sel])
            bval = mx.array(base_vals[sel])
            chosen = mx.array(chosen_all[sel].astype(np.int32))
            outcome = mx.array(outcome_all[sel].astype(np.float32))
            loss, grads = value_and_grad(
                spatial, x, packed, mask, idx, tprob, tlogp, tval, bval,
                chosen, outcome,
            )
            if clip > 0.0:
                grads, pre_norm = _clip_grads(grads, clip)
                post_norm = min(pre_norm, clip)
            else:
                pre_norm = _grad_global_norm(grads)
                post_norm = pre_norm
            pre_norms.append(pre_norm)
            post_norms.append(post_norm)
            opt.update(spatial, grads)
            mx.eval(spatial.parameters(), opt.state, loss)
            ep_loss += float(np.asarray(loss))
            steps += 1
        rec: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": ep_loss / max(1, steps),
            "epoch_s": time.perf_counter() - t_ep,
            "lr_first": lr_values[0],
            "lr_last": lr_values[-1],
            "grad_norm_pre_mean": float(np.mean(pre_norms)) if pre_norms else 0.0,
            "grad_norm_pre_max": float(np.max(pre_norms)) if pre_norms else 0.0,
            "grad_norm_post_mean": float(np.mean(post_norms)) if post_norms else 0.0,
            "grad_norm_post_max": float(np.max(post_norms)) if post_norms else 0.0,
            "grad_clip": clip,
            "base_drift_max_abs": 0.0,
            "base_drift_rel_fro": 0.0,
        }
        if heldout is not None:
            rec.update(
                _heldout_board2d_metrics(
                    net,
                    heldout,
                    temperature=policy_temp,
                    batch_size=int(batch_size),
                    huber_delta=huber_delta,
                )
            )
        history.append(rec)
        wall = time.perf_counter() - started
        extra = ""
        if heldout is not None:
            extra = (
                f" | heldout top1={rec['teacher_top1_agreement']:.4f} "
                f"top3={rec['teacher_top3_agreement']:.4f} "
                f"KL={rec['policy_kl']:.4f} MAE={rec['value_mae']:.3f}"
            )
            if "wp_auc" in rec:
                auc = rec["wp_auc"]
                extra += (
                    f" WP_AUC={'n/a' if auc is None else f'{auc:.4f}'} "
                    f"WP_Brier={rec['wp_brier']:.4f}"
                )
        print(
            f"  [{tag}] epoch {epoch:3d}/{epochs} "
            f"lr={lr_values[0]:.2e}->{lr_values[-1]:.2e} "
            f"loss={rec['train_loss']:.5f} "
            f"grad_pre={rec['grad_norm_pre_mean']:.2f}/{rec['grad_norm_pre_max']:.1f} "
            f"grad_post={rec['grad_norm_post_mean']:.2f}/{rec['grad_norm_post_max']:.2f} "
            f"({rec['epoch_s']:.1f}s, wall {wall:.1f}s){extra}",
            flush=True,
        )
    return history


def _train_full_stage(
    net,
    ds: dict[str, Any],
    heldout: dict[str, Any] | None,
    ref_base_arrays: list[np.ndarray],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    lr_min: float,
    weight_decay: float,
    grad_clip: float,
    seed: int,
    policy_temp: float,
    huber_delta: float,
    value_weight: float,
    wp_weight: float,
    tag: str,
) -> list[dict[str, Any]]:
    """Gentle Stage B: full-model joint fine-tune (all params)."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    n = ds["n"]
    features = ds["features"]
    boards = ds["boards_packed"]
    valid = ds["valid"]
    topk_idx = ds["topk_idx"]
    teacher_value = ds["teacher_value"]
    chosen_all = ds["chosen_action_idx"]
    outcome_all = ds["outcome_z"]
    tprob_np, tlogp_np = _teacher_policy_arrays(
        topk_idx, ds["topk_scores"], policy_temp
    )
    opt = optim.AdamW(learning_rate=float(lr), weight_decay=float(weight_decay))
    np_rng = np.random.default_rng(int(seed))
    steps_per_epoch = int(math.ceil(n / int(batch_size)))
    total_steps = steps_per_epoch * int(epochs)
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    delta = float(huber_delta)
    weight = float(value_weight)
    clip = float(grad_clip)

    def loss_fn(model, x, packed, mask, idx, tprob, tlogp, tval, chosen, outcome):
        res = model.forward_all_mlx(x, packed, mask)
        if len(res) == 3:
            q, _delta, logits = res
        elif len(res) == 2:
            q, logits = res
        else:
            raise RuntimeError(f"unexpected forward_all_mlx result: {len(res)}")
        return _s14_loss(
            q, mask, idx, tprob, tlogp, tval,
            temperature=policy_temp, delta=delta, value_weight=weight,
            logits=logits, chosen=chosen, outcome=outcome, wp_weight=wp_weight,
        )

    value_and_grad = nn.value_and_grad(net, loss_fn)

    for epoch in range(1, int(epochs) + 1):
        perm = np_rng.permutation(n)
        ep_loss = 0.0
        steps = 0
        lr_values: list[float] = []
        pre_norms: list[float] = []
        post_norms: list[float] = []
        t_ep = time.perf_counter()
        for start in range(0, n, int(batch_size)):
            sel = perm[start:start + int(batch_size)]
            step = (epoch - 1) * steps_per_epoch + steps
            cur_lr = _lr_at(step, total_steps, float(lr), float(lr_min), "cosine")
            opt.learning_rate = mx.array(cur_lr, dtype=mx.float32)
            lr_values.append(cur_lr)
            x = mx.array(features[sel])
            packed = mx.array(boards[sel])
            mask = mx.array(valid[sel])
            idx = mx.array(topk_idx[sel].astype(np.int32))
            tprob = mx.array(tprob_np[sel])
            tlogp = mx.array(tlogp_np[sel])
            tval = mx.array(teacher_value[sel])
            chosen = mx.array(chosen_all[sel].astype(np.int32))
            outcome = mx.array(outcome_all[sel].astype(np.float32))
            loss, grads = value_and_grad(
                net, x, packed, mask, idx, tprob, tlogp, tval, chosen, outcome
            )
            if clip > 0.0:
                grads, pre_norm = _clip_grads(grads, clip)
                post_norm = min(pre_norm, clip)
            else:
                pre_norm = _grad_global_norm(grads)
                post_norm = pre_norm
            pre_norms.append(pre_norm)
            post_norms.append(post_norm)
            opt.update(net, grads)
            mx.eval(net.parameters(), opt.state, loss)
            ep_loss += float(np.asarray(loss))
            steps += 1
        drift = _base_drift_vs_ref(net, ref_base_arrays)
        rec: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": ep_loss / max(1, steps),
            "epoch_s": time.perf_counter() - t_ep,
            "lr_first": lr_values[0],
            "lr_last": lr_values[-1],
            "grad_norm_pre_mean": float(np.mean(pre_norms)) if pre_norms else 0.0,
            "grad_norm_pre_max": float(np.max(pre_norms)) if pre_norms else 0.0,
            "grad_norm_post_mean": float(np.mean(post_norms)) if post_norms else 0.0,
            "grad_norm_post_max": float(np.max(post_norms)) if post_norms else 0.0,
            "grad_clip": clip,
            "base_drift_max_abs": drift["max_abs"],
            "base_drift_rel_fro": drift["rel_fro"],
        }
        if heldout is not None:
            rec.update(
                _heldout_board2d_metrics(
                    net,
                    heldout,
                    temperature=policy_temp,
                    batch_size=int(batch_size),
                    huber_delta=huber_delta,
                )
            )
        history.append(rec)
        wall = time.perf_counter() - started
        extra = ""
        if heldout is not None:
            extra = (
                f" | heldout top1={rec['teacher_top1_agreement']:.4f} "
                f"top3={rec['teacher_top3_agreement']:.4f} "
                f"KL={rec['policy_kl']:.4f} MAE={rec['value_mae']:.3f}"
            )
            if "wp_auc" in rec:
                auc = rec["wp_auc"]
                extra += (
                    f" WP_AUC={'n/a' if auc is None else f'{auc:.4f}'} "
                    f"WP_Brier={rec['wp_brier']:.4f}"
                )
        print(
            f"  [{tag}] epoch {epoch:3d}/{epochs} "
            f"lr={lr_values[0]:.2e}->{lr_values[-1]:.2e} "
            f"loss={rec['train_loss']:.5f} "
            f"grad_pre={rec['grad_norm_pre_mean']:.2f}/{rec['grad_norm_pre_max']:.1f} "
            f"grad_post={rec['grad_norm_post_mean']:.2f}/{rec['grad_norm_post_max']:.2f} "
            f"drift={rec['base_drift_max_abs']:.6g}/{rec['base_drift_rel_fro']:.6g} "
            f"({rec['epoch_s']:.1f}s, wall {wall:.1f}s){extra}",
            flush=True,
        )
    return history


def _s14_data_fields(ds: dict[str, Any]) -> dict[str, Any]:
    meta = ds["meta"]
    return {
        "teacher": str(meta.get("teacher", "")),
        "teacher_arch": str(meta.get("teacher_arch", "cross78d")),
        "teacher_ply": int(meta.get("teacher_ply", 3)),
        "teacher_topk": int(meta.get("topk", 6)),
        "beam_k1": int(meta.get("beam_k1", 6)),
        "beam_k2": int(meta.get("beam_k2", 3)),
        "data_schema": str(meta.get("schema", "board2d")),
        "data_dir": ds["dir"],
        "data_states": int(ds["n"]),
        "data_base_seed": int(meta.get("data_base_seed", -1)),
        "data_seed_step": int(meta.get("data_seed_step", 103)),
        "data_source_counts": str(meta.get("source_counts") or {}),
    }


def run_train(args: argparse.Namespace) -> int:
    stage_b = bool(args.stage_b)
    use_wp = bool(args.use_winprob_head)
    wp_weight = float(args.wp_weight)
    if wp_weight < 0.0:
        raise SystemExit("--wp-weight must be >= 0")
    if use_wp and wp_weight <= 0.0:
        raise SystemExit("--use-winprob-head requires --wp-weight > 0")
    if wp_weight > 0.0 and not use_wp:
        raise SystemExit("--wp-weight > 0 requires --use-winprob-head")
    output = Path(args.output)
    final_path = (
        Path(args.final_output) if args.final_output else _s14_final_output_path(output)
    )
    for label, path in (("--output", output), ("final", final_path)):
        if path.exists():
            raise SystemExit(f"refusing to overwrite existing {label}: {path}")
    if args.stats_json and Path(args.stats_json).exists():
        raise SystemExit(f"refusing to overwrite --stats-json: {args.stats_json}")
    if int(args.batch_size) < 1:
        raise SystemExit("--batch-size must be >= 1")
    if int(args.epochs) < 1:
        raise SystemExit("--epochs must be >= 1")
    if stage_b:
        if not args.init_model:
            raise SystemExit("--stage-b requires --init-model (Stage A checkpoint)")
        if not Path(args.init_model).exists():
            raise SystemExit(f"--init-model not found: {args.init_model}")
        if float(args.stage_b_lr) <= 0 or float(args.stage_b_lr_min) < 0:
            raise SystemExit("invalid Stage B learning rates")
    ds = _load_board2d_dataset(args.data, validate_alignment=False)
    heldout = (
        _load_board2d_dataset(args.heldout, validate_alignment=False)
        if args.heldout
        else None
    )
    policy_temp = float(args.policy_temp)
    huber_delta = float(args.huber_delta)
    value_weight = float(args.value_weight)
    t0 = time.perf_counter()
    ref_base = _s12_base_arrays(args.s12)

    print("=" * 78)
    print("S14 BOARD2D DISTILLATION (Route A board2d_cross78d)")
    print(
        f"Data           : {ds['dir']} states={ds['n']} topk={ds['meta'].get('topk')} "
        f"features=78D schema={ds['meta'].get('schema')} "
        f"sources={ds['meta'].get('source_counts')} dropped_dead={ds['dropped_dead']}"
    )
    print(
        f"Teacher labels : {ds['meta'].get('teacher')} arch={ds['meta'].get('teacher_arch')} "
        f"ply={ds['meta'].get('teacher_ply', 3)} topk={ds['meta'].get('topk')} "
        f"K1={ds['meta'].get('beam_k1', 6)} K2={ds['meta'].get('beam_k2', 3)}"
    )
    print(f"Data seeds     : base={ds['meta'].get('data_base_seed')} (distinct from eval seeds)")

    if not stage_b:
        if args.init_model:
            net = _load_board2d_model(args.init_model)
            init_desc = f"from_npz({args.init_model})"
            init_kind = "from_npz"
        else:
            net = _build_board2d_from_s12(
                args.s12,
                seed=int(args.seed),
                use_wp=use_wp,
                c1=args.c1,
                c2=args.c2,
            )
            init_desc = (
                f"from_s12({args.s12}, seed={args.seed}, "
                f"c1={args.c1}, c2={args.c2}, use_winprob_head={use_wp})"
            )
            init_kind = "from_s12"
        has_wp = bool(getattr(net, "use_winprob_head", False))
        if use_wp and not has_wp:
            raise SystemExit("--use-winprob-head requested but model has no wp head")
        if not use_wp and has_wp:
            raise SystemExit("model has a wp head; pass --use-winprob-head and --wp-weight")
        cols = _model_spatial_dims(net)
        print(f"Init           : {init_desc} arch={getattr(net, 'arch', '?')} dims={cols}")
        print(
            f"Stage A        : spatial tower only (S12 base+branch frozen), "
            f"AdamW lr={args.lr}->{args.lr_min} wd={args.weight_decay} "
            f"clip={args.grad_clip} epochs={args.epochs} batch={args.batch_size}"
        )
        print(
            f"Loss           : KL(teacher topK@T={policy_temp} || student masked "
            f"softmax@T={policy_temp}) + {value_weight} * Huber(delta={huber_delta})"
            + (
                f" + {wp_weight} * BCE(sigmoid(logit_wp(s,a_chosen)), outcome_z)"
                if has_wp
                else ""
            )
        )
        print(f"Output final   : {final_path}")
        print("=" * 78, flush=True)
        counts = net.parameter_counts()
        print(
            f"  [model] params base={counts.get('base')} spatial={counts.get('spatial')} "
            f"total={counts.get('total')}",
            flush=True,
        )
        base_vals = _precompute_s12_values(net, ds["features"], batch_size=1024)
        print(
            f"  [base] precomputed S12 Q for {ds['n']} states in "
            f"{time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        heldout_init = heldout_base = ablation_init = ablation_base = None
        if heldout is not None:
            heldout_init = _heldout_board2d_metrics(
                net, heldout, temperature=policy_temp,
                batch_size=int(args.batch_size), huber_delta=huber_delta,
            )
            _print_board2d_metrics("Init", heldout_init)
            ablation_init = _ctx_ablation_board2d(
                net, heldout, batch_size=int(args.batch_size)
            )
            _print_ablation_s14(ablation_init, "Init")
            heldout_base = _heldout_board2d_metrics(
                net, heldout, temperature=policy_temp,
                batch_size=int(args.batch_size), base_only=True,
                huber_delta=huber_delta,
            )
            _print_board2d_metrics("BaseOnly", heldout_base)
            ablation_base = _ctx_ablation_board2d(
                net, heldout, batch_size=int(args.batch_size), base_only=True
            )
        history = _train_spatial_stage(
            net,
            ds,
            base_vals,
            heldout,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            lr_min=float(args.lr_min),
            weight_decay=float(args.weight_decay),
            grad_clip=float(args.grad_clip),
            seed=int(args.seed),
            policy_temp=policy_temp,
            huber_delta=huber_delta,
            value_weight=value_weight,
            wp_weight=wp_weight if has_wp else 0.0,
            tag="StageA",
        )
        wall = time.perf_counter() - t0
        metrics_final = None
        ablation_final = None
        if heldout is not None:
            metrics_final = _heldout_board2d_metrics(
                net, heldout, temperature=policy_temp,
                batch_size=int(args.batch_size), split_sources=True,
                huber_delta=huber_delta,
            )
            _print_board2d_metrics("StageA", metrics_final)
            ablation_final = _ctx_ablation_board2d(
                net, heldout, batch_size=int(args.batch_size)
            )
            _print_ablation_s14(ablation_final, "StageA")
        drift = _base_drift_vs_ref(net, ref_base)
        print(
            f"  [StageA] base drift vs S12: max|dW|={drift['max_abs']:.6g} "
            f"relFro={drift['rel_fro']:.6g}",
            flush=True,
        )
        counts = net.parameter_counts()
        metadata = {
            "final": True,
            "method": "board2d_cross78d_spatial_stageA"
            + ("_winprob_head" if has_wp else ""),
            "stage": "A",
            "distill_seed": int(args.seed),
            "arch": str(getattr(net, "arch", "board2d_cross78d")),
            "init_kind": init_kind,
            "init_model": str(args.init_model) if args.init_model else str(args.s12),
            "c1": cols.get("c1"),
            "c2": cols.get("c2"),
            "use_winprob_head": has_wp,
            "wp_weight": wp_weight,
            "policy_temperature": policy_temp,
            "huber_delta": huber_delta,
            "value_weight": value_weight,
            "loss": (
                "KL(teacher_topK@T || student_masked_softmax@T) + value_weight * "
                "Huber(max_valid_Q - teacher_value)"
                + (
                    f" + {wp_weight} * BCE(sigmoid(logit_wp(s,a_chosen)), outcome_z)"
                    if has_wp
                    else ""
                )
            ),
            "optimizer": "AdamW",
            "learning_rate": float(args.lr),
            "lr_min": float(args.lr_min),
            "weight_decay": float(args.weight_decay),
            "lr_schedule": "cosine",
            "grad_clip": float(args.grad_clip),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "freeze_base": True,
            "trainable": "spatial tower only; S12 base+branch bit-identical",
            "base_drift_reference": str(args.s12),
            "base_drift_max_abs": drift["max_abs"],
            "base_drift_rel_fro": drift["rel_fro"],
            "params_base": int(counts.get("base", 0)),
            "params_spatial": int(counts.get("spatial", 0)),
            "params_total": int(counts.get("total", 0)),
            "final_train_loss": float(history[-1]["train_loss"]) if history else None,
            "train_wall_s": float(wall),
            "no_saved_best": True,
            "wp_auc_note": (
                "AUC over outcome_z in {0,1} (draws z=0.5 excluded); "
                "Brier/BCE use all rows"
            ),
            **_s14_data_fields(ds),
        }
        net.save_npz(final_path, metadata=metadata)
        print(f"  [SAVED FINAL] -> {final_path}", flush=True)
        print(f"  wall: {wall:.1f}s", flush=True)
        if args.stats_json:
            payload = {
                "kind": "s14_board2d_stageA_distillation",
                "metadata": metadata,
                "history": history,
                "heldout_init": heldout_init,
                "heldout_base": heldout_base,
                "heldout_final": metrics_final,
                "ctx_ablation_init": ablation_init,
                "ctx_ablation_base": ablation_base,
                "ctx_ablation_final": ablation_final,
                "base_drift": {"reference": str(args.s12), "final": drift},
                "init": {
                    "init_kind": init_kind,
                    "init_model": str(args.init_model) if args.init_model else str(args.s12),
                    "arch": str(getattr(net, "arch", "board2d_cross78d")),
                    "use_winprob_head": has_wp,
                    "seed": int(args.seed),
                },
            }
            _write_stats(args.stats_json, payload)
        return 0

    # ---------------- Gentle Stage B (full-model joint fine-tune) ----------------
    net = _load_board2d_model(args.init_model)
    has_wp = bool(getattr(net, "use_winprob_head", False))
    if use_wp and not has_wp:
        raise SystemExit("--use-winprob-head requested but model has no wp head")
    if not use_wp and has_wp:
        raise SystemExit("model has a wp head; pass --use-winprob-head and --wp-weight")
    cols = _model_spatial_dims(net)
    print(
        f"Init           : from_npz({args.init_model}) arch={getattr(net, 'arch', '?')} "
        f"dims={cols} wp_head={has_wp}"
    )
    print(
        f"Stage B        : full model (S12 base+branch + spatial) joint fine-tune, "
        f"AdamW lr={args.stage_b_lr}->{args.stage_b_lr_min} wd={args.weight_decay} "
        f"clip={args.grad_clip} epochs={args.stage_b_epochs} batch={args.batch_size}"
    )
    print(
        f"Loss           : KL(teacher topK@T={policy_temp} || student masked "
        f"softmax@T={policy_temp}) + {value_weight} * Huber(delta={huber_delta})"
        + (
            f" + {wp_weight} * BCE(sigmoid(logit_wp(s,a_chosen)), outcome_z)"
            if has_wp
            else ""
        )
    )
    print(f"Output final   : {final_path}")
    print("=" * 78, flush=True)
    counts = net.parameter_counts()
    print(
        f"  [model] params base={counts.get('base')} spatial={counts.get('spatial')} "
        f"total={counts.get('total')}",
        flush=True,
    )
    drift_start = _base_drift_vs_ref(net, ref_base)
    print(
        f"  [StageB] start base drift vs S12: max|dW|={drift_start['max_abs']:.6g} "
        f"relFro={drift_start['rel_fro']:.6g}",
        flush=True,
    )
    heldout_init = ablation_init = None
    if heldout is not None:
        heldout_init = _heldout_board2d_metrics(
            net, heldout, temperature=policy_temp, batch_size=int(args.batch_size),
            huber_delta=huber_delta,
        )
        _print_board2d_metrics("Init(StageA)", heldout_init)
        ablation_init = _ctx_ablation_board2d(
            net, heldout, batch_size=int(args.batch_size)
        )
        _print_ablation_s14(ablation_init, "Init(StageA)")
    history = _train_full_stage(
        net,
        ds,
        heldout,
        ref_base,
        epochs=int(args.stage_b_epochs),
        batch_size=int(args.batch_size),
        lr=float(args.stage_b_lr),
        lr_min=float(args.stage_b_lr_min),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        seed=int(args.seed),
        policy_temp=policy_temp,
        huber_delta=huber_delta,
        value_weight=value_weight,
        wp_weight=wp_weight if has_wp else 0.0,
        tag="StageB",
    )
    wall = time.perf_counter() - t0
    drift = _base_drift_vs_ref(net, ref_base)
    drift_ok = bool(drift["rel_fro"] < 0.015)
    metrics_final = ablation_final = None
    if heldout is not None:
        metrics_final = _heldout_board2d_metrics(
            net, heldout, temperature=policy_temp, batch_size=int(args.batch_size),
            split_sources=True, huber_delta=huber_delta,
        )
        _print_board2d_metrics("StageB", metrics_final)
        ablation_final = _ctx_ablation_board2d(
            net, heldout, batch_size=int(args.batch_size)
        )
        _print_ablation_s14(ablation_final, "StageB")
    print(
        f"  [StageB] base drift vs S12: max|dW|={drift['max_abs']:.6g} "
        f"relFro={drift['rel_fro']:.6g} (<1.5% requirement: "
        f"{'PASS' if drift_ok else 'FAIL'})",
        flush=True,
    )
    counts = net.parameter_counts()
    metadata = {
        "final": True,
        "method": "board2d_cross78d_gentle_stageB"
        + ("_winprob_head" if has_wp else ""),
        "stage": "B",
        "distill_seed": int(args.seed),
        "arch": str(getattr(net, "arch", "board2d_cross78d")),
        "init_kind": "from_npz",
        "init_model": str(args.init_model),
        "c1": cols.get("c1"),
        "c2": cols.get("c2"),
        "use_winprob_head": has_wp,
        "wp_weight": wp_weight,
        "policy_temperature": policy_temp,
        "huber_delta": huber_delta,
        "value_weight": value_weight,
        "loss": (
            "KL(teacher_topK@T || student_masked_softmax@T) + value_weight * "
            "Huber(max_valid_Q - teacher_value)"
            + (
                f" + {wp_weight} * BCE(sigmoid(logit_wp(s,a_chosen)), outcome_z)"
                if has_wp
                else ""
            )
        ),
        "optimizer": "AdamW",
        "learning_rate": float(args.stage_b_lr),
        "lr_min": float(args.stage_b_lr_min),
        "weight_decay": float(args.weight_decay),
        "lr_schedule": "cosine",
        "grad_clip": float(args.grad_clip),
        "epochs": int(args.stage_b_epochs),
        "batch_size": int(args.batch_size),
        "freeze_base": False,
        "trainable": "full model: S12 base+branch + spatial tower",
        "base_drift_reference": str(args.s12),
        "base_drift_max_abs": drift["max_abs"],
        "base_drift_rel_fro": drift["rel_fro"],
        "base_drift_requirement_rel_fro": 0.015,
        "base_drift_pass": drift_ok,
        "params_base": int(counts.get("base", 0)),
        "params_spatial": int(counts.get("spatial", 0)),
        "params_total": int(counts.get("total", 0)),
        "final_train_loss": float(history[-1]["train_loss"]) if history else None,
        "train_wall_s": float(wall),
        "no_saved_best": True,
        **_s14_data_fields(ds),
    }
    if has_wp:
        metadata["wp_auc_note"] = (
            "AUC over outcome_z in {0,1} (draws z=0.5 excluded); "
            "Brier/BCE use all rows"
        )
    net.save_npz(final_path, metadata=metadata)
    print(f"  [SAVED FINAL] -> {final_path}", flush=True)
    print(f"  wall: {wall:.1f}s", flush=True)
    if args.stats_json:
        payload = {
            "kind": "s14_board2d_gentle_stageB",
            "metadata": metadata,
            "history": history,
            "heldout_init": heldout_init,
            "heldout_final": metrics_final,
            "ctx_ablation_init": ablation_init,
            "ctx_ablation_final": ablation_final,
            "base_drift": {
                "reference": str(args.s12),
                "start": drift_start,
                "final": drift,
                "rel_fro_requirement": 0.015,
                "pass": drift_ok,
            },
            "init": {
                "init_kind": "from_npz",
                "init_model": str(args.init_model),
                "arch": str(getattr(net, "arch", "board2d_cross78d")),
                "use_winprob_head": has_wp,
                "seed": int(args.seed),
            },
        }
        _write_stats(args.stats_json, payload)
    return 0


def run_ablate(args: argparse.Namespace) -> int:
    model = _load_board2d_model(args.model)
    ds = _load_board2d_dataset(args.heldout, validate_alignment=False)
    results = _ctx_ablation_board2d(model, ds, batch_size=args.batch_size)
    results["model"] = str(args.model)
    results["arch"] = str(getattr(model, "arch", "?"))
    overall = _heldout_board2d_metrics(
        model,
        ds,
        temperature=float(args.policy_temp),
        batch_size=args.batch_size,
        split_sources=True,
        huber_delta=float(args.huber_delta),
    )
    results["heldout_metrics"] = overall
    wp_metrics = None
    if "wp_auc" in overall:
        wp_metrics = {
            k: overall[k]
            for k in (
                "wp_auc", "wp_auc_n", "wp_auc_draws_excluded", "wp_brier",
                "wp_bce", "wp_prob_mean", "wp_logit_mean", "wp_outcome_mean",
            )
            if k in overall
        }
        results["wp_metrics"] = wp_metrics
    n = int(results["states"])
    print("=" * 76)
    print("CTX-ZERO ABLATION (board2d student 1-ply argmax on held-out states)")
    print(f"Model     : {args.model}  arch={results['arch']}")
    print(
        f"Heldout   : {ds['dir']} states={n} "
        f"data_base_seed={ds['meta'].get('data_base_seed')}"
    )
    print(
        "Baseline  : teacher top-1 agreement="
        f"{results['teacher_top1_agreement_baseline']:.4f}"
    )
    print("Ranges    : 20:52 = ctx24 + hold8; 62:74 = battle6 + downstack6 (features; boards unchanged)")
    print("=" * 76, flush=True)
    for name, _ in CTX_ZERO_GROUPS:
        rec = results["ablations"][name]
        print(
            f"  {name:16s} flip_rate={rec['flip_rate']*100:6.2f}% "
            f"({rec['flips']}/{n}) | teacher_agree="
            f"{rec['teacher_top1_agreement']:.4f} | mean|dmaxQ|="
            f"{rec['mean_abs_maxq_change']:.2f}",
            flush=True,
        )
    _print_board2d_metrics("Heldout", overall)
    if wp_metrics:
        auc = wp_metrics.get("wp_auc")
        auc_s = "n/a" if auc is None else f"{auc:.4f}"
        print(
            f"  wp calibration: AUC={auc_s} (n={wp_metrics.get('wp_auc_n')}, "
            f"draws_excluded={wp_metrics.get('wp_auc_draws_excluded')}) "
            f"Brier={wp_metrics['wp_brier']:.4f} BCE={wp_metrics['wp_bce']:.4f}",
            flush=True,
        )
    if args.out:
        out = Path(args.out)
        if out.exists():
            raise SystemExit(f"refusing to overwrite existing ablation json: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "x", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print(f"[SAVED ABLATION] -> {out}")
    return 0


def _duel_candidate_record(summary: dict[str, Any]) -> dict[str, Any]:
    w1 = int(summary["w1"])
    w2 = int(summary["w2"])
    draws = int(summary["draws"])
    n = int(summary["n"])
    decisive = int(summary["decisive"])
    if decisive <= 0:
        raise ValueError(f"duel has no decisive games: {summary}")
    lo = float(summary["lo"])
    hi = float(summary["hi"])
    return {
        "opponent_wins": w1,
        "candidate_wins": w2,
        "draws": draws,
        "n": n,
        "decisive": decisive,
        "candidate_share": w2 / decisive,
        "candidate_ci_low": 1.0 - hi,
        "candidate_ci_high": 1.0 - lo,
        "opponent_share": w1 / decisive,
        "opponent_ci_low": lo,
        "opponent_ci_high": hi,
    }


def select_s14_configs(
    a_summaries: Sequence[dict[str, Any]],
    b_summaries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """S14 selection: higher mean candidate share wins; tie -> A.

    Phase-2 PASS requires the winning config to have candidate CI low > 50.0%
    on BOTH eval seeds (1200 games each).  The same helper is used for the
    optional Stage-A-only vs Stage-A+B comparison (only the winner matters).
    """
    a = [_duel_candidate_record(s) for s in a_summaries]
    b = [_duel_candidate_record(s) for s in b_summaries]
    mean_a = float(sum(r["candidate_share"] for r in a) / len(a)) if a else float("nan")
    mean_b = float(sum(r["candidate_share"] for r in b) / len(b)) if b else float("nan")
    diff_pp = 100.0 * (mean_b - mean_a)
    if mean_a >= mean_b - 1e-12:
        winner = "A"
        win_records = a
        reason = (
            f"mean A {mean_a*100:.2f}% >= mean B {mean_b*100:.2f}% "
            f"(diff B-A {diff_pp:+.2f}pp; tie -> simpler A)"
        )
    else:
        winner = "B"
        win_records = b
        reason = (
            f"mean B {mean_b*100:.2f}% > mean A {mean_a*100:.2f}% "
            f"(diff B-A {diff_pp:+.2f}pp)"
        )
    pass_gate = bool(
        len(win_records) == 2
        and all(r["candidate_ci_low"] > 0.50 for r in win_records)
    )
    return {
        "rule": {
            "selection": "higher mean candidate decisive share across the two eval seeds; tie -> A",
            "phase2_pass": "winner candidate CI low > 50.0% on BOTH eval seeds",
            "eval_seeds": ["20265001", "20266001"],
        },
        "config_a": {"records": a, "mean_candidate_share": mean_a},
        "config_b": {"records": b, "mean_candidate_share": mean_b},
        "mean_diff_pp": float(diff_pp),
        "winner": winner,
        "winner_ci_low_both": pass_gate,
        "reason": reason,
    }


def run_select(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing selection json: {out}")
    a_payloads = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.a_json]
    b_payloads = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.b_json]
    result = select_s14_configs(
        [p["summary"] for p in a_payloads], [p["summary"] for p in b_payloads]
    )
    result["inputs"] = {"A": list(args.a_json), "B": list(args.b_json)}
    result["labels"] = {"A": args.label_a, "B": args.label_b}
    print("=" * 78)
    print("S14 BOARD2D CONFIG SELECTION")
    for key, paths in (("config_a", args.a_json), ("config_b", args.b_json)):
        cfg = result[key]
        print(f"  {key}: mean={cfg['mean_candidate_share']*100:.2f}%")
        for rec, src in zip(cfg["records"], paths):
            print(
                f"    {src}: candidate {rec['candidate_wins']}-"
                f"{rec['opponent_wins']} draws={rec['draws']} dec={rec['decisive']} "
                f"share={rec['candidate_share']*100:.2f}% "
                f"[{rec['candidate_ci_low']*100:.2f},{rec['candidate_ci_high']*100:.2f}]"
            )
    print(f"  mean(B-A) = {result['mean_diff_pp']:+.2f}pp")
    print(f"  WINNER: {result['winner']} ({result['reason']})")
    print(f"  winner ci_low>50 on both seeds: {result['winner_ci_low_both']}")
    print("=" * 78, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"[SAVED SELECTION] -> {out}")
    return 0




# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="S14 Route A board2d_cross78d data/training/eval pipeline"
    )
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("collect", help="collect board2d DAgger/teacher states")
    c.add_argument("--schema", choices=("board2d",), default="board2d")
    c.add_argument("--teacher", default=DEFAULT_S12)
    c.add_argument("--actor", choices=("teacher", "one_ply"), default="teacher")
    c.add_argument("--out", required=True, help="new dataset directory")
    c.add_argument("--target-states", type=int, default=25000)
    c.add_argument("--matches", type=int, default=300)
    c.add_argument("--seed", type=int, default=20278001)
    c.add_argument("--max-steps", type=int, default=10000)
    c.add_argument("--batch-size", type=int, default=64)
    c.add_argument("--topk", type=int, default=6)
    c.add_argument("--beam-k1", type=int, default=6)
    c.add_argument("--beam-k2", type=int, default=3)
    c.add_argument("--gamma", type=float, default=1.0)
    c.add_argument("--second-ply-hold", action="store_true", default=False)
    c.add_argument("--feature-dim", type=int, default=78)
    c.add_argument("--source-tag", type=int, default=None)
    c.add_argument("--label", default="S14_board2d")
    c.add_argument("--log-every", type=int, default=5000)
    c.set_defaults(func=run_collect)

    m = sub.add_parser("merge", help="concatenate validated board2d datasets")
    m.add_argument("--inputs", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--source-tags", nargs="*", type=int, default=None)
    m.set_defaults(func=run_merge)

    v = sub.add_parser("validate", help="validate board2d datasets + afterstate alignment")
    v.add_argument("--data", nargs="+", required=True)
    v.set_defaults(func=run_validate)

    t = sub.add_parser("train", help="train board2d spatial tower (Stage A / gentle Stage B)")
    t.add_argument("--data", required=True, help="board2d dataset directory")
    t.add_argument("--heldout", default=None, help="board2d heldout directory")
    t.add_argument("--s12", default=DEFAULT_S12, help="S12 base checkpoint")
    t.add_argument("--init-model", default=None, help="board2d checkpoint to initialise from")
    t.add_argument("--output", required=True, help="checkpoint base path (writes *_final.npz)")
    t.add_argument("--final-output", default=None, help="explicit final path override")
    t.add_argument("--seed", type=int, default=777001)
    t.add_argument("--epochs", type=int, default=12, help="Stage A epochs")
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--lr-min", type=float, default=5e-5)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument("--policy-temp", type=float, default=2.0)
    t.add_argument("--value-weight", type=float, default=0.1)
    t.add_argument("--huber-delta", type=float, default=10.0)
    t.add_argument("--use-winprob-head", action="store_true", default=False)
    t.add_argument("--wp-weight", type=float, default=0.0)
    t.add_argument("--stage-b", action="store_true", default=False,
                   help="gentle full-model Stage B fine-tune from --init-model")
    t.add_argument("--stage-b-epochs", type=int, default=4)
    t.add_argument("--stage-b-lr", type=float, default=5e-6)
    t.add_argument("--stage-b-lr-min", type=float, default=1e-6)
    t.add_argument("--c1", type=int, default=None, help="spatial tower stem width")
    t.add_argument("--c2", type=int, default=None, help="spatial tower stage2 width")
    t.add_argument("--stats-json", default=None)
    t.set_defaults(func=run_train)

    a = sub.add_parser("ablate", help="held-out ctx-zero ablation + WP calibration")
    a.add_argument("--model", required=True)
    a.add_argument("--heldout", required=True)
    a.add_argument("--batch-size", type=int, default=256)
    a.add_argument("--policy-temp", type=float, default=2.0)
    a.add_argument("--huber-delta", type=float, default=10.0)
    a.add_argument("--out", default=None)
    a.set_defaults(func=run_ablate)

    s = sub.add_parser("select", help="S14 selection: A vs B / A-only vs A+StageB")
    s.add_argument("--a-json", nargs=2, required=True)
    s.add_argument("--b-json", nargs=2, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--label-a", default="Config A")
    s.add_argument("--label-b", default="Config B")
    s.set_defaults(func=run_select)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
