"""M1 fast rollout / trainer loop for the 1v1 self-play trainer.

This module is deliberately a *behavioural* port of the loop in
``tools/train_mlx_selfplay.py``.  The old helpers (piece stream, arena, replay
buffers, reward calculators and the value model / Adam update) are reused
directly; only the per-step orchestration and the device synchronisation
boundaries are new.

M1 reference path (``--infer-mode full``)
-----------------------------------------
* All feature construction and value scoring go through Agent 1's
  ``features.build_train_states`` / ``inference.score_tracks(mode="reference")``.
* The reference path intentionally calls the forward once per
  (track, model) with the legacy ``(B*40, D)`` shape.  It never fuses the two
  tracks into one ``(2*B*40, D)`` GEMM, because that can change floating point
  accumulation and break the strict weight-equivalence gate.
* Only two explicit device barriers happen in the rollout part of a step:
  (1) after both greedy tracks are scored (use_hold / greedy picks / validity
      are read back), and (2) after lock + next-state gather.  No per-env
      device scalar is ever read.

The training update still uses the old ``MLXValueModel.train_batch`` (so Adam,
anchor L2 and gradient clipping are unchanged) and the old target sync.  The
three diagnostic reductions are evaluated behind one barrier instead of three
separate host reads; their values and EMA update order are unchanged.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlx.core as mx

from src.ai.mlx_model import MLXValueModel
from src.ai.rewards import REWARD_MODES_V2, RewardEvent
from tetris_mlx.battle_engine import BattleArena, attack_power_batch
from tetris_mlx.context import compute_lookahead_context
from tetris_mlx.elite_replay import DualEliteReplay, TriEliteReplay
from tetris_mlx.engine import MLXBatchEngine
from tetris_mlx.fast_trainer.contracts import (
    LEGAL_CANDIDATE_COUNTS,
    PIECE_NAMES,
    SUPPORTED_STATE_SIZES,
    training_role_plan,
)
from tools.train_mlx_probe import SevenBagStream


CHUNK_LEN = 1000
CHUNK_EXTRA = 14
CTX_EXTRA = 7
DIAG_SAMPLE_CAP = 4096


def _encode_hold_onehot_batch(hold_ids: Sequence[Any]) -> np.ndarray:
    """Byte-for-byte copy of the old trainer's hold encoding (slot 0 = empty)."""
    b = len(hold_ids)
    vec = np.zeros((b, 8), dtype=np.float32)
    for i, hid in enumerate(hold_ids):
        if hid is None or hid < 0:
            vec[i, 0] = 1.0
        else:
            vec[i, 1 + int(hid)] = 1.0
    return vec


def _hold_to_array(hold_ids: Sequence[Any]) -> np.ndarray:
    return np.array(
        [-1 if h is None else int(h) for h in hold_ids], dtype=np.int32
    )


def _rng_state(gen: np.random.Generator) -> dict:
    return copy.deepcopy(gen.bit_generator.state)


def _stats_delta(after: Any, before: Any) -> dict[str, Any]:
    """Monotonic counter delta (``after - before``) for inference_stats()."""
    out: dict[str, Any] = {}
    if not isinstance(after, dict):
        return out
    for key, value in after.items():
        if isinstance(value, dict):
            base = before.get(key, {}) if isinstance(before, dict) else {}
            diff = {
                k: int(v) - int(base.get(k, 0))
                for k, v in value.items()
                if int(v) - int(base.get(k, 0)) != 0
            }
            if diff:
                out[key] = diff
        else:
            try:
                diff = int(value) - (
                    int(before.get(key, 0)) if isinstance(before, dict) else 0
                )
            except (TypeError, ValueError):
                continue
            if diff:
                out[key] = diff
    return out


def _stats_accumulate(total: dict[str, Any], delta: dict[str, Any]) -> None:
    for key, value in delta.items():
        if isinstance(value, dict):
            cur = total.setdefault(key, {})
            for k, v in value.items():
                cur[k] = int(cur.get(k, 0)) + int(v)
        else:
            total[key] = int(total.get(key, 0)) + int(value)


def _stats_subtract(full: Any, delta: dict[str, Any]) -> Any:
    if not isinstance(full, dict):
        return full
    out: dict[str, Any] = {}
    for key, value in full.items():
        if isinstance(value, dict):
            d = delta.get(key, {}) if isinstance(delta, dict) else {}
            diff = {
                k: int(v) - int(d.get(k, 0))
                for k, v in value.items()
                if int(v) - int(d.get(k, 0)) != 0
            }
            out[key] = diff
        else:
            try:
                out[key] = int(value) - (
                    int(delta.get(key, 0)) if isinstance(delta, dict) else 0
                )
            except (TypeError, ValueError):
                out[key] = value
    return out


def _best_actions(values: Any) -> tuple[Any, Any]:
    """argmax over the last axis, tie -> lowest index; return picks and values."""
    picks = mx.argmax(values, axis=-1)
    best = mx.take_along_axis(values, picks[..., None], axis=-1)[..., 0]
    return picks, best


def ema_output_path(output: str | Path) -> str:
    """Derive the EMA checkpoint path exactly like the v2 trainer."""
    return str(output).replace('.npz', '_ema.npz')


def _nstep_push(
    buf: list[Any],
    s: np.ndarray,
    r: float,
    d: bool,
    ns: np.ndarray,
    is_drg: bool,
    n_step: int,
    discount: float,
) -> list[tuple[Any, Any, float, float, bool]]:
    """Append one raw learner transition and return emitted n-step transitions.

    Exact behavioural copy of the v2 trainer's per-env ring buffer:

    * raw item: ``(s, r, d, is_drg, ns)``;
    * non-terminal and window full: emit the oldest item with
      ``R = sum_{k=0}^{n-1} gamma**k * r_k``, ``next = s_{t+n}``, ``done = 0``,
      the dredge flag of the oldest item, and drop it;
    * terminal: flush every pending item with terminal-truncated returns
      ``R_j = sum_{k=j}^{L-1} gamma**(k-j) * r_k``, ``next = s_terminal_next``
      (the next state of the last pending item), ``done = 1`` and the dredge
      flag of item ``j``; then clear the buffer.

    The arithmetic order (ascending ``k``, Python float accumulation) matches
    v2 so 30-match equivalence is exact in float32 replay storage.
    """
    buf.append((np.array(s, dtype=np.float32, copy=True), float(r), bool(d),
                bool(is_drg), np.array(ns, dtype=np.float32, copy=True)))
    emitted: list[tuple[Any, Any, float, float, bool]] = []
    if d:
        length = len(buf)
        for j in range(length):
            ret = 0.0
            for k in range(j, length):
                ret += (discount ** (k - j)) * buf[k][1]
            emitted.append((buf[j][0], buf[-1][4], ret, 1.0, buf[j][3]))
        buf.clear()
    elif len(buf) == n_step:
        ret = 0.0
        for k, item in enumerate(buf):
            ret += (discount ** k) * item[1]
        emitted.append((buf[0][0], buf[-1][4], ret, 0.0, buf[0][3]))
        buf.pop(0)
    return emitted


class _IntervalDiagnostics:
    """Bounded-memory online diagnostics for the last training interval.

    Per-example online values and TD errors are summarised with an exact
    interval sum/count for the mean plus a uniform reservoir sample (at most
    ``sample_cap`` values per metric) for the p50/p90 quantiles.  Gradient
    norms are scalar and accumulate exactly.  The reservoir uses its own RNG
    so it can never perturb the trainer's ``self.rng``.
    """

    def __init__(self, sample_cap: int = DIAG_SAMPLE_CAP):
        self.sample_cap = int(sample_cap)
        if self.sample_cap < 1:
            raise ValueError(f"sample_cap must be >= 1, got {sample_cap!r}")
        self._rng = np.random.default_rng(0x51A7D1A6)
        self.reset()

    def reset(self) -> None:
        self._v = {'items': [], 'seen': 0, 'sum': 0.0, 'count': 0}
        self._e = {'items': [], 'seen': 0, 'sum': 0.0, 'count': 0}
        self._grad_sum = 0.0
        self._grad_n = 0
        self._grad_max: float | None = None
        self._replay_counts: dict[str, int] | None = None
        self._replay_layout: str | None = None
        self._batch_updates = 0

    def _record_values(self, state: dict[str, Any], values: Any) -> None:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return
        state['sum'] += float(np.sum(arr, dtype=np.float64))
        state['count'] += int(arr.size)
        items = state['items']
        cap = self.sample_cap
        seen = int(state['seen'])
        for raw in arr:
            seen += 1
            if len(items) < cap:
                items.append(float(raw))
            else:
                j = int(self._rng.integers(0, seen))
                if j < cap:
                    items[j] = float(raw)
        state['seen'] = seen

    def record_batch(self, v_values: Any, td_abs_values: Any) -> None:
        self._record_values(self._v, v_values)
        self._record_values(self._e, td_abs_values)

    def record_grad_norm(self, value: float) -> None:
        val = float(value)
        self._grad_sum += val
        self._grad_n += 1
        if self._grad_max is None or val > self._grad_max:
            self._grad_max = val

    def record_sample(self, counts: dict[str, int], layout: str) -> None:
        self._batch_updates += 1
        if self._replay_counts is None:
            self._replay_layout = str(layout)
            self._replay_counts = {
                str(k): int(v) for k, v in counts.items()
            }
            return
        for key, value in counts.items():
            k = str(key)
            self._replay_counts[k] = (
                int(self._replay_counts.get(k, 0)) + int(value)
            )

    @staticmethod
    def _summary(state: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
        count = int(state['count'])
        mean = float(state['sum']) / count if count else None
        p50 = None
        p90 = None
        if state['items']:
            q = np.percentile(
                np.asarray(state['items'], dtype=np.float64), [50.0, 90.0]
            )
            p50 = float(q[0])
            p90 = float(q[1])
        return mean, p50, p90

    def snapshot(self) -> dict[str, Any]:
        v_mean, v_p50, v_p90 = self._summary(self._v)
        e_mean, e_p50, e_p90 = self._summary(self._e)
        counts = dict(self._replay_counts) if self._replay_counts else {}
        total = int(sum(counts.values()))
        shares = {
            k: (float(v) / total if total else None)
            for k, v in counts.items()
        }
        return {
            'v_mean': v_mean,
            'v_p50': v_p50,
            'v_p90': v_p90,
            'v_samples': int(self._v['count']),
            'td_abs_mean': e_mean,
            'td_abs_p50': e_p50,
            'td_abs_p90': e_p90,
            'td_abs_samples': int(self._e['count']),
            'grad_norm_mean': (
                self._grad_sum / self._grad_n if self._grad_n else None
            ),
            'grad_norm_max': (
                self._grad_max if self._grad_max is not None else None
            ),
            'grad_norm_n': int(self._grad_n),
            'replay_layout': self._replay_layout,
            'replay_counts': counts,
            'replay_shares': shares,
            'replay_samples': total,
            'batch_updates': int(self._batch_updates),
        }


def format_diag_line(diag: dict[str, Any]) -> str:
    """Format one ``[DIAG]`` line (stable key=value format; see --help)."""
    def _f(key: str, spec: str) -> str:
        value = diag.get(key)
        if value is None:
            return 'n/a'
        return format(float(value), spec)

    counts = diag.get('replay_counts') or {}
    shares = diag.get('replay_shares') or {}
    parts = []
    for key in counts:
        share = shares.get(key)
        parts.append(
            f"{key}:{int(counts[key])}"
            f"({('n/a' if share is None else format(float(share), '.4f'))})"
        )
    replay = ','.join(parts) if parts else 'none'
    return (
        f"[DIAG] matches={int(diag.get('matches', 0))} "
        f"lr={_f('lr', '.6g')} "
        f"V_mean={_f('v_mean', '.3f')} "
        f"V_p50={_f('v_p50', '.3f')} "
        f"V_p90={_f('v_p90', '.3f')} "
        f"|e|_mean={_f('td_abs_mean', '.3f')} "
        f"|e|_p50={_f('td_abs_p50', '.3f')} "
        f"|e|_p90={_f('td_abs_p90', '.3f')} "
        f"grad_norm_mean={_f('grad_norm_mean', '.5g')} "
        f"grad_norm_max={_f('grad_norm_max', '.5g')} "
        f"grad_norm_n={int(diag.get('grad_norm_n') or 0)} "
        f"drift={_f('drift', '.6f')} "
        f"replay_layout={diag.get('replay_layout') or 'none'} "
        f"replay={replay} batches={int(diag.get('batch_updates') or 0)}"
    )


def _flops_per_state(model: MLXValueModel) -> int:
    """2 * MACs for the Dense stack; shapes are static across training."""
    if model._train_model is not None:
        weights = model.get_weights_device()
    else:
        weights = model.weights
    return 2 * sum(
        int(w.shape[0]) * int(w.shape[1]) for w in weights[::2]
    )


def _s4_hold_v3_batch(
    is_valid,
    lines_cleared,
    max_height,
    holes_after,
    holes_before,
    is_pc,
    from_hold,
    piece_is_I,
    pre_states,
    next_states,
):
    """Vectorised exact copy of ``rewards.s4_hold_v3`` over learner envs.

    Used only for ``--reward s4_hold_v3``.  Every arithmetic operation keeps
    the original float64 order; ``win``/``loss``, ``pending_garbage``,
    ``b2b_before`` and ``garbage_cleared`` are unused by s4_hold_v3.  Invalid
    placements return the legacy -75.0 (terminal only).
    """
    n = len(is_valid)
    out = np.full(n, -75.0, dtype=np.float64)
    if n == 0 or not np.any(is_valid):
        return out
    vi = np.flatnonzero(is_valid)
    lines = np.clip(lines_cleared[vi].astype(np.int64), 0, 4)
    mh = max_height[vi].astype(np.float64)
    ha = holes_after[vi].astype(np.int64)
    hb = holes_before[vi].astype(np.int64)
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


def _fast_process_step(arena, boards_np, lines_cleared, all_clears, top_outs):
    """Vectorised equivalent of ``BattleArena.process_step`` (multi-env=0).

    The arena's RNG draws are kept exactly in the legacy per-env ascending
    order: Step2 random()/integers() for shifted boards, Step3 integers() for
    zero-pending incoming attacks, then Step4 ``reset_pair`` (two integers per
    finished pair).  All inputs are host NumPy; no MLX here.
    """
    B = arena.B
    updated_boards = boards_np.copy()
    attacks_sent_step = np.zeros(B, dtype=np.int32)
    dredged_step = np.zeros(B, dtype=np.int32)
    match_dones = np.zeros(B, dtype=bool)
    match_rewards = np.zeros(B, dtype=np.float32)
    lines = np.asarray(lines_cleared, dtype=np.int32)
    all_clears = np.asarray(all_clears, dtype=bool)

    # Dredge scan (pre-shift, post-clear boards as passed by the old trainer).
    has_clear = (lines > 0) & (~top_outs)
    if np.any(has_clear):
        b = boards_np[has_clear]
        full_rows = np.all(b > 0, axis=2)
        had_garbage = np.any(b == 8, axis=2)
        counts = np.sum(full_rows & had_garbage, axis=1).astype(np.int32)
        dc = np.zeros(B, dtype=np.int32)
        dc[has_clear] = counts
        nz = dc > 0
        if np.any(nz):
            dcn = dc[nz]
            dredged_step[nz] = dcn
            arena.garbage_cleared[nz] += dcn
            bonus = dcn.astype(np.float64) * 8.0
            bonus[dcn == 1] = 3.0
            bonus[dcn == 2] = 8.0
            bonus[dcn == 3] = 20.0
            bonus[dcn == 4] = 32.0
            match_rewards[nz] += bonus.astype(np.float32)

    # Step 1: attacks / offsetting / incoming queue.
    active = ~top_outs
    was_b2b = arena.b2b.copy()
    set_true = active & ((lines == 4) | all_clears)
    set_false = active & (lines > 0) & (~set_true)
    arena.b2b[set_true] = True
    arena.b2b[set_false] = False

    atk = attack_power_batch(
        lines, was_b2b, all_clears, multiplier=arena.attack_multiplier
    ).astype(np.int32)
    atk = np.where(active, atk, 0).astype(np.int32)
    pending_before = arena.pending_garbage.copy()
    offset = np.minimum(atk, pending_before).astype(np.int32)
    was_heavy = pending_before >= 4
    arena.pending_garbage -= offset
    arena.attacks_offset += offset
    if np.any(offset):
        match_rewards += (offset.astype(np.float32) * np.float32(5.0))
        clutch = (offset > 0) & was_heavy & (offset >= 2)
        if np.any(clutch):
            match_rewards[clutch] += 16.0

    attack_rem = (atk - offset).astype(np.int32)
    has_atk = attack_rem > 0
    new_incoming = np.zeros(B, dtype=np.int32)
    if np.any(has_atk):
        attacks_sent_step[has_atk] = attack_rem[has_atk]
        arena.attacks_sent += attack_rem
        match_rewards += (attack_rem.astype(np.float32) * np.float32(4.0))
        opp = (np.arange(B, dtype=np.int32) ^ np.int32(1))
        new_incoming[opp[has_atk]] = attack_rem[has_atk]
        # Lethal burst: opponent max column height (pre-Step2 boards) >= 14.
        ob = updated_boards[opp]
        has_b = ob > 0
        any_col = np.any(has_b, axis=1)
        first_r = np.argmax(has_b, axis=1)
        heights = np.where(any_col, 20 - first_r, 0)
        max_h = heights.max(axis=1)
        # ``ob = updated_boards[opp]`` is already opponent-indexed, so
        # ``max_h[i]`` is the opponent height for env i (do NOT index again).
        lethal = has_atk & (max_h >= 14)
        if np.any(lethal):
            match_rewards[lethal] += 16.0

    # Step 2: apply pre-existing pending garbage if no line was cleared.
    push_mask = (~top_outs) & (lines == 0) & (arena.pending_garbage > 0)
    if np.any(push_mask):
        ids = np.flatnonzero(push_mask)
        pc = np.minimum(arena.pending_garbage[ids], 8).astype(np.int64)
        arena.pending_garbage[ids] -= pc.astype(np.int32)
        arena.attacks_received[ids] += pc.astype(np.int32)
        rb = updated_boards[ids] > 0
        row_any = rb.any(axis=2)
        prefix = np.maximum.accumulate(row_any, axis=1)
        top_flags = prefix[np.arange(len(ids)), pc - 1]
        top_ids = ids[top_flags]
        if len(top_ids):
            top_outs[top_ids] = True
        shift_ids = ids[~top_flags]
        shift_pc = pc[~top_flags]
        if len(shift_ids):
            for k in range(1, 9):
                sel = shift_pc == k
                if not np.any(sel):
                    continue
                env = shift_ids[sel]
                b = updated_boards[env].copy()
                newb = np.zeros_like(b)
                newb[:, :20 - k, :] = b[:, k:, :]
                hole = arena.pending_hole_col[env].astype(np.int64)
                n_env = len(env)
                g = np.full((n_env, k, 10), 8, dtype=np.int32)
                g[np.arange(n_env)[:, None], np.arange(k)[None, :], hole[:, None]] = 0
                newb[:, 20 - k:, :] = g
                updated_boards[env] = newb
            # Preserve old ascending-env RNG draw order.
            for i in shift_ids:
                if arena.rng.random() < 0.2:
                    arena.pending_hole_col[i] = arena.rng.integers(0, 10)

    # Step 3: enqueue incoming attacks (draw a fresh hole column if pending==0).
    m3 = new_incoming > 0
    if np.any(m3):
        need = m3 & (arena.pending_garbage == 0)
        for i in np.flatnonzero(need):
            arena.pending_hole_col[i] = arena.rng.integers(0, 10)
        arena.pending_garbage[m3] += new_incoming[m3]

    # Step 4: match outcomes (pairs only; multitask_single_envs == 0).
    for p in range(arena.num_pairs):
        p_a = p * 2
        p_b = p_a + 1
        arena.match_steps[p] += 1
        dead_a = bool(top_outs[p_a])
        dead_b = bool(top_outs[p_b])
        timed_out = arena.match_steps[p] >= arena.max_steps
        if dead_a or dead_b or timed_out:
            match_dones[p_a] = True
            match_dones[p_b] = True
            if dead_a and not dead_b:
                arena.wins[p_b] += 1
                arena.losses[p_a] += 1
                match_rewards[p_b] += 80.0
                match_rewards[p_a] -= 80.0
            elif dead_b and not dead_a:
                arena.wins[p_a] += 1
                arena.losses[p_b] += 1
                match_rewards[p_a] += 80.0
                match_rewards[p_b] -= 80.0
            else:
                arena.draws[p] += 1
            arena.reset_pair(p)

    return updated_boards, attacks_sent_step, dredged_step, match_dones, match_rewards


def make_arg_parser() -> argparse.ArgumentParser:
    """The legacy 36 flags with identical types/defaults/choices, plus M1 flags."""
    p = argparse.ArgumentParser(
        description="MLX 1v1 Self-Play Battle Trainer (fast M1)",
        epilog=(
            "v2 algorithm features (all defaults preserve the legacy path): "
            "--n-step/--tau/--grad-clip/--ema-decay/--reward-scale/"
            "--lr-schedule/--lr-min/--loss/--huber-delta/--sparring-extra.\n\n"
            "Diagnostics: at every periodic internal evaluation the trainer "
            "prints one [DIAG] line covering the training interval since the "
            "previous evaluation (or since start for the first one). "
            "Exact format:\n"
            "  [DIAG] matches=<int> lr=<effective learning rate> "
            "V_mean=<mean> V_p50=<median> V_p90=<p90> "
            "|e|_mean=<mean> |e|_p50=<median> |e|_p90=<p90> "
            "grad_norm_mean=<mean> grad_norm_max=<max> grad_norm_n=<count> "
            "drift=<relative L2> replay_layout=<tri|dual> "
            "replay=<tier>:<count>(<share>),... batches=<n>\n"
            "where V and |e| are the online V(s') and TD error |y - V(s')| "
            "on the sampled replay batches (pre-update); p50/p90 are "
            "np.percentile linear-interpolation quantiles of a uniform "
            "reservoir sample (cap 4096 values per metric), while the means "
            "are exact over all values in the interval; grad_norm is the "
            "pre-clip global L2 gradient norm of each online update "
            "(mean/max over the interval, n updates); drift is "
            "sqrt(sum((theta-theta0)^2)/sum(theta0^2)) at evaluation time; "
            "replay tiers are normal/attack/dredge for the 78D TriEliteReplay "
            "or normal/elite for the 68D/74D DualEliteReplay, with counts and "
            "shares of the ACTUAL sampled batches since the previous eval; "
            "'batches' is the number of mini-batches sampled. Missing values "
            "(e.g. no training in the interval) print as n/a. The same "
            "snapshots are included in --stats-json under 'diagnostics'."
        ),
    )
    p.add_argument('--weights', type=str,
                   default='checkpoints/ACCEPT_S9_78D_LR1E5_BATTLE_BEST.npz',
                   help="Initial weights for learner")
    p.add_argument('--baseline', type=str,
                   default='checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz',
                   help="Frozen baseline for periodic benchmark evaluation")
    p.add_argument('--sparring', type=str,
                   default='checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz',
                   help="Historical sparring partner for 20%% of pairs")
    p.add_argument('--anchor-weights', type=str, default=None,
                   help="Model to regularize toward (L2). Use the run's starting weights.")
    p.add_argument('--anchor-reg', type=float, default=0.0,
                   help="L2 penalty pulling weights toward --anchor-weights.")
    p.add_argument('--output', type=str,
                   default='checkpoints/mlx_s9_78d_1024n_battle.npz')
    p.add_argument('--batch-envs', type=int, default=32,
                   help="Must be even (e.g. 32 = 16 pairs)")
    p.add_argument('--state-size', type=int, default=78)
    p.add_argument('--attack-multiplier', type=float, default=2.0)
    p.add_argument('--cheese-curriculum', action='store_true', default=True)
    p.add_argument('--cheese-prob', type=float, default=0.18,
                   help="Probability of starting match with cheese garbage (default: 0.18)")
    p.add_argument('--episodes', type=int, default=5000,
                   help="Total matches to complete")
    p.add_argument('--max-steps', type=int, default=300,
                   help="Max piece placements per match")
    p.add_argument('--normal-capacity', type=int, default=40000)
    p.add_argument('--elite-capacity', type=int, default=12000)
    p.add_argument('--elite-threshold', type=float, default=18.0)
    p.add_argument('--train-batch-size', type=int, default=128)
    p.add_argument('--elite-ratio', type=float, default=0.25)
    p.add_argument('--dredge-ratio', type=float, default=0.25)
    p.add_argument('--train-freq', type=int, default=4)
    p.add_argument('--train-batches', type=int, default=1)
    p.add_argument('--target-update-freq', type=int, default=500)
    p.add_argument('--target-clip', type=float, default=0.0,
                   help='Clamp the TD target to +-this (0 = off).')
    p.add_argument('--target-mode', type=str, default='double',
                   choices=['double', 'target'])
    p.add_argument('--lr', type=float, default=1.0e-6)
    p.add_argument('--discount', type=float, default=0.95)
    p.add_argument('--epsilon', type=float, default=0.015)
    p.add_argument('--epsilon-min', type=float, default=0.005)
    p.add_argument('--epsilon-decay-episodes', type=int, default=2500)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--eval-matches', type=int, default=512,
                   help='Matches per periodic eval; each batch is played in BOTH seat orders, so the effective sample is 2x batch_pairs per batch. Default 512 gives a usable estimate (CLAUDE.md wants >=400 decisive).')
    p.add_argument('--seed', type=int, default=20260904)
    p.add_argument('--legacy-aliased', action='store_true', default=False,
                   help='Store the aliased (s == ns) transition, reproducing the pre-fix trainer. Default off.')
    p.add_argument('--reward', type=str, default='s43_buffer_v1',
                   choices=sorted(REWARD_MODES_V2),
                   help='Per-step reward calculator. s43_buffer_v1 credits incoming garbage rows a clear prevented from pushing, prices height continuously, and prices B2B. s4_hold_v3 is the previous calculator, kept for reproducing earlier runs.')
    p.add_argument('--arena-scale', type=float, default=1.0,
                   help="Multiplier on the arena's own match_rewards term (attack*4, offset*5, +-80 match end). Default 1.0 preserves every existing run.")
    # --- New flags (the 36 legacy defaults above are unchanged) ---
    # M2 default is compact (B3+B4: compiled forward, default ladder, argsort,
    # fixed sparring 896).  full (M1 reference) and subset (B4) remain explicit.
    p.add_argument('--infer-mode', type=str, default='compact',
                   choices=['full', 'subset', 'compact'],
                   help='full = M1 reference forward (per track, per model, (B*40,D)); '
                        'subset = B4 env subsets (T=2); compact = B3+B4 compact '
                        'buckets (M2 default).')
    # M3 internal-eval backend.  "reference" mirrors the legacy CPU-feature eval
    # inside eval_fast; "fast" uses device features + compact scoring.
    p.add_argument('--eval-mode', type=str, default='fast',
                   choices=['reference', 'fast'],
                   help='Internal evaluation backend via eval_fast: reference '
                        '(legacy CPU features/full forward) or fast (device '
                        'features + compact scoring; M3 default).')
    p.add_argument('--stats-json', type=str, default=None,
                   help='Optional path for segmented performance statistics (must not exist).')
    # --- v2 algorithm features (Step 0.2 / S11); every default preserves the
    # legacy fast-trainer behaviour exactly. ---
    p.add_argument('--n-step', type=int, default=1,
                   help='n-step return horizon for replay transitions (default 1 = legacy 1-step; v2 semantics: fixed snapshot, per-learner ring buffer, terminal flush with truncated returns, bootstrap gamma**n). --n-step > 1 is rejected with --legacy-aliased.')
    p.add_argument('--tau', type=float, default=0.0,
                   help='Polyak target update rate per training update: target <- (1-tau)*target + tau*online. 0 = legacy hard sync every --target-update-freq; > 0 bypasses the hard sync.')
    p.add_argument('--grad-clip', type=float, default=1.0,
                   help='Global gradient-norm clip for the online model (default 1.0; 0 disables).')
    p.add_argument('--ema-decay', type=float, default=0.0,
                   help='Decay for an EMA copy of the online weights from initialisation (0 = off; e.g. 0.995 writes <output>_ema.npz at the end, which must not already exist).')
    p.add_argument('--reward-scale', type=float, default=1.0,
                   help='Multiply the total (calculator + arena) reward by this before replay; elite/attack thresholds are scaled by the same factor so replay classification is preserved (default 1.0).')
    p.add_argument('--lr-schedule', type=str, default='constant',
                   choices=['constant', 'cosine'],
                   help='Learning-rate schedule: constant (default, passes --lr unchanged) or cosine from --lr to --lr-min over training progress completed_matches/--episodes clamped to [0,1].')
    p.add_argument('--lr-min', type=float, default=3e-7,
                   help='Cosine schedule minimum learning rate (default 3e-7; ignored by --lr-schedule constant).')
    p.add_argument('--loss', type=str, default='mse', choices=['mse', 'huber'],
                   help='Value regression loss: mse (default, unchanged) or standard Huber with threshold --huber-delta (0.5*e^2 if |e|<=delta else delta*(|e|-0.5*delta)); anchor L2 is added as before.')
    p.add_argument('--huber-delta', type=float, default=15.0,
                   help='Huber threshold delta for --loss huber (default 15.0; must be > 0 when huber is used).')
    p.add_argument('--sparring-extra', type=str, action='append', default=None,
                   metavar='PATH',
                   help='Additional frozen sparring checkpoint (repeatable). Sparring pairs (the legacy last 20%% of pairs) are assigned to the ordered model list [--sparring, --sparring-extra...] round-robin: pair k -> model k %% n_models. A single --sparring (default) keeps the legacy all-pairs-to-one-model path exactly.')
    return p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return make_arg_parser().parse_args(argv)


def final_output_path(output: str | Path) -> str:
    """Preserve the legacy derivation exactly (``str.replace``, not suffix)."""
    return str(output).replace('.npz', '_final.npz')


def run_params(args: argparse.Namespace) -> dict[str, Any]:
    """The legacy metadata payload; key semantics must stay unchanged."""
    return {
        'lr': args.lr, 'seed': args.seed, 'discount': args.discount,
        'epsilon_start': args.epsilon, 'epsilon_min': args.epsilon_min,
        'train_batch_size': args.train_batch_size,
        'target_update_every': args.target_update_freq,
        'target_clip': args.target_clip,
        'target_mode': args.target_mode,
        'episodes': args.episodes, 'batch_envs': args.batch_envs,
        'anchor_reg': args.anchor_reg,
        'anchor_weights': str(args.anchor_weights) if args.anchor_weights else 'none',
        'initial_weights': str(args.weights),
        'baseline': str(args.baseline),
        'reward_mode': args.reward,
        # v2 algorithm features (defaults reproduce the pre-S11 fast run).
        'arena_scale': getattr(args, 'arena_scale', 1.0),
        'n_step': getattr(args, 'n_step', 1),
        'reward_scale': getattr(args, 'reward_scale', 1.0),
        'tau': getattr(args, 'tau', 0.0),
        'grad_clip': getattr(args, 'grad_clip', 1.0),
        'ema_decay': getattr(args, 'ema_decay', 0.0),
        'lr_schedule': getattr(args, 'lr_schedule', 'constant'),
        'lr_min': getattr(args, 'lr_min', 3e-7),
        'loss': getattr(args, 'loss', 'mse'),
        'huber_delta': getattr(args, 'huber_delta', 15.0),
        'sparring_extra': ','.join(
            str(p) for p in (getattr(args, 'sparring_extra', None) or [])
        ) or 'none',
    }


@dataclass
class StepTrace:
    """Per-step trace.  All large arrays are host copies and only populated
    when ``trace=True``; the lightweight scalar fields are always populated."""

    global_step: int
    completed_matches_before: int = 0
    completed_matches: int = 0
    cur_eps: float = 0.0

    # env / action (host copies; trace only)
    p_curr: Any | None = None
    p_next: Any | None = None
    p_swap: Any | None = None
    hold_before: Any | None = None
    hold_after: Any | None = None
    ptrs_before: Any | None = None
    ptrs_after: Any | None = None
    use_hold: Any | None = None
    chosen_picks_greedy: Any | None = None
    chosen_picks: Any | None = None
    explored: Any | None = None
    v_used: Any | None = None
    placed_pieces: Any | None = None
    lines_cleared: Any | None = None
    is_pc: Any | None = None
    top_outs: Any | None = None

    # arena
    arena_attacks: Any | None = None
    arena_dredged: Any | None = None
    arena_match_rewards: Any | None = None
    match_dones: Any | None = None

    # reward / transition (learner envs, ascending)
    reward_base: Any | None = None
    reward_total: Any | None = None
    is_drg: Any | None = None
    trans_s: Any | None = None
    trans_ns: Any | None = None
    trans_r: Any | None = None
    trans_d: Any | None = None
    trans_dredge: Any | None = None

    # pair reset / replay / update
    finished_pairs: Any | None = None
    reset_envs: Any | None = None
    cheese_prob_used: Any | None = None
    cheese_used: Any | None = None
    cheese_num_rows: Any | None = None
    replay_added: Any | None = None
    replay_sizes: Any | None = None
    trained: bool | None = None
    train_batches_run: int | None = None
    sampled_indices: Any | None = None
    train_count_before: int | None = None
    train_count_after: int | None = None
    target_updated: bool | None = None
    loss: Any | None = None
    diag_v_raw: Any | None = None
    diag_r_raw: Any | None = None
    diag_err_raw: Any | None = None
    diag_v_ema: Any | None = None
    diag_r_ema: Any | None = None
    diag_err_ema: Any | None = None

    # RNG / sync counters
    rng_checkpoints: Any | None = None
    arena_rng_checkpoints: Any | None = None
    rollout_syncs: int | None = None
    update_syncs: int | None = None

    # Extra helpers (not required by the frozen contract, cheap and useful for
    # debugging the alias / reward / hold semantics).
    is_sparring_env: Any | None = None
    learner_envs: Any | None = None
    epsilon_hit: Any | None = None
    valid_chosen: Any | None = None
    dones: Any | None = None
    won: Any | None = None
    lost: Any | None = None
    pending_before: Any | None = None
    b2b_before: Any | None = None
    arena_attacks_sent_total: Any | None = None
    arena_attacks_offset_total: Any | None = None
    arena_wins_before: Any | None = None
    arena_wins_after: Any | None = None
    arena_losses_before: Any | None = None
    arena_losses_after: Any | None = None
    prev_states_before: Any | None = None
    prev_states_after: Any | None = None
    boards_after: Any | None = None
    cheese_boards: Any | None = None
    train_block_entered: bool | None = None
    prediction_dtype_note: str | None = None


class TrainingRollout:
    """Single-step driver for the legacy training loop.

    Public attributes (contract §4.5.4): ``agent``, ``target``, ``baseline``,
    ``sparring``, ``engine``, ``arena``, ``rng``, ``stream``, ``replay``,
    ``anchor_weights``, ``role_plan``, ``learner_envs``, ``is_sparring_env``,
    ``global_step``, ``completed_matches``, ``train_count``, ``cur_eps``,
    ``diag_v_ema``, ``diag_r_ema``, ``diag_err_ema`` and the sync/timing
    counters.
    """

    def __init__(self, args: argparse.Namespace, *, trace: bool = False):
        self.args = args
        self.trace = bool(trace)
        self.mx = mx

        if int(args.state_size) not in SUPPORTED_STATE_SIZES:
            raise ValueError(
                f"unsupported --state-size {args.state_size}; expected one of "
                f"{SUPPORTED_STATE_SIZES}"
            )
        # Default to the M2 compact path when an old argparse Namespace (which
        # has no --infer-mode attribute) is passed in by a test harness.
        self.infer_mode = getattr(args, 'infer_mode', 'compact')
        if self.infer_mode not in ('full', 'subset', 'compact'):
            raise ValueError(f"unknown --infer-mode {self.infer_mode!r}")

        # --- v2 algorithm features (Step 0.2); defaults keep legacy behaviour.
        self.n_step = int(getattr(args, 'n_step', 1))
        if self.n_step < 1:
            raise SystemExit('--n-step must be >= 1')
        if self.n_step > 1 and bool(getattr(args, 'legacy_aliased', False)):
            raise SystemExit(
                '--n-step > 1 uses the fixed transition snapshot and is '
                'incompatible with --legacy-aliased'
            )
        self.tau = float(getattr(args, 'tau', 0.0))
        self.grad_clip = float(getattr(args, 'grad_clip', 1.0))
        self.ema_decay = float(getattr(args, 'ema_decay', 0.0))
        self.reward_scale = float(getattr(args, 'reward_scale', 1.0))
        self.lr_schedule = str(getattr(args, 'lr_schedule', 'constant'))
        if self.lr_schedule not in ('constant', 'cosine'):
            raise SystemExit(
                f"unknown --lr-schedule {self.lr_schedule!r}; expected "
                "'constant' or 'cosine'"
            )
        self.lr_min = float(getattr(args, 'lr_min', 3e-7))
        self.loss_type = str(getattr(args, 'loss', 'mse'))
        if self.loss_type not in ('mse', 'huber'):
            raise SystemExit(
                f"unknown --loss {self.loss_type!r}; expected 'mse' or 'huber'"
            )
        self.huber_delta = float(getattr(args, 'huber_delta', 15.0))
        if self.loss_type == 'huber' and self.huber_delta <= 0.0:
            raise SystemExit('--huber-delta must be > 0 when --loss huber')
        self.current_lr = float(args.lr)
        self.n_step_buffers: dict[int, list[Any]] = {}
        self._bootstrap_gamma = (
            float(args.discount)
            if self.n_step == 1
            else float(args.discount) ** self.n_step
        )
        self._diag = _IntervalDiagnostics(DIAG_SAMPLE_CAP)

        # Agent 1 modules are imported lazily so importing this module (and
        # make_arg_parser/parse_args) does not require them to exist yet.
        try:
            from tetris_mlx.fast_trainer.features import (
                TrackInputs,
                bucket_ladder,
                build_train_states,
                candidate_upper,
                compact_capacity,
            )
            from tetris_mlx.fast_trainer.inference import (
                inference_stats,
                load_weights,
                reset_inference_stats,
                score_tracks,
            )
        except Exception as exc:  # pragma: no cover - integration error path
            raise ImportError(
                "M1 requires tetris_mlx/fast_trainer/features.py and "
                "inference.py (Agent 1 reference path)"
            ) from exc
        self._TrackInputs = TrackInputs
        self._build_train_states = build_train_states
        self._bucket_ladder = bucket_ladder
        self._load_weights = load_weights
        self._score_tracks = score_tracks
        self._candidate_upper = candidate_upper
        self._compact_capacity = compact_capacity
        self._inference_stats = inference_stats
        self._reset_inference_stats = reset_inference_stats
        self._reset_inference_stats()

        reward_fn = REWARD_MODES_V2.get(args.reward)
        if reward_fn is None:
            raise SystemExit(
                'unknown --reward %r; registered modes: %s'
                % (args.reward, ', '.join(sorted(REWARD_MODES_V2)))
            )
        self.reward_fn = reward_fn

        self.B = int(args.batch_envs)
        self.role_plan = training_role_plan(self.B)
        self.num_pairs = self.role_plan.num_pairs
        self.learner_envs = np.asarray(self.role_plan.learner_envs, dtype=np.int64)
        self.sparring_envs = np.asarray(self.role_plan.sparring_envs, dtype=np.int64)
        self.is_sparring_env = np.asarray(
            self.role_plan.env_is_sparring(), dtype=bool
        )
        # Sparring model assignment.  Single --sparring keeps the legacy path
        # (all sparring pairs -> model 0).  With --sparring-extra, the ordered
        # model list is [--sparring, extra...] and sparring pair k (in ascending
        # role-plan order) is owned by model k % n_models; only the odd env of
        # each sparring pair is the sparring seat.
        self.sparring_paths = [str(args.sparring)] + [
            str(p) for p in (getattr(args, 'sparring_extra', None) or [])
        ]
        self._multi_sparring = len(self.sparring_paths) > 1
        _n_sparring_models = len(self.sparring_paths)
        self._sparring_model_masks = [
            np.zeros(self.B, dtype=bool) for _ in range(_n_sparring_models)
        ]
        for k, pair in enumerate(self.role_plan.sparring_pairs):
            self._sparring_model_masks[k % _n_sparring_models][
                2 * int(pair) + 1
            ] = True
        self.sparring_model_envs = [
            np.flatnonzero(mask).astype(np.int64)
            for mask in self._sparring_model_masks
        ]
        self._sparring_model_masks_mx = [
            mx.array(mask[None, :, None], dtype=mx.bool_)
            for mask in self._sparring_model_masks
        ]
        self._cols = np.arange(self.B, dtype=np.int64)
        self._is_sp_mx = mx.array(self.is_sparring_env[:, None], dtype=mx.bool_)
        self._learner_mask = ~self.is_sparring_env
        self._sparring_mask = self.is_sparring_env.copy()
        self._n_learner = int(self._learner_mask.sum())
        self._n_sparring = int(self._sparring_mask.sum())
        self._learner_min_bucket = self._bucket_ladder(
            self._n_learner, 2
        )[0] if self._n_learner else 0
        self._sparring_top_bucket = self._bucket_ladder(
            self._n_sparring, 2
        )[-1] if self._n_sparring else 0
        self._mask_l_mx = mx.array(
            self._learner_mask.astype(np.int32)
        )[:, None]
        self._mask_s_mx = mx.array(
            self._sparring_mask.astype(np.int32)
        )[:, None]

        # 1. Models: exact legacy order (agent, target, baseline, sparring).
        self.agent = MLXValueModel.from_npz(
            args.weights, expect_state_size=args.state_size
        )
        self.target = MLXValueModel.from_npz(
            args.weights, expect_state_size=args.state_size
        )
        self.baseline = MLXValueModel.from_npz(args.baseline, expect_state_size=None)
        self.sparring_models = [
            MLXValueModel.from_npz(path, expect_state_size=None)
            for path in self.sparring_paths
        ]
        self.sparring = self.sparring_models[0]
        # Gradient clipping for the online model (v2 --grad-clip; 0 disables).
        self.agent.grad_clip_norm = float(self.grad_clip)

        self.anchor_weights = None
        if args.anchor_weights is not None:
            _a = MLXValueModel.from_npz(args.anchor_weights)
            self.anchor_weights = _a.get_weights_device()

        # Legacy contracts: a model wider than --state-size must fail fast
        # instead of being silently truncated; anchor shapes must match agent.
        widths = {
            'weights/agent': int(self.agent.weights[0].shape[0]),
            'target': int(self.target.weights[0].shape[0]),
            'baseline': int(self.baseline.weights[0].shape[0]),
            'sparring': int(self.sparring.weights[0].shape[0]),
        }
        for _i, _m in enumerate(self.sparring_models[1:], start=1):
            widths[f'sparring_extra[{_i}]'] = int(_m.weights[0].shape[0])
        if args.anchor_weights is not None:
            widths['anchor'] = int(
                self.anchor_weights[0].shape[0]
            )
        too_wide = {k: v for k, v in widths.items() if v > args.state_size}
        if too_wide:
            raise ValueError(
                f"--state-size {args.state_size} is smaller than model input width(s) "
                f"{too_wide}; enlarge --state-size (contract §4.4.1)"
            )
        if widths['weights/agent'] != widths['target']:
            raise ValueError(
                f"agent/target input widths differ: {widths['weights/agent']} vs "
                f"{widths['target']}"
            )
        if args.anchor_weights is not None and widths['anchor'] != widths['weights/agent']:
            raise ValueError(
                f"anchor input width {widths['anchor']} != agent width "
                f"{widths['weights/agent']}"
            )

        # Initial online weights (for drift diagnostics) and the optional EMA
        # copy, initialised from those weights exactly like v2.
        self.initial_weights_np = [
            np.asarray(w, dtype=np.float32).copy()
            for w in self.agent.get_weights()
        ]
        self.ema_weights = (
            [w.copy() for w in self.initial_weights_np]
            if self.ema_decay > 0.0 else None
        )

        # 2. Engine / arena / RNG (two independent generators, same seed).
        self.engine = MLXBatchEngine(self.B, feature_size=30)
        self.arena = BattleArena(
            batch_size=self.B,
            max_steps=args.max_steps,
            rng=np.random.default_rng(args.seed),
            attack_multiplier=args.attack_multiplier,
            cheese_curriculum=args.cheese_curriculum,
        )
        self.rng = np.random.default_rng(args.seed)

        # 3. Replay: 78D -> TriEliteReplay, otherwise DualEliteReplay.
        if args.state_size == 78:
            self.replay = TriEliteReplay(
                normal_capacity=args.normal_capacity,
                attack_capacity=args.elite_capacity,
                dredge_capacity=args.elite_capacity,
                state_size=args.state_size,
                attack_threshold=args.elite_threshold * self.reward_scale,
            )
        else:
            self.replay = DualEliteReplay(
                normal_capacity=args.normal_capacity,
                elite_capacity=args.elite_capacity,
                state_size=args.state_size,
                elite_threshold=args.elite_threshold * self.reward_scale,
            )

        # 4. Piece stream / context / initial state.
        self.stream = SevenBagStream(self.rng, self.num_pairs)
        self.raw_pieces = np.zeros((CHUNK_LEN + CHUNK_EXTRA, self.B), dtype=np.int32)
        raw_pairs = self.stream.next(CHUNK_LEN + CHUNK_EXTRA)
        for p in range(self.num_pairs):
            self.raw_pieces[:, p * 2] = raw_pairs[:, p]
            self.raw_pieces[:, p * 2 + 1] = raw_pairs[:, p]
        self.ctx_np = np.zeros((CHUNK_LEN + CTX_EXTRA, self.B, 24), dtype=np.float32)
        for b_i in range(self.B):
            self.ctx_np[:, b_i, :] = compute_lookahead_context(
                self.raw_pieces[:, b_i:b_i + 1], steps=CHUNK_LEN + CTX_EXTRA
            )[:, 0, :]

        self.boards = mx.zeros((self.B, 20, 10), dtype=mx.int32)
        self.boards_host = np.zeros((self.B, 20, 10), dtype=np.int32)
        self.hold_pieces: list[Any] = [None] * self.B
        self.can_hold = np.ones(self.B, dtype=bool)
        self.ptrs = np.zeros(self.B, dtype=np.int32)
        self.prev_states = np.zeros((self.B, args.state_size), dtype=np.float32)
        for b_i in range(self.B):
            self.prev_states[b_i, 44] = 1.0

        # 5. Counters / diagnostics / timings.
        self.global_step = 0
        self.completed_matches = 0
        self.train_count = 0
        self.cur_eps = float(args.epsilon)
        self.diag_v_ema = 0.0
        self.diag_r_ema = 0.0
        self.diag_err_ema = 0.0
        self.profile_enabled = os.environ.get(
            'FAST_TRAINER_PROFILE', ''
        ).strip().lower() not in ('', '0', 'false', 'no')
        self.profile: dict[str, float] = {}
        self._split_update = os.environ.get(
            'FAST_TRAINER_SPLIT_UPDATE', ''
        ).strip().lower() not in ('', '0', 'false', 'no')

        self.rollout_syncs_total = 0
        self.update_syncs_total = 0
        self.rollout_syncs_last = 0
        self.update_syncs_last = 0
        self.full_syncs_max = 0
        self.train_wall_s = 0.0
        self.rollout_wall_s = 0.0
        self.update_wall_s = 0.0
        self.total_env_steps = 0
        self.valid_pieces_total = 0
        # M2 B4/B3 row accounting (host-only; no device sync).
        self._m2_last: dict[str, Any] | None = None
        self.m2_steps = 0
        self.m2_fed_rows_total = 0
        self.m2_valid_rows_total = 0
        self.m2_padded_rows_total = 0
        self.m2_bucket_l_total = 0
        self.m2_bucket_s_total = 0
        self.m2_valid_l_total = 0
        self.m2_valid_s_total = 0
        self.m2_fed_flops_total = 0
        self.m2_valid_flops_total = 0
        self._eval_inference_delta: dict[str, Any] = {}
        self.first_20_step_wall_s: list[float] = []

        self.learner_flops_per_state = _flops_per_state(self.agent)
        self._sparring_model_flops = [
            _flops_per_state(m) for m in self.sparring_models
        ]
        if self._multi_sparring:
            _counts = [int(m.sum()) for m in self._sparring_model_masks]
            _total = sum(_counts)
            self.sparring_flops_per_state = (
                sum(c * f for c, f in zip(
                    _counts, self._sparring_model_flops
                )) / _total
                if _total else float(self._sparring_model_flops[0])
            )
        else:
            self.sparring_flops_per_state = _flops_per_state(self.sparring)
        # M1 full reference feeds both tracks and both networks on all envs.
        if self.infer_mode == 'full':
            if self._multi_sparring:
                # The reference path runs the learner over all B envs and
                # every sparring model over all B envs before masking.
                self.fed_flops_per_step = (
                    2 * self.B * 40
                    * (
                        self.learner_flops_per_state
                        + sum(self._sparring_model_flops)
                    )
                )
            else:
                self.fed_flops_per_step = (
                    2 * self.B * 40
                    * (
                        self.learner_flops_per_state
                        + self.sparring_flops_per_state
                    )
                )
        else:
            self.fed_flops_per_step = None
        self.fed_flops_total = 0
        self.effective_flops_total = 0
        self._legal_counts = np.asarray(LEGAL_CANDIDATE_COUNTS, dtype=np.int64)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _make_track_inputs(
        self,
        boards,
        board_feat,
        valid,
        lines,
        landing,
        ctx,
        hold_onehot,
        pending,
        b2b,
        attacks,
        *,
        device: bool,
    ):
        if device:
            ctx_arg = mx.array(ctx, dtype=mx.float32)
            hold_arg = mx.array(hold_onehot, dtype=mx.float32)
        else:
            ctx_arg = ctx
            hold_arg = hold_onehot
        return self._TrackInputs(
            state_size=int(self.args.state_size),
            boards=boards,
            board_feat=board_feat,
            valid=valid,
            lines=lines,
            landing=landing,
            ctx=ctx_arg,
            hold_onehot=hold_arg,
            pending_garbage=pending,
            b2b=b2b,
            attacks_sent=attacks,
            attack_multiplier=float(self.args.attack_multiplier),
            opponent=None,
        )

    def _sparring_weights_list(self):
        """Live MLX weights for the ordered sparring model list (frozen)."""
        if not self._multi_sparring:
            return [self._load_weights(self.sparring)]
        return [self._load_weights(m) for m in self.sparring_models]

    def _score_one_track(self, states, valid, learner_weights, sparring_weights):
        """Reference path: one forward per (model, track), legacy `(B*40,D)`."""
        if len(sparring_weights) > 1:
            return self._score_one_track_multi(
                states, valid, learner_weights, sparring_weights
            )
        sparring_weights = sparring_weights[0]
        mode = self.infer_mode
        if mode == 'full':
            score_mode = 'reference'
            learner_mask = None
            sparring_mask = None
        else:
            score_mode = mode
            learner_mask = self._learner_mask
            sparring_mask = self._sparring_mask

        states_t = states[None]
        valid_t = valid[None]
        learner_vals = self._score_tracks(
            states_t, valid_t, learner_weights,
            env_mask=learner_mask, mode=score_mode,
        )[0]
        sparring_vals = self._score_tracks(
            states_t, valid_t, sparring_weights,
            env_mask=sparring_mask, mode=score_mode,
        )[0]
        vals = mx.where(self._is_sp_mx, sparring_vals, learner_vals)
        # score_tracks already returns exact float32 -1e30 for invalid slots
        # and env_mask-unselected envs; the old post-combine mask is
        # idempotent here and only adds one extra kernel per track.
        return _best_actions(vals)

    def _score_one_track_multi(self, states, valid, learner_weights,
                               sparring_weights):
        """Multi-sparring version of the reference one-track forward.

        Only used when --sparring-extra is given (full infer mode).  The
        learner is scored on all envs, then each sparring model's score
        replaces only its own assigned env rows.
        """
        mode = 'reference' if self.infer_mode == 'full' else self.infer_mode
        states_t = states[None]
        valid_t = valid[None]
        vals = self._score_tracks(
            states_t, valid_t, learner_weights,
            env_mask=None, mode=mode,
        )[0]
        for idx, sw in enumerate(sparring_weights):
            mask = self._sparring_model_masks[idx]
            sp_vals = self._score_tracks(
                states_t, valid_t, sw,
                env_mask=mask, mode=mode,
            )[0]
            # One-track values are (B, 40); the cached mask is (1, B, 1).
            vals = mx.where(
                self._sparring_model_masks_mx[idx][0], sp_vals, vals
            )
        return _best_actions(vals)

    def _score_two_tracks(self, states_curr, states_swap, v_curr, v_swap,
                          p_curr, p_swap, learner_weights, sparring_weights):
        """B4/B3 two-track path: T=2 current+swap, one call per model.

        ``subset`` applies the role env_mask only; ``compact`` additionally
        compacts valid candidates into the fixed Agent-1 bucket ladder.  The
        M1 ``full`` path never enters this helper and keeps the per-track
        ``(B*40,D)`` reference forwards.
        """
        mode = self.infer_mode
        if mode not in ('subset', 'compact'):
            raise ValueError(f"unexpected two-track infer mode {mode!r}")
        if len(sparring_weights) > 1:
            return self._score_two_tracks_multi(
                states_curr, states_swap, v_curr, v_swap,
                p_curr, p_swap, learner_weights, sparring_weights,
            )
        sparring_weights = sparring_weights[0]
        n_l = int(self._learner_mask.sum())
        n_s = int(self._sparring_mask.sum())
        # Capacity is computed per model from host p_curr/p_swap + its own
        # env mask.  Training computes the swap track for every env, so
        # swap_mask=None (defaults to env_mask) is the correct upper bound.
        cap_l = self._candidate_upper(
            p_curr, self._learner_mask, swap_piece_ids=p_swap
        )
        cap_s = self._candidate_upper(
            p_curr, self._sparring_mask, swap_piece_ids=p_swap
        )
        states = mx.stack([states_curr, states_swap], axis=0)
        valid = mx.stack([v_curr, v_swap], axis=0)
        if mode == 'subset':
            scores_learner = self._score_tracks(
                states, valid, learner_weights,
                env_mask=self._learner_mask, mode='subset',
            )
            scores_sparring = self._score_tracks(
                states, valid, sparring_weights,
                env_mask=self._sparring_mask, mode='subset',
            )
            self._m2_last = {
                'mode': 'subset',
                'n_l': n_l, 'n_s': n_s,
                'upper_l': int(cap_l), 'upper_s': int(cap_s),
                'fed_l': 2 * 40 * n_l, 'fed_s': 2 * 40 * n_s,
            }
        else:
            # Learner: use candidate_upper but never a bucket below the fixed
            # ladder floor (the observed canonical upper is always inside the
            # 5632 rung).  Sparring: pin to its top rung (896 for n=13) so the
            # canonical run compiles only two compact forward shapes; the
            # extra fed rows are tiny for the 256-wide sparring net.
            cap_l = max(int(cap_l), int(self._learner_min_bucket))
            cap_s = int(self._sparring_top_bucket)
            # QA A/B: static-slot host-index compact gave only ~0.05 ms/step
            # (below the 0.2 ms/step threshold) while adding host validation;
            # keep the validated argsort compact path (Agent1's default).
            scores_learner = self._score_tracks(
                states, valid, learner_weights,
                env_mask=self._learner_mask, mode='compact',
                capacity=cap_l,
            )
            scores_sparring = self._score_tracks(
                states, valid, sparring_weights,
                env_mask=self._sparring_mask, mode='compact',
                capacity=cap_s,
            )
            bucket_l = int(self._compact_capacity(
                p_curr, self._learner_mask, swap_piece_ids=p_swap
            ))
            bucket_s = cap_s
            fixed_n = 2 * self.B * 40
            self._m2_last = {
                'mode': 'compact',
                'n_l': n_l, 'n_s': n_s,
                'upper_l': int(cap_l), 'upper_s': int(cap_s),
                'bucket_l': bucket_l, 'bucket_s': bucket_s,
                'fed_l': min(bucket_l, fixed_n),
                'fed_s': min(bucket_s, fixed_n),
            }
        # (2,B,40); unselected envs are exact -1e30 from score_tracks and
        # are replaced by the other model's value for their selected envs.
        return mx.where(
            self._is_sp_mx[None, :, :], scores_sparring, scores_learner
        )

    def _score_two_tracks_multi(self, states_curr, states_swap, v_curr, v_swap,
                                p_curr, p_swap, learner_weights,
                                sparring_weights):
        """Multi-sparring T=2 subset/compact scoring.

        Each sparring model is scored only on its assigned env mask (so its
        candidate upper bound / compact bucket is computed from those envs);
        the per-model scores replace those rows in the combined score tensor.
        """
        mode = self.infer_mode
        n_l = int(self._learner_mask.sum())
        n_s = int(self._sparring_mask.sum())
        cap_l = self._candidate_upper(
            p_curr, self._learner_mask, swap_piece_ids=p_swap
        )
        states = mx.stack([states_curr, states_swap], axis=0)
        valid = mx.stack([v_curr, v_swap], axis=0)
        if mode == 'subset':
            scores = self._score_tracks(
                states, valid, learner_weights,
                env_mask=self._learner_mask, mode='subset',
            )
            upper_s = 0
            for idx, sw in enumerate(sparring_weights):
                mask = self._sparring_model_masks[idx]
                upper_s += int(self._candidate_upper(
                    p_curr, mask, swap_piece_ids=p_swap
                ))
                scores_m = self._score_tracks(
                    states, valid, sw, env_mask=mask, mode='subset',
                )
                scores = mx.where(
                    self._sparring_model_masks_mx[idx], scores_m, scores
                )
            self._m2_last = {
                'mode': 'subset',
                'n_l': n_l, 'n_s': n_s,
                'upper_l': int(cap_l), 'upper_s': int(upper_s),
                'fed_l': 2 * 40 * n_l, 'fed_s': 2 * 40 * n_s,
            }
            return scores
        # compact
        cap_l = max(int(cap_l), int(self._learner_min_bucket))
        scores = self._score_tracks(
            states, valid, learner_weights,
            env_mask=self._learner_mask, mode='compact',
            capacity=cap_l,
        )
        upper_s = 0
        bucket_s = 0
        fed_s = 0
        fixed_n = 2 * self.B * 40
        for idx, sw in enumerate(sparring_weights):
            mask = self._sparring_model_masks[idx]
            upper_s += int(self._candidate_upper(
                p_curr, mask, swap_piece_ids=p_swap
            ))
            cap_m = int(self._compact_capacity(
                p_curr, mask, swap_piece_ids=p_swap
            )) if int(mask.sum()) else 0
            bucket_s += cap_m
            fed_s += min(cap_m, fixed_n)
            scores_m = self._score_tracks(
                states, valid, sw, env_mask=mask, mode='compact',
                capacity=cap_m,
            )
            scores = mx.where(
                self._sparring_model_masks_mx[idx], scores_m, scores
            )
        bucket_l = int(self._compact_capacity(
            p_curr, self._learner_mask, swap_piece_ids=p_swap
        ))
        self._m2_last = {
            'mode': 'compact',
            'n_l': n_l, 'n_s': n_s,
            'upper_l': int(cap_l), 'upper_s': int(upper_s),
            'bucket_l': bucket_l, 'bucket_s': int(bucket_s),
            'fed_l': min(bucket_l, fixed_n),
            'fed_s': int(fed_s),
        }
        return scores

    def _sample_stratified(self, trace: bool):
        """Exact copy of the old replay sampling order, plus optional indices."""
        replay = self.replay
        batch_size = int(self.args.train_batch_size)
        rng = self.rng
        if isinstance(replay, TriEliteReplay):
            attack_ratio = float(self.args.elite_ratio)
            dredge_ratio = float(self.args.dredge_ratio)
            wanted_attack = int(round(batch_size * attack_ratio))
            wanted_dredge = int(round(batch_size * dredge_ratio))
            attack_size = replay.attack_elite.size
            dredge_size = replay.dredge_elite.size
            actual_attack = (
                min(wanted_attack, attack_size) if attack_size >= 16 else 0
            )
            actual_dredge = (
                min(wanted_dredge, dredge_size) if dredge_size >= 16 else 0
            )
            actual_normal = batch_size - actual_attack - actual_dredge
            idx_norm = replay.normal.sample_indices(actual_normal, rng)
            idx_attack = np.empty(0, dtype=np.int64)
            idx_dredge = np.empty(0, dtype=np.int64)
            s_parts = [replay.normal.states[idx_norm]]
            ns_parts = [replay.normal.next_states[idx_norm]]
            r_parts = [replay.normal.rewards[idx_norm]]
            d_parts = [replay.normal.dones[idx_norm]]
            if actual_attack > 0:
                idx_attack = replay.attack_elite.sample_indices(actual_attack, rng)
                s_parts.append(replay.attack_elite.states[idx_attack])
                ns_parts.append(replay.attack_elite.next_states[idx_attack])
                r_parts.append(replay.attack_elite.rewards[idx_attack])
                d_parts.append(replay.attack_elite.dones[idx_attack])
            if actual_dredge > 0:
                idx_dredge = replay.dredge_elite.sample_indices(actual_dredge, rng)
                s_parts.append(replay.dredge_elite.states[idx_dredge])
                ns_parts.append(replay.dredge_elite.next_states[idx_dredge])
                r_parts.append(replay.dredge_elite.rewards[idx_dredge])
                d_parts.append(replay.dredge_elite.dones[idx_dredge])
            s_all = np.concatenate(s_parts, axis=0)
            ns_all = np.concatenate(ns_parts, axis=0)
            r_all = np.concatenate(r_parts, axis=0)
            d_all = np.concatenate(d_parts, axis=0)
            info = {
                'layout': 'tri',
                'normal': idx_norm.copy(),
                'attack': idx_attack.copy(),
                'dredge': idx_dredge.copy(),
                'counts': {
                    'normal': int(actual_normal),
                    'attack': int(actual_attack),
                    'dredge': int(actual_dredge),
                },
            }
        else:
            wanted_elite = int(round(batch_size * float(self.args.elite_ratio)))
            elite_size = replay.elite.size
            actual_elite = (
                min(wanted_elite, elite_size) if elite_size >= 32 else 0
            )
            actual_normal = batch_size - actual_elite
            idx_norm = replay.normal.sample_indices(actual_normal, rng)
            idx_elite = np.empty(0, dtype=np.int64)
            s_parts = [replay.normal.states[idx_norm]]
            ns_parts = [replay.normal.next_states[idx_norm]]
            r_parts = [replay.normal.rewards[idx_norm]]
            d_parts = [replay.normal.dones[idx_norm]]
            if actual_elite > 0:
                idx_elite = replay.elite.sample_indices(actual_elite, rng)
                s_parts.append(replay.elite.states[idx_elite])
                ns_parts.append(replay.elite.next_states[idx_elite])
                r_parts.append(replay.elite.rewards[idx_elite])
                d_parts.append(replay.elite.dones[idx_elite])
            s_all = np.concatenate(s_parts, axis=0)
            ns_all = np.concatenate(ns_parts, axis=0)
            r_all = np.concatenate(r_parts, axis=0)
            d_all = np.concatenate(d_parts, axis=0)
            info = {
                'layout': 'dual',
                'normal': idx_norm.copy(),
                'elite': idx_elite.copy(),
                'counts': {
                    'normal': int(actual_normal),
                    'elite': int(actual_elite),
                },
            }
        s_b = mx.array(s_all, dtype=mx.float32)
        ns_b = mx.array(ns_all, dtype=mx.float32)
        r_b = mx.array(r_all, dtype=mx.float32)
        d_b = mx.array(d_all, dtype=mx.float32)
        # Diagnostics always track the actual sampled tier counts (cheap
        # host-side bookkeeping; does not touch the training RNG).
        self._diag.record_sample(info['counts'], info['layout'])
        return s_b, ns_b, r_b, d_b, (info if trace else None)

    def _replay_sizes(self) -> dict[str, int]:
        replay = self.replay
        out = {
            'normal': int(replay.normal_size),
            'elite': int(replay.elite_size),
            'total': int(replay.total_size),
        }
        if isinstance(replay, TriEliteReplay):
            out['attack'] = int(replay.attack_size)
            out['dredge'] = int(replay.dredge_size)
        return out

    # ------------------------------------------------------------------
    # one complete global step
    # ------------------------------------------------------------------
    def step(self) -> StepTrace:
        args = self.args
        B = self.B
        trace = self.trace
        profile = self.profile_enabled
        t_step0 = time.perf_counter()
        if profile:
            _prof = self.profile
            _prof_last = [time.perf_counter()]

            def mark(_name: str) -> None:
                _now = time.perf_counter()
                _prof[_name] = _prof.get(_name, 0.0) + (_now - _prof_last[0])
                _prof_last[0] = _now
        else:
            mark = None
        rollout_syncs = 0
        update_syncs = 0

        self.global_step += 1
        global_step = self.global_step
        completed_before = self.completed_matches
        cur_eps = max(
            args.epsilon_min,
            args.epsilon - (args.epsilon - args.epsilon_min) * (
                self.completed_matches / max(1, args.epsilon_decay_episodes)
            ),
        )
        self.cur_eps = cur_eps

        trace_data: dict[str, Any] = {}
        if trace:
            hold_before = _hold_to_array(self.hold_pieces)
            ptrs_before = self.ptrs.copy()
            prev_before = self.prev_states.copy()
            rng_before = _rng_state(self.rng)
            arena_before = _rng_state(self.arena.rng)

        # 1. Piece stream refill (only before gather; carry buffer preserved by
        #    reusing the old SevenBagStream object).
        if np.max(self.ptrs) >= CHUNK_LEN:
            raw_pairs = self.stream.next(CHUNK_LEN + CHUNK_EXTRA)
            for p in range(self.num_pairs):
                self.raw_pieces[:, p * 2] = raw_pairs[:, p]
                self.raw_pieces[:, p * 2 + 1] = raw_pairs[:, p]
            for b_i in range(B):
                self.ctx_np[:, b_i, :] = compute_lookahead_context(
                    self.raw_pieces[:, b_i:b_i + 1],
                    steps=CHUNK_LEN + CTX_EXTRA,
                )[:, 0, :]
            self.ptrs[:] = 0
        if trace:
            rng_after_refill = _rng_state(self.rng)

        # 2. Gather per-env pieces / context.
        p_curr = self.raw_pieces[self.ptrs, self._cols].astype(np.int32)
        p_next = self.raw_pieces[self.ptrs + 1, self._cols].astype(np.int32)
        ctx_curr = self.ctx_np[self.ptrs, self._cols].astype(np.float32)

        pending_now = self.arena.pending_garbage
        b2b_now = self.arena.b2b
        attacks_now = self.arena.attacks_sent
        if profile:
            mark('gather')

        # 3. Track 1 (current piece): full-B features, then per-model forward.
        f_curr, v_curr, l_curr, m_curr, off_curr, land_curr = self.engine.step_compact(
            self.boards, mx.array(p_curr, dtype=mx.int32)
        )
        h_vec = _encode_hold_onehot_batch(self.hold_pieces)
        device_feats = int(args.state_size) == 78
        track_curr = self._make_track_inputs(
            boards=(self.boards if device_feats else self.boards_host),
            board_feat=f_curr,
            valid=v_curr,
            lines=l_curr,
            landing=land_curr,
            ctx=ctx_curr,
            hold_onehot=h_vec,
            pending=pending_now,
            b2b=b2b_now,
            attacks=attacks_now,
            device=device_feats,
        )
        states_curr = self._build_train_states(track_curr)
        if profile:
            mark('feat_curr')
        if self.infer_mode == 'full':
            learner_weights = self._load_weights(self.agent)
            sparring_weights = self._sparring_weights_list()
            if profile:
                mark('load_weights')
            best_pick_curr, best_val_curr = self._score_one_track(
                states_curr, v_curr, learner_weights, sparring_weights
            )
            if profile:
                mark('score_curr')

        # 4. Track 2 (swap / hold): swap piece, ctx and hold one-hot are NOT
        #    copies of track 1 (empty hold uses ptr+1 / p_next; held one-hot is
        #    the current piece).
        p_swap = np.array(
            [
                (p_next[b_i] if self.hold_pieces[b_i] is None
                 else self.hold_pieces[b_i])
                for b_i in range(B)
            ],
            dtype=np.int32,
        )
        swap_ctx = np.array(
            [
                (self.ctx_np[self.ptrs[b_i] + 1, b_i]
                 if self.hold_pieces[b_i] is None else ctx_curr[b_i])
                for b_i in range(B)
            ],
            dtype=np.float32,
        )
        f_swap, v_swap, l_swap, m_swap, off_swap, land_swap = self.engine.step_compact(
            self.boards, mx.array(p_swap, dtype=mx.int32)
        )
        h_vec_s = _encode_hold_onehot_batch([p_curr[b_i] for b_i in range(B)])
        track_swap = self._make_track_inputs(
            boards=(self.boards if device_feats else self.boards_host),
            board_feat=f_swap,
            valid=v_swap,
            lines=l_swap,
            landing=land_swap,
            ctx=swap_ctx,
            hold_onehot=h_vec_s,
            pending=pending_now,
            b2b=b2b_now,
            attacks=attacks_now,
            device=device_feats,
        )
        states_swap = self._build_train_states(track_swap)
        if profile:
            mark('feat_swap')
        if self.infer_mode == 'full':
            best_pick_swap, best_val_swap = self._score_one_track(
                states_swap, v_swap, learner_weights, sparring_weights
            )
            if profile:
                mark('score_swap')
        else:
            # B4/B3: both tracks are built first; each model scores both
            # tracks in one T=2 score_tracks call.
            learner_weights = self._load_weights(self.agent)
            sparring_weights = self._sparring_weights_list()
            if profile:
                mark('load_weights')
            pair_values = self._score_two_tracks(
                states_curr, states_swap, v_curr, v_swap,
                p_curr, p_swap, learner_weights, sparring_weights,
            )
            if profile:
                mark('score_pair')
            best_pick_curr, best_val_curr = _best_actions(pair_values[0])
            best_pick_swap, best_val_swap = _best_actions(pair_values[1])

        # 5. Hold decision (can_hold is always True in the trainer).
        use_hold = best_val_swap > best_val_curr
        chosen_picks = mx.where(use_hold, best_pick_swap, best_pick_curr)
        v_used = mx.where(use_hold[:, None], v_swap, v_curr)

        # Barrier #1: the only readback before epsilon.
        if self.infer_mode == 'compact':
            # Actual valid rows per role for the compact bucket accounting.
            # These reductions ride the existing barrier (no extra sync).
            vc_l = (
                mx.sum(v_curr.astype(mx.int32) * self._mask_l_mx)
                + mx.sum(v_swap.astype(mx.int32) * self._mask_l_mx)
            )
            vc_s = (
                mx.sum(v_curr.astype(mx.int32) * self._mask_s_mx)
                + mx.sum(v_swap.astype(mx.int32) * self._mask_s_mx)
            )
            mx.eval(use_hold, chosen_picks, v_used, vc_l, vc_s)
            rollout_syncs += 1
            valid_rows_l = int(np.asarray(vc_l))
            valid_rows_s = int(np.asarray(vc_s))
        else:
            mx.eval(use_hold, chosen_picks, v_used)
            rollout_syncs += 1
            valid_rows_l = None
            valid_rows_s = None
        use_hold_np = np.asarray(use_hold, dtype=bool)
        chosen_picks_greedy = np.asarray(chosen_picks, dtype=np.int32)
        v_used_np = np.asarray(v_used, dtype=bool)
        if self.infer_mode == 'compact' and self._m2_last is not None:
            _m = self._m2_last
            if (valid_rows_l > _m['upper_l'] or valid_rows_l > _m['fed_l']
                    or valid_rows_s > _m['upper_s']
                    or valid_rows_s > _m['fed_s']):
                raise RuntimeError(
                    "compact bucket capacity is smaller than actual valid rows: "
                    f"learner valid={valid_rows_l} upper={_m['upper_l']} "
                    f"fed={_m['fed_l']}; sparring valid={valid_rows_s} "
                    f"upper={_m['upper_s']} fed={_m['fed_s']}"
                )
        if profile:
            mark('barrier1')

        # 6. Epsilon-greedy: interleaved random()/choice() per non-sparring env.
        chosen_picks_np = chosen_picks_greedy.copy()
        explored = np.zeros(B, dtype=bool)
        epsilon_hit = np.zeros(B, dtype=bool)
        for b_i in range(B):
            if not self.is_sparring_env[b_i] and self.rng.random() < cur_eps:
                epsilon_hit[b_i] = True
                valid_actions = np.where(v_used_np[b_i])[0]
                if len(valid_actions) > 0:
                    chosen_picks_np[b_i] = int(self.rng.choice(valid_actions))
                    explored[b_i] = True
        if trace:
            rng_after_epsilon = _rng_state(self.rng)
        chosen_picks_mx = mx.array(chosen_picks_np, dtype=mx.int32)
        if profile:
            mark('epsilon')

        # 7. Execute: lock selected board, gather per-env lines/filled/valid and
        #    the chosen next state.  `placed_pieces` is computed on the host
        #    from the same greedy track (no device scalar read).
        placed_pieces_np = np.where(use_hold_np, p_swap, p_curr).astype(np.int32)
        m_used = mx.where(use_hold[:, None, None], m_swap, m_curr)
        off_used = mx.where(use_hold[:, None, None, None], off_swap, off_curr)
        land_used = mx.where(use_hold[:, None], land_swap, land_curr)
        next_boards, _, _ = self.engine.select_board(
            self.boards,
            mx.array(placed_pieces_np, dtype=mx.int32),
            chosen_picks_mx,
            m_used,
            off_used,
            land_used,
            v_used,
        )
        l_chosen = mx.where(use_hold[:, None], l_swap, l_curr)
        lines_c = mx.take_along_axis(
            l_chosen, chosen_picks_mx[:, None], axis=1
        )[:, 0]
        f_chosen = mx.where(use_hold[:, None, None], f_swap, f_curr)
        filled_c = mx.take_along_axis(
            f_chosen[:, :, 3], chosen_picks_mx[:, None], axis=1
        )[:, 0]
        valid_c = mx.take_along_axis(
            v_used, chosen_picks_mx[:, None], axis=1
        )[:, 0]
        next_states_f = mx.where(
            use_hold[:, None, None], states_swap, states_curr
        )
        next_states_chosen = mx.take_along_axis(
            next_states_f, chosen_picks_mx[:, None, None], axis=1
        )[:, 0, :]

        # Barrier #2: everything read after this is already materialised.
        mx.eval(
            next_boards,
            lines_c,
            filled_c,
            valid_c,
            next_states_chosen,
        )
        rollout_syncs += 1
        lines_cleared = np.asarray(lines_c, dtype=np.int32)
        total_filled = np.asarray(filled_c, dtype=np.float32)
        v_chosen = np.asarray(valid_c, dtype=bool)
        next_states_np = np.asarray(next_states_chosen, dtype=np.float32)
        boards_np = np.asarray(next_boards, dtype=np.int32)
        is_pc = (lines_cleared > 0) & (total_filled == 0.0)
        top_outs = ~v_chosen

        # 8. Hold/pointer update (uses the pre-epsilon greedy use_hold), all ptrs
        #    advance exactly once; pair resets do NOT reset ptrs.
        for b_i in np.nonzero(use_hold_np)[0]:
            self.hold_pieces[b_i] = int(p_curr[b_i])
        self.can_hold[:] = True
        self.ptrs += 1
        if profile:
            mark('select_barrier2')

        # 9. Battle arena.  Snapshot the pre-resolution queue/counters first:
        #    process_step cancels pending and pushes garbage, and may flip
        #    top_outs in place when incoming garbage kills a player.
        pending_before = self.arena.pending_garbage.copy()
        b2b_before = self.arena.b2b.copy()
        wins_before = self.arena.wins.copy()
        losses_before = self.arena.losses.copy()
        if self.arena.multitask_single_envs == 0:
            # Vectorised exact equivalent (CPU-fuzzed against process_step for
            # state, outputs and RNG consumption); keeps the same RNG order.
            updated_boards, atks, dredged, match_dones, battle_rewards = (
                _fast_process_step(
                    self.arena, boards_np, lines_cleared, is_pc, top_outs
                )
            )
        else:
            updated_boards, atks, dredged, match_dones, battle_rewards = (
                self.arena.process_step(
                    boards_np, lines_cleared, is_pc, top_outs
                )
            )
        top_outs_post = top_outs.copy() if trace else None
        if trace:
            arena_after_process = _rng_state(self.arena.rng)
        if profile:
            mark('arena')

        # 10. Rewards and transitions, learner envs in ascending order.
        pre_states_snapshot = self.prev_states.copy()
        _src = self.prev_states if args.legacy_aliased else pre_states_snapshot
        trans_s: list[np.ndarray] = []
        trans_ns: Any = []
        trans_r: Any = []
        trans_d: Any = []
        trans_dredge: Any = []
        reward_base_list: Any = []
        reward_total_list: Any = []
        is_drg_list: Any = []
        won_list: Any = []
        lost_list: Any = []
        reward_scale = self.reward_scale
        if self.args.reward == 's4_hold_v3':
            # Vectorised exact s4_hold_v3 over learner envs; see
            # _s4_hold_v3_batch (CPU-fuzzed bitwise against rewards.s4_hold_v3).
            learner = self.learner_envs
            vls = self.prev_states[learner]
            nxs = next_states_np[learner]
            nl_a = lines_cleared[learner]
            r_base_arr = _s4_hold_v3_batch(
                v_chosen[learner],
                nl_a,
                nxs[:, 4],
                nxs[:, 1].astype(np.int64),
                vls[:, 1].astype(np.int64),
                is_pc[learner],
                use_hold_np[learner],
                placed_pieces_np[learner] == 0,
                vls,
                nxs,
            )
            r_total_arr = (
                r_base_arr
                + args.arena_scale * battle_rewards[learner].astype(np.float64)
            )
            if reward_scale != 1.0:
                r_total_arr = r_total_arr * reward_scale
            raw_dredge = (
                (dredged[learner] >= 2)
                | ((dredged[learner] >= 1) & (nl_a >= 2))
                | ((battle_rewards[learner] >= 16.0) & (nl_a > 0))
            )
            if trace:
                reward_base_list = r_base_arr
                reward_total_list = r_total_arr
                is_drg_list = raw_dredge
                won_list = self.arena.wins[learner] > wins_before[learner]
                lost_list = self.arena.losses[learner] > losses_before[learner]
            if self.n_step == 1:
                # Legacy 1-step path (unchanged).
                trans_s = [_src[int(b_i)] for b_i in learner]
                trans_ns = nxs
                trans_r = r_total_arr
                trans_d = np.where(
                    match_dones[learner], 1.0, 0.0
                ).astype(np.float64)
                trans_dredge = raw_dredge
            else:
                # v2 n-step semantics: per-learner-env ring buffer of raw
                # (s, r, d, ns, is_drg); emit oldest when full or flush on
                # terminal with truncated returns.
                for _i, _b in enumerate(learner):
                    _b = int(_b)
                    _buf = self.n_step_buffers.setdefault(_b, [])
                    emitted = _nstep_push(
                        _buf,
                        pre_states_snapshot[_b].copy(),
                        float(r_total_arr[_i]),
                        bool(match_dones[_b]),
                        next_states_np[_b].copy(),
                        bool(raw_dredge[_i]),
                        self.n_step, float(args.discount),
                    )
                    for _es, _ens, _er, _ed, _edrg in emitted:
                        trans_s.append(_es)
                        trans_ns.append(_ens)
                        trans_r.append(_er)
                        trans_d.append(_ed)
                        trans_dredge.append(_edrg)
        else:
            raw_s: list[Any] = []
            raw_ns: list[Any] = []
            raw_r: list[float] = []
            raw_d: list[bool] = []
            raw_drg: list[bool] = []
            for b_i in self.learner_envs:
                is_valid = bool(v_chosen[b_i])
                nl = int(lines_cleared[b_i])
                max_h = float(next_states_np[b_i, 4])
                holes_after = int(next_states_np[b_i, 1])
                p_name = PIECE_NAMES[int(placed_pieces_np[b_i])]
                won = int(self.arena.wins[b_i]) > int(wins_before[b_i])
                lost = int(self.arena.losses[b_i]) > int(losses_before[b_i])
                if not is_valid:
                    r_ev = RewardEvent(
                        valid_placement=False, terminal=True,
                        max_height=20.0, win=won, loss=lost,
                    )
                    r_base = self.reward_fn(r_ev)['total']
                else:
                    r_ev = RewardEvent(
                        valid_placement=True, lines_cleared=nl, max_height=max_h,
                        holes=holes_after, perfect_clear=bool(is_pc[b_i]),
                        from_hold=bool(use_hold_np[b_i]), piece_type=p_name,
                        pre_state=self.prev_states[b_i],
                        next_state=next_states_np[b_i],
                        pending_garbage=int(pending_before[b_i]),
                        b2b_before=int(b2b_before[b_i]),
                        win=won, loss=lost,
                        garbage_cleared=int(dredged[b_i]),
                    )
                    r_base = self.reward_fn(r_ev)['total']
                r_total = r_base + args.arena_scale * float(battle_rewards[b_i])
                if reward_scale != 1.0:
                    r_total = r_total * reward_scale
                d = bool(match_dones[b_i])
                # S9.1 strict filtering: reject flat 1-line clearing, accept
                # multi-line dredge or heavy offset/attack outcomes.
                is_drg = (
                    (int(dredged[b_i]) >= 2)
                    or (int(dredged[b_i]) >= 1 and nl >= 2)
                    or (float(battle_rewards[b_i]) >= 16.0 and nl > 0)
                )
                if trace:
                    reward_base_list.append(float(r_base))
                    reward_total_list.append(float(r_total))
                    is_drg_list.append(bool(is_drg))
                    won_list.append(bool(won))
                    lost_list.append(bool(lost))
                if self.n_step == 1:
                    # Legacy 1-step path (unchanged).
                    trans_ns.append(next_states_np[b_i])
                    trans_s.append(_src[b_i])
                    trans_r.append(r_total)
                    trans_d.append(1.0 if d else 0.0)
                    trans_dredge.append(is_drg)
                else:
                    raw_s.append(pre_states_snapshot[b_i].copy())
                    raw_ns.append(next_states_np[b_i].copy())
                    raw_r.append(float(r_total))
                    raw_d.append(d)
                    raw_drg.append(bool(is_drg))
            if self.n_step > 1:
                for b_i, _rs, _rr, _rd, _rns, _rdrg in zip(
                    self.learner_envs, raw_s, raw_r, raw_d, raw_ns, raw_drg
                ):
                    _buf = self.n_step_buffers.setdefault(int(b_i), [])
                    emitted = _nstep_push(
                        _buf, _rs, _rr, _rd, _rns, _rdrg,
                        self.n_step, float(args.discount),
                    )
                    for _es, _ens, _er, _ed, _edrg in emitted:
                        trans_s.append(_es)
                        trans_ns.append(_ens)
                        trans_r.append(_er)
                        trans_d.append(_ed)
                        trans_dredge.append(_edrg)
        if profile:
            mark('reward')

        # 11. Whole-array overwrite, then pair reset/cheese (pair ascending,
        #     completed_matches incremented before each probability draw).
        self.prev_states[:] = next_states_np
        finished_pairs: list[int] = []
        reset_envs: list[int] = []
        cheese_prob_list: list[float] = []
        cheese_used_list: list[bool] = []
        cheese_rows_list: list[int] = []
        cheese_boards: list[np.ndarray] = []
        for p in range(self.num_pairs):
            p_a = p * 2
            p_b = p * 2 + 1
            if match_dones[p_a]:
                self.completed_matches += 1
                cur_cheese_prob = (
                    0.10 if self.completed_matches < 300 else args.cheese_prob
                )
                use_cheese = args.cheese_curriculum and (
                    self.rng.random() < cur_cheese_prob
                )
                num_rows = 0
                if use_cheese:
                    num_rows = int(self.rng.integers(4, 9))
                    cheese_b = self.arena.generate_cheese_board(num_rows=num_rows)
                else:
                    cheese_b = np.zeros((20, 10), dtype=np.int32)
                for env_i in (p_a, p_b):
                    updated_boards[env_i] = cheese_b.copy()
                    self.hold_pieces[env_i] = None
                    self.can_hold[env_i] = True
                    self.prev_states[env_i] = np.zeros(
                        int(args.state_size), dtype=np.float32
                    )
                    self.prev_states[env_i, 44] = 1.0
                    reset_envs.append(env_i)
                if trace:
                    finished_pairs.append(p)
                    cheese_prob_list.append(float(cur_cheese_prob))
                    cheese_used_list.append(bool(use_cheese))
                    cheese_rows_list.append(int(num_rows))
                    cheese_boards.append(cheese_b.copy())
        if trace:
            rng_after_cheese = _rng_state(self.rng)
            arena_after_cheese = _rng_state(self.arena.rng)
        if profile:
            mark('reset')

        self.boards = mx.array(updated_boards, dtype=mx.int32)
        self.boards_host = updated_boards

        # 12. Replay add.  For --legacy-aliased this is the exact point where
        #     the old code materialises the views (after overwrite + reset).
        replay_added = len(trans_s)
        if trans_s:
            s_arr = np.array(trans_s, dtype=np.float32)
            ns_arr = np.array(trans_ns, dtype=np.float32)
            r_arr = np.array(trans_r, dtype=np.float32)
            d_arr = np.array(trans_d, dtype=np.float32)
            if args.state_size == 78 and isinstance(self.replay, TriEliteReplay):
                self.replay.add_batch(
                    s_arr, ns_arr, r_arr, d_arr,
                    is_dredge_or_defense=np.array(trans_dredge, dtype=bool),
                )
            else:
                self.replay.add_batch(s_arr, ns_arr, r_arr, d_arr)
        else:
            s_arr = ns_arr = r_arr = d_arr = None
        replay_sizes = self._replay_sizes() if trace else None
        if profile:
            mark('replay')

        # Phase timing: rollout ends here; the training block is timed as update.
        t_rollout_end = time.perf_counter()
        self.rollout_wall_s += t_rollout_end - t_step0

        # 13. Conditional training update.
        train_count_before = self.train_count
        train_block_entered = bool(
            global_step % args.train_freq == 0
            and self.replay.total_size >= args.train_batch_size
        )
        train_batches_run = 0
        sampled_indices: list[dict[str, Any]] = []
        loss_last = None
        raw_last = (None, None, None)
        target_updated = False
        if train_block_entered:
            lr_now = self._compute_lr()
            self.current_lr = lr_now
            for _ in range(args.train_batches):
                s_b, ns_b, r_b, d_b, idx_info = self._sample_stratified(trace)
                if profile:
                    mark('sample')
                if trace and idx_info is not None:
                    sampled_indices.append(idx_info)
                v_agent = self.agent.values_mlx(ns_b)
                if args.target_mode == 'target':
                    nq = self.target.values_mlx(ns_b)
                else:
                    nq = mx.minimum(v_agent, self.target.values_mlx(ns_b))
                if self.n_step == 1:
                    # Legacy 1-step target expression (unchanged).
                    y = mx.where(d_b > 0, r_b, r_b + args.discount * nq)
                else:
                    # n-step bootstrap is at t+n: discount ** n.
                    y = mx.where(
                        d_b > 0, r_b, r_b + self._bootstrap_gamma * nq
                    )
                if args.target_clip > 0.0:
                    y = mx.clip(y, -args.target_clip, args.target_clip)
                # Three legacy diagnostic readings.  By default they share one
                # mx.eval with the async training update (one update sync);
                # FAST_TRAINER_SPLIT_UPDATE=1 restores the M1 two-sync form
                # for A/B.  Diagnostics still read the pre-update weights.
                abs_err = mx.abs(y - v_agent)
                diag_v = mx.mean(v_agent)
                diag_r = mx.mean(r_b)
                diag_e = mx.mean(abs_err)
                train_kwargs = dict(
                    learning_rate=lr_now,
                    anchor_weights=self.anchor_weights,
                    anchor_reg=args.anchor_reg,
                    track_grad_norm=True,
                )
                if self.loss_type == 'huber':
                    train_kwargs['loss_type'] = 'huber'
                    train_kwargs['huber_delta'] = self.huber_delta
                if self._split_update:
                    mx.eval(diag_v, diag_r, diag_e, v_agent, abs_err)
                    update_syncs += 1
                    _ve = float(np.asarray(diag_v))
                    _re = float(np.asarray(diag_r))
                    _ee = float(np.asarray(diag_e))
                else:
                    loss_lazy = self.agent.train_batch_async(s_b, y, **train_kwargs)
                    # One barrier: diagnostics + optimizer update + refreshed
                    # parameters/state.  Diagnostics read the pre-update
                    # inference weights; the update graph is independent.
                    mx.eval(
                        diag_v, diag_r, diag_e, v_agent, abs_err, loss_lazy,
                        self.agent._train_model.parameters(),
                        self.agent._optimizer.state,
                        self.agent.last_grad_norm,
                    )
                    update_syncs += 1
                    _ve = float(np.asarray(diag_v))
                    _re = float(np.asarray(diag_r))
                    _ee = float(np.asarray(diag_e))
                self._diag.record_batch(
                    np.asarray(v_agent, dtype=np.float32),
                    np.asarray(abs_err, dtype=np.float32),
                )
                if profile:
                    mark('diag')
                # EMA init uses the pre-increment train_count: with
                # train_batches > 1 every inner batch of the first training
                # step sees train_count == 0 and overwrites the EMA in turn.
                if self.train_count == 0:
                    self.diag_v_ema = _ve
                    self.diag_r_ema = _re
                    self.diag_err_ema = _ee
                else:
                    self.diag_v_ema = 0.99 * self.diag_v_ema + 0.01 * _ve
                    self.diag_r_ema = 0.99 * self.diag_r_ema + 0.01 * _re
                    self.diag_err_ema = 0.99 * self.diag_err_ema + 0.01 * _ee
                if self._split_update:
                    loss = self.agent.train_batch(s_b, y, **train_kwargs)
                    update_syncs += 1
                else:
                    # Mirror MLXValueModel.sync_train_state without a second
                    # mx.eval (parameters/optimizer state were evaluated above).
                    self.agent.weights = []
                    for _layer in self.agent._train_model.layers:
                        if hasattr(_layer, 'weight'):
                            self.agent.weights.extend(
                                [_layer.weight.T, _layer.bias]
                            )
                    loss = float(np.asarray(loss_lazy))
                # Pre-clip global gradient norm of this online update (lazy
                # scalar already evaluated by the barrier / sync above).
                self._diag.record_grad_norm(
                    float(np.asarray(self.agent.last_grad_norm))
                )
                if profile:
                    mark('train_batch')
                loss_last = loss
                raw_last = (_ve, _re, _ee)
                train_batches_run += 1
            self.train_count += 1
            if self.tau > 0.0:
                # Polyak soft target update after each training update; the
                # legacy hard sync is bypassed when tau > 0 (v2 semantics).
                _tw = self.target.get_weights()
                _aw = self.agent.get_weights()
                self.target.set_weights([
                    (1.0 - self.tau) * t + self.tau * a
                    for t, a in zip(_tw, _aw)
                ])
                if profile:
                    mark('target')
                update_syncs += 1
                target_updated = True
            elif self.train_count % args.target_update_freq == 0:
                self.target.set_weights(self.agent.get_weights())
                if profile:
                    mark('target')
                update_syncs += 1
                target_updated = True
            if self.ema_weights is not None:
                _aw = self.agent.get_weights()
                for _i, _w in enumerate(_aw):
                    self.ema_weights[_i] = (
                        self.ema_decay * self.ema_weights[_i]
                        + (1.0 - self.ema_decay) * _w
                    )
        if trace:
            rng_after_replay_sample = _rng_state(self.rng)

        t_step_end = time.perf_counter()
        self.update_wall_s += t_step_end - t_rollout_end
        self.train_wall_s += t_step_end - t_step0
        if len(self.first_20_step_wall_s) < 20:
            self.first_20_step_wall_s.append(t_step_end - t_step0)
        if profile:
            self.profile['total'] = self.profile.get('total', 0.0) + (
                t_step_end - t_step0
            )

        # 14. Counters.
        self.rollout_syncs_last = rollout_syncs
        self.update_syncs_last = update_syncs
        self.rollout_syncs_total += rollout_syncs
        self.update_syncs_total += update_syncs
        self.full_syncs_max = max(self.full_syncs_max, rollout_syncs + update_syncs)
        self.total_env_steps += B
        self.valid_pieces_total += int(np.count_nonzero(v_chosen))
        # FLOP accounting.  full: constant fed = 2 tracks x all B x (learner +
        # sparring); effective = theoretical valid candidates per role.
        # subset/compact: fed/effective rows come from _m2_last (+ actual valid
        # rows read in barrier #1 for compact).
        if self.infer_mode == 'full':
            if self.fed_flops_per_step is not None:
                self.fed_flops_total += self.fed_flops_per_step
            vcount = (
                self._legal_counts[p_curr.astype(np.int64)]
                + self._legal_counts[p_swap.astype(np.int64)]
            )
            eff = int(
                np.sum(vcount[~self.is_sparring_env])
                * self.learner_flops_per_state
            )
            if self._multi_sparring:
                for _mask, _flops in zip(
                    self._sparring_model_masks, self._sparring_model_flops
                ):
                    eff += int(np.sum(vcount[_mask]) * _flops)
            else:
                eff += int(
                    np.sum(vcount[self.is_sparring_env])
                    * self.sparring_flops_per_state
                )
            self.effective_flops_total += eff
        elif self._m2_last is not None:
            _m = self._m2_last
            if self.infer_mode == 'compact':
                vl = int(valid_rows_l)
                vs = int(valid_rows_s)
            else:
                # subset: no extra device sums; candidate_upper equals the
                # actual valid rows except in top-out cases (upper bound).
                vl = int(_m['upper_l'])
                vs = int(_m['upper_s'])
            fed_l = int(_m['fed_l'])
            fed_s = int(_m['fed_s'])
            self.m2_steps += 1
            self.m2_fed_rows_total += fed_l + fed_s
            self.m2_valid_rows_total += vl + vs
            self.m2_bucket_l_total += fed_l
            self.m2_bucket_s_total += fed_s
            self.m2_valid_l_total += vl
            self.m2_valid_s_total += vs
            self.m2_padded_rows_total += max(0, fed_l - vl) + max(0, fed_s - vs)
            self.m2_fed_flops_total += (
                fed_l * self.learner_flops_per_state
                + fed_s * self.sparring_flops_per_state
            )
            self.m2_valid_flops_total += (
                vl * self.learner_flops_per_state
                + vs * self.sparring_flops_per_state
            )

        # 15. Trace assembly (all copies; no effect on RNG/numerics/syncs).
        if trace:
            hold_after = _hold_to_array(self.hold_pieces)
            trace_data = dict(
                p_curr=p_curr.copy(),
                p_next=p_next.copy(),
                p_swap=p_swap.copy(),
                hold_before=hold_before,
                hold_after=hold_after,
                ptrs_before=ptrs_before,
                ptrs_after=self.ptrs.copy(),
                use_hold=use_hold_np.copy(),
                chosen_picks_greedy=chosen_picks_greedy.copy(),
                chosen_picks=chosen_picks_np.copy(),
                explored=explored.copy(),
                epsilon_hit=epsilon_hit.copy(),
                v_used=v_used_np.copy(),
                placed_pieces=placed_pieces_np.copy(),
                lines_cleared=lines_cleared.copy(),
                is_pc=is_pc.copy(),
                top_outs=top_outs_post if top_outs_post is not None else top_outs.copy(),
                valid_chosen=v_chosen.copy(),
                arena_attacks=atks.copy(),
                arena_dredged=dredged.copy(),
                arena_match_rewards=battle_rewards.copy(),
                match_dones=match_dones.copy(),
                dones=match_dones.copy(),
                reward_base=np.asarray(reward_base_list, dtype=np.float64),
                reward_total=np.asarray(reward_total_list, dtype=np.float64),
                is_drg=np.asarray(is_drg_list, dtype=bool),
                won=np.asarray(won_list, dtype=bool),
                lost=np.asarray(lost_list, dtype=bool),
                trans_s=(s_arr.copy() if s_arr is not None else None),
                trans_ns=(ns_arr.copy() if ns_arr is not None else None),
                trans_r=(r_arr.copy() if r_arr is not None else None),
                trans_d=(d_arr.copy() if d_arr is not None else None),
                trans_dredge=np.asarray(trans_dredge, dtype=bool),
                finished_pairs=np.asarray(finished_pairs, dtype=np.int64),
                reset_envs=np.asarray(reset_envs, dtype=np.int64),
                cheese_prob_used=np.asarray(cheese_prob_list, dtype=np.float64),
                cheese_used=np.asarray(cheese_used_list, dtype=bool),
                cheese_num_rows=np.asarray(cheese_rows_list, dtype=np.int64),
                cheese_boards=cheese_boards,
                boards_after=updated_boards.copy(),
                replay_added=int(replay_added),
                replay_sizes=replay_sizes,
                sampled_indices=sampled_indices,
                loss=loss_last,
                diag_v_raw=raw_last[0],
                diag_r_raw=raw_last[1],
                diag_err_raw=raw_last[2],
                rng_checkpoints={
                    'before_step': rng_before,
                    'after_refill': rng_after_refill,
                    'after_epsilon': rng_after_epsilon,
                    'after_cheese': rng_after_cheese,
                    'after_replay_sample': rng_after_replay_sample,
                },
                arena_rng_checkpoints={
                    'before_step': arena_before,
                    'after_process_step': arena_after_process,
                    'after_cheese': arena_after_cheese,
                },
                pending_before=pending_before.copy(),
                b2b_before=b2b_before.copy(),
                arena_attacks_sent_total=self.arena.attacks_sent.copy(),
                arena_attacks_offset_total=self.arena.attacks_offset.copy(),
                arena_wins_before=wins_before.copy(),
                arena_wins_after=self.arena.wins.copy(),
                arena_losses_before=losses_before.copy(),
                arena_losses_after=self.arena.losses.copy(),
                prev_states_before=prev_before,
                prev_states_after=self.prev_states.copy(),
            )

        return StepTrace(
            global_step=global_step,
            completed_matches_before=completed_before,
            completed_matches=self.completed_matches,
            cur_eps=float(cur_eps),
            trained=bool(train_batches_run > 0),
            train_batches_run=int(train_batches_run),
            train_count_before=int(train_count_before),
            train_count_after=int(self.train_count),
            target_updated=bool(target_updated),
            train_block_entered=bool(train_block_entered),
            diag_v_ema=float(self.diag_v_ema),
            diag_r_ema=float(self.diag_r_ema),
            diag_err_ema=float(self.diag_err_ema),
            rollout_syncs=int(rollout_syncs),
            update_syncs=int(update_syncs),
            is_sparring_env=(self.is_sparring_env.copy() if trace else None),
            learner_envs=(self.learner_envs.copy() if trace else None),
            **trace_data,
        )

    # ------------------------------------------------------------------
    # reporting helpers
    # ------------------------------------------------------------------
    def _compute_lr(self, progress: float | None = None) -> float:
        """Effective learning rate at ``completed_matches / episodes``.

        ``constant`` returns ``--lr`` unchanged (legacy path); ``cosine``
        interpolates from ``--lr`` to ``--lr-min`` with progress clamped to
        [0, 1].
        """
        if self.lr_schedule == 'constant':
            return float(self.args.lr)
        if progress is None:
            progress = self.completed_matches / max(
                1, int(self.args.episodes)
            )
        p = min(1.0, max(0.0, float(progress)))
        return float(
            self.lr_min
            + 0.5 * (float(self.args.lr) - self.lr_min)
            * (1.0 + math.cos(math.pi * p))
        )

    def _weight_drift(self) -> float:
        """Relative L2 drift of online weights vs initial weights (v2 formula)."""
        current = self.agent.get_weights()
        num = sum(
            float(np.sum((c - i) ** 2))
            for c, i in zip(current, self.initial_weights_np)
        )
        den = sum(
            float(np.sum(i ** 2)) for i in self.initial_weights_np
        )
        return (num / max(den, 1e-30)) ** 0.5

    def snapshot_diagnostics(self, *, reset: bool = True) -> dict[str, Any]:
        """Return the [DIAG] snapshot for the last training interval.

        The interval accumulators are reset afterwards when ``reset`` is true,
        so each evaluation reports only the training since the previous
        evaluation.  Purely read-only with respect to training state/RNG.
        """
        snap = self._diag.snapshot()
        lr = self._compute_lr()
        self.current_lr = lr
        progress = min(
            1.0,
            max(
                0.0,
                self.completed_matches / max(1, int(self.args.episodes)),
            ),
        )
        snap.update({
            'matches': int(self.completed_matches),
            'steps': int(self.global_step),
            'train_count': int(self.train_count),
            'lr': lr,
            'lr_schedule': self.lr_schedule,
            'lr_progress': float(progress),
            'drift': self._weight_drift(),
        })
        if reset:
            self._diag.reset()
        return snap

    def save_ema_npz(self, path: str | Path, metadata=None) -> None:
        """Save the EMA copy of the online weights (only when enabled)."""
        if self.ema_weights is None:
            raise ValueError(
                "EMA is disabled (--ema-decay 0); no EMA weights to save"
            )
        model = MLXValueModel([
            np.asarray(w, dtype=np.float32) for w in self.ema_weights
        ])
        model.save_npz(path, metadata=metadata)

    def begin_eval(self) -> Any:
        """Snapshot inference counters before an internal evaluation call.

        ``eval_fast`` in fast mode calls Agent 1's ``score_tracks``, which
        bumps the same process-local counters used for training compile-shape
        reporting.  ``end_eval`` records the evaluation delta so
        ``performance_stats()`` reports training-only inference stats.
        """
        try:
            return self._inference_stats()
        except Exception:
            return None

    def end_eval(self, before: Any) -> None:
        if before is None:
            return
        try:
            after = self._inference_stats()
        except Exception:
            return
        _stats_accumulate(
            self._eval_inference_delta, _stats_delta(after, before)
        )

    def performance_stats(self, *, eval_wall_s: float = 0.0,
                          eval_matches: int = 0, eval_calls: int = 0,
                          total_wall_s: float | None = None,
                          microbench_tflops: float | None = None) -> dict[str, Any]:
        steps = int(self.global_step)
        train_wall = float(self.train_wall_s)
        rollout_syncs_per_step = (
            float(self.rollout_syncs_total) / steps if steps else 0.0
        )
        full_syncs_avg = (
            float(self.rollout_syncs_total + self.update_syncs_total) / steps
            if steps else 0.0
        )
        train_matches_per_s = (
            float(self.completed_matches) / train_wall if train_wall > 0 else 0.0
        )
        eval_matches_per_s = (
            float(eval_matches) / eval_wall_s if eval_wall_s > 0 else 0.0
        )
        env_steps_per_s = (
            float(self.total_env_steps) / train_wall if train_wall > 0 else 0.0
        )
        pieces_per_s = (
            float(self.valid_pieces_total) / train_wall if train_wall > 0 else 0.0
        )
        is_full = self.infer_mode == 'full'
        if is_full:
            fed_total = float(self.fed_flops_total)
            eff_total = float(self.effective_flops_total)
            flops_available = self.fed_flops_per_step is not None
        else:
            fed_total = float(self.m2_fed_flops_total)
            eff_total = float(self.m2_valid_flops_total)
            flops_available = self.m2_steps > 0
        fed_gflops = (
            fed_total / steps / 1e9
            if steps and flops_available else None
        )
        eff_gflops = (
            eff_total / steps / 1e9
            if steps and flops_available else None
        )
        fed_tflops = (
            fed_total / train_wall / 1e12
            if train_wall > 0 and flops_available else None
        )
        eff_tflops = (
            eff_total / train_wall / 1e12
            if train_wall > 0 and flops_available else None
        )
        mb_ratio = None
        if microbench_tflops and fed_tflops is not None:
            mb_ratio = fed_tflops / float(microbench_tflops)
        eff_mb_ratio = None
        if microbench_tflops and eff_tflops is not None:
            eff_mb_ratio = eff_tflops / float(microbench_tflops)
        try:
            inf_stats = self._inference_stats()
        except Exception:
            inf_stats = None
        if inf_stats is not None and self._eval_inference_delta:
            inf_stats = _stats_subtract(
                inf_stats, self._eval_inference_delta
            )

        def _mem_query(name):
            for obj in (mx, getattr(mx, 'metal', None)):
                fn = getattr(obj, name, None)
                if callable(fn):
                    try:
                        return int(fn())
                    except Exception:
                        pass
            return None

        mlx_peak = _mem_query('get_peak_memory')
        mlx_active = _mem_query('get_active_memory')
        first20 = [float(v) for v in self.first_20_step_wall_s]
        first20_sum = float(sum(first20))
        post_n = max(0, steps - len(first20))
        post_avg = (
            (train_wall - first20_sum) / post_n if post_n > 0 else None
        )
        m2 = {}
        if self.m2_steps > 0:
            d = float(self.m2_steps)
            m2 = {
                'm2_steps': int(self.m2_steps),
                'm2_fed_rows_per_step': self.m2_fed_rows_total / d,
                'm2_valid_rows_per_step': self.m2_valid_rows_total / d,
                'm2_padded_rows_per_step': self.m2_padded_rows_total / d,
                'm2_bucket_rows_learner_per_step': self.m2_bucket_l_total / d,
                'm2_bucket_rows_sparring_per_step': self.m2_bucket_s_total / d,
                'm2_valid_rows_learner_per_step': self.m2_valid_l_total / d,
                'm2_valid_rows_sparring_per_step': self.m2_valid_s_total / d,
                'm2_valid_rows_note': (
                    'compact: valid rows are actual device-valid counts read '
                    'on the existing barrier-1; subset: candidate_upper '
                    '(top-out can make actual valid slightly smaller)'
                ),
            }
        stats = {
            'trainer': 'fast',
            'infer_mode': self.infer_mode,
            'reward': self.args.reward,
            'state_size': int(self.args.state_size),
            'batch_envs': int(self.B),
            'seed': int(self.args.seed),
            'legacy_aliased': bool(self.args.legacy_aliased),
            # v2 algorithm features / S11 settings.
            'n_step': int(self.n_step),
            'tau': float(self.tau),
            'grad_clip': float(self.grad_clip),
            'ema_decay': float(self.ema_decay),
            'reward_scale': float(self.reward_scale),
            'lr_schedule': self.lr_schedule,
            'lr_min': float(self.lr_min),
            'loss': self.loss_type,
            'huber_delta': float(self.huber_delta),
            'sparring_paths': list(self.sparring_paths),
            'effective_lr': float(
                self._compute_lr()
                if self.completed_matches else self.current_lr
            ),
            'episodes': int(self.args.episodes),
            'completed_matches': int(self.completed_matches),
            'steps': steps,
            'train_wall_s': train_wall,
            'rollout_wall_s': float(self.rollout_wall_s),
            'update_wall_s': float(self.update_wall_s),
            'eval_wall_s': float(eval_wall_s),
            'total_wall_s': (
                float(total_wall_s) if total_wall_s is not None else None
            ),
            'eval_calls': int(eval_calls),
            'eval_matches': int(eval_matches),
            'train_matches_per_s': train_matches_per_s,
            'eval_matches_per_s': eval_matches_per_s,
            'total_matches_per_s': (
                float(self.completed_matches + eval_matches) / float(total_wall_s)
                if total_wall_s and total_wall_s > 0 else None
            ),
            'env_steps_per_s': env_steps_per_s,
            'pieces_per_s': pieces_per_s,
            # Human-readable aliases matching the wording of §4.5.3.
            'train_matches/s': train_matches_per_s,
            'eval_matches/s': eval_matches_per_s,
            'env_steps/s': env_steps_per_s,
            'pieces/s': pieces_per_s,
            'pieces_counting': (
                'valid placements, both seats (one env seat = one player); '
                'invalid/top-out attempts excluded'
            ),
            'total_env_steps': int(self.total_env_steps),
            'valid_pieces': int(self.valid_pieces_total),
            'rollout_syncs_per_step': rollout_syncs_per_step,
            'syncs_per_step': rollout_syncs_per_step,
            'full_step_syncs_avg': full_syncs_avg,
            'full_step_syncs_max': int(self.full_syncs_max),
            'rollout_syncs_total': int(self.rollout_syncs_total),
            'update_syncs_total': int(self.update_syncs_total),
            'fed_gflops_per_step': fed_gflops,
            'effective_gflops_per_step': eff_gflops,
            'fed_tflops': fed_tflops,
            'effective_tflops': eff_tflops,
            'microbench_tflops': (
                float(microbench_tflops) if microbench_tflops else None
            ),
            'fed_microbench_ratio': mb_ratio,
            'effective_microbench_ratio': eff_mb_ratio,
            'inference': inf_stats,
            'compile_shape_count': (
                len(inf_stats.get('forward_shapes', {})) if inf_stats else None
            ),
            'forward_shapes': (
                inf_stats.get('forward_shapes') if inf_stats else None
            ),
            'compact_buckets': (
                inf_stats.get('compact_buckets') if inf_stats else None
            ),
            'first_20_step_wall_s': first20,
            'first_20_steps_wall_s': first20_sum,
            'first_20_avg_ms': (
                1000.0 * first20_sum / len(first20) if first20 else None
            ),
            'post_20_avg_ms': (
                1000.0 * post_avg if post_avg is not None else None
            ),
            'mlx_peak_memory_bytes': mlx_peak,
            'mlx_active_memory_bytes': mlx_active,
            'timing_note': (
                'train_wall_s = sum of step() timings (rollout + update, no '
                'eval/log/save); eval_wall_s = sum of internal eval calls; '
                'total_wall_s = main() start to end of run (startup, final '
                'eval, saves included); rollout_wall_s/update_wall_s split '
                'train_wall_s at the replay-add/training boundary.'
            ),
            'sync_note': (
                'rollout_syncs counts explicit mx.eval barriers plus host reads '
                'that trigger device evaluation in the rollout part of a step '
                '(target 2); update_syncs counts the batched diagnostics '
                'barrier, MLXValueModel.train_batch sync, and target sync '
                'when it fires.'
            ),
        }
        stats.update(m2)
        return stats


def build_training_rollout(args: argparse.Namespace, *, trace: bool = False) -> TrainingRollout:
    """Initialise models/engine/arena/replay/stream/state only.

    Does not run eval, logging, saving or episode stopping.  ``step()`` always
    executes one full global step, even after ``args.episodes`` is crossed.
    """
    return TrainingRollout(args, trace=trace)
