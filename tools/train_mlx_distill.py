"""Teacher distillation into CrossActionValueNet (S11 / S12 / S13).

Pipeline
--------
1. ``collect``: run a 2-ply teacher (default S10_2ply; S12 uses the S11
   cross78d teacher with ``--teacher-arch cross78d --topk 8
   --second-ply-hold``) in the validated 2-ply tournament loop and record
   decision states with teacher labels:
     * features ``(N, 80, D)``: rows 0..39 = current-track candidates,
       rows 40..79 = hold/swap-track candidates (S10 78D input layout);
     * valid action mask ``(N, 80)``;
     * teacher top-K action indices/scores (teacher 2-ply returns
       ``r_immediate + gamma * V(s_a)``);
     * teacher value target (best top-K return) and teacher choice.
   Data seeds are deterministic and distinct from the formal eval seeds
   20265001 / 20266001.
2. ``train``: pure supervised distillation of CrossActionValueNet initialized
   from S10.  Loss = KL(teacher top-K policy || student masked softmax over
   all valid actions) + value_weight * Huber(student value, teacher value),
   where student value = max over valid actions of the student Q value.
   Saved checkpoint is the unbiased final weights after the fixed epoch
   budget (no saved-best selection).

   S12 adds ``--two-stage``: Stage A trains only a large (configurable
   ``--var-dim/--ctx-dim/--hidden-dim``) zero-init branch on the frozen S10
   base (cosine LR, default 8 epochs at 1e-3); it is saved as
   ``<output>_stageA_final.npz``.  Stage B continues from Stage A with the
   full model unfrozen (base + branch, cosine LR 1e-5 -> 1e-6, 3 epochs,
   global gradient-norm clip) and is saved as ``<output>_final.npz``.
   Held-out teacher top-1/KL/MAE and ctx-zero flip rates are recorded for
   the S10 base, Stage A and Stage B in ``--stats-json``.

   S13 adds DAgger datasets (``outcome_z``, ``chosen_action_idx``, ``source``),
   initialization from a full cross78d checkpoint (``--init-model`` keeps the
   trained branch), an optional zero-init win-probability head
   (``--use-winprob-head``, ``--wp-weight`` BCE on the chosen action), and
   records pre/post-clip gradient norms and base-weight drift.
3. ``ablate``: ctx-zero flip-rate on a held-out state set (dims 20:52 and
   62:74 of the 78D state, see README / Step 3).
4. 1-ply tournament evaluation is done with
   ``tools/probe_2ply_lookahead.py --p1-cross/--p2-cross`` (or the default
   S10 path) under the serial GPU lock.

Nothing here modifies the training environment or existing checkpoints/logs.
Datasets are written to new directories (normally under /tmp or data/) and
checkpoints/logs to new paths only.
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

DEFAULT_S10 = "checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz"
DEFAULT_DATA_ROOT = "/tmp/tetris_distill_s11"
NEG_INF = -1e30
ACTION_DIM = 80
SLOTS = 40
CTX_ZERO_RANGES = ((20, 52), (62, 74))
CTX_ZERO_GROUPS = (
    ("ctx_20_52", ((20, 52),)),
    ("ctx_62_74", ((62, 74),)),
    ("ctx_all_shared", ((20, 52), (62, 74))),
)
STAGE_A_SUFFIX = "_stageA_final.npz"


def _checkpoint_arch(path: str | Path) -> str:
    """Return the model architecture recorded in a checkpoint (default ``s10``)."""
    with np.load(str(path), allow_pickle=False) as archive:
        for key in ("meta_arch",):
            if key in archive.files:
                return str(archive[key].item())
    return "s10"


def _stage_a_output_path(output: str | Path) -> Path:
    """Derive the Stage A checkpoint path from the final output base path."""
    text = str(output)
    if text.endswith(".npz"):
        return Path(text[:-4] + STAGE_A_SUFFIX)
    return Path(text + STAGE_A_SUFFIX)


def _auc_binary(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Rank-based (Mann-Whitney) AUC with tie averaging; None if one class."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < s.size:
        j = i + 1
        while j < s.size and sorted_s[j] == sorted_s[i]:
            j += 1
        # Average of 1-based ranks i+1 .. j for ties.
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _base_weight_arrays(net) -> list[np.ndarray]:
    """Base MLP weights (MLX layout arrays) as a stable drift reference."""
    import mlx.core as mx

    arrays: list[np.ndarray] = []
    for layer in net.base_layers.layers:
        mx.eval(layer.weight, layer.bias)
        arrays.append(np.array(layer.weight, dtype=np.float32))
        arrays.append(np.array(layer.bias, dtype=np.float32))
    return arrays


def _base_drift(net, ref_arrays: list[np.ndarray]) -> dict[str, float]:
    """Max-abs and relative-Frobenius drift of the base MLP vs reference."""
    current = _base_weight_arrays(net)
    max_abs = 0.0
    sq = 0.0
    ref_sq = 0.0
    for cur, ref in zip(current, ref_arrays):
        a = cur.astype(np.float64)
        b = ref.astype(np.float64)
        diff = a - b
        max_abs = max(max_abs, float(np.max(np.abs(diff))) if diff.size else 0.0)
        sq += float(np.sum(diff * diff))
        ref_sq += float(np.sum(b * b))
    return {
        "max_abs": float(max_abs),
        "rel_fro": float((sq / ref_sq) ** 0.5) if ref_sq > 0 else 0.0,
        "delta_l2": float(sq ** 0.5),
        "ref_l2": float(ref_sq ** 0.5),
    }


def _model_widths(net) -> dict[str, int]:
    """Actual branch widths of a CrossActionValueNet (checkpoint source of truth)."""
    branch = net.branch
    return {
        "var_dim": int(branch.var_proj.weight.shape[0]),
        "ctx_dim": int(branch.ctx_proj.weight.shape[0]),
        "hidden_dim": int(branch.mix.weight.shape[0]),
    }


def _grad_global_norm(grads) -> float:
    """Global L2 norm of a gradient tree."""
    import mlx.core as mx
    import mlx.utils as mlx_utils

    sq = mx.array(0.0, dtype=mx.float32)
    for _, g in mlx_utils.tree_flatten(grads):
        if g is not None:
            sq = sq + mx.sum(mx.square(g))
    norm = mx.sqrt(sq)
    mx.eval(norm)
    return float(np.asarray(norm))


# ---------------------------------------------------------------------------
# Teacher state collection
# ---------------------------------------------------------------------------


class TeacherStateCollector:
    """Accumulate per-decision candidate features and S10_2ply labels."""

    def __init__(
        self,
        target_states: int,
        topk: int = 6,
        feature_dim: int = 78,
        log_every: int = 10000,
    ) -> None:
        self.target = int(target_states)
        self.topk = int(topk)
        self.feature_dim = int(feature_dim)
        self.log_every = int(log_every)
        if self.target <= 0:
            raise ValueError(f"target_states must be > 0, got {target_states!r}")
        if self.topk <= 0:
            raise ValueError(f"topk must be > 0, got {topk!r}")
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
        self.count = 0
        self._started = time.perf_counter()
        self._last_log = 0

    @property
    def done(self) -> bool:
        return self.count >= self.target

    def __call__(self, states: Any, valid_np: np.ndarray, entries: list[dict[str, Any]]) -> None:
        """Collector hook called once per batched step by the 2-ply loop."""
        if self.done:
            return
        states_np = np.asarray(states, dtype=np.float32)  # (2,B,40,D)
        if states_np.ndim != 4 or states_np.shape[0] != 2 or states_np.shape[2] != SLOTS:
            raise ValueError(f"unexpected states shape {states_np.shape}")
        if states_np.shape[-1] != self.feature_dim:
            raise ValueError(
                f"feature dim {states_np.shape[-1]} != expected {self.feature_dim}"
            )
        for ent in entries:
            if self.done:
                break
            e = int(ent["env"])
            cands = ent["cands"]
            if len(cands) < 2:
                continue
            scores = np.asarray(ent["rank_scores"], dtype=np.float32)
            if scores.shape != (len(cands),):
                raise ValueError(
                    f"rank_scores shape {scores.shape} != ({len(cands)},)"
                )
            # Skip decisions where every top-K trial walks into a dead
            # next-turn placement (V=-1e30): there is no meaningful teacher
            # value/policy label for them.  They are rare (<0.1%).
            if not np.isfinite(scores).all() or float(np.max(scores)) <= NEG_INF / 2:
                continue
            n = len(cands)
            if n > self.topk:
                # The teacher top-K is the candidate list itself; keep the
                # first topk in ranked order (defensive).
                cands = cands[: self.topk]
                scores = scores[: self.topk]
                n = self.topk
            i = self.count
            self.features[i] = states_np[:, e, :, :].reshape(
                ACTION_DIM, self.feature_dim
            )
            self.valid[i] = np.concatenate(
                [valid_np[0, e, :], valid_np[1, e, :]]
            ).astype(bool)
            idx = np.asarray(
                [int(c[1]) * SLOTS + int(c[2]) for c in cands], dtype=np.int16
            )
            self.topk_idx[i, :n] = idx
            self.topk_scores[i, :n] = scores
            best = int(np.argmax(scores))
            self.teacher_choice[i] = idx[best]
            self.teacher_value[i] = float(scores[best])
            self.count += 1
        if (
            self.count - self._last_log >= self.log_every
            or self.done
        ):
            elapsed = time.perf_counter() - self._started
            print(
                f"  [COLLECT] {self.count}/{self.target} states | {elapsed:6.1f}s",
                flush=True,
            )
            self._last_log = self.count

    def save(self, out_dir: str | Path, meta: dict[str, Any]) -> dict[str, Any]:
        out = Path(out_dir)
        if out.exists():
            raise FileExistsError(f"refusing to overwrite existing dataset: {out}")
        out.mkdir(parents=True)
        n = self.count
        if n == 0:
            raise RuntimeError("no teacher states collected")
        np.save(out / "features.npy", np.ascontiguousarray(self.features[:n]))
        np.save(out / "valid.npy", np.ascontiguousarray(self.valid[:n]))
        np.save(out / "topk_idx.npy", np.ascontiguousarray(self.topk_idx[:n]))
        np.save(out / "topk_scores.npy", np.ascontiguousarray(self.topk_scores[:n]))
        np.save(
            out / "teacher_value.npy",
            np.ascontiguousarray(self.teacher_value[:n]),
        )
        np.save(
            out / "teacher_choice.npy",
            np.ascontiguousarray(self.teacher_choice[:n]),
        )
        full_meta = dict(meta)
        full_meta.update(
            {
                "states": int(n),
                "target_states": int(self.target),
                "topk": int(self.topk),
                "feature_dim": int(self.feature_dim),
                "action_dim": int(ACTION_DIM),
                "action_layout": (
                    "rows 0:40 current-track actions (S10 40-slot order); "
                    "rows 40:80 hold/swap-track actions (S10 40-slot order)"
                ),
                "teacher_policy": (
                    "softmax over the stored top-K teacher 2-ply returns "
                    "(rerank_score = r_immediate + gamma * V_next); other "
                    "actions have zero teacher probability"
                ),
                "teacher_value": "max over the stored top-K 2-ply returns",
            }
        )
        with open(out / "meta.json", "w", encoding="utf-8") as fh:
            json.dump(full_meta, fh, indent=2, sort_keys=True)
            fh.write("\n")
        return full_meta


class S13StateCollector:
    """DAgger collector for S13: adds chosen action, outcome_z and source.

    Driven by ``tools.s13_beam3.run_s13_collection``:
      * ``on_decision(record)`` for every actor decision;
      * ``on_game_end(game_key, raw_winner)`` once per game (raw winner:
        left=0, right=1, None=draw/truncation).
    Outcomes are backfilled for every stored state of the game from the
    owning side (env_side 0=left, 1=right).
    """

    def __init__(
        self,
        target_states: int,
        topk: int = 6,
        feature_dim: int = 78,
        source_tag: int = 0,
        source_name: str = "teacher",
        log_every: int = 10000,
    ) -> None:
        self.target = int(target_states)
        self.topk = int(topk)
        self.feature_dim = int(feature_dim)
        self.source_tag = int(source_tag)
        self.source_name = str(source_name)
        self.log_every = int(log_every)
        if self.target <= 0:
            raise ValueError(f"target_states must be > 0, got {target_states!r}")
        if self.topk <= 0:
            raise ValueError(f"topk must be > 0, got {topk!r}")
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
        # Validate labeler consistency on this decision.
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

    def validate(self) -> dict[str, Any]:
        n = self.count
        if n == 0:
            raise RuntimeError("no S13 states collected")
        if self._pending:
            raise RuntimeError(
                f"{len(self._pending)} games still pending outcome backfill"
            )
        arrays = {
            "valid": np.ascontiguousarray(self.valid[:n]),
            "topk_idx": np.ascontiguousarray(self.topk_idx[:n]),
            "topk_scores": np.ascontiguousarray(self.topk_scores[:n]),
            "teacher_value": np.ascontiguousarray(self.teacher_value[:n]),
            "teacher_choice": np.ascontiguousarray(self.teacher_choice[:n]),
            "outcome_z": np.ascontiguousarray(self.outcome_z[:n]),
            "chosen_action_idx": np.ascontiguousarray(self.chosen_action_idx[:n]),
        }
        _validate_s13_labels(**arrays)
        out = arrays["outcome_z"]
        chosen = arrays["chosen_action_idx"]
        sources = self.source[:n]
        present = arrays["topk_idx"] >= 0
        agree = float(
            np.mean(
                np.asarray(
                    [c in set(row[row >= 0].tolist()) for c, row in zip(chosen, arrays["topk_idx"])]
                )
            )
        )
        return {
            "states": int(n),
            "outcome_counts": {
                "1.0": int(np.sum(out == 1.0)),
                "0.5": int(np.sum(out == 0.5)),
                "0.0": int(np.sum(out == 0.0)),
            },
            "source_counts": {
                str(int(k)): int(np.sum(sources == k))
                for k in np.unique(sources)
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
        }

    def save(self, out_dir: str | Path, meta: dict[str, Any]) -> dict[str, Any]:
        out = Path(out_dir)
        if out.exists():
            raise FileExistsError(f"refusing to overwrite existing dataset: {out}")
        stats = self.validate()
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
        full_meta = dict(meta)
        full_meta.update(
            {
                "states": int(n),
                "target_states": int(self.target),
                "topk": int(self.topk),
                "feature_dim": int(self.feature_dim),
                "action_dim": int(ACTION_DIM),
                "schema": "s13",
                "source_tag": int(self.source_tag),
                "source_name": str(self.source_name),
                "action_layout": (
                    "rows 0:40 current-track actions; rows 40:80 hold/swap-track "
                    "actions; chosen_action_idx = track*40 + action"
                ),
                "teacher_policy": (
                    "softmax over stored top-K locked-teacher action values "
                    "(3-ply beam max over K2 layer-2 branches, or locked fallback)"
                ),
                "teacher_value": "max over stored top-K locked-teacher labels",
                "outcome_z": (
                    "1.0 if owning side won, 0.0 if it lost, 0.5 for draw/"
                    "truncation; backfilled from game-end raw_winner"
                ),
                "validation": stats,
                "outcome_counts": stats["outcome_counts"],
                "source_counts": stats["source_counts"],
            }
        )
        with open(out / "meta.json", "w", encoding="utf-8") as fh:
            json.dump(full_meta, fh, indent=2, sort_keys=True)
            fh.write("\n")
        return full_meta


def run_collect(args: argparse.Namespace) -> int:
    if str(getattr(args, "schema", "s12")) == "s13":
        return _run_collect_s13(args)
    from tools import probe_2ply_lookahead as probe

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing dataset: {out}")
    teacher_arch = str(args.teacher_arch)
    if teacher_arch == "auto":
        teacher_arch = _checkpoint_arch(args.teacher)
    if teacher_arch not in ("s10", "cross78d"):
        raise SystemExit(f"unsupported teacher arch: {teacher_arch!r}")
    teacher_cross = teacher_arch == "cross78d"
    collector = TeacherStateCollector(
        args.target_states,
        topk=args.topk,
        feature_dim=args.feature_dim,
        log_every=args.log_every,
    )
    print("=" * 76)
    print("DISTILL TEACHER STATE COLLECTION")
    print(f"Teacher        : {args.teacher}")
    print(f"Teacher arch   : {teacher_arch}")
    print(f"Data base seed : {args.seed} (seeds {args.seed} + i*103, i=0..{args.matches-1})")
    print(f"Matches        : {args.matches} seeds x 2 seats = {2 * args.matches} games")
    print(
        f"Teacher policy : ply=2 topk={args.topk} rerank={args.rerank} "
        f"gamma={args.gamma} second_ply_hold={bool(args.second_ply_hold)}"
    )
    print(f"Target states  : {args.target_states} (feature_dim={args.feature_dim})")
    print(f"Output         : {out}")
    print("=" * 76, flush=True)
    t0 = time.perf_counter()
    tournament_kwargs: dict[str, Any] = {
        "json_path": None,
        "second_hold": bool(args.second_ply_hold),
        "rerank_mode": args.rerank,
        "rerank_gamma": args.gamma,
        "collector": collector,
    }
    if teacher_cross:
        tournament_kwargs["p1_cross"] = args.teacher
        tournament_kwargs["p2_cross"] = args.teacher
    # Keep compatibility with probe versions that lack trailing kwargs.
    sig = inspect.signature(probe._run_custom_tournament)
    tournament_kwargs = {
        key: value
        for key, value in tournament_kwargs.items()
        if key in sig.parameters
    }
    probe._run_custom_tournament(
        args.teacher,
        args.teacher,
        args.matches,
        args.max_steps,
        args.seed,
        args.label,
        args.label,
        args.batch_size,
        2,
        args.topk,
        2,
        args.topk,
        **tournament_kwargs,
    )
    meta = {
        "kind": (
            "teacher_states_s11_cross_2ply"
            if teacher_cross
            else "teacher_states_s10_2ply"
        ),
        "teacher": str(args.teacher),
        "teacher_arch": teacher_arch,
        "teacher_ply": 2,
        "teacher_topk": int(args.topk),
        "teacher_rerank": str(args.rerank),
        "teacher_gamma": float(args.gamma),
        "teacher_second_ply_hold": bool(args.second_ply_hold),
        "data_base_seed": int(args.seed),
        "data_seed_step": 103,
        "matches_per_seed": int(args.matches),
        "games": 2 * int(args.matches),
        "max_steps": int(args.max_steps),
        "batch_matches": int(args.batch_size),
        "collector_wall_s": float(time.perf_counter() - t0),
        "state_selection": (
            "decision states with at least 2 valid teacher candidates "
            "(states with a forced single candidate are not stored)"
        ),
        "note": (
            "Teacher labels were generated with the fair rerank "
            "(r_immediate + gamma * V_next), not the literal v2 rule; "
            "for cross78d teachers the S11 student scores both first-ply "
            "candidates and second-ply next states."
        ),
    }
    saved = collector.save(out, meta)
    print(f"[SAVED DATASET] {out} states={saved['states']}")
    print(f"  meta: {out / 'meta.json'}")
    print(f"  wall: {time.perf_counter() - t0:.1f}s")
    return 0


def _run_collect_s13(args: argparse.Namespace) -> int:
    """S13 DAgger collection via ``tools.s13_beam3.run_s13_collection``."""
    from tools import s13_beam3

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing dataset: {out}")
    actor = str(args.actor)
    if actor not in ("teacher", "one_ply"):
        raise SystemExit(f"unsupported S13 actor: {actor!r}")
    teacher_arch = str(args.teacher_arch)
    if teacher_arch == "auto":
        teacher_arch = _checkpoint_arch(args.teacher)
    if int(args.topk) != 6:
        raise SystemExit("S13 teacher topk labels must be 6 (K1=4 pads with -1)")
    source_tag = (
        int(args.source_tag)
        if args.source_tag is not None
        else (0 if actor == "teacher" else 1)
    )
    collector = S13StateCollector(
        args.target_states,
        topk=int(args.topk),
        feature_dim=int(args.feature_dim),
        source_tag=source_tag,
        source_name=actor,
        log_every=int(args.log_every),
    )
    print("=" * 78)
    print("DISTILL S13 DAgger STATE COLLECTION")
    print(f"Teacher        : {args.teacher} (arch={teacher_arch})")
    print(
        f"Actor          : {actor} (source_tag={source_tag})"
    )
    print(f"Data base seed : {args.seed} (seeds {args.seed} + i*103, i=0..{args.matches-1})")
    print(f"Matches        : {args.matches} seeds x 2 seats = {2 * args.matches} games")
    print(
        f"Teacher search : beam_k1={args.beam_k1} beam_k2={args.beam_k2} "
        f"topk={args.topk} gamma={args.gamma} "
        f"second_ply_hold={bool(args.second_ply_hold)} (runner handles 2-ply fallback)"
    )
    print(f"Target states  : {args.target_states} (feature_dim={args.feature_dim})")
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
        "second_ply_hold": bool(args.second_ply_hold),
    }
    sig = inspect.signature(s13_beam3.run_s13_collection)
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if not has_var_kw:
        run_kwargs = {k: v for k, v in run_kwargs.items() if k in sig.parameters}
    runner_info = s13_beam3.run_s13_collection(**run_kwargs)
    meta = {
        "kind": "s13_dagger_states",
        "schema": "s13",
        "teacher": str(args.teacher),
        "teacher_arch": teacher_arch,
        "actor": actor,
        "source_tag": int(source_tag),
        "source_name": actor,
        "beam_k1": int(args.beam_k1),
        "beam_k2": int(args.beam_k2),
        "topk": int(args.topk),
        "gamma": float(args.gamma),
        "second_ply_hold": bool(args.second_ply_hold),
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
    print(f"[SAVED DATASET] {out} states={saved['states']}")
    print(
        f"  outcomes: win={v['outcome_counts']['1.0']} "
        f"draw={v['outcome_counts']['0.5']} loss={v['outcome_counts']['0.0']} | "
        f"sources={v['source_counts']} | labels/state mean={v['labels_present_mean']:.3f} "
        f"min={v['labels_present_min']} lt2={v['labels_present_lt2']}"
    )
    print(
        f"  integrity: chosen valid 100% | labels valid 100% | outcome 100% | "
        f"skipped no_finite={v['skipped_no_finite_teacher']} "
        f"invalid_chosen={v['skipped_invalid_chosen']} "
        f"after_target={v['skipped_after_target']} | games_ended={v['games_ended']}"
    )
    print(f"  meta: {out / 'meta.json'}")
    print(f"  wall: {time.perf_counter() - t0:.1f}s")
    return 0



# ---------------------------------------------------------------------------
# Supervised distillation into CrossActionValueNet
# ---------------------------------------------------------------------------


def _final_output_path(output: str | Path) -> Path:
    """Legacy ``_final.npz`` derivation (unbiased final weights only)."""
    return Path(str(output).replace(".npz", "_final.npz"))


def _teacher_policy_arrays(
    topk_idx: np.ndarray,
    topk_scores: np.ndarray,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Soft teacher distribution over stored top-K actions (padding masked)."""
    idx = np.asarray(topk_idx, dtype=np.int64)
    scores = np.asarray(topk_scores, dtype=np.float64)
    t = float(temperature)
    if t <= 0.0:
        raise ValueError(f"policy temperature must be > 0, got {temperature!r}")
    present = idx >= 0
    logits = np.where(present, scores / t, -np.inf)
    mxv = np.max(logits, axis=1, keepdims=True)
    ex = np.where(present, np.exp(logits - mxv), 0.0)
    denom = np.maximum(ex.sum(axis=1, keepdims=True), 1e-300)
    prob = ex / denom
    logp = np.where(present, np.log(np.maximum(prob, 1e-300)), 0.0)
    return prob.astype(np.float32), logp.astype(np.float32)


def _load_dataset(data_dir: str | Path) -> dict[str, Any]:
    data = Path(data_dir)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    features = np.load(data / "features.npy")
    valid = np.load(data / "valid.npy").astype(bool)
    topk_idx = np.load(data / "topk_idx.npy").astype(np.int32)
    topk_scores = np.load(data / "topk_scores.npy").astype(np.float32)
    teacher_value = np.load(data / "teacher_value.npy").astype(np.float32)
    teacher_choice = np.load(data / "teacher_choice.npy").astype(np.int32)
    has_s13 = (data / "outcome_z.npy").exists() or (data / "chosen_action_idx.npy").exists()
    outcome_z = chosen_action = source = None
    if has_s13:
        if not (data / "outcome_z.npy").exists() or not (
            data / "chosen_action_idx.npy"
        ).exists():
            raise ValueError(
                f"{data}: S13 arrays must include both outcome_z.npy and "
                "chosen_action_idx.npy"
            )
        outcome_z = np.load(data / "outcome_z.npy").astype(np.float32)
        chosen_action = np.load(data / "chosen_action_idx.npy").astype(np.int32)
        if (data / "source.npy").exists():
            source = np.load(data / "source.npy").astype(np.uint8)
    n = features.shape[0]
    if features.shape != (n, ACTION_DIM, int(meta.get("feature_dim", 78))):
        raise ValueError(f"unexpected features shape {features.shape}")
    # Drop the rare states whose teacher top-K are all dead next-turn trials.
    keep = np.isfinite(teacher_value) & (teacher_value > NEG_INF / 2)
    dropped_dead = int(n - int(keep.sum()))
    if not bool(keep.all()):
        features = features[keep]
        valid = valid[keep]
        topk_idx = topk_idx[keep]
        topk_scores = topk_scores[keep]
        teacher_value = teacher_value[keep]
        teacher_choice = teacher_choice[keep]
        if has_s13:
            outcome_z = outcome_z[keep]
            chosen_action = chosen_action[keep]
            if source is not None:
                source = source[keep]
        n = int(features.shape[0])
    for name, arr in (
        ("valid", valid),
        ("topk_idx", topk_idx),
        ("topk_scores", topk_scores),
        ("teacher_value", teacher_value),
        ("teacher_choice", teacher_choice),
    ):
        if arr.shape[0] != n:
            raise ValueError(f"{name} has {arr.shape[0]} rows, expected {n}")
    if has_s13:
        for name, arr in (
            ("outcome_z", outcome_z),
            ("chosen_action_idx", chosen_action),
        ):
            if arr.shape[0] != n:
                raise ValueError(f"{name} has {arr.shape[0]} rows, expected {n}")
        if source is not None and source.shape[0] != n:
            raise ValueError(f"source has {source.shape[0]} rows, expected {n}")
        _validate_s13_labels(
            valid=valid,
            topk_idx=topk_idx,
            topk_scores=topk_scores,
            teacher_value=teacher_value,
            teacher_choice=teacher_choice,
            outcome_z=outcome_z,
            chosen_action_idx=chosen_action,
        )
    ds = {
        "dir": str(data),
        "meta": meta,
        "features": features,
        "valid": valid,
        "topk_idx": topk_idx,
        "topk_scores": topk_scores,
        "teacher_value": teacher_value,
        "teacher_choice": teacher_choice,
        "n": int(n),
        "dropped_dead": dropped_dead,
    }
    if has_s13:
        ds.update(
            {
                "outcome_z": outcome_z,
                "chosen_action_idx": chosen_action,
                "source": source,
                "has_s13": True,
            }
        )
    else:
        ds["has_s13"] = False
    return ds


def _validate_s13_labels(
    *,
    valid: np.ndarray,
    topk_idx: np.ndarray,
    topk_scores: np.ndarray,
    teacher_value: np.ndarray,
    teacher_choice: np.ndarray,
    outcome_z: np.ndarray,
    chosen_action_idx: np.ndarray,
    atol: float = 1e-5,
) -> None:
    """Hard integrity checks for S13 DAgger labels/outcomes (100% coverage)."""
    n = int(valid.shape[0])
    if outcome_z.shape != (n,):
        raise ValueError(f"outcome_z shape {outcome_z.shape} != ({n},)")
    if chosen_action_idx.shape != (n,):
        raise ValueError(f"chosen_action_idx shape {chosen_action_idx.shape} != ({n},)")
    if not np.all(np.isfinite(outcome_z)):
        raise ValueError("outcome_z has non-finite values")
    bad_out = ~np.isin(outcome_z, np.array([0.0, 0.5, 1.0], dtype=np.float32))
    if bool(bad_out.any()):
        raise ValueError(
            f"outcome_z values outside {{0,0.5,1}} at {int(bad_out.sum())} rows"
        )
    if not np.all((chosen_action_idx >= 0) & (chosen_action_idx < ACTION_DIM)):
        raise ValueError("chosen_action_idx outside 0..79")
    rows = np.arange(n)
    if not bool(valid[rows, chosen_action_idx].all()):
        raise ValueError("chosen_action_idx marks an invalid action")
    present = topk_idx >= 0
    rows2, cols = np.nonzero(present)
    if rows2.size:
        if not bool((topk_idx[rows2, cols] < ACTION_DIM).all()):
            raise ValueError("topk_idx contains index >= 80")
        if not bool(valid[rows2, topk_idx[rows2, cols]].all()):
            raise ValueError("topk_idx contains an invalid action")
        if not bool(np.isfinite(topk_scores[rows2, cols]).all()):
            raise ValueError("present topk_scores must be finite")
        if not bool((topk_scores[rows2, cols] > NEG_INF / 2).all()):
            raise ValueError("present topk_scores must be > -1e30/2")
    pad = ~present
    if bool(pad.any()):
        if not bool((topk_scores[pad] <= NEG_INF / 2).all()):
            raise ValueError("padding topk_scores must be -1e30")
    if not bool((present.sum(axis=1) >= 1).all()):
        raise ValueError("teacher labels missing for some states")
    # teacher_choice must be the argmax over present top-K labels.
    safe_scores = np.where(present, topk_scores, -np.inf)
    argmax_col = np.argmax(safe_scores, axis=1)
    expected_choice = topk_idx[rows, argmax_col]
    if not bool((teacher_choice == expected_choice).all()):
        raise ValueError("teacher_choice != argmax(topk_scores)")
    expected_value = topk_scores[rows, argmax_col]
    if not bool(np.allclose(teacher_value, expected_value, atol=atol, rtol=0.0)):
        raise ValueError("teacher_value != max(topk_scores)")
    if not bool(np.allclose(teacher_value, np.max(np.where(present, topk_scores, -np.inf), axis=1), atol=atol, rtol=0.0)):
        raise ValueError("teacher_value mismatch")


def _masked_argmax_np(q: np.ndarray, valid: np.ndarray) -> np.ndarray:
    masked = np.where(valid, q, -np.inf)
    return np.argmax(masked, axis=1).astype(np.int64)


def _predict_q_batches(
    model: Any,
    features: np.ndarray,
    *,
    batch_size: int = 256,
    zero_ranges: Sequence[tuple[int, int]] | None = None,
    base_only: bool = False,
) -> np.ndarray:
    """Run ``model`` over feature rows, optionally zeroing shared ranges.

    ``base_only=True`` evaluates the frozen S10 base MLP alone (no branch).
    """
    q, _ = _predict_q_and_wp_batches(
        model,
        features,
        batch_size=batch_size,
        zero_ranges=zero_ranges,
        base_only=base_only,
    )
    return q


def _predict_q_and_wp_batches(
    model: Any,
    features: np.ndarray,
    *,
    batch_size: int = 256,
    zero_ranges: Sequence[tuple[int, int]] | None = None,
    base_only: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (Q_total, wp_logits_or_None) over feature rows."""
    import mlx.core as mx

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
        elif hasattr(model, "forward_all_mlx"):
            q, logits = model.forward_all_mlx(mx.array(x))
        else:
            q, logits = model(mx.array(x)), None
        out_q[start:stop] = np.asarray(q, dtype=np.float32)
        if logits is not None:
            arr = np.asarray(logits, dtype=np.float32)
            if arr.shape != (stop - start, ACTION_DIM):
                raise ValueError(
                    f"wp logits shape {arr.shape} != ({stop - start}, {ACTION_DIM})"
                )
            if out_logits is None:
                out_logits = np.empty((n, ACTION_DIM), dtype=np.float32)
            out_logits[start:stop] = arr
    return out_q, out_logits


def _wp_metrics_from_logits(
    logits: np.ndarray, chosen: np.ndarray, outcome: np.ndarray
) -> dict[str, Any]:
    """AUC/Brier/BCE of sigmoid(chosen-action logit) vs outcome_z.

    AUC is computed over binary outcomes only (z in {0,1}); draws (z=0.5) are
    excluded from AUC and counted in ``wp_auc_n``.  Brier/BCE use all rows.
    """
    n = int(logits.shape[0])
    if n == 0:
        return {}
    chosen = np.asarray(chosen, dtype=np.int64)
    outcome = np.asarray(outcome, dtype=np.float64)
    row = np.arange(n)
    l = np.asarray(logits[row, chosen], dtype=np.float64)
    p = 1.0 / (1.0 + np.exp(-np.clip(l, -60.0, 60.0)))
    brier = float(np.mean((p - outcome) ** 2))
    bce = float(np.mean(np.logaddexp(0.0, l) - outcome * l))
    binary = (outcome == 0.0) | (outcome == 1.0)
    auc = None
    if bool(binary.any()):
        auc = _auc_binary(p[binary], outcome[binary] >= 0.5)
    return {
        "wp_auc": auc,
        "wp_auc_n": int(binary.sum()),
        "wp_auc_draws_excluded": int(n - binary.sum()),
        "wp_brier": brier,
        "wp_bce": bce,
        "wp_prob_mean": float(np.mean(p)),
        "wp_logit_mean": float(np.mean(l)),
        "wp_logit_abs_mean": float(np.mean(np.abs(l))),
        "wp_outcome_mean": float(np.mean(outcome)),
    }


def _metrics_from_q(
    q: np.ndarray,
    ds: dict[str, Any],
    *,
    temperature: float,
    logits: np.ndarray | None = None,
) -> dict[str, Any]:
    """Teacher-policy agreement/KL and value errors for precomputed Q rows."""
    tprob_all, tlogp_all = _teacher_policy_arrays(
        ds["topk_idx"], ds["topk_scores"], temperature
    )
    valid = ds["valid"]
    act = _masked_argmax_np(q, valid)
    agree = float(np.mean(act == ds["teacher_choice"]))
    # masked student log-softmax over all 80 actions
    qm = np.where(valid, q, -1e9).astype(np.float64)
    lse = np.log(np.sum(np.exp(qm - qm.max(axis=1, keepdims=True)), axis=1)) + qm.max(axis=1)
    logp = qm - lse[:, None]
    idx = np.clip(ds["topk_idx"], 0, ACTION_DIM - 1)
    student_logp_topk = np.take_along_axis(logp, idx, axis=1)
    present = ds["topk_idx"] >= 0
    kl = np.sum(
        np.where(present, tprob_all * (tlogp_all - student_logp_topk), 0.0), axis=1
    )
    sv = np.max(np.where(valid, q, -np.inf), axis=1)
    err = sv - ds["teacher_value"]
    metrics: dict[str, Any] = {
        "teacher_top1_agreement": agree,
        "policy_kl": float(np.mean(kl)),
        "value_mae": float(np.mean(np.abs(err))),
        "value_rmse": float(np.sqrt(np.mean(err * err))),
        "value_huber_delta10": float(
            np.mean(np.where(np.abs(err) <= 10.0, 0.5 * err * err, 10.0 * (np.abs(err) - 5.0)))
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


def _heldout_metrics(
    model: Any,
    ds: dict[str, Any],
    *,
    temperature: float,
    batch_size: int = 256,
    base_only: bool = False,
    split_sources: bool = False,
) -> dict[str, Any]:
    """Teacher-policy agreement / KL and value errors on a labelled set."""
    q, logits = _predict_q_and_wp_batches(
        model, ds["features"], batch_size=batch_size, base_only=base_only
    )
    metrics = _metrics_from_q(q, ds, temperature=temperature, logits=logits)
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
            sub["n"] = int(mask.sum())
            if "chosen_action_idx" in ds:
                sub["chosen_action_idx"] = ds["chosen_action_idx"][mask]
                sub["outcome_z"] = ds["outcome_z"][mask]
            metrics[f"source{tag}"] = _metrics_from_q(
                q[mask],
                sub,
                temperature=temperature,
                logits=(logits[mask] if logits is not None else None),
            )
    return metrics


def _ctx_ablation(
    model: Any,
    ds: dict[str, Any],
    *,
    batch_size: int = 256,
    base_only: bool = False,
) -> dict[str, Any]:
    """Ctx-zero flip rates for shared dims 20:52 and 62:74 on a held-out set."""
    features = ds["features"]
    valid = ds["valid"]
    n = ds["n"]
    q_base, _ = _predict_q_and_wp_batches(
        model, features, batch_size=batch_size, base_only=base_only
    )
    base_act = _masked_argmax_np(q_base, valid)
    base_value = np.max(np.where(valid, q_base, -np.inf), axis=1)
    teacher_agree = float(np.mean(base_act == ds["teacher_choice"]))
    results: dict[str, Any] = {
        "model": "s10_base" if base_only else "",
        "heldout": ds["dir"],
        "states": int(n),
        "heldout_base_seed": int(ds["meta"].get("data_base_seed", -1)),
        "teacher_top1_agreement_baseline": teacher_agree,
        "ablations": {},
    }
    for name, ranges in CTX_ZERO_GROUPS:
        q_abl, _ = _predict_q_and_wp_batches(
            model,
            features,
            batch_size=batch_size,
            zero_ranges=ranges,
            base_only=base_only,
        )
        act = _masked_argmax_np(q_abl, valid)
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


def _print_ablation(results: dict[str, Any], title: str) -> None:
    n = int(results["states"])
    print(
        f"  [{title}] baseline teacher top-1 agreement="
        f"{results['teacher_top1_agreement_baseline']:.4f}",
        flush=True,
    )
    for name, _ in CTX_ZERO_GROUPS:
        rec = results["ablations"][name]
        print(
            f"  [{title}] {name:16s} flip_rate={rec['flip_rate']*100:6.2f}% "
            f"({rec['flips']}/{n}) | teacher_agree="
            f"{rec['teacher_top1_agreement']:.4f} | mean|dmaxQ|="
            f"{rec['mean_abs_maxq_change']:.2f}",
            flush=True,
        )


def _precompute_base_values(net, features: np.ndarray, *, batch_size: int = 1024) -> np.ndarray:
    import mlx.core as mx

    n = features.shape[0]
    out = np.empty((n, ACTION_DIM), dtype=np.float32)
    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        out[start:stop] = np.asarray(
            net.base_values_mlx(mx.array(features[start:stop])), dtype=np.float32
        )
    return out


def _distill_loss(
    q,
    mask,
    idx,
    tprob,
    tlogp,
    tval,
    *,
    delta: float,
    value_weight: float,
    logits=None,
    chosen=None,
    outcome=None,
    wp_weight: float = 0.0,
):
    """KL + Huber (+ optional win-probability BCE on the chosen action)."""
    import mlx.core as mx

    qmask = mx.where(mask, q, mx.array(-1e9, dtype=mx.float32))
    lse = mx.logsumexp(qmask, axis=-1)
    logp_all = qmask - lse[:, None]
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


def _lr_at(
    step: int, total_steps: int, lr: float, lr_min: float, schedule: str
) -> float:
    """Linear-in-step cosine decay from ``lr`` to ``lr_min`` (constant if not cosine)."""
    if str(schedule) != "cosine":
        return float(lr)
    progress = min(1.0, float(step) / float(max(1, int(total_steps) - 1)))
    return float(
        lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * progress))
    )


def _clip_grads(grads, max_norm: float):
    """Global L2 gradient-norm clipping; returns (clipped_grads, pre_clip_norm)."""
    import mlx.core as mx
    import mlx.utils as mlx_utils

    sq = mx.array(0.0, dtype=mx.float32)
    for _, g in mlx_utils.tree_flatten(grads):
        if g is not None:
            sq = sq + mx.sum(mx.square(g))
    norm = mx.sqrt(sq)
    mx.eval(norm)
    norm_val = float(np.asarray(norm))
    scale = mx.minimum(
        mx.array(1.0, dtype=mx.float32),
        mx.array(float(max_norm), dtype=mx.float32)
        / mx.maximum(norm, mx.array(1e-12, dtype=mx.float32)),
    )
    clipped = mlx_utils.tree_map(lambda g: None if g is None else g * scale, grads)
    return clipped, norm_val


def _train_branch_stage(
    net,
    ds: dict[str, Any],
    base_vals: np.ndarray,
    heldout: dict[str, Any] | None,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    lr_min: float,
    schedule: str,
    seed: int,
    policy_temp: float,
    huber_delta: float,
    value_weight: float,
    wp_weight: float = 0.0,
    tag: str,
) -> list[dict[str, Any]]:
    """Stage A / legacy: train only ``net.branch`` with S10 base values fixed."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    n = ds["n"]
    features = ds["features"]
    valid = ds["valid"]
    topk_idx = ds["topk_idx"]
    teacher_value = ds["teacher_value"]
    tprob_np, tlogp_np = _teacher_policy_arrays(
        topk_idx, ds["topk_scores"], policy_temp
    )
    has_s13 = bool(ds.get("has_s13"))
    if wp_weight > 0.0 and not has_s13:
        raise ValueError("wp_weight > 0 requires an S13 dataset with outcome_z/chosen_action_idx")
    chosen_all = ds.get("chosen_action_idx")
    outcome_all = ds.get("outcome_z")
    branch = net.branch
    opt = optim.Adam(learning_rate=float(lr))
    np_rng = np.random.default_rng(int(seed))
    steps_per_epoch = int(math.ceil(n / int(batch_size)))
    total_steps = steps_per_epoch * int(epochs)
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    delta = float(huber_delta)
    weight = float(value_weight)

    def loss_fn(branch_obj, x, mask, idx, tprob, tlogp, tval, bval, chosen, outcome):
        if hasattr(branch_obj, "forward_all"):
            q_res, logits = branch_obj.forward_all(x)
        else:
            q_res, logits = branch_obj(x), None
        q = bval + q_res
        return _distill_loss(
            q,
            mask,
            idx,
            tprob,
            tlogp,
            tval,
            delta=delta,
            value_weight=weight,
            logits=logits,
            chosen=chosen,
            outcome=outcome,
            wp_weight=wp_weight,
        )

    value_and_grad = nn.value_and_grad(branch, loss_fn)

    for epoch in range(1, int(epochs) + 1):
        perm = np_rng.permutation(n)
        ep_loss = 0.0
        steps = 0
        lr_values: list[float] = []
        t_ep = time.perf_counter()
        for start in range(0, n, int(batch_size)):
            sel = perm[start:start + int(batch_size)]
            step = (epoch - 1) * steps_per_epoch + steps
            cur_lr = _lr_at(step, total_steps, float(lr), float(lr_min), schedule)
            opt.learning_rate = mx.array(cur_lr, dtype=mx.float32)
            lr_values.append(cur_lr)
            x = mx.array(features[sel])
            mask = mx.array(valid[sel])
            idx = mx.array(topk_idx[sel].astype(np.int32))
            tprob = mx.array(tprob_np[sel])
            tlogp = mx.array(tlogp_np[sel])
            tval = mx.array(teacher_value[sel])
            bval = mx.array(base_vals[sel])
            if has_s13:
                chosen = mx.array(chosen_all[sel].astype(np.int32))
                outcome = mx.array(outcome_all[sel].astype(np.float32))
            else:
                chosen = mx.zeros((len(sel),), dtype=mx.int32)
                outcome = mx.zeros((len(sel),), dtype=mx.float32)
            loss, grads = value_and_grad(
                branch, x, mask, idx, tprob, tlogp, tval, bval, chosen, outcome
            )
            opt.update(branch, grads)
            mx.eval(branch.parameters(), opt.state, loss)
            ep_loss += float(np.asarray(loss))
            steps += 1
        rec: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": ep_loss / max(1, steps),
            "epoch_s": time.perf_counter() - t_ep,
            "lr_first": lr_values[0],
            "lr_last": lr_values[-1],
        }
        if heldout is not None:
            rec.update(
                _heldout_metrics(
                    net,
                    heldout,
                    temperature=policy_temp,
                    batch_size=int(batch_size),
                )
            )
        history.append(rec)
        wall = time.perf_counter() - started
        extra = ""
        if heldout is not None:
            extra = (
                f" | heldout agree={rec['teacher_top1_agreement']:.4f} "
                f"KL={rec['policy_kl']:.3f} MAE={rec['value_mae']:.2f} "
                f"RMSE={rec['value_rmse']:.2f}"
            )
        print(
            f"  [{tag}] epoch {epoch:3d}/{epochs} "
            f"lr={lr_values[0]:.2e}->{lr_values[-1]:.2e} "
            f"loss={rec['train_loss']:.5f} "
            f"({rec['epoch_s']:.1f}s, wall {wall:.1f}s){extra}",
            flush=True,
        )
    return history


def _train_joint_stage(
    net,
    ds: dict[str, Any],
    heldout: dict[str, Any] | None,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    lr_min: float,
    grad_clip: float,
    seed: int,
    policy_temp: float,
    huber_delta: float,
    value_weight: float,
    wp_weight: float = 0.0,
    base_ref_arrays: list[np.ndarray] | None = None,
    tag: str,
) -> list[dict[str, Any]]:
    """Stage B: fine-tune the full model (S10 base + branch) jointly."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    n = ds["n"]
    features = ds["features"]
    valid = ds["valid"]
    topk_idx = ds["topk_idx"]
    teacher_value = ds["teacher_value"]
    tprob_np, tlogp_np = _teacher_policy_arrays(
        topk_idx, ds["topk_scores"], policy_temp
    )
    has_s13 = bool(ds.get("has_s13"))
    if wp_weight > 0.0 and not has_s13:
        raise ValueError("wp_weight > 0 requires an S13 dataset")
    chosen_all = ds.get("chosen_action_idx")
    outcome_all = ds.get("outcome_z")
    opt = optim.Adam(learning_rate=float(lr))
    np_rng = np.random.default_rng(int(seed))
    steps_per_epoch = int(math.ceil(n / int(batch_size)))
    total_steps = steps_per_epoch * int(epochs)
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    delta = float(huber_delta)
    weight = float(value_weight)
    clip = float(grad_clip)

    def loss_fn(model, x, mask, idx, tprob, tlogp, tval, chosen, outcome):
        if hasattr(model, "forward_all_mlx"):
            q, logits = model.forward_all_mlx(x)
        else:
            q, logits = model(x), None
        return _distill_loss(
            q, mask, idx, tprob, tlogp, tval,
            delta=delta, value_weight=weight,
            logits=logits, chosen=chosen, outcome=outcome,
            wp_weight=wp_weight,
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
            mask = mx.array(valid[sel])
            idx = mx.array(topk_idx[sel].astype(np.int32))
            tprob = mx.array(tprob_np[sel])
            tlogp = mx.array(tlogp_np[sel])
            tval = mx.array(teacher_value[sel])
            if has_s13:
                chosen = mx.array(chosen_all[sel].astype(np.int32))
                outcome = mx.array(outcome_all[sel].astype(np.float32))
            else:
                chosen = mx.zeros((len(sel),), dtype=mx.int32)
                outcome = mx.zeros((len(sel),), dtype=mx.float32)
            loss, grads = value_and_grad(
                net, x, mask, idx, tprob, tlogp, tval, chosen, outcome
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
            # Backward-compatible aliases (pre-clip).
            "grad_norm_mean": float(np.mean(pre_norms)) if pre_norms else 0.0,
            "grad_norm_max": float(np.max(pre_norms)) if pre_norms else 0.0,
            "grad_clip": clip,
        }
        if base_ref_arrays is not None:
            drift = _base_drift(net, base_ref_arrays)
            rec["base_drift_max_abs"] = drift["max_abs"]
            rec["base_drift_rel_fro"] = drift["rel_fro"]
        if heldout is not None:
            rec.update(
                _heldout_metrics(
                    net,
                    heldout,
                    temperature=policy_temp,
                    batch_size=int(batch_size),
                )
            )
        history.append(rec)
        wall = time.perf_counter() - started
        extra = ""
        if heldout is not None:
            extra = (
                f" | heldout agree={rec['teacher_top1_agreement']:.4f} "
                f"KL={rec['policy_kl']:.3f} MAE={rec['value_mae']:.2f} "
                f"RMSE={rec['value_rmse']:.2f}"
            )
        print(
            f"  [{tag}] epoch {epoch:3d}/{epochs} "
            f"lr={lr_values[0]:.2e}->{lr_values[-1]:.2e} "
            f"loss={rec['train_loss']:.5f} "
            f"grad_norm pre mean={rec['grad_norm_pre_mean']:.3f} "
            f"max={rec['grad_norm_pre_max']:.3f} "
            f"post mean={rec['grad_norm_post_mean']:.3f} "
            f"max={rec['grad_norm_post_max']:.3f} "
            f"({rec['epoch_s']:.1f}s, wall {wall:.1f}s){extra}",
            flush=True,
        )
    return history


def _data_meta_fields(ds: dict[str, Any]) -> dict[str, Any]:
    meta = ds["meta"]
    fields = {
        "teacher": str(meta.get("teacher", "")),
        "teacher_arch": str(meta.get("teacher_arch", "s10")),
        "teacher_ply": int(meta.get("teacher_ply", meta.get("teacher_ply_mode", 2))),
        "teacher_topk": int(meta.get("topk", meta.get("teacher_topk", 6))),
        "teacher_rerank": str(meta.get("teacher_rerank", "r_plus_v2")),
        "teacher_gamma": float(meta.get("teacher_gamma", 1.0)),
        "teacher_second_ply_hold": bool(meta.get("teacher_second_ply_hold", False)),
        "data_dir": ds["dir"],
        "data_states": int(ds["n"]),
        "data_base_seed": int(meta.get("data_base_seed", -1)),
        "data_seed_step": int(meta.get("data_seed_step", 103)),
        "data_schema": str(meta.get("schema", "s12")),
        "data_source_counts": str(
            {str(k): int(v) for k, v in (meta.get("source_counts") or {}).items()}
        ),
    }
    for key in ("beam_k1", "beam_k2", "beam_mode", "actor_mode", "label_teacher"):
        if key in meta and isinstance(meta[key], (int, float, str, bool)):
            fields[key] = meta[key]
    return fields


def _print_metrics_line(tag: str, m: dict[str, Any]) -> None:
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
        f"  [{tag}] heldout agree={m['teacher_top1_agreement']:.4f} "
        f"KL={m['policy_kl']:.4f} MAE={m['value_mae']:.3f} "
        f"RMSE={m['value_rmse']:.3f}{wp}",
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
                f"    [{tag}/{key}] agree={sub['teacher_top1_agreement']:.4f} "
                f"KL={sub['policy_kl']:.4f} MAE={sub['value_mae']:.3f} "
                f"RMSE={sub['value_rmse']:.3f}{wp_sub}",
                flush=True,
            )


def _build_model_for_training(CrossActionValueNet, args: argparse.Namespace):
    """Initialise from a full checkpoint (S12) or from the S10 base."""
    use_wp = bool(args.use_winprob_head)
    if args.init_model:
        init_path = str(args.init_model)
        if not Path(init_path).exists():
            raise SystemExit(f"--init-model not found: {init_path}")
        if use_wp:
            net = CrossActionValueNet.from_npz(init_path, use_winprob_head=True)
        else:
            net = CrossActionValueNet.from_npz(init_path)
        init_kind = "from_npz"
    else:
        init_path = str(args.teacher)
        kwargs = dict(
            seed=int(args.seed),
            var_dim=int(args.var_dim),
            ctx_dim=int(args.ctx_dim),
            hidden_dim=int(args.hidden_dim),
        )
        try:
            net = CrossActionValueNet.from_s10(
                init_path, use_winprob_head=use_wp, **kwargs
            )
        except TypeError:
            if use_wp:
                raise
            net = CrossActionValueNet.from_s10(init_path, **kwargs)
        init_kind = "from_s10"
    return net, init_path, init_kind


def run_train(args: argparse.Namespace) -> int:
    from src.ai.mlx_cross_model import CrossActionValueNet

    two_stage = bool(args.two_stage)
    use_wp = bool(args.use_winprob_head)
    wp_weight = float(args.wp_weight)
    output = Path(args.output)
    final_path = Path(args.final_output) if args.final_output else _final_output_path(output)
    stage_a_path = (
        Path(args.stage_a_output) if args.stage_a_output else _stage_a_output_path(output)
    )
    checks: list[tuple[str, Path]] = [("--output", output), ("final", final_path)]
    if two_stage:
        checks.append(("stage A", stage_a_path))
    for label, path in checks:
        if path.exists():
            raise SystemExit(f"refusing to overwrite existing {label}: {path}")
    if args.stats_json and Path(args.stats_json).exists():
        raise SystemExit(f"refusing to overwrite --stats-json: {args.stats_json}")
    if int(args.epochs) < 1:
        raise SystemExit("--epochs must be >= 1")
    if int(args.batch_size) < 1:
        raise SystemExit("--batch-size must be >= 1")
    if args.train_base:
        raise SystemExit(
            "--train-base is not supported; use --two-stage for Stage A "
            "(branch-only) then Stage B (full-model joint) training"
        )
    if two_stage:
        if int(args.stage_b_epochs) < 1:
            raise SystemExit("--stage-b-epochs must be >= 1")
        if float(args.stage_b_lr) <= 0.0:
            raise SystemExit("--stage-b-lr must be > 0")
        if float(args.stage_b_lr_min) < 0.0:
            raise SystemExit("--stage-b-lr-min must be >= 0")
        if float(args.grad_clip) < 0.0:
            raise SystemExit("--grad-clip must be >= 0")
    if int(args.var_dim) != int(args.ctx_dim):
        raise SystemExit("--var-dim and --ctx-dim must be equal (elementwise interaction)")
    for name in ("var_dim", "ctx_dim", "hidden_dim"):
        if int(getattr(args, name)) < 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be >= 1")
    if wp_weight < 0.0:
        raise SystemExit("--wp-weight must be >= 0")
    if use_wp and wp_weight <= 0.0:
        raise SystemExit("--use-winprob-head requires --wp-weight > 0")
    if wp_weight > 0.0 and not use_wp:
        raise SystemExit("--wp-weight > 0 requires --use-winprob-head")

    ds = _load_dataset(args.data)
    meta = ds["meta"]
    features = ds["features"]
    n = ds["n"]
    has_s13 = bool(ds.get("has_s13"))
    width_dims = int(features.shape[2])
    if width_dims != 78:
        raise SystemExit(f"CrossActionValueNet requires 78D features, got {width_dims}")
    heldout = _load_dataset(args.heldout) if args.heldout else None
    if heldout is not None and int(heldout["features"].shape[2]) != width_dims:
        raise SystemExit("heldout feature dim differs from training data")
    if use_wp and not has_s13:
        raise SystemExit(
            "win-prob head training requires an S13 dataset with outcome_z and "
            "chosen_action_idx"
        )
    if use_wp and heldout is not None and not heldout.get("has_s13"):
        raise SystemExit("win-prob head training requires S13 heldout labels/outcomes")
    policy_temp = float(args.policy_temp)
    huber_delta = float(args.huber_delta)
    value_weight = float(args.value_weight)

    print("=" * 78)
    print(
        f"DISTILL ({'S13 DAgger/winprob' if has_s13 else 'S12'} "
        f"{'two-stage' if two_stage else 'single-stage'}): "
        "CrossActionValueNet supervised distillation"
    )
    print(
        f"Data           : {ds['dir']} states={n} topk={meta.get('topk')} "
        f"features={width_dims}D schema={meta.get('schema', 's12')} "
        f"sources={meta.get('source_counts')} dropped_dead={ds.get('dropped_dead', 0)}"
    )
    print(
        f"Teacher        : {meta.get('teacher')} arch={meta.get('teacher_arch', 's10')} "
        f"ply={meta.get('teacher_ply', 2)} topk={meta.get('topk')} "
        f"second_ply_hold={meta.get('teacher_second_ply_hold', False)}"
    )
    print(f"Data seeds     : base={meta.get('data_base_seed')} (distinct from eval seeds)")
    t0 = time.perf_counter()
    net, init_path, init_kind = _build_model_for_training(CrossActionValueNet, args)
    actual_widths = _model_widths(net)
    if not args.init_model:
        for name in ("var_dim", "ctx_dim", "hidden_dim"):
            if int(getattr(args, name)) != int(actual_widths[name]):
                raise SystemExit(
                    f"width mismatch after init: --{name.replace('_', '-')}="
                    f"{getattr(args, name)} vs model {actual_widths[name]}"
                )
    has_wp = bool(
        getattr(net, "use_winprob_head", False)
        or getattr(net, "arch", "") == "cross78d_wp"
    )
    if use_wp and not has_wp:
        raise SystemExit("--use-winprob-head requested but initialised model has no wp head")
    print(
        f"Init           : {init_kind}({init_path}) -> arch={getattr(net, 'arch', '?')} "
        f"widths={actual_widths['var_dim']}/{actual_widths['ctx_dim']}/"
        f"{actual_widths['hidden_dim']} use_winprob_head={has_wp} seed={args.seed}"
    )
    if two_stage:
        print("Stage A        : base frozen; train branch"
              + ("+wp head" if has_wp else "")
              + f", lr={args.lr}->{args.lr_min} schedule={args.lr_schedule} "
              f"epochs={args.epochs} batch={args.batch_size}")
        print("Stage B        : full model (base+branch"
              + ("+wp head" if has_wp else "")
              + f") joint fine-tune, lr={args.stage_b_lr}->{args.stage_b_lr_min} cosine "
              f"epochs={args.stage_b_epochs} grad_clip={args.grad_clip}")
    else:
        print("Trainable      : branch only (base frozen)")
        print(f"Optimizer      : Adam lr={args.lr} schedule={args.lr_schedule} "
              f"epochs={args.epochs} batch={args.batch_size}")
    print(f"Policy target  : softmax over teacher top-K, temperature={policy_temp}")
    print("Value target   : max teacher top-K return; student value = max valid Q")
    loss_desc = (
        f"KL(teacher||student over 80) + {value_weight} * "
        f"Huber(delta={huber_delta})"
    )
    if has_wp:
        loss_desc += (
            f" + {wp_weight} * BCE(sigmoid(logit_wp(s,a_chosen)), outcome_z)"
        )
    print(f"Loss           : {loss_desc}")
    print(f"Stage A output : {stage_a_path}")
    print(f"Final output   : {final_path}")
    print("=" * 78, flush=True)

    counts = net.parameter_counts()
    print(
        f"  [model] params base={counts['base']} branch={counts['branch']} "
        f"total={counts['total']}",
        flush=True,
    )
    init_base_ref = _base_weight_arrays(net)

    base_vals = _precompute_base_values(net, features, batch_size=1024)
    print(
        f"  [base] precomputed base values for {n} states in "
        f"{time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    heldout_init = None
    ablation_init = None
    heldout_base = None
    ablation_base = None
    if heldout is not None:
        heldout_init = _heldout_metrics(
            net,
            heldout,
            temperature=policy_temp,
            batch_size=int(args.batch_size),
        )
        ablation_init = _ctx_ablation(
            net, heldout, batch_size=int(args.batch_size)
        )
        _print_metrics_line("Init", heldout_init)
        _print_ablation(ablation_init, "Init")
        heldout_base = _heldout_metrics(
            net,
            heldout,
            temperature=policy_temp,
            batch_size=int(args.batch_size),
            base_only=True,
        )
        ablation_base = _ctx_ablation(
            net, heldout, batch_size=int(args.batch_size), base_only=True
        )
        _print_metrics_line("BaseOnly", heldout_base)
        _print_ablation(ablation_base, "BaseOnly")

    data_fields = _data_meta_fields(ds)
    common_loss_fields = {
        "action_dim": ACTION_DIM,
        "action_layout": meta.get("action_layout"),
        "policy_temperature": policy_temp,
        "huber_delta": huber_delta,
        "value_weight": value_weight,
        "wp_weight": wp_weight,
        "use_winprob_head": has_wp,
        "loss": (
            "KL(teacher_topK || student_masked_softmax_80) + value_weight * "
            "Huber(max_valid_Q - teacher_best_return)"
            + (
                " + wp_weight * BCE(sigmoid(logit_wp(s,a_chosen)), outcome_z)"
                if has_wp
                else ""
            )
        ),
        "student_value": "max over valid actions of Q_student"
        + (" (+ wp_scale*logit_wp when head present)" if has_wp else ""),
        "teacher_value": "max over stored teacher top-K labels",
        "wp_auc_note": (
            "AUC over outcome_z in {0,1} (draws z=0.5 excluded from AUC and "
            "counted in wp_auc_n/draw count); Brier/BCE use all rows"
        ),
        "no_saved_best": True,
        "init_model": init_path,
        "init_kind": init_kind,
        "init_arch": str(getattr(net, "arch", "cross78d")),
    }
    widths_fields = {
        "branch_var_dim": int(actual_widths["var_dim"]),
        "branch_ctx_dim": int(actual_widths["ctx_dim"]),
        "branch_hidden_dim": int(actual_widths["hidden_dim"]),
    }

    # ---------------- Stage A (or legacy single stage) ----------------
    stage_a_t0 = time.perf_counter()
    history_a = _train_branch_stage(
        net,
        ds,
        base_vals,
        heldout,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        lr_min=float(args.lr_min),
        schedule=args.lr_schedule,
        seed=int(args.seed),
        policy_temp=policy_temp,
        huber_delta=huber_delta,
        value_weight=value_weight,
        wp_weight=wp_weight if has_wp else 0.0,
        tag="StageA" if two_stage else "Train",
    )
    stage_a_wall = time.perf_counter() - stage_a_t0
    drift_a = _base_drift(net, init_base_ref)
    metrics_a = None
    ablation_a = None
    if heldout is not None:
        metrics_a = _heldout_metrics(
            net,
            heldout,
            temperature=policy_temp,
            batch_size=int(args.batch_size),
            split_sources=has_s13,
        )
        ablation_a = _ctx_ablation(
            net, heldout, batch_size=int(args.batch_size)
        )
        _print_metrics_line("StageA", metrics_a)
        _print_ablation(ablation_a, "StageA")
    print(
        f"  [StageA] base drift vs init: max|dW|={drift_a['max_abs']:.6g} "
        f"relFro={drift_a['rel_fro']:.6g}",
        flush=True,
    )

    meta_a = {
        "final": True,
        "method": (
            "stageA_branch_only_supervised_distillation"
            + ("_with_winprob_head" if has_wp else "")
        ),
        "stage": "A" if two_stage else "single",
        "distill_seed": int(args.seed),
        **data_fields,
        **common_loss_fields,
        **widths_fields,
        "freeze_base": True,
        "trainable": "branch only"
        + (" (+wp head)" if has_wp else "")
        + "; base bit-identical to init",
        "base_drift_reference": init_path,
        "base_drift_max_abs": drift_a["max_abs"],
        "base_drift_rel_fro": drift_a["rel_fro"],
        "optimizer": "Adam",
        "learning_rate": float(args.lr),
        "lr_schedule": str(args.lr_schedule),
        "lr_min": float(args.lr_min),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "grad_clip": 0.0,
        "stage_a_wall_s": float(stage_a_wall),
        "final_train_loss": float(history_a[-1]["train_loss"]) if history_a else None,
    }

    if not two_stage:
        metadata = dict(meta_a)
        metadata["final"] = True
        metadata["train_wall_s"] = float(stage_a_wall)
        net.save_npz(final_path, metadata=metadata)
        print(f"  [SAVED FINAL] -> {final_path}", flush=True)
        print(f"  train wall: {stage_a_wall:.1f}s")
        if args.stats_json:
            _write_stats(
                args.stats_json,
                {
                    "kind": (
                        "s13_dagger_winprob_distillation"
                        if has_s13
                        else "s12_two_stage_distillation"
                    ),
                    "metadata": metadata,
                    "history": history_a,
                    "heldout_init": heldout_init,
                    "ctx_ablation_init": ablation_init,
                    "heldout_base": heldout_base,
                    "ctx_ablation_base": ablation_base,
                    "base_drift": {
                        "reference": init_path,
                        "stage_a": drift_a,
                    },
                    "init": {
                        "init_model": init_path,
                        "init_kind": init_kind,
                        "init_arch": str(getattr(net, "arch", "cross78d")),
                        "use_winprob_head": has_wp,
                    },
                },
            )
        return 0

    net.save_npz(stage_a_path, metadata=meta_a)
    print(f"  [SAVED STAGE A] -> {stage_a_path}", flush=True)

    # ---------------- Stage B: full-model joint fine-tune ----------------
    del base_vals
    net_b = CrossActionValueNet.from_npz(stage_a_path)
    if not two_stage:  # pragma: no cover - guarded above
        raise RuntimeError("unreachable")
    stage_b_t0 = time.perf_counter()
    history_b = _train_joint_stage(
        net_b,
        ds,
        heldout,
        epochs=int(args.stage_b_epochs),
        batch_size=int(args.batch_size),
        lr=float(args.stage_b_lr),
        lr_min=float(args.stage_b_lr_min),
        grad_clip=float(args.grad_clip),
        seed=int(args.seed),
        policy_temp=policy_temp,
        huber_delta=huber_delta,
        value_weight=value_weight,
        wp_weight=wp_weight if has_wp else 0.0,
        base_ref_arrays=init_base_ref,
        tag="StageB",
    )
    stage_b_wall = time.perf_counter() - stage_b_t0
    drift_b = _base_drift(net_b, init_base_ref)
    metrics_b = None
    ablation_b = None
    if heldout is not None:
        metrics_b = _heldout_metrics(
            net_b,
            heldout,
            temperature=policy_temp,
            batch_size=int(args.batch_size),
            split_sources=has_s13,
        )
        ablation_b = _ctx_ablation(
            net_b, heldout, batch_size=int(args.batch_size)
        )
        _print_metrics_line("StageB", metrics_b)
        _print_ablation(ablation_b, "StageB")
    print(
        f"  [StageB] base drift vs init: max|dW|={drift_b['max_abs']:.6g} "
        f"relFro={drift_b['rel_fro']:.6g}",
        flush=True,
    )

    meta_b = {
        "final": True,
        "method": (
            "stageB_full_model_joint_finetune_from_stageA"
            + ("_with_winprob_head" if has_wp else "")
        ),
        "stage": "B",
        "distill_seed": int(args.seed),
        **data_fields,
        **common_loss_fields,
        **widths_fields,
        "freeze_base": False,
        "trainable": "base+branch" + ("+wp head" if has_wp else "") + " (unfrozen)",
        "stage_a_checkpoint": str(stage_a_path),
        "stage_a_epochs": int(args.epochs),
        "stage_a_learning_rate": float(args.lr),
        "stage_a_lr_min": float(args.lr_min),
        "stage_a_wall_s": float(stage_a_wall),
        "base_drift_reference": init_path,
        "base_drift_max_abs": drift_b["max_abs"],
        "base_drift_rel_fro": drift_b["rel_fro"],
        "optimizer": "Adam",
        "learning_rate": float(args.stage_b_lr),
        "lr_schedule": "cosine",
        "lr_min": float(args.stage_b_lr_min),
        "epochs": int(args.stage_b_epochs),
        "batch_size": int(args.batch_size),
        "grad_clip": float(args.grad_clip),
        "grad_clip_type": "global_l2_norm",
        "grad_norm_logged": "pre and post clip, per epoch mean/max",
        "stage_b_wall_s": float(stage_b_wall),
        "train_wall_s": float(stage_a_wall + stage_b_wall),
        "final_train_loss": float(history_b[-1]["train_loss"]) if history_b else None,
    }
    net_b.save_npz(final_path, metadata=meta_b)
    print(f"  [SAVED FINAL] -> {final_path}", flush=True)
    print(
        f"  wall: stageA={stage_a_wall:.1f}s stageB={stage_b_wall:.1f}s "
        f"total={stage_a_wall + stage_b_wall:.1f}s",
        flush=True,
    )

    if args.stats_json:
        payload = {
            "kind": (
                "s13_dagger_winprob_distillation"
                if has_s13
                else "s12_two_stage_distillation"
            ),
            "metadata": meta_b,
            "history": history_a,
            "heldout_init": heldout_init,
            "ctx_ablation_init": ablation_init,
            "heldout_base": heldout_base,
            "ctx_ablation_base": ablation_base,
            "base_drift": {
                "reference": init_path,
                "stage_a": drift_a,
                "stage_b": drift_b,
            },
            "init": {
                "init_model": init_path,
                "init_kind": init_kind,
                "init_arch": str(getattr(net, "arch", "cross78d")),
                "use_winprob_head": has_wp,
                "seed": int(args.seed),
            },
            "stage_a": {
                "metadata": meta_a,
                "history": history_a,
                "heldout_final": metrics_a,
                "ctx_ablation": ablation_a,
                "checkpoint": str(stage_a_path),
                "train_wall_s": float(stage_a_wall),
                "base_drift": drift_a,
            },
            "stage_b": {
                "metadata": meta_b,
                "history": history_b,
                "heldout_final": metrics_b,
                "ctx_ablation": ablation_b,
                "checkpoint": str(final_path),
                "train_wall_s": float(stage_b_wall),
                "base_drift": drift_b,
            },
        }
        _write_stats(args.stats_json, payload)
    return 0


def _write_stats(path: str | Path, payload: dict[str, Any]) -> None:
    stats_path = Path(path)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"  [SAVED STATS] -> {stats_path}")


def run_ablate(args: argparse.Namespace) -> int:
    from src.ai.mlx_cross_model import CrossActionValueNet

    model = CrossActionValueNet.from_npz(args.model)
    ds = _load_dataset(args.heldout)
    results = _ctx_ablation(model, ds, batch_size=args.batch_size)
    results["model"] = str(args.model)
    results["arch"] = str(getattr(model, "arch", "?"))
    q, logits = _predict_q_and_wp_batches(
        model, ds["features"], batch_size=args.batch_size
    )
    overall = _metrics_from_q(
        q, ds, temperature=float(args.policy_temp), logits=logits
    )
    results["heldout_metrics"] = overall
    wp_metrics = None
    if logits is not None and ds.get("has_s13"):
        wp_metrics = _wp_metrics_from_logits(
            logits, ds["chosen_action_idx"], ds["outcome_z"]
        )
        results["wp_metrics"] = wp_metrics
    n = int(results["states"])
    print("=" * 76)
    print("CTX-ZERO ABLATION (student 1-ply argmax on held-out teacher states)")
    print(f"Model     : {args.model}  arch={results['arch']}")
    print(
        f"Heldout   : {ds['dir']} states={n} "
        f"data_base_seed={ds['meta'].get('data_base_seed')}"
    )
    print(
        "Baseline  : teacher top-1 agreement="
        f"{results['teacher_top1_agreement_baseline']:.4f}"
    )
    print("Ranges    : 20:52 = ctx24 + hold8; 62:74 = battle6 + downstack6")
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
    _print_metrics_line("Heldout", overall)
    if wp_metrics:
        auc = wp_metrics.get("wp_auc")
        auc_s = "n/a" if auc is None else f"{auc:.4f}"
        print(
            f"  wp calibration: AUC={auc_s} (n={wp_metrics['wp_auc_n']}, "
            f"draws_excluded={wp_metrics['wp_auc_draws_excluded']}) "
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


# ---------------------------------------------------------------------------
# Dataset merge and pre-registered Config A/B selection
# ---------------------------------------------------------------------------


def run_merge(args: argparse.Namespace) -> int:
    """Concatenate validated datasets (e.g. 150k teacher + 150k DAgger)."""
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
    metas = [
        json.loads((p / "meta.json").read_text(encoding="utf-8")) for p in inputs
    ]
    counts = [int(m.get("states", -1)) for m in metas]
    if any(c <= 0 for c in counts):
        raise SystemExit(f"invalid states in input metas: {counts}")
    total = int(sum(counts))
    has_s13 = [(p / "outcome_z.npy").exists() for p in inputs]
    if any(has_s13) and not all(has_s13):
        raise SystemExit("cannot merge S13 and non-S13 datasets")
    all_s13 = bool(all(has_s13))
    feature_dim = int(metas[0].get("feature_dim", 78))
    topk = int(metas[0].get("topk", 6))
    for m in metas[1:]:
        if int(m.get("feature_dim", 78)) != feature_dim:
            raise SystemExit("feature_dim mismatch across inputs")
        if int(m.get("topk", 6)) != topk:
            raise SystemExit("topk mismatch across inputs")
    print("=" * 76)
    print("MERGE DATASETS")
    for p, m, c, tag in zip(inputs, metas, counts, tags):
        print(
            f"  part {p}: states={c} base_seed={m.get('data_base_seed')} "
            f"schema={m.get('schema', 's12')} source_tag={tag}"
        )
    print(f"  -> {out}: total states={total} topk={topk} feature_dim={feature_dim}")
    print("=" * 76, flush=True)
    features = np.empty((total, ACTION_DIM, feature_dim), dtype=np.float32)
    valid = np.empty((total, ACTION_DIM), dtype=bool)
    topk_idx = np.full((total, topk), -1, dtype=np.int16)
    topk_scores = np.full((total, topk), NEG_INF, dtype=np.float32)
    teacher_value = np.empty(total, dtype=np.float32)
    teacher_choice = np.full(total, -1, dtype=np.int16)
    if all_s13:
        outcome_z = np.empty(total, dtype=np.float32)
        chosen_action_idx = np.empty(total, dtype=np.int32)
        source = np.empty(total, dtype=np.uint8)
    pos = 0
    for idx, (p, tag) in enumerate(zip(inputs, tags)):
        ds = _load_dataset(p)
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
        if all_s13:
            outcome_z[sl] = ds["outcome_z"]
            chosen_action_idx[sl] = ds["chosen_action_idx"]
            if ds.get("source") is not None:
                source[sl] = ds["source"]
            else:
                source[sl] = int(tag)
        pos += n
        del ds
    if all_s13:
        _validate_s13_labels(
            valid=valid,
            topk_idx=topk_idx,
            topk_scores=topk_scores,
            teacher_value=teacher_value,
            teacher_choice=teacher_choice,
            outcome_z=outcome_z,
            chosen_action_idx=chosen_action_idx,
        )
    out.mkdir(parents=True)
    np.save(out / "features.npy", features)
    np.save(out / "valid.npy", valid)
    np.save(out / "topk_idx.npy", topk_idx)
    np.save(out / "topk_scores.npy", topk_scores)
    np.save(out / "teacher_value.npy", teacher_value)
    np.save(out / "teacher_choice.npy", teacher_choice)
    if all_s13:
        np.save(out / "outcome_z.npy", outcome_z)
        np.save(out / "chosen_action_idx.npy", chosen_action_idx)
        np.save(out / "source.npy", source)
    merged_meta: dict[str, Any] = {
        "kind": "merged_s13_dagger_states" if all_s13 else "merged_teacher_states",
        "schema": "s13" if all_s13 else str(metas[0].get("schema", "s12")),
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
        "teacher_arch": str(metas[0].get("teacher_arch", "s10")),
        "teacher_ply": int(metas[0].get("teacher_ply", metas[0].get("beam_k1") is not None and 3 or 2)),
        "action_layout": (
            "rows 0:40 current-track actions; rows 40:80 hold/swap-track actions"
        ),
        "note": "concatenation of validated part datasets in --inputs order",
    }
    if all_s13:
        merged_meta["source_counts"] = {
            str(int(k)): int(np.sum(source == k)) for k in np.unique(source)
        }
        merged_meta["outcome_counts"] = {
            "1.0": int(np.sum(outcome_z == 1.0)),
            "0.5": int(np.sum(outcome_z == 0.5)),
            "0.0": int(np.sum(outcome_z == 0.0)),
        }
        merged_meta["validation"] = {
            "chosen_valid": 100.0,
            "labels_valid": 100.0,
            "outcome_valid": 100.0,
            "outcome_counts": merged_meta["outcome_counts"],
            "source_counts": merged_meta["source_counts"],
            "labels_present_mean": float(
                np.mean((topk_idx >= 0).sum(axis=1))
            ),
        }
    for key in ("beam_k1", "beam_k2", "beam_mode", "actor_mode"):
        if key in metas[0]:
            merged_meta[key] = metas[0][key]
    with open(out / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(merged_meta, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"[SAVED MERGED DATASET] {out} states={total}")
    if all_s13:
        print(
            f"  outcome_counts={merged_meta['outcome_counts']} "
            f"source_counts={merged_meta['source_counts']}"
        )
    return 0


def _candidate_duel_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Convert an official tournament summary (p1=opponent, p2=candidate)."""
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


def _config_gate(
    summaries: Sequence[dict[str, Any]],
    *,
    share_threshold: float = 0.53,
    ci_low_threshold: float = 0.50,
) -> dict[str, Any]:
    records = [_candidate_duel_summary(s) for s in summaries]
    passed = len(records) == 2 and all(
        r["candidate_share"] >= share_threshold
        and r["candidate_ci_low"] > ci_low_threshold
        for r in records
    )
    mean = (
        float(sum(r["candidate_share"] for r in records) / len(records))
        if records
        else float("nan")
    )
    return {
        "records": records,
        "mean_candidate_share": mean,
        "pass": bool(passed),
    }


def select_config(
    a_summaries: Sequence[dict[str, Any]],
    b_summaries: Sequence[dict[str, Any]],
    *,
    share_threshold: float = 0.53,
    ci_low_threshold: float = 0.50,
    margin_pp: float = 1.0,
) -> dict[str, Any]:
    """Pre-registered S13 Config A/B selection rule.

    Gate: on BOTH eval seeds, candidate decisive share >= 53.0% and Wilson
    95% CI low > 50.0%.  Only A passes -> A; only B passes -> B; both pass ->
    B only if mean_B - mean_A >= margin_pp (else simpler A); neither ->
    one diagnostic fallback.
    """
    a = _config_gate(
        a_summaries, share_threshold=share_threshold, ci_low_threshold=ci_low_threshold
    )
    b = _config_gate(
        b_summaries, share_threshold=share_threshold, ci_low_threshold=ci_low_threshold
    )
    mean_diff_pp = 100.0 * (b["mean_candidate_share"] - a["mean_candidate_share"])
    if a["pass"] and b["pass"]:
        if mean_diff_pp >= margin_pp - 1e-9:
            winner = "B"
            reason = (
                f"both pass; B mean lead {mean_diff_pp:+.2f}pp >= {margin_pp}pp "
                f"-> choose Config B"
            )
        else:
            winner = "A"
            reason = (
                f"both pass; B mean lead {mean_diff_pp:+.2f}pp < {margin_pp}pp "
                f"-> prefer structurally simpler Config A"
            )
    elif a["pass"]:
        winner = "A"
        reason = "only Config A passes the gate -> choose Config A"
    elif b["pass"]:
        winner = "B"
        reason = "only Config B passes the gate -> choose Config B"
    else:
        winner = "fallback"
        reason = (
            "both configs fail the gate -> execute exactly one diagnostic "
            "fallback (S10 base + fresh 128/128/256 branch + wp head)"
        )
    return {
        "rule": {
            "share_threshold": share_threshold,
            "ci_low_threshold": ci_low_threshold,
            "both_pass_margin_pp": margin_pp,
            "gate_eval_seeds": ["20265001", "20266001"],
        },
        "config_a": a,
        "config_b": b,
        "mean_diff_pp": float(mean_diff_pp),
        "winner": winner,
        "reason": reason,
    }


def run_select(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing selection json: {out}")
    a_payloads = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.a_json]
    b_payloads = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.b_json]
    result = select_config(
        [p["summary"] for p in a_payloads],
        [p["summary"] for p in b_payloads],
        margin_pp=float(args.margin_pp),
    )
    result["inputs"] = {"A": list(args.a_json), "B": list(args.b_json)}
    result["labels"] = {"A": args.label_a, "B": args.label_b}
    print("=" * 76)
    print("S13 CONFIG A/B PRE-REGISTERED SELECTION")
    for key in ("config_a", "config_b"):
        cfg = result[key]
        print(f"  {key}: pass={cfg['pass']} mean={cfg['mean_candidate_share']*100:.2f}%")
        for rec, src in zip(cfg["records"], args.a_json if key == "config_a" else args.b_json):
            print(
                f"    {src}: candidate {rec['candidate_wins']}-"
                f"{rec['opponent_wins']} draws={rec['draws']} dec={rec['decisive']} "
                f"share={rec['candidate_share']*100:.2f}% "
                f"[{rec['candidate_ci_low']*100:.2f},"
                f"{rec['candidate_ci_high']*100:.2f}]"
            )
    print(f"  mean(B-A) = {result['mean_diff_pp']:+.2f}pp")
    print(f"  WINNER: {result['winner']} — {result['reason']}")
    print("=" * 76, flush=True)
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
        description="teacher/Dagger distillation for CrossActionValueNet (S11/S12/S13)"
    )
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("collect", help="collect deterministic teacher-labelled states")
    c.add_argument("--teacher", default=DEFAULT_S10)
    c.add_argument(
        "--teacher-arch", choices=("auto", "s10", "cross78d"), default="auto",
        help="teacher architecture (auto detects meta_arch from checkpoint)",
    )
    c.add_argument("--out", required=True, help="new dataset directory")
    c.add_argument("--target-states", type=int, default=150000)
    c.add_argument("--matches", type=int, default=520, help="teacher seeds (x2 games)")
    c.add_argument("--seed", type=int, default=20267001, help="data base seed")
    c.add_argument("--max-steps", type=int, default=10000)
    c.add_argument("--batch-size", type=int, default=64)
    c.add_argument("--topk", type=int, default=6)
    c.add_argument("--gamma", type=float, default=1.0)
    c.add_argument("--rerank", default="r_plus_v2")
    c.add_argument(
        "--second-ply-hold", action="store_true", default=False,
        help="also evaluate the hold track at the second ply (teacher search)",
    )
    c.add_argument("--feature-dim", type=int, default=78)
    c.add_argument("--label", default="S10_2ply_teacher")
    c.add_argument("--log-every", type=int, default=10000)
    c.add_argument(
        "--schema", choices=("s12", "s13"), default="s12",
        help="dataset schema: s12 (2-ply teacher labels) or s13 (DAgger + outcomes)",
    )
    c.add_argument(
        "--actor", choices=("teacher", "one_ply"), default="teacher",
        help="S13 actor: locked teacher self-play or S12 1-ply self-play",
    )
    c.add_argument("--beam-k1", type=int, default=6)
    c.add_argument("--beam-k2", type=int, default=3)
    c.add_argument(
        "--source-tag", type=int, default=None,
        help="S13 source tag override (default 0 teacher, 1 one_ply)",
    )
    c.set_defaults(func=run_collect)

    t = sub.add_parser("train", help="supervised branch distillation; writes _final.npz")
    t.add_argument("--data", required=True, help="teacher-labelled dataset directory")
    t.add_argument("--teacher", default=DEFAULT_S10, help="S10 base checkpoint")
    t.add_argument(
        "--init-model", default=None,
        help="full checkpoint to initialise from (S13: S12); retains trained branch",
    )
    t.add_argument(
        "--use-winprob-head", action="store_true", default=False,
        help="attach a zero-init win-probability head (Config B / cross78d_wp)",
    )
    t.add_argument(
        "--wp-weight", type=float, default=0.0,
        help="weight of BCE(sigmoid(logit_wp(s,a_chosen)), outcome_z); 0 disables",
    )
    t.add_argument("--output", required=True, help="checkpoint base path (writes *_final.npz)")
    t.add_argument("--final-output", default=None, help="explicit final path override")
    t.add_argument("--heldout", default=None, help="optional labelled held-out set for metrics")
    t.add_argument("--seed", type=int, default=777001)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    t.add_argument("--lr-min", type=float, default=0.0)
    t.add_argument("--var-dim", type=int, default=32)
    t.add_argument("--ctx-dim", type=int, default=32)
    t.add_argument("--hidden-dim", type=int, default=64)
    t.add_argument(
        "--two-stage", action="store_true", default=False,
        help="S12: Stage A branch-only then Stage B full joint fine-tune",
    )
    t.add_argument("--stage-a-output", default=None, help="explicit Stage A path")
    t.add_argument("--stage-b-epochs", type=int, default=3)
    t.add_argument("--stage-b-lr", type=float, default=1e-5)
    t.add_argument("--stage-b-lr-min", type=float, default=1e-6)
    t.add_argument(
        "--grad-clip", type=float, default=0.0,
        help="global L2 grad-norm clip for Stage B (0 disables)",
    )
    t.add_argument("--policy-temp", type=float, default=2.0)
    t.add_argument("--huber-delta", type=float, default=10.0)
    t.add_argument("--value-weight", type=float, default=1.0)
    t.add_argument(
        "--train-base", action="store_true", default=False,
        help="(not implemented) fine-tune base too; default freezes S10 base",
    )
    t.add_argument("--stats-json", default=None, help="optional new stats json path")
    t.set_defaults(func=run_train)

    a = sub.add_parser("ablate", help="held-out ctx-zero flip-rate ablation")
    a.add_argument("--model", required=True, help="cross final checkpoint")
    a.add_argument("--heldout", required=True, help="held-out dataset directory")
    a.add_argument("--batch-size", type=int, default=256)
    a.add_argument("--policy-temp", type=float, default=2.0)
    a.add_argument("--out", default=None, help="optional new ablation json path")
    a.set_defaults(func=run_ablate)

    m = sub.add_parser("merge", help="concatenate validated datasets into a new directory")
    m.add_argument("--inputs", nargs="+", required=True, help="dataset directories in order")
    m.add_argument("--out", required=True, help="new merged dataset directory")
    m.add_argument("--source-tags", nargs="*", type=int, default=None)
    m.set_defaults(func=run_merge)

    s = sub.add_parser("select", help="pre-registered S13 Config A/B selection from duel JSONs")
    s.add_argument("--a-json", nargs=2, required=True, help="Config A duel JSONs")
    s.add_argument("--b-json", nargs=2, required=True, help="Config B duel JSONs")
    s.add_argument("--out", required=True, help="new selection JSON path")
    s.add_argument("--label-a", default="Config A")
    s.add_argument("--label-b", default="Config B")
    s.add_argument("--margin-pp", type=float, default=1.0)
    s.set_defaults(func=run_select)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
