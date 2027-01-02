"""S14 ``board2d_cross78d``: S12 residual network + 2D afterstate CNN tower.

Architecture
------------
``Board2DCrossActionValueNet`` wraps an unchanged S12
``CrossActionValueNet`` (78 -> 1024x3 -> 1 MLP plus the 128/128/256
cross-action branch) as ``net.base`` and adds a spatial tower as
``net.spatial``:

    Q_s12(s, a)  = net.base(states)[..., a]
    ΔQ_2d(s, a)  = spatial(states, afterstate_board)[..., a]
    Q_total      = Q_s12 + ΔQ_2d (+ wp_scale * logit_wp for Config B)

Only **valid** candidates enter the spatial tower.  Valid rows across the
batch are compacted with a host-side mask (``valid`` is evaluated to NumPy once
per call), gathered with ``mx.take``, and cross-action mean/max are pooled per
state with a padded-gather reduction (MLX 0.32 has no segment_sum/scatter);
results are scattered back through an inverse gather permutation.  Invalid
rows get ``ΔQ_2d = 0`` and ``logit = 0`` so ``Q_total`` equals the S12 value
for those rows (callers mask with -1e30 when selecting).

Fixed row buckets
-----------------
Because MLX compiles/caches a Conv2d kernel per input shape, feeding a
different valid-row count K every step (real tournaments do) caused both
recompilation slowdown and memory growth.  The compacted valid rows are
therefore zero-padded up to the next ``VALID_ROW_BUCKETS`` rung (e.g.
K=2932 -> 3072) before the tower; only the first K rows are used afterwards,
so padding rows never affect outputs.  There are a handful of shapes instead
of thousands: at most ``len(valid_buckets)`` tower graphs.  The buckets are
configurable via ``valid_buckets=`` (saved as ``meta_valid_row_buckets``).

Optional compiled inference
---------------------------
``set_inference_compiled(True)`` lazily wraps the channel derivation + tower +
78D projection in ``mx.compile``, cached per bucket.  Compiled and eager
outputs are bit-identical for the same bucket (tested).  This is an inference
mode only: the compiled graph captures the current weights, so leave it OFF
during training (the training path is eager and fully differentiable through
``nn.value_and_grad(net.spatial, ...)``) and toggle it on after loading a
checkpoint for evaluation/tournaments.  ``set_inference_compiled(False)``
clears the cache.  Changing weights while compiled is enabled requires
clearing/re-enabling the cache.

Spatial tower (default C1=32, C2=64; speed fallback 24/48):

    packed (...,25) -> 4 NHWC channels (occ, holes, row_fill, well)
    stem  Conv3x3(4 -> C1) + RMSNorm + SiLU                     20x10
    2x ResBlock(C1, k3, p1): Conv-RMSNorm-SiLU-Conv-RMSNorm + residual + SiLU
    down  Conv3x3 stride 2 (C1 -> C2) + RMSNorm + SiLU            10x5
    2x ResBlock(C2, k3, p1)
    multiscale: global mean(C2) | global max(C2) | top-half-rows mean |
                bottom-half-rows mean                   -> 4*C2 -> Linear 128
    (RMSNorm here is channel-wise over the HxW spatial axes with learned
    gamma/beta and eps=1e-5; it was chosen over MLX's default GroupNorm
    because default GroupNorm is ~20 ms per call while RMSNorm is a few ms.
    It is written as ``stem_norm``/``down_norm``/``norm1``/``norm2`` with the
    same (C,) gamma/beta arrays, so parameter counts and checkpoint names are
    unchanged.)
    z_board (128); z_act = Linear(78 -> 64) per valid candidate
    h_a = concat(z_board, z_act) (192)
    cross-action masked mean and max of h_a over the 80 candidates of a state
    g = Linear(576 -> 128)([h_a, h_a - mean, h_a - max]) -> SiLU
    ΔQ_2d = Linear(128 -> 1)(g)   [final weight AND bias zero-initialised]
    Config B: logit_wp = Linear(128 -> 1)(g) [zero-initialised],
              wp_scale = raw (1,) parameter [zero-initialised],
              Q_total = Q_s12 + ΔQ_2d + wp_scale * logit_wp

At initialisation ``ΔQ_2d == 0`` and ``logit_wp == 0`` so ``Q_total`` is
bit-identical to the S12 model.  ``randomize_spatial`` produces deterministic
non-zero spatial/WP weights for gates and tests.

Candidate layout and call shapes
--------------------------------
Fast-trainer T=2 states are ``(2,B,40,78)`` (track 0 current piece, track 1
swap piece) and are canonicalised to ``(B,80,78)`` by transposing the two
tracks; cross-action mean/max pool over **all 80** candidates per environment
and the output is reshaped back to ``(2,B,40)``.  ``(N,2,40,78)`` is also
accepted (-> ``(N,2,40)``).  Canonical states are ``(...,80,78)`` (leading
dims arbitrary, e.g. ``(80,78)`` -> ``(80,)``, ``(N,80,78)`` -> ``(N,80)``);
``boards_packed`` has the same leading dims plus trailing 25 (or a bool board
``(...,20,10)``, packed on the host); ``valid`` has the same leading dims plus
trailing 80 (or 40 for the T=2 layouts).  ``valid=None`` means all valid.

Inference API
-------------
    net = Board2DCrossActionValueNet.from_s12()          # S12 + zero-init tower
    q = net(states, packed, valid)                       # full Q_total
    q = net.values_mlx(states, packed, valid)            # alias
    q_total, dq, logits = net.forward_all_mlx(states, packed, valid)
    q = net.delta_mlx(states, packed, valid)             # ΔQ_2d only (no wp)
    q = net.base_values_mlx(states)                      # S12 only (no boards)
    logits = net.wp_logits_mlx(states, packed, valid)    # needs head
    q = net.spatial(states, packed, valid)               # total residual over S12
    resid, dq, logits = net.spatial.forward_all(states, packed, valid)
    net.set_inference_compiled(True)                     # fast tournament path

``net.spatial`` can be trained directly with
``nn.value_and_grad(net.spatial, loss)(net.spatial, ...)`` while
``net.base`` stays fixed; precompute ``bval = net.base_values_mlx(states)``
and form ``q = bval + net.spatial(states, packed, valid)``.  For the T=2
layout both ``bval`` and the spatial output have shape ``(2,B,40)``.

Checkpoint format
-----------------
``save_npz`` writes the S12 base arrays under their exact original names
(``weight_0..weight_7``), the S12 cross-branch arrays (``cross_*``), the
tower arrays (``b2d_*``), and ``meta_*`` entries including
``meta_arch='board2d_cross78d'``, ``meta_c1``, ``meta_c2``,
``meta_use_winprob_head`` and the copied S12 provenance.  Writing is atomic
(temp file + hard link) and refuses to overwrite an existing file.  Loading
validates the exact tower key set, shapes and finiteness.  ``from_npz``
auto-detects board2d archives and plain S12/S11 ``cross78d`` archives;
``from_s12`` only accepts a plain S12/S11 ``cross78d`` archive with the
128/128/256 branch.  S12/S13's own loaders are untouched.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mlx_utils

from .board2d_features import (
    ACTION_DIM,
    BOARDS_COLS,
    BOARDS_ROWS,
    PACKED_BYTES,
    SLOTS,
    STATE_DIM,
    board2d_channels_mlx,
    pack_afterstates,
)
from .mlx_cross_model import (
    ARCH as S12_ARCH,
    ARCH_WP as S12_ARCH_WP,
    CrossActionValueNet,
    _NON_INHERITED_META,
    _coerce_bool_meta,
    _load_base_from_archive,
    _read_meta,
)

ARCH = "board2d_cross78d"
STATE_SIZE = STATE_DIM  # 78
ACTION_DIM = ACTION_DIM  # 80
SLOTS = SLOTS  # 40
DEFAULT_C1 = 32
DEFAULT_C2 = 64
FALLBACK_C1 = 24
FALLBACK_C2 = 48
EMBEDDING_DIM = 128
ACT_DIM = 64
S12_VAR_DIM = 128
S12_HIDDEN_DIM = 256
DEFAULT_S12_PATH = (
    Path(__file__).resolve().parents[2]
    / "checkpoints"
    / "ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz"
)
# Fixed valid-row buckets for the spatial tower.  A compacted batch of K valid
# candidates is zero-padded to the smallest rung >= K before the tower, so the
# Conv2d input shapes (and mx.compile graphs) are bounded and stable even
# though K changes every tournament step.  K above the last rung falls back to
# ceil(K/4096)*4096.
VALID_ROW_BUCKETS = (
    64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 2816, 3072, 3200, 3328,
    3584, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536,
)
# Buckets prewarmed by default for a 64-env inference role (K ~ 2600-3300):
# just above the measured legal-candidate distribution.  Pass an explicit list
# to ``prewarm_inference`` for other batch sizes.
DEFAULT_PREWARM_BUCKETS = (2048, 2816, 3072, 3200, 3328, 4096)
S12_BRANCH_KEYS = (
    "var_proj_weight",
    "var_proj_bias",
    "ctx_proj_weight",
    "ctx_proj_bias",
    "mix_weight",
    "mix_bias",
    "out_weight",
    "out_bias",
)
S12_BRANCH_SHAPES = {
    "var_proj_weight": (S12_VAR_DIM, 34),
    "var_proj_bias": (S12_VAR_DIM,),
    "ctx_proj_weight": (S12_VAR_DIM, 44),
    "ctx_proj_bias": (S12_VAR_DIM,),
    "mix_weight": (S12_HIDDEN_DIM, 3 * S12_VAR_DIM),
    "mix_bias": (S12_HIDDEN_DIM,),
    "out_weight": (1, S12_HIDDEN_DIM),
    "out_bias": (1,),
}

__all__ = [
    "ARCH",
    "STATE_SIZE",
    "ACTION_DIM",
    "DEFAULT_C1",
    "DEFAULT_C2",
    "FALLBACK_C1",
    "FALLBACK_C2",
    "DEFAULT_S12_PATH",
    "VALID_ROW_BUCKETS",
    "DEFAULT_PREWARM_BUCKETS",
    "Board2DCrossActionValueNet",
    "Board2DSpatialTower",
]


def _as_mx_float32(x: Any) -> mx.array:
    if isinstance(x, mx.array):
        return x.astype(mx.float32)
    return mx.array(np.asarray(x, dtype=np.float32))


def _pack_boards_mx(boards: Any) -> mx.array:
    """Return packed uint8 boards ``(...,25)`` as an MLX array."""
    if isinstance(boards, mx.array):
        shape = tuple(int(v) for v in boards.shape)
        if len(shape) >= 2 and shape[-2:] == (BOARDS_ROWS, BOARDS_COLS):
            arr = pack_afterstates(np.asarray(boards))
            return mx.array(arr)
        if not shape or shape[-1] != PACKED_BYTES:
            raise ValueError(
                f"boards_packed must have last dimension {PACKED_BYTES} (or "
                f"trailing ({BOARDS_ROWS},{BOARDS_COLS})), got shape {shape}"
            )
        return boards if boards.dtype == mx.uint8 else boards.astype(mx.uint8)
    arr = np.asarray(boards)
    if arr.ndim >= 2 and arr.shape[-2:] == (BOARDS_ROWS, BOARDS_COLS):
        arr = pack_afterstates(arr)
    if arr.ndim < 1 or arr.shape[-1] != PACKED_BYTES:
        raise ValueError(
            f"boards_packed must have last dimension {PACKED_BYTES} (or "
            f"trailing ({BOARDS_ROWS},{BOARDS_COLS})), got shape {arr.shape}"
        )
    if arr.dtype != np.uint8:
        if arr.dtype.kind not in "uib":
            raise ValueError(
                f"boards_packed must be an integer/bool array, got {arr.dtype}"
            )
        arr = arr.astype(np.uint8)
    return mx.array(np.ascontiguousarray(arr))


def _make_restore(
    mode: tuple,
    leading: tuple[int, ...] = (),
    n_batch: int = 0,
    action_dim: int = ACTION_DIM,
):
    """Build the function mapping canonical ``(N,A)`` results to caller shape.

    ``A`` is normally 80 (two tracks x 40), but single-track 40-action inputs
    (S15 search layers 2/3) are also supported natively: ``action_dim=40``.
    """

    def restore(x: mx.array) -> mx.array:
        kind = mode[0]
        if kind == "single":
            return x.reshape(int(action_dim))
        if kind == "canonical":
            return x.reshape(*leading, int(action_dim))
        if kind == "t_first":
            return mx.transpose(x.reshape(n_batch, 2, SLOTS), (1, 0, 2))
        if kind == "t_mid":
            return x.reshape(n_batch, 2, SLOTS)
        raise AssertionError(f"unknown mode {mode}")

    return restore


def _prepare_states(states: Any):
    """Canonicalise states to ``(N,A,78)`` with A in {40,80}; return (states, restore).

    Supported layouts:
      * ``(A,78)`` single state, A in {40,80};
      * ``(...,A,78)`` canonical batch, A in {40,80};
      * ``(2,N,40,78)`` / ``(N,2,40,78)`` two-track (current+swap) -> A=80.

    A=40 is the native single-track (current only) layout used by S15 search
    layers 2/3 so that invalid swap-track slots never enter the S12 base or
    the Board2D mask.
    """
    x = _as_mx_float32(states)
    shape = tuple(int(v) for v in x.shape)
    if len(shape) == 2:
        if shape[0] not in (ACTION_DIM, SLOTS) or shape[1] != STATE_SIZE:
            raise ValueError(
                f"single-state input must be ({ACTION_DIM},{STATE_SIZE}) or "
                f"({SLOTS},{STATE_SIZE}), got "
                f"{shape}"
            )
        a = int(shape[0])
        return x.reshape(1, a, STATE_SIZE), _make_restore(
            ("single",), action_dim=a
        )
    if len(shape) < 3 or shape[-1] != STATE_SIZE:
        raise ValueError(
            f"states must have last dimension {STATE_SIZE}, got shape {shape}"
        )
    if shape[-2] == ACTION_DIM:
        leading = shape[:-2]
        n = int(np.prod(leading)) if leading else 1
        return x.reshape(n, ACTION_DIM, STATE_SIZE), _make_restore(
            ("canonical",), leading=leading, action_dim=ACTION_DIM
        )
    if len(shape) == 4 and shape[-2] == SLOTS:
        if shape[0] == 2:
            n = shape[1]
            canon = mx.transpose(x, (1, 0, 2, 3)).reshape(n, ACTION_DIM, STATE_SIZE)
            return canon, _make_restore(("t_first",), n_batch=n)
        if shape[1] == 2:
            n = shape[0]
            return x.reshape(n, ACTION_DIM, STATE_SIZE), _make_restore(
                ("t_mid",), n_batch=n
            )
        raise ValueError(
            "40-row states must be (2,N,40,78) (T first) or (N,2,40,78) "
            f"(T middle); got {shape}"
        )
    if len(shape) == 3 and shape[-2] == SLOTS:
        # Native single-track batch: (N,40,78) -> (N,A=40,78).
        n = int(shape[0])
        return x.reshape(n, SLOTS, STATE_SIZE), _make_restore(
            ("canonical",), leading=(n,), action_dim=SLOTS
        )
    raise ValueError(
        "states must be (40,78)/(80,78), (...,40,78)/(...,80,78), "
        "(2,N,40,78) or (N,2,40,78); "
        f"got {shape}"
    )


def _prepare_inputs(states: Any, boards_packed: Any, valid: Any = None):
    """Canonicalise states/boards/valid to ``(N,A)`` (A=40 or 80).

    Returns ``(states_c, packed_c, valid_np, restore)``.  ``A`` follows the
    input layout; A=40 natively represents a single current-only track.
    """
    states_c, restore = _prepare_states(states)
    shape = tuple(int(v) for v in _as_mx_float32(states).shape)
    n = int(states_c.shape[0])
    a_dim = int(states_c.shape[1])

    if boards_packed is None:
        raise ValueError("boards_packed is required for the spatial tower")
    boards = _pack_boards_mx(boards_packed)
    bshape = tuple(int(v) for v in boards.shape)
    if len(bshape) == 2 and len(shape) == 2:
        if bshape != (a_dim, PACKED_BYTES):
            raise ValueError(
                f"boards_packed must have shape ({a_dim},{PACKED_BYTES}) "
                f"for a single state, got {bshape}"
            )
        packed_c = boards.reshape(1, a_dim, PACKED_BYTES)
    elif len(shape) == 4 and shape[-2] == SLOTS and (
        shape[0] == 2 or shape[1] == 2
    ):
        # Two-track (current+swap) layouts; canonical A=80.
        if shape[0] == 2:
            expected = (2, shape[1], SLOTS, PACKED_BYTES)
            if bshape != expected:
                raise ValueError(
                    f"boards_packed must have shape {expected} for T-first "
                    f"states {shape}, got {bshape}"
                )
            packed_c = mx.transpose(boards, (1, 0, 2, 3)).reshape(
                n, ACTION_DIM, PACKED_BYTES
            )
        else:
            expected = (shape[0], 2, SLOTS, PACKED_BYTES)
            if bshape != expected:
                raise ValueError(
                    f"boards_packed must have shape {expected} for T-middle "
                    f"states {shape}, got {bshape}"
                )
            packed_c = boards.reshape(n, ACTION_DIM, PACKED_BYTES)
    elif len(shape) >= 3 and shape[-2] in (ACTION_DIM, SLOTS):
        leading = shape[:-2]
        expected = leading + (a_dim, PACKED_BYTES)
        if bshape != expected:
            raise ValueError(
                f"boards_packed must have shape {expected} to match states "
                f"{shape}, got {bshape}"
            )
        packed_c = boards.reshape(n, a_dim, PACKED_BYTES)
    else:  # pragma: no cover - _prepare_states already validated states
        raise ValueError(f"unsupported states shape {shape}")

    if valid is None:
        valid_np = np.ones((n, a_dim), dtype=bool)
    else:
        v = np.asarray(valid, dtype=bool)
        if len(shape) == 2:
            if v.shape != (a_dim,):
                raise ValueError(
                    f"valid must have shape ({a_dim},) for a single state, "
                    f"got {v.shape}"
                )
            valid_np = v.reshape(1, a_dim)
        elif len(shape) == 4 and shape[-2] == SLOTS and (
            shape[0] == 2 or shape[1] == 2
        ):
            if shape[0] == 2:
                expected = (2, shape[1], SLOTS)
                if v.shape != expected:
                    raise ValueError(
                        f"valid must have shape {expected} for T-first states "
                        f"{shape}, got {v.shape}"
                    )
                valid_np = np.transpose(v, (1, 0, 2)).reshape(n, ACTION_DIM)
            else:
                expected = (shape[0], 2, SLOTS)
                if v.shape != expected:
                    raise ValueError(
                        f"valid must have shape {expected} for T-middle states "
                        f"{shape}, got {v.shape}"
                    )
                valid_np = v.reshape(n, ACTION_DIM)
        elif len(shape) >= 3 and shape[-2] in (ACTION_DIM, SLOTS):
            leading = shape[:-2]
            expected = leading + (a_dim,)
            if v.shape != expected:
                raise ValueError(
                    f"valid must have shape {expected} to match states {shape}, "
                    f"got {v.shape}"
                )
            valid_np = v.reshape(n, a_dim)
        else:  # pragma: no cover
            raise ValueError(f"unsupported states shape {shape}")
    return states_c, packed_c, np.ascontiguousarray(valid_np), restore


def _tree_param_count(tree: Any) -> int:
    return int(
        sum(int(np.prod(leaf.shape)) for _, leaf in mlx_utils.tree_flatten(tree))
    )


def _init_conv_or_linear(module: nn.Module, rng: np.random.Generator) -> None:
    if isinstance(module, nn.Conv2d):
        weight = module.weight
        out_c, kh, kw, in_c = (int(v) for v in weight.shape)
        fan_in = in_c * kh * kw
        w = rng.normal(0.0, np.sqrt(2.0 / float(fan_in)), size=weight.shape)
        b = np.zeros((out_c,), dtype=np.float32)
        module.update(
            {"weight": mx.array(w.astype(np.float32)), "bias": mx.array(b)}
        )
    elif isinstance(module, nn.Linear):
        weight = module.weight
        out_f, in_f = (int(v) for v in weight.shape)
        w = rng.normal(0.0, np.sqrt(2.0 / float(in_f)), size=weight.shape)
        b = np.zeros((out_f,), dtype=np.float32)
        module.update(
            {"weight": mx.array(w.astype(np.float32)), "bias": mx.array(b)}
        )
    elif isinstance(module, _ChannelRMSNorm):
        c = int(module.weight.shape[0])
        module.update(
            {
                "weight": mx.ones((c,), dtype=mx.float32),
                "bias": mx.zeros((c,), dtype=mx.float32),
            }
        )
    else:  # pragma: no cover - defensive
        raise TypeError(f"cannot initialise module type {type(module)}")


class _ChannelRMSNorm(nn.Module):
    """Fast channel-wise RMSNorm for NHWC features.

    For each sample and channel, normalize by the root-mean-square over the two
    spatial axes (H, W), then apply a learned per-channel gamma and beta:
    ``y = x * rsqrt(mean_{H,W}(x^2) + eps) * weight + bias``.  This is a
    GroupNorm-style normalization with one channel per group and no mean
    subtraction; it is elementwise/reduction only and much faster in MLX than
    ``nn.GroupNorm`` on small HxW feature maps.  Parameter arrays (weight,
    bias) have shape (C,), matching the previous GroupNorm layout.
    """

    def __init__(self, channels: int, eps: float = 1e-5,
                 zero_threshold: float = 1e-8):
        super().__init__()
        self.weight = mx.ones((int(channels),), dtype=mx.float32)
        self.bias = mx.zeros((int(channels),), dtype=mx.float32)
        self.eps = float(eps)
        self.zero_threshold = float(zero_threshold)

    def __call__(self, x: mx.array) -> mx.array:
        ms = mx.mean(x * x, axis=(1, 2), keepdims=True)
        # Degenerate (sample, channel) feature maps -- e.g. an all-zero
        # afterstate board gives zero channels through the stem -- have
        # ms == 0.  Normalizing them multiplies the backward gradient by
        # rsqrt(eps) (~316) at *every* norm block, which compounds across the
        # tower and overflows float32 (observed with perfect-clear afterstate
        # candidates).  For those entries bypass the normalization: output the
        # bias and stop the gradient through x.  Non-degenerate entries use the
        # standard channel-wise RMSNorm unchanged.  This keeps the forward
        # finite (identical to x=0 -> bias) and the backward finite.
        degenerate = ms < self.zero_threshold
        normalized = x * mx.rsqrt(ms + self.eps) * self.weight + self.bias
        return mx.where(degenerate, self.bias, normalized)


class _ResBlock(nn.Module):
    """Conv3x3-RMSNorm-SiLU-Conv3x3-RMSNorm residual block with SiLU output."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.norm1 = _ChannelRMSNorm(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = _ChannelRMSNorm(channels)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return nn.silu(x + h)


class Board2DSpatialTower(nn.Module):
    """Spatial tower, per-candidate 78D projection, cross-action pooling, heads.

    ``__call__`` returns the total residual added to S12:
    ``ΔQ_2d + wp_scale * logit_wp`` (the second term is absent without a WP
    head).  ``forward_all`` returns ``(total_residual, ΔQ_2d, logits_or_None)``.
    """

    def __init__(self, c1: int = DEFAULT_C1, c2: int = DEFAULT_C2,
                 use_winprob_head: bool = False, seed: int = 0,
                 valid_buckets: tuple[int, ...] | None = None):
        super().__init__()
        c1 = int(c1)
        c2 = int(c2)
        if c1 < 1 or c2 < 1:
            raise ValueError(f"c1 and c2 must be positive, got {c1}/{c2}")
        self.c1 = c1
        self.c2 = c2
        self.norm = "rms_channel"
        self.norm_eps = 1e-5
        buckets = VALID_ROW_BUCKETS if valid_buckets is None else valid_buckets
        buckets = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
        if not buckets:
            raise ValueError("valid_buckets must contain at least one positive row count")
        self.valid_buckets = buckets
        self.embedding_dim = EMBEDDING_DIM
        self.act_dim = ACT_DIM
        self.use_winprob_head = bool(use_winprob_head)
        # Optional inference-only compiled tower cache (keyed by row bucket).
        self._compiled_inference = False
        self._compiled_tower_cache: dict[int, Any] = {}

        self.stem_conv = nn.Conv2d(4, c1, kernel_size=3, stride=1, padding=1)
        self.stem_norm = _ChannelRMSNorm(c1)
        self.blocks1 = [_ResBlock(c1) for _ in range(2)]
        self.down_conv = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.down_norm = _ChannelRMSNorm(c2)
        self.blocks2 = [_ResBlock(c2) for _ in range(2)]
        self.board_head = nn.Linear(4 * c2, self.embedding_dim)
        self.act_proj = nn.Linear(STATE_SIZE, self.act_dim)
        self.cross_mlp = nn.Linear(
            3 * (self.embedding_dim + self.act_dim), self.embedding_dim
        )
        self.delta_out = nn.Linear(self.embedding_dim, 1)
        if self.use_winprob_head:
            self.wp_head = nn.Linear(self.embedding_dim, 1)
            self.wp_scale = mx.array([0.0], dtype=mx.float32)
        else:
            self.wp_head = None
            self.wp_scale = None

        rng = np.random.default_rng(int(seed))
        for module in self._named_modules().values():
            _init_conv_or_linear(module, rng)
        # Exact zero output heads: ΔQ_2d == 0 (and logit_wp == 0) at init.
        self.delta_out.update({
            "weight": mx.zeros((1, self.embedding_dim), dtype=mx.float32),
            "bias": mx.zeros((1,), dtype=mx.float32),
        })
        if self.use_winprob_head:
            self.wp_head.update({
                "weight": mx.zeros((1, self.embedding_dim), dtype=mx.float32),
                "bias": mx.zeros((1,), dtype=mx.float32),
            })

    # -- parameter names / (de)serialisation helpers ---------------------
    def _named_modules(self) -> dict[str, nn.Module]:
        out: dict[str, nn.Module] = {
            "stem_conv": self.stem_conv,
            "stem_norm": self.stem_norm,
            "down_conv": self.down_conv,
            "down_norm": self.down_norm,
            "board_head": self.board_head,
            "act_proj": self.act_proj,
            "cross_mlp": self.cross_mlp,
            "delta_out": self.delta_out,
        }
        for i, block in enumerate(self.blocks1):
            out[f"blocks1_{i}_conv1"] = block.conv1
            out[f"blocks1_{i}_norm1"] = block.norm1
            out[f"blocks1_{i}_conv2"] = block.conv2
            out[f"blocks1_{i}_norm2"] = block.norm2
        for i, block in enumerate(self.blocks2):
            out[f"blocks2_{i}_conv1"] = block.conv1
            out[f"blocks2_{i}_norm1"] = block.norm1
            out[f"blocks2_{i}_conv2"] = block.conv2
            out[f"blocks2_{i}_norm2"] = block.norm2
        if self.use_winprob_head:
            out["wp"] = self.wp_head
        return out

    def named_parameter_shapes(self) -> dict[str, tuple[int, ...]]:
        shapes: dict[str, tuple[int, ...]] = {}
        for name, module in self._named_modules().items():
            shapes[f"{name}_weight"] = tuple(int(v) for v in module.weight.shape)
            shapes[f"{name}_bias"] = tuple(int(v) for v in module.bias.shape)
        if self.use_winprob_head:
            shapes["wp_scale"] = (1,)
        return shapes

    def named_parameter_arrays(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name, module in self._named_modules().items():
            mx.eval(module.weight, module.bias)
            out[f"{name}_weight"] = np.array(module.weight, dtype=np.float32)
            out[f"{name}_bias"] = np.array(module.bias, dtype=np.float32)
        if self.use_winprob_head:
            mx.eval(self.wp_scale)
            out["wp_scale"] = np.array(self.wp_scale, dtype=np.float32)
        return out

    def load_named_arrays(self, arrays: dict[str, np.ndarray]) -> None:
        """Load validated arrays (names without the ``b2d_`` prefix)."""
        shapes = self.named_parameter_shapes()
        missing = sorted(set(shapes) - set(arrays))
        unexpected = sorted(set(arrays) - set(shapes))
        if missing or unexpected:
            raise ValueError(
                f"spatial arrays mismatch: missing={missing}, unexpected={unexpected}"
            )
        for name, shape in shapes.items():
            arr = np.asarray(arrays[name])
            if tuple(arr.shape) != shape:
                raise ValueError(
                    f"spatial array {name}: shape {arr.shape} != expected {shape}"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"spatial array {name} contains non-finite values")
        for name, module in self._named_modules().items():
            module.update({
                "weight": mx.array(
                    np.asarray(arrays[f"{name}_weight"], dtype=np.float32)
                ),
                "bias": mx.array(
                    np.asarray(arrays[f"{name}_bias"], dtype=np.float32)
                ),
            })
        if self.use_winprob_head:
            self.update({
                "wp_scale": mx.array(
                    np.asarray(arrays["wp_scale"], dtype=np.float32)
                )
            })

    # -- fixed row buckets / compiled inference ---------------------------
    def _row_cap(self, rows: int) -> int:
        """Smallest fixed bucket >= rows (or a 4096-multiple above the ladder)."""
        k = int(rows)
        if k <= 0:
            return 0
        for b in self.valid_buckets:
            if k <= b:
                return int(b)
        return ((k + 4095) // 4096) * 4096

    def set_inference_compiled(self, enabled: bool = True):
        """Enable/disable lazily compiled inference for the spatial tower.

        When enabled, the next call compiles (per row bucket) the channel
        derivation + tower + 78D projection with ``mx.compile`` and caches it.
        Call this only for evaluation with frozen weights: the compiled graph
        captures the current parameter arrays, so after any weight update call
        ``set_inference_compiled(True)`` again (or re-enable it) to rebuild the
        cache.  Training must leave this disabled (default).  Returns ``self``.
        """
        self._compiled_inference = bool(enabled)
        self._compiled_tower_cache.clear()
        return self

    def invalidate_compiled_cache(self) -> None:
        self._compiled_tower_cache.clear()

    def prewarm_inference(self, buckets: Any = None) -> "Board2DSpatialTower":
        """Compile (if enabled) and run the tower on dummy rows per bucket.

        Call after :meth:`set_inference_compiled`\ ``(True)`` and before a timed
        evaluation/tournament loop so first-use compilation of a bucket does not
        land inside the loop.  ``buckets=None`` uses
        ``DEFAULT_PREWARM_BUCKETS`` intersected with this model's ladder
        (suitable for a 64-env inference role); pass an explicit iterable to
        choose other row buckets.  Dummy rows are all-zero and their outputs are
        discarded; only compiled graphs are cached.  Returns ``self``.
        """
        if not self._compiled_inference:
            raise RuntimeError(
                "call set_inference_compiled(True) before prewarm_inference()"
            )
        if buckets is None:
            chosen = [b for b in DEFAULT_PREWARM_BUCKETS if b in self.valid_buckets]
        else:
            chosen = sorted({int(b) for b in buckets})
        for cap in chosen:
            if cap < 1:
                raise ValueError(f"prewarm bucket must be positive, got {cap}")
            fn = self._compiled_tower_cache.get(cap)
            if fn is None:
                fn = mx.compile(self._forward_valid)
                self._compiled_tower_cache[cap] = fn
            dummy_states = mx.zeros((cap, STATE_SIZE), dtype=mx.float32)
            dummy_packed = mx.zeros((cap, PACKED_BYTES), dtype=mx.uint8)
            mx.eval(fn(dummy_states, dummy_packed))
        return self

    @property
    def inference_compiled(self) -> bool:
        return self._compiled_inference

    # -- forward ----------------------------------------------------------
    def _tower(self, channels: mx.array) -> mx.array:
        h = nn.silu(self.stem_norm(self.stem_conv(channels)))
        for block in self.blocks1:
            h = block(h)
        h = nn.silu(self.down_norm(self.down_conv(h)))
        for block in self.blocks2:
            h = block(h)
        # h is (K, 10, 5, C2) after the stride-2 downsampling; take the top
        # and bottom halves of the *downsampled* row dimension (5 rows each).
        half = int(h.shape[1]) // 2
        mean = mx.mean(h, axis=(1, 2))
        gmax = mx.max(h, axis=(1, 2))
        top = mx.mean(h[:, :half, :, :], axis=(1, 2))
        bottom = mx.mean(h[:, half:, :, :], axis=(1, 2))
        pooled = mx.concatenate([mean, gmax, top, bottom], axis=-1)
        return self.board_head(pooled)

    def _forward_valid(self, states_valid: mx.array, packed_valid: mx.array) -> mx.array:
        channels = board2d_channels_mlx(mx, packed_valid)
        z_board = self._tower(channels)
        z_act = self.act_proj(states_valid)
        return mx.concatenate([z_board, z_act], axis=-1)

    def _forward_canonical(
        self, states_c: mx.array, packed_c: mx.array, valid_np: np.ndarray
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Return ``(residual, delta, logits_or_None)`` as ``(N,A)`` arrays."""
        n = int(states_c.shape[0])
        a_dim = int(states_c.shape[1])
        total_rows = n * a_dim
        mask_flat = np.ascontiguousarray(valid_np, dtype=bool).reshape(-1)
        rows = np.flatnonzero(mask_flat)
        rows_mx = mx.array(rows.astype(np.int32))
        states_flat = states_c.reshape(total_rows, STATE_SIZE)
        packed_flat = packed_c.reshape(total_rows, PACKED_BYTES)
        if rows.size == 0:
            zeros = mx.zeros((n, a_dim), dtype=mx.float32)
            logits = zeros if self.use_winprob_head else None
            return zeros, zeros, logits
        k = int(rows.size)
        states_v = mx.take(states_flat, rows_mx, axis=0)
        packed_v = mx.take(packed_flat, rows_mx, axis=0)
        # Zero-pad the compacted valid rows to a fixed bucket so the tower's
        # Conv2d shapes (and any compiled graphs) are stable across steps.
        cap = self._row_cap(k)
        pad = cap - k
        if pad > 0:
            states_in = mx.concatenate(
                [states_v, mx.zeros((pad, STATE_SIZE), dtype=mx.float32)], axis=0
            )
            packed_in = mx.concatenate(
                [packed_v, mx.zeros((pad, PACKED_BYTES), dtype=mx.uint8)], axis=0
            )
        else:
            states_in, packed_in = states_v, packed_v
        if self._compiled_inference:
            fn = self._compiled_tower_cache.get(cap)
            if fn is None:
                fn = mx.compile(self._forward_valid)
                self._compiled_tower_cache[cap] = fn
            h_a_full = fn(states_in, packed_in)
        else:
            h_a_full = self._forward_valid(states_in, packed_in)
        # Padding rows are discarded before pooling / the cross-action MLP, so
        # they cannot affect any output.
        h_a = h_a_full[:k]  # (K,192)
        dim = int(h_a.shape[-1])

        # Per-state cross-action pooling over valid candidates only.
        counts = np.bincount(rows // a_dim, minlength=n).astype(np.int64)
        cmax = int(counts.max())
        offsets = np.cumsum(counts) - counts
        slots = np.arange(cmax, dtype=np.int64)
        positions = offsets[:, None] + slots[None, :]  # (N,cmax)
        valid_slot = slots[None, :] < counts[:, None]
        gather_idx = np.where(valid_slot, positions, 0).astype(np.int32)
        gathered = mx.take(h_a, mx.array(gather_idx.reshape(-1)), axis=0).reshape(
            n, cmax, dim
        )
        slot_mask = mx.array(valid_slot)[..., None]
        zero = mx.array(0.0, dtype=mx.float32)
        neg = mx.array(-1e30, dtype=mx.float32)
        valid_gathered = mx.where(slot_mask, gathered, zero)
        sums = mx.sum(valid_gathered, axis=1)
        denom = mx.array(np.maximum(counts, 1).astype(np.float32))[:, None]
        mean = sums / denom
        masked_for_max = mx.where(slot_mask, gathered, neg)
        gmax = mx.max(masked_for_max, axis=1)
        has_valid = mx.array((counts > 0).astype(bool))[:, None]
        gmax = mx.where(has_valid, gmax, zero)

        row_state = (rows // a_dim).astype(np.int32)
        state_idx = mx.array(row_state)
        mean_rows = mx.take(mean, state_idx, axis=0)
        max_rows = mx.take(gmax, state_idx, axis=0)
        features = mx.concatenate(
            [h_a, h_a - mean_rows, h_a - max_rows], axis=-1
        )
        g = nn.silu(self.cross_mlp(features))
        delta_v = self.delta_out(g)[..., 0].astype(mx.float32)
        if self.use_winprob_head:
            logit_v = self.wp_head(g)[..., 0].astype(mx.float32)
            scale = self.wp_scale.reshape(())
            residual_v = (delta_v + scale * logit_v).astype(mx.float32)
        else:
            logit_v = None
            residual_v = delta_v

        if k == total_rows:
            shape = (n, a_dim)
            return (
                residual_v.reshape(shape),
                delta_v.reshape(shape),
                None if logit_v is None else logit_v.reshape(shape),
            )
        invalid_rows = np.flatnonzero(~mask_flat)
        order = np.concatenate([rows, invalid_rows])
        inverse = np.empty(total_rows, dtype=np.int32)
        inverse[order] = np.arange(total_rows, dtype=np.int32)
        inv_mx = mx.array(inverse)
        zeros_tail = mx.zeros((total_rows - k,), dtype=mx.float32)

        def scatter(values: mx.array) -> mx.array:
            full = mx.concatenate([values, zeros_tail], axis=0)
            return mx.take(full, inv_mx, axis=0).reshape(n, a_dim)

        residual = scatter(residual_v)
        delta = scatter(delta_v)
        logits = None if logit_v is None else scatter(logit_v)
        return residual, delta, logits

    def forward_all(self, states: Any, boards_packed: Any, valid: Any = None):
        """Public spatial forward: ``(residual, ΔQ_2d, logits_or_None)``."""
        states_c, packed_c, valid_np, restore = _prepare_inputs(
            states, boards_packed, valid
        )
        residual, delta, logits = self._forward_canonical(
            states_c, packed_c, valid_np
        )
        return (
            restore(residual),
            restore(delta),
            None if logits is None else restore(logits),
        )

    def __call__(self, states: Any, boards_packed: Any, valid: Any = None):
        return self.forward_all(states, boards_packed, valid)[0]

    def delta_only(self, states: Any, boards_packed: Any, valid: Any = None):
        return self.forward_all(states, boards_packed, valid)[1]

    def parameter_counts(self) -> dict[str, int]:
        total = _tree_param_count(self.parameters())
        wp = 0
        if self.use_winprob_head:
            wp += _tree_param_count(self.wp_head.parameters())
            wp += _tree_param_count({"wp_scale": self.wp_scale})
        return {"spatial": total - wp, "wp": wp, "total": total}


class Board2DCrossActionValueNet(nn.Module):
    """S12 base value/branch network plus a zero-initialised 2D tower."""

    STATE_SIZE = STATE_SIZE
    ACTION_DIM = ACTION_DIM
    ARCH = ARCH
    DEFAULT_C1 = DEFAULT_C1
    DEFAULT_C2 = DEFAULT_C2
    DEFAULT_S12_PATH = DEFAULT_S12_PATH

    def __init__(self, base: CrossActionValueNet, seed: int = 0,
                 c1: int = DEFAULT_C1, c2: int = DEFAULT_C2,
                 use_winprob_head: bool = False,
                 valid_buckets: tuple[int, ...] | None = None):
        super().__init__()
        if not isinstance(base, CrossActionValueNet):
            raise TypeError(
                f"base must be a CrossActionValueNet, got {type(base).__name__}"
            )
        if base.use_winprob_head:
            raise ValueError("base must be a plain S12 cross78d model (no wp head)")
        self.base = base
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.use_winprob_head = bool(use_winprob_head)
        self.arch = ARCH
        self.spatial = Board2DSpatialTower(
            c1=self.c1, c2=self.c2, use_winprob_head=self.use_winprob_head,
            seed=seed, valid_buckets=valid_buckets,
        )
        self.metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Construction / loading / saving
    # ------------------------------------------------------------------
    @classmethod
    def from_s12(cls, path: Any = DEFAULT_S12_PATH, seed: int = 0,
                 c1: int = DEFAULT_C1, c2: int = DEFAULT_C2,
                 use_winprob_head: bool = False, _allow_board2d: bool = False,
                 valid_buckets: tuple[int, ...] | None = None):
        """Load an S12/S11 plain ``cross78d`` checkpoint and add a zero tower.

        The archive must contain the full S12 base (``weight_0..7``) and the
        128/128/256 branch (``cross_*``), with ``meta_arch='cross78d'`` (or no
        arch for legacy cross archives).  Board2d and win-prob archives are
        rejected here; use :meth:`from_npz` for board2d archives.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"S12 checkpoint not found: {path}")
        with np.load(path, allow_pickle=False) as archive:
            weights = _load_base_from_archive(archive, path)
            source_meta = _read_meta(archive)
            cross = {
                key[len("cross_"):]: np.asarray(archive[key], dtype=np.float32)
                for key in archive.files
                if key.startswith("cross_")
            }
        arch = str(source_meta.get("arch", "")).strip()
        if arch == ARCH and not _allow_board2d:
            raise ValueError(
                f"{path}: archive is already {ARCH}; use from_npz to load it"
            )
        if arch == S12_ARCH_WP or any(
            key in cross for key in ("wp_weight", "wp_bias", "wp_scale")
        ):
            raise ValueError(
                f"{path}: win-prob S12 archive not supported as board2d base; "
                "from_s12 requires a plain cross78d S12/S11 archive"
            )
        if not cross:
            raise ValueError(
                f"{path}: no cross_* branch arrays; from_s12 requires a "
                "cross78d S12/S11 archive with the 128/128/256 branch"
            )
        missing = [key for key in S12_BRANCH_KEYS if key not in cross]
        if missing:
            raise ValueError(f"{path}: incomplete S12 branch arrays, missing {missing}")
        for key, shape in S12_BRANCH_SHAPES.items():
            if tuple(cross[key].shape) != shape:
                raise ValueError(
                    f"{path}: cross_{key} has shape {cross[key].shape}, expected "
                    f"{shape} (S12 128/128/256 branch)"
                )
        if not all(np.all(np.isfinite(cross[key])) for key in S12_BRANCH_KEYS):
            raise ValueError(f"{path}: non-finite S12 branch weights")

        base = CrossActionValueNet(
            weights, seed=seed, var_dim=S12_VAR_DIM, ctx_dim=S12_VAR_DIM,
            hidden_dim=S12_HIDDEN_DIM, use_winprob_head=False,
        )
        base.branch.var_proj.update({
            "weight": mx.array(cross["var_proj_weight"]),
            "bias": mx.array(cross["var_proj_bias"]),
        })
        base.branch.ctx_proj.update({
            "weight": mx.array(cross["ctx_proj_weight"]),
            "bias": mx.array(cross["ctx_proj_bias"]),
        })
        base.branch.mix.update({
            "weight": mx.array(cross["mix_weight"]),
            "bias": mx.array(cross["mix_bias"]),
        })
        base.branch.out.update({
            "weight": mx.array(cross["out_weight"]),
            "bias": mx.array(cross["out_bias"]),
        })
        base.metadata = {
            key: value for key, value in source_meta.items()
            if key not in _NON_INHERITED_META
        }
        model = cls(
            base, seed=seed, c1=c1, c2=c2, use_winprob_head=use_winprob_head,
            valid_buckets=valid_buckets,
        )
        model.metadata = dict(base.metadata)
        model.metadata["arch"] = ARCH
        model.metadata["use_winprob_head"] = bool(use_winprob_head)
        return model

    @classmethod
    def from_npz(cls, path: Any, seed: int = 0, c1: int | None = None,
                 c2: int | None = None, use_winprob_head: bool | None = None):
        """Load a board2d archive, or a plain S12/S11 cross78d archive.

        For board2d archives ``meta_arch='board2d_cross78d'`` is required;
        widths, WP flag, tower arrays and metadata are restored exactly and
        validated.  For plain S12/S11 archives the result is equivalent to
        :meth:`from_s12` with ``c1/c2`` defaulting to 32/64.  S13
        ``cross78d_wp`` archives are rejected (use the S13 loader).
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        with np.load(path, allow_pickle=False) as archive:
            meta = _read_meta(archive)
            flat = {key: np.asarray(archive[key]) for key in archive.files}
        arch = str(meta.get("arch", "")).strip()
        b2d_keys = {k: v for k, v in flat.items() if k.startswith("b2d_")}
        if arch == ARCH:
            recorded_size = meta.get("state_size")
            if recorded_size is not None and int(recorded_size) != STATE_SIZE:
                raise ValueError(
                    f"{path}: meta_state_size={recorded_size}, expected {STATE_SIZE}"
                )
            recorded_action = meta.get("action_dim")
            if recorded_action is not None and int(recorded_action) != ACTION_DIM:
                raise ValueError(
                    f"{path}: meta_action_dim={recorded_action}, expected {ACTION_DIM}"
                )
            if "c1" not in meta or "c2" not in meta:
                raise ValueError(f"{path}: board2d archive missing meta_c1/meta_c2")
            c1_meta = int(meta["c1"])
            c2_meta = int(meta["c2"])
            if c1 is not None and int(c1) != c1_meta:
                raise ValueError(
                    f"{path}: meta_c1={c1_meta} does not match requested c1={c1}"
                )
            if c2 is not None and int(c2) != c2_meta:
                raise ValueError(
                    f"{path}: meta_c2={c2_meta} does not match requested c2={c2}"
                )
            if "use_winprob_head" not in meta:
                raise ValueError(
                    f"{path}: board2d archive missing meta_use_winprob_head"
                )
            recorded_norm = meta.get("norm")
            if str(recorded_norm) != "rms_channel":
                raise ValueError(
                    f"{path}: unsupported board2d norm={recorded_norm!r}; this "
                    "code expects 'rms_channel' (archives saved by the earlier "
                    "GroupNorm prototype are incompatible; recreate them)"
                )
            buckets_meta = meta.get("valid_row_buckets")
            buckets = None
            if buckets_meta is not None:
                buckets = tuple(
                    int(part)
                    for part in str(buckets_meta).split(",")
                    if part.strip() != ""
                )
            wp_meta = _coerce_bool_meta(
                meta["use_winprob_head"], path, "use_winprob_head"
            )
            if use_winprob_head is not None and bool(use_winprob_head) != wp_meta:
                raise ValueError(
                    f"{path}: meta_use_winprob_head={wp_meta} does not match "
                    f"requested use_winprob_head={bool(use_winprob_head)}"
                )
            model = cls.from_s12(
                path, seed=seed, c1=c1_meta, c2=c2_meta,
                use_winprob_head=wp_meta, _allow_board2d=True,
                valid_buckets=buckets,
            )
            model._load_spatial_arrays(b2d_keys)
            model.metadata = dict(meta)
            return model
        if b2d_keys:
            raise ValueError(
                f"{path}: b2d_* tower arrays present but meta_arch={arch!r} "
                f"(expected {ARCH!r})"
            )
        if arch == S12_ARCH_WP:
            raise ValueError(
                f"{path}: {S12_ARCH_WP} archives are not supported as board2d "
                "base; load with the S13 loader or use a plain cross78d archive"
            )
        if use_winprob_head is not None and bool(use_winprob_head):
            raise ValueError(
                f"{path}: attaching a WP head is only supported when constructing "
                "from S12 via from_s12(..., use_winprob_head=True), not when "
                "loading an existing plain archive with from_npz"
            )
        return cls.from_s12(
            path, seed=seed,
            c1=DEFAULT_C1 if c1 is None else int(c1),
            c2=DEFAULT_C2 if c2 is None else int(c2),
            use_winprob_head=False,
        )

    def _load_spatial_arrays(self, arrays: dict[str, np.ndarray]) -> None:
        shapes = {
            f"b2d_{name}": shape
            for name, shape in self.spatial.named_parameter_shapes().items()
        }
        given = set(arrays)
        missing = sorted(set(shapes) - given)
        unexpected = sorted(given - set(shapes))
        if missing or unexpected:
            raise ValueError(
                f"board2d archive tower arrays mismatch: missing={missing}, "
                f"unexpected={unexpected}"
            )
        payload: dict[str, np.ndarray] = {}
        for key, shape in shapes.items():
            arr = np.asarray(arrays[key])
            if tuple(arr.shape) != shape:
                raise ValueError(
                    f"board2d archive array {key}: shape {arr.shape} != "
                    f"expected {shape}"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"board2d archive array {key} contains non-finite values"
                )
            payload[key[len("b2d_"):]] = arr.astype(np.float32, copy=False)
        self.spatial.load_named_arrays(payload)

    def _spatial_payload(self) -> dict[str, np.ndarray]:
        return {
            f"b2d_{name}": arr
            for name, arr in self.spatial.named_parameter_arrays().items()
        }

    def _base_payload(self) -> dict[str, np.ndarray]:
        payload: dict[str, np.ndarray] = {}
        for i, weight in enumerate(self.base_weights_numpy()):
            payload[f"weight_{i}"] = weight
        for name, weight in self.cross_weights_numpy().items():
            payload[f"cross_{name}"] = weight
        return payload

    def save_npz(self, path: Any, metadata: dict[str, Any] | None = None) -> None:
        """Save S12 base/branch + ``b2d_*`` tower (+ wp) + metadata atomically.

        Refuses to overwrite an existing file (``FileExistsError``).  The
        archive auto-loads via :meth:`from_npz`; ``meta_arch`` is always
        ``'board2d_cross78d'`` and the S12 arrays keep their original names.
        """
        path = Path(path)
        if path.suffix != ".npz":
            raise ValueError(f"save path must end in .npz, got {path}")
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing file: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)

        payload: dict[str, np.ndarray] = {}
        payload.update(self._base_payload())
        payload.update(self._spatial_payload())

        meta = {
            key: value for key, value in self.metadata.items()
            if key not in _NON_INHERITED_META
        }
        meta.update(metadata or {})
        meta["arch"] = ARCH
        meta["state_size"] = STATE_SIZE
        meta["action_dim"] = ACTION_DIM
        meta["c1"] = int(self.c1)
        meta["c2"] = int(self.c2)
        meta["norm"] = "rms_channel"
        meta["norm_eps"] = float(self.spatial.norm_eps)
        meta["valid_row_buckets"] = ",".join(
            str(int(b)) for b in self.spatial.valid_buckets
        )
        meta["use_winprob_head"] = bool(self.use_winprob_head)
        meta["feature_version"] = "s14-board2d-4ch-78d-v1"
        meta["hidden_sizes"] = "1024-1024-1024"
        meta["branch_var_dim"] = S12_VAR_DIM
        meta["branch_ctx_dim"] = S12_VAR_DIM
        meta["branch_hidden_dim"] = S12_HIDDEN_DIM
        meta["var_idx"] = ",".join(
            str(i) for i in range(0, 20)
        ) + "," + ",".join(str(i) for i in range(52, 62)) + "," + ",".join(
            str(i) for i in range(74, 78)
        )
        meta["shared_idx"] = ",".join(str(i) for i in range(20, 52)) + "," + ",".join(
            str(i) for i in range(62, 74)
        )
        counts = self.parameter_counts()
        meta["spatial_param_count"] = int(counts["spatial"])
        meta["wp_param_count"] = int(counts["wp"])
        meta["total_param_count"] = int(counts["total"])
        if "saved_at" not in meta:
            meta["saved_at"] = datetime.now().isoformat(timespec="seconds")
        for key, value in meta.items():
            if value is None:
                continue
            payload[f"meta_{key}"] = np.asarray(value)

        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with open(tmp, "wb") as handle:
                np.savez(handle, **payload)
            # Hard link fails if the target appeared after the check above, so
            # an existing checkpoint is never replaced.
            os.link(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()

    # ------------------------------------------------------------------
    # Weight accessors
    # ------------------------------------------------------------------
    def base_weights_numpy(self) -> list[np.ndarray]:
        """S12 base MLP weights in original Keras layout (8 arrays)."""
        weights: list[np.ndarray] = []
        for layer in self.base.base_layers.layers:
            mx.eval(layer.weight, layer.bias)
            weights.append(
                np.array(mx.transpose(layer.weight), dtype=np.float32)
            )
            weights.append(np.array(layer.bias, dtype=np.float32))
        return weights

    def cross_weights_numpy(self) -> dict[str, np.ndarray]:
        """S12 cross-branch weights keyed without the ``cross_`` prefix."""
        out: dict[str, np.ndarray] = {}
        branch = self.base.branch
        modules = (
            ("var_proj", branch.var_proj),
            ("ctx_proj", branch.ctx_proj),
            ("mix", branch.mix),
            ("out", branch.out),
        )
        for name, module in modules:
            mx.eval(module.weight, module.bias)
            out[f"{name}_weight"] = np.array(module.weight, dtype=np.float32)
            out[f"{name}_bias"] = np.array(module.bias, dtype=np.float32)
        return out

    def spatial_weights_numpy(self) -> dict[str, np.ndarray]:
        """Tower (+ optional WP head) arrays keyed without the ``b2d_`` prefix."""
        return self.spatial.named_parameter_arrays()

    def wp_weights_numpy(self) -> dict[str, np.ndarray]:
        arrays = self.spatial_weights_numpy()
        out = {
            key: arrays[key]
            for key in ("wp_weight", "wp_bias", "wp_scale")
            if key in arrays
        }
        return out

    def randomize_spatial(self, seed: int = 0, scale: float = 0.05,
                          wp_scale: float = 0.1, randomize_tower: bool = False):
        """Set deterministic non-zero spatial/WP output weights.

        By default only the zero-initialised heads are filled with normal
        draws (``delta_out`` weight/bias ~ N(0, scale); for a WP model the wp
        head weight/bias ~ N(0, scale) and ``wp_scale`` = the given scalar), so
        the tower stays at its deterministic initialization.  With
        ``randomize_tower=True`` every tower module is also re-drawn with He
        normal from the same RNG.  Returns ``self``.
        """
        rng = np.random.default_rng(int(seed))
        if randomize_tower:
            for module in self.spatial._named_modules().values():
                _init_conv_or_linear(module, rng)
        out_w = rng.normal(
            0.0, float(scale), size=tuple(self.spatial.delta_out.weight.shape)
        ).astype(np.float32)
        out_b = rng.normal(
            0.0, float(scale), size=tuple(self.spatial.delta_out.bias.shape)
        ).astype(np.float32)
        self.spatial.delta_out.update({
            "weight": mx.array(out_w), "bias": mx.array(out_b)
        })
        if self.use_winprob_head:
            wp_w = rng.normal(
                0.0, float(scale), size=tuple(self.spatial.wp_head.weight.shape)
            ).astype(np.float32)
            wp_b = rng.normal(
                0.0, float(scale), size=tuple(self.spatial.wp_head.bias.shape)
            ).astype(np.float32)
            self.spatial.wp_head.update({
                "weight": mx.array(wp_w), "bias": mx.array(wp_b)
            })
            self.spatial.update({
                "wp_scale": mx.array([float(wp_scale)], dtype=mx.float32)
            })
        return self

    # ------------------------------------------------------------------
    # Fixed-bucket / compiled inference
    # ------------------------------------------------------------------
    def set_inference_compiled(self, enabled: bool = True):
        """Enable/disable lazily compiled spatial inference (see tower doc)."""
        self.spatial.set_inference_compiled(enabled)
        return self

    @property
    def inference_compiled(self) -> bool:
        return self.spatial.inference_compiled

    def invalidate_compiled_cache(self) -> None:
        self.spatial.invalidate_compiled_cache()

    def prewarm_inference(self, buckets: Any = None):
        """Prewarm compiled tower buckets (see ``spatial.prewarm_inference``)."""
        self.spatial.prewarm_inference(buckets)
        return self

    # ------------------------------------------------------------------
    # Inference API
    # ------------------------------------------------------------------
    def base_values_mlx(self, states: Any) -> mx.array:
        """S12 base + branch Q values, shape matching the state leading dims."""
        states_c, restore = _prepare_states(states)
        n = int(states_c.shape[0])
        a_dim = int(states_c.shape[1])
        values = self.base(states_c.reshape(n * a_dim, STATE_SIZE))
        return restore(values.reshape(n, a_dim))

    def forward_all_mlx(self, states: Any, boards_packed: Any, valid: Any = None):
        """Return ``(Q_total, ΔQ_2d, logits_or_None)`` in caller layout."""
        states_c, packed_c, valid_np, restore = _prepare_inputs(
            states, boards_packed, valid
        )
        n = int(states_c.shape[0])
        a_dim = int(states_c.shape[1])
        base = self.base(states_c.reshape(n * a_dim, STATE_SIZE)).reshape(
            n, a_dim
        )
        residual, delta, logits = self.spatial._forward_canonical(
            states_c, packed_c, valid_np
        )
        total = base + residual
        return (
            restore(total),
            restore(delta),
            None if logits is None else restore(logits),
        )

    def values_mlx(self, states: Any, boards_packed: Any, valid: Any = None):
        """Full ``Q_total = Q_s12 + ΔQ_2d (+ wp_scale * logit_wp)``."""
        return self.forward_all_mlx(states, boards_packed, valid)[0]

    def __call__(self, states: Any, boards_packed: Any, valid: Any = None):
        return self.values_mlx(states, boards_packed, valid)

    def delta_mlx(self, states: Any, boards_packed: Any, valid: Any = None):
        """Spatial value residual ``ΔQ_2d`` only (no S12, no WP term)."""
        return self.forward_all_mlx(states, boards_packed, valid)[1]

    def wp_logits_mlx(self, states: Any, boards_packed: Any, valid: Any = None):
        """Raw per-candidate win-prob logits; raises without a WP head."""
        if not self.use_winprob_head:
            raise RuntimeError(
                "model has no win-probability head; construct with "
                "use_winprob_head=True"
            )
        return self.forward_all_mlx(states, boards_packed, valid)[2]

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def parameter_counts(self) -> dict[str, int]:
        """``{'base', 'spatial', 'wp', 'total'}``.

        ``spatial`` is the tower excluding the optional WP head; ``wp`` is the
        WP head (weight + bias + scale) or 0; ``total`` = base + spatial + wp.
        The ``net.spatial`` subtree therefore holds ``spatial + wp`` params.
        Default widths: base 2,290,178; spatial 317,281; wp 130; total
        2,607,459 (2,607,589 with a WP head).
        """
        base = _tree_param_count(self.base.parameters())
        spatial = _tree_param_count(self.spatial.parameters())
        wp = 0
        if self.use_winprob_head:
            wp = _tree_param_count(self.spatial.wp_head.parameters()) + int(
                np.prod(self.spatial.wp_scale.shape)
            )
        return {
            "base": int(base),
            "spatial": int(spatial - wp),
            "wp": int(wp),
            "total": int(base + spatial),
        }
