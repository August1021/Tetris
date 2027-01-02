"""Candidate scoring for the fast trainer (M1 reference/subset paths).

Public contract (frozen, see ``TRAINER_REWRITE_M0_CONTRACT.md`` §4.4.2):

    load_weights(model) -> ModelWeights
    forward_values(states, weights) -> values          # 1D for (N,D) input
    best_actions(values) -> (picks, best_values)       # last-axis
    score_tracks(states, valid, weights, env_mask=None, *, mode, capacity)
        -> (T,B,40) float32

M1 exactness rules implemented here:

* ``mode="reference"`` loops over tracks and calls the compiled forward on
  exactly the legacy ``(B*40, D_eff)`` shape, once per track, so M1 keeps the
  old four-forward graph shapes (learner/sparring x current/swap).  It never
  flattens T=2 into one ``(2*B*40, D)`` GEMM.  With ``env_mask`` it computes
  the full batch and only masks the output; the GEMM shape is unchanged.
* ``mode="subset"`` (B4) slices env rows after features were built for the
  complete batch and reconstructs a full ``(T,B,40)`` result; unselected envs
  and invalid slots are exactly float32 ``-1e30``.  Not used by M1.
* ``mode="compact"`` (B3) compacts valid rows into a fixed, ladder-aligned
  capacity, runs one fused GEMM for all tracks, and scatters back to the
  original 40 slots before masking.  **M2 candidate; not used or validated in
  M1.**  ``capacity`` is a host-side upper bound / bucket hint (typically
  ``features.candidate_upper(...)``); it is rounded up into the fixed
  ``bucket_ladder(n_selected, T)`` so the compile shapes are finite.
* ``env_mask`` must be host data (NumPy/list) for subset/compact; an MLX mask
  is accepted but converting it would force a device sync (documented, not
  used by M1).
* ``ModelWeights`` is a snapshot.  The caller must call ``load_weights(model)``
  again after every learner update (and after target sync if it scores).
  ``load_weights`` forwards to ``get_weights_device()`` which does not
  synchronize.

A NumPy fallback exists for pure-CPU self-checks (states and weight arrays
NumPy); production paths use MLX.  The NumPy fallback mirrors the same control
flow and is used by the M1 static self-tests.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from .contracts import LEGAL_CANDIDATE_COUNTS, SLOTS
from .features import (
    bucket_capacity,
    bucket_ladder,
    candidate_upper,
    compact_capacity,
)

__all__ = [
    "ModelWeights",
    "load_weights",
    "is_cross_model",
    "is_board2d_model",
    "checkpoint_arch",
    "model_state_size",
    "CROSS_ARCHES",
    "BOARD2D_ARCHES",
    "forward_values",
    "best_actions",
    "score_tracks",
    "candidate_upper",
    "bucket_ladder",
    "bucket_capacity",
    "compact_capacity",
    "inference_stats",
    "reset_inference_stats",
    "set_forward_backend",
]

_NEG_INF = -1e30
_MAX_LEGAL_PER_PIECE = max(LEGAL_CANDIDATE_COUNTS)
_MODES = ("reference", "subset", "compact")
CROSS_ARCHES = ("cross78d", "cross78d_wp")
BOARD2D_ARCHES = ("board2d_cross78d",)
_COMPILED_FORWARD: dict[int, Any] = {}
# Experimental forward-backend switch (M2 A/B).  ``compiled`` is the default
# and preserves the legacy/M1 ``mx.compile`` graph.  With
# ``FAST_TRAINER_FORWARD_BACKEND=eager`` (or ``set_forward_backend("eager")``)
# ``forward_values`` applies the same MLP layers eagerly, which avoids the
# one-time ``mx.compile`` cost (~1.6s for the 78D learner shape) at the price
# of per-op launches.  A/B only; default unchanged.
_FORWARD_BACKEND = os.environ.get(
    "FAST_TRAINER_FORWARD_BACKEND", "compiled"
).strip().lower()
if _FORWARD_BACKEND not in ("compiled", "eager"):
    raise ValueError(
        "FAST_TRAINER_FORWARD_BACKEND must be 'compiled' or 'eager', got "
        f"{_FORWARD_BACKEND!r}"
    )


def set_forward_backend(backend: str) -> None:
    """Select the experiment forward backend (``'compiled'`` or ``'eager'``)."""

    global _FORWARD_BACKEND
    backend = str(backend).strip().lower()
    if backend not in ("compiled", "eager"):
        raise ValueError(
            f"forward backend must be 'compiled' or 'eager', got {backend!r}"
        )
    _FORWARD_BACKEND = backend

# Process-local, read-only counters for M2 profiling / QA reports.  They never
# touch device memory and never force a sync; reset them around a measured
# run (``reset_inference_stats``) and read ``inference_stats`` afterwards.
#   forward_calls : number of compiled-forward invocations (MLX path)
#   forward_shapes: {"<M>x<D>|<model dims>": count} -> compile-shape usage
#   score_calls   : number of score_tracks invocations
#   score_modes   : {"<mode>|T<t>|B<b>|n<n_selected>": count}
#   compact_buckets: {"T<t>|n<n>|hint<raw>|eff<clamped hint>|bucket<fed rows>": count}
#   compact_static_calls: compact calls that used the static-slot host-index
#                    path (``piece_ids`` supplied) instead of the argsort path
#   forward_backends: {"compiled": n, "eager": n} -> forward backend usage
# ``hint`` is the caller's capacity argument (the host candidate_upper bound
# when passed through); ``eff`` is it after safe clamping to the structural
# bound 34*n*T; ``bucket`` is the fixed ladder shape actually fed to the
# forward.  Actual valid rows can be smaller than ``hint`` (top-out); the
# padding at the upper bound is ``bucket - hint``.
_STATS: dict[str, Any] = {}


def _reset_stats() -> None:
    _STATS.clear()
    _STATS.update(
        {
            "forward_calls": 0,
            "forward_shapes": {},
            "score_calls": 0,
            "score_modes": {},
            "compact_buckets": {},
            "compact_static_calls": 0,
            "forward_backends": {},
        }
    )


_reset_stats()


def reset_inference_stats() -> None:
    """Zero the process-local inference profiling counters."""

    _reset_stats()


def inference_stats() -> dict[str, Any]:
    """Return a copy of the inference profiling counters (no device sync)."""

    return {
        "forward_calls": int(_STATS["forward_calls"]),
        "forward_shapes": dict(_STATS["forward_shapes"]),
        "score_calls": int(_STATS["score_calls"]),
        "score_modes": dict(_STATS["score_modes"]),
        "compact_buckets": dict(_STATS["compact_buckets"]),
        "compact_static_calls": int(_STATS["compact_static_calls"]),
        "forward_backends": dict(_STATS["forward_backends"]),
    }


def _weight_dims(weights: ModelWeights) -> str:
    dims = [int(weights.arrays[0].shape[0])]
    for i in range(0, len(weights.arrays), 2):
        dims.append(int(weights.arrays[i].shape[1]))
    return "-".join(str(d) for d in dims)


def _bump(table: dict[str, int], key: str) -> None:
    table[key] = int(table.get(key, 0)) + 1


def _record_forward(M: int, weights: ModelWeights) -> None:
    _STATS["forward_calls"] = int(_STATS["forward_calls"]) + 1
    _bump(
        _STATS["forward_shapes"],
        f"{int(M)}x{int(weights.state_size)}|{_weight_dims(weights)}",
    )


def _record_score(mode: str, T: int, B: int, n_sel: int) -> None:
    _STATS["score_calls"] = int(_STATS["score_calls"]) + 1
    _bump(_STATS["score_modes"], f"{mode}|T{T}|B{B}|n{n_sel}")


def _record_compact(
    T: int, n_sel: int, capacity: int | None, eff_hint: int, bucket: int
) -> None:
    raw = "none" if capacity is None else str(int(capacity))
    _bump(
        _STATS["compact_buckets"],
        f"T{T}|n{n_sel}|hint{raw}|eff{int(eff_hint)}|bucket{int(bucket)}",
    )


@dataclass(frozen=True)
class ModelWeights:
    """Snapshot of alternating Dense kernel/bias tensors (FP32).

    ``cross_model`` is ``None`` for the standard MLP path and holds the loaded
    ``CrossActionValueNet`` for ``meta_arch=cross78d`` and
    ``meta_arch=cross78d_wp`` checkpoints.  In the cross case ``arrays`` still
    describes the S10-format base weights (kept for shape validation /
    accounting), but every value forward must go through ``cross_model`` so
    the residual (and, for wp checkpoints, win-probability) branch is not
    silently dropped.

    ``board2d_model`` holds the live ``Board2DCrossActionValueNet`` for
    ``meta_arch=board2d_cross78d`` checkpoints.  Its base S12 arrays are kept
    in ``arrays`` for shape/accounting only; value forwards need the packed
    afterstate boards and go through ``score_tracks(..., afterstates=...)`` or
    the model directly.
    """

    arrays: tuple[Any, ...]
    state_size: int
    hidden_sizes: tuple[int, ...]
    cross_model: Any = None
    board2d_model: Any = None

    @property
    def arch(self) -> str:
        if self.board2d_model is not None:
            return _board2d_arch_of(self.board2d_model) or "board2d_cross78d"
        if self.cross_model is None:
            return "mlp"
        return _cross_arch_of(self.cross_model) or "cross78d"


def _is_mlx(x: Any) -> bool:
    return type(x).__module__.startswith("mlx")


def _mx():
    # Lazy: importing this module must not initialize MLX.
    import mlx.core as mx

    return mx


def _shape(x: Any) -> tuple[int, ...]:
    if hasattr(x, "shape"):
        return tuple(int(v) for v in x.shape)
    return tuple(int(v) for v in np.asarray(x).shape)


def _make_model_weights(arrays: Any, state_size_hint: int | None = None) -> ModelWeights:
    arrs = tuple(arrays)
    if len(arrs) < 2 or len(arrs) % 2 != 0:
        raise ValueError(
            "weights must contain alternating Dense kernels/biases "
            f"(even length >= 2, got {len(arrs)})"
        )
    first_shape = _shape(arrs[0])
    if len(first_shape) != 2:
        raise ValueError(f"first kernel must be 2D, got shape {first_shape}")
    state_size = int(first_shape[0])
    if state_size_hint is not None and int(state_size_hint) != state_size:
        raise ValueError(
            f"model.state_size={state_size_hint} disagrees with weight shape "
            f"{state_size}"
        )
    hidden: list[int] = []
    prev = state_size
    for i in range(0, len(arrs), 2):
        kernel, bias = arrs[i], arrs[i + 1]
        kshape = _shape(kernel)
        bshape = _shape(bias)
        if len(kshape) != 2 or kshape[0] != prev:
            raise ValueError(
                f"weight_{i} shape {kshape} incompatible with previous width {prev}"
            )
        if len(bshape) != 1 or bshape[0] != kshape[1]:
            raise ValueError(
                f"bias_{i+1} shape {bshape} incompatible with kernel {kshape}"
            )
        if i < len(arrs) - 2:
            hidden.append(int(kshape[1]))
        prev = int(kshape[1])
    return ModelWeights(
        arrays=arrs,
        state_size=state_size,
        hidden_sizes=tuple(hidden),
    )


def load_weights(model) -> ModelWeights:
    """Read a fresh weight snapshot from ``model``.

    For a training ``MLXValueModel`` this forwards to ``get_weights_device()``
    (no host sync; returns the current ``weight.T``/``bias`` arrays).  The
    returned snapshot does not track later optimizer updates, so callers must
    reload after every training step.  For a static model it is cheap and safe
    to call once at setup.

    For a ``CrossActionValueNet`` the returned snapshot carries the live model
    in ``cross_model`` (and its base arrays for shape/accounting); value
    forwards dispatch to the cross model so the residual branch is never
    dropped.  Standard MLP models keep the exact legacy path below.
    """

    if isinstance(model, ModelWeights):
        return model
    if is_board2d_model(model):
        arrays = _board2d_base_arrays(model)
        base = _make_model_weights(
            arrays, int(getattr(model, "STATE_SIZE", 78) or 78)
        )
        return ModelWeights(
            arrays=base.arrays,
            state_size=base.state_size,
            hidden_sizes=base.hidden_sizes,
            board2d_model=model,
        )
    if is_cross_model(model):
        if not hasattr(model, "_base_weights_numpy"):
            raise TypeError(
                "cross model must provide _base_weights_numpy() and values_mlx()"
            )
        arrays = tuple(
            np.asarray(w, dtype=np.float32)
            for w in model._base_weights_numpy()
        )
        base = _make_model_weights(
            arrays, int(getattr(model, "STATE_SIZE", 78))
        )
        return ModelWeights(
            arrays=base.arrays,
            state_size=base.state_size,
            hidden_sizes=base.hidden_sizes,
            cross_model=model,
        )
    meta = getattr(model, "metadata", None)
    if isinstance(meta, dict) and str(meta.get("arch")) in (
        CROSS_ARCHES + BOARD2D_ARCHES
    ):
        raise TypeError(
            f"this checkpoint has meta_arch={str(meta.get('arch'))!r} but was "
            "loaded as a base-only MLXValueModel; load it with "
            "CrossActionValueNet / Board2DCrossActionValueNet (or "
            "eval_fast._load_model) so the residual/win-prob/board2d branches "
            "are evaluated"
        )
    getter = getattr(model, "get_weights_device", None)
    if getter is None:
        getter = getattr(model, "get_weights", None)
    if getter is None:
        raise TypeError(
            "load_weights expects ModelWeights or an object with "
            "get_weights_device()/get_weights()"
        )
    arrays = tuple(getter())
    return _make_model_weights(arrays, getattr(model, "state_size", None))


def _has_cross_impl(model: Any) -> bool:
    """True for an actual CrossActionValueNet-like object (not a base MLP)."""

    if all(
        hasattr(model, name)
        for name in ("base_layers", "branch", "values_mlx", "_base_weights_numpy")
    ):
        return True
    return str(getattr(model, "ARCH", "")) in CROSS_ARCHES


def _cross_arch_of(model: Any) -> str | None:
    """Actual cross architecture of a cross-capable model, else None.

    ``cross78d_wp`` wins when the model advertises a win-prob head via
    ``meta_arch``/``ARCH`` or an explicit ``use_winprob_head``/
    ``has_winprob_head`` flag; otherwise cross models are ``cross78d``.
    A base-only ``MLXValueModel`` whose inherited metadata mentions a cross
    arch is NOT a cross model (``load_weights`` rejects that misuse).
    """

    if model is None:
        return None
    if isinstance(model, ModelWeights):
        if model.board2d_model is not None:
            return None
        if model.cross_model is None:
            return None
        return _cross_arch_of(model.cross_model) or "cross78d"
    if not _has_cross_impl(model):
        return None
    # ``CrossActionValueNet.arch`` is authoritative once the wp head exists:
    # 'cross78d' for plain models, 'cross78d_wp' for a head model (including
    # an in-memory ``from_npz(S12, use_winprob_head=True)`` instance).
    instance_arch = getattr(model, "arch", None)
    if str(instance_arch) in CROSS_ARCHES:
        return str(instance_arch)
    meta = getattr(model, "metadata", None)
    meta_arch = None
    if isinstance(meta, dict) and meta.get("arch") is not None:
        meta_arch = str(meta.get("arch"))
    cls_arch = str(getattr(model, "ARCH", "") or "")
    wp_flag = getattr(model, "use_winprob_head", None)
    if wp_flag is None:
        wp_flag = getattr(model, "has_winprob_head", None)
    if wp_flag is None:
        wp_flag = getattr(model, "uses_winprob_head", None)
    if meta_arch == "cross78d_wp" or cls_arch == "cross78d_wp" or bool(wp_flag):
        return "cross78d_wp"
    if meta_arch in CROSS_ARCHES:
        return meta_arch
    if cls_arch in CROSS_ARCHES:
        return cls_arch
    return "cross78d"


def _has_board2d_impl(model: Any) -> bool:
    """True for an actual Board2DCrossActionValueNet-like object."""

    arch = str(getattr(model, "arch", "") or "")
    cls_arch = str(getattr(model, "ARCH", "") or "")
    if arch in BOARD2D_ARCHES or cls_arch in BOARD2D_ARCHES:
        return True
    # Board2D models expose a spatial tower + delta/values methods; the
    # plain/cross models do not have ``delta_mlx``/``spatial``.
    return hasattr(model, "delta_mlx") and (
        hasattr(model, "spatial") or hasattr(model, "spatial_delta_mlx")
    )


def _board2d_arch_of(model: Any) -> str | None:
    """Actual board2d architecture of a board2d-capable model, else None."""

    if model is None:
        return None
    if isinstance(model, ModelWeights):
        if model.board2d_model is None:
            return None
        return _board2d_arch_of(model.board2d_model) or "board2d_cross78d"
    if not _has_board2d_impl(model):
        return None
    arch = str(getattr(model, "arch", "") or "")
    if arch in BOARD2D_ARCHES:
        return arch
    cls_arch = str(getattr(model, "ARCH", "") or "")
    if cls_arch in BOARD2D_ARCHES:
        return cls_arch
    meta = getattr(model, "metadata", None)
    if isinstance(meta, dict) and str(meta.get("arch")) in BOARD2D_ARCHES:
        return str(meta.get("arch"))
    return "board2d_cross78d"


def _board2d_base_arrays(model: Any) -> tuple[np.ndarray, ...]:
    """S12 base Keras-layout arrays from a Board2D model (for accounting)."""

    for obj in (model, getattr(model, "base", None)):
        if obj is not None and hasattr(obj, "_base_weights_numpy"):
            try:
                arrays = tuple(
                    np.asarray(w, dtype=np.float32)
                    for w in obj._base_weights_numpy()
                )
                if arrays:
                    return arrays
            except Exception:
                pass
    base_layers = getattr(model, "base_layers", None)
    layers = getattr(base_layers, "layers", None)
    if layers is not None:
        mx = _mx()
        arrays = []
        for layer in layers:
            if hasattr(layer, "weight"):
                mx.eval(layer.weight, layer.bias)
                arrays.append(
                    np.asarray(mx.transpose(layer.weight), dtype=np.float32)
                )
                arrays.append(np.asarray(layer.bias, dtype=np.float32))
        if arrays:
            return tuple(arrays)
    raise TypeError(
        "board2d model must expose base S12 weights via _base_weights_numpy() "
        "on itself or .base"
    )


def is_board2d_model(model: Any) -> bool:
    """Return True for a Board2DCrossActionValueNet or its weight snapshot."""

    if model is None:
        return False
    if isinstance(model, ModelWeights):
        return model.board2d_model is not None
    return _has_board2d_impl(model)


def is_cross_model(model: Any) -> bool:
    """Return True for a CrossActionValueNet (cross78d or cross78d_wp)."""

    if model is None:
        return False
    if isinstance(model, ModelWeights):
        return model.cross_model is not None
    if is_board2d_model(model):
        return False
    return _cross_arch_of(model) is not None


def checkpoint_arch(path: Any) -> str | None:
    """Read ``meta_arch`` from an npz checkpoint (None when absent).

    Returns the actual recorded value (``cross78d`` / ``cross78d_wp`` for the
    S11/S12/S13 cross checkpoints).  If someone stripped the metadata, a
    checkpoint carrying ``cross_wp_*`` arrays is reported as ``cross78d_wp``
    and one carrying other ``cross_*`` arrays as ``cross78d``, so the
    residual/win-prob branches cannot be silently dropped.  Standard MLP
    archives return their recorded arch (or None) and keep the legacy loading
    path.
    """

    with np.load(path, allow_pickle=False) as archive:
        arch = None
        if "meta_arch" in archive.files:
            value = archive["meta_arch"].item()
            arch = None if value is None else str(value)
        keys = [str(key) for key in archive.files]
        has_cross = any(key.startswith("cross_") for key in keys)
        has_wp = any(key.startswith("cross_wp_") for key in keys)
        has_b2d = any(key.startswith("b2d_") for key in keys)
    if arch is not None:
        return arch
    if has_b2d:
        return "board2d_cross78d"
    if has_wp:
        return "cross78d_wp"
    return "cross78d" if has_cross else None


def model_state_size(model: Any) -> int:
    """Input width of an MLXValueModel or CrossActionValueNet."""

    size = getattr(model, "state_size", None)
    if size is not None:
        return int(size)
    return int(getattr(model, "STATE_SIZE", 78))


def _apply_weights(mx, states, weights):
    """Exact copy of ``MLXValueModel.apply_weights`` (same op order)."""

    x = states
    for index in range(0, len(weights), 2):
        x = x @ weights[index] + weights[index + 1]
        if index < len(weights) - 2:
            x = mx.maximum(x, 0)
    return x


def _compiled_forward(mx):
    """One compiled value forward with weights threaded as traced arguments."""

    key = id(mx)
    fn = _COMPILED_FORWARD.get(key)
    if fn is None:

        def _forward(states, *weights):
            # Mirrors tools/train_mlx_selfplay.py::_compiled_value_forward.
            return _apply_weights(mx, states, list(weights))[:, 0]

        fn = mx.compile(_forward)
        _COMPILED_FORWARD[key] = fn
    return fn


def _check_weights(weights: Any) -> None:
    if not isinstance(weights, ModelWeights):
        raise TypeError(f"expected ModelWeights, got {type(weights).__name__}")
    arrs = weights.arrays
    if len(arrs) < 2 or len(arrs) % 2 != 0:
        raise ValueError("ModelWeights.arrays must have even length >= 2")
    if int(arrs[0].shape[0]) != int(weights.state_size):
        raise ValueError(
            f"ModelWeights.state_size={weights.state_size} disagrees with "
            f"arrays[0].shape[0]={arrs[0].shape[0]}"
        )
    cm = getattr(weights, "cross_model", None)
    if cm is not None:
        expected = int(getattr(cm, "STATE_SIZE", weights.state_size))
        if expected != int(weights.state_size):
            raise ValueError(
                f"cross model state size {expected} disagrees with "
                f"ModelWeights.state_size={weights.state_size}"
            )


def forward_values(states, weights: ModelWeights):
    """Value forward with weights as traced arguments.

    ``states`` has shape ``(..., D)`` with ``D >= weights.state_size`` (a wider
    legacy state is sliced to the weight width prefix).  Returns ``(...)``
    float32 values: 1D for the legacy ``(N, D)`` call, and the exact same
    compiled ``(B*40, D_eff)`` call shape that M1 requires.
    """

    _check_weights(weights)
    shape = _shape(states)
    if not shape:
        raise ValueError("states must have at least one dimension")
    D = shape[-1]
    if D < weights.state_size:
        raise ValueError(
            f"states last dim {D} is narrower than weights.state_size "
            f"{weights.state_size}"
        )
    if getattr(weights, "board2d_model", None) is not None:
        raise ValueError(
            "board2d_cross78d values require packed afterstate boards; call "
            "score_tracks(..., afterstates=...) or "
            "Board2DCrossActionValueNet.values_mlx(states, packed, valid)"
        )
    cross_model = getattr(weights, "cross_model", None)
    if cross_model is not None:
        # Cross78d checkpoint: evaluate base + residual through the model so
        # the branch is never dropped.  Same prefix-slicing rule as the MLP.
        if _is_mlx(states):
            x = states if D == weights.state_size else states[..., : weights.state_size]
            return cross_model.values_mlx(x)
        x = np.asarray(states, dtype=np.float32)
        if D != weights.state_size:
            x = x[..., : weights.state_size]
        return np.asarray(
            cross_model.values_mlx(x), dtype=np.float32
        )
    if _is_mlx(states):
        if not all(_is_mlx(w) for w in weights.arrays):
            raise TypeError(
                "MLX states require MLX weight arrays; use load_weights(model)"
            )
        mx = _mx()
        if len(shape) == 2 and D == weights.state_size:
            x = states
            out_shape = (shape[0],)
        else:
            x = states.reshape((-1, D))
            if D != weights.state_size:
                x = x[:, : weights.state_size]
            out_shape = shape[:-1]
        _record_forward(int(x.shape[0]), weights)
        if _FORWARD_BACKEND == "eager":
            _bump(_STATS["forward_backends"], "eager")
            out = _apply_weights(mx, x, list(weights.arrays))[:, 0]
        else:
            _bump(_STATS["forward_backends"], "compiled")
            out = _compiled_forward(mx)(x, *weights.arrays)
        return out if tuple(shape[:-1]) == out_shape else out.reshape(out_shape)

    if any(_is_mlx(w) for w in weights.arrays):
        raise TypeError(
            "NumPy states require NumPy weight arrays; got MLX weights"
        )
    x = np.asarray(states, dtype=np.float32)
    if D != weights.state_size:
        x = x.reshape((-1, D))[:, : weights.state_size]
    else:
        x = x.reshape((-1, D))
    for i in range(0, len(weights.arrays), 2):
        w = np.asarray(weights.arrays[i], dtype=np.float32)
        b = np.asarray(weights.arrays[i + 1], dtype=np.float32)
        x = x @ w + b
        if i < len(weights.arrays) - 2:
            x = np.maximum(x, np.float32(0))
    out = np.asarray(x[:, 0], dtype=np.float32)
    return out.reshape(shape[:-1])


def best_actions(values):
    """Argmax + gather along the last axis; returns ``(picks, best_values)``.

    The tie rule is whatever the underlying ``argmax`` does on the legacy
    ``(B, 40)`` values (MLX calls the same op as the old trainer); this helper
    does not reorder or compact the axis, so B3 cannot change ties.
    """

    shape = _shape(values)
    if not shape or shape[-1] <= 0:
        raise ValueError(f"values must have a non-empty last axis, got {shape}")
    if _is_mlx(values):
        mx = _mx()
        picks = mx.argmax(values, axis=-1)
        idx = picks.reshape(shape[:-1] + (1,))
        best = mx.take_along_axis(values, idx, axis=-1)
        best = best.reshape(shape[:-1])
        return picks, best
    arr = np.asarray(values)
    picks = np.argmax(arr, axis=-1)
    idx = np.expand_dims(picks, axis=-1)
    best = np.take_along_axis(arr, idx, axis=-1)
    best = best.reshape(shape[:-1])
    return picks, best


def _norm_env_mask(env_mask: Any, B: int) -> np.ndarray | None:
    """Normalise a host (or, with a sync, device) boolean env mask."""

    if env_mask is None:
        return None
    arr = np.asarray(env_mask, dtype=bool).reshape(-1)
    if arr.shape != (B,):
        raise ValueError(f"env_mask must have shape ({B},), got {arr.shape}")
    return arr


def _valid_mx(mx, valid: Any, shape: tuple[int, int, int]):
    if _is_mlx(valid):
        if _shape(valid) != tuple(shape):
            raise ValueError(
                f"valid must have shape {tuple(shape)}, got {_shape(valid)}"
            )
        return valid if valid.dtype == mx.bool_ else valid.astype(mx.bool_)
    arr = np.asarray(valid, dtype=bool)
    if arr.shape != tuple(shape):
        raise ValueError(f"valid must have shape {tuple(shape)}, got {arr.shape}")
    return mx.array(arr)


def _valid_np(valid: Any, shape: tuple[int, int, int]) -> np.ndarray:
    arr = valid if isinstance(valid, np.ndarray) else np.asarray(valid, dtype=bool)
    if arr.shape != tuple(shape):
        raise ValueError(f"valid must have shape {tuple(shape)}, got {arr.shape}")
    return arr.astype(bool, copy=False)


def _validate_score_inputs(states, valid, weights, env_mask, mode, capacity):
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
    _check_weights(weights)
    shape = _shape(states)
    if len(shape) != 4:
        raise ValueError(
            f"states must be (T,B,{SLOTS},D), got shape {shape}"
        )
    T, B, S, D = shape
    if T not in (1, 2):
        raise ValueError(f"T must be 1 or 2, got {T}")
    if S != SLOTS:
        raise ValueError(f"states slot axis must be {SLOTS}, got {S}")
    if D < weights.state_size:
        raise ValueError(
            f"states width {D} is narrower than weights.state_size "
            f"{weights.state_size}"
        )
    valid_shape = _shape(valid)
    if valid_shape != (T, B, SLOTS):
        raise ValueError(
            f"valid must have shape ({T},{B},{SLOTS}), got {valid_shape}"
        )
    em = _norm_env_mask(env_mask, B)
    if mode == "compact" and capacity is not None:
        capacity = int(capacity)
        if capacity < 0:
            raise ValueError(f"capacity must be non-negative, got {capacity}")
    return T, B, D, em, capacity


def _select_rows(em: np.ndarray | None, B: int):
    """Return selected env indices and the row gather/inverse maps."""

    if em is None:
        sel = np.arange(B, dtype=np.int64)
    else:
        sel = np.flatnonzero(em).astype(np.int64)
    n = int(sel.size)
    if n == 0:
        empty = np.zeros((0,), dtype=np.int32)
        return sel, empty, np.zeros((B * SLOTS,), dtype=np.int32), 0
    slot_ids = np.arange(SLOTS, dtype=np.int64)
    row_idx = (sel[:, None] * SLOTS + slot_ids[None, :]).reshape(-1)
    row_idx = row_idx.astype(np.int32)
    # Unselected rows map to a sentinel bucket entry holding -1e30.
    inv = np.full(B * SLOTS, n * SLOTS, dtype=np.int32)
    inv[row_idx] = np.arange(n * SLOTS, dtype=np.int32)
    return sel, row_idx, inv, n


def _capacity_plan(capacity: int | None, n_sel: int, T: int):
    """Return ``(bucket_capacity, effective_hint)`` for a compact call.

    The hint (host ``candidate_upper`` result by default) is clamped to the
    structural bound ``34*n_sel*T`` and rounded up into the fixed ladder for
    this role shape.  A hint that is too *large* is always safe (it is only a
    compile-shape / padding choice); a hint smaller than the actual number of
    legal rows silently drops legal rows in the MLX path, so callers must pass
    the candidate_upper bound for the tracks included in this call.
    """

    if n_sel <= 0:
        return 0, 0
    max_rows = _MAX_LEGAL_PER_PIECE * n_sel * T
    if capacity is None:
        hint = max_rows
    else:
        hint = int(capacity)
        if hint < 0:
            raise ValueError(f"capacity must be non-negative, got {hint}")
        if hint == 0:
            hint = max_rows
        # A hint computed for a larger track count (e.g. both tracks while
        # scoring T=1 per track) is still a safe over-estimate; clamping to
        # the structural bound for *this* call keeps the bucket ladder tight.
        if hint > max_rows:
            hint = max_rows
    return bucket_capacity(hint, n_sel, T), hint


# ---------------------------------------------------------------------------
# Static-slot host-index compaction (M2 Plan A, optional via ``piece_ids``)
# ---------------------------------------------------------------------------
#
# The engine's legal move table for a piece is fixed: slot a is legal iff
# ``moves[p, a, 0] >= 0`` (the same ``rot >= 0`` mask that makes up the
# engine's ``valid``).  A board can only *remove* candidates from that set
# (top-out / spawn collision), never add one.  Therefore, given the host
# piece ids, the set of "static" slots is a provable superset of the actual
# valid rows.  We gather exactly those rows (the bucket shape is still the
# fixed ladder capacity), run one GEMM, scatter the scores back to their
# original flat positions, and finally mask by the real device ``valid``:
#
#   * no device argsort / inverse permutation / valid read;
#   * capacity is checked on the host against the exact static row count U,
#     so an undersized hint raises instead of silently dropping rows;
#   * board-invalid static rows are computed but masked; they replace dummy
#     padding rows of the old design, so the GEMM shape (and FLOPs) for a
#     given capacity are unchanged and valid-row values are unchanged up to
#     the same M-dependent GEMM rounding as before.

_STATIC_SLOT_TABLE: Any = None
_STATIC_SLOT_COUNTS: Any = None


def _static_slot_table():
    """Per-piece legal slot ids derived from the engine's own move table."""

    global _STATIC_SLOT_TABLE, _STATIC_SLOT_COUNTS
    if _STATIC_SLOT_TABLE is None:
        from ..engine import _tables

        _, moves = _tables()
        slots = [
            np.flatnonzero(moves[p, :, 0] >= 0).astype(np.int32)
            for p in range(len(LEGAL_CANDIDATE_COUNTS))
        ]
        counts = tuple(int(s.size) for s in slots)
        if counts != tuple(int(c) for c in LEGAL_CANDIDATE_COUNTS):
            raise RuntimeError(
                "engine move-table legal counts changed: "
                f"{counts} != {tuple(LEGAL_CANDIDATE_COUNTS)}; static-slot "
                "compaction needs an updated slot table"
            )
        maxn = max(counts)
        table = np.full((len(slots), maxn), -1, dtype=np.int32)
        for p, s in enumerate(slots):
            table[p, : s.size] = s
        _STATIC_SLOT_TABLE = table
        _STATIC_SLOT_COUNTS = np.asarray(counts, dtype=np.int32)
    return _STATIC_SLOT_TABLE, _STATIC_SLOT_COUNTS


def _normalise_piece_ids(piece_ids, swap_piece_ids, T, B) -> np.ndarray:
    """Return host int64 piece ids shaped ``(T,B)``."""

    raw = np.asarray(piece_ids, dtype=np.int64)
    if raw.shape == (T, B):
        if swap_piece_ids is not None:
            raise ValueError(
                "pass either piece_ids shaped (T,B) or piece_ids + "
                "swap_piece_ids shaped (B,), not both"
            )
        ids = raw
    elif raw.shape == (B,):
        ids = np.empty((T, B), dtype=np.int64)
        ids[0] = raw
        if T == 2:
            if swap_piece_ids is None:
                raise ValueError(
                    "T=2 static-slot compact needs swap_piece_ids (B,) or "
                    "piece_ids shaped (2,B)"
                )
            sw = np.asarray(swap_piece_ids, dtype=np.int64)
            if sw.shape != (B,):
                raise ValueError(
                    f"swap_piece_ids must have shape ({B},), got {sw.shape}"
                )
            ids[1] = sw
        elif swap_piece_ids is not None:
            raise ValueError("swap_piece_ids is only valid for T=2")
    else:
        raise ValueError(
            f"piece_ids must have shape ({B},) or ({T},{B}), got {raw.shape}"
        )
    if ids.size and (ids.min() < 0 or ids.max() >= len(LEGAL_CANDIDATE_COUNTS)):
        raise ValueError("piece_ids values must be in 0..6")
    return ids


def _static_compact_index(piece_ids, swap_piece_ids, em, track_mask, T, B):
    """Build flat gather positions for all static-legal rows of active tracks.

    Returns ``(src, U)`` where ``src`` is ``(U,)`` int32 positions into the
    flattened ``(T*B*40,)`` state slot array.  The row order is deterministic
    (active env-track row-major; ascending legal slot id within a piece).
    """

    table, counts = _static_slot_table()
    ids = _normalise_piece_ids(piece_ids, swap_piece_ids, T, B)
    if track_mask is None:
        tm = None
    else:
        tm = np.asarray(track_mask, dtype=bool)
        if T == 1 and tm.shape == (B,):
            tm = tm.reshape((1, B))
        if tm.shape != (T, B):
            raise ValueError(
                f"track_mask must have shape ({T},{B}), got {tm.shape}"
            )
    sel = np.ones(B, dtype=bool) if em is None else em
    active = (
        np.broadcast_to(sel[None, :], (T, B))
        if tm is None
        else (sel[None, :] & tm)
    )
    tb = np.flatnonzero(active.reshape(-1))
    if tb.size == 0:
        return np.zeros((0,), dtype=np.int32), 0
    p = ids.reshape(-1)[tb].astype(np.int64)
    cnt = counts[p].astype(np.int64)
    starts = np.cumsum(cnt) - cnt
    U = int(starts[-1] + cnt[-1])
    within = np.arange(U, dtype=np.int64) - np.repeat(starts, cnt)
    piece_of_row = np.repeat(p, cnt)
    slot = table[piece_of_row, within]
    if slot.size and int(slot.min()) < 0:
        raise RuntimeError("static slot table lookup produced a negative slot")
    # tb = t*B + b; flat state position = (t*B + b)*40 + slot.
    src = (np.repeat(tb.astype(np.int64), cnt) * SLOTS + slot).astype(np.int32)
    return src, U


def _static_capacity_plan(capacity, U: int, n_sel: int, T: int):
    """Return ``(C, eff_hint)`` for the static path, checking C >= U."""

    max_rows = _MAX_LEGAL_PER_PIECE * n_sel * T
    if capacity is None or int(capacity) == 0:
        return bucket_capacity(U, n_sel, T), U
    raw = int(capacity)
    if raw < 0:
        raise ValueError(f"capacity must be non-negative, got {raw}")
    eff = min(raw, max_rows)
    C = bucket_capacity(eff, n_sel, T)
    if C < U:
        raise ValueError(
            f"compact capacity hint {raw} maps to bucket {C}, smaller than "
            f"the {U} static candidate rows for this call; pass capacity >= "
            "candidate_upper(...) / compact_capacity(...)"
        )
    return C, eff


# ---------------------------------------------------------------------------
# MLX implementations
# ---------------------------------------------------------------------------


def _reference_mlx(mx, states, valid, weights, em):
    T, B, _, D = _shape(states)
    d_eff = int(weights.state_size)
    values = []
    for t in range(T):
        flat = states[t].reshape((B * SLOTS, D))
        if D != d_eff:
            flat = flat[:, :d_eff]
        values.append(forward_values(flat, weights).reshape((B, SLOTS)))
    out = mx.stack(values, axis=0)  # (T,B,40)
    neg = mx.array(_NEG_INF, dtype=mx.float32)
    keep = _valid_mx(mx, valid, (T, B, SLOTS))
    out = mx.where(keep, out, neg)
    if em is not None:
        out = mx.where(mx.array(em)[None, :, None], out, neg)
    return out


def _subset_mlx(mx, states, valid, weights, em):
    T, B, _, D = _shape(states)
    d_eff = int(weights.state_size)
    neg = mx.array(_NEG_INF, dtype=mx.float32)
    sel, row_idx, inv, n = _select_rows(em, B)
    if n == 0:
        return mx.full((T, B, SLOTS), _NEG_INF, dtype=mx.float32)
    idx_mx = mx.array(row_idx, dtype=mx.int32)
    inv_mx = mx.array(inv, dtype=mx.int32)
    sentinel = mx.full((1,), _NEG_INF, dtype=mx.float32)
    outs = []
    for t in range(T):
        flat = states[t].reshape((B * SLOTS, D))
        if D != d_eff:
            flat = flat[:, :d_eff]
        x = mx.take(flat, idx_mx, axis=0)
        v = forward_values(x, weights).reshape((n * SLOTS,))
        bucket = mx.concatenate([v, sentinel], axis=0)
        full = mx.take(bucket, inv_mx, axis=0).reshape((B, SLOTS))
        outs.append(full)
    out = mx.stack(outs, axis=0)
    # Rows of unselected envs were mapped to the -1e30 sentinel by ``inv``
    # already, so only the per-slot validity mask is needed here (no extra
    # env_mask tensor / AND in the hot path).
    keep = _valid_mx(mx, valid, (T, B, SLOTS))
    return mx.where(keep, out, neg)


def _compact_mlx(mx, states, valid, weights, em, capacity):
    T, B, _, D = _shape(states)
    d_eff = int(weights.state_size)
    neg = mx.array(_NEG_INF, dtype=mx.float32)
    n = B if em is None else int(em.sum())
    N = T * B * SLOTS
    if n == 0:
        return mx.full((T, B, SLOTS), _NEG_INF, dtype=mx.float32)
    C, eff_hint = _capacity_plan(capacity, n, T)
    C_eff = min(C, N)
    _record_compact(T, n, capacity, eff_hint, C_eff)
    valid_mx = _valid_mx(mx, valid, (T, B, SLOTS))
    if em is None:
        keep = valid_mx
    else:
        keep = valid_mx & mx.array(em)[None, :, None]
    keep_flat = keep.reshape((N,))
    order = mx.argsort((~keep_flat).astype(mx.int32)).astype(mx.int32)
    idx = order[:C_eff]
    flat = states.reshape((N, D))
    if D != d_eff:
        flat = flat[:, :d_eff]
    x = mx.take(flat, idx, axis=0)
    v = forward_values(x, weights).reshape((C_eff,))
    # Scatter the bucket scores back to their original flat positions.  This
    # replaces a second argsort (inverse permutation) + concat + take with one
    # functional scatter; ``put_along_axis`` is already used by the replay
    # ring on the same MLX build.  Unwritten rows stay at -1e30 and the final
    # ``where(keep, ...)`` masks padded/invalid/unselected rows anyway.
    full_flat = mx.full((N,), _NEG_INF, dtype=mx.float32)
    full_flat = mx.put_along_axis(full_flat, idx, v, axis=0)
    full = full_flat.reshape((T, B, SLOTS))
    return mx.where(keep, full, neg)


def _compact_mlx_static(mx, states, valid, weights, em, capacity,
                        piece_ids, swap_piece_ids, track_mask):
    """Static-slot host-index compact: no device argsort, no valid read."""

    T, B, _, D = _shape(states)
    d_eff = int(weights.state_size)
    n_sel = B if em is None else int(em.sum())
    N = T * B * SLOTS
    neg = mx.array(_NEG_INF, dtype=mx.float32)
    if n_sel == 0:
        return mx.full((T, B, SLOTS), _NEG_INF, dtype=mx.float32)
    src, U = _static_compact_index(
        piece_ids, swap_piece_ids, em, track_mask, T, B
    )
    if U == 0:
        return mx.full((T, B, SLOTS), _NEG_INF, dtype=mx.float32)
    C, eff_hint = _static_capacity_plan(capacity, U, n_sel, T)
    C_eff = min(C, N)
    if C_eff < U:
        raise ValueError(
            f"static compact bucket {C_eff} is smaller than the {U} static "
            "candidate rows"
        )
    _record_compact(T, n_sel, capacity, eff_hint, C_eff)
    _STATS["compact_static_calls"] = int(_STATS["compact_static_calls"]) + 1
    idx = np.zeros((C_eff,), dtype=np.int32)
    idx[:U] = src
    idx_mx = mx.array(idx, dtype=mx.int32)
    src_mx = mx.array(src, dtype=mx.int32)
    flat = states.reshape((N, D))
    if D != d_eff:
        flat = flat[:, :d_eff]
    x = mx.take(flat, idx_mx, axis=0)
    v = forward_values(x, weights).reshape((C_eff,))
    full_flat = mx.full((N,), _NEG_INF, dtype=mx.float32)
    full_flat = mx.put_along_axis(full_flat, src_mx, v[:U], axis=0)
    full = full_flat.reshape((T, B, SLOTS))
    valid_mx = _valid_mx(mx, valid, (T, B, SLOTS))
    return mx.where(valid_mx, full, neg)


# ---------------------------------------------------------------------------
# NumPy fallback (pure-CPU self-checks; same control flow)
# ---------------------------------------------------------------------------


def _reference_np(states, valid, weights, em):
    T, B, _, D = _shape(states)
    d_eff = int(weights.state_size)
    arr = np.asarray(states, dtype=np.float32)
    values = []
    for t in range(T):
        flat = arr[t].reshape((B * SLOTS, D))
        if D != d_eff:
            flat = flat[:, :d_eff]
        values.append(forward_values(flat, weights).reshape((B, SLOTS)))
    out = np.stack(values, axis=0)
    keep = _valid_np(valid, (T, B, SLOTS))
    out = np.where(keep, out, np.float32(_NEG_INF)).astype(np.float32)
    if em is not None:
        out = np.where(em[None, :, None], out, np.float32(_NEG_INF)).astype(
            np.float32
        )
    return out


def _subset_np(states, valid, weights, em):
    T, B, _, D = _shape(states)
    d_eff = int(weights.state_size)
    neg = np.float32(_NEG_INF)
    sel, row_idx, inv, n = _select_rows(em, B)
    if n == 0:
        return np.full((T, B, SLOTS), neg, dtype=np.float32)
    arr = np.asarray(states, dtype=np.float32)
    outs = []
    for t in range(T):
        flat = arr[t].reshape((B * SLOTS, D))
        if D != d_eff:
            flat = flat[:, :d_eff]
        x = flat[row_idx]
        v = forward_values(x, weights).reshape((n * SLOTS,))
        bucket = np.concatenate([v, np.asarray([neg], dtype=np.float32)])
        full = bucket[inv].reshape((B, SLOTS))
        outs.append(full)
    out = np.stack(outs, axis=0)
    keep = _valid_np(valid, (T, B, SLOTS))
    return np.where(keep, out, neg).astype(np.float32)


def _compact_np(states, valid, weights, em, capacity):
    T, B, _, D = _shape(states)
    d_eff = int(weights.state_size)
    neg = np.float32(_NEG_INF)
    n = B if em is None else int(em.sum())
    N = T * B * SLOTS
    if n == 0:
        return np.full((T, B, SLOTS), neg, dtype=np.float32)
    C, eff_hint = _capacity_plan(capacity, n, T)
    C_eff = min(C, N)
    _record_compact(T, n, capacity, eff_hint, C_eff)
    keep = _valid_np(valid, (T, B, SLOTS))
    if em is not None:
        keep = keep & em[None, :, None]
    keep_flat = keep.reshape((N,))
    if int(keep_flat.sum()) > C_eff:
        raise ValueError(
            f"capacity {C_eff} is smaller than the {int(keep_flat.sum())} "
            "valid rows; pass capacity >= candidate_upper(...)"
        )
    order = np.argsort((~keep_flat).astype(np.int32), kind="stable")
    idx = order[:C_eff]
    flat = np.asarray(states, dtype=np.float32).reshape((N, D))
    if D != d_eff:
        flat = flat[:, :d_eff]
    x = flat[idx]
    v = forward_values(x, weights).reshape((C_eff,))
    full_flat = np.full((N,), neg, dtype=np.float32)
    full_flat[idx] = v
    full = full_flat.reshape((T, B, SLOTS))
    return np.where(keep, full, neg).astype(np.float32)


def _compact_np_static(states, valid, weights, em, capacity,
                       piece_ids, swap_piece_ids, track_mask):
    T, B, _, D = _shape(states)
    d_eff = int(weights.state_size)
    neg = np.float32(_NEG_INF)
    n_sel = B if em is None else int(em.sum())
    N = T * B * SLOTS
    if n_sel == 0:
        return np.full((T, B, SLOTS), neg, dtype=np.float32)
    src, U = _static_compact_index(
        piece_ids, swap_piece_ids, em, track_mask, T, B
    )
    if U == 0:
        return np.full((T, B, SLOTS), neg, dtype=np.float32)
    C, eff_hint = _static_capacity_plan(capacity, U, n_sel, T)
    C_eff = min(C, N)
    if C_eff < U:
        raise ValueError(
            f"static compact bucket {C_eff} is smaller than the {U} static "
            "candidate rows"
        )
    _record_compact(T, n_sel, capacity, eff_hint, C_eff)
    _STATS["compact_static_calls"] = int(_STATS["compact_static_calls"]) + 1
    idx = np.zeros((C_eff,), dtype=np.int32)
    idx[:U] = src
    flat = np.asarray(states, dtype=np.float32).reshape((N, D))
    if D != d_eff:
        flat = flat[:, :d_eff]
    x = flat[idx]
    v = forward_values(x, weights).reshape((C_eff,))
    full_flat = np.full((N,), neg, dtype=np.float32)
    full_flat[src] = v[:U]
    full = full_flat.reshape((T, B, SLOTS))
    keep = _valid_np(valid, (T, B, SLOTS))
    return np.where(keep, full, neg).astype(np.float32)


# ---------------------------------------------------------------------------
# Public scorer
# ---------------------------------------------------------------------------


def _score_tracks_cross(states, valid, weights, em):
    """Cross78d scoring with exactly the same masks and -1e30 sentinel.

    Mirrors the probe's cross path: evaluate ``CrossActionValueNet`` over the
    ``(T,B,40,D)`` candidate tensor (base + residual), keep only slots where
    ``valid & env_mask``, and fill everything else with float32 -1e30.  No
    compact/subset re-shaping is applied (the residual is per candidate row).
    """

    mx = _mx()
    T, B, _, D = _shape(states)
    x = states
    d_eff = int(weights.state_size)
    if D != d_eff:
        if _is_mlx(x):
            x = x[..., :d_eff]
        else:
            x = np.asarray(x, dtype=np.float32)[..., :d_eff]
    vals = weights.cross_model.values_mlx(x)
    valid_mx = _valid_mx(mx, valid, (T, B, SLOTS))
    allow = valid_mx
    if em is not None:
        allow = allow & mx.array(em)[None, :, None]
    out = mx.where(allow, vals, mx.array(_NEG_INF, dtype=mx.float32))
    if not _is_mlx(states):
        out = np.asarray(out, dtype=np.float32)
    return out


def _score_tracks_board2d(states, valid, weights, em, afterstates):
    """Board2DCrossActionValueNet scoring with full Q (S12 + spatial ΔQ).

    ``afterstates`` is the packed uint8 afterstate tensor matching ``states``
    (``(T,B,40,25)``; a ``(B,80,25)`` tensor is also accepted for T=2).  Only
    the environments selected by ``env_mask`` are forwarded; the model pools
    over the T*40 valid candidates per env and runs its spatial tower only on
    valid rows.  Invalid slots and unselected envs are exactly float32 -1e30.
    """

    mx = _mx()
    if afterstates is None:
        raise ValueError(
            "board2d_cross78d scoring requires packed afterstate boards; pass "
            "afterstates=... to score_tracks"
        )
    T, B, _, D = _shape(states)
    d_eff = int(weights.state_size)
    model = weights.board2d_model
    states_mlx = _is_mlx(states)
    x = states if states_mlx else mx.array(np.asarray(states, dtype=np.float32))
    if D != d_eff:
        x = x[..., :d_eff]
    valid_np = np.asarray(valid, dtype=bool)
    if valid_np.shape != (T, B, SLOTS):
        raise ValueError(
            f"valid must have shape ({T},{B},{SLOTS}), got {valid_np.shape}"
        )

    pk = afterstates
    pk_shape = _shape(pk)
    if T == 2 and pk_shape == (B, 2 * SLOTS, 25):
        pk = pk.reshape((2, B, SLOTS, 25))
        pk_shape = _shape(pk)
    if pk_shape != (T, B, SLOTS, 25):
        raise ValueError(
            f"afterstates must have shape ({T},{B},{SLOTS},25), got {pk_shape}"
        )
    pk_mx = pk if _is_mlx(pk) else mx.array(np.asarray(pk, dtype=np.uint8))
    if pk_mx.dtype != mx.uint8:
        pk_mx = pk_mx.astype(mx.uint8)
    sentinel = mx.array(_NEG_INF, dtype=mx.float32)

    if em is None:
        # Model accepts NumPy bool valid directly (no device->host roundtrip).
        vals = model.values_mlx(x, pk_mx, valid_np)
        out = mx.where(mx.array(valid_np), vals, sentinel)
    else:
        sel = np.flatnonzero(np.asarray(em, dtype=bool).reshape(-1))
        n = int(sel.size)
        if n == 0:
            out = mx.full((T, B, SLOTS), _NEG_INF, dtype=mx.float32)
        else:
            idx = mx.array(sel.astype(np.int32))
            x_sel = mx.take(x, idx, axis=1)
            pk_sel = mx.take(pk_mx, idx, axis=1)
            valid_sel = np.ascontiguousarray(valid_np[:, sel])
            vals_sel = model.values_mlx(x_sel, pk_sel, valid_sel)
            vals_sel = mx.where(
                mx.array(valid_sel), vals_sel, sentinel
            )
            # Scatter compact per-env values back into the (T,B,40) layout;
            # unselected envs map to a per-track -1e30 sentinel row.
            sent_row = mx.full((1, SLOTS), _NEG_INF, dtype=mx.float32)
            ext_parts = []
            for t in range(T):
                ext_parts.append(vals_sel[t])
                ext_parts.append(sent_row)
            ext = mx.concatenate(ext_parts, axis=0)
            pos = np.full(B, n, dtype=np.int32)
            pos[sel] = np.arange(n, dtype=np.int32)
            inv = (
                np.arange(T, dtype=np.int32)[:, None] * (n + 1)
                + pos[None, :]
            ).reshape(-1)
            out = mx.take(
                ext, mx.array(inv.astype(np.int32)), axis=0
            ).reshape((T, B, SLOTS))
    if not states_mlx:
        return np.asarray(out, dtype=np.float32)
    return out


def score_tracks(
    states,
    valid,
    weights: ModelWeights,
    env_mask=None,
    *,
    mode: str = "compact",
    capacity: int | None = None,
    piece_ids=None,
    swap_piece_ids=None,
    track_mask=None,
    afterstates=None,
):
    """Score ``(T,B,40,D)`` candidate states -> ``(T,B,40)`` float32 values.

    ``T=1`` or ``2``; the caller builds the state tensor in ``[current, swap]``
    order.  ``weights.state_size`` selects the prefix of the last state axis.
    Invalid slots and envs excluded by ``env_mask`` are exactly float32
    ``-1e30``.  ``mode="reference"`` is the M1 exact path; ``"subset"`` is the
    B4 candidate; ``"compact"`` is the M2 B3 candidate.

    Optional ``piece_ids`` (and ``swap_piece_ids`` for T=2, or a ``(T,B)``
    matrix) select the M2 static-slot host-index compact path: host-side
    per-piece legal slots replace the device argsort/valid scan.  They are
    host data (NumPy/list), ignored by ``reference``/``subset``; when omitted
    ``compact`` keeps using the validated argsort path.  ``track_mask``
    (host bool ``(T,B)``) optionally marks which tracks contribute static
    slots (default: all tracks for the selected envs); it is only meaningful
    with ``piece_ids``.

    For ``board2d_cross78d`` snapshots, ``afterstates`` must be the packed
    uint8 afterstate boards aligned with ``states`` (``(T,B,40,25)``; or
    ``(B,80,25)`` for T=2).  The model runs S12 base over all candidates and
    the spatial tower only on valid candidates; ``mode``/``capacity``/
    ``piece_ids`` are ignored for this path.
    """

    T, B, D, em, capacity = _validate_score_inputs(
        states, valid, weights, env_mask, mode, capacity
    )
    n_sel = B if em is None else int(em.sum())
    _record_score(mode, T, B, n_sel)
    if getattr(weights, "board2d_model", None) is not None:
        return _score_tracks_board2d(states, valid, weights, em, afterstates)
    if getattr(weights, "cross_model", None) is not None:
        return _score_tracks_cross(states, valid, weights, em)
    if mode == "compact" and track_mask is not None and piece_ids is None:
        raise ValueError("track_mask requires piece_ids for compact mode")
    is_mlx = _is_mlx(states)
    if is_mlx:
        if not all(_is_mlx(w) for w in weights.arrays):
            raise TypeError(
                "MLX states require MLX weight arrays; use load_weights(model)"
            )
        mx = _mx()
        if mode == "reference" or (mode == "subset" and em is None):
            return _reference_mlx(mx, states, valid, weights, em)
        if mode == "subset":
            return _subset_mlx(mx, states, valid, weights, em)
        if piece_ids is not None:
            return _compact_mlx_static(
                mx, states, valid, weights, em, capacity,
                piece_ids, swap_piece_ids, track_mask,
            )
        return _compact_mlx(mx, states, valid, weights, em, capacity)

    if any(_is_mlx(w) for w in weights.arrays):
        raise TypeError(
            "NumPy states require NumPy weight arrays; got MLX weights"
        )
    if mode == "reference" or (mode == "subset" and em is None):
        return _reference_np(states, valid, weights, em)
    if mode == "subset":
        return _subset_np(states, valid, weights, em)
    if piece_ids is not None:
        return _compact_np_static(
            states, valid, weights, em, capacity,
            piece_ids, swap_piece_ids, track_mask,
        )
    return _compact_np(states, valid, weights, em, capacity)
