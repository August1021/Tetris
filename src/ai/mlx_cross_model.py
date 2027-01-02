"""Cross-action residual value network on top of the S10 78D value model.

S11 Step 3a; S12 Step 2.1 makes the branch widths configurable while preserving
the S11 checkpoint format and behaviour; S13 adds an optional zero-initialised
win-probability head (``meta_arch='cross78d_wp'``).  ``CrossActionValueNet``
adds a zero-initialised residual interaction branch to an unchanged S10 base:

    V(x) = V_base(x) + r(x)

``V_base`` is the S10 MLP (78 -> 1024 -> 1024 -> 1024 -> 1, ReLU, Keras-layout
weights from ``checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz``).  ``r`` sees
the action-varying features and the action-constant context separately and
multiplies their hidden representations, so after training the score of an
action can depend on the next-piece / hold / battle context.  The final linear
layer of ``r`` is initialised to exactly zero, hence at initialisation
``r(x) == 0`` and the full model reproduces S10's per-action values exactly.

78D feature layout (see README section 5.2)
-------------------------------------------
    [board 0:20] [ctx 20:44] [hold 44:52] [feat 52:62] [battle 62:74] [cf4 74:78]

    VAR_IDX    = [0:20] + [52:62] + [74:78]   (34 dims, action-varying)
    SHARED_IDX = [20:52] + [62:74]            (44 dims, action-constant:
                                               ctx24 + hold8 + battle12)

``x_var = x[..., VAR_IDX]`` and ``x_ctx = x[..., SHARED_IDX]`` are disjoint and
cover all 78 dims.

Residual branch (configurable widths V, H)
------------------------------------------
    h_var = relu(x_var @ Wv + bv)              # 34 -> V
    h_ctx = relu(x_ctx @ Wc + bc)              # 44 -> V
    z     = relu([h_var, h_ctx, h_var * h_ctx] @ Wm + bm)   # 3V -> H
    r     = z @ Wo + bo                        # H -> 1

``V = var_dim = ctx_dim`` (both equal: the interaction is elementwise) and
``H = hidden_dim``.  The default is ``V=32, H=64``; the S11 candidates use that
default and load unchanged.  Wider branches are selected at construction, e.g.
``CrossActionValueNet.from_s10(S10, seed=0, var_dim=128, ctx_dim=128,
hidden_dim=256)``.  The branch parameter count is
``80*V + 3*V*H + 2*H + 1`` (base S10 = 2,181,121 in every case):

    V=32,  H=64   ->   8,833 branch params (S11 default; total 2,189,954)
    V=128, H=256  -> 109,057 branch params (total 2,290,178)
    V=128, H=320  -> 133,761 branch params (total 2,314,882; inside 120k-150k)

``Wo = 0`` and ``bo = 0`` exactly at initialisation for every width.  Every
branch weight is MLX float32 and trainable; gradients flow through all branch
parameters once ``Wo`` is non-zero.

Zero-init gradient note (important, honest interpretation)
----------------------------------------------------------
With ``Wo = 0`` the branch output is identically zero, so at the exact initial
parameters the first-order gradient of ``r`` with respect to every upstream
branch parameter **and** with respect to the input ``x`` is zero.  One backward
still gives a non-zero gradient for ``Wo`` and ``bo`` (the hidden features
``z`` are non-zero), so one optimiser step makes ``Wo`` non-zero; from the next
backward onward upstream branch gradients -- including the branch gradient with
respect to ``x_ctx`` -- are non-zero and finite.  The base path's gradients are
non-zero already at step zero.  This is a mathematical property of any smooth
branch whose output is exactly zero, not an artefact of this implementation;
``tests/test_cross_model_equiv.py`` pins both facts explicitly.

Win-probability head (S13, ``meta_arch='cross78d_wp'``)
------------------------------------------------------
Optional head, off by default (``use_winprob_head=False``), attached to the
branch hidden ``h`` (the H-dim ReLU output of ``mix``):

    logit_wp(x) = W_wp @ h + b_wp              # nn.Linear(H, 1), shape (...)
    Q_total(x)  = V_base(x) + r(x) + wp_scale * logit_wp(x)

``W_wp = 0``, ``b_wp = 0`` and ``wp_scale = [0.0]`` at initialisation, so a
newly attached head leaves Q bit-identical to the plain model.  ``logit_wp``
is a raw per-action logit (no sigmoid); ``wp_scale`` is a raw MLX parameter of
shape ``(1,)``, saved as ``cross_wp_scale``.  The head lives inside
``net.branch`` (``net.branch.wp_head`` and ``net.branch.wp_scale``), so
training ``net.branch`` with ``nn.value_and_grad(net.branch, ...)`` covers the
value branch and the head, while ``nn.value_and_grad(net, ...)`` covers base +
branch + head.  The head adds ``H + 2`` parameters (H weight, 1 bias, 1 scale):
the S12 128/128/256 branch becomes 109,315 params and 2,290,436 total.

Zero-init head gradient note: at exact init logits are 0 and ``wp_scale`` is
0.  A value/policy loss on ``Q_total`` alone therefore gives zero gradient to
``W_wp``/``b_wp`` (blocked by ``wp_scale=0``) and zero gradient to
``wp_scale`` (blocked by ``logit=0``).  A BCE loss on logits gives non-zero
gradients to ``W_wp``/``b_wp`` immediately, but still zero to ``wp_scale``.
After one update makes logits or ``wp_scale`` non-zero, all head parameters
receive non-zero gradients.  This mirrors the branch zero-init note above.

API: ``net.arch`` is ``'cross78d_wp'`` for a head model and ``'cross78d'`` for
a plain one (module constant ``ARCH='cross78d'`` is kept for old tests;
``ARCH_WP='cross78d_wp'`` is new).  ``net.use_winprob_head`` /
``net.uses_winprob_head`` / ``net.has_winprob_head`` report the flag.
``net.wp_logits_mlx(states)`` returns raw logits of shape ``(...)``; it raises
``RuntimeError`` on a plain model.  ``net.forward_all_mlx(states)`` returns
``(Q_total, wp_logits)`` from one branch-hidden pass (``wp_logits`` is
``None`` for plain models).  ``net.wp_head`` and ``net.wp_scale`` expose the
head and scale (``None`` on plain models); ``net.set_winprob_head(weight=...,
bias=..., scale=...)`` updates them in place with shape checks.  For a wp
model ``net.residual_mlx(states)`` includes ``wp_scale * logit_wp`` (so
``values = base + residual`` still holds); ``net.base_values_mlx`` is the base
only.  A saved wp checkpoint auto-loads with ``from_npz(wp_ckpt)``;
``from_npz(S12, use_winprob_head=True)`` attaches a zero-init head to the
loaded S12 base+branch; ``from_npz(wp_ckpt, use_winprob_head=False)`` is
rejected rather than silently dropping a trained head.  ``use_winprob_head``
defaults to ``False`` in the constructor and ``from_s10``, and to ``None``
(auto-detect) in ``from_npz``.

Inference API
-------------
``states`` has shape ``(..., 78)`` (numpy or MLX, cast to float32) and the
returned values have shape ``(...)`` in MLX float32:

    net = CrossActionValueNet.from_s10()           # default path = current S10
    q40 = net(x40)        # x40: (B, 40, 78) -> (B, 40)
    q80 = net(x80)        # x80: (B, 80, 78) -> (B, 80)
    qflat = net(xflat)    # xflat: (N, 78)  -> (N,)

Rows 0:40 can be the no-hold candidates and 40:80 the hold candidates (or any
order); the network scores each candidate row independently.  There is no
softmax or legal-action masking inside: apply a mask over actions before
argmax, and use whatever loss (MSE, Huber, KL over 80 logits, ...) the trainer
needs.  ``base_values_mlx(states)`` returns S10 alone, ``residual_mlx(states)``
returns the branch alone, and ``ctx_zeroed(states)`` returns a copy with the 44
action-constant dims zeroed (a context ablation helper).  ``VAR_IDX`` and
``SHARED_IDX`` are module-level tuples.  For a win-prob model,
``wp_logits_mlx(states)`` returns the raw head logits and ``forward_all_mlx``
returns both Q_total and logits from one hidden computation; ``values_mlx``
and ``__call__`` already return Q_total, so existing inference callers include
the head automatically.

Training API
------------
The class is a normal ``mlx.nn.Module`` (``nn.Module``):
``net.parameters()`` has two top-level keys, ``base_layers`` and ``branch``.
Any differentiable MLX loss works.  Example full-model step with the S10 base
frozen (the usual distillation setup):

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    net = CrossActionValueNet.from_s10(seed=0)
    opt = optim.Adam(learning_rate=1e-3)

    def loss_fn(model, states, targets):
        return mx.mean((model(states) - targets) ** 2)

    for states, targets in loader:      # (B, 80, 78) or (B*80, 78), same shape
        loss, grads = nn.value_and_grad(net, loss_fn)(net, states, targets)
        # Drop the base subtree to freeze S10; omit this line to fine-tune both.
        grads = {"branch": grads["branch"]}
        opt.update(net, grads)
        mx.eval(net.parameters(), opt.state)

Dropping ``"base_layers"`` from the gradient tree is supported by
``optimizer.update``; the base weights stay bit-identical (pinned by test).
To avoid backpropagating through S10 at all, precompute the fixed base values
once and train only ``net.branch``:

    base = net.base_values_mlx(states)            # constant, no grad needed
    target_residual = teacher_values - base       # (B, 80) or (B*80,)

    def residual_loss(branch, states, target_residual):
        return mx.mean((branch(states) - target_residual) ** 2)

    loss, grads = nn.value_and_grad(net.branch, residual_loss)(
        net.branch, states, target_residual)
    opt.update(net.branch, grads)
    mx.eval(net.branch.parameters(), opt.state)

For a win-prob model, ``net.branch.forward_all(x)`` returns ``(q_residual,
logits)`` and ``net.forward_all_mlx(x)`` returns ``(Q_total, logits)`` from a
single branch-hidden pass.  Stage A (base frozen) can compute the policy/value
loss from ``bval + q_residual`` and a stable BCE-with-logits on the chosen
action's logit:

    def wp_loss(branch, x, bval, chosen_idx, outcome, ...):
        q_res, logits = branch.forward_all(x)
        q = bval + q_res
        chosen = mx.take_along_axis(
            logits.reshape(logits.shape[0], -1), chosen_idx[:, None], axis=-1
        )[:, 0]
        bce = mx.mean(mx.logaddexp(0.0, chosen) - outcome * chosen)
        return policy_value_loss(q, ...) + 0.5 * bce

    loss, grads = nn.value_and_grad(net.branch, wp_loss)(net.branch, ...)
    opt.update(net.branch, grads)      # includes wp_head and wp_scale

Stage B trains the full model with ``nn.value_and_grad(net, ...)``; its
gradient tree is ``base_layers`` plus ``branch`` (with optional ``wp_head``
and ``wp_scale``).  See ``tests/test_cross_model_winprob.py`` for runnable
examples.

Saving and loading
------------------
    net.save_npz("/tmp/cross_step3.npz", metadata={"step": 1, "train_loss": 0.2})
    restored = CrossActionValueNet.from_npz("/tmp/cross_step3.npz")

``save_npz`` refuses to overwrite an existing file (``FileExistsError``) and
writes atomically via a temporary file + hard link.  The archive contains:

* ``weight_0`` ... ``weight_7`` -- the S10 base, unchanged, in Keras
  ``[in, out]`` kernel layout, so the base part is still readable by
  ``src.ai.mlx_model.MLXValueModel``;
* ``cross_var_proj_weight`` (V, 34), ``cross_var_proj_bias`` (V,),
  ``cross_ctx_proj_weight`` (V, 44), ``cross_ctx_proj_bias`` (V,),
  ``cross_mix_weight`` (H, 3V), ``cross_mix_bias`` (H,),
  ``cross_out_weight`` (1, H), ``cross_out_bias`` (1,) -- branch weights in
  MLX ``[out, in]`` layout (V = 32, H = 64 by default; any saved width uses the
  same key names and layout);
* for win-prob models only: ``cross_wp_weight`` (1, H) (W_wp in MLX
  ``[out, in]`` layout), ``cross_wp_bias`` (1,) (b_wp) and ``cross_wp_scale``
  (1,) (``wp_scale``, scalar wrapped as a length-1 array);
* ``meta_*`` scalars, including ``meta_arch`` (``'cross78d'`` for plain saves,
  ``'cross78d_wp'`` for head saves), ``meta_use_winprob_head`` (``False`` /
  ``True``), ``meta_state_size``, ``meta_hidden_sizes``, ``meta_var_idx``,
  ``meta_shared_idx`` and branch widths (``meta_branch_var_dim``,
  ``meta_branch_ctx_dim``, ``meta_branch_hidden_dim``), plus caller metadata
  and base provenance (``meta_base_checkpoint``, ``meta_feature_version``,
  ...).

Base evaluation / training-run metadata from S10 is intentionally not
inherited (in the spirit of ``MLXValueModel``): a cross checkpoint only claims
measurements the caller passed explicitly.  ``from_npz`` accepts cross
checkpoints and plain S10/base archives; it validates the base shapes and the
branch dimensions, restores the branch width from the saved weights, and
rejects a mismatched ``meta_arch``, index layout, recorded branch-width
metadata, or malformed/mismatched win-prob arrays.  ``from_npz`` accepts both
``meta_arch='cross78d'`` and ``meta_arch='cross78d_wp'``; a wp archive requires
all three ``cross_wp_*`` arrays and their arch/flag metadata must agree.
Checkpoints written before width annotations existed still load by shape
inference.  S11 ``32/32/64`` and S12 ``128/128/256`` checkpoints load and run
unchanged; S11/S10/S9 checkpoints have no head.

Limits
------
* The base architecture is fixed to S10's 78 -> 1024 -> 1024 -> 1024 -> 1 MLP.
* Branch widths are configurable at construction (``var_dim=ctx_dim``,
  ``hidden_dim``) and restored from a checkpoint; the default is 32/32/64.
  ``var_dim`` must equal ``ctx_dim`` because the interaction is elementwise.
* Inference runs the full S10 MLP plus the small branch.  The default branch
  has 8,833 parameters versus the base's 2,181,121 (total 2,189,954); see the
  width table above for larger branches.
* The win-prob head is off by default and adds ``H + 2`` parameters when
  enabled; existing plain checkpoints never acquire one implicitly.
* ``ctx_zeroed`` returns an MLX float32 tensor; use ``net.base_values_mlx``
  for the S10 reference and ``net.residual_mlx`` for the branch; for wp models
  ``residual_mlx`` includes the ``wp_scale * logit_wp`` term.
"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path

import numpy as np

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mlx_utils

try:  # Reuse the repository's metadata-inheritance policy when importable.
    from .mlx_model import MLXValueModel

    _NON_INHERITED_META = (
        MLXValueModel.MEASUREMENT_KEYS | MLXValueModel.RUN_PARAM_KEYS
    )
except Exception:  # pragma: no cover - module imported outside the package
    _NON_INHERITED_META = frozenset()

STATE_SIZE = 78
ARCH = "cross78d"
ARCH_WP = "cross78d_wp"

# Action-varying dims and action-constant dims, disjoint and exhaustive.
VAR_IDX = (
    tuple(range(0, 20))
    + tuple(range(52, 62))
    + tuple(range(74, 78))
)
SHARED_IDX = tuple(range(20, 52)) + tuple(range(62, 74))
_VAR_SLICES = ((0, 20), (52, 62), (74, 78))
_CTX_SLICES = ((20, 52), (62, 74))

assert len(VAR_IDX) == 34 and len(SHARED_IDX) == 44
assert sorted(VAR_IDX + SHARED_IDX) == list(range(STATE_SIZE))

DEFAULT_S10_PATH = (
    Path(__file__).resolve().parents[2]
    / "checkpoints"
    / "ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz"
)
BASE_SHAPES = (
    (78, 1024),
    (1024,),
    (1024, 1024),
    (1024,),
    (1024, 1024),
    (1024,),
    (1024, 1),
    (1,),
)
BASE_HIDDEN_SIZES = "1024-1024-1024"

# 1 on action-varying dims, 0 on action-constant dims (for ctx_zeroed).
_CTX_ZERO_MASK = mx.array(
    np.array(
        [0.0 if i in SHARED_IDX else 1.0 for i in range(STATE_SIZE)],
        dtype=np.float32,
    )
)


def _as_mlx_float32(states):
    """Convert numpy / MLX input to an MLX float32 array (no host sync)."""
    if isinstance(states, mx.array):
        return states.astype(mx.float32)
    return mx.array(np.asarray(states, dtype=np.float32))


def _check_state_shape(x):
    if x.ndim < 1 or int(x.shape[-1]) != STATE_SIZE:
        raise ValueError(
            f"states must have last dimension {STATE_SIZE}, got shape "
            f"{tuple(x.shape)}"
        )


def _read_meta(archive):
    """Read ``meta_*`` entries from an npz archive into a plain dict."""
    meta = {}
    for key in archive.files:
        if not key.startswith("meta_"):
            continue
        value = archive[key]
        try:
            if value.ndim == 0:
                meta[key[len("meta_"):]] = value.item()
            else:
                meta[key[len("meta_"):]] = value.tolist()
        except Exception:  # pragma: no cover - defensive for odd objects
            meta[key[len("meta_"):]] = value
    return meta


def _load_base_from_archive(archive, path):
    """Load and validate the eight S10 Keras-layout arrays from an archive."""
    expected = [f"weight_{i}" for i in range(len(BASE_SHAPES))]
    found = sorted(
        (
            key
            for key in archive.files
            if key.startswith("weight_") and key[len("weight_"):].isdigit()
        ),
        key=lambda key: int(key.rsplit("_", 1)[-1]),
    )
    if found != expected:
        raise ValueError(
            f"{path}: expected base arrays {expected[0]}..{expected[-1]}, "
            f"found {found}"
        )
    weights = []
    for key, shape in zip(expected, BASE_SHAPES):
        arr = np.asarray(archive[key], dtype=np.float32)
        if arr.shape != shape:
            raise ValueError(
                f"{path}: {key} has shape {arr.shape}, expected {shape}"
            )
        weights.append(arr)
    return weights


def _validate_base_weights(base_weights):
    """Validate a direct constructor argument (sequence of 8 arrays)."""
    if len(base_weights) != len(BASE_SHAPES):
        raise ValueError(
            f"base_weights must contain {len(BASE_SHAPES)} arrays "
            f"(4 kernels + 4 biases), got {len(base_weights)}"
        )
    weights = []
    for i, (weight, shape) in enumerate(zip(base_weights, BASE_SHAPES)):
        arr = np.asarray(weight, dtype=np.float32)
        if arr.shape != shape:
            raise ValueError(
                f"base_weights[{i}] has shape {arr.shape}, expected {shape}"
            )
        weights.append(np.array(arr, dtype=np.float32, copy=True))
    return weights


def _base_provenance(source_meta, path):
    """Carry the base's provenance (not its evaluation/run measurements)."""
    meta = {
        "state_size": STATE_SIZE,
        "hidden_sizes": BASE_HIDDEN_SIZES,
        "base_checkpoint": str(path),
    }
    if "feature_version" in source_meta:
        meta["feature_version"] = source_meta["feature_version"]
    if "base_weights" in source_meta:
        meta["base_source_weights"] = source_meta["base_weights"]
    if "initial_weights" in source_meta:
        meta["base_initial_weights"] = source_meta["initial_weights"]
    if "code_version" in source_meta:
        meta["base_code_version"] = source_meta["code_version"]
    if "saved_at" in source_meta:
        meta["base_saved_at"] = source_meta["saved_at"]
    return meta


def _validate_recorded_branch_dims(source_meta, path, var_dim, hidden_dim):
    """Reject checkpoints whose recorded branch widths disagree with weights.

    Widths are always inferred from the saved ``cross_*`` array shapes; the
    optional ``meta_branch_*_dim`` annotations must agree with them.  Absent
    annotations (older archives) are accepted and inferred.
    """
    expected = (
        ("branch_var_dim", var_dim),
        ("branch_ctx_dim", var_dim),
        ("branch_hidden_dim", hidden_dim),
    )
    for key, want in expected:
        if key not in source_meta:
            continue
        try:
            recorded = int(source_meta[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{path}: malformed meta_{key}={source_meta[key]!r}"
            ) from exc
        if recorded != int(want):
            raise ValueError(
                f"{path}: meta_{key}={recorded} disagrees with the branch "
                f"weight shapes (expected {want})"
            )


def _coerce_bool_meta(value, path, key):
    """Parse a boolean metadata value strictly (bool, 0/1, 'true'/'false')."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(int(value))
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1"):
            return True
        if text in ("false", "0"):
            return False
    raise ValueError(f"{path}: malformed meta_{key}={value!r}")


class _BaseMLP(nn.Module):
    """S10 base MLP: 78 -> 1024 -> 1024 -> 1024 -> 1 with ReLU."""

    def __init__(self, weights):
        super().__init__()
        layers = []
        for i in range(len(weights) // 2):
            kernel = mx.array(np.asarray(weights[2 * i], dtype=np.float32))
            bias = mx.array(np.asarray(weights[2 * i + 1], dtype=np.float32))
            layer = nn.Linear(int(kernel.shape[0]), int(kernel.shape[1]))
            # Keras kernel is [in, out]; MLX Linear weight is [out, in].
            layer.update({"weight": mx.transpose(kernel), "bias": bias})
            layers.append(layer)
        self.layers = layers

    def __call__(self, x):
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i != len(self.layers) - 1:
                h = nn.relu(h)
        return h


class _InteractionBranch(nn.Module):
    """Zero-output-initialised cross-action residual branch.

    ``h_var`` encodes the 34 action-varying dims, ``h_ctx`` the 44 shared dims;
    the concatenation includes their elementwise product so the scalar output
    can represent context-dependent action adjustments.

    With ``use_winprob_head=True`` the branch also owns a zero-initialised
    win-probability head on its H-dim hidden activations:
    ``logit_wp = wp_head(h)`` and ``total_residual = value_residual +
    wp_scale * logit_wp``.
    """

    def __init__(self, var_dim=32, ctx_dim=32, hidden_dim=64, seed=0,
                 use_winprob_head=False):
        super().__init__()
        if int(var_dim) != int(ctx_dim):
            raise ValueError(
                "var_dim and ctx_dim must be equal for the elementwise "
                f"interaction, got {var_dim} and {ctx_dim}"
            )
        var_dim = int(var_dim)
        ctx_dim = int(ctx_dim)
        hidden_dim = int(hidden_dim)
        if var_dim < 1 or hidden_dim < 1:
            raise ValueError("branch dimensions must be positive")
        self.use_winprob_head = bool(use_winprob_head)
        self.var_proj = nn.Linear(len(VAR_IDX), var_dim)
        self.ctx_proj = nn.Linear(len(SHARED_IDX), ctx_dim)
        self.mix = nn.Linear(2 * var_dim + ctx_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

        rng = np.random.default_rng(int(seed))

        def he_normal(fan_in, fan_out):
            # He normal keeps ReLU hidden activations well scaled; the final
            # layer is then zeroed so the initial output is exactly zero.
            weight = rng.normal(
                0.0, np.sqrt(2.0 / float(fan_in)),
                size=(fan_out, fan_in),
            ).astype(np.float32)
            bias = np.zeros((fan_out,), dtype=np.float32)
            return mx.array(weight), mx.array(bias)

        w, b = he_normal(len(VAR_IDX), var_dim)
        self.var_proj.update({"weight": w, "bias": b})
        w, b = he_normal(len(SHARED_IDX), ctx_dim)
        self.ctx_proj.update({"weight": w, "bias": b})
        w, b = he_normal(2 * var_dim + ctx_dim, hidden_dim)
        self.mix.update({"weight": w, "bias": b})
        # Exact zero output head: W_out = 0, b_out = 0.
        self.out.update({
            "weight": mx.zeros((1, hidden_dim), dtype=mx.float32),
            "bias": mx.zeros((1,), dtype=mx.float32),
        })
        if self.use_winprob_head:
            self.wp_head = nn.Linear(hidden_dim, 1)
            self.wp_head.update({
                "weight": mx.zeros((1, hidden_dim), dtype=mx.float32),
                "bias": mx.zeros((1,), dtype=mx.float32),
            })
            # Raw MLX parameter (shape (1,)) included in branch.parameters().
            self.wp_scale = mx.array([0.0], dtype=mx.float32)

    def hidden_mlx(self, x):
        """Branch hidden ``h`` (H dims) before the value and wp output heads."""
        # Accept numpy inputs too so ``nn.value_and_grad(net.branch, ...)``
        # works directly when a trainer feeds host arrays.
        x = _as_mlx_float32(x)
        _check_state_shape(x)
        x_var = mx.concatenate(
            [x[..., start:stop] for start, stop in _VAR_SLICES], axis=-1
        )
        x_ctx = mx.concatenate(
            [x[..., start:stop] for start, stop in _CTX_SLICES], axis=-1
        )
        h_var = nn.relu(self.var_proj(x_var))
        h_ctx = nn.relu(self.ctx_proj(x_ctx))
        features = mx.concatenate(
            [h_var, h_ctx, h_var * h_ctx], axis=-1
        )
        return nn.relu(self.mix(features))

    def value_residual_mlx(self, x):
        """Value branch alone (without the win-prob term), shape ``(...)``."""
        return self.out(self.hidden_mlx(x))[..., 0].astype(mx.float32)

    def wp_logits_mlx(self, x):
        """Raw win-prob logits, shape ``(...)``; requires a wp head."""
        if not self.use_winprob_head:
            raise RuntimeError(
                "model has no win-probability head; construct with "
                "use_winprob_head=True"
            )
        return self.wp_head(self.hidden_mlx(x))[..., 0].astype(mx.float32)

    def forward_all(self, x):
        """Return ``(total_residual, wp_logits)`` from one hidden pass.

        ``total_residual = value_residual + wp_scale * wp_logits`` for a wp
        model; ``wp_logits`` is ``None`` for a plain model.
        """
        hidden = self.hidden_mlx(x)
        value_residual = self.out(hidden)[..., 0]
        if not self.use_winprob_head:
            return value_residual.astype(mx.float32), None
        logits = self.wp_head(hidden)[..., 0]
        # wp_scale is stored as shape (1,); reshape to a scalar so a (78,)
        # input still returns a scalar rather than shape (1,).
        scale = self.wp_scale.reshape(())
        total = value_residual + scale * logits
        return total.astype(mx.float32), logits.astype(mx.float32)

    def __call__(self, x):
        total, _ = self.forward_all(x)
        return total

    def set_winprob_head(self, weight=None, bias=None, scale=None):
        """Update wp head parameters in place with shape validation.

        ``weight``: (1, H); ``bias``: (1,); ``scale``: scalar or shape (1,).
        Any argument left as ``None`` keeps its current value.
        """
        if not self.use_winprob_head:
            raise ValueError(
                "model has no win-probability head; construct with "
                "use_winprob_head=True"
            )
        hidden_dim = int(self.mix.weight.shape[0])
        if weight is not None:
            arr = np.asarray(weight, dtype=np.float32)
            if arr.shape != (1, hidden_dim):
                raise ValueError(
                    f"wp weight must have shape (1, {hidden_dim}), got "
                    f"{arr.shape}"
                )
            self.wp_head.update({"weight": mx.array(arr)})
        if bias is not None:
            arr = np.asarray(bias, dtype=np.float32)
            if arr.shape != (1,):
                raise ValueError(
                    f"wp bias must have shape (1,), got {arr.shape}"
                )
            self.wp_head.update({"bias": mx.array(arr)})
        if scale is not None:
            arr = np.asarray(scale, dtype=np.float32)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            if arr.shape != (1,):
                raise ValueError(
                    f"wp scale must be a scalar or shape (1,), got {arr.shape}"
                )
            self.update({"wp_scale": mx.array(arr)})


class CrossActionValueNet(nn.Module):
    """S10 base value plus a zero-init cross-action residual branch.

    See the module docstring for the architecture, training examples and
    checkpoint format.
    """

    STATE_SIZE = STATE_SIZE
    ARCH = ARCH
    ARCH_WP = ARCH_WP
    VAR_IDX = VAR_IDX
    SHARED_IDX = SHARED_IDX
    DEFAULT_S10_PATH = DEFAULT_S10_PATH

    def __init__(self, base_weights, seed=0, var_dim=32, ctx_dim=32,
                 hidden_dim=64, use_winprob_head=False):
        """Build from eight Keras-layout base arrays.

        Most callers should use :meth:`from_s10` or :meth:`from_npz` instead.
        ``base_weights`` are validated to the S10 78 -> 1024 x 3 -> 1 shapes;
        the branch is randomly initialised from ``seed`` with W_out = b_out = 0.
        ``var_dim`` and ``ctx_dim`` must be equal (elementwise interaction);
        ``hidden_dim`` is the width of the mixed hidden layer.  Defaults are
        the S11 widths 32/32/64.  ``use_winprob_head=True`` attaches the
        optional zero-initialised win-probability head (S13).
        """
        super().__init__()
        weights = _validate_base_weights(base_weights)
        self.use_winprob_head = bool(use_winprob_head)
        self.arch = ARCH_WP if self.use_winprob_head else ARCH
        self.base_layers = _BaseMLP(weights)
        self.branch = _InteractionBranch(
            var_dim=var_dim, ctx_dim=ctx_dim, hidden_dim=hidden_dim, seed=seed,
            use_winprob_head=self.use_winprob_head,
        )
        self.metadata = {}

    @property
    def uses_winprob_head(self):
        """Whether the optional win-probability head is attached."""
        return self.use_winprob_head

    @property
    def has_winprob_head(self):
        """Alias for :attr:`uses_winprob_head`."""
        return self.use_winprob_head

    @property
    def wp_head(self):
        """The ``nn.Linear(H, 1)`` win-prob head, or ``None`` if absent."""
        return self.branch.wp_head if self.use_winprob_head else None

    @property
    def wp_scale(self):
        """The ``(1,)`` win-prob scale parameter, or ``None`` if absent."""
        return self.branch.wp_scale if self.use_winprob_head else None

    def set_winprob_head(self, weight=None, bias=None, scale=None):
        """Set win-prob head parameters (shape-validated, in place).

        For a model built/loaded without a head this raises ``ValueError``.
        Shapes: ``weight`` (1, H), ``bias`` (1,), ``scale`` scalar or (1,).
        """
        if not self.use_winprob_head:
            raise ValueError(
                "model has no win-probability head; construct with "
                "use_winprob_head=True"
            )
        self.branch.set_winprob_head(weight=weight, bias=bias, scale=scale)

    # ------------------------------------------------------------------
    # Construction / loading
    # ------------------------------------------------------------------
    @classmethod
    def from_s10(cls, path=DEFAULT_S10_PATH, seed=0, var_dim=32, ctx_dim=32,
                 hidden_dim=64, use_winprob_head=False):
        """Load the S10 base from ``path`` and add a zero-output branch.

        The base weights are taken unchanged; only provenance (feature version,
        base checkpoint path, ...) is copied into ``metadata``.  Base
        evaluation metrics and training-run parameters are not inherited.
        Branch widths default to the S11 configuration 32/32/64 and can be
        widened, e.g. ``var_dim=128, ctx_dim=128, hidden_dim=256``.
        ``use_winprob_head=True`` attaches the zero-initialised S13 head.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"S10 checkpoint not found: {path}")
        with np.load(path, allow_pickle=False) as archive:
            weights = _load_base_from_archive(archive, path)
            source_meta = _read_meta(archive)
            recorded_size = source_meta.get("state_size")
            if recorded_size is not None and int(recorded_size) != STATE_SIZE:
                raise ValueError(
                    f"{path}: metadata state_size={recorded_size}, expected "
                    f"{STATE_SIZE}"
                )
        model = cls(
            weights, seed=seed, var_dim=var_dim, ctx_dim=ctx_dim,
            hidden_dim=hidden_dim, use_winprob_head=use_winprob_head,
        )
        model.metadata = _base_provenance(source_meta, path)
        if model.use_winprob_head:
            model.metadata["arch"] = ARCH_WP
            model.metadata["use_winprob_head"] = True
        return model

    @classmethod
    def from_npz(cls, path, seed=0, use_winprob_head=None):
        """Load a cross checkpoint, a wp checkpoint, or a plain base archive.

        ``use_winprob_head`` controls the S13 head:

        * ``None`` (default) auto-detects: a ``cross78d_wp`` archive loads its
          head, a plain ``cross78d``/S10 archive loads without one.
        * ``True`` loads a wp archive fully, or attaches a zero-initialised
          head to a plain archive (e.g. ``from_npz(S12,
          use_winprob_head=True)``).  The resulting model's ``arch`` is
          ``'cross78d_wp'`` and its initial Q equals the plain model's Q.
        * ``False`` loads only plain archives; asking for ``False`` on a wp
          archive raises ``ValueError`` instead of silently dropping a trained
          head.

        Cross checkpoints restore base weights, branch weights, optional
        win-prob head weights and all ``meta_*`` entries exactly.  A plain base
        archive (no ``cross_*`` arrays) initialises a new branch
        deterministically from ``seed`` and attaches base provenance, like
        :meth:`from_s10`.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        if use_winprob_head is not None and not isinstance(
            use_winprob_head, (bool, np.bool_)
        ):
            raise TypeError(
                "use_winprob_head must be True, False or None, got "
                f"{use_winprob_head!r}"
            )
        with np.load(path, allow_pickle=False) as archive:
            weights = _load_base_from_archive(archive, path)
            source_meta = _read_meta(archive)
            cross = {
                key[len("cross_"):]: np.asarray(archive[key], dtype=np.float32)
                for key in archive.files
                if key.startswith("cross_")
            }
        arch = source_meta.get("arch")
        if arch is not None and str(arch) not in (ARCH, ARCH_WP):
            raise ValueError(
                f"{path}: unsupported meta_arch={arch!r}; expected "
                f"{ARCH!r} or {ARCH_WP!r}"
            )
        arch = str(arch) if arch is not None else None
        recorded_size = source_meta.get("state_size")
        if recorded_size is not None and int(recorded_size) != STATE_SIZE:
            raise ValueError(
                f"{path}: meta_state_size={recorded_size}, expected "
                f"{STATE_SIZE}"
            )
        meta_flag = None
        if "use_winprob_head" in source_meta:
            meta_flag = _coerce_bool_meta(
                source_meta["use_winprob_head"], path, "use_winprob_head"
            )

        wp_keys = ("wp_weight", "wp_bias", "wp_scale")
        wp_present = [key for key in wp_keys if key in cross]
        unknown_wp = sorted(
            key for key in cross
            if key.startswith("wp_") and key not in wp_keys
        )
        if unknown_wp:
            raise ValueError(
                f"{path}: unexpected win-prob arrays {unknown_wp}"
            )
        wp_complete = len(wp_present) == len(wp_keys)
        wp_partial = 0 < len(wp_present) < len(wp_keys)

        if not cross:
            if arch is not None:
                raise ValueError(
                    f"{path}: meta_arch={arch!r} but no cross_* branch arrays"
                )
            if wp_present or meta_flag is True:
                raise ValueError(
                    f"{path}: win-prob arrays/meta present but no cross_* "
                    "branch arrays"
                )
            want_head = (
                bool(use_winprob_head) if use_winprob_head is not None else False
            )
            model = cls(weights, seed=seed, use_winprob_head=want_head)
            model.metadata = _base_provenance(source_meta, path)
            if want_head:
                model.metadata["arch"] = ARCH_WP
                model.metadata["use_winprob_head"] = True
            return model

        required = (
            "var_proj_weight", "var_proj_bias",
            "ctx_proj_weight", "ctx_proj_bias",
            "mix_weight", "mix_bias",
            "out_weight", "out_bias",
        )
        missing = [key for key in required if key not in cross]
        if missing:
            raise ValueError(
                f"{path}: incomplete cross branch arrays, missing {missing}"
            )
        var_w = cross["var_proj_weight"]
        var_b = cross["var_proj_bias"]
        ctx_w = cross["ctx_proj_weight"]
        ctx_b = cross["ctx_proj_bias"]
        mix_w = cross["mix_weight"]
        mix_b = cross["mix_bias"]
        out_w = cross["out_weight"]
        out_b = cross["out_bias"]
        if var_w.ndim != 2 or var_w.shape[1] != len(VAR_IDX):
            raise ValueError(
                f"{path}: cross_var_proj_weight has shape {var_w.shape}, "
                f"expected (V, {len(VAR_IDX)})"
            )
        var_dim = int(var_w.shape[0])
        if ctx_w.shape != (var_dim, len(SHARED_IDX)):
            raise ValueError(
                f"{path}: cross_ctx_proj_weight has shape {ctx_w.shape}, "
                f"expected ({var_dim}, {len(SHARED_IDX)})"
            )
        if var_b.shape != (var_dim,) or ctx_b.shape != (var_dim,):
            raise ValueError(f"{path}: malformed projection biases")
        if mix_w.ndim != 2 or mix_w.shape[1] != 3 * var_dim:
            raise ValueError(
                f"{path}: cross_mix_weight has shape {mix_w.shape}, "
                f"expected (H, {3 * var_dim})"
            )
        hidden_dim = int(mix_w.shape[0])
        if mix_b.shape != (hidden_dim,):
            raise ValueError(f"{path}: malformed cross_mix_bias")
        if out_w.shape != (1, hidden_dim) or out_b.shape != (1,):
            raise ValueError(
                f"{path}: malformed output head {out_w.shape}/{out_b.shape}"
            )
        _validate_recorded_branch_dims(
            source_meta, path, var_dim=var_dim, hidden_dim=hidden_dim
        )

        # Validate the recorded index layout before trusting the checkpoint.
        if "var_idx" in source_meta:
            recorded = _parse_idx(source_meta["var_idx"], path, "var_idx")
            if recorded != VAR_IDX:
                raise ValueError(
                    f"{path}: meta_var_idx does not match this module's "
                    "VAR_IDX layout"
                )
        if "shared_idx" in source_meta:
            recorded = _parse_idx(source_meta["shared_idx"], path, "shared_idx")
            if recorded != SHARED_IDX:
                raise ValueError(
                    f"{path}: meta_shared_idx does not match this module's "
                    "SHARED_IDX layout"
                )

        # ---- classify archive as plain cross78d or cross78d_wp ----
        if arch == ARCH_WP:
            if not wp_complete:
                raise ValueError(
                    f"{path}: meta_arch={ARCH_WP!r} requires complete "
                    f"cross_wp_* arrays; missing "
                    f"{[key for key in wp_keys if key not in cross]}"
                )
            if meta_flag is False:
                raise ValueError(
                    f"{path}: meta_arch={ARCH_WP!r} but "
                    "meta_use_winprob_head=False"
                )
            file_is_wp = True
        elif arch == ARCH:
            if wp_present:
                raise ValueError(
                    f"{path}: meta_arch={ARCH!r} but cross_wp_* win-prob "
                    "arrays are present (mismatched arch/arrays)"
                )
            if meta_flag is True:
                raise ValueError(
                    f"{path}: meta_arch={ARCH!r} but "
                    "meta_use_winprob_head=True"
                )
            file_is_wp = False
        else:  # legacy archive without meta_arch
            if wp_partial:
                raise ValueError(
                    f"{path}: incomplete win-prob arrays; present {wp_present}"
                )
            if wp_complete:
                if meta_flag is False:
                    raise ValueError(
                        f"{path}: win-prob arrays present but "
                        "meta_use_winprob_head=False"
                    )
                file_is_wp = True
            else:
                if meta_flag is True:
                    raise ValueError(
                        f"{path}: meta_use_winprob_head=True but no "
                        "cross_wp_* arrays"
                    )
                file_is_wp = False

        # ---- resolve the requested head mode ----
        if use_winprob_head is None:
            want_head = file_is_wp
        else:
            want_head = bool(use_winprob_head)
            if not want_head and file_is_wp:
                raise ValueError(
                    f"{path}: checkpoint is {ARCH_WP} with a win-probability "
                    "head; use use_winprob_head=None or True to load it "
                    "(refusing to silently drop the trained head)"
                )

        # ---- validate the saved wp arrays against the branch hidden width ----
        if file_is_wp:
            wp_w = cross["wp_weight"]
            wp_b = cross["wp_bias"]
            wp_s = cross["wp_scale"]
            if wp_w.shape != (1, hidden_dim):
                raise ValueError(
                    f"{path}: cross_wp_weight has shape {wp_w.shape}, "
                    f"expected (1, {hidden_dim})"
                )
            if wp_b.shape != (1,):
                raise ValueError(
                    f"{path}: cross_wp_bias has shape {wp_b.shape}, "
                    "expected (1,)"
                )
            if wp_s.shape != (1,):
                raise ValueError(
                    f"{path}: cross_wp_scale has shape {wp_s.shape}, "
                    "expected (1,)"
                )
        else:
            wp_w = wp_b = wp_s = None

        model = cls(
            weights, seed=seed, var_dim=var_dim, ctx_dim=var_dim,
            hidden_dim=hidden_dim, use_winprob_head=want_head,
        )
        model.branch.var_proj.update({
            "weight": mx.array(var_w), "bias": mx.array(var_b),
        })
        model.branch.ctx_proj.update({
            "weight": mx.array(ctx_w), "bias": mx.array(ctx_b),
        })
        model.branch.mix.update({
            "weight": mx.array(mix_w), "bias": mx.array(mix_b),
        })
        model.branch.out.update({
            "weight": mx.array(out_w), "bias": mx.array(out_b),
        })
        if want_head and file_is_wp:
            model.branch.set_winprob_head(
                weight=wp_w, bias=wp_b, scale=wp_s
            )
        model.metadata = dict(source_meta)
        if want_head:
            model.metadata["arch"] = ARCH_WP
            model.metadata["use_winprob_head"] = True
        return model

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def values_mlx(self, states):
        """Return per-candidate ``Q_total`` for ``states`` of shape ``(..., 78)``.

        Accepts numpy or MLX input and returns an MLX float32 tensor with shape
        ``(...)``: ``(B, 40, 78) -> (B, 40)``, ``(B, 80, 78) -> (B, 80)``,
        ``(N, 78) -> (N,)``.  For a win-prob model this is
        ``base + branch_residual + wp_scale * logit_wp``; for a plain model it
        is ``base + branch_residual``.
        """
        x = _as_mlx_float32(states)
        _check_state_shape(x)
        base = self.base_layers(x)[..., 0]
        residual = self.branch(x)  # includes wp_scale*logit_wp when head present
        return (base + residual).astype(mx.float32)

    def __call__(self, states):
        """Alias for :meth:`values_mlx`."""
        return self.values_mlx(states)

    def base_values_mlx(self, states):
        """S10 base values alone, shape ``(...)``, MLX float32."""
        x = _as_mlx_float32(states)
        _check_state_shape(x)
        return self.base_layers(x)[..., 0].astype(mx.float32)

    def residual_mlx(self, states):
        """Residual added to the base, shape ``(...)``, MLX float32.

        For a plain model this is the value branch alone.  For a win-prob model
        it includes ``wp_scale * logit_wp``, so ``base + residual == Q_total``.
        Use ``value_residual_mlx`` for the pre-head value branch.
        """
        x = _as_mlx_float32(states)
        _check_state_shape(x)
        return self.branch(x).astype(mx.float32)

    def value_residual_mlx(self, states):
        """Value branch alone (without the win-prob term), shape ``(...)``."""
        x = _as_mlx_float32(states)
        _check_state_shape(x)
        return self.branch.value_residual_mlx(x).astype(mx.float32)

    def wp_logits_mlx(self, states):
        """Raw win-probability logits, shape ``(...)``, MLX float32.

        No sigmoid is applied; use ``mx.sigmoid`` for probabilities.  Raises
        ``RuntimeError`` when the model has no win-probability head.
        """
        if not self.use_winprob_head:
            raise RuntimeError(
                "model has no win-probability head; construct with "
                "use_winprob_head=True"
            )
        return self.branch.wp_logits_mlx(states).astype(mx.float32)

    def forward_all_mlx(self, states):
        """Return ``(Q_total, wp_logits)`` from one branch-hidden pass.

        ``wp_logits`` is ``None`` for a plain model.  Both tensors are MLX
        float32 with shape ``(...)``; this is the preferred training/inference
        entry point when both Q values and win-prob logits are needed.
        """
        x = _as_mlx_float32(states)
        _check_state_shape(x)
        base = self.base_layers(x)[..., 0]
        residual, logits = self.branch.forward_all(x)
        q_total = (base + residual).astype(mx.float32)
        if logits is not None:
            logits = logits.astype(mx.float32)
        return q_total, logits

    @classmethod
    def ctx_zeroed(cls, states):
        """Return an MLX float32 copy with ``SHARED_IDX`` (44 dims) zeroed.

        Action-varying dims (``VAR_IDX``) are preserved.  Useful as a context
        ablation; call with the same state shape as the model.
        """
        x = _as_mlx_float32(states)
        _check_state_shape(x)
        return (x * _CTX_ZERO_MASK).astype(mx.float32)

    def parameter_counts(self):
        """Parameter counts by subtree: ``{'base', 'branch', 'total'}``."""
        def count(tree):
            return int(sum(
                int(np.prod(leaf.shape))
                for _, leaf in mlx_utils.tree_flatten(tree)
            ))

        base = count(self.base_layers.parameters())
        branch = count(self.branch.parameters())
        return {"base": base, "branch": branch, "total": base + branch}

    @staticmethod
    def branch_parameter_count(var_dim=32, ctx_dim=32, hidden_dim=64):
        """Exact branch parameter count formula for the given widths.

        ``80*V + 3*V*H + 2*H + 1`` with ``V = var_dim = ctx_dim`` and
        ``H = hidden_dim``.  Default 32/32/64 -> 8,833;
        128/128/256 -> 109,057; 128/128/320 -> 133,761.
        """
        if int(var_dim) != int(ctx_dim):
            raise ValueError(
                "var_dim and ctx_dim must be equal for the elementwise "
                f"interaction, got {var_dim} and {ctx_dim}"
            )
        v = int(var_dim)
        h = int(hidden_dim)
        if v < 1 or h < 1:
            raise ValueError("branch dimensions must be positive")
        # var_proj (34V+V) + ctx_proj (44V+V) + mix (3VH+H) + out (H+1)
        return 80 * v + 3 * v * h + 2 * h + 1

    @staticmethod
    def winprob_parameter_count(hidden_dim=64):
        """Parameters added by the win-probability head: ``hidden_dim + 2``.

        ``wp_head`` weight (1, H) + bias (1,) + ``wp_scale`` (1,).  The head
        lives in ``net.branch``, so ``parameter_counts()['branch']`` includes
        these when ``use_winprob_head`` is true (S12 128/128/256: 109,057 value
        branch + 258 head = 109,315; total 2,290,436).
        """
        h = int(hidden_dim)
        if h < 1:
            raise ValueError("hidden_dim must be positive")
        return h + 2

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------
    def _base_weights_numpy(self):
        weights = []
        for layer in self.base_layers.layers:
            mx.eval(layer.weight, layer.bias)
            # Back to Keras [in, out] layout.
            weights.append(np.array(mx.transpose(layer.weight), dtype=np.float32))
            weights.append(np.array(layer.bias, dtype=np.float32))
        return weights

    def _branch_weights_numpy(self):
        out = {}
        modules = (
            ("var_proj", self.branch.var_proj),
            ("ctx_proj", self.branch.ctx_proj),
            ("mix", self.branch.mix),
            ("out", self.branch.out),
        )
        for name, module in modules:
            mx.eval(module.weight, module.bias)
            out[f"{name}_weight"] = np.array(module.weight, dtype=np.float32)
            out[f"{name}_bias"] = np.array(module.bias, dtype=np.float32)
        return out

    def _winprob_weights_numpy(self):
        """Raw wp head arrays, or ``{}`` when the head is absent."""
        if not self.use_winprob_head:
            return {}
        head = self.branch.wp_head
        mx.eval(head.weight, head.bias, self.branch.wp_scale)
        return {
            "wp_weight": np.array(head.weight, dtype=np.float32),   # (1, H)
            "wp_bias": np.array(head.bias, dtype=np.float32),       # (1,)
            "wp_scale": np.array(self.branch.wp_scale, dtype=np.float32),
        }

    def save_npz(self, path, metadata=None):
        """Save base + branch (+ optional wp head) + metadata; no overwrite.

        ``path`` must end in ``.npz``.  Writing is atomic (temp file in the
        destination directory + hard link), and ``FileExistsError`` is raised
        if the target already exists.  ``metadata`` is merged over provenance
        carried by this model; explicit measurements are preserved, inherited
        measurement/run-parameter keys are not.  Plain models save
        ``meta_arch='cross78d'`` without wp arrays; win-prob models save
        ``meta_arch='cross78d_wp'``, ``meta_use_winprob_head=True`` and
        ``cross_wp_weight`` / ``cross_wp_bias`` / ``cross_wp_scale``.
        """
        path = Path(path)
        if path.suffix != ".npz":
            raise ValueError(f"save path must end in .npz, got {path}")
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing file: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {}
        for i, weight in enumerate(self._base_weights_numpy()):
            payload[f"weight_{i}"] = weight
        for name, weight in self._branch_weights_numpy().items():
            payload[f"cross_{name}"] = weight
        for name, weight in self._winprob_weights_numpy().items():
            payload[f"cross_{name}"] = weight

        meta = {
            key: value for key, value in self.metadata.items()
            if key not in _NON_INHERITED_META
        }
        meta.update(metadata or {})
        branch = self.branch
        meta["arch"] = self.arch
        meta["use_winprob_head"] = bool(self.use_winprob_head)
        meta["state_size"] = STATE_SIZE
        meta["hidden_sizes"] = BASE_HIDDEN_SIZES
        meta["var_idx"] = ",".join(str(i) for i in VAR_IDX)
        meta["shared_idx"] = ",".join(str(i) for i in SHARED_IDX)
        meta["branch_var_dim"] = int(branch.var_proj.weight.shape[0])
        meta["branch_ctx_dim"] = int(branch.ctx_proj.weight.shape[0])
        meta["branch_hidden_dim"] = int(branch.mix.weight.shape[0])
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
            # Hard link fails with FileExistsError if the target appeared after
            # the check above, so an existing checkpoint is never replaced.
            os.link(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()


def _parse_idx(value, path, name):
    try:
        return tuple(int(part) for part in str(value).split(",") if part != "")
    except ValueError as exc:
        raise ValueError(f"{path}: malformed meta_{name}={value!r}") from exc
