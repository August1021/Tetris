"""MLX Dense value model backend for Apple Silicon.

The adapter intentionally mirrors the small Dense/ReLU value network used by
``DQNAgent`` and supports both batched inference and conservative on-device
Adam updates for the MLX rollout trainer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class MLXValueModel:
    """Dense value model backed by MLX GPU arrays."""

    def __init__(self, weights, grad_clip_norm=1.0):
        try:
            import mlx.core as mx
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError('MLX is not installed; install mlx on Apple Silicon') from exc
        self.mx = mx
        if len(weights) % 2 != 0 or len(weights) < 2:
            raise ValueError('weights must contain alternating Dense kernels/biases')
        self.weights = [mx.array(np.asarray(w, dtype=np.float32)) for w in weights]
        self.state_size = int(self.weights[0].shape[0])
        self.grad_clip_norm = float(grad_clip_norm)
        self.metadata = {}
        self._train_model = None
        self._optimizer = None
        # Optional diagnostics: when an update is asked to track it, this
        # holds the lazy pre-clip global gradient norm of that update.
        self.last_grad_norm = None

    @classmethod
    def from_npz(cls, path: str | Path, expect_state_size: int | None = None,
                 expect_feature_version: str | None = None) -> 'MLXValueModel':
        """Load Dense weights, validating any metadata the archive carries.

        Only ``weight_*`` entries are treated as parameters so that metadata
        keys can be added without breaking archives written by older runs.
        """
        archive = np.load(path)
        keys = sorted((k for k in archive.files if k.startswith('weight_')),
                      key=lambda key: int(key.rsplit('_', 1)[-1]))
        if not keys:
            raise ValueError(f'{path} contains no weight_* arrays')
        model = cls([archive[key] for key in keys])
        meta = {k: archive[k].item() for k in archive.files
                if k.startswith('meta_')}
        model.metadata = {k[len('meta_'):]: v for k, v in meta.items()}
        # Fail fast and loudly: a silent dimension or feature-definition
        # mismatch produces a model that trains without error but on the wrong
        # inputs, which is far harder to notice than a load failure.
        if expect_state_size is not None and model.state_size != expect_state_size:
            raise ValueError(
                f'{path} has {model.state_size}D input, expected '
                f'{expect_state_size}D')
        recorded = model.metadata.get('state_size')
        if recorded is not None and int(recorded) != model.state_size:
            raise ValueError(
                f'{path} metadata claims state_size={recorded} but weight '
                f'shape is {model.state_size}D')
        found_version = model.metadata.get('feature_version')
        if (expect_feature_version is not None and found_version is not None
                and str(found_version) != str(expect_feature_version)):
            raise ValueError(
                f'{path} feature_version={found_version!r}, expected '
                f'{expect_feature_version!r}')
        return model

    def __call__(self, states):
        # Keep MLX arrays lazy/on-device. Converting an MLX array through
        # NumPy would force a device synchronization on every rollout step.
        if hasattr(states, 'shape') and type(states).__module__.startswith('mlx'):
            x = states.astype(self.mx.float32)
        else:
            x = self.mx.array(np.asarray(states, dtype=np.float32))
        for index in range(0, len(self.weights), 2):
            x = x @ self.weights[index] + self.weights[index + 1]
            if index < len(self.weights) - 2:
                x = self.mx.maximum(x, 0)
        return x

    def values_mlx(self, states):
        """Return an MLX tensor of scalar values without materializing it."""
        return self(states)[:, 0]

    @staticmethod
    def apply_weights(mx, states, weights):
        """Functional forward pass using explicitly supplied weights.

        ``mx.compile`` captures closed-over arrays as graph constants, so a
        compiled rollout that reads ``self.weights`` keeps acting on whatever
        weights were live at trace time and silently ignores every later
        gradient update. Callers inside a compiled function must therefore
        thread the weights through as traced arguments and use this instead of
        ``values_mlx``.
        """
        x = states
        for index in range(0, len(weights), 2):
            x = x @ weights[index] + weights[index + 1]
            if index < len(weights) - 2:
                x = mx.maximum(x, 0)
        return x

    @staticmethod
    def values_from_weights(mx, states, weights):
        """Scalar values from explicit weights, for use inside mx.compile."""
        return MLXValueModel.apply_weights(mx, states, weights)[:, 0]

    def _ensure_train_model(self):
        """Create an MLX nn.Module only when gradient training is requested."""
        if self._train_model is not None:
            return
        import mlx.nn as nn
        layers = []
        for i in range(0, len(self.weights), 2):
            layers.append(nn.Linear(int(self.weights[i].shape[0]),
                                    int(self.weights[i].shape[1])))
            if i < len(self.weights) - 2:
                layers.append(nn.ReLU())
        model = nn.Sequential(*layers)
        # Keras stores Dense kernels as [in, out]; MLX Linear stores [out, in].
        params = model.parameters()
        li = 0
        for i in range(0, len(self.weights), 2):
            params['layers'][li]['weight'] = self.weights[i].T
            params['layers'][li]['bias'] = self.weights[i + 1]
            li += 2 if i < len(self.weights) - 2 else 1
        model.update(params)
        self._train_model = model
        import mlx.optimizers as optim
        self._optimizer = optim.Adam(learning_rate=3e-4)

    @staticmethod
    def _global_grad_norm(mx, grads):
        """Global L2 norm of a nested gradient tree (lazy MLX scalar)."""
        import mlx.utils as mlx_utils
        total = mx.array(0.0, dtype=mx.float32)
        for _, leaf in mlx_utils.tree_flatten(grads):
            total = total + mx.sum(leaf.astype(mx.float32) ** 2)
        return mx.sqrt(total)

    def _train_batch_impl(self, states, targets, learning_rate=None,
                          anchor_weights=None, anchor_reg=0.0,
                          freeze_bottom_layers=0, loss_type='mse',
                          huber_delta=15.0, track_grad_norm=False):
        """Build one MSE/Huber + Adam update and return its lazy loss tensor.

        ``loss_type='mse'`` is the original behaviour.  ``'huber'`` uses the
        standard Huber loss with threshold ``huber_delta``::

            0.5 * e**2                    if |e| <= delta
            delta * (|e| - 0.5 * delta)   otherwise

        The anchor L2 term is added exactly as before for both losses.  When
        ``track_grad_norm`` is true, ``self.last_grad_norm`` is set to the
        lazy pre-clip global gradient norm (no extra host synchronisation; the
        caller evaluates it alongside its existing update barrier).
        """
        if loss_type not in ('mse', 'huber'):
            raise ValueError(
                f"unknown loss_type {loss_type!r}; expected 'mse' or 'huber'"
            )
        if loss_type == 'huber' and float(huber_delta) <= 0.0:
            raise ValueError(
                f"huber_delta must be positive, got {huber_delta!r}"
            )
        self.last_grad_norm = None
        self._ensure_train_model()
        if learning_rate is not None:
            self._optimizer.learning_rate = learning_rate
        mx, model, optimizer = self.mx, self._train_model, self._optimizer
        x = states if hasattr(states, 'shape') and type(states).__module__.startswith('mlx') else mx.array(np.asarray(states, dtype=np.float32))
        y = targets if hasattr(targets, 'shape') and type(targets).__module__.startswith('mlx') else mx.array(np.asarray(targets, dtype=np.float32))

        def loss_fn(m):
            pred = m(x).reshape((-1,))
            if loss_type == 'huber':
                err = pred - y
                abs_err = mx.abs(err)
                delta = float(huber_delta)
                data_loss = mx.mean(mx.where(
                    abs_err <= delta,
                    0.5 * err ** 2,
                    delta * (abs_err - 0.5 * delta),
                ))
            else:
                # Original MSE expression (default path, unchanged).
                data_loss = mx.mean((pred - y) ** 2)
            if anchor_weights is not None and anchor_reg > 0:
                l2_diff = mx.array(0.0, dtype=mx.float32)
                p_idx = 0
                for layer in m.layers:
                    if hasattr(layer, 'weight'):
                        # anchor_weights stores [weight.T, bias]
                        w_anch = anchor_weights[p_idx]
                        b_anch = anchor_weights[p_idx + 1]
                        l2_diff = l2_diff + mx.sum((layer.weight.T - w_anch) ** 2) + mx.sum((layer.bias - b_anch) ** 2)
                        p_idx += 2
                return data_loss + anchor_reg * l2_diff
            return data_loss

        loss, grads = mx.value_and_grad(loss_fn)(model)

        # Freeze bottom linear layers by zeroing their gradients
        if freeze_bottom_layers > 0:
            linear_count = 0
            for li, layer in enumerate(model.layers):
                if hasattr(layer, 'weight'):
                    if linear_count < freeze_bottom_layers:
                        grads['layers'][li]['weight'] = mx.zeros_like(grads['layers'][li]['weight'])
                        grads['layers'][li]['bias'] = mx.zeros_like(grads['layers'][li]['bias'])
                    linear_count += 1

        if self.grad_clip_norm > 0:
            import mlx.optimizers as optim
            grads, total_norm = optim.clip_grad_norm(grads, self.grad_clip_norm)
        elif track_grad_norm:
            total_norm = self._global_grad_norm(mx, grads)
        else:
            total_norm = None
        if track_grad_norm:
            self.last_grad_norm = total_norm
        optimizer.update(model, grads)
        return loss

    def train_batch_async(self, states, targets, learning_rate=None, anchor_weights=None, anchor_reg=0.0, freeze_bottom_layers=0, loss_type='mse', huber_delta=15.0, track_grad_norm=False):
        """Queue one update without synchronizing the Metal device.

        The returned MLX scalar is intentionally lazy. Callers that queue
        several updates can evaluate all losses and optimizer state once at
        the end of the group.
        """
        return self._train_batch_impl(states, targets, learning_rate, anchor_weights=anchor_weights, anchor_reg=anchor_reg, freeze_bottom_layers=freeze_bottom_layers, loss_type=loss_type, huber_delta=huber_delta, track_grad_norm=track_grad_norm)

    def sync_train_state(self, *losses):
        """Materialize queued updates and refresh inference weights once."""
        if self._train_model is None:
            return []
        extra = [self.last_grad_norm] if self.last_grad_norm is not None else []
        self.mx.eval(self._train_model.parameters(), self._optimizer.state, *losses, *extra)
        self.weights = []
        for layer in self._train_model.layers:
            if hasattr(layer, 'weight'):
                self.weights.extend([layer.weight.T, layer.bias])
        return [float(np.asarray(loss)) for loss in losses]

    def train_batch(self, states, targets, learning_rate=None, anchor_weights=None, anchor_reg=0.0, freeze_bottom_layers=0, loss_type='mse', huber_delta=15.0, track_grad_norm=False):
        """Run one MSE/Huber gradient update on-device and return scalar loss."""
        loss = self._train_batch_impl(states, targets, learning_rate, anchor_weights=anchor_weights, anchor_reg=anchor_reg, freeze_bottom_layers=freeze_bottom_layers, loss_type=loss_type, huber_delta=huber_delta, track_grad_norm=track_grad_norm)
        return self.sync_train_state(loss)[0]

    # Metadata keys that describe a *measurement of specific weights* rather
    # than the provenance of those weights. They are dropped on save unless the
    # caller supplies them again, because inheriting them would make an
    # unevaluated checkpoint advertise its parent's score.
    #
    # Observed 2026-09-26: loading ACCEPT_S8_74D_1024N_BATTLE_BEST_final.npz and
    # re-saving with only {'win_rate': 1.0} preserved all eight eval_* keys.
    # That is how 55 checkpoints -- across 44D, 62D, 63D, 68D, 74D and 78D
    # networks -- came to carry the identical eval_survival_horizon_rate
    # 96.484375 attributed to a 78D network, and why 41 of them share
    # saved_at 2026-09-04T11:47:41.
    MEASUREMENT_KEYS = frozenset({
        # fixed-evaluation block
        'eval_avg_survival', 'eval_batch_size', 'eval_score_equiv',
        'eval_seed', 'eval_steps', 'eval_survival_300_rate',
        'eval_survival_horizon_rate', 'eval_tetrises',
        # checkpoint-selection record
        'selection_metric', 'selection_objective',
        'selection_value_0', 'selection_value_1',
        'selection_value_2', 'selection_value_3',
        # single-scalar trainer metric
        'metric',
        # 1v1 tournament outcome
        'win_rate', 'learner_wins', 'baseline_wins', 'draws',
        # episode statistics
        'avg_survival', 'avg_score', 'avg_tetrises', 'avg_attacks',
        'avg_offsets', 'avg_lines', 'avg_holes', 'avg_all_clears',
        'avg_hold_tetrises', 'tetris_rate',
        # acceptance-gate results
        'gate2_clear_rate', 'gate4_avg_attacks', 'gate4_vs_s8_winrate',
        'gate5_survival',
    })

    RUN_PARAM_KEYS = frozenset({
        'episodes', 'matches', 'lr', 'seed', 'discount',
        'epsilon_start', 'epsilon_min', 'train_batch_size',
        'target_update_every', 'saved_at',
    })

    def save_npz(self, path: str | Path, metadata=None) -> None:
        """Atomically save Dense weights plus provenance metadata.

        The write goes to a temporary file in the destination directory and is
        then renamed over the target. A crash or interrupt part-way through a
        save would otherwise truncate the best-checkpoint file in place, which
        is the one artifact a failed run must never damage.

        Provenance keys carried by the in-memory model are inherited, but
        MEASUREMENT_KEYS are not: a checkpoint only claims a benchmark result
        that the caller measured for *these* weights and passed in explicitly.
        """
        if self._train_model is not None:
            self.weights = []
            for layer in self._train_model.layers:
                if hasattr(layer, 'weight'):
                    self.weights.extend([layer.weight.T, layer.bias])
        self.mx.eval(*self.weights)
        payload = {f'weight_{i}': np.asarray(w)
                   for i, w in enumerate(self.weights)}
        # Run parameters describe *this* training run, not the weights, so they
        # are dropped unless the caller states them. Inheriting them produced
        # checkpoints advertising the parent's lr and saved_at: a 1e-5 run saved
        # from a 5e-7 seed reported lr=5e-07 and the seed's timestamp.
        meta = {key: value for key, value in self.metadata.items()
                if key not in self.MEASUREMENT_KEYS
                and key not in self.RUN_PARAM_KEYS}
        meta.update(metadata or {})
        meta.setdefault('state_size', self.state_size)
        meta.setdefault('hidden_sizes', ','.join(
            str(int(w.shape[1])) for w in self.weights[:-2:2]))
        meta['saved_at'] = (__import__('datetime').datetime.now()
                        .isoformat(timespec='seconds'))
        for key, value in meta.items():
            payload[f'meta_{key}'] = np.asarray(value)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + '.tmp')
        np.savez(tmp, **payload)
        # np.savez appends .npz when the name lacks it; resolve the real file.
        written = tmp if tmp.exists() else tmp.with_name(tmp.name + '.npz')
        written.replace(path)

    def get_weights(self):
        if self._train_model is not None:
            self.weights = []
            for layer in self._train_model.layers:
                if hasattr(layer, 'weight'):
                    self.weights.extend([layer.weight.T, layer.bias])
        self.mx.eval(*self.weights)
        return [np.asarray(w) for w in self.weights]

    def get_weights_device(self):
        """Return live MLX weights without synchronizing to host memory."""
        if self._train_model is None:
            return list(self.weights)
        out = []
        for layer in self._train_model.layers:
            if hasattr(layer, 'weight'):
                out.extend([layer.weight.T, layer.bias])
        return out

    def set_weights_device(self, weights) -> None:
        """Set inference weights from MLX arrays without a host round-trip."""
        self.weights = [self.mx.array(w, dtype=self.mx.float32) for w in weights]
        self._train_model = None
        self._optimizer = None

    def set_weights(self, weights) -> None:
        """Replace inference weights and discard optimizer state if present."""
        self.weights = [self.mx.array(np.asarray(w, dtype=np.float32)) for w in weights]
        self._train_model = None
        self._optimizer = None

    def predict_values(self, states) -> np.ndarray:
        out = self(states)
        self.mx.eval(out)
        return np.asarray(out)[:, 0]


def export_keras_weights(model_path: str, output_path: str) -> None:
    """Export Dense weights from a Keras model to a portable NPZ file."""
    import keras

    model = keras.models.load_model(model_path)
    weights = model.get_weights()
    if not weights or any(np.asarray(w).ndim not in (1, 2) for w in weights):
        raise ValueError('expected a Dense-only Keras value model')
    np.savez(output_path, **{f'weight_{i}': np.asarray(w, dtype=np.float32)
                             for i, w in enumerate(weights)})
