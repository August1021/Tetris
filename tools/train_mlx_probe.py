"""MLX GPU DQN trainer for the S0 7-bag Phase A path.

It writes an NPZ checkpoint. Training uses short rollout blocks so the policy
is refreshed frequently; use a separate evaluator for 10000-piece tests.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SURVIVAL_THRESHOLDS = (50, 100, 200, 300, 400, 500, 1000, 2000, 5000, 10000)

# Identifies the feature definition a checkpoint was trained against. Bump this
# whenever the meaning, order, or normalization of any input dimension changes,
# so that loading an old checkpoint under a new contract fails instead of
# silently training on reinterpreted inputs.
# s0-4d-v1 : [lines, holes, bumpiness, total_height]
# s1-8d-v1 : the above plus [max_h/20, h_var/400, total_filled/200,
#            row_transitions/40]
FEATURE_VERSION = {
    4: 's0-4d-v1',
    8: 's1-8d-v1',
    20: 's2-board-20d-v1',
    44: 's3-lookahead-44d-v1',
}


class SevenBagStream:
    """Independent continuous 7-bag streams for each parallel environment."""

    def __init__(self, rng, batch_size):
        self.rng = rng
        self.batch_size = int(batch_size)
        self._buffer = np.empty((0, self.batch_size), dtype=np.int32)

    def next(self, steps):
        steps = int(steps)
        missing = steps - len(self._buffer)
        if missing > 0:
            n_bags = (missing + 6) // 7
            # Sorting seven random keys is substantially faster than calling
            # rng.permutation once per environment, while preserving an exact
            # permutation of 0..6 for every bag and every environment.
            keys = self.rng.random((n_bags, self.batch_size, 7))
            bags = np.argsort(keys, axis=-1).astype(np.int32)
            new_stream = bags.transpose(0, 2, 1).reshape((-1, self.batch_size))
            self._buffer = np.concatenate((self._buffer, new_stream), axis=0)
        out = self._buffer[:steps]
        self._buffer = self._buffer[steps:]
        return out


def evaluate_greedy(model, engine, piece_stream, state_size, mx, rollout=None,
                    reward_mode='phaseA'):
    """Evaluate one frozen policy on a deterministic 7-bag stream.

    This is deliberately separate from the exploratory training rollouts. A
    checkpoint is only considered better when this fixed, greedy run is
    better, with survival taking priority over score and Tetris count.
    """
    from tetris_mlx.rollout import MLXRollout

    batch_size = int(piece_stream.shape[1])
    total_steps = int(piece_stream.shape[0])
    if state_size > 20:
        from tetris_mlx.context import compute_lookahead_context
        steps = total_steps - 7 if total_steps > 7 else total_steps
        context = compute_lookahead_context(np.asarray(piece_stream), steps=steps)
        piece_stream_eval = piece_stream[:steps]
        ctx_mx = mx.array(context, dtype=mx.float32)
    else:
        steps = total_steps
        piece_stream_eval = piece_stream
        ctx_mx = None
    if rollout is None:
        rollout = MLXRollout(engine, model, batch_size, state_size=state_size,
                             eval_interval=32, epsilon=0.0,
                             reward_mode=reward_mode)
    boards, _, _, rewards, _, _, placed, lines, _, _, _ = rollout.run_device(
        mx.zeros((batch_size, 20, 10), dtype=mx.int32), piece_stream_eval, context_stream=ctx_mx)
    score = placed.astype(mx.float32) + (lines.astype(mx.float32) ** 2) * 10.0
    mx.eval(rewards, placed, lines, score)
    rewards_np = np.asarray(rewards, dtype=np.float32)
    placed_np = np.asarray(placed, dtype=np.bool_)
    lines_np = np.asarray(lines, dtype=np.int32)
    score_np = np.asarray(score, dtype=np.float32)
    survival = placed_np.sum(axis=0).astype(np.float32)
    mean_survival = float(np.mean(survival))
    survival_300_rate = (
        float(np.mean(survival >= 300) * 100.0) if steps >= 300
        else mean_survival)
    total_lines = float(lines_np.sum())
    tetris_lines = float((lines_np == 4).sum() * 4)
    tetris_rate = (tetris_lines / max(total_lines, 1.0)) * 100.0
    metric = (
        mean_survival,
        survival_300_rate,
        float(np.mean(score_np.sum(axis=0))),
        float(np.mean((lines_np == 4).sum(axis=0))),
    )
    return {
        'survival': survival,
        'reward_per_piece': float(rewards_np.sum() / max(placed_np.sum(), 1)),
        'lines_per_piece': float(lines_np.sum() / max(placed_np.sum(), 1)),
        'avg_score': metric[2],
        'avg_tetrises': metric[3],
        'tetris_rate': tetris_rate,
        'survival_300_rate': survival_300_rate if steps >= 300 else None,
        # Reaching the complete evaluation horizon is the primary S1 target.
        # Keep this separate from the historical metric tuple so callers can
        # choose the ranking policy without changing the reported diagnostics.
        'survival_horizon_rate': float(np.mean(survival >= steps) * 100.0),
        'eval_steps': steps,
        'metric': metric,
    }


def resolve_selection_objective(args):
    """Resolve the checkpoint ranking policy for this training run.

    ``auto`` preserves the historical S0 ordering while making long-horizon
    survival the default objective for S1.  An explicit choice is recorded in
    checkpoint metadata so a run is reproducible even if defaults change.
    """
    objective = str(args.selection_metric)
    if objective == 'auto':
        return 'survival_horizon' if args.reward_mode in ('s1_v2', 's2_v2', 's4a_tetris_v2') else 'legacy'
    return objective


def build_selection_metric(metrics, objective):
    """Return the lexicographic tuple used to decide whether to save a model."""
    if objective == 'legacy':
        return metrics['metric']
    if objective != 'survival_horizon':
        raise ValueError(f'unknown selection objective: {objective}')
    # S1's current goal is to get as many independent games as possible all
    # the way to the evaluation horizon.  Mean survival breaks ties, then the
    # existing score/Tetris diagnostics remain deterministic tie-breakers.
    return (
        float(metrics['survival_horizon_rate']),
        float(np.mean(metrics['survival'])),
        float(metrics['avg_score']),
        float(metrics['avg_tetrises']),
    )


def format_selection_metric(metric, objective):
    if objective == 'legacy':
        return f'legacy_metric={metric}'
    return (
        'selection_metric=(survival_horizon_rate, mean_survival, '
        f'score, tetrises)={metric}'
    )


def reward_component_sums(mode, xp, placed, lines, rewards, terminals):
    """Per-block reward component sums for the v2 modes, else None.

    `survival`, `lines` and `terminal` are recomputed from the same constants
    the rollout used, and `terminals` is the rollout's own mask rather than an
    inference from reward values. `shaping` is the residual, which is exact
    here: the largest possible s0/s1 step reward is ~20.8, far below the
    STEP_CLIP of 80, so the clip never binds and the parts sum to the total.

    Works with either `mx` or `np` as `xp`.
    """
    from src.ai import rewards as R
    if mode == 's0_v2':
        base, table, term = R.S0_SURVIVAL, R.S0_LINES, R.S0_TERMINAL
    elif mode == 's1_v2':
        base, table, term = R.S1_SURVIVAL, R.S1_LINES, R.S1_TERMINAL
    elif mode == 's2_v2':
        base, table, term = R.S2_SURVIVAL, R.S2_LINES, R.S2_TERMINAL
    elif mode == 's4a_tetris_v2':
        base, table, term = R.S4A_SURVIVAL, R.S4A_LINES, R.S4A_TERMINAL
    else:
        return None

    placed_f = placed.astype(xp.float32)
    n_placed = float(xp.sum(placed_f))
    n_terminal = float(xp.sum(terminals.astype(xp.float32)))
    total = float(xp.sum(rewards))
    line_sum = float(xp.sum(xp.take(xp.array(table), lines) * placed_f))
    survival = base * n_placed
    terminal = term * n_terminal
    return {
        'survival': survival,
        'lines': line_sum,
        'shaping': total - survival - line_sum - terminal,
        'terminal': terminal,
        'total': total,
        'placements': n_placed,
    }


def code_version():
    """Short hash of the files that define rollout/engine/model/trainer.

    This project is not under version control, so there is no commit id to
    record. Hashing the sources that determine training semantics gives a
    checkpoint at least a reproducible identity for the code that produced it.
    """
    import hashlib

    digest = hashlib.sha256()
    for rel in ('tetris_mlx/rollout.py', 'tetris_mlx/engine.py',
                'src/ai/mlx_model.py', 'tools/train_mlx_probe.py'):
        path = ROOT / rel
        digest.update(path.read_bytes() if path.exists() else b'MISSING')
    return digest.hexdigest()[:12]


def checkpoint_metadata(args, eval_metrics=None, selection_value=None,
                        selection_objective=None):
    """Provenance recorded alongside the weights, for later auditing."""
    meta = {
        'state_size': int(args.state_size),
        'feature_version': FEATURE_VERSION[int(args.state_size)],
        'reward_mode': str(args.reward_mode),
        'piece_mode': str(args.piece_mode),
        'discount': float(args.discount),
        'lr': float(args.lr),
        'epsilon_start': float(args.epsilon),
        'epsilon_min': float(args.epsilon_min),
        'train_batch_size': int(args.train_batch_size),
        'target_update_every': int(args.target_update_every),
        'seed': int(args.seed),
        'eval_seed': int(args.eval_seed),
        'eval_steps': int(args.eval_steps),
        'eval_batch_size': int(args.eval_batch_size),
        'base_weights': str(args.weights),
        'code_version': code_version(),
        'selection_metric': str(args.selection_metric),
        'selection_objective': resolve_selection_objective(args),
    }
    if selection_objective is not None:
        meta['selection_objective'] = str(selection_objective)
    if selection_value is not None:
        # Store the exact lexicographic tuple in its own namespace.  It must
        # never be packed into the legacy eval_* fields: in survival_horizon
        # mode index 0 is a percentage, not mean survival.
        for index, value in enumerate(selection_value):
            meta[f'selection_value_{index}'] = float(value)
    if eval_metrics is not None:
        meta['eval_avg_survival'] = float(np.mean(eval_metrics['survival']))
        meta['eval_survival_300_rate'] = float(
            eval_metrics['survival_300_rate'] or 0.0)
        meta['eval_survival_horizon_rate'] = float(
            eval_metrics['survival_horizon_rate'])
        meta['eval_score_equiv'] = float(eval_metrics['avg_score'])
        meta['eval_tetrises'] = float(eval_metrics['avg_tetrises'])
    return meta


def format_eval(metrics):
    survival = metrics['survival']
    thresholds = (100, 200, 300, 500, 1000)
    rates = ' '.join(
        f'eval_survival_{n}={np.mean(survival >= n) * 100:.1f}%'
        for n in thresholds if n <= metrics['eval_steps'])
    return '\n'.join([
        f"eval_avg_survival={np.mean(survival):.1f}",
        *([rates] if rates else []),
        f"eval_survival_horizon_rate={metrics['survival_horizon_rate']:.1f}%",
        f"eval_score={metrics['avg_score']:.1f}",
        f"eval_tetrises={metrics['avg_tetrises']:.2f}",
        f"eval_tetris_rate={metrics.get('tetris_rate', 0.0):.1f}%",
        f"eval_reward_per_piece={metrics['reward_per_piece']:.3f}",
    ])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', required=True)
    p.add_argument('--output', default='/tmp/mlx_s0_phaseA_4d_32n.npz')
    p.add_argument('--state-size', type=int, choices=[4, 8, 20, 44], default=4)
    p.add_argument('--batch-size', type=int, default=64,
                   help='number of exploratory environments')
    p.add_argument('--steps', type=int, default=256,
                   help='pieces per exploratory rollout; keep short for timely updates')
    p.add_argument('--outer', type=int, default=3000)
    p.add_argument('--replay-size', type=int, default=100000)
    p.add_argument('--train-batches', type=int, default=4)
    p.add_argument('--train-batch-size', type=int, default=2048)
    p.add_argument('--discount', type=float, default=0.95)
    p.add_argument('--lr', type=float, default=5e-5,
                   help='MLX Adam learning rate; conservative by design')
    p.add_argument('--epsilon', type=float, default=0.03,
                   help='initial epsilon for epsilon-greedy exploration')
    p.add_argument('--epsilon-min', type=float, default=0.01,
                   help='minimum epsilon after decay')
    p.add_argument('--epsilon-decay-outer', type=int, default=600,
                   help='linearly decay epsilon to epsilon-min over this many outers; 0 disables')
    p.add_argument('--eval-interval', type=int, default=16)
    p.add_argument('--eval-every', type=int, default=25,
                   help='evaluate the frozen greedy policy every N outers')
    p.add_argument('--eval-steps', type=int, default=500,
                   help='fixed greedy evaluation horizon')
    p.add_argument('--eval-batch-size', type=int, default=64,
                   help='number of deterministic evaluation environments')
    p.add_argument('--eval-seed', type=int, default=20260902)
    p.add_argument('--eval-random-stream', action='store_true',
                   help='use a continuous, fresh random 7-bag stream for every evaluation '
                        'instead of reusing the same fixed piece stream')
    p.add_argument('--selection-metric',
                   choices=['auto', 'legacy', 'survival_horizon'],
                   default='auto',
                   help='checkpoint ranking: auto uses survival_horizon for '
                        's1_v2 and legacy ordering otherwise')
    p.add_argument('--target-update-every', type=int, default=2,
                   help='copy online weights to target network every N outers')
    p.add_argument('--no-rollback-on-regression', action='store_false',
                   dest='rollback_on_regression', default=True,
                   help='keep the current policy after an evaluation regression')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--sync-each-update', action='store_true',
                   help='force a device sync after every optimizer update (baseline)')
    p.add_argument('--device-replay', action='store_true',
                   help='keep replay transitions and sampling on the MLX device')
    p.add_argument('--device-pieces', action='store_true',
                   help='generate the piece stream with MLX instead of NumPy')
    p.add_argument('--piece-mode', choices=['7bag', 'uniform'], default='7bag',
                   help='piece distribution; production training should use 7bag')
    p.add_argument('--reward-mode',
                   choices=['phaseA', 'lines', 'score', 's0_v2', 's1_v2', 's2_v2', 's4a_tetris_v2'],
                   default='phaseA',
                   help='phaseA is the historical S0 reward: 1 + [0,1,3,7,20]. '
                        's0_v2 / s1_v2 / s2_v2 / s4a_tetris_v2 are the unified v2 rewards from '
                        'src/ai/rewards.py (see REWARD_DESIGN.md); s1_v2 adds '
                        'height-danger shaping; s2_v2 adds top-4 height and hole penalties; '
                        's4a_tetris_v2 polarizes lines for 4-line Tetris and penalizes low-height waste clears')
    p.add_argument('--log-every', type=int, default=1,
                   help='print progress every N outer loops')
    p.add_argument('--pass-streak', type=int, default=0,
                   help='deprecated compatibility option; no artificial pass/fail gate is used')
    p.add_argument('--metal-threadgroup-size', type=int, default=32,
                   choices=[32, 64, 128, 256, 512])
    p.add_argument('--no-batched-targets', action='store_true',
                   help='compute target Q values separately for each minibatch')
    a = p.parse_args()
    selection_objective = resolve_selection_objective(a)
    if a.epsilon < 0 or a.epsilon_min < 0 or a.epsilon_min > a.epsilon:
        raise SystemExit('require 0 <= epsilon-min <= epsilon')
    if a.steps <= 0 or a.batch_size <= 0 or a.train_batches < 0:
        raise SystemExit('steps, batch-size and train-batches must be positive')
    if a.eval_every <= 0 or a.eval_steps <= 0 or a.eval_batch_size <= 0:
        raise SystemExit('eval-every, eval-steps and eval-batch-size must be positive')
    if a.target_update_every <= 0:
        raise SystemExit('target-update-every must be positive')
    if a.lr <= 0 or not 0 < a.discount <= 1:
        raise SystemExit('require lr > 0 and 0 < discount <= 1')
    if a.reward_mode in ('s1_v2', 's2_v2', 's4a_tetris_v2') and a.state_size < 8:
        # The height-danger term reads max_height at index 4, which only exists
        # in the 8D vector. Failing loudly beats silently dropping the term.
        raise SystemExit(
            f"--reward-mode {a.reward_mode} needs --state-size >=8 "
            "(its height-danger shaping reads max_height from the state); "
            "use s0_v2 for 4D")

    import mlx.core as mx
    from src.ai.mlx_model import MLXValueModel
    from tetris_mlx.engine import MLXBatchEngine
    from tetris_mlx.rollout import MLXRollout
    from tetris_mlx.replay import ArrayReplay, DeviceReplay

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    bag_stream = SevenBagStream(rng, a.batch_size)
    # Validated at load time: a dimension or feature-contract mismatch must
    # stop the run rather than train silently on reinterpreted inputs.
    model = MLXValueModel.from_npz(
        a.weights, expect_state_size=a.state_size,
        expect_feature_version=FEATURE_VERSION[int(a.state_size)])
    target = MLXValueModel(model.get_weights())
    engine = MLXBatchEngine(a.batch_size,
                             metal_threadgroup_size=a.metal_threadgroup_size,
                             feature_size=min(20, a.state_size))
    rollout = MLXRollout(engine, model, a.batch_size, state_size=a.state_size,
                         eval_interval=a.eval_interval, epsilon=a.epsilon,
                         discount=a.discount, reward_mode=a.reward_mode)
    eval_engine = MLXBatchEngine(a.eval_batch_size,
                                 metal_threadgroup_size=a.metal_threadgroup_size,
                                 feature_size=min(20, a.state_size))
    eval_bag_stream = SevenBagStream(
        np.random.default_rng(a.eval_seed), a.eval_batch_size)
    eval_piece_stream = eval_bag_stream.next(
        a.eval_steps + 7 if a.state_size > 20 else a.eval_steps)
    eval_rollout = MLXRollout(
        eval_engine, model, a.eval_batch_size, state_size=a.state_size,
        eval_interval=32, epsilon=0.0, reward_mode=a.reward_mode)
    eval_metrics = evaluate_greedy(
        model, eval_engine, eval_piece_stream, a.state_size, mx,
        rollout=eval_rollout, reward_mode=a.reward_mode)
    best_eval_metric = build_selection_metric(eval_metrics, selection_objective)
    best_weights = model.get_weights()
    # Write the baseline first so an unproductive run can never leave behind a
    # checkpoint worse than the model it started from.
    model.save_npz(
        a.output,
        checkpoint_metadata(
            a,
            eval_metrics=eval_metrics,
            selection_value=best_eval_metric,
            selection_objective=selection_objective,
        ),
    )
    def new_replay():
        return (DeviceReplay(a.replay_size, a.state_size, mx)
                if a.device_replay else ArrayReplay(a.replay_size, a.state_size))

    replay = new_replay()
    pieces = 0
    episode_rewards = []
    episode_pieces = []
    episode_lines = []
    episode_tetrises = []
    episode_scores = []
    best_reward_per_piece = float('-inf')
    # Running reward-component totals since the last log line (v2 modes only).
    component_acc = None

    print(f'piece_mode={a.piece_mode} device_pieces={a.device_pieces} '
          f'batch={a.batch_size} steps={a.steps} reward_mode={a.reward_mode} '
          f'lr={a.lr} discount={a.discount}', flush=True)
    print(f'baseline {format_eval(eval_metrics)}\n'
          f'  {format_selection_metric(best_eval_metric, selection_objective)}',
          flush=True)

    started = time.perf_counter()
    for outer in range(a.outer):
        if a.epsilon_decay_outer > 0:
            decay_progress = min(1.0, outer / float(a.epsilon_decay_outer))
            current_epsilon = (a.epsilon +
                               (a.epsilon_min - a.epsilon) * decay_progress)
        else:
            current_epsilon = a.epsilon
        rollout.epsilon = max(a.epsilon_min, float(current_epsilon))
        # Every outer block is one fresh episode per environment. A terminal
        # environment remains done for the rest of this block, so survival
        # rates cannot be inflated by automatic post-death resets.
        boards = mx.zeros((a.batch_size, 20, 10), dtype=mx.int32)
        prev = np.zeros((a.batch_size, a.state_size), dtype=np.float32)
        if a.state_size > 20:
            from tetris_mlx.context import compute_lookahead_context
            raw_pieces = bag_stream.next(a.steps + 7)
            ctx_np = compute_lookahead_context(raw_pieces, steps=a.steps)
            piece_ids = raw_pieces[:a.steps]
            ctx_stream = mx.array(ctx_np, dtype=mx.float32)
            if a.device_pieces:
                piece_ids = mx.array(piece_ids, dtype=mx.int32)
        elif a.piece_mode == '7bag':
            ctx_stream = None
            # Keep one continuous bag stream per environment.  Even when
            # --device-pieces is requested, correctness takes precedence:
            # MLX randint would silently switch training back to a uniform
            # distribution, so the exact 7-bag stream is uploaded as a block.
            piece_ids = bag_stream.next(a.steps)
            if a.device_pieces:
                piece_ids = mx.array(piece_ids, dtype=mx.int32)
        elif a.device_pieces:
            ctx_stream = None
            # Uniform sampling is retained only as an explicit diagnostic
            # control via --piece-mode uniform.
            piece_ids = mx.random.randint(0, 7, shape=(a.steps, a.batch_size),
                                          dtype=mx.int32)
        else:
            ctx_stream = None
            piece_ids = rng.integers(0, 7, size=(a.steps, a.batch_size), dtype=np.int32)
        if a.device_replay:
            boards, st, nst, rewards, dones, masks, placed, lines, prev, _, _ = rollout.run_device(
                boards, piece_ids, initial_states=prev, context_stream=ctx_stream)
            replay.add_batch(st, nst, rewards, dones, mask=masks)
            # Reduce long trajectories on-device; only B scalars per metric
            # cross back to the host for logging.
            block_rewards = mx.sum(rewards, axis=0)
            block_pieces = mx.sum(placed.astype(mx.float32), axis=0)
            block_lines = mx.sum(lines.astype(mx.float32), axis=0)
            block_tetrises = mx.sum(
                (lines == 4).astype(mx.float32), axis=0)
            block_scores = mx.sum(
                placed.astype(mx.float32) + (lines.astype(mx.float32) ** 2) * 10.0,
                axis=0)
            block_components = reward_component_sums(
                a.reward_mode, mx, placed, lines, rewards, dones)
            # One device-only synchronization per block caps lazy graph depth;
            # no board or replay field is copied to NumPy here.
            replay.sync(boards, prev)
        else:
            boards, st, nst, rewards, dones, masks, placed, lines, prev = rollout.run(
                boards, piece_ids, initial_states=prev, rng=rng,
                return_device_boards=True, context_stream=ctx_stream)
            replay.add_batch(st, nst, rewards, dones, mask=masks)
            block_rewards = np.sum(rewards, axis=0)
            block_pieces = np.sum(placed, axis=0)
            block_lines = np.sum(lines, axis=0)
            block_tetrises = np.sum(lines == 4, axis=0)
            block_scores = np.sum(
                placed.astype(np.float32) + (lines.astype(np.float32) ** 2) * 10.0,
                axis=0)
            block_components = reward_component_sums(
                a.reward_mode, np, np.asarray(placed), np.asarray(lines),
                np.asarray(rewards), np.asarray(dones))

        if a.device_replay:
            # Materialize only the B episode aggregates. The replay tensors
            # remain on-device; this sync keeps the progress counters exact.
            mx.eval(block_rewards, block_pieces, block_lines, block_tetrises,
                    block_scores)
            rewards_np = np.asarray(block_rewards, dtype=np.float32)
            pieces_np = np.asarray(block_pieces, dtype=np.float32)
            lines_np = np.asarray(block_lines, dtype=np.float32)
            tetrises_np = np.asarray(block_tetrises, dtype=np.float32)
            scores_np = np.asarray(block_scores, dtype=np.float32)
        else:
            rewards_np = np.asarray(block_rewards, dtype=np.float32)
            pieces_np = np.asarray(block_pieces, dtype=np.float32)
            lines_np = np.asarray(block_lines, dtype=np.float32)
            tetrises_np = np.asarray(block_tetrises, dtype=np.float32)
            scores_np = np.asarray(block_scores, dtype=np.float32)
        pieces += int(np.sum(pieces_np))
        episode_rewards.extend(rewards_np.tolist())
        episode_pieces.extend(pieces_np.astype(np.int32).tolist())
        episode_lines.extend(lines_np.tolist())
        episode_tetrises.extend(tetrises_np.tolist())
        episode_scores.extend(scores_np.tolist())
        if block_components is not None:
            if component_acc is None:
                component_acc = dict(block_components)
            else:
                for key, value in block_components.items():
                    component_acc[key] += value

        should_log = ((outer + 1) % max(1, a.log_every) == 0 or
                      outer + 1 == a.outer)

        if replay.size >= a.train_batch_size and a.train_batches > 0:
            pending_losses = []
            sampled = []
            for _ in range(a.train_batches):
                states, next_states, rs, ds = (replay.sample(a.train_batch_size)
                                               if a.device_replay else
                                               replay.sample(a.train_batch_size, rng))
                sampled.append((states, next_states, rs, ds))
            if a.no_batched_targets:
                target_batches = []
                for states, next_states, rs, ds in sampled:
                    next_mx = (next_states if a.device_replay else
                               mx.array(next_states, dtype=mx.float32))
                    nq = target.values_mlx(next_mx)
                    rs_mx = (rs if a.device_replay else
                             mx.array(rs, dtype=mx.float32))
                    ds_mx = (ds.astype(mx.float32) if a.device_replay else
                             mx.array(ds, dtype=mx.float32))
                    target_batches.append((states, mx.where(
                        ds_mx > 0, rs_mx, rs_mx + a.discount * nq)))
            else:
                # Target weights are frozen for the whole optimizer group, so
                # one flattened inference is mathematically identical to N
                # separate calls and removes N-1 MLP launch overheads.
                next_all = mx.concatenate([
                    x[1] if a.device_replay else mx.array(x[1], dtype=mx.float32)
                    for x in sampled], axis=0)
                nq_all = target.values_mlx(next_all)
                target_batches = []
                offset = 0
                for states, next_states, rs, ds in sampled:
                    n = int(next_states.shape[0])
                    nq = nq_all[offset:offset + n]
                    offset += n
                    rs_mx = (rs if a.device_replay else
                             mx.array(rs, dtype=mx.float32))
                    ds_mx = (ds.astype(mx.float32) if a.device_replay else
                             mx.array(ds, dtype=mx.float32))
                    target_batches.append((states, mx.where(
                        ds_mx > 0, rs_mx, rs_mx + a.discount * nq)))
            for states, target_values in target_batches:
                if a.sync_each_update:
                    model.train_batch(
                        states if a.device_replay else mx.array(states, dtype=mx.float32),
                        target_values, learning_rate=a.lr)
                else:
                    pending_losses.append(model.train_batch_async(
                        states if a.device_replay else mx.array(states, dtype=mx.float32),
                        target_values, learning_rate=a.lr))
            if pending_losses:
                model.sync_train_state(*pending_losses)
            if (outer + 1) % a.target_update_every == 0:
                if a.device_replay:
                    target.set_weights_device(model.get_weights_device())
                else:
                    target.set_weights(model.get_weights())

        eval_text = None
        if (outer + 1) % a.eval_every == 0 or outer + 1 == a.outer:
            current_eval_stream = (
                eval_bag_stream.next(a.eval_steps + 7 if a.state_size > 20 else a.eval_steps)
                if a.eval_random_stream
                else eval_piece_stream
            )
            eval_metrics = evaluate_greedy(
                model, eval_engine, current_eval_stream, a.state_size, mx,
                rollout=eval_rollout, reward_mode=a.reward_mode)
            candidate_metric = build_selection_metric(eval_metrics,
                                                      selection_objective)
            improved = candidate_metric > best_eval_metric
            if improved:
                best_eval_metric = candidate_metric
                best_weights = model.get_weights()
                model.save_npz(
                    a.output,
                    checkpoint_metadata(
                        a,
                        eval_metrics=eval_metrics,
                        selection_value=best_eval_metric,
                        selection_objective=selection_objective,
                    ),
                )
                eval_text = ('eval=IMPROVED\n  ' +
                             format_selection_metric(candidate_metric,
                                                     selection_objective) + '\n  ' +
                             format_eval(eval_metrics).replace('\n', '\n  '))
            else:
                eval_text = ('eval=REGRESSED_OR_TIED\n  ' +
                             format_selection_metric(candidate_metric,
                                                     selection_objective) + '\n  ' +
                             format_eval(eval_metrics).replace('\n', '\n  '))
                if a.rollback_on_regression:
                    model.set_weights(best_weights)
                    target.set_weights(best_weights)
                    replay = new_replay()
                    eval_text += ' rollback=best'
        if should_log:
            recent_rewards = np.asarray(episode_rewards[-a.batch_size:], dtype=np.float32)
            recent_pieces = np.asarray(episode_pieces[-a.batch_size:], dtype=np.float32)
            avg_reward = float(np.mean(recent_rewards))
            avg_per_piece = float(np.sum(recent_rewards) /
                                  max(np.sum(recent_pieces), 1.0))
            survival_fields = []
            for threshold in SURVIVAL_THRESHOLDS:
                if threshold <= a.steps:
                    rate = float(np.mean(recent_pieces >= threshold) * 100.0)
                    survival_fields.append(f'survival_{threshold}_rate={rate:.1f}%')
                else:
                    survival_fields.append(f'survival_{threshold}_rate=N/A')
            recent_lines = np.asarray(episode_lines[-a.batch_size:], dtype=np.float32)
            recent_tetrises = np.asarray(episode_tetrises[-a.batch_size:], dtype=np.float32)
            recent_scores = np.asarray(episode_scores[-a.batch_size:], dtype=np.float32)
            avg_lines_per_piece = float(np.sum(recent_lines) /
                                        max(np.sum(recent_pieces), 1.0))
            avg_tetrises = float(np.mean(recent_tetrises))
            avg_score = float(np.mean(recent_scores))
            progress = 'up' if avg_per_piece > best_reward_per_piece else 'same/down'
            if avg_per_piece > best_reward_per_piece:
                best_reward_per_piece = avg_per_piece
            survival_text = '\n'.join(f'    {field}' for field in survival_fields)
            component_text = ''
            if component_acc is not None:
                placements = max(component_acc['placements'], 1.0)
                fields = [
                    f'    reward_{name}={component_acc[name]:.1f} '
                    f'(per_piece={component_acc[name] / placements:+.4f})'
                    for name in ('survival', 'lines', 'shaping', 'terminal')
                ]
                fields.append(f"    reward_total={component_acc['total']:.1f}")
                component_text = ('  reward_components '
                                  f'(since last log, mode={a.reward_mode}):\n'
                                  + '\n'.join(fields) + '\n')
            print(
                f'outer={outer+1}/{a.outer}\n'
                f'episodes={len(episode_rewards)}\n'
                f'avg_reward={avg_reward:.1f}\n'
                f'avg_reward_per_piece={avg_per_piece:.3f}\n'
                f'avg_lines_per_piece={avg_lines_per_piece:.4f}\n'
                f'avg_tetrises={avg_tetrises:.2f}\n'
                f'avg_score_equiv={avg_score:.1f}\n'
                f'epsilon={rollout.epsilon:.6f}\n'
                f'  survival:\n'
                f'{survival_text}\n'
                f'{component_text}'
                f'  sampling_trend={progress}\n'
                f'  best_exploratory_reward_per_piece={best_reward_per_piece:.3f}\n'
                f'  replay={replay.size}\n'
                f'  pieces={pieces}\n'
                f'  pieces_per_sec={pieces/max(time.perf_counter()-started, 1e-6):.1f}'
                + (f'\n  {eval_text}' if eval_text else ''),
                flush=True)
            # Components are reported per logging interval, not cumulatively.
            component_acc = None

    # The output path was initialized with the baseline and updated only by
    # fixed-sequence greedy evaluations. Never replace it with an unverified
    # final training policy.
    print(f'saved_best={a.output}\n'
          f'  {format_selection_metric(best_eval_metric, selection_objective)}',
          flush=True)


if __name__ == '__main__':
    main()
