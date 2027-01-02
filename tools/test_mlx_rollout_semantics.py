"""Regression tests for MLX rollout policy liveness and transition semantics.

The first three checks guard a silent failure mode: ``mx.compile`` captures
closed-over arrays and Python scalars as graph constants, so a rollout that
reads ``self.model.weights`` or ``self.epsilon`` from its closure keeps acting
on the trace-time policy and ignores every gradient update. That makes training
a no-op while the logs still look healthy, so these must stay enforced.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WEIGHTS = '/tmp/sample_weights.npz'
PHASE_A_TABLE = np.array([1.0, 2.0, 4.0, 8.0, 21.0], dtype=np.float32)


def _rollout(mx, weights, batch, epsilon, state_size=4):
    from src.ai.mlx_model import MLXValueModel
    from tetris_mlx.engine import MLXBatchEngine
    from tetris_mlx.rollout import MLXRollout
    model = MLXValueModel(weights) if isinstance(weights, list) else \
        MLXValueModel.from_npz(weights)
    engine = MLXBatchEngine(batch)
    return model, MLXRollout(engine, model, batch, state_size=state_size,
                             eval_interval=32, epsilon=epsilon)


def _run(mx, rollout, stream, batch):
    out = rollout.run_device(mx.zeros((batch, 20, 10), dtype=mx.int32), stream)
    _, states, next_states, rewards, dones, masks, placed, lines = out[:8]
    mx.eval(states, next_states, rewards, dones, masks, placed, lines)
    return {
        'states': np.asarray(states, np.float32),
        'rewards': np.asarray(rewards, np.float32),
        'dones': np.asarray(dones, np.bool_),
        'masks': np.asarray(masks, np.bool_),
        'placed': np.asarray(placed, np.bool_),
        'lines': np.asarray(lines, np.int32),
    }


def main():
    import mlx.core as mx
    from tools.train_mlx_probe import SevenBagStream

    batch, steps = 32, 200
    stream = SevenBagStream(np.random.default_rng(7), batch).next(steps)
    failures = []

    def check(name, ok, detail=''):
        print(f"{'PASS' if ok else 'FAIL'} {name}{f' — {detail}' if detail else ''}")
        if not ok:
            failures.append(name)

    # 1. A weight update must change behaviour on an already-compiled rollout.
    model, rollout = _rollout(mx, WEIGHTS, batch, 0.0)
    trained = _run(mx, rollout, stream, batch)['placed'].sum(axis=0).mean()
    model.set_weights([np.zeros_like(w) for w in model.get_weights()])
    zeroed = _run(mx, rollout, stream, batch)['placed'].sum(axis=0).mean()
    check('weights are live inside compiled rollout', trained != zeroed,
          f'sample={trained:.2f} zeroed={zeroed:.2f}')

    # 2. Epsilon must be a traced value, not a trace-time constant.
    model, rollout = _rollout(mx, WEIGHTS, batch, 0.0)
    greedy = _run(mx, rollout, stream, batch)['placed'].sum(axis=0).mean()
    rollout.epsilon = 1.0
    explore = _run(mx, rollout, stream, batch)['placed'].sum(axis=0).mean()
    check('epsilon is live inside compiled rollout', greedy != explore,
          f'eps0={greedy:.2f} eps1={explore:.2f}')

    # 3. Exploration noise must differ between successive blocks.
    _, rollout = _rollout(mx, WEIGHTS, batch, 1.0)
    first = _run(mx, rollout, stream, batch)['placed'].sum(axis=0).mean()
    second = _run(mx, rollout, stream, batch)['placed'].sum(axis=0).mean()
    check('rng advances between compiled blocks', first != second,
          f'block1={first:.2f} block2={second:.2f}')

    # 4-7. Transition bookkeeping on a run that actually contains deaths.
    _, rollout = _rollout(mx, WEIGHTS, batch, 0.30)
    out = _run(mx, rollout, stream, batch)
    masks, dones, placed, lines = (out['masks'], out['dones'],
                                   out['placed'], out['lines'])

    check('initial zero state is never a replay transition',
          not masks[0].any(), f'{int(masks[0].sum())} masked-in at t=0')

    terminals_per_env = dones.sum(axis=0)
    check('terminal is emitted at most once per environment',
          bool((terminals_per_env <= 1).all()),
          f'max={int(terminals_per_env.max())}')

    died = np.where(terminals_per_env == 1)[0]
    leaked = [int(e) for e in died
              if placed[int(np.argmax(dones[:, e])):, e].any()]
    check('no placement occurs after death (no silent auto-reset)',
          not leaked, f'{len(died)} deaths, leaked={leaked[:5]}')

    live = placed & masks
    expected = PHASE_A_TABLE[lines[live]]
    check('phaseA reward table is applied to placements',
          bool(np.array_equal(out['rewards'][live], expected)),
          f'{int(live.sum())} placements checked')

    dead_reward = out['rewards'][dones]
    check('phaseA terminal reward is 0 (no -75/-100 penalty)',
          bool(np.all(dead_reward == 0.0)),
          f'{len(dead_reward)} terminals')

    print(f"\n{'ALL PASS' if not failures else 'FAILURES: ' + ', '.join(failures)}")
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
