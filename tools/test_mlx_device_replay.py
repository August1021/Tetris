"""Smoke-test MLX device replay writes, wraparound, and sampling."""

from __future__ import annotations

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import mlx.core as mx
    from tetris_mlx.replay import DeviceReplay

    replay = DeviceReplay(capacity=7, state_size=4, mx=mx)
    states = mx.arange(40, dtype=mx.float32).reshape((10, 4))
    next_states = states + 100
    rewards = mx.arange(10, dtype=mx.float32)
    dones = mx.zeros((10,), dtype=mx.bool_)
    replay.add_batch(states, next_states, rewards, dones)
    sampled = replay.sample(32)
    mx.eval(replay.states, replay.next_states, replay.rewards, replay.dones, *sampled)
    stored = np.asarray(replay.states)
    expected = np.asarray(states)[-7:]
    # Ring order starts at cursor; compare as a set of rows, not physical order.
    assert {tuple(x) for x in stored} == {tuple(x) for x in expected}
    assert all(int(x.shape[0]) == 32 for x in sampled)
    print('device_replay_ok size=%d cursor=%d sample=%s' %
          (replay.size, replay.cursor, tuple(x.shape for x in sampled)))


if __name__ == '__main__':
    main()
