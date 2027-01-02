"""Vectorized host replay buffer for MLX rollouts."""

from __future__ import annotations

import numpy as np


class ArrayReplay:
    def __init__(self, capacity: int, state_size: int):
        self.capacity = int(capacity)
        self.state_size = int(state_size)
        self.states = np.empty((self.capacity, state_size), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.rewards = np.empty((self.capacity,), dtype=np.float32)
        self.dones = np.empty((self.capacity,), dtype=np.bool_)
        self.cursor = 0
        self.size = 0

    def add_batch(self, states, next_states, rewards, dones, mask=None):
        states = np.asarray(states, dtype=np.float32).reshape((-1, self.state_size))
        next_states = np.asarray(next_states, dtype=np.float32).reshape(states.shape)
        rewards = np.asarray(rewards, dtype=np.float32).reshape((-1,))
        dones = np.asarray(dones, dtype=np.bool_).reshape((-1,))
        if mask is not None:
            mask = np.asarray(mask, dtype=np.bool_).reshape((-1,))
            states, next_states = states[mask], next_states[mask]
            rewards, dones = rewards[mask], dones[mask]
        n = len(states)
        if n >= self.capacity:
            states, next_states = states[-self.capacity:], next_states[-self.capacity:]
            rewards, dones = rewards[-self.capacity:], dones[-self.capacity:]
            n = self.capacity
        end = self.cursor + n
        if end <= self.capacity:
            sl = slice(self.cursor, end)
            self.states[sl], self.next_states[sl] = states, next_states
            self.rewards[sl], self.dones[sl] = rewards, dones
        else:
            first = self.capacity - self.cursor
            self.states[self.cursor:] = states[:first]
            self.next_states[self.cursor:] = next_states[:first]
            self.rewards[self.cursor:] = rewards[:first]
            self.dones[self.cursor:] = dones[:first]
            self.states[:n-first] = states[first:]
            self.next_states[:n-first] = next_states[first:]
            self.rewards[:n-first] = rewards[first:]
            self.dones[:n-first] = dones[first:]
        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int, rng):
        idx = rng.integers(0, self.size, size=int(batch_size))
        return self.states[idx], self.next_states[idx], self.rewards[idx], self.dones[idx]


class DeviceReplay:
    """Fixed-capacity replay storage that never leaves the MLX device."""

    def __init__(self, capacity: int, state_size: int, mx):
        self.capacity = int(capacity)
        self.state_size = int(state_size)
        self.mx = mx
        self.states = mx.zeros((self.capacity, state_size), dtype=mx.float32)
        self.next_states = mx.zeros_like(self.states)
        self.rewards = mx.zeros((self.capacity,), dtype=mx.float32)
        self.dones = mx.zeros((self.capacity,), dtype=mx.bool_)
        self.cursor = 0
        self.size = 0

    def add_batch(self, states, next_states, rewards, dones, mask=None):
        mx = self.mx
        states = mx.array(states, dtype=mx.float32).reshape((-1, self.state_size))
        next_states = mx.array(next_states, dtype=mx.float32).reshape(states.shape)
        rewards = mx.array(rewards, dtype=mx.float32).reshape((-1,))
        dones = mx.array(dones, dtype=mx.bool_).reshape((-1,))
        if mask is not None:
            # Compact only real state transitions. The index count is the
            # sole host sync here; tensors remain on Metal for the ring write.
            mask = mx.array(mask, dtype=mx.bool_).reshape((-1,))
            count_device = mx.sum(mask.astype(mx.int32))
            mx.eval(count_device)
            count = int(np.asarray(count_device))
            if count <= 0:
                return
            order = mx.argsort(mask.astype(mx.int32))
            idx = order[-count:]
            states = mx.take(states, idx, axis=0)
            next_states = mx.take(next_states, idx, axis=0)
            rewards = mx.take(rewards, idx, axis=0)
            dones = mx.take(dones, idx, axis=0)
        n = min(int(states.shape[0]), self.capacity)
        input_n = int(states.shape[0])
        if input_n > n:
            states, next_states = states[-n:], next_states[-n:]
            rewards, dones = rewards[-n:], dones[-n:]
        # The common high-throughput case is a block at least as large as the
        # ring. Every slot is overwritten, so replacing the buffers directly
        # avoids four scatter graphs and keeps the ring cursor semantics.
        if input_n >= self.capacity:
            self.states = states[-self.capacity:]
            self.next_states = next_states[-self.capacity:]
            self.rewards = rewards[-self.capacity:]
            self.dones = dones[-self.capacity:]
            self.cursor = (self.cursor + input_n) % self.capacity
            self.size = self.capacity
            return
        idx = (mx.arange(n, dtype=mx.int32) + self.cursor) % self.capacity
        self.states = mx.put_along_axis(
            self.states, idx[:, None], states[:n], axis=0)
        self.next_states = mx.put_along_axis(
            self.next_states, idx[:, None], next_states[:n], axis=0)
        self.rewards = mx.put_along_axis(
            self.rewards, idx, rewards[:n], axis=0)
        self.dones = mx.put_along_axis(
            self.dones, idx, dones[:n], axis=0)
        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int):
        if self.size <= 0:
            raise ValueError('cannot sample an empty replay buffer')
        mx = self.mx
        idx = mx.random.randint(0, self.size, shape=(int(batch_size),), dtype=mx.int32)
        return (mx.take(self.states, idx, axis=0),
                mx.take(self.next_states, idx, axis=0),
                mx.take(self.rewards, idx, axis=0),
                mx.take(self.dones, idx, axis=0))

    def sync(self, *extra):
        """Materialize the ring arrays to cap MLX's lazy graph depth.

        This is a device-only synchronization: buffers stay on Metal and no
        NumPy conversion occurs. It is needed once per rollout block because
        immutable ``put_along_axis`` writes otherwise form a graph spanning
        every outer loop.
        """
        self.mx.eval(self.states, self.next_states, self.rewards,
                     self.dones, *(x for x in extra if x is not None))
