"""Dual-Track Elite Replay Buffer for MLX Reinforcement Learning.

Architecture:
  1. Normal Buffer (FIFO, ~75% capacity): maintains data freshness and general
     stacking / board-clearing policies across all environments.
  2. Elite Buffer (High-value priority store, ~25% capacity): strictly stores
     high-value transitions (rewards >= elite_threshold, such as Tetrises,
     Hold-I strikes, emergency high-altitude defusals).
  3. Stratified Mixed Sampling:
     Every sampled training batch (e.g. 256) draws a fixed proportion (e.g. 25%)
     from the Elite buffer and the remainder (75%) from the Normal buffer.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np


class CircularBuffer:
    """Fast preallocated circular buffer for transition tuples."""

    def __init__(self, capacity: int, state_size: int):
        self.capacity = int(capacity)
        self.state_size = int(state_size)
        self.states = np.zeros((self.capacity, self.state_size), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_size), dtype=np.float32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s: np.ndarray, ns: np.ndarray, r: float, d: bool):
        self.states[self.ptr] = s
        self.next_states[self.ptr] = ns
        self.rewards[self.ptr] = r
        self.dones[self.ptr] = 1.0 if d else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def add_batch(self, s: np.ndarray, ns: np.ndarray, r: np.ndarray, d: np.ndarray):
        n = len(r)
        if n == 0:
            return
        if self.ptr + n <= self.capacity:
            self.states[self.ptr:self.ptr + n] = s
            self.next_states[self.ptr:self.ptr + n] = ns
            self.rewards[self.ptr:self.ptr + n] = r
            self.dones[self.ptr:self.ptr + n] = d
            self.ptr = (self.ptr + n) % self.capacity
        else:
            first = self.capacity - self.ptr
            second = n - first
            self.states[self.ptr:self.capacity] = s[:first]
            self.next_states[self.ptr:self.capacity] = ns[:first]
            self.rewards[self.ptr:self.capacity] = r[:first]
            self.dones[self.ptr:self.capacity] = d[:first]

            self.states[0:second] = s[first:]
            self.next_states[0:second] = ns[first:]
            self.rewards[0:second] = r[first:]
            self.dones[0:second] = d[first:]
            self.ptr = second

        self.size = min(self.capacity, self.size + n)

    def sample_indices(self, k: int, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.size, size=k)


class DualEliteReplay:
    """Manages separate Normal (fresh) and Elite (high-reward) transition buffers."""

    def __init__(self, normal_capacity: int = 48000, elite_capacity: int = 16000,
                 state_size: int = 62, elite_threshold: float = 18.0):
        self.state_size = int(state_size)
        self.elite_threshold = float(elite_threshold)
        self.normal = CircularBuffer(normal_capacity, state_size)
        self.elite = CircularBuffer(elite_capacity, state_size)

    def add_transition(self, s: np.ndarray, ns: np.ndarray, r: float, d: bool):
        if r >= self.elite_threshold:
            self.elite.add(s, ns, r, d)
        else:
            self.normal.add(s, ns, r, d)

    def add_batch(self, s: np.ndarray, ns: np.ndarray, r: np.ndarray, d: np.ndarray, force_elite: bool = False):
        """Vectorized routing: split batch into elite vs normal based on threshold."""
        if len(r) == 0:
            return
        s = np.asarray(s, dtype=np.float32)
        ns = np.asarray(ns, dtype=np.float32)
        r = np.asarray(r, dtype=np.float32)
        d = np.asarray(d, dtype=np.float32)

        if force_elite:
            self.elite.add_batch(s, ns, r, d)
            return

        is_elite = r >= self.elite_threshold
        is_normal = ~is_elite

        if np.any(is_elite):
            self.elite.add_batch(s[is_elite], ns[is_elite], r[is_elite], d[is_elite])
        if np.any(is_normal):
            self.normal.add_batch(s[is_normal], ns[is_normal], r[is_normal], d[is_normal])

    def sample_stratified(self, batch_size: int = 256, elite_ratio: float = 0.25,
                          rng: np.random.Generator | None = None, **kwargs):
        """Sample a stratified batch with a guaranteed percentage of elite memories."""
        if rng is None:
            rng = np.random.default_rng()

        wanted_elite = int(round(batch_size * elite_ratio))
        wanted_normal = batch_size - wanted_elite

        # If elite buffer is still warming up, fallback smoothly
        # Require at least 32 distinct elite samples to avoid overfitting early samples
        if self.elite.size >= 32:
            actual_elite = min(wanted_elite, self.elite.size)
        else:
            actual_elite = 0
        actual_normal = batch_size - actual_elite

        # Sample from normal
        idx_normal = self.normal.sample_indices(actual_normal, rng)
        s_norm = self.normal.states[idx_normal]
        ns_norm = self.normal.next_states[idx_normal]
        r_norm = self.normal.rewards[idx_normal]
        d_norm = self.normal.dones[idx_normal]

        if actual_elite > 0:
            idx_elite = self.elite.sample_indices(actual_elite, rng)
            s_el = self.elite.states[idx_elite]
            ns_el = self.elite.next_states[idx_elite]
            r_el = self.elite.rewards[idx_elite]
            d_el = self.elite.dones[idx_elite]

            s_all = np.concatenate([s_norm, s_el], axis=0)
            ns_all = np.concatenate([ns_norm, ns_el], axis=0)
            r_all = np.concatenate([r_norm, r_el], axis=0)
            d_all = np.concatenate([d_norm, d_el], axis=0)
        else:
            s_all = s_norm
            ns_all = ns_norm
            r_all = r_norm
            d_all = d_norm

        return (
            mx.array(s_all, dtype=mx.float32),
            mx.array(ns_all, dtype=mx.float32),
            mx.array(r_all, dtype=mx.float32),
            mx.array(d_all, dtype=mx.float32),
        )

    @property
    def total_size(self) -> int:
        return self.normal.size + self.elite.size

    @property
    def elite_size(self) -> int:
        return self.elite.size

    @property
    def elite_capacity(self) -> int:
        return self.elite.capacity

    @property
    def normal_size(self) -> int:
        return self.normal.size

    @property
    def normal_capacity(self) -> int:
        return self.normal.capacity


class TriEliteReplay:
    """Three-tier Stratified Elite Replay Buffer for S9 Battle Training.

    Architecture:
      1. Normal Buffer (~50% batch): maintains general stacking, survival, and transition dynamics.
      2. Attack Elite Buffer (~25% batch): stores massive offensive bursts (rewards >= 18.0, PC, Tetris, KO).
      3. Dredge & Defense Elite Buffer (~25% batch): stores successful garbage dredging, hole uncovering,
         and high-pressure garbage offsetting defusals.
    """

    def __init__(self, normal_capacity: int = 32000, attack_capacity: int = 10000,
                 dredge_capacity: int = 10000, state_size: int = 78,
                 attack_threshold: float = 18.0):
        self.state_size = int(state_size)
        self.attack_threshold = float(attack_threshold)
        self.normal = CircularBuffer(normal_capacity, state_size)
        self.attack_elite = CircularBuffer(attack_capacity, state_size)
        self.dredge_elite = CircularBuffer(dredge_capacity, state_size)

    def add_batch(self, s: np.ndarray, ns: np.ndarray, r: np.ndarray, d: np.ndarray,
                  is_dredge_or_defense: np.ndarray | None = None):
        """Vectorized tripartite routing based on attack power vs defense/dredge achievement."""
        if len(r) == 0:
            return
        s = np.asarray(s, dtype=np.float32)
        ns = np.asarray(ns, dtype=np.float32)
        r = np.asarray(r, dtype=np.float32)
        d = np.asarray(d, dtype=np.float32)

        if is_dredge_or_defense is not None:
            is_dredge = np.asarray(is_dredge_or_defense, dtype=bool)
        else:
            is_dredge = np.zeros(len(r), dtype=bool)

        is_attack = (r >= self.attack_threshold) & (~is_dredge)
        is_normal = (~is_attack) & (~is_dredge)

        if np.any(is_dredge):
            self.dredge_elite.add_batch(s[is_dredge], ns[is_dredge], r[is_dredge], d[is_dredge])
        if np.any(is_attack):
            self.attack_elite.add_batch(s[is_attack], ns[is_attack], r[is_attack], d[is_attack])
        if np.any(is_normal):
            self.normal.add_batch(s[is_normal], ns[is_normal], r[is_normal], d[is_normal])

    def sample_stratified(self, batch_size: int = 128, attack_ratio: float = 0.25,
                          dredge_ratio: float = 0.25, elite_ratio: float | None = None,
                          rng: np.random.Generator | None = None, **kwargs):
        """Sample a 3-way stratified batch (e.g. 50% normal, 25% attack, 25% dredge)."""
        if rng is None:
            rng = np.random.default_rng()

        if elite_ratio is not None:
            attack_ratio = elite_ratio

        wanted_attack = int(round(batch_size * attack_ratio))
        wanted_dredge = int(round(batch_size * dredge_ratio))

        actual_attack = min(wanted_attack, self.attack_elite.size) if self.attack_elite.size >= 16 else 0
        actual_dredge = min(wanted_dredge, self.dredge_elite.size) if self.dredge_elite.size >= 16 else 0
        actual_normal = batch_size - actual_attack - actual_dredge

        idx_norm = self.normal.sample_indices(actual_normal, rng)
        s_parts = [self.normal.states[idx_norm]]
        ns_parts = [self.normal.next_states[idx_norm]]
        r_parts = [self.normal.rewards[idx_norm]]
        d_parts = [self.normal.dones[idx_norm]]

        if actual_attack > 0:
            idx_atk = self.attack_elite.sample_indices(actual_attack, rng)
            s_parts.append(self.attack_elite.states[idx_atk])
            ns_parts.append(self.attack_elite.next_states[idx_atk])
            r_parts.append(self.attack_elite.rewards[idx_atk])
            d_parts.append(self.attack_elite.dones[idx_atk])

        if actual_dredge > 0:
            idx_drg = self.dredge_elite.sample_indices(actual_dredge, rng)
            s_parts.append(self.dredge_elite.states[idx_drg])
            ns_parts.append(self.dredge_elite.next_states[idx_drg])
            r_parts.append(self.dredge_elite.rewards[idx_drg])
            d_parts.append(self.dredge_elite.dones[idx_drg])

        s_all = np.concatenate(s_parts, axis=0)
        ns_all = np.concatenate(ns_parts, axis=0)
        r_all = np.concatenate(r_parts, axis=0)
        d_all = np.concatenate(d_parts, axis=0)

        return (
            mx.array(s_all, dtype=mx.float32),
            mx.array(ns_all, dtype=mx.float32),
            mx.array(r_all, dtype=mx.float32),
            mx.array(d_all, dtype=mx.float32),
        )

    @property
    def total_size(self) -> int:
        return self.normal.size + self.attack_elite.size + self.dredge_elite.size

    @property
    def elite_size(self) -> int:
        return self.attack_elite.size + self.dredge_elite.size

    @property
    def attack_size(self) -> int:
        return self.attack_elite.size

    @property
    def dredge_size(self) -> int:
        return self.dredge_elite.size

    @property
    def normal_size(self) -> int:
        return self.normal.size


class QuadEliteReplay:
    """Four-tier Stratified Super Replay Buffer for Stage 10 Multi-Task Training.

    Architecture:
      1. Normal Buffer (~25% batch): general transition dynamics and stacking.
      2. Tetris Elite Buffer (~25% batch): pure 9-0 stacking, 4-line Tetrises, Hold-I strikes, and PCs.
      3. Attack Elite Buffer (~25% batch): high battle attacks sent (>= 18.0), B2B streaks, and KO victories.
      4. Dredge & Defense Elite Buffer (~25% batch): clutch garbage offsetting under heavy fire and multi-row dredging.
    """

    def __init__(self, normal_capacity: int = 32000, tetris_capacity: int = 12000,
                 attack_capacity: int = 12000, dredge_capacity: int = 12000,
                 state_size: int = 78):
        self.state_size = int(state_size)
        self.normal = CircularBuffer(normal_capacity, state_size)
        self.tetris_elite = CircularBuffer(tetris_capacity, state_size)
        self.attack_elite = CircularBuffer(attack_capacity, state_size)
        self.dredge_elite = CircularBuffer(dredge_capacity, state_size)

    def add_transition(self, s: np.ndarray, ns: np.ndarray, r: float, d: bool,
                       category: str = 'normal'):
        """Route transition directly to one of the 4 buffers."""
        if category == 'tetris':
            self.tetris_elite.add(s, ns, r, d)
        elif category == 'attack':
            self.attack_elite.add(s, ns, r, d)
        elif category == 'dredge':
            self.dredge_elite.add(s, ns, r, d)
        else:
            self.normal.add(s, ns, r, d)

    def add_batch_categorized(self, s: np.ndarray, ns: np.ndarray, r: np.ndarray, d: np.ndarray,
                              categories: list[str]):
        """Vectorized quadpartite routing by category list."""
        if len(r) == 0:
            return
        s = np.asarray(s, dtype=np.float32)
        ns = np.asarray(ns, dtype=np.float32)
        r = np.asarray(r, dtype=np.float32)
        d = np.asarray(d, dtype=np.float32)
        cats = np.array(categories)

        is_tetris = (cats == 'tetris')
        is_attack = (cats == 'attack')
        is_dredge = (cats == 'dredge')
        is_normal = ~(is_tetris | is_attack | is_dredge)

        if np.any(is_tetris):
            self.tetris_elite.add_batch(s[is_tetris], ns[is_tetris], r[is_tetris], d[is_tetris])
        if np.any(is_attack):
            self.attack_elite.add_batch(s[is_attack], ns[is_attack], r[is_attack], d[is_attack])
        if np.any(is_dredge):
            self.dredge_elite.add_batch(s[is_dredge], ns[is_dredge], r[is_dredge], d[is_dredge])
        if np.any(is_normal):
            self.normal.add_batch(s[is_normal], ns[is_normal], r[is_normal], d[is_normal])

    def sample_stratified(self, batch_size: int = 128, rng: np.random.Generator | None = None, **kwargs):
        """Sample a 4-way balanced batch (25% Normal, 25% Tetris, 25% Attack, 25% Dredge)."""
        if rng is None:
            rng = np.random.default_rng()

        target_each = batch_size // 4

        act_t = min(target_each, self.tetris_elite.size) if self.tetris_elite.size >= 16 else 0
        act_a = min(target_each, self.attack_elite.size) if self.attack_elite.size >= 16 else 0
        act_d = min(target_each, self.dredge_elite.size) if self.dredge_elite.size >= 16 else 0
        act_n = batch_size - act_t - act_a - act_d

        idx_norm = self.normal.sample_indices(act_n, rng)
        s_parts = [self.normal.states[idx_norm]]
        ns_parts = [self.normal.next_states[idx_norm]]
        r_parts = [self.normal.rewards[idx_norm]]
        d_parts = [self.normal.dones[idx_norm]]

        if act_t > 0:
            idx_t = self.tetris_elite.sample_indices(act_t, rng)
            s_parts.append(self.tetris_elite.states[idx_t])
            ns_parts.append(self.tetris_elite.next_states[idx_t])
            r_parts.append(self.tetris_elite.rewards[idx_t])
            d_parts.append(self.tetris_elite.dones[idx_t])

        if act_a > 0:
            idx_a = self.attack_elite.sample_indices(act_a, rng)
            s_parts.append(self.attack_elite.states[idx_a])
            ns_parts.append(self.attack_elite.next_states[idx_a])
            r_parts.append(self.attack_elite.rewards[idx_a])
            d_parts.append(self.attack_elite.dones[idx_a])

        if act_d > 0:
            idx_d = self.dredge_elite.sample_indices(act_d, rng)
            s_parts.append(self.dredge_elite.states[idx_d])
            ns_parts.append(self.dredge_elite.next_states[idx_d])
            r_parts.append(self.dredge_elite.rewards[idx_d])
            d_parts.append(self.dredge_elite.dones[idx_d])

        s_all = np.concatenate(s_parts, axis=0)
        ns_all = np.concatenate(ns_parts, axis=0)
        r_all = np.concatenate(r_parts, axis=0)
        d_all = np.concatenate(d_parts, axis=0)

        return (
            mx.array(s_all, dtype=mx.float32),
            mx.array(ns_all, dtype=mx.float32),
            mx.array(r_all, dtype=mx.float32),
            mx.array(d_all, dtype=mx.float32),
        )

    @property
    def total_size(self) -> int:
        return self.normal.size + self.tetris_elite.size + self.attack_elite.size + self.dredge_elite.size

    @property
    def elite_size(self) -> int:
        return self.tetris_elite.size + self.attack_elite.size + self.dredge_elite.size
