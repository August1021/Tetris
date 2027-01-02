"""Low-synchronization MLX rollout for training.

The returned arrays are materialized only once per chunk. This keeps the Metal
queue busy while still providing replay transitions to the host trainer.
"""

from __future__ import annotations

import numpy as np

from src.ai.mlx_model import MLXValueModel


class MLXRollout:
    def __init__(self, engine, model, batch_size, state_size=4,
                 eval_interval=16, epsilon=0.05, discount=0.95,
                 compile_chunks=True, reward_mode='phaseA'):
        self.mx = engine.mx
        self.engine = engine
        self.model = model
        self.batch_size = int(batch_size)
        self.state_size = int(state_size)
        self.eval_interval = max(1, int(eval_interval))
        self.epsilon = float(epsilon)
        self.discount = float(discount)
        self.compile_chunks = bool(compile_chunks)
        if reward_mode not in ('phaseA', 'lines', 'score', 's0_v2', 's1_v2', 's2_v2', 's4a_tetris_v2', 'b2b_classic'):
            raise ValueError(
                "reward_mode must be 'phaseA', 'lines', 'score', "
                "'s0_v2', 's1_v2', 's2_v2', 's4a_tetris_v2' or 'b2b_classic'")
        self.reward_mode = reward_mode
        # v2 modes fold survival into the per-line table, then add bounded
        # potential shaping on device. Constants come from src.ai.rewards so
        # MLX, JAX and the CPU path cannot drift apart.
        if reward_mode in ('s0_v2', 's1_v2', 's2_v2', 's4a_tetris_v2', 'b2b_classic'):
            from src.ai import rewards as R
            if reward_mode == 's0_v2':
                base, table, term = R.S0_SURVIVAL, R.S0_LINES, R.S0_TERMINAL
            elif reward_mode == 's1_v2':
                base, table, term = R.S1_SURVIVAL, R.S1_LINES, R.S1_TERMINAL
            elif reward_mode == 's2_v2':
                base, table, term = R.S2_SURVIVAL, R.S2_LINES, R.S2_TERMINAL
            elif reward_mode == 'b2b_classic':
                base, table, term = R.B2B_CLASSIC_SURVIVAL, R.B2B_CLASSIC_LINES, R.B2B_CLASSIC_TERMINAL
            else:
                base, table, term = R.S4A_SURVIVAL, R.S4A_LINES, R.S4A_TERMINAL
            self.reward_table = self.mx.array(
                [base + v for v in table], dtype=self.mx.float32)
            self.terminal_reward = float(term)
            self.shaping_kind = reward_mode
            self.shaping_clip = float(R.SHAPING_CLIP)
            self.danger_clip = float(R.S1_DANGER_CLIP)
            self.step_clip = float(R.STEP_CLIP)
        else:
            self.reward_table = self.mx.array(
                [1.0, 2.0, 4.0, 8.0, 21.0] if reward_mode == 'phaseA' else
                [0.0, 1.0, 3.0, 7.0, 20.0] if reward_mode == 'lines' else
                [0.0, 100.0, 300.0, 500.0, 800.0], dtype=self.mx.float32)
            self.terminal_reward = (0.0 if reward_mode == 'phaseA' else -75.0)
            self.shaping_kind = None
        self._compiled_chunks = {}

    def _phi(self, state):
        """Board-quality potential, matching rewards.potential_shaping exactly.

        Reads holes / bumpiness / total_height at indices 1..3, which exist in
        both the 4D and 8D vectors.
        """
        return -(0.05 * state[:, 1] + 0.010 * state[:, 2] + 0.005 * state[:, 3])

    def _shaping(self, prev_state, next_state):
        """Bounded potential difference, plus the S1 height-danger term."""
        mx = self.mx
        raw = self.discount * self._phi(next_state) - self._phi(prev_state)
        shaped = mx.clip(raw, -self.shaping_clip, self.shaping_clip)
        # S1 stores max_height normalized at index 4; the board-only 20D
        # contract stores the same field in raw rows. state_size is static, so
        # this choice is resolved at trace time and does not add a graph branch.
        if self.shaping_kind == 's1_v2' and self.state_size >= 5:
            max_h = (next_state[:, 4] * 20.0
                     if self.state_size < 20 else next_state[:, 4])
            # Continuous ramp, matching rewards._height_danger. Deliberately no
            # `max_h < 13` branch: that cliff landed on a float32 boundary and
            # disagreed with the float64 host by the full 0.08.
            danger = -mx.minimum(
                mx.array(self.danger_clip, dtype=mx.float32),
                0.08 * mx.maximum(max_h - 12.0, 0.0))
            shaped = shaped + danger
        elif self.shaping_kind in ('s2_v2', 's4a_tetris_v2') and self.state_size >= 5:
            max_h = (next_state[:, 4] * 20.0
                     if self.state_size < 20 else next_state[:, 4])
            holes = next_state[:, 1]
            top4_danger = -0.10 * mx.maximum(max_h - 16.0, 0.0)
            hole_danger = -mx.minimum(0.20, 0.02 * holes)
            compound = mx.where((max_h >= 13.0) & (holes > 0.0),
                                -0.01 * holes, mx.zeros_like(holes))
            shaped = shaped + top4_danger + hole_danger + compound
        return shaped

    def _device_step(self, boards, prev_state, done, has_prev, piece_ids,
                     weights, epsilon, context=None):
        """One rollout step with no host materialization.

        ``weights`` and ``epsilon`` are traced arguments, never closure
        captures: ``mx.compile`` bakes captured arrays and Python scalars into
        the graph as constants, which would pin this rollout to the policy that
        happened to be live at trace time.
        """
        mx = self.mx
        features, valid, lines, moves, off, landing = self.engine.step_compact(
            boards, piece_ids)
        if context is not None:
            ctx_40 = mx.broadcast_to(context[:, None, :],
                                     (self.batch_size, 40, context.shape[-1]))
            all_features = mx.concatenate([features[:, :, :20], ctx_40], axis=-1)
        else:
            all_features = features
        flat = all_features[:, :, :self.state_size].reshape(
            (self.batch_size * 40, self.state_size))
        values = MLXValueModel.values_from_weights(mx, flat, weights).reshape(
            (self.batch_size, 40))
        values = mx.where(valid, values, mx.array(-1e30, dtype=mx.float32))
        greedy = mx.argmax(values, axis=1).astype(mx.int32)
        # The exploration branch is always traced. Selecting it with a Python
        # ``if`` would freeze the decision at trace time, and epsilon must stay
        # a traced value so the caller's decay schedule takes effect.
        random_scores = mx.random.uniform(
            shape=(self.batch_size, 40), dtype=mx.float32)
        random_pick = mx.argmax(
            mx.where(valid, random_scores,
                     mx.array(-1e30, dtype=mx.float32)), axis=1)
        explore = mx.random.uniform(
            shape=(self.batch_size,), dtype=mx.float32) < epsilon
        picks = mx.where(explore, random_pick, greedy).astype(mx.int32)
        chosen_states = mx.take_along_axis(
            all_features[:, :, :self.state_size], picks[:, None, None], axis=1)[:, 0]
        next_boards, _, _ = self.engine.select_board(
            boards, piece_ids, picks, moves, off, landing, valid)
        chosen_lines = mx.take_along_axis(lines, picks[:, None], axis=1)[:, 0]
        chosen_valid = mx.take_along_axis(valid, picks[:, None], axis=1)[:, 0]
        active = ~done
        placed = active & chosen_valid
        # A terminal transition is emitted once, then the environment stays
        # done until the caller starts a fresh episode. This prevents a long
        # block from turning post-death resets into fake survival samples.
        terminal = active & ~chosen_valid
        transition_mask = active & has_prev
        zero_board = mx.zeros_like(next_boards)
        zero_state = mx.zeros_like(chosen_states)
        next_boards = mx.where(placed[:, None, None], next_boards, zero_board)
        next_state = mx.where(placed[:, None], chosen_states, zero_state)
        chosen_lines = mx.where(placed, chosen_lines, mx.zeros_like(chosen_lines))
        rewards = mx.where(
            placed, mx.take(self.reward_table, chosen_lines),
            mx.where(terminal, mx.array(self.terminal_reward, dtype=mx.float32),
                     mx.zeros_like(chosen_lines, dtype=mx.float32)))
        if self.shaping_kind is not None:
            # Shaping is added only on a real placement, so a terminal step
            # keeps exactly its terminal reward and a dead step keeps 0.
            #
            # `prev_state` is the zero sentinel at t=0, and phi(zeros) == 0 ==
            # phi(empty board), so the first step needs no special case. Its
            # transition is excluded by `has_prev` regardless.
            shaped = self._shaping(prev_state, next_state)
            rewards = rewards + mx.where(
                placed, shaped, mx.zeros_like(shaped))
            rewards = mx.clip(rewards, -self.step_clip, self.step_clip)
        next_done = done | terminal
        # A normal placement starts/continues a valid state chain. Terminal
        # and already-dead steps leave the next episode sentinel at zero.
        next_has_prev = placed
        return (next_boards, prev_state, next_state, rewards, terminal,
                transition_mask, placed, chosen_lines, next_done, next_has_prev)

    def _chunk_function(self, length, has_context=False):
        key = (length, has_context)
        if key not in self._compiled_chunks:
            if has_context:
                def chunk(boards, prev_state, done, has_prev, piece_chunk,
                          context_chunk, weights, epsilon):
                    states = []
                    next_states = []
                    lines = []
                    rewards = []
                    terminals = []
                    transition_masks = []
                    placed_masks = []
                    selected_lines = []
                    for i in range(length):
                        (boards, state, ns, rw, terminal, transition_mask, placed,
                         chosen_lines, done, has_prev) = self._device_step(
                            boards, prev_state, done, has_prev, piece_chunk[i],
                            weights, epsilon, context=context_chunk[i])
                        states.append(state)
                        next_states.append(ns)
                        rewards.append(rw)
                        terminals.append(terminal)
                        transition_masks.append(transition_mask)
                        placed_masks.append(placed)
                        selected_lines.append(chosen_lines)
                        prev_state = ns
                    return (boards, self.mx.stack(states), self.mx.stack(next_states),
                            self.mx.stack(rewards), self.mx.stack(terminals),
                            self.mx.stack(transition_masks), self.mx.stack(placed_masks),
                            self.mx.stack(selected_lines),
                            prev_state, done, has_prev)
            else:
                def chunk(boards, prev_state, done, has_prev, piece_chunk,
                          weights, epsilon):
                    states = []
                    next_states = []
                    lines = []
                    rewards = []
                    terminals = []
                    transition_masks = []
                    placed_masks = []
                    selected_lines = []
                    for i in range(length):
                        (boards, state, ns, rw, terminal, transition_mask, placed,
                         chosen_lines, done, has_prev) = self._device_step(
                            boards, prev_state, done, has_prev, piece_chunk[i],
                            weights, epsilon)
                        states.append(state)
                        next_states.append(ns)
                        rewards.append(rw)
                        terminals.append(terminal)
                        transition_masks.append(transition_mask)
                        placed_masks.append(placed)
                        selected_lines.append(chosen_lines)
                        prev_state = ns
                    return (boards, self.mx.stack(states), self.mx.stack(next_states),
                            self.mx.stack(rewards), self.mx.stack(terminals),
                            self.mx.stack(transition_masks), self.mx.stack(placed_masks),
                            self.mx.stack(selected_lines),
                            prev_state, done, has_prev)
            # The RNG state must be declared as both an input and an output or
            # mx.compile freezes the seed into the graph and every block
            # replays byte-identical exploration noise.
            self._compiled_chunks[key] = (
                self.mx.compile(chunk,
                                inputs=[self.mx.random.state],
                                outputs=[self.mx.random.state])
                if self.compile_chunks else chunk)
        return self._compiled_chunks[key]

    def _policy_weights(self):
        """Live MLX weights, passed to the compiled chunk as traced inputs."""
        return list(self.model.get_weights_device())

    def run(self, boards, piece_stream, initial_states=None, rng=None,
            return_device_boards=False, context_stream=None):
        """Run a stream and return final boards plus replay-ready transitions.

        ``piece_stream`` may be a NumPy or MLX array shaped ``[steps,B]``.
        Transitions are copied to NumPy once per synchronization chunk.
        """
        mx = self.mx
        boards = mx.array(boards, dtype=mx.int32)
        pieces = mx.array(piece_stream, dtype=mx.int32)
        steps = int(pieces.shape[0])
        has_context = context_stream is not None
        if has_context:
            contexts = mx.array(context_stream, dtype=mx.float32)
        prev = (np.zeros((self.batch_size, self.state_size), np.float32)
                if initial_states is None else np.asarray(initial_states, np.float32).copy())
        done = np.zeros((self.batch_size,), dtype=np.bool_)
        has_prev = np.zeros((self.batch_size,), dtype=np.bool_)
        states, next_states, rewards, dones, masks, placed, lines = [], [], [], [], [], [], []
        rng = np.random.default_rng(rng)
        for start in range(0, steps, self.eval_interval):
            stop = min(steps, start + self.eval_interval)
            prev_mx = mx.array(prev, dtype=mx.float32)
            chunk_fn = self._chunk_function(stop - start, has_context=has_context)
            if has_context:
                (boards, chunk_s, chunk_ns, chunk_rewards, chunk_done,
                 chunk_mask, chunk_placed, chunk_lines, prev_mx, done_mx,
                 has_prev_mx) = chunk_fn(
                    boards, prev_mx, mx.array(done), mx.array(has_prev),
                    pieces[start:stop], contexts[start:stop], self._policy_weights(),
                    mx.array(self.epsilon, dtype=mx.float32))
            else:
                (boards, chunk_s, chunk_ns, chunk_rewards, chunk_done,
                 chunk_mask, chunk_placed, chunk_lines, prev_mx, done_mx,
                 has_prev_mx) = chunk_fn(
                    boards, prev_mx, mx.array(done), mx.array(has_prev),
                    pieces[start:stop], self._policy_weights(),
                    mx.array(self.epsilon, dtype=mx.float32))
            # One synchronization for all replay fields in this chunk.
            mx.eval(chunk_s, chunk_ns, chunk_rewards, chunk_done,
                    chunk_mask, chunk_placed, chunk_lines, boards, done_mx,
                    has_prev_mx)
            s_np = np.asarray(chunk_s, np.float32)
            ns_np = np.asarray(chunk_ns, np.float32)
            reward_np = np.asarray(chunk_rewards, np.float32)
            done_np = np.asarray(chunk_done)
            mask_np = np.asarray(chunk_mask)
            placed_np = np.asarray(chunk_placed)
            states.extend(s_np)
            next_states.extend(ns_np)
            rewards.extend(reward_np)
            dones.extend(done_np)
            masks.extend(mask_np)
            placed.extend(placed_np)
            lines.extend(np.asarray(chunk_lines, np.int32))
            prev = ns_np[-1]
            done = np.asarray(done_mx)
            has_prev = np.asarray(has_prev_mx)
        final_boards = boards if return_device_boards else np.asarray(boards)
        return (final_boards, np.asarray(states), np.asarray(next_states),
                np.asarray(rewards), np.asarray(dones), np.asarray(masks),
                np.asarray(placed), np.asarray(lines), prev)

    def run_device(self, boards, piece_stream, initial_states=None, context_stream=None):
        """Run a stream and keep boards/replay transitions on the MLX device.

        This is the high-throughput training path. No chunk fields are
        materialized to NumPy; the caller can append the returned tensors to a
        device replay buffer and sample them directly for TD updates.
        """
        mx = self.mx
        boards = mx.array(boards, dtype=mx.int32)
        pieces = mx.array(piece_stream, dtype=mx.int32)
        steps = int(pieces.shape[0])
        has_context = context_stream is not None
        if has_context:
            contexts = mx.array(context_stream, dtype=mx.float32)
        if initial_states is None:
            prev = mx.zeros((self.batch_size, self.state_size), dtype=mx.float32)
        else:
            prev = mx.array(initial_states, dtype=mx.float32)
        done = mx.zeros((self.batch_size,), dtype=mx.bool_)
        has_prev = mx.zeros((self.batch_size,), dtype=mx.bool_)
        states, next_states, rewards, dones, masks, placed, lines = [], [], [], [], [], [], []
        for start in range(0, steps, self.eval_interval):
            stop = min(steps, start + self.eval_interval)
            chunk_fn = self._chunk_function(stop - start, has_context=has_context)
            if has_context:
                (boards, chunk_s, chunk_ns, chunk_rewards, chunk_done,
                 chunk_mask, chunk_placed, chunk_lines, prev, done,
                 has_prev) = chunk_fn(
                    boards, prev, done, has_prev, pieces[start:stop],
                    contexts[start:stop],
                    self._policy_weights(),
                    mx.array(self.epsilon, dtype=mx.float32))
            else:
                (boards, chunk_s, chunk_ns, chunk_rewards, chunk_done,
                 chunk_mask, chunk_placed, chunk_lines, prev, done,
                 has_prev) = chunk_fn(
                    boards, prev, done, has_prev, pieces[start:stop],
                    self._policy_weights(),
                    mx.array(self.epsilon, dtype=mx.float32))
            states.append(chunk_s)
            next_states.append(chunk_ns)
            rewards.append(chunk_rewards)
            dones.append(chunk_done)
            masks.append(chunk_mask)
            placed.append(chunk_placed)
            lines.append(chunk_lines)
        return (boards, mx.concatenate(states, axis=0),
                mx.concatenate(next_states, axis=0),
                mx.concatenate(rewards, axis=0),
                mx.concatenate(dones, axis=0),
                mx.concatenate(masks, axis=0),
                mx.concatenate(placed, axis=0),
                mx.concatenate(lines, axis=0), prev, done, has_prev)
