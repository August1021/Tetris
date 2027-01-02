"""MLX 52D Online Hot-DQN Trainer with Hold Mechanism and Zoned Defense.

Features (52D):
  [0:20]  : Board structure (lines, holes, bumpiness, height, etc.)
  [20:44] : Lookahead context (7-bag next pieces)
  [44:52] : 8D Hold One-Hot [empty, I, O, T, S, Z, J, L]

Dual-Track Hold Decision:
  At each step, if can_hold=True, evaluates:
    1. Placements of current piece with current hold state
    2. Placements of swap piece with new hold state
  Executes hold if swap Q-value exceeds current piece Q-value.

Zoned Reward (s4_hold_v3):
  - Low safe zone (H < 14): non-Tetris waste penalties, massive Hold-I-Tetris bonus (+30.0)
  - High danger zone (H >= 14): 0-clear stalling penalties, emergency bomb defusal rewards (+7 to +50)
"""

import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mlx.core as mx
import numpy as np

from src.ai.mlx_model import MLXValueModel
from src.ai.rewards import RewardEvent, s4_hold_v3
from tetris_mlx.engine import MLXBatchEngine
from tetris_mlx.context import compute_lookahead_context
from tools.train_mlx_probe import SevenBagStream

PIECE_NAMES = ['I', 'O', 'T', 'S', 'Z', 'J', 'L']


def encode_hold_onehot(hold_id: int | None) -> np.ndarray:
    """8D one-hot vector: [empty, I, O, T, S, Z, J, L]."""
    vec = np.zeros(8, dtype=np.float32)
    if hold_id is None or hold_id < 0:
        vec[0] = 1.0
    else:
        vec[1 + int(hold_id)] = 1.0
    return vec


def parse_args():
    p = argparse.ArgumentParser(description="MLX 62D Hot-DQN with Hold and Column Heights")
    p.add_argument('--weights', type=str, default='checkpoints/mlx_s4_62d_256n_seed.npz')
    p.add_argument('--output', type=str, default='checkpoints/mlx_s4_62d_256n_hot3000.npz')
    p.add_argument('--state-size', type=int, default=62)
    p.add_argument('--episodes', type=int, default=3000)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--mem-size', type=int, default=10000)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--train-batches', type=int, default=2)
    p.add_argument('--target-update-freq', type=int, default=50)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--discount', type=float, default=0.95)
    p.add_argument('--epsilon', type=float, default=0.03)
    p.add_argument('--epsilon-min', type=float, default=0.005)
    p.add_argument('--epsilon-decay-episodes', type=int, default=1500)
    p.add_argument('--log-every', type=int, default=20)
    p.add_argument('--eval-every', type=int, default=100)
    p.add_argument('--eval-episodes', type=int, default=16)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def simulate_one_game_with_hold(agent, engine, state_size, max_steps, stream, epsilon=0.0, rng=None):
    """Simulate a single game with full dual-track Hold decision on Metal GPU."""
    if rng is None:
        rng = np.random.default_rng()

    boards = mx.zeros((1, 20, 10), dtype=mx.int32)
    raw = stream.next(max_steps + 14)
    ctx_np = compute_lookahead_context(raw, steps=max_steps + 7)

    hold_piece = None  # None or 0..6
    can_hold = True
    ptr = 0  # pointer in raw piece stream

    transitions = []
    total_score = 0
    total_lines = 0
    total_tetrises = 0
    total_all_clears = 0
    total_1st_pcs = 0
    total_hold_tetrises = 0
    total_hold_uses = 0
    total_reward = 0.0
    steps_survived = 0

    prev_state = np.zeros(state_size, dtype=np.float32)
    prev_state[44] = 1.0  # hold_empty=1
    if state_size == 63:
        prev_state[62] = 1.0  # opening_phase = 1.0 at start

    for step in range(max_steps):
        p_curr = int(raw[ptr, 0])
        p_next = int(raw[ptr + 1, 0])
        ctx_curr = ctx_np[ptr, 0]

        # ── Track 1: Evaluate current piece ──
        f_curr, v_curr, l_curr, m_curr, off_curr, land_curr = engine.step_compact(
            boards, mx.array([p_curr], dtype=mx.int32))
        
        ctx_40_curr = mx.broadcast_to(mx.array(ctx_curr, dtype=mx.float32)[None, None, :], (1, 40, 24))
        hold_vec_curr = encode_hold_onehot(hold_piece)
        hold_40_curr = mx.broadcast_to(mx.array(hold_vec_curr, dtype=mx.float32)[None, None, :], (1, 40, 8))
        if state_size == 63:
            opening_val = max(0.0, 1.0 - step / 10.0)
            opening_40 = mx.broadcast_to(mx.array([opening_val], dtype=mx.float32)[None, None, :], (1, 40, 1))
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40_curr, hold_40_curr, f_curr[:, :, 20:30], opening_40], axis=-1)
        elif state_size == 62:
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40_curr, hold_40_curr, f_curr[:, :, 20:30]], axis=-1)
        else:
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40_curr, hold_40_curr], axis=-1)
        flat_curr = all_curr.reshape((40, state_size))
        
        vals_curr = MLXValueModel.values_from_weights(mx, flat_curr, agent.get_weights_device()).reshape((1, 40))
        vals_curr = mx.where(v_curr, vals_curr, mx.array(-1e30, dtype=mx.float32))
        
        v_np_curr = np.asarray(v_curr[0], dtype=bool)
        if not np.any(v_np_curr):
            # Death on current piece
            r_ev = RewardEvent(valid_placement=False, terminal=True, max_height=20.0)
            r = s4_hold_v3(r_ev)['total']
            transitions.append((prev_state, prev_state, r, True))
            total_reward += r
            break

        best_pick_curr = int(np.asarray(mx.argmax(vals_curr, axis=1))[0])
        best_val_curr = float(np.asarray(vals_curr[0, best_pick_curr]))

        # ── Track 2: Evaluate Hold piece (if allowed) ──
        use_hold = False
        if can_hold:
            if hold_piece is None:
                p_swap = p_next
                new_hold_id = p_curr
                swap_ctx = ctx_np[ptr + 1, 0]
            else:
                p_swap = hold_piece
                new_hold_id = p_curr
                swap_ctx = ctx_curr

            f_swap, v_swap, l_swap, m_swap, off_swap, land_swap = engine.step_compact(
                boards, mx.array([p_swap], dtype=mx.int32))
            
            ctx_40_swap = mx.broadcast_to(mx.array(swap_ctx, dtype=mx.float32)[None, None, :], (1, 40, 24))
            hold_vec_swap = encode_hold_onehot(new_hold_id)
            hold_40_swap = mx.broadcast_to(mx.array(hold_vec_swap, dtype=mx.float32)[None, None, :], (1, 40, 8))
            if state_size == 63:
                opening_40_swap = mx.broadcast_to(mx.array([opening_val], dtype=mx.float32)[None, None, :], (1, 40, 1))
                all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_swap, hold_40_swap, f_swap[:, :, 20:30], opening_40_swap], axis=-1)
            elif state_size == 62:
                all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_swap, hold_40_swap, f_swap[:, :, 20:30]], axis=-1)
            else:
                all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_swap, hold_40_swap], axis=-1)
            flat_swap = all_swap.reshape((40, state_size))
            
            vals_swap = MLXValueModel.values_from_weights(mx, flat_swap, agent.get_weights_device()).reshape((1, 40))
            vals_swap = mx.where(v_swap, vals_swap, mx.array(-1e30, dtype=mx.float32))
            v_np_swap = np.asarray(v_swap[0], dtype=bool)

            if np.any(v_np_swap):
                best_pick_swap = int(np.asarray(mx.argmax(vals_swap, axis=1))[0])
                best_val_swap = float(np.asarray(vals_swap[0, best_pick_swap]))
                
                # Heuristic Hold-I encouragement: if current is I, swapping into empty hold gets slight bump
                if new_hold_id == 0 and hold_piece is None:
                    best_val_swap += 2.0

                if best_val_swap > best_val_curr:
                    use_hold = True

        # ── Execute Chosen Action ──
        if use_hold:
            total_hold_uses += 1
            if hold_piece is None:
                ptr += 1  # consumed p_next from stream
            hold_piece = new_hold_id
            placed_p = p_swap
            chosen_pick = best_pick_swap
            chosen_features = flat_swap
            l_used = l_swap
            m_used = m_swap
            off_used = off_swap
            land_used = land_swap
            v_used = v_swap
            can_hold = False
            from_hold = True
        else:
            placed_p = p_curr
            chosen_pick = best_pick_curr
            chosen_features = flat_curr
            l_used = l_curr
            m_used = m_curr
            off_used = off_curr
            land_used = land_curr
            v_used = v_curr
            from_hold = False

        # Exploration epsilon-greedy
        v_np = np.asarray(v_used[0], dtype=bool)
        v_idx = np.where(v_np)[0]
        if rng.random() < epsilon and len(v_idx) > 0:
            chosen_pick = int(rng.choice(v_idx))

        nl = int(np.asarray(l_used[0, chosen_pick]))
        next_state = np.asarray(chosen_features[chosen_pick], dtype=np.float32)
        next_boards, _, _ = engine.select_board(
            boards, mx.array([placed_p], dtype=mx.int32), mx.array([chosen_pick], dtype=mx.int32),
            m_used, off_used, land_used, v_used)
        mx.eval(next_boards)

        boards = next_boards
        can_hold = True  # reset hold lock upon placement
        ptr += 1
        steps_survived += 1

        # Reward computation
        max_h = float(next_state[4])
        holes_after = int(next_state[1])
        p_name = PIECE_NAMES[placed_p]
        is_pc = (nl > 0 and float(next_state[3]) == 0.0)
        # ── Opening-Phased Reward (Phase-Aware Reward System) ──
        if step < 10:
            if is_pc:
                r = 150.0 if nl == 4 else 120.0
            elif nl > 0:
                r = -5.0  # Dirty line clear in opening destroys 4-line PC structure!
            elif max_h > 4.0:
                r = -10.0  # Height > 4 mathematically destroys 4-line PC!
            elif holes_after > 0:
                r = -5.0   # Creating holes destroys 1st PC!
            else:
                bump = float(next_state[2])
                r = 3.0 - 0.2 * min(bump, 10.0)  # Reward smooth, flat tiling
        else:
            # Midgame: Standard Battle-proven S4 Hold V3
            r_ev = RewardEvent(
                valid_placement=True, lines_cleared=nl, max_height=max_h,
                holes=holes_after,
                perfect_clear=is_pc,
                from_hold=from_hold, piece_type=p_name,
                pre_state=prev_state, next_state=next_state)
            r = s4_hold_v3(r_ev)['total']

        transitions.append((prev_state, next_state, r, False))
        prev_state = next_state
        total_reward += r
        total_lines += nl

        if is_pc:
            total_all_clears += 1
            if step < 15:
                total_1st_pcs += 1
        if nl == 4:
            total_tetrises += 1
            if from_hold and p_name == 'I':
                total_hold_tetrises += 1
            total_score += 800
        elif nl == 3:
            total_score += 500
        elif nl == 2:
            total_score += 300
        elif nl == 1:
            total_score += 100
        total_score += 10

    return {
        'transitions': transitions,
        'score': total_score,
        'lines': total_lines,
        'tetrises': total_tetrises,
        'all_clears': total_all_clears,
        '1st_pcs': total_1st_pcs,
        'hold_tetrises': total_hold_tetrises,
        'hold_uses': total_hold_uses,
        'survival': steps_survived,
        'holes': float(sum(t[1][1] for t in transitions) / max(1, steps_survived)),
        'reward': total_reward,
    }


def evaluate_greedy(agent, engine, state_size, num_games=16, max_steps=500):
    """Run greedy evaluation games with Hold."""
    rng = np.random.default_rng(20260902)
    stream = SevenBagStream(rng, 1)

    scores = []
    lines = []
    tetrises = []
    all_clears = []
    first_pcs = []
    hold_tets = []
    survs = []
    holes_list = []
    rewards = []

    for _ in range(num_games):
        res = simulate_one_game_with_hold(
            agent, engine, state_size, max_steps, stream, epsilon=0.0, rng=rng)
        scores.append(res['score'])
        lines.append(res['lines'])
        tetrises.append(res['tetrises'])
        all_clears.append(res.get('all_clears', 0))
        first_pcs.append(res.get('1st_pcs', 0))
        hold_tets.append(res['hold_tetrises'])
        survs.append(res['survival'])
        holes_list.append(res['holes'])
        rewards.append(res.get('reward', 0.0))

    return {
        'avg_score': float(np.mean(scores)),
        'avg_lines': float(np.mean(lines)),
        'avg_tetrises': float(np.mean(tetrises)),
        'avg_all_clears': float(np.mean(all_clears)),
        'avg_1st_pcs': float(np.mean(first_pcs)),
        'avg_hold_tetrises': float(np.mean(hold_tets)),
        'avg_survival': float(np.mean(survs)),
        'avg_holes': float(np.mean(holes_list)),
        'avg_reward': float(np.mean(rewards)),
        'tetris_rate': float(4.0 * np.sum(tetrises) / max(1, np.sum(lines)) * 100.0),
    }


def main():
    args = parse_args()
    print("=" * 72)
    print("MLX 52D Streaming Hot-DQN (Hold Dual-Track + Zoned Defense)")
    print(f"Base Weights: {args.weights}")
    print(f"State Size: {args.state_size}D (20 Board + 24 Lookahead + 8 Hold One-Hot)")
    print(f"Target Episodes: {args.episodes} | Steps/Game: {args.steps}")
    print(f"Replay Buffer: {args.mem_size} (Fast Turnover) | BatchSize: {args.batch_size} | LR: {args.lr}")
    print("=" * 72, flush=True)

    agent = MLXValueModel.from_npz(args.weights, expect_state_size=args.state_size)
    target = MLXValueModel(agent.get_weights())
    engine = MLXBatchEngine(1, feature_size=30 if args.state_size == 62 else 20)

    memory = deque(maxlen=args.mem_size)
    rng = np.random.default_rng(args.seed)
    stream = SevenBagStream(rng, 1)

    epsilon = args.epsilon
    eps_decay = (args.epsilon - args.epsilon_min) / max(1, args.epsilon_decay_episodes)
    best_eval_metric = -1e9
    started = time.time()
    train_count = 0

    scores_hist = []
    lines_hist = []
    tetrises_hist = []
    hold_tet_hist = []
    surv_hist = []
    rewards_hist = []

    for ep in range(1, args.episodes + 1):
        # 1. Rollout single game with Hold
        res = simulate_one_game_with_hold(
            agent, engine, args.state_size, args.steps, stream, epsilon=epsilon, rng=rng)
        
        memory.extend(res['transitions'])
        scores_hist.append(res['score'])
        lines_hist.append(res['lines'])
        tetrises_hist.append(res['tetrises'])
        hold_tet_hist.append(res['hold_tetrises'])
        surv_hist.append(res['survival'])
        rewards_hist.append(res['reward'])

        # 2. Online Hot Training: Immediate 1-2 gradient updates on Metal GPU
        if len(memory) >= args.batch_size:
            for _ in range(args.train_batches):
                idx = rng.integers(0, len(memory), size=args.batch_size)
                batch = [memory[i] for i in idx]
                s = mx.array(np.array([b[0] for b in batch], dtype=np.float32))
                ns = mx.array(np.array([b[1] for b in batch], dtype=np.float32))
                r = mx.array(np.array([b[2] for b in batch], dtype=np.float32))
                d = mx.array(np.array([b[3] for b in batch], dtype=np.float32))

                # Double DQN
                nq = mx.minimum(agent.values_mlx(ns), target.values_mlx(ns))
                y = mx.where(d > 0, r, r + args.discount * nq)
                loss = agent.train_batch(s, y, learning_rate=args.lr)

            train_count += 1
            if train_count % args.target_update_freq == 0:
                target.set_weights(agent.get_weights())

            if epsilon > args.epsilon_min:
                epsilon = max(args.epsilon_min, epsilon - eps_decay)

        # 3. Real-time Progress Logging
        if ep % args.log_every == 0 or ep == args.episodes:
            elapsed = time.time() - started
            k_n = min(len(scores_hist), args.log_every)
            avg_sc = np.mean(scores_hist[-k_n:])
            avg_ln = np.mean(lines_hist[-k_n:])
            avg_tet = np.mean(tetrises_hist[-k_n:])
            avg_htet = np.mean(hold_tet_hist[-k_n:])
            avg_surv = np.mean(surv_hist[-k_n:])
            avg_rw = np.mean(rewards_hist[-k_n:])
            t_rate = 4.0 * np.sum(tetrises_hist[-k_n:]) / max(1, np.sum(lines_hist[-k_n:])) * 100.0
            speed = ep / max(0.1, elapsed)

            print(f"Ep {ep:4d}/{args.episodes} | Score {avg_sc:6.1f} | Lines {avg_ln:5.1f} | "
                  f"Tetris {avg_tet:4.2f} (Hold-I {avg_htet:3.1f}, {t_rate:4.1f}%) | "
                  f"Surv {avg_surv:5.1f}/{args.steps} | Rew {avg_rw:6.1f} | Eps {epsilon:.3f} | {speed:4.1f} ep/s", flush=True)

        # 4. Periodic Greedy Evaluation & Checkpoint
        if ep % args.eval_every == 0 or ep == args.episodes:
            metrics = evaluate_greedy(agent, engine, args.state_size, num_games=args.eval_episodes, max_steps=args.steps)
            metric_score = metrics['avg_survival'] * 10.0 + metrics['avg_tetrises'] * 50.0 + metrics['avg_hold_tetrises'] * 30.0 + metrics['avg_score']
            print(f"  [EVAL] Score={metrics['avg_score']:.1f} | Surv={metrics['avg_survival']:.1f}/{args.steps} | "
                  f"Tetrises={metrics['avg_tetrises']:.2f} (Hold-I {metrics['avg_hold_tetrises']:.2f}) | "
                  f"TetrisRate={metrics['tetris_rate']:.1f}%", flush=True)

            if metric_score > best_eval_metric:
                best_eval_metric = metric_score
                agent.save_npz(args.output, metadata={'episodes': ep, 'metric': metric_score, **metrics})
                print(f"  [SAVED BEST] -> {args.output} (Metric={metric_score:.1f})", flush=True)

    print("\nTraining completed successfully!")


if __name__ == '__main__':
    main()
