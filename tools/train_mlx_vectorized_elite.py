"""MLX B=32 Vectorized High-Throughput Trainer with Dual-Track Elite Replay Buffer.

Features:
  - B=32 Parallel Environments on Metal GPU
  - 62D Full Vision (20 Board + 24 Lookahead + 8 Hold One-Hot + 10 Column Heights)
  - Dual-Track Hold Decisions vectorized across all 32 games simultaneously
  - DualEliteReplay: 48,000 Normal + 16,000 Elite (r >= 18.0)
  - Stratified Mini-Batch SGD: 75% Normal + 25% Elite
  - Zoned Defense Reward (s4_hold_v3)
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mlx.core as mx
import numpy as np

from src.ai.mlx_model import MLXValueModel
from src.ai.rewards import RewardEvent, s4_hold_v3
from tetris_mlx.engine import MLXBatchEngine
from tetris_mlx.context import compute_lookahead_context
from tetris_mlx.elite_replay import DualEliteReplay
from tools.train_mlx_probe import SevenBagStream

PIECE_NAMES = ['I', 'O', 'T', 'S', 'Z', 'J', 'L']


def encode_hold_onehot_batch(hold_ids: list) -> np.ndarray:
    """Vectorized 8D one-hot encoding for a batch of hold pieces."""
    b = len(hold_ids)
    vec = np.zeros((b, 8), dtype=np.float32)
    for i, hid in enumerate(hold_ids):
        if hid is None or hid < 0:
            vec[i, 0] = 1.0
        else:
            vec[i, 1 + int(hid)] = 1.0
    return vec


def parse_args():
    p = argparse.ArgumentParser(description="MLX B=32 Vectorized Elite Replay Trainer")
    p.add_argument('--weights', type=str, default='checkpoints/mlx_s4_62d_256n_seed.npz')
    p.add_argument('--output', type=str, default='checkpoints/mlx_s4_62d_256n_elite30k.npz')
    p.add_argument('--batch-envs', type=int, default=32)
    p.add_argument('--state-size', type=int, default=62)
    p.add_argument('--episodes', type=int, default=30000)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--normal-capacity', type=int, default=48000)
    p.add_argument('--elite-capacity', type=int, default=16000)
    p.add_argument('--elite-threshold', type=float, default=18.0)
    p.add_argument('--train-batch-size', type=int, default=128)
    p.add_argument('--elite-ratio', type=float, default=0.25)
    p.add_argument('--train-freq', type=int, default=8, help="Train every N global steps (aligns replay ratio)")
    p.add_argument('--train-batches', type=int, default=1)
    p.add_argument('--target-update-freq', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--discount', type=float, default=0.95)
    p.add_argument('--epsilon', type=float, default=0.03)
    p.add_argument('--epsilon-min', type=float, default=0.005)
    p.add_argument('--epsilon-decay-episodes', type=int, default=8000)
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--eval-every', type=int, default=200)
    p.add_argument('--eval-episodes', type=int, default=16)
    p.add_argument('--warmstart-pco', type=int, default=50, help="Number of complete 1st PC opening trajectories to inject into Elite Replay")
    p.add_argument('--warmstart-pc', type=int, default=1000, help="Number of AC demonstrations to inject into Elite Replay")
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def evaluate_greedy(agent, engine, state_size, num_games=16, max_steps=500):
    """Run greedy evaluation games with Hold."""
    from tools.train_mlx_hold import simulate_one_game_with_hold
    rng = np.random.default_rng(20260902)
    stream = SevenBagStream(rng, 1)

    scores, lines, tetrises, all_clears, first_pcs, hold_tets, survs, holes_list, rewards = [], [], [], [], [], [], [], [], []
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
        holes_list.append(res.get('holes', 0.0))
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
    B = args.batch_envs
    print("=" * 76)
    print("MLX Vectorized Elite Replay Trainer (B=32 Metal GPU Engine)")
    print(f"Base Weights    : {args.weights}")
    print(f"State Size      : {args.state_size}D (20 Board + 24 Context + 8 Hold + 10 Heights)")
    print(f"Parallel Envs   : {B} Concurrent Games | Target Episodes: {args.episodes}")
    print(f"Elite Replay    : Normal={args.normal_capacity} | Elite={args.elite_capacity} (r >= {args.elite_threshold})")
    print(f"Stratified SGD  : BatchSize={args.train_batch_size} (Elite {int(args.elite_ratio*100)}%) | Steps={args.train_batches} | LR={args.lr}")
    print("=" * 76, flush=True)

    agent = MLXValueModel.from_npz(args.weights, expect_state_size=args.state_size)
    target = MLXValueModel(agent.get_weights())
    engine = MLXBatchEngine(B, feature_size=30)
    eval_engine = MLXBatchEngine(1, feature_size=30)

    replay = DualEliteReplay(
        normal_capacity=args.normal_capacity,
        elite_capacity=args.elite_capacity,
        state_size=args.state_size,
        elite_threshold=args.elite_threshold,
    )

    if args.warmstart_pco > 0:
        pco_cache_path = f"data/pco_trajectories_{args.state_size}d.npz"
        if os.path.exists(pco_cache_path):
            cache = np.load(pco_cache_path)
            s_data = cache['states']
            ns_data = cache['next_states']
            r_data = cache['rewards']
            d_data = cache['dones']
            replay.add_batch(s_data, ns_data, r_data, d_data, force_elite=True)
            print(f"  [PCO-WARMSTART] Instantly loaded {cache['trajectories_count']} full 1st PC trajectories ({len(s_data)} transitions) from {pco_cache_path} -> EliteBuf: {replay.elite_size}/{replay.elite_capacity}", flush=True)
        else:
            from tools.generate_pco_trajectories import inject_pco_trajectories_to_replay
            inject_pco_trajectories_to_replay(replay, eval_engine, target_trajectories=args.warmstart_pco, state_size=args.state_size)

    if args.warmstart_pc > 0:
        from tools.generate_pc_data import inject_pc_to_replay
        inject_pc_to_replay(replay, eval_engine, count=args.warmstart_pc, state_size=args.state_size)

    rng = np.random.default_rng(args.seed)
    stream = SevenBagStream(rng, B)

    # Initialize batch environment state
    boards = mx.zeros((B, 20, 10), dtype=mx.int32)
    hold_pieces = [None] * B
    can_hold = np.ones(B, dtype=bool)
    ptrs = np.zeros(B, dtype=np.int32)

    chunk_len = 1000
    raw_pieces = stream.next(chunk_len + 14)  # shape (chunk_len + 14, B)
    ctx_np = np.zeros((chunk_len + 7, B, 24), dtype=np.float32)
    for b_i in range(B):
        ctx_np[:, b_i, :] = compute_lookahead_context(raw_pieces[:, b_i:b_i+1], steps=chunk_len + 7)[:, 0, :]

    prev_states = np.zeros((B, args.state_size), dtype=np.float32)
    prev_states[:, 44] = 1.0  # hold_empty=1
    if args.state_size == 63:
        prev_states[:, 62] = 1.0  # opening_phase=1.0 at start

    env_scores = np.zeros(B, dtype=np.float32)
    env_lines = np.zeros(B, dtype=np.int32)
    env_tetrises = np.zeros(B, dtype=np.int32)
    env_all_clears = np.zeros(B, dtype=np.int32)
    env_hold_tets = np.zeros(B, dtype=np.int32)
    env_hold_uses = np.zeros(B, dtype=np.int32)
    env_steps = np.zeros(B, dtype=np.int32)

    completed_episodes = 0
    scores_hist, lines_hist, tetrises_hist = [], [], []
    all_clears_hist = []
    hold_tet_hist, hold_use_hist, surv_hist = [], [], []

    epsilon = args.epsilon
    eps_decay = (args.epsilon - args.epsilon_min) / max(1, args.epsilon_decay_episodes)
    best_eval_metric = -1e9
    last_logged_ep = 0
    last_eval_ep = 0
    started = time.time()
    train_count = 0
    global_step = 0

    while completed_episodes < args.episodes:
        global_step += 1
        eps_ratio = min(1.0, completed_episodes / max(1, args.epsilon_decay_episodes))
        cur_eps = args.epsilon - eps_ratio * (args.epsilon - args.epsilon_min)
        # Buffer refresh if piece pointers near end of chunk
        if np.max(ptrs) >= chunk_len - 5:
            raw_pieces = stream.next(chunk_len + 14)
            for b_i in range(B):
                ctx_np[:, b_i, :] = compute_lookahead_context(raw_pieces[:, b_i:b_i+1], steps=chunk_len + 7)[:, 0, :]
            ptrs[:] = 0

        p_curr = np.array([raw_pieces[ptrs[b_i], b_i] for b_i in range(B)], dtype=np.int32)
        p_next = np.array([raw_pieces[ptrs[b_i] + 1, b_i] for b_i in range(B)], dtype=np.int32)
        ctx_curr = np.array([ctx_np[ptrs[b_i], b_i] for b_i in range(B)], dtype=np.float32)

        # ── Vectorized Track 1: Evaluate current piece on Metal GPU ──
        f_curr, v_curr, l_curr, m_curr, off_curr, land_curr = engine.step_compact(
            boards, mx.array(p_curr, dtype=mx.int32))

        ctx_40_curr = mx.broadcast_to(mx.array(ctx_curr, dtype=mx.float32)[:, None, :], (B, 40, 24))
        h_vec_curr = encode_hold_onehot_batch(hold_pieces)
        h_40_curr = mx.broadcast_to(mx.array(h_vec_curr, dtype=mx.float32)[:, None, :], (B, 40, 8))
        if args.state_size == 63:
            opening_val = np.maximum(0.0, 1.0 - env_steps / 10.0).astype(np.float32)[:, None, None]
            opening_40 = mx.broadcast_to(mx.array(opening_val, dtype=mx.float32), (B, 40, 1))
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40_curr, h_40_curr, f_curr[:, :, 20:30], opening_40], axis=-1)
        else:
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40_curr, h_40_curr, f_curr[:, :, 20:30]], axis=-1)
        flat_curr = all_curr.reshape((B * 40, args.state_size))

        vals_curr = MLXValueModel.values_from_weights(mx, flat_curr, agent.get_weights_device()).reshape((B, 40))
        vals_curr = mx.where(v_curr, vals_curr, mx.array(-1e30, dtype=mx.float32))

        best_pick_curr = mx.argmax(vals_curr, axis=1)
        best_val_curr = mx.take_along_axis(vals_curr, best_pick_curr[:, None], axis=1)[:, 0]

        # ── Vectorized Track 2: Evaluate Hold piece on Metal GPU ──
        p_swap = np.array([
            (p_next[b_i] if hold_pieces[b_i] is None else hold_pieces[b_i])
            for b_i in range(B)
        ], dtype=np.int32)

        new_hold_ids = [p_curr[b_i] for b_i in range(B)]
        swap_ctx = np.array([
            (ctx_np[ptrs[b_i] + 1, b_i] if hold_pieces[b_i] is None else ctx_curr[b_i])
            for b_i in range(B)
        ], dtype=np.float32)

        f_swap, v_swap, l_swap, m_swap, off_swap, land_swap = engine.step_compact(
            boards, mx.array(p_swap, dtype=mx.int32))

        ctx_40_swap = mx.broadcast_to(mx.array(swap_ctx, dtype=mx.float32)[:, None, :], (B, 40, 24))
        h_vec_swap = encode_hold_onehot_batch(new_hold_ids)
        h_40_swap = mx.broadcast_to(mx.array(h_vec_swap, dtype=mx.float32)[:, None, :], (B, 40, 8))
        if args.state_size == 63:
            opening_40_swap = mx.broadcast_to(mx.array(opening_val, dtype=mx.float32), (B, 40, 1))
            all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_swap, h_40_swap, f_swap[:, :, 20:30], opening_40_swap], axis=-1)
        else:
            all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_swap, h_40_swap, f_swap[:, :, 20:30]], axis=-1)
        flat_swap = all_swap.reshape((B * 40, args.state_size))

        vals_swap = MLXValueModel.values_from_weights(mx, flat_swap, agent.get_weights_device()).reshape((B, 40))
        vals_swap = mx.where(v_swap, vals_swap, mx.array(-1e30, dtype=mx.float32))

        best_pick_swap = mx.argmax(vals_swap, axis=1)
        best_val_swap = mx.take_along_axis(vals_swap, best_pick_swap[:, None], axis=1)[:, 0]

        # Heuristic boost for holding initial I
        for b_i in range(B):
            if new_hold_ids[b_i] == 0 and hold_pieces[b_i] is None:
                best_val_swap = mx.where(
                    mx.arange(B) == b_i, best_val_swap + 2.0, best_val_swap)

        # ── Vectorized Hold Decisions ──
        use_hold_mx = mx.array(can_hold) & (best_val_swap > best_val_curr)
        use_hold_np = np.asarray(use_hold_mx, dtype=bool)

        chosen_picks = mx.where(use_hold_mx, best_pick_swap, best_pick_curr).astype(mx.int32)
        chosen_pieces = mx.where(use_hold_mx, mx.array(p_swap), mx.array(p_curr)).astype(mx.int32)
        chosen_moves = mx.where(use_hold_mx[:, None, None], m_swap, m_curr)
        chosen_off = mx.where(use_hold_mx[:, None, None, None], off_swap, off_curr)
        chosen_landing = mx.where(use_hold_mx[:, None], land_swap, land_curr)
        chosen_valid = mx.where(use_hold_mx[:, None], v_swap, v_curr)
        chosen_lines = mx.where(use_hold_mx[:, None], l_swap, l_curr)

        # Epsilon-greedy exploration
        explore_mask = rng.random(B) < cur_eps
        if np.any(explore_mask):
            v_np = np.asarray(chosen_valid, dtype=bool)
            p_np = np.asarray(chosen_picks)
            for b_i in range(B):
                if explore_mask[b_i]:
                    valids = np.where(v_np[b_i])[0]
                    if len(valids) > 0:
                        p_np[b_i] = rng.choice(valids)
            chosen_picks = mx.array(p_np, dtype=mx.int32)

        # Lock boards on Metal GPU
        next_boards, _, _ = engine.select_board(
            boards, chosen_pieces, chosen_picks,
            chosen_moves, chosen_off, chosen_landing, chosen_valid)
        mx.eval(next_boards)

        # Extract features of chosen states
        chosen_features_flat = mx.where(use_hold_mx[:, None, None], all_swap, all_curr)
        next_states_mx = mx.take_along_axis(
            chosen_features_flat, chosen_picks[:, None, None], axis=1)[:, 0]
        next_states_np = np.asarray(next_states_mx)

        # Compute rewards and update environments
        placed_valid = np.asarray(mx.take_along_axis(chosen_valid, chosen_picks[:, None], axis=1)[:, 0], dtype=bool)
        cleared_lines_np = np.asarray(mx.take_along_axis(chosen_lines, chosen_picks[:, None], axis=1)[:, 0], dtype=np.int32)

        trans_s, trans_ns, trans_r, trans_d = [], [], [], []

        for b_i in range(B):
            from_hold = use_hold_np[b_i]
            p_placed_id = int(np.asarray(chosen_pieces[b_i]))
            p_placed_name = PIECE_NAMES[p_placed_id]
            is_valid = placed_valid[b_i]
            nl = cleared_lines_np[b_i] if is_valid else 0
            max_h = float(next_states_np[b_i, 4])

            if from_hold:
                env_hold_uses[b_i] += 1
                if hold_pieces[b_i] is None:
                    ptrs[b_i] += 1
                hold_pieces[b_i] = new_hold_ids[b_i]
                can_hold[b_i] = False
            can_hold[b_i] = True  # reset lock upon placement
            ptrs[b_i] += 1

            if not is_valid:
                # Top out death
                r_ev = RewardEvent(valid_placement=False, terminal=True, max_height=20.0)
                r = s4_hold_v3(r_ev)['total']
                d = True
            else:
                holes_after = int(next_states_np[b_i, 1])
                is_pc = (nl > 0 and float(next_states_np[b_i, 3]) == 0.0)
                if is_pc:
                    env_all_clears[b_i] += 1
                # ── Opening-Phased Reward (Phase-Aware Reward System) ──
                if env_steps[b_i] < 10:
                    if is_pc:
                        r = 150.0 if nl == 4 else 120.0
                    elif nl > 0:
                        r = -5.0  # Dirty line clear in opening destroys 4-line PC structure!
                    elif max_h > 4.0:
                        r = -10.0  # Height > 4 mathematically destroys 4-line PC!
                    elif holes_after > 0:
                        r = -5.0   # Creating holes destroys 1st PC!
                    else:
                        bump = float(next_states_np[b_i, 2])
                        r = 3.0 - 0.2 * min(bump, 10.0)  # Reward smooth, flat tiling
                else:
                    # Midgame: Standard Battle-proven S4 Hold V3
                    r_ev = RewardEvent(
                        valid_placement=True, lines_cleared=nl, max_height=max_h,
                        holes=holes_after,
                        perfect_clear=is_pc,
                        from_hold=from_hold, piece_type=p_placed_name,
                        pre_state=prev_states[b_i], next_state=next_states_np[b_i])
                    r = s4_hold_v3(r_ev)['total']
                d = False

            trans_s.append(prev_states[b_i])
            trans_ns.append(next_states_np[b_i])
            trans_r.append(r)
            trans_d.append(1.0 if d else 0.0)

            prev_states[b_i] = next_states_np[b_i]
            env_steps[b_i] += 1
            env_lines[b_i] += nl

            if nl == 4:
                env_tetrises[b_i] += 1
                if from_hold and p_placed_name == 'I':
                    env_hold_tets[b_i] += 1
                env_scores[b_i] += 800
            elif nl == 3:
                env_scores[b_i] += 500
            elif nl == 2:
                env_scores[b_i] += 300
            elif nl == 1:
                env_scores[b_i] += 100
            env_scores[b_i] += 10

            # Episode completion (either death or max steps reached)
            if d or env_steps[b_i] >= args.steps:
                completed_episodes += 1
                scores_hist.append(env_scores[b_i])
                lines_hist.append(env_lines[b_i])
                tetrises_hist.append(env_tetrises[b_i])
                all_clears_hist.append(env_all_clears[b_i])
                hold_tet_hist.append(env_hold_tets[b_i])
                hold_use_hist.append(env_hold_uses[b_i])
                surv_hist.append(env_steps[b_i])

                # Reset environment
                zero_board = mx.zeros((1, 20, 10), dtype=mx.int32)
                next_boards = mx.where(mx.arange(B)[:, None, None] == b_i, zero_board, next_boards)
                hold_pieces[b_i] = None
                can_hold[b_i] = True
                prev_states[b_i] = np.zeros(args.state_size, dtype=np.float32)
                prev_states[b_i, 44] = 1.0  # hold_empty=1
                if args.state_size == 63:
                    prev_states[b_i, 62] = 1.0  # opening_phase=1.0 at reset
                env_scores[b_i] = 0.0
                env_lines[b_i] = 0
                env_tetrises[b_i] = 0
                env_all_clears[b_i] = 0
                env_hold_tets[b_i] = 0
                env_hold_uses[b_i] = 0
                env_steps[b_i] = 0

        boards = next_boards

        # Add batch to DualEliteReplay
        replay.add_batch(
            np.array(trans_s, dtype=np.float32),
            np.array(trans_ns, dtype=np.float32),
            np.array(trans_r, dtype=np.float32),
            np.array(trans_d, dtype=np.float32),
        )

        # ── Stratified Mini-Batch SGD on Metal GPU ──
        if global_step % args.train_freq == 0 and replay.total_size >= args.train_batch_size:
            for _ in range(args.train_batches):
                s_b, ns_b, r_b, d_b = replay.sample_stratified(
                    batch_size=args.train_batch_size, elite_ratio=args.elite_ratio, rng=rng)
                
                # Double DQN update
                nq = mx.minimum(agent.values_mlx(ns_b), target.values_mlx(ns_b))
                y = mx.where(d_b > 0, r_b, r_b + args.discount * nq)
                loss = agent.train_batch(s_b, y, learning_rate=args.lr)

            train_count += 1
            if train_count % args.target_update_freq == 0:
                target.set_weights(agent.get_weights())

        # ── Progress Logging ──
        if completed_episodes >= last_logged_ep + args.log_every or (completed_episodes >= args.episodes and completed_episodes > last_logged_ep):
            last_logged_ep = completed_episodes
            k_n = min(len(scores_hist), args.log_every)
            avg_sc = np.mean(scores_hist[-k_n:])
            avg_ln = np.mean(lines_hist[-k_n:])
            avg_tet = np.mean(tetrises_hist[-k_n:])
            avg_ac = np.mean(all_clears_hist[-k_n:]) if all_clears_hist else 0.0
            avg_htet = np.mean(hold_tet_hist[-k_n:])
            avg_huse = np.mean(hold_use_hist[-k_n:])
            avg_surv = np.mean(surv_hist[-k_n:])
            t_rate = 4.0 * np.sum(tetrises_hist[-k_n:]) / max(1, np.sum(lines_hist[-k_n:])) * 100.0
            elapsed = time.time() - started
            speed = completed_episodes / max(0.1, elapsed)

            print(f"Ep {completed_episodes:5d}/{args.episodes} | Score {avg_sc:6.1f} | Lines {avg_ln:5.1f} | "
                  f"Tetris {avg_tet:4.2f} (HoldStrike {avg_htet:3.1f}, {t_rate:4.1f}%) | "
                  f"AC {avg_ac:4.2f} | HoldUses {avg_huse:4.1f} | Surv {avg_surv:5.1f}/{args.steps} | "
                  f"NormBuf {replay.normal_size:5d}/{args.normal_capacity//1000}k | "
                  f"EliteBuf {replay.elite_size:4d}/{args.elite_capacity//1000}k | Eps {cur_eps:.3f} | {speed:5.1f} ep/s", flush=True)

        # ── Periodic Greedy Evaluation & Checkpoint ──
        if completed_episodes >= last_eval_ep + args.eval_every or (completed_episodes >= args.episodes and completed_episodes > last_eval_ep):
            last_eval_ep = completed_episodes
            metrics = evaluate_greedy(agent, eval_engine, args.state_size, num_games=args.eval_episodes, max_steps=args.steps)
            metric_score = metrics['avg_reward']
            print(f"  [EVAL] Reward={metrics['avg_reward']:.1f} | Score={metrics['avg_score']:.1f} | Surv={metrics['avg_survival']:.1f}/{args.steps} | "
                  f"Tetrises={metrics['avg_tetrises']:.2f} (HoldStrike={metrics['avg_hold_tetrises']:.2f}) | "
                  f"1stPC={metrics.get('avg_1st_pcs', 0.0):.2f} | AC={metrics.get('avg_all_clears', 0.0):.2f} | "
                  f"Holes={metrics['avg_holes']:.2f} | TetrisRate={metrics['tetris_rate']:.1f}%", flush=True)

            if metric_score > best_eval_metric:
                best_eval_metric = metric_score
                agent.save_npz(args.output, metadata={'episodes': completed_episodes, 'metric': metric_score, **metrics})
                print(f"  [SAVED BEST] -> {args.output} (BestReward={metric_score:.1f}, Holes={metrics['avg_holes']:.2f}, 1stPC={metrics.get('avg_1st_pcs', 0.0):.2f}, AC={metrics.get('avg_all_clears', 0.0):.2f}, Tetris={metrics['avg_tetrises']:.2f})", flush=True)

    final_output = args.output.replace('.npz', '_final.npz')
    agent.save_npz(final_output, metadata={'episodes': completed_episodes, 'final': True})
    print(f"  [SAVED FINAL] -> {final_output}")
    print("\nVectorized Elite Training completed successfully!")


if __name__ == '__main__':
    main()
