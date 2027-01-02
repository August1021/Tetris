"""MLX 1v1 Self-Play Battle Trainer.

Trains a 62D Tetris AI through 1v1 self-play and historical opponent sparring:
- 16 concurrent 1v1 battle matches (B=32 parallel environments)
- Identical 7-bag piece streams per pair for fairness
- Guideline garbage attacks, offsetting, and 1-turn delayed insertion
- Stratified Dual-Elite Replay on Metal GPU
- Periodic evaluation vs frozen baseline (ACCEPT_S5_62D_AC_BEST.npz)
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mlx.core as mx
import numpy as np

from src.ai.mlx_model import MLXValueModel
from src.ai.rewards import (
    RewardEvent, REWARD_MODES_V2, s4_hold_v3, s43_buffer_v1)
from tetris_mlx.engine import MLXBatchEngine
from tetris_mlx.context import compute_lookahead_context
from tetris_mlx.battle_engine import (
    BattleArena, compute_battle_features_batch, compute_action_counterfactual_features,
    battle_features_mx, counterfactual_features_mx)
from tools.train_mlx_probe import SevenBagStream
from tetris_mlx.elite_replay import DualEliteReplay, TriEliteReplay
from tools.train_mlx_vectorized_elite import encode_hold_onehot_batch

PIECE_NAMES = ['I', 'O', 'T', 'S', 'Z', 'J', 'L']


def parse_args():
    p = argparse.ArgumentParser(description="MLX 1v1 Self-Play Battle Trainer")
    p.add_argument('--weights', type=str, default='checkpoints/ACCEPT_S9_78D_LR1E5_BATTLE_BEST.npz',
                   help="Initial weights for learner")
    p.add_argument('--baseline', type=str, default='checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz',
                   help="Frozen baseline for periodic benchmark evaluation")
    p.add_argument('--sparring', type=str, default='checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz',
                   help="Historical sparring partner for 20%% of pairs")
    p.add_argument('--anchor-weights', type=str, default=None,
                   help="Model to regularize toward (L2). Use the run's starting weights.")
    p.add_argument('--anchor-reg', type=float, default=0.0,
                   help="L2 penalty pulling weights toward --anchor-weights.")
    p.add_argument('--output', type=str, default='checkpoints/mlx_s9_78d_1024n_battle.npz')
    p.add_argument('--batch-envs', type=int, default=32, help="Must be even (e.g. 32 = 16 pairs)")
    p.add_argument('--state-size', type=int, default=78)
    p.add_argument('--attack-multiplier', type=float, default=2.0)
    p.add_argument('--cheese-curriculum', action='store_true', default=True)
    p.add_argument('--cheese-prob', type=float, default=0.18, help="Probability of starting match with cheese garbage (default: 0.18)")
    p.add_argument('--episodes', type=int, default=5000, help="Total matches to complete")
    p.add_argument('--max-steps', type=int, default=300, help="Max piece placements per match")
    p.add_argument('--normal-capacity', type=int, default=40000)
    p.add_argument('--elite-capacity', type=int, default=12000)
    p.add_argument('--elite-threshold', type=float, default=18.0)
    p.add_argument('--train-batch-size', type=int, default=128)
    p.add_argument('--elite-ratio', type=float, default=0.25)
    # The dredge/defense half of the elite share. sample_stratified defaults it
    # to 0.25 and the trainer never passed it, so 25% of every gradient batch
    # came from the dredge tier no matter what --elite-ratio was set to (that
    # flag only overrides the ATTACK share). Together they are 50% of every
    # batch from elite tiers, undisablable. Default unchanged; exposed for
    # ablation only.
    p.add_argument('--dredge-ratio', type=float, default=0.25)
    p.add_argument('--train-freq', type=int, default=4)
    p.add_argument('--train-batches', type=int, default=1)
    p.add_argument('--target-update-freq', type=int, default=500)
    # Clamp the Double-DQN target y = r + gamma*min(V, Vt) to +-this.
    #
    # On real states V ~ 73 and gamma*V ~ 58, while a step's reward is ~6,
    # so y is ~90% V itself -- the target is a function of the very
    # parameters being fit. That is the feedback loop that makes plain MSE
    # on this target unstable. Earlier fixes bounded the WEIGHTS
    # (anchor=2000), which stabilises by freezing learning; bounding the
    # TARGET leaves the weights free.
    #
    # The bound is interpretable, not tuned: gamma=0.95 gives an effective
    # horizon of 1/(1-gamma)=20 steps, and legitimate income is ~40
    # reward/step, so 20*40 = 800 is the largest value any policy can
    # honestly back up. 0 disables the clamp (legacy behaviour).
    p.add_argument('--target-clip', type=float, default=0.0,
                   help='Clamp the TD target to +-this (0 = off).')
    # 'double' = min(V_online, V_target) (the current default; still contains
    # the online net, so the target stays a function of the fitted parameters).
    # 'target' = V_target alone, which makes the target a fixed function of the
    # state. Exposed because the self-reference is the leading suspect for the
    # instability; see the comment at the update site.
    p.add_argument('--target-mode', type=str, default='double',
                   choices=['double', 'target'])
    p.add_argument('--lr', type=float, default=1.0e-6)
    p.add_argument('--discount', type=float, default=0.95)
    p.add_argument('--epsilon', type=float, default=0.015)
    p.add_argument('--epsilon-min', type=float, default=0.005)
    p.add_argument('--epsilon-decay-episodes', type=int, default=2500)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--eval-matches', type=int, default=512, help='Matches per periodic eval; each batch is played in BOTH seat orders, so the effective sample is 2x batch_pairs per batch. Default 512 gives a usable estimate (CLAUDE.md wants >=400 decisive).')
    p.add_argument('--seed', type=int, default=20260904)
    # Reproduce the pre-fix (aliased) transition: trans_s stored a live numpy
    # VIEW of prev_states that was overwritten before materialisation, so every
    # learner transition had s == ns. That is how the champion and every
    # checkpoint on disk were trained, and it is the ONLY regime where this
    # trainer is stable at lr=1e-5 (memory fix_alone_is_not_a_stronger_bot:
    # with the fix in place it collapses at every lr down to 1e-6).
    # Default off. For A/B-ing a REWARD on the footing that learns, not for
    # producing a promotable model.
    p.add_argument('--legacy-aliased', action='store_true', default=False,
                   help='Store the aliased (s == ns) transition, reproducing the pre-fix trainer. Default off.')
    # Choices come from the reward module's own registry. A hardcoded list here
    # is a second place to forget: s44_goal_v1 was registered and tested but
    # argparse rejected it before the trainer ever started.
    p.add_argument('--reward', type=str, default='s43_buffer_v1',
                   choices=sorted(REWARD_MODES_V2),
                   help='Per-step reward calculator. s43_buffer_v1 credits incoming garbage rows a clear prevented from pushing, prices height continuously, and prices B2B. s4_hold_v3 is the previous calculator, kept for reproducing earlier runs.')
    p.add_argument('--arena-scale', type=float, default=1.0,
                   help="Multiplier on the arena's own match_rewards term (attack*4, offset*5, +-80 match end). Default 1.0 preserves every existing run. It measured 4.4x the v2 step reward, so it dominates what the trainer optimizes; 0.0 isolates the reward calculator.")
    return p.parse_args()


def wilson_interval(wins: int, n: int, z: float = 1.96):
    """95% Wilson score interval over decisive matches."""
    if n <= 0:
        return (0.0, 1.0)
    p = wins / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = (z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def _eval_one_batch(learner, baseline, engine, state_size, max_steps, arena_seed, stream_seed,
                    swap_seats=False):
    """One concurrent batch of greedy matches. Caller pools the results.

    ``swap_seats`` puts the baseline in the even slots instead of the learner.
    Every pair shares one piece stream and the even env is stepped first, so the
    slot is not neutral; a caller that wants an unbiased rate must run both
    orders (see ``evaluate_battle_vs_baseline``).
    """
    B = engine.batch_size
    num_matches = B // 2

    arena = BattleArena(batch_size=B, max_steps=max_steps, rng=np.random.default_rng(arena_seed))
    eval_stream = SevenBagStream(np.random.default_rng(stream_seed), num_matches)
    
    # Fair pairing: pair k has learner at 2k, baseline at 2k+1, sharing identical stream
    raw_pieces = eval_stream.next(max_steps + 20)
    # Duplicate stream across pairs:
    paired_pieces = np.zeros((max_steps + 20, B), dtype=np.int32)
    for p in range(num_matches):
        paired_pieces[:, p * 2] = raw_pieces[:, p]
        paired_pieces[:, p * 2 + 1] = raw_pieces[:, p]

    ctx_np = np.zeros((max_steps + 7, B, 24), dtype=np.float32)
    for b_i in range(B):
        ctx_np[:, b_i, :] = compute_lookahead_context(paired_pieces[:, b_i:b_i+1], steps=max_steps + 7)[:, 0, :]

    boards = mx.zeros((B, 20, 10), dtype=mx.int32)
    hold_pieces = [None] * B
    ptrs = np.zeros(B, dtype=np.int32)

    learner_weights = learner.get_weights_device()
    baseline_weights = baseline.get_weights_device()

    step = 0
    learner_wins = 0
    baseline_wins = 0
    draws = 0
    match_finished = np.zeros(num_matches, dtype=bool)
    learner_attacks = np.zeros(num_matches, dtype=np.int32)
    learner_offsets = np.zeros(num_matches, dtype=np.int32)

    while not np.all(match_finished) and step < max_steps:
        step += 1
        _cols = np.arange(B)
        p_curr = paired_pieces[ptrs, _cols].astype(np.int32)
        p_next = paired_pieces[ptrs + 1, _cols].astype(np.int32)
        ctx_curr = ctx_np[ptrs, _cols].astype(np.float32)

        # Track 1: current piece
        f_curr, v_curr, l_curr, m_curr, off_curr, land_curr = engine.step_compact(
            boards, mx.array(p_curr, dtype=mx.int32))
        ctx_40 = mx.broadcast_to(mx.array(ctx_curr, dtype=mx.float32)[:, None, :], (B, 40, 24))
        h_vec = encode_hold_onehot_batch(hold_pieces)
        h_40 = mx.broadcast_to(mx.array(h_vec, dtype=mx.float32)[:, None, :], (B, 40, 8))

        boards_np = np.asarray(boards, dtype=np.int32)
        if state_size == 78:
            b_feats = compute_battle_features_batch(arena.pending_garbage, arena.b2b, arena.attacks_sent, boards_np, include_downstack=True)
            b_40 = mx.broadcast_to(mx.array(b_feats, dtype=mx.float32)[:, None, :], (B, 40, 12))
            cf_feats = compute_action_counterfactual_features(
                boards_np, np.asarray(l_curr, dtype=np.int32), arena.pending_garbage, arena.b2b,
                attack_multiplier=arena.attack_multiplier, landing_cand=np.asarray(land_curr), off_cand=np.asarray(off_curr))
            cf_40 = mx.array(cf_feats, dtype=mx.float32)
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40, h_40, f_curr[:, :, 20:30], b_40, cf_40], axis=-1)
        elif state_size == 74:
            b_feats = compute_battle_features_batch(arena.pending_garbage, arena.b2b, arena.attacks_sent, boards_np, include_downstack=True)
            b_40 = mx.broadcast_to(mx.array(b_feats, dtype=mx.float32)[:, None, :], (B, 40, 12))
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40, h_40, f_curr[:, :, 20:30], b_40], axis=-1)
        elif state_size == 68:
            b_feats = compute_battle_features_batch(arena.pending_garbage, arena.b2b, arena.attacks_sent, boards_np, include_downstack=False)
            b_40 = mx.broadcast_to(mx.array(b_feats, dtype=mx.float32)[:, None, :], (B, 40, 6))
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40, h_40, f_curr[:, :, 20:30], b_40], axis=-1)
        else:
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40, h_40, f_curr[:, :, 20:30]], axis=-1)
        flat_curr = all_curr.reshape((B * 40, state_size))

        # Evaluate learner (even envs) and baseline (odd envs)
        in_learner = flat_curr if learner_weights[0].shape[0] == state_size else flat_curr[:, :learner_weights[0].shape[0]]
        in_baseline = flat_curr[:, :baseline_weights[0].shape[0]]
        vals_learner = MLXValueModel.values_from_weights(mx, in_learner, learner_weights).reshape((B, 40))
        vals_baseline = MLXValueModel.values_from_weights(mx, in_baseline, baseline_weights).reshape((B, 40))

        even_mask = mx.arange(B)[:, None] % 2 == 0
        # Which seat the learner occupies. Swapping is what makes the reported
        # rate an average over seats rather than a measurement of one of them.
        learner_in_even = not swap_seats
        if learner_in_even:
            vals_curr = mx.where(even_mask, vals_learner, vals_baseline)
        else:
            vals_curr = mx.where(even_mask, vals_baseline, vals_learner)
        vals_curr = mx.where(v_curr, vals_curr, mx.array(-1e30, dtype=mx.float32))

        best_pick_curr = mx.argmax(vals_curr, axis=1)
        best_val_curr = mx.take_along_axis(vals_curr, best_pick_curr[:, None], axis=1)[:, 0]

        # Track 2: hold piece
        p_swap = np.array([
            (p_next[b_i] if hold_pieces[b_i] is None else hold_pieces[b_i])
            for b_i in range(B)
        ], dtype=np.int32)
        swap_ctx = np.array([
            (ctx_np[ptrs[b_i] + 1, b_i] if hold_pieces[b_i] is None else ctx_curr[b_i])
            for b_i in range(B)
        ], dtype=np.float32)

        f_swap, v_swap, l_swap, m_swap, off_swap, land_swap = engine.step_compact(
            boards, mx.array(p_swap, dtype=mx.int32))
        ctx_40_s = mx.broadcast_to(mx.array(swap_ctx, dtype=mx.float32)[:, None, :], (B, 40, 24))
        h_vec_s = encode_hold_onehot_batch([p_curr[b_i] for b_i in range(B)])
        h_40_s = mx.broadcast_to(mx.array(h_vec_s, dtype=mx.float32)[:, None, :], (B, 40, 8))
        if state_size == 78:
            cf_swap_feats = compute_action_counterfactual_features(
                boards_np, np.asarray(l_swap, dtype=np.int32), arena.pending_garbage, arena.b2b,
                attack_multiplier=arena.attack_multiplier, landing_cand=np.asarray(land_swap), off_cand=np.asarray(off_swap))
            cf_40_s = mx.array(cf_swap_feats, dtype=mx.float32)
            all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_s, h_40_s, f_swap[:, :, 20:30], b_40, cf_40_s], axis=-1)
        elif state_size == 74:
            all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_s, h_40_s, f_swap[:, :, 20:30], b_40], axis=-1)
        elif state_size == 68:
            all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_s, h_40_s, f_swap[:, :, 20:30], b_40], axis=-1)
        else:
            all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_s, h_40_s, f_swap[:, :, 20:30]], axis=-1)
        flat_swap = all_swap.reshape((B * 40, state_size))

        in_l_swap = flat_swap if learner_weights[0].shape[0] == state_size else flat_swap[:, :learner_weights[0].shape[0]]
        in_b_swap = flat_swap[:, :baseline_weights[0].shape[0]]
        vals_l_swap = MLXValueModel.values_from_weights(mx, in_l_swap, learner_weights).reshape((B, 40))
        vals_b_swap = MLXValueModel.values_from_weights(mx, in_b_swap, baseline_weights).reshape((B, 40))
        if learner_in_even:
            vals_swap = mx.where(even_mask, vals_l_swap, vals_b_swap)
        else:
            vals_swap = mx.where(even_mask, vals_b_swap, vals_l_swap)
        vals_swap = mx.where(v_swap, vals_swap, mx.array(-1e30, dtype=mx.float32))

        best_pick_swap = mx.argmax(vals_swap, axis=1)
        best_val_swap = mx.take_along_axis(vals_swap, best_pick_swap[:, None], axis=1)[:, 0]

        use_hold = (best_val_swap > best_val_curr)
        use_hold_np = np.asarray(use_hold, dtype=bool)

        chosen_picks = mx.where(use_hold, best_pick_swap, best_pick_curr)
        placed_pieces = mx.where(use_hold, mx.array(p_swap, dtype=mx.int32), mx.array(p_curr, dtype=mx.int32))
        m_used = mx.where(use_hold[:, None, None], m_swap, m_curr)
        off_used = mx.where(use_hold[:, None, None, None], off_swap, off_curr)
        land_used = mx.where(use_hold[:, None], land_swap, land_curr)
        v_used = mx.where(use_hold[:, None], v_swap, v_curr)

        next_boards, _, _ = engine.select_board(
            boards, placed_pieces, chosen_picks, m_used, off_used, land_used, v_used)
        mx.eval(next_boards)

        l_chosen = mx.where(use_hold[:, None], l_swap, l_curr)
        lines_cleared = np.asarray(mx.take_along_axis(l_chosen, chosen_picks[:, None], axis=1)[:, 0], dtype=np.int32)
        f_chosen = mx.where(use_hold[:, None, None], f_swap, f_curr)
        total_filled = np.asarray(mx.take_along_axis(f_chosen[:, :, 3], chosen_picks[:, None], axis=1)[:, 0], dtype=np.float32)
        is_pc = (lines_cleared > 0) & (total_filled == 0.0)

        v_chosen = np.asarray(mx.take_along_axis(v_used, chosen_picks[:, None], axis=1)[:, 0], dtype=bool)
        top_outs = ~v_chosen

        for b_i in range(B):
            if use_hold_np[b_i]:
                hold_pieces[b_i] = int(p_curr[b_i])
                if hold_pieces[b_i] is None:
                    ptrs[b_i] += 1
            ptrs[b_i] += 1

        # Process battle step in arena
        boards_np = np.asarray(next_boards, dtype=np.int32)
        updated_boards, atks, dredged, match_dones, _ = arena.process_step(
            boards_np, lines_cleared, is_pc, top_outs)

        boards = mx.array(updated_boards, dtype=mx.int32)

        for p in range(num_matches):
            if not match_finished[p] and match_dones[p * 2]:
                match_finished[p] = True
                p_a = p * 2
                p_b = p * 2 + 1
                dead_a = bool(top_outs[p_a])
                dead_b = bool(top_outs[p_b])
                # Map seat -> role. Counting on the seat index alone would
                # report the learner's wins as baseline wins when seats are
                # swapped, which is exactly the bias this option exists to
                # average out.
                if learner_in_even:
                    dead_learner, dead_other = dead_a, dead_b
                    seat_learner = p_a
                else:
                    dead_learner, dead_other = dead_b, dead_a
                    seat_learner = p_b
                if dead_learner and not dead_other:
                    baseline_wins += 1
                elif dead_other and not dead_learner:
                    learner_wins += 1
                else:
                    draws += 1
                # Report the LEARNER's stats, not seat A's. Under swap_seats
                # seat A is the baseline, so reading p_a would attribute the
                # opponent's attacks to the learner and skew avg_attacks.
                learner_attacks[p] = arena.attacks_sent[seat_learner]
                learner_offsets[p] = arena.attacks_offset[seat_learner]

    for p in range(num_matches):
        if not match_finished[p]:
            draws += 1
            seat_learner = p * 2 if learner_in_even else p * 2 + 1
            learner_attacks[p] = arena.attacks_sent[seat_learner]
            learner_offsets[p] = arena.attacks_offset[seat_learner]

    return (learner_wins, baseline_wins, draws, learner_attacks, learner_offsets)


def _compiled_value_forward(states, *weights):
    """Forward pass with the weights threaded as traced inputs.

    ``mx.compile`` bakes any closed-over *array* into the graph as a constant,
    so the weight tensors must arrive as arguments or the compiled function
    would keep serving the policy that happened to be live at trace time. The
    ``mx`` module itself is deliberately captured from the enclosing scope and
    not taken as a parameter: a module-valued parameter would be traced, which
    shifts every positional argument by one.
    """
    return MLXValueModel.apply_weights(mx, states, list(weights))[:, 0]


def evaluate_battle_vs_baseline(learner, baseline, engine, state_size,
    num_matches=32, max_steps=300):
    """Seat-swapped win rate of `learner` against `baseline`.

    Two properties this needs to be a usable strength estimate, both of which
    the previous version lacked:

    * **Seats are swapped.** The even env of each pair is stepped first and both
      share one piece stream, so the slot is not neutral. Every batch is played
      twice, once in each order, and the results pooled.

    * **The arena seed varies per batch.** It used to be `1000 + i`, so the
      number of independent arena draws grew only one per 32 matches. With the
      old default of 32 matches that was a *single* seed, and the estimate was
      dominated by that seed's luck: the S9 champion read 43.8% at n=32 and
      56.2% at n=2048, against a seat-swapped tournament value of 60.8%.

    Size `num_matches` to what you intend to conclude -- CLAUDE.md requires
    >=400 decisive matches for a single-digit effect, and at n=32 a model of
    true strength 0.60 clears `ci_low > 50` only ~21% of the time.
    """
    B = engine.batch_size
    batch_pairs = B // 2
    # Two seat orders per batch, so a "batch" here is 2 * batch_pairs matches.
    n_batches = max(1, int(np.ceil(num_matches / (2 * batch_pairs))))
    total_l = total_b = total_d = 0
    atk_parts, off_parts = [], []
    for i in range(n_batches):
        for swap in (False, True):
            r = _eval_one_batch(
                learner, baseline, engine, state_size, max_steps,
                arena_seed=1000 + 2 * i + int(swap),
                stream_seed=2000 + 2 * i + int(swap),
                swap_seats=swap)
            total_l += r[0]
            total_b += r[1]
            total_d += r[2]
            atk_parts.append(r[3])
            off_parts.append(r[4])

    decisive = total_l + total_b
    win_rate = 100.0 * total_l / max(1, total_l + total_b + total_d)
    lo, hi = wilson_interval(total_l, decisive)
    all_atk = np.concatenate(atk_parts) if atk_parts else np.zeros(1)
    all_off = np.concatenate(off_parts) if off_parts else np.zeros(1)
    return {
        'win_rate': win_rate,
        'learner_wins': total_l,
        'baseline_wins': total_b,
        'draws': total_d,
        'avg_attacks': float(np.mean(all_atk)),
        'avg_offsets': float(np.mean(all_off)),
        'win_rate_ci_low': 100.0 * lo,
        'win_rate_ci_high': 100.0 * hi,
    }


def main():
    args = parse_args()
    # The per-step reward calculator. Both stay selectable so a new reward
    # can be compared against the previous one on identical seeds rather
    # than by rewriting history.
    # Look the mode up in the registry the reward module itself publishes, so a
    # newly registered mode is selectable here without a second edit. The old
    # two-entry literal silently made every other mode a KeyError -- including
    # s44_goal_v1, which is registered and tested but was unreachable from the
    # trainer that has to run it.
    reward_fn = REWARD_MODES_V2.get(args.reward)
    if reward_fn is None:
        raise SystemExit(
            'unknown --reward %r; registered modes: %s'
            % (args.reward, ', '.join(sorted(REWARD_MODES_V2))))
    B = args.batch_envs
    num_pairs = B // 2

    print("=" * 76)
    print(f"MLX 1v1 Self-Play Battle Trainer ({num_pairs} Concurrent Arenas, B={B})")
    print(f"Learner Weights : {args.weights}")
    print(f"Baseline Match  : {args.baseline}")
    print(f"Sparring Partner: {args.sparring}")
    print(f"State Size      : {args.state_size}D | Target Matches: {args.episodes}")
    print("=" * 76)

    # 1. Initialize MLX Agent & Models
    agent = MLXValueModel.from_npz(args.weights, expect_state_size=args.state_size)
    target = MLXValueModel.from_npz(args.weights, expect_state_size=args.state_size)
    baseline = MLXValueModel.from_npz(args.baseline, expect_state_size=None)
    sparring = MLXValueModel.from_npz(args.sparring, expect_state_size=None)

    anchor_weights_mlx = None
    if args.anchor_weights is not None:
        _a = MLXValueModel.from_npz(args.anchor_weights)
        anchor_weights_mlx = _a.get_weights_device()
        print(f"Anchor (L2, lambda={args.anchor_reg}): {args.anchor_weights}")

    engine = MLXBatchEngine(B, feature_size=30)
    value_fwd = mx.compile(_compiled_value_forward)
    arena = BattleArena(batch_size=B, max_steps=args.max_steps, rng=np.random.default_rng(args.seed),
                        attack_multiplier=args.attack_multiplier, cheese_curriculum=args.cheese_curriculum)
    rng = np.random.default_rng(args.seed)

    # Replay Buffer
    if args.state_size == 78:
        replay = TriEliteReplay(
            normal_capacity=args.normal_capacity,
            attack_capacity=args.elite_capacity,
            dredge_capacity=args.elite_capacity,
            state_size=args.state_size,
            attack_threshold=args.elite_threshold,
        )
    else:
        replay = DualEliteReplay(
            normal_capacity=args.normal_capacity,
            elite_capacity=args.elite_capacity,
            state_size=args.state_size,
            elite_threshold=args.elite_threshold,
        )

    # Match streaming setup: pairs share identical 7-bag stream
    stream = SevenBagStream(rng, num_pairs)
    chunk_len = 1000
    raw_pairs = stream.next(chunk_len + 14)
    raw_pieces = np.zeros((chunk_len + 14, B), dtype=np.int32)
    for p in range(num_pairs):
        raw_pieces[:, p * 2] = raw_pairs[:, p]
        raw_pieces[:, p * 2 + 1] = raw_pairs[:, p]

    ctx_np = np.zeros((chunk_len + 7, B, 24), dtype=np.float32)
    for b_i in range(B):
        ctx_np[:, b_i, :] = compute_lookahead_context(raw_pieces[:, b_i:b_i+1], steps=chunk_len + 7)[:, 0, :]

    boards = mx.zeros((B, 20, 10), dtype=mx.int32)
    hold_pieces = [None] * B
    can_hold = np.ones(B, dtype=bool)
    ptrs = np.zeros(B, dtype=np.int32)
    prev_states = np.zeros((B, args.state_size), dtype=np.float32)
    for b_i in range(B):
        prev_states[b_i, 44] = 1.0  # hold_empty=1

    # Pair assignment:
    # 80% pairs (0..12): Self-Play (Learner vs Learner)
    # 20% pairs (13..15): Sparring (Learner vs Sparring Partner)
    sparring_pairs = set(range(int(num_pairs * 0.8), num_pairs))

    completed_matches = 0
    last_logged_m = 0
    last_eval_m = 0
    best_eval_win_rate = -1.0
    global_step = 0
    train_count = 0
    # Diagnostics for the TD regression. There was no visibility into
    # this at all: the progress line is self-play win rate (structural)
    # and [EVAL vs BASELINE] is n=128, so a run could be flat for 6000
    # matches without saying why. v_ema tracks the value scale, r_ema
    # the reward scale, and |err| the fit.
    diag_v_ema = 0.0
    diag_r_ema = 0.0
    diag_err_ema = 0.0
    started = time.time()

    # Recorded on every save so the checkpoint states the run that produced
    # it rather than inheriting the seed's parameters.
    run_params = {
        'lr': args.lr, 'seed': args.seed, 'discount': args.discount,
        'epsilon_start': args.epsilon, 'epsilon_min': args.epsilon_min,
        'train_batch_size': args.train_batch_size,
        'target_update_every': args.target_update_freq,
        'target_clip': args.target_clip,
        'target_mode': args.target_mode,
        'episodes': args.episodes, 'batch_envs': args.batch_envs,
        'anchor_reg': args.anchor_reg,
        'anchor_weights': str(args.anchor_weights) if args.anchor_weights else 'none',
        'initial_weights': str(args.weights),
        'baseline': str(args.baseline),
        # Recorded so a checkpoint says which reward produced it. The 61 battle
        # checkpoints on disk all claim 's2_v2' because this key was absent and
        # the value was inherited from an ancestor; none of them used s2_v2.
        'reward_mode': args.reward,
    }

    print(f"Battle Arena ready. Self-play pairs: {num_pairs - len(sparring_pairs)} | Sparring pairs: {len(sparring_pairs)}")

    while completed_matches < args.episodes:
        global_step += 1
        cur_eps = max(args.epsilon_min,
                      args.epsilon - (args.epsilon - args.epsilon_min) * (completed_matches / max(1, args.epsilon_decay_episodes)))

        # Refill piece stream if chunk exhausted
        if np.max(ptrs) >= chunk_len:
            raw_pairs = stream.next(chunk_len + 14)
            for p in range(num_pairs):
                raw_pieces[:, p * 2] = raw_pairs[:, p]
                raw_pieces[:, p * 2 + 1] = raw_pairs[:, p]
            for b_i in range(B):
                ctx_np[:, b_i, :] = compute_lookahead_context(raw_pieces[:, b_i:b_i+1], steps=chunk_len + 7)[:, 0, :]
            ptrs[:] = 0

        # Fancy indexing instead of a per-env list comprehension. `ptrs` is an
        # int32 array and each env reads its own column of `raw_pieces`, so
        # `raw_pieces[ptrs, arange(B)]` gathers all B in one C-level call.
        _cols = np.arange(B)
        p_curr = raw_pieces[ptrs, _cols].astype(np.int32)
        p_next = raw_pieces[ptrs + 1, _cols].astype(np.int32)
        ctx_curr = ctx_np[ptrs, _cols].astype(np.float32)

        # ── Vectorized Action Evaluation on GPU ──
        # Track 1: Current Piece
        f_curr, v_curr, l_curr, m_curr, off_curr, land_curr = engine.step_compact(
            boards, mx.array(p_curr, dtype=mx.int32))
        ctx_40 = mx.broadcast_to(mx.array(ctx_curr, dtype=mx.float32)[:, None, :], (B, 40, 24))
        h_vec = encode_hold_onehot_batch(hold_pieces)
        h_40 = mx.broadcast_to(mx.array(h_vec, dtype=mx.float32)[:, None, :], (B, 40, 8))
        
        if args.state_size == 78:
            # Features stay on the device: `boards` is already an MLX array, and
            # `l_curr`/`land_curr` are device tensors from the fused kernel, so
            # the CPU twins below would only add host round-trips.
            pending_mx = mx.array(arena.pending_garbage.astype(np.float32))
            b2b_mx = mx.array(arena.b2b.astype(np.int32))
            atk_mx = mx.array(arena.attacks_sent.astype(np.float32))
            b_40 = mx.broadcast_to(
                battle_features_mx(mx, pending_mx, b2b_mx, atk_mx, boards, True)[:, None, :],
                (B, 40, 12))
            cf_40 = counterfactual_features_mx(
                mx, boards, l_curr, pending_mx, b2b_mx, arena.attack_multiplier, landing_cand=land_curr)
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40, h_40, f_curr[:, :, 20:30], b_40, cf_40], axis=-1)
        elif args.state_size == 74:
            boards_np = np.asarray(boards, dtype=np.int32)
            b_feats = compute_battle_features_batch(arena.pending_garbage, arena.b2b, arena.attacks_sent, boards_np, include_downstack=True)
            b_40 = mx.broadcast_to(mx.array(b_feats, dtype=mx.float32)[:, None, :], (B, 40, 12))
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40, h_40, f_curr[:, :, 20:30], b_40], axis=-1)
        elif args.state_size == 68:
            boards_np = np.asarray(boards, dtype=np.int32)
            b_feats = compute_battle_features_batch(arena.pending_garbage, arena.b2b, arena.attacks_sent, boards_np, include_downstack=False)
            b_40 = mx.broadcast_to(mx.array(b_feats, dtype=mx.float32)[:, None, :], (B, 40, 6))
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40, h_40, f_curr[:, :, 20:30], b_40], axis=-1)
        else:
            all_curr = mx.concatenate([f_curr[:, :, :20], ctx_40, h_40, f_curr[:, :, 20:30]], axis=-1)
        flat_curr = all_curr.reshape((B * 40, args.state_size))

        # Model dispatch:
        # Learner plays all even envs (2*k), plus odd envs for self-play pairs
        learner_weights = agent.get_weights_device()
        sparring_weights = sparring.get_weights_device()

        in_learner = flat_curr if learner_weights[0].shape[0] == args.state_size else flat_curr[:, :learner_weights[0].shape[0]]
        in_sparring = flat_curr[:, :sparring_weights[0].shape[0]]

        vals_learner = value_fwd(in_learner, *learner_weights).reshape((B, 40))
        vals_sparring = value_fwd(in_sparring, *sparring_weights).reshape((B, 40))

        # Build mask for who uses sparring partner
        is_sparring_env = np.zeros(B, dtype=bool)
        for sp in sparring_pairs:
            is_sparring_env[sp * 2 + 1] = True
        is_sp_mx = mx.array(is_sparring_env[:, None], dtype=mx.bool_)

        vals_curr = mx.where(is_sp_mx, vals_sparring, vals_learner)
        vals_curr = mx.where(v_curr, vals_curr, mx.array(-1e30, dtype=mx.float32))

        best_pick_curr = mx.argmax(vals_curr, axis=1)
        best_val_curr = mx.take_along_axis(vals_curr, best_pick_curr[:, None], axis=1)[:, 0]

        # Track 2: Hold Piece
        p_swap = np.array([
            (p_next[b_i] if hold_pieces[b_i] is None else hold_pieces[b_i])
            for b_i in range(B)
        ], dtype=np.int32)
        swap_ctx = np.array([
            (ctx_np[ptrs[b_i] + 1, b_i] if hold_pieces[b_i] is None else ctx_curr[b_i])
            for b_i in range(B)
        ], dtype=np.float32)

        f_swap, v_swap, l_swap, m_swap, off_swap, land_swap = engine.step_compact(
            boards, mx.array(p_swap, dtype=mx.int32))
        ctx_40_s = mx.broadcast_to(mx.array(swap_ctx, dtype=mx.float32)[:, None, :], (B, 40, 24))
        h_vec_s = encode_hold_onehot_batch([p_curr[b_i] for b_i in range(B)])
        h_40_s = mx.broadcast_to(mx.array(h_vec_s, dtype=mx.float32)[:, None, :], (B, 40, 8))
        if args.state_size == 78:
            cf_40_s = counterfactual_features_mx(
                mx, boards, l_swap, pending_mx, b2b_mx, arena.attack_multiplier, landing_cand=land_swap)
            all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_s, h_40_s, f_swap[:, :, 20:30], b_40, cf_40_s], axis=-1)
        elif args.state_size == 74:
            all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_s, h_40_s, f_swap[:, :, 20:30], b_40], axis=-1)
        elif args.state_size == 68:
            all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_s, h_40_s, f_swap[:, :, 20:30], b_40], axis=-1)
        else:
            all_swap = mx.concatenate([f_swap[:, :, :20], ctx_40_s, h_40_s, f_swap[:, :, 20:30]], axis=-1)
        flat_swap = all_swap.reshape((B * 40, args.state_size))

        in_l_swap = flat_swap if learner_weights[0].shape[0] == args.state_size else flat_swap[:, :learner_weights[0].shape[0]]
        in_sp_swap = flat_swap[:, :sparring_weights[0].shape[0]]

        vals_l_swap = value_fwd(in_l_swap, *learner_weights).reshape((B, 40))
        vals_sp_swap = value_fwd(in_sp_swap, *sparring_weights).reshape((B, 40))
        vals_swap = mx.where(is_sp_mx, vals_sp_swap, vals_l_swap)
        vals_swap = mx.where(v_swap, vals_swap, mx.array(-1e30, dtype=mx.float32))

        best_pick_swap = mx.argmax(vals_swap, axis=1)
        best_val_swap = mx.take_along_axis(vals_swap, best_pick_swap[:, None], axis=1)[:, 0]

        # Hold decision
        use_hold = (best_val_swap > best_val_curr) & mx.array(can_hold)
        # One barrier here, then read: each np.asarray on a still-lazy tensor
        # pays its own queue flush, and this is the first sync after the swap
        # forward passes, so it was absorbing all of their GPU time alone.
        mx.eval(use_hold)
        use_hold_np = np.asarray(use_hold, dtype=bool)

        chosen_picks = mx.where(use_hold, best_pick_swap, best_pick_curr)
        placed_pieces = mx.where(use_hold, mx.array(p_swap, dtype=mx.int32), mx.array(p_curr, dtype=mx.int32))
        m_used = mx.where(use_hold[:, None, None], m_swap, m_curr)
        off_used = mx.where(use_hold[:, None, None, None], off_swap, off_curr)
        land_used = mx.where(use_hold[:, None], land_swap, land_curr)
        v_used = mx.where(use_hold[:, None], v_swap, v_curr)

        # Exploration (epsilon-greedy) for Learner only.
        #
        # This MUST stay interleaved. The obvious "optimisation" -- draw all
        # `rng.random(n)` up front, then call rng.choice for the explorers --
        # was tried and REVERTED: the original consumes the stream as
        # random(), choice(), random(), choice(), ..., so batching the draws
        # changes which action each exploring env picks (measured: 12-17 of 128
        # envs differ per step, and downstream draws diverge too). `rng.random(n)`
        # is stream-identical to n sequential draws only when nothing else is
        # interleaved between them.
        chosen_picks_np = np.asarray(chosen_picks, dtype=np.int32)
        v_np = np.asarray(v_used, dtype=bool)
        for b_i in range(B):
            if not is_sparring_env[b_i] and rng.random() < cur_eps:
                valid_actions = np.where(v_np[b_i])[0]
                if len(valid_actions) > 0:
                    chosen_picks_np[b_i] = int(rng.choice(valid_actions))
        chosen_picks = mx.array(chosen_picks_np, dtype=mx.int32)

        # Execute on Metal GPU
        next_boards, _, _ = engine.select_board(
            boards, placed_pieces, chosen_picks, m_used, off_used, land_used, v_used)

        l_chosen = mx.where(use_hold[:, None], l_swap, l_curr)
        lines_c = mx.take_along_axis(l_chosen, chosen_picks[:, None], axis=1)[:, 0]
        f_chosen = mx.where(use_hold[:, None, None], f_swap, f_curr)
        filled_c = mx.take_along_axis(f_chosen[:, :, 3], chosen_picks[:, None], axis=1)[:, 0]
        valid_c = mx.take_along_axis(v_used, chosen_picks[:, None], axis=1)[:, 0]
        next_states_f = mx.where(use_hold[:, None, None], all_swap, all_curr)
        next_states_chosen = mx.take_along_axis(next_states_f, chosen_picks[:, None, None], axis=1)[:, 0, :]
        # Single barrier for every tensor read in this step, rather than one
        # queue flush per np.asarray.
        mx.eval(next_boards, lines_c, filled_c, valid_c, next_states_chosen)

        lines_cleared = np.asarray(lines_c, dtype=np.int32)
        total_filled = np.asarray(filled_c, dtype=np.float32)
        is_pc = (lines_cleared > 0) & (total_filled == 0.0)
        v_chosen = np.asarray(valid_c, dtype=bool)
        top_outs = ~v_chosen

        # Update holds & pointers.
        #
        # Vectorised from a per-env loop. The loop body reduces to exactly this:
        # `can_hold[b_i] = False` was overwritten by `can_hold[b_i] = True` two
        # lines later, and `if hold_pieces[b_i] is None` was unreachable because
        # the preceding statement had just assigned `int(p_curr[b_i])`. Both
        # branches are preserved in behaviour (can_hold ends all-True, ptrs
        # increments for every env); only the redundant work is gone.
        for b_i in np.nonzero(use_hold_np)[0]:
            hold_pieces[b_i] = int(p_curr[b_i])
        can_hold[:] = True
        ptrs += 1

        # Extract next states for replay (already evaluated above)
        next_states_np = np.asarray(next_states_chosen, dtype=np.float32)

        # Process battle step in arena
        boards_np = np.asarray(next_boards, dtype=np.int32)
        # Snapshot the incoming queue BEFORE process_step resolves it.
        # process_step both cancels pending against this turn's attack and
        # pushes the remainder onto the board, so afterwards the value no
        # longer describes the decision that was just made. The reward needs
        # the pre-resolution queue to credit a clear that blocked the push.
        pending_before = arena.pending_garbage.copy()
        b2b_before = arena.b2b.copy()
        # Snapshot the outcome counters BEFORE process_step. The arena is the
        # only component that knows who won: it re-checks `top_outs` after the
        # garbage push, so a player killed by an incoming wave lost even though
        # their own placement was legal. Diffing these cumulative counters is
        # what makes RewardEvent.win / .loss reachable at all -- they were never
        # set before, which silently left S43_WIN / S43_LOSS as dead code and
        # made every death fall through to the -60 terminal term instead.
        wins_before = arena.wins.copy()
        losses_before = arena.losses.copy()
        updated_boards, atks, dredged, match_dones, battle_rewards = arena.process_step(
            boards_np, lines_cleared, is_pc, top_outs)

        # ── Compute Rewards & Collect Learner Transitions ──
        #
        # `prev_states` MUST be snapshotted before this loop. The loop's last
        # statement overwrites every row with its next state, and the old code
        # appended `prev_states[b_i]` -- a numpy VIEW into that array. The view
        # was not materialised until `np.array(trans_s)` far below, by which
        # point the overwrite had already landed, so every learner transition
        # stored s == ns. The network was being asked to regress a target
        # computed from the very state it was handed.
        #
        # Snapshotting also lets the loop iterate only learner envs and read
        # pre-states without a per-row copy.
        pre_states_snapshot = prev_states.copy()
        # --legacy-aliased: store the pre-fix transition. `prev_states` is
        # overwritten at the bottom of this loop, so appending it without a
        # copy stores a view that materialises as the NEXT state -- every
        # learner transition then has s == ns. Reproduces the trainer that
        # produced the champion; see the flag's help.
        _src = prev_states if args.legacy_aliased else pre_states_snapshot
        trans_s, trans_ns, trans_r, trans_d = [], [], [], []
        trans_dredge = []

        for b_i in np.nonzero(~is_sparring_env)[0]:
            is_valid = bool(v_chosen[b_i])
            nl = int(lines_cleared[b_i])
            max_h = float(next_states_np[b_i, 4])
            holes_after = int(next_states_np[b_i, 1])
            p_name = PIECE_NAMES[int(placed_pieces[b_i])]
            # Outcome for THIS step, from the arena's own bookkeeping.
            # A garbage push can kill a player whose own placement was
            # legal, so this must be the counter diff, not is_valid.
            won = int(arena.wins[b_i]) > int(wins_before[b_i])
            lost = int(arena.losses[b_i]) > int(losses_before[b_i])

            if not is_valid:
                r_ev = RewardEvent(valid_placement=False, terminal=True,
                    max_height=20.0, win=won, loss=lost)
                r_base = reward_fn(r_ev)['total']
            else:
                r_ev = RewardEvent(
                    valid_placement=True, lines_cleared=nl, max_height=max_h,
                    holes=holes_after, perfect_clear=bool(is_pc[b_i]),
                    from_hold=bool(use_hold_np[b_i]), piece_type=p_name,
                    pre_state=prev_states[b_i], next_state=next_states_np[b_i],
                    pending_garbage=int(pending_before[b_i]),
                    b2b_before=int(b2b_before[b_i]),
                    win=won, loss=lost,
                    garbage_cleared=int(dredged[b_i]),
                )
                r_base = reward_fn(r_ev)['total']

            # --arena-scale multiplies the arena's own match_rewards term. It is
            # an ATTACK-VOLUME bias with no reward-mode awareness (attack*4,
            # offset*5, +-80 on match end) and measured 4.4x the v2 step reward
            # (26.63 vs 6.05 per env-step over 50715 calls), so it, not the
            # calculator, is what the trainer mostly optimizes. Scaling it is how
            # that claim gets tested rather than assumed.
            r_total = r_base + args.arena_scale * float(battle_rewards[b_i])
            d = bool(match_dones[b_i])

            # Check if this transition is an elite dredge or defense action
            # S9.1 strict filtering: reject flat 1-line clearing, only accept multi-line dredge or heavy offset
            is_drg = (int(dredged[b_i]) >= 2) or (int(dredged[b_i]) >= 1 and nl >= 2) or (float(battle_rewards[b_i]) >= 16.0 and nl > 0)

            trans_ns.append(next_states_np[b_i])
            trans_s.append(_src[b_i])
            trans_r.append(r_total)
            trans_d.append(1.0 if d else 0.0)
            trans_dredge.append(is_drg)

        # Whole-array write; equivalent to the per-row assignment it replaces
        # (each row is read for its pre-state before any row is overwritten).
        prev_states[:] = next_states_np

        # Reset matched pairs that finished
        zero_board = mx.zeros((1, 20, 10), dtype=mx.int32)
        for p in range(num_pairs):
            p_a = p * 2
            p_b = p * 2 + 1
            if match_dones[p_a]:
                completed_matches += 1
                # Dynamic two-phase curriculum:
                # First 300 matches: 10% cheese to lock in Tetris well stacking
                # Remaining matches: ramp up to args.cheese_prob (default 20%) for battle defense
                cur_cheese_prob = 0.10 if completed_matches < 300 else args.cheese_prob
                use_cheese = args.cheese_curriculum and (rng.random() < cur_cheese_prob)
                cheese_b = arena.generate_cheese_board(num_rows=int(rng.integers(4, 9))) if use_cheese else np.zeros((20, 10), dtype=np.int32)

                for env_i in (p_a, p_b):
                    updated_boards[env_i] = cheese_b.copy()
                    hold_pieces[env_i] = None
                    can_hold[env_i] = True
                    prev_states[env_i] = np.zeros(args.state_size, dtype=np.float32)
                    prev_states[env_i, 44] = 1.0

        boards = mx.array(updated_boards, dtype=mx.int32)

        # Add to Replay
        if trans_s:
            s_arr = np.array(trans_s, dtype=np.float32)
            ns_arr = np.array(trans_ns, dtype=np.float32)
            r_arr = np.array(trans_r, dtype=np.float32)
            d_arr = np.array(trans_d, dtype=np.float32)
            if args.state_size == 78 and isinstance(replay, TriEliteReplay):
                replay.add_batch(s_arr, ns_arr, r_arr, d_arr, is_dredge_or_defense=np.array(trans_dredge, dtype=bool))
            else:
                replay.add_batch(s_arr, ns_arr, r_arr, d_arr)

        # ── Stratified Mini-Batch SGD on Metal GPU ──
        if global_step % args.train_freq == 0 and replay.total_size >= args.train_batch_size:
            for _ in range(args.train_batches):
                s_b, ns_b, r_b, d_b = replay.sample_stratified(
                    batch_size=args.train_batch_size, elite_ratio=args.elite_ratio,
                    rng=rng, dredge_ratio=args.dredge_ratio)
                
                # Target selection. Double DQN takes min(V_online, V_target),
                # which is action selection by the online net and evaluation by
                # the target net -- but the min still CONTAINS the online net,
                # so the regression target remains a function of the parameters
                # being fit. With V ~ 73-91 and gamma=0.95 the target is ~90%
                # V itself, which is the feedback loop plain MSE cannot damp.
                # --target-mode target drops the online net entirely, making the
                # target a genuinely fixed function of s (ordinary DQN); that is
                # the standard remedy and is worth one arm.
                v_agent = agent.values_mlx(ns_b)
                if args.target_mode == 'target':
                    nq = target.values_mlx(ns_b)
                else:
                    nq = mx.minimum(v_agent, target.values_mlx(ns_b))
                y = mx.where(d_b > 0, r_b, r_b + args.discount * nq)
                if args.target_clip > 0.0:
                    y = mx.clip(y, -args.target_clip, args.target_clip)
                _ve = float(mx.mean(v_agent))
                _re = float(mx.mean(r_b))
                _ee = float(mx.mean(mx.abs(y - v_agent)))
                diag_v_ema = _ve if train_count == 0 else 0.99 * diag_v_ema + 0.01 * _ve
                diag_r_ema = _re if train_count == 0 else 0.99 * diag_r_ema + 0.01 * _re
                diag_err_ema = _ee if train_count == 0 else 0.99 * diag_err_ema + 0.01 * _ee
                loss = agent.train_batch(
                    s_b, y, learning_rate=args.lr,
                    anchor_weights=anchor_weights_mlx, anchor_reg=args.anchor_reg)

            train_count += 1
            if train_count % args.target_update_freq == 0:
                target.set_weights(agent.get_weights())

        # ── Progress Logging ──
        if completed_matches >= last_logged_m + args.log_every or completed_matches >= args.episodes:
            last_logged_m = completed_matches
            elapsed = time.time() - started
            speed = completed_matches / max(0.1, elapsed)

            total_wins = int(np.sum(arena.wins[0::2]))
            total_losses = int(np.sum(arena.losses[0::2]))
            total_draws = int(np.sum(arena.draws))
            w_rate = (total_wins / max(1, total_wins + total_losses)) * 100.0
            avg_atk = np.mean(arena.attacks_sent[0::2])
            avg_off = np.mean(arena.attacks_offset[0::2])

            print(f"Match {completed_matches:5d}/{args.episodes} | WinRate {w_rate:5.1f}% "
                  f"(W:{total_wins} L:{total_losses} D:{total_draws}) | "
                  f"AtkSent {avg_atk:5.1f} | AtkOffset {avg_off:4.1f} | "
                  f"NormBuf {replay.normal_size:5d}/{args.normal_capacity//1000}k | "
                  f"EliteBuf {replay.elite_size:4d}/{args.elite_capacity//1000}k | "
                  f"Eps {cur_eps:.3f} | {speed:5.1f} m/s | "
                  f"V {diag_v_ema:6.1f} r {diag_r_ema:6.1f} |e| {diag_err_ema:5.1f}", flush=True)

        # ── Periodic Benchmark vs Baseline ──
        if completed_matches >= last_eval_m + args.eval_every or completed_matches >= args.episodes:
            last_eval_m = completed_matches
            eval_metrics = evaluate_battle_vs_baseline(
                agent, baseline, engine, args.state_size,
                num_matches=args.eval_matches, max_steps=args.max_steps)

            print(f"  [EVAL vs BASELINE] WinRate={eval_metrics['win_rate']:.1f}% "
                  f"(W:{eval_metrics['learner_wins']} L:{eval_metrics['baseline_wins']} D:{eval_metrics['draws']}) | "
                  f"Atks={eval_metrics['avg_attacks']:.1f} | Offsets={eval_metrics['avg_offsets']:.1f}", flush=True)

            # Only promote when BOTH the best seen so far AND
            # distinguishable from the baseline it was measured against.
            # The old rule (win_rate > -1.0) promoted a 0%-win model on the
            # very first evaluation: mlx_s8_68d_marathon.log records 16
            # evals at WinRate=0.0% (W:0 L:1701 D:4), each followed by
            # [SAVED BEST]. A 16-match rate cannot resolve this anyway.
            ci_low = eval_metrics.get('win_rate_ci_low', 0.0)
            better_than_baseline = ci_low > 50.0
            if (better_than_baseline
                    and eval_metrics['win_rate'] > best_eval_win_rate):
                best_eval_win_rate = eval_metrics['win_rate']
                agent.save_npz(args.output, metadata={
                    'matches': completed_matches, **eval_metrics, **run_params})
                print(f"  [SAVED BEST] -> {args.output} (BestWinRate={best_eval_win_rate:.1f}%)", flush=True)

    final_output = args.output.replace('.npz', '_final.npz')
    agent.save_npz(final_output, metadata={
        'matches': completed_matches, 'final': True, **run_params})
    print(f"  [SAVED FINAL] -> {final_output}")
    print("\n1v1 Self-Play Battle Training completed successfully!")


if __name__ == '__main__':
    main()
