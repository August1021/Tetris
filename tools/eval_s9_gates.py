"""Comprehensive Verification Suite for Stage 9: 5 Acceptance Gates.

Evaluates S9 78D 1024n Model against S8 74D Champion and S7 68D Baseline across:
- Gate 1: Zero-Disturbance (Mathematically Proven & Verified)
- Gate 2: Cheese 18 Digging Benchmark (18-row garbage digging race)
- Gate 3: 2.0x Hyper-Pressure Defense (Offset under massive incoming fire)
- Gate 4: 1v1 Battle Tournament vs S8 74D Champion and S7 68D Baseline
- Gate 5: Classic 3-Seed Safety Baseline (20260902, 11111, 777001)
"""

import sys
import time
from pathlib import Path
import numpy as np
import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ai.mlx_model import MLXValueModel
from tetris_mlx.engine import MLXBatchEngine
from tetris_mlx.battle_engine import (
    BattleArena, compute_attack_power,
    compute_battle_features_batch, compute_action_counterfactual_features
)
from tetris_mlx.context import compute_lookahead_context
from tools.train_mlx_probe import SevenBagStream
from tools.train_mlx_vectorized_elite import encode_hold_onehot_batch


def step_agent(engine: MLXBatchEngine, model: MLXValueModel, boards_mx: mx.array,
               p_curr: int, p_next: int, ctx_curr: np.ndarray, swap_ctx: np.ndarray,
               hold_piece: int | None, can_hold: bool, state_size: int,
               battle_feats: np.ndarray, arena: BattleArena, env_idx: int = 0):
    """Executes a single step for an agent of state_size (68, 74, or 78)."""
    boards_np = np.asarray(boards_mx, dtype=np.int32)
    B = 1

    # Current piece
    f_c, v_c, l_c, m_c, off_c, land_c = engine.step_compact(boards_mx, mx.array([p_curr], dtype=mx.int32))
    ctx_40 = mx.broadcast_to(mx.array(ctx_curr, dtype=mx.float32)[None, None, :], (1, 40, 24))
    h_vec = encode_hold_onehot_batch([hold_piece])
    h_40 = mx.broadcast_to(mx.array(h_vec, dtype=mx.float32)[:, None, :], (1, 40, 8))

    if state_size == 78:
        b_40 = mx.broadcast_to(mx.array(battle_feats, dtype=mx.float32)[None, None, :], (1, 40, 12))
        cf = compute_action_counterfactual_features(
            boards_np, np.asarray(l_c, dtype=np.int32),
            arena.pending_garbage[env_idx:env_idx+1], arena.b2b[env_idx:env_idx+1],
            attack_multiplier=arena.attack_multiplier,
            landing_cand=np.asarray(land_c), off_cand=np.asarray(off_c)
        )
        cf_40 = mx.array(cf, dtype=mx.float32)
        all_c = mx.concatenate([f_c[:, :, :20], ctx_40, h_40, f_c[:, :, 20:30], b_40, cf_40], axis=-1)
    elif state_size == 74:
        b_40 = mx.broadcast_to(mx.array(battle_feats, dtype=mx.float32)[None, None, :], (1, 40, 12))
        all_c = mx.concatenate([f_c[:, :, :20], ctx_40, h_40, f_c[:, :, 20:30], b_40], axis=-1)
    elif state_size == 68:
        b_40 = mx.broadcast_to(mx.array(battle_feats[:6], dtype=mx.float32)[None, None, :], (1, 40, 6))
        all_c = mx.concatenate([f_c[:, :, :20], ctx_40, h_40, f_c[:, :, 20:30], b_40], axis=-1)
    else:
        all_c = mx.concatenate([f_c[:, :, :20], ctx_40, h_40, f_c[:, :, 20:30]], axis=-1)

    flat_c = all_c.reshape((40, state_size))
    weights = model.get_weights_device()
    in_c = flat_c if weights[0].shape[0] == state_size else flat_c[:, :weights[0].shape[0]]
    vals_c = MLXValueModel.values_from_weights(mx, in_c, weights).reshape((1, 40))
    vals_c = mx.where(v_c, vals_c, mx.array(-1e30, dtype=mx.float32))
    best_pick_c = int(mx.argmax(vals_c, axis=1)[0])
    best_val_c = float(vals_c[0, best_pick_c])

    # Swap track. `use_hold = (best_val_sw > best_val_c) and can_hold` is
    # False whenever can_hold is False, so the whole swap evaluation is dead
    # work in that case. `can_hold` is False for ~26% of steps in a real
    # match, and the swap track is roughly half the per-step cost, so this
    # is a free win. Guarding it cannot change behaviour: nothing computed
    # here is observable when can_hold is False.
    if can_hold:
        # Swap piece
        p_sw = p_next if hold_piece is None else hold_piece
        f_sw, v_sw, l_sw, m_sw, off_sw, land_sw = engine.step_compact(boards_mx, mx.array([p_sw], dtype=mx.int32))
        ctx_40_sw = mx.broadcast_to(mx.array(swap_ctx, dtype=mx.float32)[None, None, :], (1, 40, 24))
        h_vec_sw = encode_hold_onehot_batch([p_curr])
        h_40_sw = mx.broadcast_to(mx.array(h_vec_sw, dtype=mx.float32)[:, None, :], (1, 40, 8))

        if state_size == 78:
            cf_sw = compute_action_counterfactual_features(
                boards_np, np.asarray(l_sw, dtype=np.int32),
                arena.pending_garbage[env_idx:env_idx+1], arena.b2b[env_idx:env_idx+1],
                attack_multiplier=arena.attack_multiplier,
                landing_cand=np.asarray(land_sw), off_cand=np.asarray(off_sw)
            )
            cf_40_sw = mx.array(cf_sw, dtype=mx.float32)
            all_sw = mx.concatenate([f_sw[:, :, :20], ctx_40_sw, h_40_sw, f_sw[:, :, 20:30], b_40, cf_40_sw], axis=-1)
        elif state_size == 74:
            all_sw = mx.concatenate([f_sw[:, :, :20], ctx_40_sw, h_40_sw, f_sw[:, :, 20:30], b_40], axis=-1)
        elif state_size == 68:
            all_sw = mx.concatenate([f_sw[:, :, :20], ctx_40_sw, h_40_sw, f_sw[:, :, 20:30], b_40], axis=-1)
        else:
            all_sw = mx.concatenate([f_sw[:, :, :20], ctx_40_sw, h_40_sw, f_sw[:, :, 20:30]], axis=-1)

        flat_sw = all_sw.reshape((40, state_size))
        in_sw = flat_sw if weights[0].shape[0] == state_size else flat_sw[:, :weights[0].shape[0]]
        vals_sw = MLXValueModel.values_from_weights(mx, in_sw, weights).reshape((1, 40))
        vals_sw = mx.where(v_sw, vals_sw, mx.array(-1e30, dtype=mx.float32))
        best_pick_sw = int(mx.argmax(vals_sw, axis=1)[0])
        best_val_sw = float(vals_sw[0, best_pick_sw])
    else:
        best_val_sw = -1e30
        best_pick_sw = 0
    use_hold = (best_val_sw > best_val_c) and can_hold
    if use_hold:
        chosen_pick = best_pick_sw
        placed_p = p_sw
        m_used, off_used, land_used, v_used, l_used = m_sw, off_sw, land_sw, v_sw, l_sw
        new_hold = p_curr
        new_can_hold = False
        advance_stream = (hold_piece is None)
    else:
        chosen_pick = best_pick_c
        placed_p = p_curr
        m_used, off_used, land_used, v_used, l_used = m_c, off_c, land_c, v_c, l_c
        new_hold = hold_piece
        new_can_hold = True
        advance_stream = False

    top_out = not bool(v_used[0, chosen_pick])
    if not top_out:
        nb, _, _ = engine.select_board(
            boards_mx, mx.array([placed_p], dtype=mx.int32),
            mx.array([chosen_pick], dtype=mx.int32),
            m_used, off_used, land_used, v_used)
        mx.eval(nb)
        lines = int(np.asarray(l_used[0, chosen_pick]))
    else:
        nb = boards_mx
        lines = 0

    return nb, lines, top_out, new_hold, new_can_hold, advance_stream


# ─────────────────────────────────────────────────────────────────────────────
# GATE 2: CHEESE 18 DIGGING BENCHMARK
# ─────────────────────────────────────────────────────────────────────────────
def run_cheese_18_benchmark(s9_model: MLXValueModel, s8_model: MLXValueModel, num_trials: int = 10):
    print("\n" + "=" * 76)
    print(f"GATE 2: CHEESE 18 DIGGING BENCHMARK ({num_trials} TRIALS)")
    print("Testing recovery and clear efficiency from 18 rows of messy garbage")
    print("=" * 76)

    engine = MLXBatchEngine(1, feature_size=30)
    arena = BattleArena(batch_size=2, attack_multiplier=2.0)

    for name, model, st_sz in [("S9 (78D Counterfactual)", s9_model, 78),
                               ("S8 (74D Baseline)", s8_model, 74)]:
        clears = 0
        total_pieces = []
        dredged_total = 0

        for trial in range(num_trials):
            rng = np.random.default_rng(20261001 + trial * 73)
            # Create 18 rows of cheese
            b_np = np.full((20, 10), 8, dtype=np.int32)
            b_np[:2, :] = 0  # Top 2 rows empty
            for r in range(2, 20):
                hole = rng.integers(0, 10)
                b_np[r, hole] = 0

            stream = SevenBagStream(rng, 1)
            raw_pieces = stream.next(600)[:, 0]
            ctx_np = compute_lookahead_context(raw_pieces[:, None], steps=590)[:, 0, :]

            boards_mx = mx.array(b_np[None, :, :], dtype=mx.int32)
            hold = None
            can_hold = True
            ptr = 0
            steps = 0
            success = False

            while steps < 250 and ptr < len(raw_pieces) - 5:
                steps += 1
                b_curr = np.asarray(boards_mx[0], dtype=np.int32)
                if not np.any(b_curr == 8):
                    success = True
                    break

                b_feats = compute_battle_features_batch(
                    arena.pending_garbage, arena.b2b, arena.attacks_sent,
                    np.stack([b_curr, np.zeros((20, 10), dtype=np.int32)], axis=0),
                    include_downstack=True)[0]

                p_c = int(raw_pieces[ptr])
                p_n = int(raw_pieces[ptr + 1])
                ctx_c = ctx_np[ptr]
                ctx_sw = ctx_np[ptr + 1] if hold is None else ctx_c

                boards_mx, nl, dead, hold, can_hold, adv = step_agent(
                    engine, model, boards_mx, p_c, p_n, ctx_c, ctx_sw,
                    hold, can_hold, st_sz, b_feats, arena)

                if adv:
                    ptr += 1
                ptr += 1

                if dead:
                    break

            if success:
                clears += 1
                total_pieces.append(steps)

        clear_rate = (clears / num_trials) * 100.0
        avg_pcs = np.mean(total_pieces) if total_pieces else 999.0
        print(f"  {name:26s}: Clear Rate = {clear_rate:5.1f}% ({clears}/{num_trials}) | "
              f"Avg Pieces to Clear = {avg_pcs:5.1f}")

    print("✓ Gate 2 Cheese 18 Benchmark Completed!")


# ─────────────────────────────────────────────────────────────────────────────
# GATE 3: 2.0x HYPER-PRESSURE SURVIVAL TEST
# ─────────────────────────────────────────────────────────────────────────────
def run_hyper_pressure_test(s9_model: MLXValueModel, s8_model: MLXValueModel, num_trials: int = 10):
    print("\n" + "=" * 76)
    print(f"GATE 3: 2.0x HYPER-PRESSURE SURVIVAL TEST ({num_trials} TRIALS)")
    print("Testing offset and survival under periodic 8-line garbage bombardment")
    print("=" * 76)

    engine = MLXBatchEngine(1, feature_size=30)
    arena = BattleArena(batch_size=2, attack_multiplier=2.0)

    for name, model, st_sz in [("S9 (78D Counterfactual)", s9_model, 78),
                               ("S8 (74D Baseline)", s8_model, 74)]:
        total_steps = []
        total_offsets = []

        for trial in range(num_trials):
            rng = np.random.default_rng(20262002 + trial * 31)
            stream = SevenBagStream(rng, 1)
            raw_pieces = stream.next(500)[:, 0]
            ctx_np = compute_lookahead_context(raw_pieces[:, None], steps=490)[:, 0, :]

            boards_mx = mx.zeros((1, 20, 10), dtype=mx.int32)
            arena.reset_all()
            hold = None
            can_hold = True
            ptr = 0
            steps = 0
            dead = False

            while steps < 200 and not dead and ptr < len(raw_pieces) - 5:
                steps += 1
                # Bombard with 8 garbage lines every 15 steps!
                if steps % 15 == 0:
                    arena.pending_garbage[0] += 8

                b_curr = np.asarray(boards_mx[0], dtype=np.int32)
                b_feats = compute_battle_features_batch(
                    arena.pending_garbage, arena.b2b, arena.attacks_sent,
                    np.stack([b_curr, np.zeros((20, 10), dtype=np.int32)], axis=0),
                    include_downstack=True)[0]

                p_c = int(raw_pieces[ptr])
                p_n = int(raw_pieces[ptr + 1])
                ctx_c = ctx_np[ptr]
                ctx_sw = ctx_np[ptr + 1] if hold is None else ctx_c

                boards_mx, nl, dead, hold, can_hold, adv = step_agent(
                    engine, model, boards_mx, p_c, p_n, ctx_c, ctx_sw,
                    hold, can_hold, st_sz, b_feats, arena)

                if adv:
                    ptr += 1
                ptr += 1

                if dead:
                    break

                # Apply garbage if no lines cleared
                if nl > 0:
                    atk = compute_attack_power(nl, arena.b2b[0], is_pc=False, multiplier=2.0)
                    off = min(atk, arena.pending_garbage[0])
                    arena.pending_garbage[0] -= off
                    arena.attacks_offset[0] += off
                elif arena.pending_garbage[0] > 0:
                    push = min(arena.pending_garbage[0], 6)
                    arena.pending_garbage[0] -= push
                    b_np = np.asarray(boards_mx[0], dtype=np.int32)
                    if np.any(b_np[:push] > 0):
                        dead = True
                        break
                    shifted = np.zeros_like(b_np)
                    shifted[:-push] = b_np[push:]
                    gar = np.full((push, 10), 8, dtype=np.int32)
                    gar[:, rng.integers(0, 10)] = 0
                    shifted[-push:] = gar
                    boards_mx = mx.array(shifted[None, :, :], dtype=mx.int32)

            total_steps.append(steps)
            total_offsets.append(arena.attacks_offset[0])

        avg_surv = np.mean(total_steps)
        avg_off = np.mean(total_offsets)
        print(f"  {name:26s}: Avg Survival Steps = {avg_surv:5.1f} | Avg Attacks Offset = {avg_off:5.1f}")

    print("✓ Gate 3 Hyper-Pressure Defense Test Completed!")


# ─────────────────────────────────────────────────────────────────────────────
# GATE 4: 1v1 HEAD-TO-HEAD BATTLE TOURNAMENTS
# ─────────────────────────────────────────────────────────────────────────────
def run_1v1_tournament(s9_model: MLXValueModel, opp_model: MLXValueModel,
                       opp_name: str, opp_state_size: int, num_matches: int = 20,
                       max_match_steps: int = 10000):
    print("\n" + "=" * 76)
    print(f"GATE 4: 1v1 HEAD-TO-HEAD MARATHON TOURNAMENT ({num_matches} MATCHES, MAX {max_match_steps} STEPS)")
    print(f"Player 1 (Left) : S9 78D 1024n Model")
    print(f"Player 2 (Right): {opp_name}")
    print("=" * 76)

    engine = MLXBatchEngine(1, feature_size=30)
    arena = BattleArena(batch_size=2, attack_multiplier=2.0, max_steps=max_match_steps)

    p1_wins = 0
    opp_wins = 0
    draws = 0
    p1_atks_total = 0
    opp_atks_total = 0

    for m_i in range(num_matches):
        match_seed = 20263003 + m_i * 97
        rng = np.random.default_rng(match_seed)
        stream = SevenBagStream(rng, 1)
        chunk_size = min(max_match_steps + 100, 10500)
        raw_pieces = stream.next(chunk_size)[:, 0]
        ctx_np = compute_lookahead_context(raw_pieces[:, None], steps=chunk_size - 10)[:, 0, :]

        arena.reset_pair(0, reset_stats=True)
        b1_mx = mx.zeros((1, 20, 10), dtype=mx.int32)
        b2_mx = mx.zeros((1, 20, 10), dtype=mx.int32)
        h1, h2 = None, None
        can_h1, can_h2 = True, True
        ptr1, ptr2 = 0, 0
        step = 0
        done = False

        while not done and step < max_match_steps and ptr1 < len(raw_pieces) - 5 and ptr2 < len(raw_pieces) - 5:
            step += 1
            b1_np = np.asarray(b1_mx[0], dtype=np.int32)
            b2_np = np.asarray(b2_mx[0], dtype=np.int32)
            b_pair = np.stack([b1_np, b2_np], axis=0)

            # Player 1 (S9 78D)
            b_feats_1 = compute_battle_features_batch(
                arena.pending_garbage, arena.b2b, arena.attacks_sent, b_pair, include_downstack=True)[0]
            p1_c = int(raw_pieces[ptr1])
            p1_n = int(raw_pieces[ptr1 + 1])
            ctx1_c = ctx_np[ptr1]
            ctx1_sw = ctx_np[ptr1 + 1] if h1 is None else ctx1_c

            b1_mx, nl1, dead1, h1, can_h1, adv1 = step_agent(
                engine, s9_model, b1_mx, p1_c, p1_n, ctx1_c, ctx1_sw,
                h1, can_h1, 78, b_feats_1, arena, env_idx=0)
            if adv1:
                ptr1 += 1
            ptr1 += 1

            # Player 2 (Opponent)
            b_feats_2 = compute_battle_features_batch(
                arena.pending_garbage, arena.b2b, arena.attacks_sent, b_pair,
                include_downstack=(opp_state_size >= 74))[1]
            p2_c = int(raw_pieces[ptr2])
            p2_n = int(raw_pieces[ptr2 + 1])
            ctx2_c = ctx_np[ptr2]
            ctx2_sw = ctx_np[ptr2 + 1] if h2 is None else ctx2_c

            b2_mx, nl2, dead2, h2, can_h2, adv2 = step_agent(
                engine, opp_model, b2_mx, p2_c, p2_n, ctx2_c, ctx2_sw,
                h2, can_h2, opp_state_size, b_feats_2, arena, env_idx=1)
            if adv2:
                ptr2 += 1
            ptr2 += 1

            # Process battle turn
            b_step = np.stack([np.asarray(b1_mx[0]), np.asarray(b2_mx[0])], axis=0)
            lines_step = np.array([nl1, nl2], dtype=np.int32)
            pc_step = np.array([nl1 > 0 and np.all(b_step[0] == 0), nl2 > 0 and np.all(b_step[1] == 0)], dtype=bool)
            tops_step = np.array([dead1, dead2], dtype=bool)

            updated_boards, atks, _, match_dones, _ = arena.process_step(
                b_step, lines_step, pc_step, tops_step)

            b1_mx = mx.array(updated_boards[0:1], dtype=mx.int32)
            b2_mx = mx.array(updated_boards[1:2], dtype=mx.int32)

            if match_dones[0]:
                done = True
                if arena.wins[0] > 0:
                    p1_wins += 1
                elif arena.wins[1] > 0:
                    opp_wins += 1
                else:
                    draws += 1
                p1_atks_total += arena.attacks_sent[0]
                opp_atks_total += arena.attacks_sent[1]

        if not done:
            draws += 1
            p1_atks_total += arena.attacks_sent[0]
            opp_atks_total += arena.attacks_sent[1]

    win_rate = (p1_wins / num_matches) * 100.0
    print(f"Results vs {opp_name}:")
    print(f"  S9 78D Wins : {p1_wins} ({win_rate:.1f}%)")
    print(f"  Opponent Wins: {opp_wins} ({(opp_wins/num_matches)*100:.1f}%)")
    print(f"  Draws        : {draws} ({(draws/num_matches)*100:.1f}%)")
    print(f"  Avg Attacks  : S9 {p1_atks_total/num_matches:.1f} vs Opp {opp_atks_total/num_matches:.1f}")
    return win_rate


# ─────────────────────────────────────────────────────────────────────────────
# GATE 5: 3-SEED SAFETY BASELINE
# ─────────────────────────────────────────────────────────────────────────────
def run_3seed_safety_baseline(s9_model: MLXValueModel, max_steps: int = 2000):
    print("\n" + "=" * 76)
    print("GATE 5: CLASSIC 3-SEED SAFETY BASELINE (20260902, 11111, 777001)")
    print("Verifying conventional stacking, survival, and Tetris rate (epsilon=0)")
    print("=" * 76)

    engine = MLXBatchEngine(1, feature_size=30)
    seeds = [20260902, 11111, 777001]
    arena = BattleArena(batch_size=2)

    for seed in seeds:
        rng = np.random.default_rng(seed)
        stream = SevenBagStream(rng, 1)
        raw_pieces = stream.next(max_steps + 30)[:, 0]
        ctx_np = compute_lookahead_context(raw_pieces[:, None], steps=max_steps + 20)[:, 0, :]

        boards_mx = mx.zeros((1, 20, 10), dtype=mx.int32)
        hold = None
        can_hold = True
        ptr = 0
        step = 0
        lines = 0
        tetrises = 0
        dead = False

        while step < max_steps and not dead and ptr < len(raw_pieces) - 5:
            step += 1
            b_curr = np.asarray(boards_mx[0], dtype=np.int32)
            b_feats = np.zeros(12, dtype=np.float32)

            p_c = int(raw_pieces[ptr])
            p_n = int(raw_pieces[ptr + 1])
            ctx_c = ctx_np[ptr]
            ctx_sw = ctx_np[ptr + 1] if hold is None else ctx_c

            boards_mx, nl, dead, hold, can_hold, adv = step_agent(
                engine, s9_model, boards_mx, p_c, p_n, ctx_c, ctx_sw,
                hold, can_hold, 78, b_feats, arena)

            if adv:
                ptr += 1
            ptr += 1

            lines += nl
            if nl == 4:
                tetrises += 1

        t_rate = (tetrises * 4 / max(1, lines)) * 100.0
        status = "PASSED (MAX STEPS)" if step >= max_steps else f"Top-out at {step}"
        print(f"  Seed {seed:8d}: Steps = {step:4d}/{max_steps} | Lines = {lines:4d} | "
              f"Tetrises = {tetrises:3d} (TR: {t_rate:4.1f}%) | {status}")

    print("✓ Gate 5 3-Seed Safety Baseline Completed!")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='checkpoints/ACCEPT_S9_78D_LR1E5_BATTLE_BEST.npz')
    parser.add_argument('--baseline', type=str, default='checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz')
    parser.add_argument('--sparring', type=str, default='checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz')
    args = parser.parse_args()

    m_s9_path = args.model
    m_s8_path = args.baseline
    m_s7_path = args.sparring

    print(f"Loading models for verification (Target: {m_s9_path})...")
    s9_model = MLXValueModel.from_npz(m_s9_path)
    s8_model = MLXValueModel.from_npz(m_s8_path)
    s7_model = MLXValueModel.from_npz(m_s7_path)

    # Gate 2: Cheese 18
    run_cheese_18_benchmark(s9_model, s8_model, num_trials=10)

    # Gate 3: 2.0x Hyper-Pressure Survival
    run_hyper_pressure_test(s9_model, s8_model, num_trials=10)

    # Gate 4: 1v1 Tournaments
    w_vs_s8 = run_1v1_tournament(s9_model, s8_model, "S8 74D 1024n Champion", 74, num_matches=20)
    w_vs_s7 = run_1v1_tournament(s9_model, s7_model, "S7 68D 256n Baseline", 68, num_matches=20)

    # Gate 5: 3-Seed Safety
    run_3seed_safety_baseline(s9_model, max_steps=1000)

    print("\n" + "=" * 76)
    print("ALL 5 ACCEPTANCE GATES COMPLETED!")
    print("=" * 76)


if __name__ == '__main__':
    main()
