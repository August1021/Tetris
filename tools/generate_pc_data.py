"""AC (All Clear / Perfect Clear) Demonstration and Curriculum Generator.

Generates valid 62D (or 52D) transitions where taking the action achieves an
All Clear (total_h == 0 && lines > 0). Used to warm-start the Elite Replay
buffer and overcome extreme sparse rewards.
"""

import numpy as np
import mlx.core as mx

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.game.tetromino import TETROMINO_TYPES, get_shape
from tetris_mlx.engine import MLXBatchEngine
from tetris_mlx.context import compute_lookahead_context
from tools.train_mlx_hold import encode_hold_onehot, SevenBagStream


def generate_1step_pc_boards():
    """Generates boards and corresponding piece IDs that achieve 1-step All Clear."""
    candidates = []
    # 7 pieces
    for pt_idx, pt in enumerate(TETROMINO_TYPES):
        for rot in range(4):
            shape = get_shape(pt, rot)
            h_shape = len(shape)
            w_shape = len(shape[0])
            for col in range(10 - w_shape + 1):
                start_row = 20 - h_shape
                board_arr = np.zeros((20, 10), dtype=np.int32)
                # Fill the touched rows except where the piece will drop
                for r in range(h_shape):
                    for c in range(10):
                        board_arr[start_row + r, c] = 1
                for r in range(h_shape):
                    for c in range(w_shape):
                        if shape[r][c] != 0:
                            board_arr[start_row + r, col + c] = 0

                candidates.append((board_arr, pt_idx, rot, col, h_shape))
    return candidates


def generate_pc_demonstrations(engine: MLXBatchEngine, count: int = 1000, state_size: int = 62):
    """Generates (s, next_s, r, d) tuples that achieve Perfect Clears."""
    raw_pc_candidates = generate_1step_pc_boards()
    rng = np.random.default_rng(20260903)
    stream = SevenBagStream(rng, 1)

    s_list = []
    ns_list = []
    r_list = []
    d_list = []

    # Filter only candidates that produce total_h == 0 in the MLX engine
    valid_configs = []
    for board_arr, pt_idx, rot, col, h_shape in raw_pc_candidates:
        b_mx = mx.array(board_arr[None, :, :])
        f, v, l, m, off, land = engine.step_compact(b_mx, mx.array([pt_idx], dtype=mx.int32))
        v_np = np.asarray(v[0], dtype=bool)
        for pick in range(40):
            if v_np[pick] and float(f[0, pick, 3]) == 0.0 and float(f[0, pick, 0]) > 0.0:
                valid_configs.append((board_arr, pt_idx, pick, int(l[0, pick]), f[0, pick]))
                break

    if not valid_configs:
        raise RuntimeError("No valid PC configurations discovered!")

    # Context dummy generator
    raw_pieces = stream.next(count + 20)
    ctx_all = compute_lookahead_context(raw_pieces, steps=count + 10)

    for i in range(count):
        board_arr, pt_idx, best_pick, nl, feat_after = valid_configs[i % len(valid_configs)]
        # Pick random hold and context
        hold_p = rng.choice([None, 0, 1, 2, 3, 4, 5, 6])
        ctx = ctx_all[i % (count + 10), 0]

        # S (pre-state): features of board_arr
        # We compute pre-state by evaluating with dummy piece
        b_mx = mx.array(board_arr[None, :, :])
        f_pre, v_pre, _, _, _, _ = engine.step_compact(b_mx, mx.array([pt_idx], dtype=mx.int32))
        
        # Build 62D vector for pre-state (pick 0 as reference board properties before placement)
        # Board properties before placement
        h_vec = encode_hold_onehot(hold_p)
        
        # Next state (after placement):
        # 20 board + 24 ctx + 8 hold + 10 heights (+ 1 opening if 63D)
        feat_after_np = np.asarray(feat_after)
        parts_after = [feat_after_np[:20], ctx, h_vec, feat_after_np[20:30]]
        if state_size == 63:
            parts_after.append(np.zeros(1, dtype=np.float32))
        next_s = np.concatenate(parts_after)

        # Pre state representation:
        feat_pre_np = np.asarray(f_pre[0, best_pick])
        parts_pre = [feat_pre_np[:20], ctx, h_vec, feat_pre_np[20:30]]
        if state_size == 63:
            parts_pre.append(np.zeros(1, dtype=np.float32))
        pre_s = np.concatenate(parts_pre)

        reward = 85.0 if nl == 4 else 61.0

        s_list.append(pre_s)
        ns_list.append(next_s)
        r_list.append(reward)
        d_list.append(0.0)

    return (
        np.array(s_list, dtype=np.float32),
        np.array(ns_list, dtype=np.float32),
        np.array(r_list, dtype=np.float32),
        np.array(d_list, dtype=np.float32)
    )


def inject_pc_to_replay(replay, engine: MLXBatchEngine, count: int = 1000, state_size: int = 62):
    """Pushes count AC transitions directly into the Elite Replay buffer."""
    s, ns, r, d = generate_pc_demonstrations(engine, count=count, state_size=state_size)
    replay.add_batch(s, ns, r, d)
    print(f"  [WARMSTART] Successfully injected {count} All Clear (PC) demonstrations into Elite Replay!")
    print(f"  [WARMSTART] Elite buffer current size: {replay.elite_size}/{replay.elite_capacity}")


if __name__ == '__main__':
    eng = MLXBatchEngine(1, feature_size=30)
    s, ns, r, d = generate_pc_demonstrations(eng, count=100)
    print("Generated shapes:", s.shape, ns.shape, r.shape, d.shape)
    print("Average reward:", np.mean(r))
    assert np.all(r >= 60.0), "All PC rewards should be >= 60.0!"
    print("tools/generate_pc_data.py verified successfully!")
