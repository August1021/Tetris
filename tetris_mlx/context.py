"""Context feature generator for multi-piece lookahead and bag state.

Produces 24D context features for each environment at each step:
- 0..6: Next 1 piece (7D one-hot)
- 7..13: Next 2 piece (7D one-hot)
- 14..20: Next 3 piece (7D one-hot)
- 21: Bag remaining contains I-piece (0.0 or 1.0)
- 22: Bag remaining contains T-piece (0.0 or 1.0)
- 23: Bag remaining fraction ((6 - pos) / 7.0)
"""

from __future__ import annotations

import numpy as np


def compute_lookahead_context(piece_stream_np: np.ndarray, steps: int | None = None) -> np.ndarray:
    """Compute (steps, batch_size, 24) context array from a piece stream.

    Args:
        piece_stream_np: int32 array shaped (steps + 7, batch_size), where
            values are piece IDs in 0..6 (I, O, T, S, Z, J, L).
        steps: Number of steps to generate context for. Defaults to total_len - 7.

    Returns:
        float32 array shaped (steps, batch_size, 24).
    """
    total_len = piece_stream_np.shape[0]
    if steps is None:
        steps = max(0, total_len - 7)
    if total_len < steps + 7:
        pad_len = (steps + 7) - total_len
        pad = np.zeros((pad_len, piece_stream_np.shape[1]), dtype=piece_stream_np.dtype)
        piece_stream_np = np.concatenate([piece_stream_np, pad], axis=0)
    batch_size = piece_stream_np.shape[1]

    # 1. Next 1, 2, 3 one-hot encodings (each steps x batch x 7)
    onehot_eye = np.eye(7, dtype=np.float32)
    oh_1 = onehot_eye[piece_stream_np[1:steps + 1]]
    oh_2 = onehot_eye[piece_stream_np[2:steps + 2]]
    oh_3 = onehot_eye[piece_stream_np[3:steps + 3]]

    # 2. Bag remainder features
    bag_i = np.zeros((steps, batch_size, 1), dtype=np.float32)
    bag_t = np.zeros((steps, batch_size, 1), dtype=np.float32)
    bag_rem = np.zeros((steps, batch_size, 1), dtype=np.float32)

    t_idx = np.arange(steps)
    pos = t_idx % 7
    bag_rem[:, :, 0] = ((6 - pos) / 7.0)[:, None]

    # For each lookahead offset k from 1 to 6 within the current 7-bag:
    for k in range(1, 7):
        valid = (pos + k < 7)
        if np.any(valid):
            valid_steps = t_idx[valid]
            p_at_k = piece_stream_np[valid_steps + k]
            bag_i[valid_steps, :, 0] = np.maximum(
                bag_i[valid_steps, :, 0], (p_at_k == 0).astype(np.float32)
            )
            bag_t[valid_steps, :, 0] = np.maximum(
                bag_t[valid_steps, :, 0], (p_at_k == 2).astype(np.float32)
            )

    return np.concatenate([oh_1, oh_2, oh_3, bag_i, bag_t, bag_rem], axis=-1)
