"""Vectorized 1v1 Battle Engine for MLX.

Manages 16 concurrent 1v1 battle arenas (B=32 parallel environments) with:
- Guideline attack tables (Double=1, Triple=2, Tetris=4, B2B Tetris=5, AC=10, 4L-AC=14)
- Attack offsetting (canceling pending incoming garbage before sending outgoing)
- 1-turn delayed garbage insertion with cohesive hole columns
- Garbage dredging detection (tracking garbage rows cleared for bonus reward)
- Top-out KO win/loss tracking
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


def compute_attack_power(lines: int, is_b2b: bool, is_pc: bool, multiplier: float = 1.0) -> int:
    """Guideline battle attack table with multiplier."""
    base = 0
    if is_pc:
        base = 14 if lines == 4 else 10
    elif lines == 4:
        base = 5 if is_b2b else 4
    elif lines == 3:
        base = 2
    elif lines == 2:
        base = 1

    if multiplier != 1.0 and base > 0:
        return int(round(base * multiplier))
    return base


def attack_power_batch(lines, is_b2b, is_pc, multiplier=1.0):
    """Vectorised equivalent of :func:`compute_attack_power`."""
    lines = np.asarray(lines, dtype=np.int32)
    is_b2b = np.asarray(is_b2b, dtype=bool)
    is_pc = np.asarray(is_pc, dtype=bool)
    base = np.zeros(lines.shape, dtype=np.int32)
    base = np.where(lines == 4, np.where(is_b2b, 5, 4), base)
    base = np.where(lines == 3, 2, base)
    base = np.where(lines == 2, 1, base)
    base = np.where(is_pc, np.where(lines == 4, 14, 10), base)
    if multiplier != 1.0:
        scaled = np.round(base.astype(np.float64) * multiplier).astype(np.int32)
        base = np.where(base > 0, scaled, base)
    return base


class BattleArena:
    """Manages B // 2 independent 1v1 battle matches with cheese curriculum and hyper-attacks."""

    def __init__(self, batch_size: int = 32, max_steps: int = 300, rng: Optional[np.random.Generator] = None,
                 attack_multiplier: float = 2.0, cheese_curriculum: bool = True,
                 multitask_single_envs: int = 0, multitask_cheese_envs: int = 0):
        if batch_size % 2 != 0:
            raise ValueError("batch_size must be even to form pairs")
        self.B = batch_size
        self.multitask_single_envs = int(multitask_single_envs)
        self.multitask_cheese_envs = int(multitask_cheese_envs)
        self.num_pairs = batch_size // 2
        self.max_steps = max_steps
        self.rng = rng if rng is not None else np.random.default_rng(20260904)
        self.attack_multiplier = attack_multiplier
        self.cheese_curriculum = cheese_curriculum

        # Match state
        # In pair k: Player A is index 2*k, Player B is index 2*k + 1
        self.pending_garbage = np.zeros(self.B, dtype=np.int32)
        self.pending_hole_col = np.zeros(self.B, dtype=np.int32)
        self.b2b = np.zeros(self.B, dtype=bool)
        self.match_steps = np.zeros(self.num_pairs, dtype=np.int32)
        self.single_steps = np.zeros(self.B, dtype=np.int32)

        # Metrics
        self.attacks_sent = np.zeros(self.B, dtype=np.int32)
        self.attacks_received = np.zeros(self.B, dtype=np.int32)
        self.attacks_offset = np.zeros(self.B, dtype=np.int32)
        self.garbage_cleared = np.zeros(self.B, dtype=np.int32)
        self.wins = np.zeros(self.B, dtype=np.int32)
        self.losses = np.zeros(self.B, dtype=np.int32)
        self.draws = np.zeros(self.num_pairs, dtype=np.int32)

    def generate_cheese_board(self, num_rows: int = 4) -> np.ndarray:
        """Generate a board with num_rows of cheese garbage (value 8) at bottom."""
        b = np.zeros((20, 10), dtype=np.int32)
        if num_rows <= 0:
            return b
        num_rows = min(num_rows, 16)
        for r in range(20 - num_rows, 20):
            b[r, :] = 8
            hole = self.rng.integers(0, 10)
            b[r, hole] = 0
        return b

    def reset_single(self, env_idx: int, reset_stats: bool = False):
        """Reset a specific solo/single-track environment."""
        self.pending_garbage[env_idx] = 0
        self.pending_hole_col[env_idx] = self.rng.integers(0, 10)
        self.b2b[env_idx] = False
        self.single_steps[env_idx] = 0
        if reset_stats:
            self.attacks_sent[env_idx] = 0
            self.attacks_received[env_idx] = 0
            self.attacks_offset[env_idx] = 0
            self.garbage_cleared[env_idx] = 0
            self.wins[env_idx] = 0
            self.losses[env_idx] = 0

    def reset_pair(self, pair_idx: int, reset_stats: bool = False):
        """Reset a specific 1v1 match."""
        p_a = pair_idx * 2
        p_b = pair_idx * 2 + 1
        self.pending_garbage[p_a] = 0
        self.pending_garbage[p_b] = 0
        self.pending_hole_col[p_a] = self.rng.integers(0, 10)
        self.pending_hole_col[p_b] = self.rng.integers(0, 10)
        self.b2b[p_a] = False
        self.b2b[p_b] = False
        self.match_steps[pair_idx] = 0

        if reset_stats:
            self.attacks_sent[p_a] = 0
            self.attacks_sent[p_b] = 0
            self.attacks_received[p_a] = 0
            self.attacks_received[p_b] = 0
            self.attacks_offset[p_a] = 0
            self.attacks_offset[p_b] = 0
            self.garbage_cleared[p_a] = 0
            self.garbage_cleared[p_b] = 0
            self.wins[p_a] = 0
            self.wins[p_b] = 0
            self.losses[p_a] = 0
            self.losses[p_b] = 0

    def reset_all(self, reset_stats: bool = False):
        """Reset all matches."""
        for p in range(self.num_pairs):
            self.reset_pair(p, reset_stats=reset_stats)

    def get_opponent_index(self, env_idx: int) -> int:
        """Returns the opponent's index in the pair."""
        return env_idx + 1 if env_idx % 2 == 0 else env_idx - 1

    def process_step(self, boards_np: np.ndarray, lines_cleared: np.ndarray,
                     all_clears: np.ndarray, top_outs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Processes one concurrent battle turn across all B environments.

        Standard battle pipeline:
        1. Attacks calculated & offset against existing pending queue.
        2. Un-offset pending garbage from previous turns pushes up if player did not clear lines.
        3. Newly produced outgoing attacks queued for next turn.
        4. Match outcome (KO / timeout) evaluated.
        """
        updated_boards = boards_np.copy()
        attacks_sent_step = np.zeros(self.B, dtype=np.int32)
        dredged_step = np.zeros(self.B, dtype=np.int32)
        match_dones = np.zeros(self.B, dtype=bool)
        match_rewards = np.zeros(self.B, dtype=np.float32)

        # Check for dredged garbage rows and uncovering before shifting/clearing
        for i in range(self.B):
            if int(lines_cleared[i]) > 0 and not bool(top_outs[i]):
                prev_b = boards_np[i]
                full_rows = np.all(prev_b > 0, axis=1)
                had_garbage = np.any(prev_b == 8, axis=1)
                dredged_count = int(np.sum(full_rows & had_garbage))
                if dredged_count > 0:
                    dredged_step[i] = dredged_count
                    self.garbage_cleared[i] += dredged_count
                    # S9.1: Exponential dredging reward (strictly prevents single-line farming)
                    # 1 row = +3.0 (mild), 2 rows = +8.0, 3 rows = +20.0, 4 rows = +32.0
                    dredge_rewards = {1: 3.0, 2: 8.0, 3: 20.0, 4: 32.0}
                    match_rewards[i] += dredge_rewards.get(dredged_count, float(dredged_count * 8.0))

        # ── Step 1: Calculate attacks & cancel against incoming pending garbage ──
        new_incoming_attacks = np.zeros(self.B, dtype=np.int32)

        for i in range(self.multitask_single_envs, self.B):
            opp = self.get_opponent_index(i)
            lines = int(lines_cleared[i])
            is_pc = bool(all_clears[i])
            is_top = bool(top_outs[i])

            if is_top:
                continue

            # Update B2B status
            was_b2b = self.b2b[i]
            if lines == 4 or is_pc:
                self.b2b[i] = True
            elif lines > 0:
                self.b2b[i] = False

            # Compute attack power with 2.0x multiplier
            attack = compute_attack_power(lines, was_b2b, is_pc, multiplier=self.attack_multiplier)

            if attack > 0:
                # 1. Cancel against incoming pending garbage first (Offsetting)
                if self.pending_garbage[i] > 0:
                    was_heavy_incoming = self.pending_garbage[i] >= 4
                    offset = min(attack, self.pending_garbage[i])
                    self.pending_garbage[i] -= offset
                    self.attacks_offset[i] += offset
                    match_rewards[i] += offset * 5.0  # Reward for successful defense
                    if was_heavy_incoming and offset >= 2:
                        match_rewards[i] += 16.0  # S9 Clutch defense bonus under heavy fire
                    attack -= offset

                # 2. Remaining attack queued for opponent next turn
                if attack > 0:
                    attacks_sent_step[i] = attack
                    self.attacks_sent[i] += attack
                    match_rewards[i] += attack * 4.0  # Reward for offensive pressure
                    new_incoming_attacks[opp] += attack

                    # Check opponent height for lethal burst bonus
                    opp_b = updated_boards[opp]
                    has_b = (opp_b > 0)
                    if np.any(has_b):
                        first_r = np.argmax(has_b, axis=0)
                        opp_h = 20 - int(np.min(first_r[np.any(has_b, axis=0)]))
                        if opp_h >= 14:
                            match_rewards[i] += 16.0  # Lethal burst bonus (pushing opponent over the edge!)

        # ── Step 2: Apply existing pending garbage to boards (if agent did not clear lines) ──
        for i in range(self.multitask_single_envs, self.B):
            lines = int(lines_cleared[i])
            is_top = bool(top_outs[i])

            if is_top:
                continue

            # If agent cleared lines, they get defensive grace: pending garbage does not push this turn
            if lines == 0 and self.pending_garbage[i] > 0:
                # Push up up to 8 lines at once
                push_count = min(int(self.pending_garbage[i]), 8)
                self.pending_garbage[i] -= push_count
                self.attacks_received[i] += push_count

                # Check if pushing up causes Top-Out
                if np.any(updated_boards[i, :push_count] > 0):
                    top_outs[i] = True
                else:
                    shifted = np.zeros_like(updated_boards[i])
                    shifted[:-push_count] = updated_boards[i, push_count:]

                    # Garbage rows filled with 8, with 1 hole at hole_col
                    hole_col = int(self.pending_hole_col[i])
                    garbage_block = np.full((push_count, 10), 8, dtype=np.int32)
                    garbage_block[:, hole_col] = 0
                    shifted[-push_count:] = garbage_block

                    updated_boards[i] = shifted

                    # Randomize next wave hole column slightly (80% same, 20% shift)
                    if self.rng.random() < 0.2:
                        self.pending_hole_col[i] = self.rng.integers(0, 10)

        # ── Step 3: Enqueue new incoming attacks for the next turn ──
        for i in range(self.multitask_single_envs, self.B):
            if new_incoming_attacks[i] > 0:
                if self.pending_garbage[i] == 0:
                    self.pending_hole_col[i] = self.rng.integers(0, 10)
                self.pending_garbage[i] += new_incoming_attacks[i]

        # ── Step 4: Match conclusion and outcome rewards ──
        # 4a. Solo environments (0 .. multitask_single_envs - 1)
        for i in range(self.multitask_single_envs):
            self.single_steps[i] += 1
            dead = bool(top_outs[i])
            timed_out = self.single_steps[i] >= self.max_steps
            if dead or timed_out:
                match_dones[i] = True
                self.reset_single(i)

        # 4b. Battle pairs (multitask_single_envs // 2 .. num_pairs - 1)
        start_pair = self.multitask_single_envs // 2
        for p in range(start_pair, self.num_pairs):
            p_a = p * 2
            p_b = p * 2 + 1
            self.match_steps[p] += 1

            dead_a = bool(top_outs[p_a])
            dead_b = bool(top_outs[p_b])
            timed_out = self.match_steps[p] >= self.max_steps

            if dead_a or dead_b or timed_out:
                match_dones[p_a] = True
                match_dones[p_b] = True

                if dead_a and not dead_b:
                    # Player B wins (KO)
                    self.wins[p_b] += 1
                    self.losses[p_a] += 1
                    match_rewards[p_b] += 80.0
                    match_rewards[p_a] -= 80.0
                elif dead_b and not dead_a:
                    # Player A wins (KO)
                    self.wins[p_a] += 1
                    self.losses[p_b] += 1
                    match_rewards[p_a] += 80.0
                    match_rewards[p_b] -= 80.0
                else:
                    # Draw (both topped out or timeout)
                    self.draws[p] += 1

                self.reset_pair(p)

        return updated_boards, attacks_sent_step, dredged_step, match_dones, match_rewards


def compute_battle_features_batch(pending_garbage: np.ndarray, b2b: np.ndarray,
                                   attacks_sent: np.ndarray, boards_np: np.ndarray,
                                   include_downstack: bool = False) -> np.ndarray:
    """Computes normalized battle and downstack feature vector for all B environments:
    0: pending_in / 20.0 (incoming threat gauge)
    1: pending_out / 20.0 (outgoing attack pressure)
    2: opp_max_height / 20.0 (opponent danger / lethal kill zone)
    3: opp_holes / 10.0 (opponent defense vulnerability)
    4: b2b_active (1.0 or 0.0, Back-to-Back charge)
    5: attacks_diff / 20.0 (net attack advantage in [-1.0, 1.0])

    If include_downstack is True, appends 6 downstacking defense features (total 12 dims):
    6: garbage_rows / 20.0 (amount of uncleaned garbage currently in board)
    7: covered_holes / 10.0 (number of holes with blocks over them)
    8: max_waste_depth / 20.0 (deepest burial depth of a hole)
    9: total_waste_blocks / 40.0 (non-clearing waste blocks above holes)
    10: shallowest_hole_depth / 20.0 (how close the easiest hole is to surface)
    11: cheese_roughness / 20.0 (bumpiness specifically across column heights)
    """
    B = len(pending_garbage)
    dim = 12 if include_downstack else 6
    feats = np.zeros((B, dim), dtype=np.float32)

    has_blocks = (boards_np > 0)
    any_block = np.any(has_blocks, axis=1)  # (B, 10)
    first_row = np.argmax(has_blocks, axis=1)  # (B, 10)
    col_heights = np.where(any_block, 20 - first_row, 0)  # (B, 10)
    max_heights = np.max(col_heights, axis=1)  # (B,)

    cum_blocks = np.cumsum(has_blocks, axis=1)
    is_hole = (cum_blocks > 0) & (~has_blocks)
    holes = np.sum(is_hole, axis=(1, 2))

    # Pairs are adjacent (0,1), (2,3), ... so the opponent index is i ^ 1.
    opp = np.arange(B) ^ 1
    feats[:, 0] = np.minimum(pending_garbage, 20.0) / 20.0
    feats[:, 1] = np.minimum(pending_garbage[opp], 20.0) / 20.0
    feats[:, 2] = np.minimum(max_heights[opp], 20.0) / 20.0
    feats[:, 3] = np.minimum(holes[opp], 10.0) / 10.0
    feats[:, 4] = (np.asarray(b2b) != 0).astype(np.float32)
    feats[:, 5] = np.clip((attacks_sent - attacks_sent[opp]) / 20.0, -1.0, 1.0)

    if include_downstack:
        is_garbage = (boards_np == 8)
        garbage_rows = np.sum(np.any(is_garbage, axis=2), axis=1)
        feats[:, 6] = garbage_rows / 20.0
        feats[:, 7] = np.minimum(holes / 10.0, 1.0)

        has_col_holes = np.any(is_hole, axis=1)
        first_hole_row = np.where(has_col_holes, np.argmax(is_hole, axis=1), 20)
        surface_row = np.where(any_block, first_row, 20)
        waste_depth = np.maximum(0, first_hole_row - surface_row)

        feats[:, 8] = np.max(waste_depth, axis=1) / 20.0
        feats[:, 9] = np.minimum(np.sum(waste_depth, axis=1) / 40.0, 1.0)

        min_waste = np.where(has_col_holes, waste_depth, 99)
        shallowest = np.min(min_waste, axis=1)
        shallowest = np.where(shallowest == 99, 0, shallowest)
        feats[:, 10] = shallowest / 20.0

        diffs = np.abs(np.diff(col_heights, axis=1))
        feats[:, 11] = np.minimum(np.sum(diffs, axis=1) / 20.0, 1.0)

    return feats


def compute_action_counterfactual_features(
    boards_np: np.ndarray,
    lines_cand: np.ndarray,
    pending_garbage: np.ndarray,
    b2b: np.ndarray,
    attack_multiplier: float = 2.0,
    landing_cand: np.ndarray | None = None,
    off_cand: np.ndarray | None = None,
) -> np.ndarray:
    """Computes 4 action-level counter-factual battle and defense features (B, 40, 4):
    74: action_offset_power / 20.0 (how many lines of pending incoming garbage this action cancels)
    75: net_pending_after / 20.0 (remaining incoming garbage that will push up next turn if chosen)
    76: imminent_topout_risk (1.0 if lines == 0 and current_height + pending >= 20.0, else 0.0)
    77: action_dredge_lines / 4.0 (estimate of garbage rows cleared by this action)
    """
    B, A = lines_cand.shape
    feats = np.zeros((B, A, 4), dtype=np.float32)

    has_blocks = (boards_np > 0)
    any_block = np.any(has_blocks, axis=2)
    first_row = np.where(np.any(any_block, axis=1), np.argmax(any_block, axis=1), 20)
    curr_heights = 20 - first_row

    has_garbage = np.any(boards_np == 8, axis=2)
    board_has_garbage = np.any(has_garbage, axis=1)

    # elementwise in (nl, p_in, is_b2b, h); one shot, no Python loop.
    legal = lines_cand >= 0
    nl = np.where(legal, lines_cand, 0).astype(np.int32)
    p_in = pending_garbage.astype(np.int32)[:, None]
    is_b2b_c = np.asarray(b2b, dtype=bool)[:, None]
    h = curr_heights.astype(np.int32)[:, None]
    atk = attack_power_batch(nl, np.broadcast_to(is_b2b_c, nl.shape), np.zeros(nl.shape, dtype=bool), multiplier=attack_multiplier)

    # Feature 74: offset power
    feats[:, :, 0] = np.where(p_in > 0, np.minimum(atk, p_in), 0).astype(np.float32) / 20.0

    # Feature 75: net pending after
    net_pending = np.where(nl > 0, np.maximum(0, p_in - atk), p_in)
    feats[:, :, 1] = np.minimum(net_pending, 20).astype(np.float32) / 20.0

    # Feature 76: imminent topout risk (0-line clear lets pending push up)
    feats[:, :, 2] = ((nl == 0) & (h + p_in >= 20)).astype(np.float32)


    # Feature 77: action dredge lines.
    # suffix_garbage[b, k] = garbage rows at or below row k; pad one extra
    # column so index 20 (landing above the stack) means "none".
    suffix_garbage = np.cumsum(has_garbage[:, ::-1], axis=1)[:, ::-1]
    suffix_garbage = np.concatenate([suffix_garbage, np.zeros((B, 1), dtype=suffix_garbage.dtype)], axis=1)

    if landing_cand is not None:
        land_r = np.clip(landing_cand.astype(np.int32), 0, 20)
        touched = np.take_along_axis(suffix_garbage, land_r, axis=1)
        dredged = np.minimum(nl, touched)
    else:
        dredged = np.take_along_axis(suffix_garbage, 20 - nl, axis=1)

    apply_dredge = (nl > 0) & board_has_garbage[:, None]
    feats[:, :, 3] = np.where(apply_dredge, dredged, 0).astype(np.float32) / 4.0

    # Illegal candidates keep all four features at zero.
    feats *= legal[:, :, None]

    return feats

"""GPU-side battle features.

These mirror compute_battle_features_batch / compute_action_counterfactual_
features exactly, but keep every tensor on the device so the trainer does not
have to round-trip the board and the fused-kernel line counts to the host
once per environment step.
"""



def attack_power_mx(mx, lines, is_b2b, is_pc, multiplier=1.0):
    """Vectorised compute_attack_power, staying on the device."""
    lines = lines.astype(mx.int32)
    zero = mx.zeros_like(lines)
    base = mx.where(lines == 4, mx.where(is_b2b, 5, 4), zero)
    base = mx.where(lines == 3, 2, base)
    base = mx.where(lines == 2, 1, base)
    base = mx.where(is_pc, mx.where(lines == 4, 14, 10), base)
    if multiplier != 1.0:
        scaled = mx.round(base.astype(mx.float32) * multiplier).astype(mx.int32)
        base = mx.where(base > 0, scaled, base)
    return base

def battle_features_mx(mx, pending_garbage, b2b, attacks_sent, boards, include_downstack=False):
    """Device-side twin of compute_battle_features_batch (B, 6 or 12)."""
    B = boards.shape[0]
    dim = 12 if include_downstack else 6
    has_blocks = boards > 0
    any_block = mx.any(has_blocks, axis=1)      # (B, 10) column occupancy
    # mx.argmax returns uint32; subtracting column heights would wrap around,
    # so every row index is narrowed to int32 before any arithmetic.
    first_row = mx.argmax(has_blocks, axis=1).astype(mx.int32)   # (B, 10)
    col_heights = mx.where(any_block, 20 - first_row, 0).astype(mx.int32)
    max_heights = mx.max(col_heights, axis=1)
    cum_blocks = mx.cumsum(has_blocks.astype(mx.int32), axis=1)
    is_hole = (cum_blocks > 0) & (~has_blocks)
    holes = mx.sum(is_hole.astype(mx.int32), axis=(1, 2))
    opp = mx.arange(B, dtype=mx.int32) ^ 1

    feats = [
        mx.minimum(pending_garbage, 20.0) / 20.0,
        mx.minimum(mx.take(pending_garbage, opp), 20.0) / 20.0,
        mx.minimum(mx.take(max_heights, opp), 20.0) / 20.0,
        mx.minimum(mx.take(holes, opp), 10.0) / 10.0,
        (b2b != 0).astype(mx.float32),
        mx.clip((attacks_sent - mx.take(attacks_sent, opp)) / 20.0, -1.0, 1.0),
    ]

    if include_downstack:
        is_garbage = (boards == 8)
        garbage_rows = mx.sum(mx.any(is_garbage, axis=2).astype(mx.int32), axis=1)
        feats.append(garbage_rows / 20.0)
        feats.append(mx.minimum(holes / 10.0, 1.0))

        has_col_holes = mx.any(is_hole, axis=1)
        first_hole_row = mx.where(
            has_col_holes, mx.argmax(is_hole, axis=1).astype(mx.int32), 20).astype(mx.int32)
        surface_row = mx.where(any_block, first_row, 20).astype(mx.int32)
        waste_depth = mx.maximum(0, first_hole_row - surface_row)
        feats.append(mx.max(waste_depth, axis=1) / 20.0)
        feats.append(mx.minimum(mx.sum(waste_depth, axis=1) / 40.0, 1.0))

        min_waste = mx.where(has_col_holes, waste_depth, 99)
        shallowest = mx.min(min_waste, axis=1)
        feats.append(mx.where(shallowest == 99, 0, shallowest) / 20.0)

        diffs = mx.abs(col_heights[:, 1:] - col_heights[:, :-1])
        feats.append(mx.minimum(mx.sum(diffs, axis=1) / 20.0, 1.0))

    return mx.stack(feats, axis=-1).astype(mx.float32)

def counterfactual_features_mx(mx, boards, lines_cand, pending_garbage, b2b, attack_multiplier, landing_cand=None):
    """Device-side twin of compute_action_counterfactual_features (B, 40, 4)."""
    has_blocks = boards > 0
    any_block = mx.any(has_blocks, axis=2)
    # mx.argmax yields uint32; narrow before the subtraction (see the note in
    # battle_features_mx) even though a row index can never exceed 20 here.
    first_row = mx.where(
        mx.any(any_block, axis=1), mx.argmax(any_block, axis=1).astype(mx.int32),
        20).astype(mx.int32)
    curr_heights = 20 - first_row
    has_garbage = mx.any(boards == 8, axis=2)
    board_has_garbage = mx.any(has_garbage, axis=1)

    legal = lines_cand >= 0
    nl = mx.where(legal, lines_cand, 0).astype(mx.int32)
    p_in = pending_garbage.astype(mx.int32)[:, None]
    is_b2b_c = (b2b != 0)[:, None]
    h = curr_heights.astype(mx.int32)[:, None]

    atk = attack_power_mx(mx, nl, mx.broadcast_to(is_b2b_c, nl.shape), mx.zeros(nl.shape, dtype=mx.bool_), multiplier=attack_multiplier)

    f0 = mx.where(p_in > 0, mx.minimum(atk, p_in), 0).astype(mx.float32) / 20.0
    net_pending = mx.where(nl > 0, mx.maximum(0, p_in - atk), p_in)
    f1 = mx.minimum(net_pending, 20).astype(mx.float32) / 20.0
    f2 = ((nl == 0) & (h + p_in >= 20)).astype(mx.float32)

    # suffix_garbage[b, k] = garbage rows at or below k; pad a column so
    # index 20 means none.
    suffix = mx.cumsum(has_garbage[:, ::-1].astype(mx.int32), axis=1)[:, ::-1]
    suffix = mx.concatenate([suffix, mx.zeros((suffix.shape[0], 1), dtype=mx.int32)], axis=1)

    if landing_cand is not None:
        land_r = mx.clip(landing_cand.astype(mx.int32), 0, 20)
        idx = land_r
        dredged = mx.minimum(nl, mx.take_along_axis(suffix, idx, axis=1))
    else:
        idx = mx.broadcast_to((20 - nl), nl.shape)
        dredged = mx.take_along_axis(suffix, idx, axis=1)

    apply_dredge = (nl > 0) & board_has_garbage[:, None]
    f3 = mx.where(apply_dredge, dredged, 0).astype(mx.float32) / 4.0

    feats = mx.stack([f0, f1, f2, f3], axis=-1).astype(mx.float32)
    return feats * legal[:, :, None].astype(mx.float32)
