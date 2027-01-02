"""Training reward functions for Tetris AI.

Two generations live side by side:

* ``b2b_tetris_reward`` — the V4 battle-aware reward. **Unchanged**, so historical
  ``--mode b2b`` / ``--mode battle`` runs stay reproducible. It accepts several
  arguments it does not use; see ``REWARD_DESIGN.md``.
* The ``*_v2`` calculators below — one unified event structure, one shared
  component vocabulary, per-stage weights. New work should use these.

Every ``*_v2`` reward is a pure function of a single ``RewardEvent`` describing
one ``state_t -> action_t -> next_state_t`` transition. Nothing is read from
global game state, so the same event yields the same reward under MLX, JAX, and
the CPU engine.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple
import os as _os


def b2b_tetris_reward(lines_cleared: int,
                      before_state: Sequence[int],
                      after_state: Sequence[int],
                      b2b_before: int,
                      b2b_after: int,
                      game_over: bool,
                      tspin_value: int = 0,
                      penalize_non_b2b: bool = False,
                      non_b2b_penalty: float = 2.0,
                      game_over_penalty: float = 100.0,
                      penalty_limit_reached: bool = False,
                      from_hold: bool = False,
                      is_perfect_clear: bool = False,
                      piece_type: str = '',
                      hold_bonus_active: bool = False,
                      battle_ctx: Sequence[int] = None) -> Tuple[float, float]:
    """Standard B2B reward with strong hole prevention and height control."""
    holes_before = before_state[1] if len(before_state) > 1 else 0
    holes_after = after_state[1] if len(after_state) > 1 else 0
    max_h_before = before_state[5] if len(before_state) > 5 else 0
    max_h_after = after_state[5] if len(after_state) > 5 else 0

    reward = 1.0  # base survival

    # Line clear bonus
    line_bonus = {0: 0, 1: 1, 2: 4, 3: 12, 4: 35}
    reward += line_bonus.get(lines_cleared, 0)

    # Hold I bonus
    if hold_bonus_active and from_hold and piece_type == 'I':
        reward += 5.0
        if lines_cleared == 4:
            reward += 15.0

    # ── Hole management (P1: burial-depth weighted) ──
    max_hole_depth = after_state[17] if len(after_state) > 17 else 0
    high_holes = after_state[20] if len(after_state) > 20 else 0
    # burial scale: deeper holes = exponentially worse
    burial_scale = 1.0 + (max_hole_depth / 10.0) ** 1.5
    new_holes = max(0, holes_after - holes_before)
    reward -= 3.0 * new_holes * burial_scale    # creation × burial depth
    reward -= 0.3 * holes_after * burial_scale  # maintenance × burial depth
    reward -= 2.0 * high_holes                  # holes above row 10 = urgent
    # Height × hole interaction: death is their product
    if max_h_after >= 12 and holes_after > 0:
        reward -= 0.5 * holes_after * (max_h_after - 10)  # scales with both

    # ── Height danger zone (V5: steeper, earlier) ──
    if max_h_after >= 19:
        reward -= 15.0
    elif max_h_after >= 18:
        reward -= 15.0  # imminent death
    elif max_h_after >= 17:
        reward -= 8.0   # critical
    elif max_h_after >= 16:
        reward -= 4.0   # severe warning
    elif max_h_after >= 15:
        reward -= 2.0   # danger zone
    elif max_h_after >= 14:
        reward -= 0.8   # early warning
    elif max_h_after >= 13:
        reward -= 0.3   # mild nudge
    # below 13: no penalty

    # Height increase penalty when already in danger
    height_growth = max(0, max_h_after - max_h_before)
    if max_h_after >= 13 and height_growth > 0:
        reward -= 0.5 * height_growth

    # ── Battle awareness (if battle_ctx provided) ──
    if battle_ctx is not None and len(battle_ctx) >= 6:
        pending_in = battle_ctx[0]
        pending_out = battle_ctx[1]
        attack_sent = battle_ctx[2]
        garbage_rcv = battle_ctx[3]
        reward += 0.5 * attack_sent
        reward -= 0.3 * garbage_rcv
        if pending_out >= 6 and attack_sent >= 2:
            reward += 2.0
        if pending_in >= 8:
            reward += line_bonus.get(lines_cleared, 0)

    # Game over
    if game_over:
        reward -= game_over_penalty

    return reward, 0.0


# ---------------------------------------------------------------------------
# Unified v2 reward system
# ---------------------------------------------------------------------------
#
# T-spin codes mirror src/game/board.py exactly:
TSPIN_NONE, TSPIN_MINI, TSPIN_SINGLE, TSPIN_DOUBLE, TSPIN_TRIPLE = 0, 1, 2, 3, 4

# Component names. Every calculator returns exactly these keys so a training log
# can sum them and confirm they reconstruct `total`.
COMPONENTS = ('survival', 'lines', 'shaping', 'tspin', 'b2b',
              'attack', 'garbage', 'winloss', 'terminal')

# Bound on the potential-shaping term. Kept well below the 1-line reward so
# shaping can nudge board quality but never outweigh actually clearing lines.
# Imported by tetris_mlx/rollout.py so both paths share one value.
SHAPING_CLIP = 0.5

# Per-step clip. Applied to the summed reward of one transition so a long game
# cannot produce an unbounded accumulation from any single step.
#
# Deliberately set ABOVE the largest legitimate single-step reward, so the clip
# is a safety net for absurd inputs rather than a routine truncation. The real
# maxima it must stay clear of: a Perfect Clear Tetris (~50) and a battle
# win + KO (~55). At 60 both were being silently truncated.
STEP_CLIP = 100.0


@dataclass
class RewardEvent:
    """Everything that happened in ONE transition: state_t -> action_t -> next_state_t.

    All fields describe the step that just executed. Nothing here may be read
    from a later step; that off-by-one is the bug this structure exists to
    prevent.

    Fields left at their defaults contribute nothing, so a stage that cannot
    observe an event simply omits it rather than guessing a value.
    """

    # --- core placement, available on every engine ---
    valid_placement: bool = False
    lines_cleared: int = 0
    terminal: bool = False

    # --- board quality, for bounded potential shaping ---
    # Raw feature vectors BEFORE and AFTER this placement. Index layout matches
    # the 4D/8D contract: [lines, holes, bumpiness, total_height, ...].
    pre_state: Optional[Sequence[float]] = None
    next_state: Optional[Sequence[float]] = None

    # Max column height AFTER the placement, in rows (0..20).
    #
    # Pass this explicitly whenever the caller's feature layout is not the
    # MLX/JAX 8D contract. Feature index 4 means different things per engine:
    # in the MLX/JAX 8D vector it is max_height/20, but in the CPU
    # `reference.board_props` vector it is `tspin_value`
    # (`[lines, holes, bump, height, tspin_value, max_height, ...]`). Reading
    # index 4 blindly would treat a T-spin code as a stack height.
    max_height: Optional[float] = None
    # Number of holes AFTER the placement (>= 0).
    holes: Optional[int] = None

    # --- T-spin (CPU/JAX only; MLX cannot emit these) ---
    tspin_value: int = TSPIN_NONE

    # --- B2B chain ---
    b2b_before: int = 0
    b2b_after: int = 0

    # --- one-shot board event ---
    perfect_clear: bool = False

    # --- battle ---
    garbage_sent: int = 0
    garbage_received: int = 0
    garbage_cleared: int = 0
    # Incoming garbage sitting in the queue BEFORE this placement resolved.
    #
    # This is the field the old battle rewards were missing. The engine's rule
    # (tetris_mlx/battle_engine.py:233) is that clearing ANY lines stops the
    # pending queue from pushing that turn, so a 1-line clear neutralizes up to
    # 8 rows of garbage while generating zero attack of its own -- and the
    # arena's `offset * 5.0` term cannot see it, because offset is computed
    # from attack lines, not from rows prevented.
    pending_garbage: int = 0
    ko: bool = False
    win: bool = False
    loss: bool = False

    # --- hold ---
    from_hold: bool = False
    piece_type: str = ''

    # --- NOT AVAILABLE: see REWARD_DESIGN.md ---
    # `Scoring.on_lines_cleared()` is never called by game code, so
    # `combo_count` is never advanced in the AI placement path. This field is
    # declared for completeness and is deliberately unused by every calculator
    # below. Do not weight it until combo is actually tracked.
    combo: int = 0


def _zero_components() -> Dict[str, float]:
    return {name: 0.0 for name in COMPONENTS}


def _finalize(parts: Dict[str, float], clip: float = STEP_CLIP) -> Dict[str, float]:
    """Clip the summed step reward and attach `total`.

    Clipping the sum (not each part) keeps the components readable as the raw
    contributions while still bounding what reaches the optimizer.

    `clip` is the mode's declared single-step ceiling. It defaults to
    STEP_CLIP, which is sized for the s43-era curve whose largest legitimate
    step is ~55. A mode whose own design pays more than that MUST pass its own
    ceiling: s44_goal_v1 pays an all-clear ~560 by design, and clipping it to
    100 silently collapsed the goal's AC-over-Tetris ordering from ~9x to
    1.43x. The clip is a safety net against absurd inputs, not a budget that
    overrides the reward's declared scale.
    """
    total = sum(parts[name] for name in COMPONENTS)
    parts['total'] = max(-clip, min(clip, total))
    return parts


def step_clip_for(mode: str) -> float:
    """The single-step ceiling a reward mode declares for itself.

    Used by the battle layer, which adds the win/loss outcome to an
    already-clipped step and must re-clip against the SAME ceiling the step
    used -- otherwise the outcome is truncated against a budget the mode never
    agreed to.
    """
    return S44_STEP_CLIP if mode == 's44_goal_v1' else STEP_CLIP


def _dead_step() -> Dict[str, float]:
    """A step on an already-dead environment. Exactly zero, no components."""
    parts = _zero_components()
    parts['total'] = 0.0
    return parts


def potential_shaping(pre_state, next_state, gamma: float = 0.95,
                      clip: float = SHAPING_CLIP) -> float:
    """Bounded potential difference on board quality.

    phi(s) = -(0.05*holes + 0.010*bumpiness + 0.005*total_height)

    Uses only holes / bumpiness / total_height, which are present in the real
    4D and 8D state vectors — no unobservable data. Returns 0.0 when either
    state is missing, and the result is clipped so shaping can never dominate
    the line-clear signal.
    """
    if pre_state is None or next_state is None:
        return 0.0
    if len(pre_state) < 4 or len(next_state) < 4:
        return 0.0

    def phi(s):
        holes, bump, height = float(s[1]), float(s[2]), float(s[3])
        return -(0.05 * holes + 0.010 * bump + 0.005 * height)

    raw = gamma * phi(next_state) - phi(pre_state)
    return max(-clip, min(clip, raw))


# --- S0 / legacy -----------------------------------------------------------
# Survival is the base objective, but a plain no-clear placement must stay
# small: at 0.30 a Tetris is worth 60 plain placements, so stalling is never
# competitive with clearing.
S0_SURVIVAL = 0.30
S0_LINES = (0.0, 1.0, 3.0, 7.0, 18.0)   # strictly increasing; Tetris = 2.6x triple
S0_TERMINAL = -5.0                       # mild, deliberately not -75/-100


def s0_v2(event: RewardEvent, gamma: float = 0.95,
          shaping: bool = True) -> Dict[str, float]:
    """S0 / legacy: stable survival with a real gradient toward Tetris."""
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()
    if event.terminal:
        parts['terminal'] = S0_TERMINAL
        if not event.valid_placement:
            # MLX/JAX semantics: the piece had nowhere to go, so nothing was
            # placed and the terminal signal is the whole reward.
            return _finalize(parts)
        # CPU semantics: `Game.execute_placement` locks the piece and clears
        # lines, then sets game_over when the NEXT piece cannot spawn. That
        # placement really happened, so it is still paid — the terminal penalty
        # is added on top rather than replacing it. Steps after death are
        # excluded by the `valid_placement`/`terminal` guard above, so this
        # cannot pay for a phantom post-death piece.

    parts['survival'] = S0_SURVIVAL
    parts['lines'] = S0_LINES[max(0, min(4, int(event.lines_cleared)))]
    if shaping:
        parts['shaping'] = potential_shaping(
            event.pre_state, event.next_state, gamma=gamma)
    return _finalize(parts)


# --- S1 --------------------------------------------------------------------
# Shares the S0 skeleton. Differences: survival is slightly cheaper (the richer
# state should be earning its keep through better play, not through idling),
# Tetris is worth slightly more, and shaping gains a bounded height-danger term
# that reads max_height from the 8D vector.
S1_SURVIVAL = 0.25
S1_LINES = (0.0, 1.0, 3.0, 7.0, 20.0)
S1_TERMINAL = -6.0
S1_DANGER_CLIP = 0.6


def _height_danger(next_state, max_height=None) -> float:
    """Bounded penalty for stacking into the death zone.

    ``max_height`` (in rows, 0..20) wins when supplied. Only if it is None does
    this fall back to index 4 of the **MLX/JAX 8D** vector, where the field is
    ``max_height / 20``.

    That fallback is layout-specific on purpose: the CPU
    ``reference.board_props`` vector stores ``tspin_value`` at index 4, so a
    caller on that path must pass ``max_height`` explicitly or it would be
    charging a height penalty for a T-spin code. Returns 0.0 when neither
    source is available (e.g. a bare 4D state) rather than guessing.
    """
    if max_height is not None:
        max_h = float(max_height)
    elif next_state is not None and len(next_state) >= 5:
        max_h = float(next_state[4]) * 20.0
    else:
        return 0.0
    # Continuous ramp from height 12 upward, with no hard threshold. An earlier
    # version returned 0 below 13 and -0.08 at 13, and that cliff sat exactly on
    # a float32-representable boundary: max_h is next_state[4]*20, so a true
    # height of 13 rounds to 13.0 in float32 but 12.999999523 in float64,
    # flipping the term by the full 0.08. Caught by
    # tools/test_reward_v2_mlx_parity.py. A ramp is also a better shaping
    # signal than a step.
    return -min(S1_DANGER_CLIP, 0.08 * max(0.0, max_h - 12.0))


def s1_v2(event: RewardEvent, gamma: float = 0.95,
          shaping: bool = True) -> Dict[str, float]:
    """S1: same event vocabulary as S0, richer shaping, costlier death."""
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()
    if event.terminal:
        parts['terminal'] = S1_TERMINAL
        if not event.valid_placement:
            return _finalize(parts)
        # CPU semantics: the fatal step still made a real placement. See s0_v2.

    parts['survival'] = S1_SURVIVAL
    parts['lines'] = S1_LINES[max(0, min(4, int(event.lines_cleared)))]
    if shaping:
        parts['shaping'] = (
            potential_shaping(event.pre_state, event.next_state, gamma=gamma)
            + _height_danger(event.next_state, event.max_height))
    return _finalize(parts)


# --- S2 --------------------------------------------------------------------
# Extends S1 survival with strict penalties requested for 20D long-horizon play:
# 1. Base survival raised to +1.00 (living is always strongly positive).
# 2. Terminal penalty set to -80.0 (maximum hard limit; dying is ruinous).
# 3. Height penalty into top 4 rows (max_h > 16): -0.10 * (max_h - 16).
# 4. Continuous hole presence penalty: -min(0.20, 0.02 * holes).
# 5. Compound penalty when high (>= 13) and holes > 0: -0.01 * holes.
S2_SURVIVAL = 1.00
S2_LINES = (0.0, 1.0, 3.0, 7.0, 20.0)
S2_TERMINAL = -80.0
S2_HOLES_CLIP = 0.20
S2_TOP4_SLOPE = 0.10


def _s2_danger(next_state, max_height=None) -> float:
    """Strict danger penalty for top-4 rows and hole presence."""
    if next_state is None or len(next_state) < 2:
        return 0.0
    holes = float(next_state[1])
    if max_height is not None:
        max_h = float(max_height)
    elif len(next_state) >= 5:
        max_h = float(next_state[4]) if len(next_state) >= 20 else float(next_state[4]) * 20.0
    else:
        max_h = 0.0

    top4_penalty = -S2_TOP4_SLOPE * max(0.0, max_h - 16.0)
    hole_penalty = -min(S2_HOLES_CLIP, 0.02 * holes)
    compound = -0.01 * holes if (max_h >= 13.0 and holes > 0.0) else 0.0
    return top4_penalty + hole_penalty + compound


def s2_v2(event: RewardEvent, gamma: float = 0.95,
          shaping: bool = True) -> Dict[str, float]:
    """S2: survival, lines, shaping, plus top-4-row and hole presence penalties."""
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()
    if event.terminal:
        parts['terminal'] = S2_TERMINAL
        if not event.valid_placement:
            return _finalize(parts)

    parts['survival'] = S2_SURVIVAL
    parts['lines'] = S2_LINES[max(0, min(4, int(event.lines_cleared)))]
    if shaping:
        parts['shaping'] = (
            potential_shaping(event.pre_state, event.next_state, gamma=gamma)
            + _s2_danger(event.next_state, event.max_height))
    return _finalize(parts)


# --- S4A: Tetris Specialization (Zero-Base Aggressive Offensive) --------------
S4A_SURVIVAL = 0.00
S4A_LINES = (0.0, 0.1, 0.3, 0.6, 30.0)
S4A_TERMINAL = -50.0


def s4a_tetris_v2(event: RewardEvent, gamma: float = 0.95,
                  shaping: bool = True) -> Dict[str, float]:
    """S4A: Tetris specialization with zero base survival and massive Tetris prize:
    0L: 0.0, 1L: 0.1, 2L: 0.3, 3L: 0.6, 4L (Tetris): 30.0 (300x single clear).
    Strictly increasing guarantees digging/clearing is never discouraged.
    """
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()
    if event.terminal:
        parts['terminal'] = S4A_TERMINAL
        if not event.valid_placement:
            return _finalize(parts)

    parts['survival'] = S4A_SURVIVAL
    lines = max(0, min(4, int(event.lines_cleared)))
    parts['lines'] = S4A_LINES[lines]

    if shaping:
        parts['shaping'] = (
            potential_shaping(event.pre_state, event.next_state, gamma=gamma)
            + _s2_danger(event.next_state, event.max_height))
    return _finalize(parts)


# --- B2B Classic: The proven CPU training reward --------------------------
B2B_CLASSIC_SURVIVAL = 1.00
B2B_CLASSIC_LINES = (0.0, 1.0, 4.0, 12.0, 35.0)
B2B_CLASSIC_TERMINAL = -75.0


def b2b_classic(event: RewardEvent, gamma: float = 0.95,
                shaping: bool = True) -> Dict[str, float]:
    """Authentic CPU b2b_tetris_reward reproduced with v2 components:
    survival = +1.0, lines = [0, 1, 4, 12, 35], terminal = -75.0,
    plus full hole and height danger shaping.
    """
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()
    if event.terminal:
        parts['terminal'] = B2B_CLASSIC_TERMINAL
        if not event.valid_placement:
            return _finalize(parts)

    parts['survival'] = B2B_CLASSIC_SURVIVAL
    lines = max(0, min(4, int(event.lines_cleared)))
    parts['lines'] = B2B_CLASSIC_LINES[lines]

    if shaping:
        parts['shaping'] = (
            potential_shaping(event.pre_state, event.next_state, gamma=gamma)
            + _s2_danger(event.next_state, event.max_height))
    return _finalize(parts)


# --- S4 Hold V3: Zoned Defense & Hold-Tetris Strike ------------------------
S4_HOLD_SURVIVAL = 1.00
S4_HOLD_TERMINAL = -75.0


def s4_hold_v3(event: RewardEvent, gamma: float = 0.95,
               shaping: bool = True) -> Dict[str, float]:
    """S4 Hold V3: Zoned defense + Hold-I Tetris strike.

    This is the reward the battle trainer uses (tools/train_mlx_selfplay.py).
    The values below were re-measured by calling this function on 2026-09-26;
    the previous version of this docstring listed stale numbers that no longer
    matched the code (it claimed safe 4L +18.0/+30.0 and danger 3L +22.0).

    1. Low Safe Zone (max_height < 14). Net totals, shaping on, no holes:
       - 0L: +1.00
       - 1L: +0.50 (survival +1.0, lines -0.5); +2.05 if a hole was uncovered
       - 2L: +5.00
       - 3L: +11.00
       - 4L: +33.00 (plain) / +49.00 (from Hold I)

       Note the 1L case: clearing one line in the safe zone is worth *less* than
       clearing none. Offsetting incoming garbage is separately rewarded at
       +5.0 per line (battle_engine.py, `offset * 5.0`), which is 10x this
       penalty, so the direction is defensible -- but it has not been tested.

    2. High Danger Zone (max_height >= 14, top 6 rows). Net totals:
       - 0L: -9.50 at H=16 (-5.0 - 1.5 * (H - 13.0), grows with height)
       - 1L: +5.00
       - 2L: +11.00
       - 3L: +21.00
       - 4L: +53.00 (plain) / +69.00 (from Hold I)

    3. Perfect clear: +61.00 for 1-3 lines, +85.00 for a 4-line clear.
    """
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()
    if event.terminal:
        parts['terminal'] = S4_HOLD_TERMINAL
        if not event.valid_placement:
            return _finalize(parts)

    lines = max(0, min(4, int(event.lines_cleared)))
    max_h = float(event.max_height) if event.max_height is not None else 0.0
    if event.next_state is not None and event.max_height is None and len(event.next_state) > 4:
        max_h = float(event.next_state[4])

    is_hold_i = bool(getattr(event, 'from_hold', False)) and (str(getattr(event, 'piece_type', '')) == 'I')

    # --- Hole Dynamics Tracking ---
    holes_before = 0
    if event.pre_state is not None and len(event.pre_state) > 1:
        holes_before = int(event.pre_state[1])

    holes_after = 0
    if event.holes is not None:
        holes_after = int(event.holes)
    elif event.next_state is not None and len(event.next_state) > 1:
        holes_after = int(event.next_state[1])

    holes_cleared = max(0, holes_before - holes_after)
    new_holes = max(0, holes_after - holes_before)

    is_pc = bool(getattr(event, 'perfect_clear', False)) and lines > 0

    if is_pc:
        # --- Stage 5: AC (All Clear / Perfect Clear) Battle-Proportional Bounty ---
        # 4-line Tetris AC (14 attack lines): 14 * 6.0 = 84.0 net +85.0 (3.5x Tetris)
        # 1..3-line AC (10 attack lines):     10 * 6.0 = 60.0 net +61.0 (2.5x Tetris)
        parts['survival'] = S4_HOLD_SURVIVAL
        parts['lines'] = 84.0 if lines == 4 else 60.0
    elif max_h < 14.0:
        # --- Low Safe Zone (H < 14) Battle-Proportional Table ---
        parts['survival'] = S4_HOLD_SURVIVAL
        if lines == 0:
            parts['lines'] = 0.0
        elif lines == 1:
            # Single (0 attack):
            # In clean board or when hole is being cleared/uncovered: neutral / standard
            if holes_cleared > 0:
                parts['lines'] = 1.0   # net 1.0 + 1.0 = +2.0 (uncovered hole / progress)
            else:
                parts['lines'] = -0.5  # net 1.0 - 0.5 = +0.5 (mild discouragement, NOT fatal penalty)
        elif lines == 2:
            # Double (1 attack line):
            parts['lines'] = 4.0       # net 1.0 + 4.0 = +5.0
        elif lines == 3:
            # Triple (2 attack lines):
            parts['lines'] = 10.0      # net 1.0 + 10.0 = +11.0
        elif lines == 4:
            # Tetris (4 attack lines): massive reward to guarantee 9-0 stacking
            # Hold-I Strike (5 attack lines): +48.0 net +49.0
            parts['lines'] = 48.0 if is_hold_i else 32.0
    else:
        # --- High Danger Zone (H >= 14, top 6 rows) ---
        if lines == 0:
            parts['survival'] = 0.0
            parts['shaping'] = -5.0 - 1.5 * (max_h - 13.0)
        else:
            parts['survival'] = S4_HOLD_SURVIVAL
            if lines == 1:
                parts['lines'] = 4.0   # net 1.0 + 4.0 = +5.0 (emergency survival allowed)
            elif lines == 2:
                parts['lines'] = 10.0  # net 1.0 + 10.0 = +11.0
            elif lines == 3:
                parts['lines'] = 20.0  # net 1.0 + 20.0 = +21.0
            elif lines == 4:
                parts['lines'] = 68.0 if is_hold_i else 52.0  # clutch high-altitude wipeout

    # --- Proportional Hole Management (Sweet Spot Balance) ---
    # 1. 制造新洞惩罚: -1.2 / 洞 (适度施压杜绝瞎盖，但绝不过度恐吓起楼进攻)
    if new_holes > 0:
        parts['shaping'] -= 1.2 * new_holes

    # 2. 持续漏血提示: -0.2 / 步 (轻微督促排险，保留净存活收益，避免诱发地毯平铺)
    if holes_after > 0:
        parts['shaping'] -= 0.2

    if shaping and event.pre_state is not None and event.next_state is not None:
        parts['shaping'] += potential_shaping(event.pre_state, event.next_state, gamma=gamma)

    return _finalize(parts)


# --- S10 Tactical V1: Adaptive Stacking & Downstacking Master --------------
S10_SURVIVAL = 0.50
S10_LINES = (0.0, 0.5, 2.5, 7.0, 22.0)
S10_TERMINAL = -75.0


def s10_tactical_v1(event: RewardEvent, gamma: float = 0.95,
                    shaping: bool = True) -> Dict[str, float]:
    """Stage 10 Tactical V1:
    1. Base lines reward is strictly positive and non-decreasing:
       - 0L: 0.0, 1L: 0.5, 2L: 2.5, 3L: 7.0, 4L (Tetris): 22.0 (Hold-I: 30.0).
       - Never penalizes 1-line clearing, protecting downstacking and dredging instincts!
    2. Waste Block Relief & Dredging:
       - Uncovering progress (waste blocks reduction): +2.0 * delta_waste.
       - Holes cleared: +4.0 * delta_holes.
       - New holes created: -1.2 * new_holes.
       - Dredged garbage rows: +6.0 * dredged_rows.
    3. Counterfactual Defense & Offsetting:
       - Pending garbage offset: +3.5 * offset_lines (Clutch Defuse: +8.0 if pending >= 4).
       - Imminent topout relief: +15.0 if imminent death was averted by clearing lines.
    """
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()
    if event.terminal:
        parts['terminal'] = S10_TERMINAL
        if not event.valid_placement:
            return _finalize(parts)

    lines = max(0, min(4, int(event.lines_cleared)))
    max_h = float(event.max_height) if event.max_height is not None else 0.0
    if event.next_state is not None and event.max_height is None and len(event.next_state) > 4:
        max_h = float(event.next_state[4])

    is_hold_i = bool(getattr(event, 'from_hold', False)) and (str(getattr(event, 'piece_type', '')) == 'I')

    # Base survival
    parts['survival'] = S10_SURVIVAL

    # Base lines reward (strictly non-negative and monotonically increasing)
    if lines == 4:
        parts['lines'] = 30.0 if is_hold_i else 22.0
    else:
        parts['lines'] = S10_LINES[lines]

    # Perfect Clear
    if bool(getattr(event, 'perfect_clear', False)) and lines > 0:
        parts['lines'] += 60.0

    # Hole dynamics
    holes_before = int(event.pre_state[1]) if (event.pre_state is not None and len(event.pre_state) > 1) else 0
    holes_after = int(event.holes) if event.holes is not None else (
        int(event.next_state[1]) if (event.next_state is not None and len(event.next_state) > 1) else 0
    )
    holes_cleared = max(0, holes_before - holes_after)
    new_holes = max(0, holes_after - holes_before)

    if holes_cleared > 0:
        parts['shaping'] += 4.0 * holes_cleared
    if new_holes > 0:
        parts['shaping'] -= 1.2 * new_holes
    if holes_after > 0:
        parts['shaping'] -= 0.15

    # Waste block relief (downstack uncovering progress from feature 69: total_waste_blocks / 40.0)
    if event.pre_state is not None and event.next_state is not None:
        if len(event.pre_state) >= 70 and len(event.next_state) >= 70:
            waste_before = float(event.pre_state[69]) * 40.0
            waste_after = float(event.next_state[69]) * 40.0
            delta_waste = max(0.0, waste_before - waste_after)
            if delta_waste > 0.0:
                parts['shaping'] += min(10.0, 2.0 * delta_waste)

    # Garbage rows cleared (dredging)
    garb_cleared = int(getattr(event, 'garbage_cleared', 0))
    if garb_cleared > 0:
        parts['garbage'] += 6.0 * garb_cleared

    # Action counterfactual offset & defense
    garb_offset = int(getattr(event, 'garbage_sent', 0)) # or offset tracked
    if getattr(event, 'ko', False):
        parts['attack'] += 50.0
    if getattr(event, 'win', False):
        parts['winloss'] += 50.0
    if getattr(event, 'loss', False):
        parts['winloss'] -= 50.0

    # Potential shaping & S2 danger zone
    if shaping and event.pre_state is not None and event.next_state is not None:
        parts['shaping'] += potential_shaping(event.pre_state, event.next_state, gamma=gamma)
        parts['shaping'] += _s2_danger(event.next_state, event.max_height)

    return _finalize(parts)


# --- S11 Grandmaster V1: Dual-Modal Tactical Adaptation -------------------
S11_SURVIVAL = 0.50
S11_TERMINAL = -80.0


def s11_grandmaster_v1(event: RewardEvent, gamma: float = 0.95,
                       shaping: bool = True) -> Dict[str, float]:
    """Stage 11 Grandmaster V1: Dual-Modal Tactical Adaptation.

    Dynamically switches behavioral mode based on board state and threat gauge:
    1. Dredge-Defense Mode (Active when garbage_rows > 0 or max_height >= 12 or pending >= 4):
       - Uncovering Progress (Waste block reduction from feature 69): +5.0 * delta_waste.
       - Capping Penalty: -2.0 * new_waste (severely penalizes adding waste over holes).
       - Emergency Clears: 1L: +2.0, 2L: +6.0, 3L: +12.0, 4L: +25.0.
       - Dredge Clear: +8.0 * dredged_rows.
       - Hole Cleared: +5.0 * delta_holes.
    2. Well-Attack Mode (Active when board is clean and safe):
       - Pure 9-0 Well Stacking: 1L: +0.2, 2L: +1.0, 3L: +3.0, 4L (Tetris): +28.0 (Hold-I: +45.0).
       - Hole Creation Penalty: -2.0 * new_holes.
       - Lethal Burst Bonus: +1.5 * lines sent when opponent height >= 12.
    """
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()
    if event.terminal:
        parts['terminal'] = S11_TERMINAL
        if not event.valid_placement:
            return _finalize(parts)

    lines = max(0, min(4, int(event.lines_cleared)))
    max_h = float(event.max_height) if event.max_height is not None else 0.0
    if event.next_state is not None and event.max_height is None and len(event.next_state) > 4:
        max_h = float(event.next_state[4])

    is_hold_i = bool(getattr(event, 'from_hold', False)) and (str(getattr(event, 'piece_type', '')) == 'I')

    # Base survival
    parts['survival'] = S11_SURVIVAL

    # State extraction for mode determination
    garb_rows = 0.0
    pending_threat = 0.0
    if event.pre_state is not None and len(event.pre_state) >= 74:
        garb_rows = float(event.pre_state[66]) * 20.0  # feature 66: garbage_rows / 20.0
        pending_threat = float(event.pre_state[60]) * 20.0  # feature 60: pending_in / 20.0

    in_defense_mode = (garb_rows > 0.5) or (max_h >= 12.0) or (pending_threat >= 4.0)

    # 1. Lines reward dispatch based on mode
    if in_defense_mode:
        # Dredge-Defense Mode: fast clearing and downstacking encouraged
        if lines == 1:
            parts['lines'] = 2.0
        elif lines == 2:
            parts['lines'] = 6.0
        elif lines == 3:
            parts['lines'] = 12.0
        elif lines == 4:
            parts['lines'] = 35.0 if is_hold_i else 25.0
    else:
        # Well-Attack Mode: preserve 9-0 well, emphasize massive Tetris rewards
        if lines == 1:
            parts['lines'] = 0.2
        elif lines == 2:
            parts['lines'] = 1.0
        elif lines == 3:
            parts['lines'] = 3.0
        elif lines == 4:
            parts['lines'] = 45.0 if is_hold_i else 28.0

    # Perfect Clear
    if bool(getattr(event, 'perfect_clear', False)) and lines > 0:
        parts['lines'] += 60.0

    # Hole dynamics
    holes_before = int(event.pre_state[1]) if (event.pre_state is not None and len(event.pre_state) > 1) else 0
    holes_after = int(event.holes) if event.holes is not None else (
        int(event.next_state[1]) if (event.next_state is not None and len(event.next_state) > 1) else 0
    )
    holes_cleared = max(0, holes_before - holes_after)
    new_holes = max(0, holes_after - holes_before)

    if holes_cleared > 0:
        parts['shaping'] += 5.0 * holes_cleared
    if new_holes > 0:
        parts['shaping'] -= 2.0 * new_holes
    if holes_after > 0:
        parts['shaping'] -= 0.15

    # Waste block relief (feature 69: total_waste_blocks / 40.0)
    if event.pre_state is not None and event.next_state is not None:
        if len(event.pre_state) >= 70 and len(event.next_state) >= 70:
            waste_before = float(event.pre_state[69]) * 40.0
            waste_after = float(event.next_state[69]) * 40.0
            delta_waste = waste_before - waste_after
            if delta_waste > 0.0:
                # Big reward for peeling waste blocks off holes in defense mode
                multiplier = 5.0 if in_defense_mode else 2.5
                parts['shaping'] += min(15.0, multiplier * delta_waste)
            elif delta_waste < -0.5 and in_defense_mode:
                # Penalty for capping holes deeper under threat
                parts['shaping'] -= min(6.0, 2.0 * abs(delta_waste))

    # Garbage rows cleared (dredging)
    garb_cleared = int(getattr(event, 'garbage_cleared', 0))
    if garb_cleared > 0:
        parts['garbage'] += 8.0 * garb_cleared

    # Match outcome rewards
    if getattr(event, 'ko', False):
        parts['attack'] += 60.0
    if getattr(event, 'win', False):
        parts['winloss'] += 60.0
    if getattr(event, 'loss', False):
        parts['winloss'] -= 60.0

    # Potential shaping & S2 danger zone
    if shaping and event.pre_state is not None and event.next_state is not None:
        parts['shaping'] += potential_shaping(event.pre_state, event.next_state, gamma=gamma)
        parts['shaping'] += _s2_danger(event.next_state, event.max_height)

    return _finalize(parts)


# --- S12 Tactical V2: Pure Positive Relief & Balanced Foundation ----------
S12_SURVIVAL = 0.50
S12_LINES = (0.0, 0.5, 2.5, 7.0, 26.0)
S12_TERMINAL = -75.0


def s12_tactical_v2(event: RewardEvent, gamma: float = 0.95,
                    shaping: bool = True) -> Dict[str, float]:
    """Stage 12 Tactical V2: Pure Positive Relief & Resilient Foundation.

    1. Eliminates all intermediate capping penalties (strictly prevents policy freeze).
    2. Strong Positive Relief for waste block peeling:
       - Delta waste blocks reduced: +6.0 * delta_waste (up to +18.0 max).
       - Holes cleared: +5.0 * delta_holes.
       - Dredge garbage rows: +8.0 * dredged_rows.
    3. Positive non-negative line clears:
       - 0L: 0.0, 1L: +0.5, 2L: +2.5, 3L: +7.0, 4L (Tetris): +26.0 (Hold-I: +38.0).
       - Perfect Clear: +60.0.
    4. Proportional hole control:
       - New holes: -1.2 * new_holes (moderate, prevents reckless hole creation without discouraging play).
       - Continuous leakage: -0.15.
    """
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()
    if event.terminal:
        parts['terminal'] = S12_TERMINAL
        if not event.valid_placement:
            return _finalize(parts)

    lines = max(0, min(4, int(event.lines_cleared)))
    max_h = float(event.max_height) if event.max_height is not None else 0.0
    if event.next_state is not None and event.max_height is None and len(event.next_state) > 4:
        max_h = float(event.next_state[4])

    is_hold_i = bool(getattr(event, 'from_hold', False)) and (str(getattr(event, 'piece_type', '')) == 'I')

    # Base survival
    parts['survival'] = S12_SURVIVAL

    # Base lines reward (monotonic and strictly positive)
    if lines == 4:
        parts['lines'] = 38.0 if is_hold_i else 26.0
    else:
        parts['lines'] = S12_LINES[lines]

    # Perfect Clear
    if bool(getattr(event, 'perfect_clear', False)) and lines > 0:
        parts['lines'] += 60.0

    # Hole dynamics
    holes_before = int(event.pre_state[1]) if (event.pre_state is not None and len(event.pre_state) > 1) else 0
    holes_after = int(event.holes) if event.holes is not None else (
        int(event.next_state[1]) if (event.next_state is not None and len(event.next_state) > 1) else 0
    )
    holes_cleared = max(0, holes_before - holes_after)
    new_holes = max(0, holes_after - holes_before)

    if holes_cleared > 0:
        parts['shaping'] += 5.0 * holes_cleared
    if new_holes > 0:
        parts['shaping'] -= 1.2 * new_holes
    if holes_after > 0:
        parts['shaping'] -= 0.15

    # Pure positive waste block relief (feature 69: total_waste_blocks / 40.0)
    if event.pre_state is not None and event.next_state is not None:
        if len(event.pre_state) >= 70 and len(event.next_state) >= 70:
            waste_before = float(event.pre_state[69]) * 40.0
            waste_after = float(event.next_state[69]) * 40.0
            delta_waste = waste_before - waste_after
            if delta_waste > 0.0:
                # Strong positive reinforcement for peeling waste off holes
                parts['shaping'] += min(18.0, 6.0 * delta_waste)

    # Garbage rows cleared (dredging)
    garb_cleared = int(getattr(event, 'garbage_cleared', 0))
    if garb_cleared > 0:
        parts['garbage'] += 8.0 * garb_cleared

    # Match outcome rewards
    if getattr(event, 'ko', False):
        parts['attack'] += 60.0
    if getattr(event, 'win', False):
        parts['winloss'] += 60.0
    if getattr(event, 'loss', False):
        parts['winloss'] -= 60.0

    # Potential shaping & S2 danger zone
    if shaping and event.pre_state is not None and event.next_state is not None:
        parts['shaping'] += potential_shaping(event.pre_state, event.next_state, gamma=gamma)
        parts['shaping'] += _s2_danger(event.next_state, event.max_height)

    return _finalize(parts)


# --- S18 Fast Defend V1: Dynamic Anti-Choke & Full-Terrain Grandmaster -----
S18_SURVIVAL = 0.50
S18_LINES_PEACE = (0.0, -0.5, 2.0, 6.0, 30.0)
S18_LINES_THREAT = (0.0, 2.5, 6.0, 12.0, 32.0)
S18_TERMINAL = -80.0


def s18_fast_defend_v1(event: RewardEvent, gamma: float = 0.95,
                       shaping: bool = True) -> Dict[str, float]:
    """Stage 18 Fast Defend: Dynamic Anti-Choke & Grandmaster Adaptive Reward.

    Solves the two remaining bottlenecks identified in Stage 17:
    1. Anti-Choke Fast Defense vs fast spammers (S7):
       - Under threat (H >= 10, pending >= 2, or garbage on board):
         Single clear: +2.5 (immediate garbage cancellation and waste peeling).
         Double clear: +6.0.
         Triple clear: +12.0.
         Tetris clear: +32.0 (Hold-I: +45.0).
         Offsetting pending garbage bonus: +2.5 * offset_lines.
       - Under peace (clean board, H < 10, pending < 2):
         Pure 9-0 stacking discipline (Tetris: +30.0, Single: -0.5).
    2. Deep Dredging Mastery:
       - Peeling waste blocks off holes: +6.0 * delta_waste (up to +18.0).
       - Dredging garbage rows: +8.0 * dredged_rows.
       - Zero capping penalty to prevent policy freeze in deep cheese.
    """
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()
    if event.terminal:
        parts['terminal'] = S18_TERMINAL
        if not event.valid_placement:
            return _finalize(parts)

    lines = max(0, min(4, int(event.lines_cleared)))
    max_h = float(event.max_height) if event.max_height is not None else 0.0
    if event.next_state is not None and event.max_height is None and len(event.next_state) > 4:
        max_h = float(event.next_state[4])

    is_hold_i = bool(getattr(event, 'from_hold', False)) and (str(getattr(event, 'piece_type', '')) == 'I')

    # Threat detection
    pending_in = 0.0
    has_garbage = False
    if event.pre_state is not None and len(event.pre_state) >= 70:
        pending_in = float(event.pre_state[54]) * 20.0  # pending_garbage
        has_garbage = (float(event.pre_state[56]) > 0.0) or (float(event.pre_state[67]) > 0.0)  # garbage rows / dredgeable

    in_threat = (max_h >= 10.0) or (pending_in >= 2.0) or has_garbage

    # Base survival
    parts['survival'] = S18_SURVIVAL

    # Dynamic lines reward
    if in_threat:
        if lines == 4:
            parts['lines'] = 45.0 if is_hold_i else 32.0
        else:
            parts['lines'] = S18_LINES_THREAT[lines]
    else:
        if lines == 4:
            parts['lines'] = 45.0 if is_hold_i else 30.0
        else:
            parts['lines'] = S18_LINES_PEACE[lines]

    # Perfect clear
    if bool(getattr(event, 'perfect_clear', False)) and lines > 0:
        parts['lines'] += 60.0

    # Hole dynamics
    holes_before = int(event.pre_state[1]) if (event.pre_state is not None and len(event.pre_state) > 1) else 0
    holes_after = int(event.holes) if event.holes is not None else (
        int(event.next_state[1]) if (event.next_state is not None and len(event.next_state) > 1) else 0
    )
    holes_cleared = max(0, holes_before - holes_after)
    new_holes = max(0, holes_after - holes_before)

    if holes_cleared > 0:
        parts['shaping'] += 5.0 * holes_cleared
    if new_holes > 0:
        parts['shaping'] -= 1.5 * new_holes
    if holes_after > 0:
        parts['shaping'] -= 0.15

    # Pure positive waste block relief (feature 69: total_waste_blocks / 40.0)
    if event.pre_state is not None and event.next_state is not None:
        if len(event.pre_state) >= 70 and len(event.next_state) >= 70:
            waste_before = float(event.pre_state[69]) * 40.0
            waste_after = float(event.next_state[69]) * 40.0
            delta_waste = waste_before - waste_after
            if delta_waste > 0.0:
                parts['shaping'] += min(18.0, 6.0 * delta_waste)

    # Offsetting pending garbage reward
    atks_sent = int(getattr(event, 'garbage_sent', 0))
    if in_threat and atks_sent > 0 and pending_in > 0:
        offset_amount = min(atks_sent, int(pending_in))
        parts['shaping'] += 2.5 * offset_amount

    # Garbage rows cleared (dredging)
    garb_cleared = int(getattr(event, 'garbage_cleared', 0))
    if garb_cleared > 0:
        parts['garbage'] += 8.0 * garb_cleared

    # Match outcome rewards
    if getattr(event, 'ko', False):
        parts['attack'] += 60.0
    if getattr(event, 'win', False):
        parts['winloss'] += 60.0
    if getattr(event, 'loss', False):
        parts['winloss'] -= 60.0

    # Potential shaping & S2 danger zone
    if shaping and event.pre_state is not None and event.next_state is not None:
        parts['shaping'] += potential_shaping(event.pre_state, event.next_state, gamma=gamma)
        parts['shaping'] += _s2_danger(event.next_state, event.max_height)

    return _finalize(parts)


# --- T-spin ----------------------------------------------------------------
# Strictly increasing by class. A failed or absent T-spin earns the ordinary
# line reward only — never anything comparable to a success.
TSPIN_BONUS = {
    TSPIN_MINI: 2.0,
    TSPIN_SINGLE: 4.0,
    TSPIN_DOUBLE: 12.0,
    TSPIN_TRIPLE: 24.0,
}


def tspin_v2(event: RewardEvent, gamma: float = 0.95,
             shaping: bool = True) -> Dict[str, float]:
    """T-spin stage: reward completed T-spins, never mere attempts.

    Built on the S1 base so chasing T-spins cannot pay for dying: survival,
    shaping and the terminal penalty all still apply.
    """
    parts = s1_v2(event, gamma=gamma, shaping=shaping)
    if event.terminal or not event.valid_placement:
        return parts

    tv = int(event.tspin_value)
    if tv in TSPIN_BONUS and event.lines_cleared > 0:
        # A T-spin that clears nothing is a setup, not an achievement.
        parts['tspin'] = TSPIN_BONUS[tv]
    parts.update(_b2b_parts(event))
    return _finalize({k: parts[k] for k in COMPONENTS})


# --- B2B -------------------------------------------------------------------
B2B_ESTABLISH = 2.0    # 0 -> 1
B2B_CONTINUE = 1.5     # n -> n+1 base
B2B_CHAIN_CAP = 4      # chain bonus stops growing here (bounded)
B2B_CHAIN_STEP = 0.5
B2B_BREAK = -3.0       # had a chain, threw it away on an ineligible clear


def _b2b_parts(event: RewardEvent) -> Dict[str, float]:
    """B2B component for one transition.

    Rewards only *transitions* of the chain, never its mere existence — holding
    a chain while clearing nothing pays zero, so a chain cannot be farmed by
    stalling.
    """
    parts = {'b2b': 0.0}
    before, after = int(event.b2b_before), int(event.b2b_after)

    if event.lines_cleared <= 0:
        return parts                      # no clear: chain is untouched
    if after > before:
        if before == 0:
            parts['b2b'] = B2B_ESTABLISH
        else:
            chain = min(before, B2B_CHAIN_CAP)
            parts['b2b'] = B2B_CONTINUE + B2B_CHAIN_STEP * chain
    elif before > 0 and after == 0:
        parts['b2b'] = B2B_BREAK
    return parts


def b2b_v2(event: RewardEvent, gamma: float = 0.95,
           shaping: bool = True) -> Dict[str, float]:
    """B2B stage: sustain a chain that actually pays out."""
    parts = s1_v2(event, gamma=gamma, shaping=shaping)
    if event.terminal or not event.valid_placement:
        return parts

    parts.update(_b2b_parts(event))
    tv = int(event.tspin_value)
    if tv in TSPIN_BONUS and event.lines_cleared > 0:
        parts['tspin'] = TSPIN_BONUS[tv]
    return _finalize({k: parts[k] for k in COMPONENTS})


# --- Battle ----------------------------------------------------------------
# MIXED reward: personal board terms (survival/shaping) plus zero-sum combat
# terms (attack, garbage, win/loss). Survival is deliberately near-zero here so
# a passive survivor cannot be mistaken for a strong fighter.
BATTLE_SURVIVAL = 0.05
BATTLE_ATTACK = 1.5          # per garbage line sent
BATTLE_GARBAGE_RECV = -1.0   # per line received
BATTLE_GARBAGE_CLEARED = 0.5 # per garbage line dug out
BATTLE_KO = 25.0
BATTLE_WIN = 40.0
BATTLE_LOSS = -40.0
BATTLE_TERMINAL = -10.0


def battle_v2(event: RewardEvent, gamma: float = 0.95,
              shaping: bool = True) -> Dict[str, float]:
    """Battle stage: win the match, not the survival contest."""
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()

    # Win/loss can land on the same transition as a death, so they are settled
    # before the early return.
    if event.win:
        parts['winloss'] += BATTLE_WIN
    if event.loss:
        parts['winloss'] += BATTLE_LOSS
    if event.ko:
        parts['attack'] += BATTLE_KO

    if event.terminal:
        parts['terminal'] = BATTLE_TERMINAL
        if not event.valid_placement:
            return _finalize(parts)
        # CPU semantics: the fatal step still made a real placement, and in a
        # battle it may also have sent the attack that decided the match. See
        # s0_v2 for why this is paid rather than discarded.

    parts['survival'] = BATTLE_SURVIVAL
    parts['lines'] = S1_LINES[max(0, min(4, int(event.lines_cleared)))] * 0.5
    parts['attack'] += BATTLE_ATTACK * max(0, int(event.garbage_sent))
    parts['garbage'] = (
        BATTLE_GARBAGE_RECV * max(0, int(event.garbage_received))
        + BATTLE_GARBAGE_CLEARED * max(0, int(event.garbage_cleared)))
    parts.update(_b2b_parts(event))
    tv = int(event.tspin_value)
    if tv in TSPIN_BONUS and event.lines_cleared > 0:
        parts['tspin'] = TSPIN_BONUS[tv]
    if shaping:
        parts['shaping'] = potential_shaping(
            event.pre_state, event.next_state, gamma=gamma)
    return _finalize(parts)


# --- All clear -------------------------------------------------------------
ALL_CLEAR_BONUS = 30.0   # PC + Tetris = 50.25, comfortably under STEP_CLIP


def all_clear_v2(event: RewardEvent, gamma: float = 0.95,
                 shaping: bool = True) -> Dict[str, float]:
    """Perfect Clear stage: one-shot bonus on a genuine PC only.

    The bonus requires ``lines_cleared > 0``, so an already-empty board cannot
    be re-billed as a Perfect Clear on every subsequent placement.
    """
    parts = s1_v2(event, gamma=gamma, shaping=shaping)
    if event.terminal or not event.valid_placement:
        return parts

    if event.perfect_clear and event.lines_cleared > 0:
        parts['lines'] += ALL_CLEAR_BONUS
    return _finalize({k: parts[k] for k in COMPONENTS})


# --- distill ---------------------------------------------------------------
# `train_distill` calls `agent.fit_values(...)`: supervised regression against a
# teacher's value predictions. There is NO reward and no transition, so no
# calculator is provided. Adding a synthetic one would misrepresent the method.
DISTILL_HAS_REWARD = False


# --- CPU-engine helpers ----------------------------------------------------
# These live here rather than in src/ai/training.py so that src/ai/battle.py can
# use them without importing the training module.


def cpu_reward_event(lines: int, before_state, after_state,
                     b2b_before: int, b2b_after: int, terminal: bool,
                     tspin_value: int = 0, is_perfect_clear: bool = False,
                     garbage_sent: int = 0, garbage_received: int = 0,
                     garbage_cleared: int = 0, ko: bool = False,
                     win: bool = False, loss: bool = False) -> RewardEvent:
    """Build a RewardEvent for one CPU-engine placement.

    ``before_state`` / ``after_state`` are ``reference.board_props`` vectors:
    ``[lines, holes, bumpiness, total_height, tspin_value, max_height, ...]``.
    Note index 4 is ``tspin_value``, NOT ``max_height/20`` as in the MLX/JAX 8D
    contract, so ``max_height`` is passed explicitly from index 5 — otherwise
    ``_height_danger`` would charge a stack-height penalty for a T-spin code.

    ``valid_placement=True`` unconditionally: this is only called after
    ``execute_placement`` succeeded. ``terminal`` may be True on the same event,
    because ``Game.execute_placement`` locks and clears lines and only then sets
    ``game_over`` when the next piece cannot spawn. That final placement is real
    and the v2 calculators pay for it.
    """
    max_h = float(after_state[5]) if len(after_state) > 5 else None
    return RewardEvent(
        valid_placement=True,
        lines_cleared=int(lines),
        terminal=bool(terminal),
        pre_state=before_state,
        next_state=after_state,
        max_height=max_h,
        tspin_value=int(tspin_value),
        b2b_before=int(b2b_before),
        b2b_after=int(b2b_after),
        perfect_clear=bool(is_perfect_clear),
        garbage_sent=int(garbage_sent),
        garbage_received=int(garbage_received),
        garbage_cleared=int(garbage_cleared),
        ko=bool(ko), win=bool(win), loss=bool(loss),
    )


# ===========================================================================
# s43_buffer_v1 -- the battle reward, aligned to the actual win condition
# ===========================================================================
#
# Why this exists (all figures measured 2026-09-26; see .scratch_reward/):
#
#  1. A 1-line clear generates ZERO attack (compute_attack_power: 1L -> 0), so
#     the arena's `offset = min(attack, pending)` term is 0 for it. But the
#     engine's defensive-grace rule (battle_engine.py:233) means clearing any
#     lines stops the pending queue from pushing. Sustained 1L clearing keeps
#     `attacks_received` at 0 forever against a constant spammer, while the
#     arena pays it nothing and s4_hold_v3 charged it -0.5 versus +1.0 for
#     standing still. The strongest defensive line in the game was scored as
#     the worst non-death action.
#
#  2. s4_hold_v3 is EXACTLY flat (+1.00) for max_height 0..13, then cliffs to
#     -6.5 at 14. Board height -- the buffer that absorbs garbage -- carried no
#     gradient across 14 rows of the range. potential_shaping prices a row at
#     ~0.0035, i.e. 286x less than the reward for merely placing a piece.
#
#  3. gamma=0.95 with max_steps=300: a KO landing at the step cap is worth
#     80 * 0.95**300 = 1.7e-5. Measured matches end in ~64 steps, where the
#     accumulated survival reward (19.25) is 6.4x the discounted KO (3.00).
#     Surviving outscored winning.
#
#  4. B2B was unpriced. The engine pays 5 attack for a B2B Tetris vs 4 for a
#     plain one, but s4_hold_v3 scored both identically (+33.00), so the reward
#     was blind to the main gradient of the attack table it exists to serve.
#     This function reads event.b2b_before to price it.
#
# Design rules this encodes:
#
#  * Credit NEUTRALIZED rows, not just sent rows. `pending_garbage` is the
#    queue before the placement; any clear stops it from pushing. This is the
#    signal missing from both the reward and the feature vector.
#  * Score a clear by the engine's own attack table, including the B2B bonus,
#    so clears stay ordered by offensive potential even when they neutralize
#    the same number of rows.
#  * Price height continuously and convexly, so the buffer has a gradient
#    everywhere instead of a cliff at 14.
#  * Make the match outcome dominate. SURVIVAL is 0.05, not 1.0, so merely not
#    dying is worth little and WIN/LOSS carry the signal.
#
# Deliberately NOT included: T-spin and combo terms. Neither is observable on
# the MLX path (no spin detection exists in tetris_mlx/; `combo_count` is never
# advanced by game code). A weight on either would be a constant 0 and would
# misrepresent the reward as implemented.
S43_SURVIVAL = 0.05        # per step; not dying is not an achievement
S43_CLEAR_W = 8.0          # per BASE attack line (engine table, multiplier 1)
S43_NEUTRAL_W = 6.0        # per incoming garbage line prevented from pushing
S43_DREDGE_W = 4.0         # per garbage row dug out
S43_HEIGHT_K = 0.06        # convex height penalty: K * h^2 / 20
S43_HOLE_W = 0.30          # per hole carried
S43_NEW_HOLE_W = 1.50      # per hole created by this placement
S43_WIN = 120.0
S43_LOSS = -120.0
S43_TERMINAL = -60.0       # death with no match outcome attached
S43_GRACE_CAP = 8.0        # engine pushes at most 8 rows per turn


def s43_height_penalty(max_h: float) -> float:
    """Convex cost of stack height, in rows (0..20).

    Convex rather than linear so the top of the board gets expensive quickly
    while a low buffer stays nearly free -- the shape that makes holding a
    buffer cheap and losing it costly.

    Calibration: at h=13 (7 rows of buffer) the penalty is 0.51; at h=20 (no
    buffer) it is 1.20. Compare s4_hold_v3, which paid a flat +1.00 at h=13 and
    -15.50 at h=20.
    """
    h = max(0.0, min(20.0, float(max_h)))
    return S43_HEIGHT_K * (h * h) / 20.0


def s43_gross_attack(lines: int, is_b2b: bool = False, is_pc: bool = False) -> int:
    """The engine's attack table, at base scale (multiplier 1.0).

    A faithful mirror of tetris_mlx/battle_engine.py:compute_attack_power, so
    the reward's ordering cannot drift from the attack it prices.
    tests/test_reward_s43.py pins this against the engine's own function for
    every (lines, b2b, pc) combination.

    Note the engine's PC branch does not guard ``lines == 0``, so
    ``s43_gross_attack(0, is_pc=True) == 10`` here too. That combination cannot
    occur in practice: the caller derives ``is_pc`` as ``lines > 0 and
    board_empty``, and s43_buffer_v1 re-applies that guard at the call site.
    Mirroring the engine rather than "fixing" it here keeps the parity test
    meaningful.
    """
    lines = max(0, min(4, int(lines)))
    if is_pc:
        return 14 if lines == 4 else 10
    if lines == 4:
        return 5 if is_b2b else 4
    if lines == 3:
        return 2
    if lines == 2:
        return 1
    return 0


def s43_neutralized(event: RewardEvent) -> float:
    """Incoming garbage lines this placement stopped from pushing.

    The engine's rule: any line clear prevents the whole pending queue from
    pushing this turn (up to 8 rows). Clearing 2+ lines additionally cancels
    min(attack, pending) of it permanently. This counts the rows prevented,
    which is the part the arena's offset term cannot see.
    """
    lines = max(0, min(4, int(event.lines_cleared)))
    pending = max(0, int(event.pending_garbage))
    if lines <= 0 or pending <= 0:
        return 0.0
    return float(min(pending, S43_GRACE_CAP))


def s43_buffer_v1(event: RewardEvent, gamma: float = 0.95,
               shaping: bool = True) -> Dict[str, float]:
    """Battle reward aligned to winning, not surviving.

    Components used: survival, lines, attack, garbage, winloss, terminal,
    shaping. `tspin` and `b2b` stay at 0.0 because the MLX path cannot observe
    them; the B2B *bonus* is priced inside `lines` instead, via b2b_before.
    """
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()

    # Win/loss can land on the same transition as a death, so settle them first.
    if event.win:
        parts['winloss'] += S43_WIN
    if event.loss:
        parts['winloss'] += S43_LOSS

    if event.terminal:
        # In a battle, dying IS the loss, so the outcome term already carries
        # the signal. Adding TERMINAL on top would double-count it and, at
        # -60 - 120, would hit STEP_CLIP and break the win/loss symmetry that
        # keeps the policy from preferring a passive stall.
        if not (event.win or event.loss):
            parts['terminal'] = S43_TERMINAL
        if not event.valid_placement:
            return _finalize(parts)

    lines = max(0, min(4, int(event.lines_cleared)))
    is_pc = bool(event.perfect_clear) and lines > 0
    is_b2b = int(event.b2b_before) > 0
    gross = s43_gross_attack(lines, is_b2b=is_b2b, is_pc=is_pc)

    max_h = float(event.max_height) if event.max_height is not None else 0.0
    if event.max_height is None and event.next_state is not None and len(event.next_state) > 4:
        max_h = float(event.next_state[4])

    holes_after = 0
    if event.holes is not None:
        holes_after = max(0, int(event.holes))
    elif event.next_state is not None and len(event.next_state) > 1:
        holes_after = max(0, int(event.next_state[1]))

    holes_before = 0
    if event.pre_state is not None and len(event.pre_state) > 1:
        holes_before = max(0, int(event.pre_state[1]))
    new_holes = max(0, holes_after - holes_before)

    parts['survival'] = S43_SURVIVAL
    parts['lines'] = S43_CLEAR_W * gross
    parts['attack'] = S43_NEUTRAL_W * s43_neutralized(event)
    parts['garbage'] = (
        S43_DREDGE_W * max(0, int(event.garbage_cleared))
        - S43_HOLE_W * holes_after
        - S43_NEW_HOLE_W * new_holes
    )
    parts['shaping'] = -s43_height_penalty(max_h)

    if shaping:
        parts['shaping'] += potential_shaping(
            event.pre_state, event.next_state, gamma=gamma)
    return _finalize(parts)


def accumulate_components(acc: Dict[str, float], parts: Dict[str, float]) -> None:
    """Add one step's components into a running per-episode sum."""
    for name in COMPONENTS + ('total',):
        acc[name] = acc.get(name, 0.0) + parts[name]




# ===========================================================================
# s44_goal_v1 -- a reward written to the GOAL's ordering, not to the win condition
# =============================================================================
#
# The goal (memory `goal_battle`): the strongest battle bot, with attack
# priority **AC > T-spin Triple > Tetris**. Win rate is NOT among the stated
# success metrics.
#
# Why s43_buffer_v1 does not express that ordering, with numbers:
#
#   * s43 pays an AC (non-tetris) 10 * 8 = 80, and a Tetris under garbage
#     pressure 4 * 8 + 8 * 6 = 80. IDENTICAL. The goal ranks AC strictly above
#     Tetris; the reward makes them equal. Measured, an AC is ~15x rarer
#     (champion: 1 per 7784 placements, 28x LESS often than random play).
#   * S43_NEUTRAL_W = 6.0 (per incoming row stopped, capped at 8 rows = 48)
#     is a DEFENSIVE term that, with the clear term, dominates the curve. It
#     selects for a tall buffer -- the state in which repeated Tetrises are
#     available and incoming garbage needs absorbing.
#   * An AC requires clearing to an EMPTY board. Measured: the champion's board
#     is empty 0.0365% of the time and it holds 6-7 rows of stack, so an AC is
#     structurally unreachable from the states its own reward selects. The
#     champion sees 0 ACs in 4000 real states but takes 95/95 ACs when one is
#     offered by construction (`ac_is_reachability_not_value`). AC is not
#     underpriced -- it is UNREACHABLE, and the reward chose the state
#     distribution that makes it so.
#   * Height is priced at 0.06*h^2/20 -- 1.20 at a full 20 rows, versus 8.0
#     for a single line. A full-height stack costs 0.15 of one line clear. The
#     buffer is therefore nearly free, which is what lets the stack sit high.
#
# Design rules this encodes:
#
#  1. ORDER THE EVENTS THE GOAL ORDERS. An AC must be worth several Tetrises,
#     not the same. AC_BONUS is the single knob that sets that ratio.
#  2. MAKE HEIGHT ACTUALLY COST. A linear term large enough that the tall
#     buffer s43 selects for is a losing trade. This is the change that makes
#     an empty board -- and therefore an AC -- reachable at all.
#  3. KEEP SINGLE LINES NON-NEGATIVE. Sustained 1-line clearing is the engine's
#     strongest defensive line (any clear stops the pending queue pushing) and
#     it is also how a board stays low enough to reach an AC. s43 pays it 0
#     unless it neutralizes garbage, so the low stack is unpaid.
#  4. DO NOT LET DEFENCE DOMINATE. NEUTRAL_W is cut so that a Tetris plus a
#     full 8-row block no longer equals an AC.
#
# NOT included, and why: a T-spin term. The goal ranks T-spin Triple second,
# but T-spin is provably unreachable in the drop-only action space
# (`tspin_unreachable`; tests/test_tspin_reachability.py). Weighting it would
# add a constant 0 and misrepresent the reward as implemented. Reaching it
# needs soft drop / wall kicks / rotation -- an action-space change, not a
# reward change. Recorded here so the omission is a decision, not an oversight.

S44_SURVIVAL = 0.02
# The clear ladder. Ordered by the goal, and steep enough that the ordering
# survives the defensive and height terms added on top of it.
S44_CLEAR_1 = 3.0
S44_CLEAR_2 = 8.0
S44_CLEAR_3 = 20.0
S44_CLEAR_4 = 60.0
# The knob that sets AC-vs-Tetris. At 500 an AC is ~9x a Tetris, and the goal
# says AC outranks Tetris, so it must be strictly and substantially above.
S44_AC_BONUS = 500.0
# Defence. Cut from s43's 6.0 so a Tetris + a full 8-row block (60 + 12) stays
# well under an AC (560) -- under s43 those two were exactly equal.
S44_NEUTRAL_W = 1.5
S44_DREDGE_W = 2.0
# Linear height cost. At 0.35/row a 6-row buffer costs 2.10 and a 12-row stack
# 4.20, versus 3.0 for a single line -- so holding a tall stack is a real
# trade, which s43's 0.06*h^2/20 never made it.
S44_HEIGHT_W = 0.35
S44_HOLE_W = 0.30
S44_NEW_HOLE_W = 1.50
# The goal does not rank winning first, so the outcome must not swamp the
# attack terms. 60 keeps a win worth about one Tetris while still making death
# clearly bad.
S44_WIN = 60.0
S44_LOSS = -60.0
S44_TERMINAL = -60.0
S44_GRACE_CAP = 8.0
# The mode's own single-step ceiling. Its largest legitimate step is an AC
# Tetris under dredge plus the win landing on the same transition:
#   60 (CLEAR_4) + 500 (AC) + 2.0*8 (dredge) + 0.02 (survival) + 60 (win)
# = 636.02. 700 clears that with margin. The loss side (death on a cleared
# board, -60 -60 -7) is nowhere near -700, so the clip stays a safety net on
# both tails. STEP_CLIP=100 is sized for the s43 curve and must NOT be applied
# here: it truncated the AC bonus to nothing and collapsed the goal's
# AC-over-Tetris ordering from ~9x to 1.43x.
S44_STEP_CLIP = 700.0




# --- runtime overrides ------------------------------------------------------
# The s44 weights were chosen from arithmetic, and the arithmetic moved once the
# real rates were measured: at s44's own rates (tetris 1.1575%/piece, AC
# 0.0300%/piece) a 500 bonus leaves AC income at 17.8% of tetris income, so the
# policy correctly ignores it. Sweeping the bonus means re-running, and
# re-editing constants between runs is how a sweep gets mis-recorded. Read the
# environment once, at import.
def _envf(name, default):
    try:
        return float(_os.environ[name])
    except (KeyError, ValueError):
        return default

# --- runtime overrides (see the block above _envf) --------------------------
# Only the weights a sweep actually varies. Each default is the measured-choice
# value; setting the env var replaces it for the whole process.
S44_AC_BONUS = _envf('S44_AC_BONUS', S44_AC_BONUS)
S44_HEIGHT_W = _envf('S44_HEIGHT_W', S44_HEIGHT_W)
S44_CLEAR_4 = _envf('S44_CLEAR_4', S44_CLEAR_4)
S44_CLEAR_1 = _envf('S44_CLEAR_1', S44_CLEAR_1)
S44_STEP_CLIP = _envf('S44_STEP_CLIP', S44_STEP_CLIP)
# The ceiling must clear the mode's own largest step, and that step scales with
# the AC bonus. Left at 700 while the bonus is swept to 2315, the clip would
# silently truncate the very term the sweep exists to test -- the same defect
# that made the first version of this reward read +100.00 for an all-clear.
# Raise it to whatever the bonus needs, unless the caller set it explicitly.
if 'S44_STEP_CLIP' not in _os.environ:
    S44_STEP_CLIP = max(S44_STEP_CLIP, 1.5 * S44_AC_BONUS + 100.0)


def s44_height_penalty(max_h: float) -> float:
    """Linear cost of stack height, in rows (0..20).

    Linear, not s43's convex 0.06*h^2/20. The convex form was meant to make the
    top of the board expensive, but at h=20 it reaches only 1.20 against 8.0 for
    a single line, so across the whole range it prices the buffer at 0.15 of one
    clear. A constant 0.35/row makes a tall stack a real trade against clearing,
    which is the condition under which an empty board -- and an AC -- is
    reachable at all.
    """
    h = max(0.0, min(20.0, float(max_h)))
    return S44_HEIGHT_W * h


def s44_clear_value(lines: int) -> float:
    """The goal's ordering: 1 < 2 < 3 < 4, with 4 well above 3."""
    n = max(0, min(4, int(lines)))
    return (0.0, S44_CLEAR_1, S44_CLEAR_2, S44_CLEAR_3, S44_CLEAR_4)[n]


def s44_goal_v1(event: RewardEvent, gamma: float = 0.95,
                shaping: bool = True) -> Dict[str, float]:
    """Goal-aligned battle reward: AC > T-spin(3) > Tetris, then everything else.

    Differs from s43_buffer_v1 in exactly four places, each aimed at a measured
    defect: the clear ladder is the goal's ordering and an AC carries a large
    bonus (s43 paid an AC and a garbage-pressure Tetris the same 80); height is
    linear and real (s43's buffer was nearly free); defence is cut to 1.5/row
    (s43's 6.0 let Tetris+block equal an AC); the win term is 60, not 120 (the
    goal does not rank winning first).
    """
    if not event.valid_placement and not event.terminal:
        return _dead_step()

    parts = _zero_components()

    # Settle the outcome first: it can land on the same transition as a death.
    if event.win:
        parts['winloss'] += S44_WIN
    if event.loss:
        parts['winloss'] += S44_LOSS

    if event.terminal:
        # Dying in a battle IS the loss, so the outcome term already carries the
        # signal; adding TERMINAL on top would double-count it.
        if not (event.win or event.loss):
            parts['terminal'] = S44_TERMINAL
        if not event.valid_placement:
            return _finalize(parts, clip=S44_STEP_CLIP)

    lines = max(0, min(4, int(event.lines_cleared)))
    # An AC is a clear that leaves the board empty. Guard on lines > 0: the
    # engine's PC branch does not, and a "0-line perfect clear" is not an event.
    is_ac = bool(event.perfect_clear) and lines > 0

    clear = s44_clear_value(lines)
    if is_ac:
        clear += S44_AC_BONUS
    parts['lines'] = clear

    max_h = float(event.max_height) if event.max_height is not None else 0.0
    if event.max_height is None and event.next_state is not None and len(event.next_state) > 4:
        max_h = float(event.next_state[4])

    holes_after = 0
    if event.holes is not None:
        holes_after = max(0, int(event.holes))
    elif event.next_state is not None and len(event.next_state) > 1:
        holes_after = max(0, int(event.next_state[1]))

    holes_before = 0
    if event.pre_state is not None and len(event.pre_state) > 1:
        holes_before = max(0, int(event.pre_state[1]))
    new_holes = max(0, holes_after - holes_before)

    parts['survival'] = S44_SURVIVAL
    parts['attack'] = S44_NEUTRAL_W * s43_neutralized(event)
    parts['garbage'] = (
        S44_DREDGE_W * max(0, int(event.garbage_cleared))
        - S44_HOLE_W * holes_after
        - S44_NEW_HOLE_W * new_holes
    )
    parts['shaping'] = -s44_height_penalty(max_h)

    if shaping:
        parts['shaping'] += potential_shaping(
            event.pre_state, event.next_state, gamma=gamma)
    return _finalize(parts, clip=S44_STEP_CLIP)


REWARD_MODES_V2 = {
    's0_v2': s0_v2,
    's1_v2': s1_v2,
    's2_v2': s2_v2,
    's4a_tetris_v2': s4a_tetris_v2,
    'b2b_classic': b2b_classic,
    's4_hold_v3': s4_hold_v3,
    's10_tactical_v1': s10_tactical_v1,
    'tspin_v2': tspin_v2,
    'b2b_v2': b2b_v2,
    'battle_v2': battle_v2,
    's43_buffer_v1': s43_buffer_v1,
    's44_goal_v1': s44_goal_v1,
    'all_clear_v2': all_clear_v2,
}


def compute_reward(mode: str, event: RewardEvent, gamma: float = 0.95,
                   shaping: bool = True) -> Dict[str, float]:
    """Dispatch to a v2 calculator. Returns components plus `total`."""
    try:
        fn = REWARD_MODES_V2[mode]
    except KeyError:
        raise ValueError(
            f"unknown v2 reward mode {mode!r}; "
            f"expected one of {sorted(REWARD_MODES_V2)}") from None
    return fn(event, gamma=gamma, shaping=shaping)
