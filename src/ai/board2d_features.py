"""Board-2D feature helpers for S14 (``board2d_cross78d``).

Two groups of pure helpers live here:

1. Afterstate boards (post-lock, post-line-clear binary 20x10 boards) for
   every candidate action.  Bitpacking is **row-major, big-endian within each
   byte**, i.e. exactly ``np.packbits(bits.reshape(..., 200), axis=-1,
   bitorder="big")`` -> 25 bytes per board; the inverse is
   ``np.unpackbits(..., axis=-1).reshape(..., 20, 10)``.  Bit ``k`` of the
   flattened board is board cell ``(k // 10, k % 10)``; the first cell is the
   most significant bit of byte 0.
   ``afterstate_boards_np`` is a vectorised NumPy replica of the engine
   lock+clear kernels (``tools/probe_2ply_lookahead.lock_and_clear_boards`` /
   ``MLXBatchEngine`` afterstate): occupied cells are incremented, full rows
   are removed and surviving rows are compacted toward the bottom.

2. The four spatial input channels derived from an afterstate board, in two
   numerically identical implementations:
   ``board2d_channels_np`` (reference) and ``board2d_channels_mlx`` (MLX,
   no cumsum).  Channel layout (NHWC, float32):

       ch0 occ       occupied cell (0/1)
       ch1 holes     empty cell with at least one occupied cell above it in
                     the same column, computed as a fixed strictly-lower-
                     triangular matrix product over the row dimension
       ch2 row_fill  occupied cells in the row / 10.0, broadcast over columns
       ch3 well      empty cell whose left and right neighbours are both
                     occupied-or-wall (walls at column 0 and column 9)

Action layout used by the 80-candidate helpers: rows 0:40 are the current
piece's 40 action slots (``MLXBatchEngine`` / ``_engine_action_tables_np``
order), rows 40:80 are the hold/swap piece's 40 action slots.  Candidate row
``a`` in a track places the track's piece with rotation/x from
``moves_np[piece, a]`` at ``landing[a]`` and the four cell offsets
``off_np[piece, a]``.

All functions are deterministic and host-side (NumPy) unless the name ends
in ``_mlx``.  No module-level MLX import is performed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

STATE_DIM = 78
ACTION_DIM = 80
SLOTS = 40
TRACKS = 2
BOARDS_ROWS = 20
BOARDS_COLS = 10
BOARD_BITS = BOARDS_ROWS * BOARDS_COLS  # 200
PACKED_BYTES = 25

# Strictly-lower-triangular ones: row i sums occupied cells strictly above i.
_HOLES_MATRIX_NP = np.tril(
    np.ones((BOARDS_ROWS, BOARDS_ROWS), dtype=np.float32), k=-1
)

__all__ = [
    "STATE_DIM",
    "ACTION_DIM",
    "SLOTS",
    "TRACKS",
    "BOARDS_ROWS",
    "BOARDS_COLS",
    "BOARD_BITS",
    "PACKED_BYTES",
    "pack_afterstates",
    "unpack_afterstates",
    "pack_afterstate_bits",
    "unpack_afterstate_bits",
    "afterstate_boards_np",
    "compute_afterstates",
    "afterstates_40_packed",
    "afterstates_80_packed",
    "afterstates_80_packed_batch",
    "afterstates_t2_packed",
    "compute_packed_afterstates_80",
    "board2d_channels_np",
    "board2d_channels_mlx",
]


# ---------------------------------------------------------------------------
# Bitpacking
# ---------------------------------------------------------------------------


def _check_board_shape(arr: np.ndarray, name: str) -> None:
    if arr.shape[-2:] != (BOARDS_ROWS, BOARDS_COLS):
        raise ValueError(
            f"{name} must have trailing shape ({BOARDS_ROWS},{BOARDS_COLS}), "
            f"got {arr.shape}"
        )


def pack_afterstates(bits: Any) -> np.ndarray:
    """Pack binary boards ``(...,20,10)`` -> ``(...,25)`` uint8.

    Uses ``np.packbits(..., axis=-1, bitorder="big")`` on the row-major
    flattened board, so bit 7 of byte 0 is cell (0,0), bit 6 is (0,1), ...,
    bit 0 of byte 0 is (0,7); the packed last-axis length is exactly 200 bits
    = 25 bytes with no padding.  Non-zero cells count as occupied.
    """
    arr = np.asarray(bits)
    _check_board_shape(arr, "bits")
    flat = (arr > 0).astype(np.uint8).reshape(*arr.shape[:-2], BOARD_BITS)
    return np.packbits(flat, axis=-1, bitorder="big").astype(np.uint8)


def unpack_afterstates(packed: Any) -> np.ndarray:
    """Unpack ``(...,25)`` uint8 -> bool boards ``(...,20,10)``."""
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.shape[-1] != PACKED_BYTES:
        raise ValueError(
            f"packed boards must have last dimension {PACKED_BYTES}, got "
            f"{arr.shape}"
        )
    flat = np.unpackbits(arr, axis=-1, bitorder="big")[..., :BOARD_BITS]
    return flat.reshape(*arr.shape[:-1], BOARDS_ROWS, BOARDS_COLS).astype(bool)


# Backwards/forwards compatible aliases used by the S14 data collector.
pack_afterstate_bits = pack_afterstates
unpack_afterstate_bits = unpack_afterstates


# ---------------------------------------------------------------------------
# Action tables
# ---------------------------------------------------------------------------


def _resolve_tables(moves_np: Any, off_np: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return validated (7,40,2)/(7,40,4,2) int32 tables.

    ``None`` lazily falls back to the frozen NumPy engine tables via
    ``tools.s13_beam3._engine_action_tables_np`` (no MLX import).
    """
    if moves_np is None or off_np is None:
        from tools.s13_beam3 import _engine_action_tables_np

        default_moves, default_off = _engine_action_tables_np()
        if moves_np is None:
            moves_np = default_moves
        if off_np is None:
            off_np = default_off
    moves = np.asarray(moves_np, dtype=np.int32)
    off = np.asarray(off_np, dtype=np.int32)
    if moves.shape != (7, SLOTS, 2):
        raise ValueError(f"moves_np must have shape (7,{SLOTS},2), got {moves.shape}")
    if off.shape != (7, SLOTS, 4, 2):
        raise ValueError(
            f"off_np must have shape (7,{SLOTS},4,2), got {off.shape}"
        )
    return moves, off


# ---------------------------------------------------------------------------
# Exact NumPy afterstate lock + clear
# ---------------------------------------------------------------------------


def afterstate_boards_np(
    boards_before: Any,
    pieces: Any,
    actions: Any,
    landings: Any,
    moves_np: Any = None,
    off_np: Any = None,
    valid: Any = None,
) -> np.ndarray:
    """Binary afterstate boards for arbitrary candidate placements.

    Parameters
    ----------
    boards_before : array ``(...,20,10)``
        Pre-lock boards; non-zero cells count as occupied (garbage included).
    pieces, actions, landings : arrays with shape matching the leading dims
        Piece id 0..6, action slot 0..39 and landing row.  Entries with
        ``valid == False`` are ignored (their board row is all zero), so
        sentinel pieces/actions/landings on invalid rows are allowed.
    moves_np, off_np : optional engine action tables
        ``(7,40,2)`` ``(rot,x)`` and ``(7,40,4,2)`` cell offsets.  ``None``
        uses the default NumPy engine tables.
    valid : optional bool array matching the leading dims
        Defaults to all entries valid.

    Returns
    -------
    uint8 array of shape ``(...,20,10)`` with 0/1 cells: cells are set,
    full rows removed and surviving rows compacted toward the bottom.
    Invalid entries are all-zero.  This duplicates
    ``probe.lock_and_clear_boards(...) > 0`` exactly for valid placements and
    the engine's afterstate semantics (no garbage push, no side effects).
    """
    b0 = np.asarray(boards_before)
    _check_board_shape(b0, "boards_before")
    lead = b0.shape[:-2]
    q = int(np.prod(lead)) if lead else 1
    pieces_arr = np.asarray(pieces).reshape(-1)
    actions_arr = np.asarray(actions).reshape(-1)
    landings_arr = np.asarray(landings).reshape(-1)
    for name, arr in (
        ("pieces", pieces_arr),
        ("actions", actions_arr),
        ("landings", landings_arr),
    ):
        if arr.shape[0] != q:
            raise ValueError(
                f"{name} has {arr.shape[0]} entries but boards_before has "
                f"{q} leading entries (shape {lead})"
            )
    if valid is None:
        valid_arr = np.ones((q,), dtype=bool)
    else:
        valid_arr = np.asarray(valid).reshape(-1).astype(bool)
        if valid_arr.shape[0] != q:
            raise ValueError(
                f"valid has {valid_arr.shape[0]} entries but boards_before has "
                f"{q} leading entries"
            )
    moves, off = _resolve_tables(moves_np, off_np)
    out = np.zeros((q, BOARDS_ROWS, BOARDS_COLS), dtype=np.uint8)
    sel = np.flatnonzero(valid_arr)
    if sel.size:
        b = (b0.reshape(q, BOARDS_ROWS, BOARDS_COLS)[sel] > 0).astype(np.uint8)
        pcs = pieces_arr[sel].astype(np.int64)
        acts = actions_arr[sel].astype(np.int64)
        lands = landings_arr[sel].astype(np.int64)
        if pcs.min() < 0 or pcs.max() >= 7:
            raise ValueError(f"valid pieces must be in 0..6, got {pcs.min()}..{pcs.max()}")
        if acts.min() < 0 or acts.max() >= SLOTS:
            raise ValueError(
                f"valid actions must be in 0..{SLOTS - 1}, got "
                f"{acts.min()}..{acts.max()}"
            )
        cell_off = off[pcs, acts]  # (q,4,2)
        xs = moves[pcs, acts, 1]
        rows = lands[:, None] + cell_off[:, :, 0]
        cols = xs[:, None] + cell_off[:, :, 1]
        if rows.min() < 0 or rows.max() >= BOARDS_ROWS:
            raise ValueError(
                f"valid placement row out of bounds 0..{BOARDS_ROWS - 1}: "
                f"{rows.min()}..{rows.max()}"
            )
        if cols.min() < 0 or cols.max() >= BOARDS_COLS:
            raise ValueError(
                f"valid placement column out of bounds 0..{BOARDS_COLS - 1}: "
                f"{cols.min()}..{cols.max()}"
            )
        qidx = np.arange(sel.size, dtype=np.int64)[:, None]
        b[qidx, rows, cols] = 1
        # Clear full rows and compact surviving rows toward the bottom.
        full = np.all(b > 0, axis=2)  # (q,20)
        keep = ~full
        n_keep = keep.sum(axis=1)  # (q,)
        rank = np.cumsum(keep.astype(np.int64), axis=1) - 1
        dest = BOARDS_ROWS - n_keep[:, None] + rank
        qi, ri = np.nonzero(keep)
        compact = np.zeros_like(b)
        cols_all = np.arange(BOARDS_COLS, dtype=np.int64)[None, :]
        compact[qi[:, None], dest[qi, ri][:, None], cols_all] = b[
            qi[:, None], ri[:, None], cols_all
        ]
        out[sel] = compact
    return out.reshape(*lead, BOARDS_ROWS, BOARDS_COLS)


# Reference-path alias requested by the official inference integration.
compute_afterstates = afterstate_boards_np


# ---------------------------------------------------------------------------
# 40/80-candidate packed helpers
# ---------------------------------------------------------------------------


def _as_bool_rows(mask: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    return arr


def _afterstates_40_packed(
    boards: np.ndarray,
    pieces: np.ndarray,
    landings: np.ndarray,
    valid: np.ndarray,
    moves: np.ndarray,
    off: np.ndarray,
) -> np.ndarray:
    b = boards.reshape(-1, BOARDS_ROWS, BOARDS_COLS)
    batch = b.shape[0]
    pieces = np.asarray(pieces, dtype=np.int64).reshape(-1)
    landings = np.asarray(landings, dtype=np.int64)
    valid_b = np.asarray(valid, dtype=bool)
    if pieces.shape != (batch,):
        raise ValueError(f"pieces must have shape ({batch},), got {pieces.shape}")
    if landings.shape != (batch, SLOTS):
        raise ValueError(
            f"landings must have shape ({batch},{SLOTS}), got {landings.shape}"
        )
    if valid_b.shape != (batch, SLOTS):
        raise ValueError(
            f"valid must have shape ({batch},{SLOTS}), got {valid_b.shape}"
        )
    q = batch * SLOTS
    boards_rep = np.repeat(b, SLOTS, axis=0)
    pieces_rep = np.repeat(pieces, SLOTS)
    actions_rep = np.tile(np.arange(SLOTS, dtype=np.int64), batch)
    boards_out = afterstate_boards_np(
        boards_rep,
        pieces_rep,
        actions_rep,
        landings.reshape(-1),
        moves,
        off,
        valid_b.reshape(-1),
    )
    return pack_afterstates(
        boards_out.reshape(batch, SLOTS, BOARDS_ROWS, BOARDS_COLS)
    )


def _check_batch_boards(boards: Any) -> np.ndarray:
    arr = np.asarray(boards)
    if arr.ndim != 3 or arr.shape[1:] != (BOARDS_ROWS, BOARDS_COLS):
        raise ValueError(
            f"boards must have shape (B,{BOARDS_ROWS},{BOARDS_COLS}), got "
            f"{arr.shape}"
        )
    return arr


def _piece_vec(values: Any, batch: int, name: str) -> np.ndarray:
    arr = np.asarray(values).reshape(-1)
    if arr.shape != (batch,):
        raise ValueError(f"{name} must have shape ({batch},), got {arr.shape}")
    return arr.astype(np.int64)


def afterstates_80_packed(
    boards_before: Any,
    p_curr: Any,
    p_swap: Any,
    land_80: Any,
    valid_80: Any,
    moves_np: Any = None,
    off_np: Any = None,
) -> np.ndarray:
    """Pack afterstates for 80 candidate rows per environment.

    ``land_80``/``valid_80`` are ``(B,80)``: rows 0:40 place ``p_curr`` with
    action ``row % 40``; rows 40:80 place ``p_swap`` with action
    ``row % 40``.  Invalid rows produce zero boards.  Returns uint8
    ``(B,80,25)``.
    """
    boards = _check_batch_boards(boards_before)
    batch = boards.shape[0]
    p_c = _piece_vec(p_curr, batch, "p_curr")
    p_s = _piece_vec(p_swap, batch, "p_swap")
    land = np.asarray(land_80, dtype=np.int64)
    if land.shape != (batch, ACTION_DIM):
        raise ValueError(
            f"land_80 must have shape ({batch},{ACTION_DIM}), got {land.shape}"
        )
    valid = _as_bool_rows(valid_80, (batch, ACTION_DIM), "valid_80")
    moves, off = _resolve_tables(moves_np, off_np)

    cur = _afterstates_40_packed(
        boards, p_c, land[:, :SLOTS], valid[:, :SLOTS], moves, off
    )
    swp = _afterstates_40_packed(
        boards, p_s, land[:, SLOTS:], valid[:, SLOTS:], moves, off
    )
    return np.concatenate([cur, swp], axis=1)


def _split_track_inputs(
    boards_before: Any,
    p_curr: Any,
    p_swap: Any,
    land_curr: Any,
    land_swap: Any,
    v_curr: Any,
    v_swap: Any,
    can_hold: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    boards = _check_batch_boards(boards_before)
    batch = boards.shape[0]
    p_c = _piece_vec(p_curr, batch, "p_curr")
    p_s = _piece_vec(p_swap, batch, "p_swap")
    lc = np.asarray(land_curr, dtype=np.int64)
    ls = np.asarray(land_swap, dtype=np.int64)
    for name, arr in (("land_curr", lc), ("land_swap", ls)):
        if arr.shape != (batch, SLOTS):
            raise ValueError(
                f"{name} must have shape ({batch},{SLOTS}), got {arr.shape}"
            )
    vc = _as_bool_rows(v_curr, (batch, SLOTS), "v_curr")
    vs = _as_bool_rows(v_swap, (batch, SLOTS), "v_swap")
    if can_hold is None:
        hold_ok = np.ones((batch,), dtype=bool)
    else:
        hold_ok = np.asarray(can_hold, dtype=bool).reshape(-1)
        if hold_ok.shape != (batch,):
            raise ValueError(
                f"can_hold must have shape ({batch},), got {hold_ok.shape}"
            )
    return boards, p_c, p_s, lc, ls, vc, vs & hold_ok[:, None]


def afterstates_80_packed_batch(
    boards_before: Any,
    p_curr: Any,
    p_swap: Any,
    land_curr: Any,
    land_swap: Any,
    v_curr: Any,
    v_swap: Any,
    can_hold: Any = None,
    moves_np: Any = None,
    off_np: Any = None,
) -> np.ndarray:
    """Fast-trainer helper: per-track (B,40) inputs -> packed (B,80,25).

    Rows 0:40 are the current-piece candidates (``v_curr``); rows 40:80 are
    the swap-piece candidates (``v_swap & can_hold``).  ``can_hold=None``
    treats all environments as able to hold (internal fast evaluation does
    not gate hold rows).  Returns uint8 ``(B,80,25)``.
    """
    boards, p_c, p_s, lc, ls, vc, vs = _split_track_inputs(
        boards_before, p_curr, p_swap, land_curr, land_swap, v_curr, v_swap, can_hold
    )
    land_80 = np.concatenate([lc, ls], axis=1)
    valid_80 = np.concatenate([vc, vs], axis=1)
    return afterstates_80_packed(
        boards, p_c, p_s, land_80, valid_80, moves_np, off_np
    )


def afterstates_t2_packed(
    boards_before: Any,
    p_curr: Any,
    p_swap: Any,
    land_curr: Any,
    land_swap: Any,
    v_curr: Any,
    v_swap: Any,
    can_hold: Any = None,
    moves_np: Any = None,
    off_np: Any = None,
) -> np.ndarray:
    """T=2 layout helper: ``(2,B,40,25)`` packed afterstates.

    Track 0 holds the afterstates of placing ``p_curr`` on ``boards_before``
    (rows = 40 current actions, valid = ``v_curr``); track 1 holds the
    afterstates of placing ``p_swap`` (valid = ``v_swap & can_hold``).  This
    matches the fast trainer's ``states`` layout ``(2,B,40,78)`` and the
    model's canonical ``(B,80)`` candidate view (track 0 first, then track 1).
    """
    boards, p_c, p_s, lc, ls, vc, vs = _split_track_inputs(
        boards_before, p_curr, p_swap, land_curr, land_swap, v_curr, v_swap, can_hold
    )
    moves, off = _resolve_tables(moves_np, off_np)
    cur = _afterstates_40_packed(boards, p_c, lc, vc, moves, off)
    swp = _afterstates_40_packed(boards, p_s, ls, vs, moves, off)
    return np.stack([cur, swp], axis=0)


def compute_packed_afterstates_80(*args: Any, **kwargs: Any) -> np.ndarray:
    """Compatibility entry point for the 80-candidate afterstate helpers.

    Two call shapes are accepted (the two consumers of this module asked for
    different packing of the same data; both remain supported):

    * Official inference / canonical 80 layout -- returns ``(B,80,25)``::

          compute_packed_afterstates_80(
              boards, p_curr, p_swap, land_80, valid_80,
              moves_np, off_np)

      Here ``land_80``/``valid_80`` are ``(B,80)``: rows 0:40 current piece,
      rows 40:80 swap piece (equivalent to :func:`afterstates_80_packed`).

    * Fast-trainer / probe T=2 layout -- returns ``(2,B,40,25)`` when
      ``t_first=True`` (or ``(B,80,25)`` when False)::

          compute_packed_afterstates_80(
              boards, p_curr, p_swap,
              land_curr, land_swap, v_curr, v_swap,
              moves_np, off_np, t_first=True)

      Here the four track arrays are ``(B,40)`` and the result's track 0 is
      the current piece's 40 afterstates, track 1 the swap piece's
      (hold rows gated by ``can_hold`` when given).

    Keyword forms ``land_80=``/``valid_80=`` and
    ``land_curr=``/``land_swap=``/``v_curr=``/``v_swap=`` are also accepted.
    """
    if not args:
        raise TypeError("compute_packed_afterstates_80 requires boards, p_curr, p_swap")
    boards = args[0]
    rest = list(args[1:])
    p_curr = kwargs.pop("p_curr", rest.pop(0) if rest else None)
    p_swap = kwargs.pop("p_swap", rest.pop(0) if rest else None)
    if p_curr is None or p_swap is None:
        raise TypeError(
            "boards_before, p_curr and p_swap are required positional arguments"
        )
    moves_np = kwargs.pop("moves_np", None)
    off_np = kwargs.pop("off_np", None)
    can_hold = kwargs.pop("can_hold", None)
    t_first = bool(kwargs.pop("t_first", False))
    split_given = any(
        key in kwargs for key in ("land_curr", "land_swap", "v_curr", "v_swap")
    )
    # Six positional arrays after p_swap can only be the track layout (four
    # track arrays + moves_np + off_np); can_hold also implies track layout.
    track_layout = split_given or t_first or len(rest) == 6 or can_hold is not None
    if track_layout:
        track_names = ("land_curr", "land_swap", "v_curr", "v_swap")
        if rest:
            if len(rest) not in (4, 6):
                raise TypeError(
                    "track layout expects land_curr, land_swap, v_curr, v_swap "
                    f"optionally followed by moves_np/off_np; got {len(rest)} "
                    "positional arrays after p_swap"
                )
            for name, value in zip(track_names, rest[:4]):
                if name in kwargs:
                    raise TypeError(f"{name} given twice")
                kwargs[name] = value
            if len(rest) == 6:
                if moves_np is not None or off_np is not None:
                    raise TypeError("moves_np/off_np given twice")
                moves_np, off_np = rest[4], rest[5]
        missing = [name for name in track_names if name not in kwargs]
        if missing:
            raise TypeError(f"track layout missing {missing}")
        extra = set(kwargs) - set(track_names)
        if extra:
            raise TypeError(f"unexpected keyword arguments: {sorted(extra)}")
        land_curr = kwargs["land_curr"]
        land_swap = kwargs["land_swap"]
        v_curr = kwargs["v_curr"]
        v_swap = kwargs["v_swap"]
        if t_first:
            return afterstates_t2_packed(
                boards, p_curr, p_swap, land_curr, land_swap, v_curr, v_swap,
                can_hold=can_hold, moves_np=moves_np, off_np=off_np,
            )
        return afterstates_80_packed_batch(
            boards, p_curr, p_swap, land_curr, land_swap, v_curr, v_swap,
            can_hold=can_hold, moves_np=moves_np, off_np=off_np,
        )
    # Canonical 80 layout.
    if rest:
        if len(rest) not in (2, 4):
            raise TypeError(
                "canonical layout expects land_80, valid_80 optionally followed "
                f"by moves_np/off_np; got {len(rest)} positional arrays after "
                "p_swap"
            )
        for name, value in zip(("land_80", "valid_80"), rest[:2]):
            if name in kwargs:
                raise TypeError(f"{name} given twice")
            kwargs[name] = value
        if len(rest) == 4:
            if moves_np is not None or off_np is not None:
                raise TypeError("moves_np/off_np given twice")
            moves_np, off_np = rest[2], rest[3]
    if "land_80" not in kwargs or "valid_80" not in kwargs:
        raise TypeError(
            "canonical layout requires land_80 and valid_80, or pass the four "
            "track arrays with t_first=True for the T=2 layout"
        )
    extra = set(kwargs) - {"land_80", "valid_80"}
    if extra:
        raise TypeError(f"unexpected keyword arguments: {sorted(extra)}")
    return afterstates_80_packed(
        boards, p_curr, p_swap, kwargs["land_80"], kwargs["valid_80"],
        moves_np, off_np,
    )


# ---------------------------------------------------------------------------
# Four-channel board representation
# ---------------------------------------------------------------------------


def _unpack_np(packed_or_bool: Any) -> np.ndarray:
    """Return an ``(...,20,10)`` float32 0/1 occupancy array."""
    arr = np.asarray(packed_or_bool)
    if arr.shape[-2:] == (BOARDS_ROWS, BOARDS_COLS):
        return (arr != 0).astype(np.float32)
    if arr.shape[-1] == PACKED_BYTES:
        return unpack_afterstates(arr).astype(np.float32)
    raise ValueError(
        "expected packed boards (...,25) or boards (...,20,10), got shape "
        f"{arr.shape}"
    )


def board2d_channels_np(boards_packed_or_bool: Any) -> np.ndarray:
    """NumPy reference: 4 NHWC channels float32 ``(...,20,10,4)``.

    Accepts packed uint8 boards ``(...,25)`` or direct 0/1/bool boards
    ``(...,20,10)``.  Channels: occ, holes, row_fill, well (see module doc).
    Holes are computed with ``np.cumsum`` here; the MLX twin uses a fixed
    triangular matrix product instead and matches this reference exactly.
    """
    occ = _unpack_np(boards_packed_or_bool)
    above = np.cumsum(occ, axis=-2) > 0  # inclusive; exclude the cell itself
    holes = ((above & (occ < 0.5))).astype(np.float32)
    row_fill = (np.sum(occ, axis=-1, keepdims=True, dtype=np.float32) / np.float32(10.0))
    row_fill = np.broadcast_to(row_fill, occ.shape).astype(np.float32)
    ones = np.ones(occ.shape[:-1] + (1,), dtype=np.float32)
    padded = np.concatenate([ones, occ, ones], axis=-1)
    left = padded[..., :-2]
    right = padded[..., 2:]
    well = ((np.float32(1.0) - occ) * left * right).astype(np.float32)
    return np.stack([occ, holes, row_fill, well], axis=-1).astype(
        np.float32, copy=False
    )


def board2d_channels_mlx(mx: Any, boards_packed_or_bool: Any) -> Any:
    """MLX implementation of :func:`board2d_channels_np` (no cumsum).

    Accepts packed uint8 boards ``(...,25)`` (unpacked with shifts/masks in
    big-endian bit order) or direct board arrays ``(...,20,10)``; numpy,
    Python lists or MLX arrays are accepted.  Returns float32 NHWC
    ``(...,20,10,4)``.  Holes use ``matmul(L, occ)`` with a fixed strictly-
    lower-triangular 20x20 matrix; row_fill uses float32 count/10; wells pad
    the column axis with wall ones.  All operations are deterministic and
    elementwise/matmul only.
    """
    is_mlx = isinstance(boards_packed_or_bool, mx.array)
    if is_mlx:
        x = boards_packed_or_bool
    else:
        x = mx.array(np.asarray(boards_packed_or_bool))
    shape = tuple(int(v) for v in x.shape)
    if len(shape) >= 2 and shape[-2:] == (BOARDS_ROWS, BOARDS_COLS):
        occ = (x != 0).astype(mx.float32)
        lead = shape[:-2]
    elif len(shape) >= 1 and shape[-1] == PACKED_BYTES:
        b = x.astype(mx.uint8)
        lead = shape[:-1]
        bits = [
            ((b >> s) & 1).astype(mx.float32) for s in range(7, -1, -1)
        ]
        flat = mx.stack(bits, axis=-1).reshape(*lead, PACKED_BYTES * 8)
        occ = flat.reshape(*lead, BOARDS_ROWS, BOARDS_COLS)
    else:
        raise ValueError(
            "expected packed boards (...,25) or boards (...,20,10), got "
            f"shape {shape}"
        )

    # ch1 holes: any occupied cell strictly above in the same column.
    # MLX matmul does not broadcast a 2-D left operand against batched
    # right operands, so flatten the leading dims and explicitly broadcast the
    # fixed strictly-lower-triangular 20x20 matrix over the row dimension.
    lower = mx.array(_HOLES_MATRIX_NP)
    flat_occ = occ.reshape(-1, BOARDS_ROWS, BOARDS_COLS)
    m_rows = flat_occ.shape[0]
    lower_b = mx.broadcast_to(
        lower.reshape(1, BOARDS_ROWS, BOARDS_ROWS), (m_rows, BOARDS_ROWS, BOARDS_ROWS)
    )
    above = mx.matmul(lower_b, flat_occ).reshape(*lead, BOARDS_ROWS, BOARDS_COLS)
    holes = ((above > 0) & (occ < 0.5)).astype(mx.float32)

    # ch2 row_fill: count per row / 10, broadcast across columns.
    row_count = mx.sum(occ, axis=-1, keepdims=True)
    row_fill = mx.broadcast_to(row_count / 10.0, occ.shape).astype(mx.float32)

    # ch3 well: empty cell with left and right neighbours occupied or wall.
    ones = mx.ones((*lead, BOARDS_ROWS, 1), dtype=mx.float32)
    padded = mx.concatenate([ones, occ, ones], axis=-1)
    left = padded[..., :-2]
    right = padded[..., 2:]
    well = ((1.0 - occ) * left * right).astype(mx.float32)

    return mx.stack([occ, holes, row_fill, well], axis=-1).astype(mx.float32)
