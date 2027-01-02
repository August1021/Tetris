"""S14 evaluator: Board2D 1-ply actor vs S12_3ply locked teacher.

Runs the S13 custom tournament loop through ``tools/probe_2ply_lookahead.py``:

* the teacher side is ``S12_3ply`` (locked K1=6, K2=3, gamma=1.0, no second-ply
  hold; ``--p*-cross`` with the S12 cross78d checkpoint);
* the Board2D side is a 1-ply Board2DCrossActionValueNet actor
  (``--p*-board2d``); afterstate boards are built for every candidate action
  from the same boards/pieces/landings the engine uses for the 78D features.

The probe loop preserves the official tournament semantics (per-seed shared
7-bag stream, fresh BattleArena/RNG per match, seat swap, holds, records,
Wilson CIs), and emits the standard ``tetris.tournament_fast.v1`` JSON with
per-game records plus both shares / decisive n / draws / Wilson CI.

This wrapper does not change official ``tools/tournament_battle_fast.py``
semantics; it is an independent evaluator for Board2D checkpoints, which the
official S12-only fast tournament path cannot score.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_TEACHER = "checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz"
DEFAULT_LABEL_TEACHER = "S12_3ply"
DEFAULT_LABEL_BOARD2D = "S14_board2d_1ply"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=(
            "Evaluate a Board2D 1-ply actor against the locked S12_3ply "
            "teacher on the S13 tournament loop (1200 games default)."
        )
    )
    ap.add_argument("--board2d", required=True, help="Board2DCrossActionValueNet checkpoint")
    ap.add_argument("--teacher", default=DEFAULT_TEACHER, help="S12 cross78d teacher checkpoint")
    ap.add_argument(
        "--board2d-side",
        choices=("p1", "p2"),
        default="p2",
        help="which seat/player is the Board2D actor (default p2 -> candidate in probe summary)",
    )
    ap.add_argument("--matches", type=int, default=600, help="seeds (x2 seat-swapped games)")
    ap.add_argument("--seed", type=int, default=20265001)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--label1", default=None)
    ap.add_argument("--label2", default=None)
    ap.add_argument(
        "--k1", type=int, default=6, help="locked S12_3ply K1 (default 6)"
    )
    ap.add_argument(
        "--k2", type=int, default=3, help="locked S12_3ply K2 (default 3)"
    )
    ap.add_argument(
        "--json",
        default=None,
        dest="json_path",
        help="optional new path for the standard tournament_fast.v1 JSON payload",
    )
    return ap.parse_args(argv)


def build_probe_argv(args) -> list[str]:
    """Build the probe CLI argv for the requested Board2D side."""
    # Resolve labels per side with clear defaults.
    if args.board2d_side == "p2":
        label_teacher = args.label1 or DEFAULT_LABEL_TEACHER
        label_b2d = args.label2 or DEFAULT_LABEL_BOARD2D
        p1, p2 = args.teacher, args.board2d
        p1_ply, p2_ply = 3, 1
        p1_cross, p2_cross = args.teacher, None
        p1_b2d, p2_b2d = None, args.board2d
        l1, l2 = label_teacher, label_b2d
    else:
        label_b2d = args.label1 or DEFAULT_LABEL_BOARD2D
        label_teacher = args.label2 or DEFAULT_LABEL_TEACHER
        p1, p2 = args.board2d, args.teacher
        p1_ply, p2_ply = 1, 3
        p1_cross, p2_cross = None, args.teacher
        p1_b2d, p2_b2d = args.board2d, None
        l1, l2 = label_b2d, label_teacher

    argv = [
        "--p1", str(p1),
        "--p2", str(p2),
        "--p1-ply", str(p1_ply),
        "--p2-ply", str(p2_ply),
        "--p1-topk", str(int(args.k1)),
        "--p2-topk", str(int(args.k1)),
        "--k2", str(int(args.k2)),
        "--matches", str(int(args.matches)),
        "--seed", str(int(args.seed)),
        "--max-steps", str(int(args.max_steps)),
        "--batch-size", str(int(args.batch_size)),
        "--label1", str(l1),
        "--label2", str(l2),
    ]
    if p1_cross:
        argv += ["--p1-cross", str(p1_cross)]
    if p2_cross:
        argv += ["--p2-cross", str(p2_cross)]
    if p1_b2d:
        argv += ["--p1-board2d", str(p1_b2d)]
    if p2_b2d:
        argv += ["--p2-board2d", str(p2_b2d)]
    if args.json_path:
        argv += ["--json", str(args.json_path)]
    return argv


def main(argv=None) -> int:
    args = parse_args(argv)
    if int(args.matches) < 0:
        raise SystemExit("--matches must be >= 0")
    if int(args.k1) < 2:
        raise SystemExit("--k1 must be >= 2")
    if int(args.k2) < 1:
        raise SystemExit("--k2 must be >= 1")
    from tools import probe_2ply_lookahead as probe

    if args.board2d_side == "p2":
        candidate_note = "candidate = p2 (Board2D); opponent = p1 (S12_3ply)"
    else:
        candidate_note = "candidate = p1 (Board2D); opponent = p2 (S12_3ply)"
    print("=" * 78)
    print("S14 BOARD2D 1-PLY vs S12_3PLY LOCKED TEACHER")
    print(f"  board2d      : {args.board2d}")
    print(f"  teacher      : {args.teacher}")
    print(f"  board2d side : {args.board2d_side}  ({candidate_note})")
    print(f"  teacher beam : K1={args.k1}, K2={args.k2}, gamma=1.0, no second-ply hold")
    print(f"  matches      : {args.matches} seeds (x2 seat orders = {2 * args.matches} games)")
    print("=" * 78, flush=True)
    return int(probe.main(build_probe_argv(args)))


if __name__ == "__main__":
    raise SystemExit(main())
