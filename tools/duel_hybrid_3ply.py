"""S14b Phase 4 evaluator: Hybrid 3-ply (S12 prune + Board2D leaf) vs S12_3ply.

Ply 1 and ply 2 are exactly the S13 3-ply beam (K1=6, K2=3, gamma=1.0, no
second-ply hold) scored with the S12 78D model.  At ply 3 the leaf candidate
values are replaced by the Board2D model's full Q (S12 base + spatial ΔQ,
including the WP term when the checkpoint has one), evaluated on afterstate
boards for the terminal candidate actions.  All other search/dead/selection/
reward semantics are identical to S13_3ply.

CLI::

    $PY -u tools/duel_hybrid_3ply.py \
      --board2d <S14 checkpoint> --teacher <S12 checkpoint> \
      --matches 600 --seed 20265001 --p1 S12_3ply --p2 HYBRID

``--p1``/``--p2`` are player labels.  The opponent is S12_3ply by default
(``--opponent-ply {1,2,3}`` selects 1-ply/2-ply/3-ply S12 for equivalence or
smoke runs).  Seat-swapped games and the standard tournament records/summary
JSON are produced by the S13 probe tournament loop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_TEACHER = "checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=(
            "Hybrid 3-ply evaluator: S12 78D prune (ply1/2) + Board2D leaf "
            "(ply3) vs S12_3ply or a selected S12 opponent."
        )
    )
    ap.add_argument("--board2d", required=True, help="Board2DCrossActionValueNet checkpoint for the hybrid leaf")
    ap.add_argument("--teacher", default=DEFAULT_TEACHER, help="S12 cross78d teacher checkpoint (prune + opponent)")
    ap.add_argument("--matches", type=int, default=600, help="seeds (x2 seat orders)")
    ap.add_argument("--seed", type=int, default=20265001)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hybrid-side", choices=("p1", "p2"), default="p2")
    ap.add_argument(
        "--opponent-ply",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="S12 opponent depth (default 3 = S12_3ply; use 1 for zero-tower equivalence)",
    )
    ap.add_argument("--k1", type=int, default=6, help="root K1 / opponent 2-ply topk (default 6)")
    ap.add_argument("--k2", type=int, default=3, help="layer-2 K2 (default 3)")
    ap.add_argument("--p1", default=None, help="label for player 1 (default S12_3ply or HYBRID)")
    ap.add_argument("--p2", default=None, help="label for player 2")
    ap.add_argument(
        "--hybrid-compile-leaf",
        action="store_true",
        default=False,
        help="enable Board2D compiled inference for the hybrid leaf",
    )
    ap.add_argument(
        "--json",
        default=None,
        dest="json_path",
        help="optional new path for the standard tetris.tournament_fast.v1 payload",
    )
    return ap.parse_args(argv)


def _opponent_label(ply: int) -> str:
    return f"S12_{int(ply)}ply"


def build_probe_argv(args) -> list[str]:
    """Map the hybrid wrapper onto the probe tournament CLI."""
    teacher = str(args.teacher)
    if args.hybrid_side == "p2":
        default_l1 = _opponent_label(args.opponent_ply)
        default_l2 = "HYBRID"
    else:
        default_l1 = "HYBRID"
        default_l2 = _opponent_label(args.opponent_ply)
    l1 = str(args.p1) if args.p1 is not None else default_l1
    l2 = str(args.p2) if args.p2 is not None else default_l2

    if args.hybrid_side == "p2":
        p1_ply, p2_ply = int(args.opponent_ply), 3
    else:
        p1_ply, p2_ply = 3, int(args.opponent_ply)

    argv = [
        "--p1", teacher,
        "--p2", teacher,
        "--p1-cross", teacher,
        "--p2-cross", teacher,
        "--p1-ply", str(p1_ply),
        "--p2-ply", str(p2_ply),
        "--p1-topk", str(int(args.k1)),
        "--p2-topk", str(int(args.k1)),
        "--k2", str(int(args.k2)),
        "--matches", str(int(args.matches)),
        "--seed", str(int(args.seed)),
        "--max-steps", str(int(args.max_steps)),
        "--batch-size", str(int(args.batch_size)),
        "--label1", l1,
        "--label2", l2,
    ]
    if args.hybrid_side == "p1":
        argv += ["--p1-hybrid-board2d", str(args.board2d)]
    else:
        argv += ["--p2-hybrid-board2d", str(args.board2d)]
    if args.hybrid_compile_leaf:
        argv += ["--hybrid-compile-leaf"]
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

    cand = "p1 (HYBRID)" if args.hybrid_side == "p1" else "p2 (HYBRID)"
    print("=" * 78)
    print("S14b HYBRID 3-PLY (S12 prune + Board2D leaf) DUEL")
    print(f"  board2d leaf : {args.board2d}")
    print(f"  teacher S12  : {args.teacher}")
    print(f"  hybrid side  : {args.hybrid_side}  (candidate = {cand})")
    print(
        f"  opponent     : S12_{args.opponent_ply}ply  |  "
        f"hybrid K1={args.k1}, K2={args.k2}, gamma=1.0, no second-ply hold"
    )
    print(
        f"  matches      : {args.matches} seeds x2 seat orders = "
        f"{2 * args.matches} games"
    )
    print("=" * 78, flush=True)
    return int(probe.main(build_probe_argv(args)))


if __name__ == "__main__":
    raise SystemExit(main())
