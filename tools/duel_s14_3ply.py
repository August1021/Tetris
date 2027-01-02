"""S15 official duel wrapper: S14 full-stack beam (p2) vs an S12/S14 opponent (p1).

Examples::

    # S14_3ply vs S12_3ply (full-stack Board2D search vs S13 3-ply)
    $PY -u tools/duel_s14_3ply.py --s14 checkpoints/ACCEPT_S14_BOARD2D_CROSS78D_BEST.npz \
        --s14-depth 3 --p1-kind S12_3ply --matches 600 --seed 20265001 \
        --json logs/DUEL_S12_3PLY_vs_S14_3PLY_seed20265001.json \
        | tee logs/DUEL_S12_3PLY_vs_S14_3PLY_seed20265001.log

    # S14_2ply vs S12_3ply
    ... --s14-depth 2 --p1-kind S12_3ply
    # S14_3ply vs S14_1ply / S12_1ply
    ... --s14-depth 3 --p1-kind S14_1ply|S12_1ply

``p2`` is always the S14 beam actor; ``p1`` is the opponent selected by
``--p1-kind``.  The underlying probe loop does seat-swapped games, official
records and summary JSON.  All MLX work is run by the caller under
``/tmp/tetris_gpu_lock.sh``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_S12 = "checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz"
DEFAULT_S14 = "checkpoints/ACCEPT_S14_BOARD2D_CROSS78D_BEST.npz"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="S15 full-stack S14 beam duel wrapper (S12/S14 opponents)"
    )
    ap.add_argument("--s14", default=DEFAULT_S14, help="S14 Board2D checkpoint")
    ap.add_argument("--s12", default=DEFAULT_S12, help="S12 cross78d checkpoint")
    ap.add_argument(
        "--p1-kind",
        choices=("S12_3ply", "S14_1ply", "S12_1ply"),
        default="S12_3ply",
        help="opponent kind on p1 (default S12_3ply)",
    )
    ap.add_argument(
        "--s14-depth",
        type=int,
        choices=(2, 3),
        default=3,
        help="S14 beam depth on p2 (3=full 3-ply, 2=root+layer2)",
    )
    ap.add_argument("--matches", type=int, default=600, help="seeds (x2 seats)")
    ap.add_argument("--seed", type=int, default=20265001)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--k1", type=int, default=6)
    ap.add_argument("--k2", type=int, default=3)
    ap.add_argument("--compile", action="store_true", default=False)
    ap.add_argument(
        "--reference",
        action="store_true",
        default=False,
        help="use the slow canonical-80 unbatched eager reference labeler (equivalence checks)",
    )
    ap.add_argument("--json", default=None, dest="json_path")
    ap.add_argument("--label1", default=None)
    ap.add_argument("--label2", default=None)
    return ap.parse_args(argv)


def build_probe_argv(args) -> list[str]:
    if args.p1_kind == "S12_3ply":
        p1_argv = [
            "--p1", str(args.s12), "--p1-cross", str(args.s12),
            "--p1-ply", "3", "--p1-topk", str(int(args.k1)),
        ]
        default_label1 = "S12_3ply"
    elif args.p1_kind == "S14_1ply":
        p1_argv = [
            "--p1", str(args.s14), "--p1-board2d", str(args.s14),
            "--p1-ply", "1", "--p1-topk", "1",
        ]
        default_label1 = "S14_1ply"
    else:  # S12_1ply
        p1_argv = [
            "--p1", str(args.s12), "--p1-cross", str(args.s12),
            "--p1-ply", "1", "--p1-topk", "1",
        ]
        default_label1 = "S12_1ply"
    default_label2 = f"S14_{int(args.s14_depth)}ply"
    argv = p1_argv + [
        "--p2", str(args.s14),
        "--p2-s14-board2d", str(args.s14),
        "--p2-s14-depth", str(int(args.s14_depth)),
        "--p2-ply", "3", "--p2-topk", str(int(args.k1)),
        "--k2", str(int(args.k2)),
        "--matches", str(int(args.matches)),
        "--seed", str(int(args.seed)),
        "--max-steps", str(int(args.max_steps)),
        "--batch-size", str(int(args.batch_size)),
        "--impl", "custom",
        "--label1", str(args.label1 or default_label1),
        "--label2", str(args.label2 or default_label2),
    ]
    if args.compile:
        argv += ["--s14-compile"]
    if args.reference:
        argv += ["--p2-s14-reference"]
    if args.json_path:
        argv += ["--json", str(args.json_path)]
    return argv


def main(argv=None) -> int:
    args = parse_args(argv)
    if int(args.matches) < 0:
        raise SystemExit("--matches must be >= 0")
    if int(args.batch_size) < 1:
        raise SystemExit("--batch-size must be >= 1")
    from tools import probe_2ply_lookahead as probe

    print("=" * 78)
    print("S15 FULL-STACK S14 BEAM DUEL (p2 = S14 Board2D)")
    print(f"  s14 checkpoint : {args.s14}  (depth={args.s14_depth}, k1={args.k1}, k2={args.k2})")
    print(f"  opponent (p1)  : {args.p1_kind}")
    print(f"  matches        : {args.matches} seeds x2 seats = {2 * args.matches} games")
    print(f"  compile        : {bool(args.compile)}")
    print("=" * 78, flush=True)
    return int(probe.main(build_probe_argv(args)))


if __name__ == "__main__":
    raise SystemExit(main())
