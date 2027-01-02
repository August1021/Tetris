"""Seat-swapped 1v1 tournament with per-match records (fast-trainer entry).

It mirrors the legacy ``tools/tournament_battle.py`` flags and stdout format,
adds ``--json PATH`` for the per-match record payload, and offers
``--mode {reference,fast}``.  ``fast`` is the default since the M3 gate
passed: it uses the batched engine/features/scoring while keeping each
match's arena and RNG state independent.  ``reference`` remains available as
the legacy-oracle / compatibility switch.

The legacy tool remains the official tournament entry point.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tetris_mlx.fast_trainer.eval_fast import run_tournament_fast  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Seat-swapped 1v1 tournament with CIs and per-match records."
    )
    ap.add_argument(
        "--p1", default="checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz"
    )
    ap.add_argument(
        "--p2", default="checkpoints/ACCEPT_S14_BOARD2D_CROSS78D_BEST.npz"
    )
    ap.add_argument(
        "--matches",
        type=int,
        default=100,
        help="seeds; each is played twice (seat-swapped)",
    )
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20265001)
    ap.add_argument("--label1", default=None)
    ap.add_argument("--label2", default=None)
    ap.add_argument(
        "--batch-size",
        type=int,
        default=64,
        dest="batch_size",
        help="concurrent matches for M3 fast mode (default: 64)",
    )
    ap.add_argument(
        "--json",
        default=None,
        dest="json_path",
        help="write tetris.tournament_fast.v1 payload; path must not exist",
    )
    ap.add_argument(
        "--mode",
        choices=("reference", "fast"),
        default="fast",
        help="fast is the M3 batched path (default); reference is the legacy oracle path",
    )
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    label1 = args.label1 or Path(args.p1).stem
    label2 = args.label2 or Path(args.p2).stem
    return run_tournament_fast(
        args.p1,
        args.p2,
        args.matches,
        max_steps=args.max_steps,
        base_seed=args.seed,
        label1=label1,
        label2=label2,
        batch_matches=args.batch_size,
        json_path=args.json_path,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
