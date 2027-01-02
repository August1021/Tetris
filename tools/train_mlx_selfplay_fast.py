"""Fast M1 entry point for the MLX 1v1 self-play battle trainer.

M1 keeps the reference training semantics of ``tools/train_mlx_selfplay.py``
and only restructures the loop / removes device synchronisation.  M2 adds
``--infer-mode subset|compact`` (T=2 two-track scoring; compact is the M2
default) while ``full`` remains the M1 reference path.  M3 routes the internal
periodic evaluation through ``tetris_mlx.fast_trainer.eval_fast`` selected by
``--eval-mode {reference,fast}``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tetris_mlx.fast_trainer.rollout import (  # noqa: E402
    build_training_rollout,
    ema_output_path,
    final_output_path,
    format_diag_line,
    make_arg_parser,  # noqa: F401  (re-exported for tests/CLI discovery)
    parse_args,
    run_params,
)


def _validate_outputs(args) -> None:
    """Refuse to touch an existing checkpoint / final / EMA / stats path."""
    output = Path(args.output)
    final = Path(final_output_path(args.output))
    targets = [('--output', output), ('derived _final.npz', final)]
    if float(getattr(args, 'ema_decay', 0.0)) > 0.0:
        targets.append(
            ('derived _ema.npz', Path(ema_output_path(args.output)))
        )
    stats_path = None
    if getattr(args, 'stats_json', None):
        stats_path = Path(args.stats_json)
    seen: dict[str, str] = {}
    for label, path in targets:
        if os.path.lexists(str(path)):
            raise SystemExit(
                f"refusing to overwrite existing {label}: {path}"
            )
        key = os.path.abspath(str(path))
        # With a non-.npz --output, legacy str.replace() makes the derived
        # final path identical to --output; one existence check is enough.
        seen.setdefault(key, label)
    if stats_path is not None:
        if os.path.lexists(str(stats_path)):
            raise SystemExit(
                f"refusing to overwrite existing --stats-json: {stats_path}"
            )
        key = os.path.abspath(str(stats_path))
        if key in seen:
            raise SystemExit(
                f"--stats-json collides with {seen[key]} path: {stats_path}"
            )


def _fmt(value, spec: str = ".3f", none: str = "n/a") -> str:
    if value is None:
        return none
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return none


def main(argv=None) -> int:
    t_main = time.perf_counter()
    args = parse_args(argv)
    _validate_outputs(args)

    B = int(args.batch_envs)
    num_pairs = B // 2
    print("=" * 76)
    print(f"MLX 1v1 Self-Play Battle Trainer ({num_pairs} Concurrent Arenas, B={B})")
    print(f"Learner Weights : {args.weights}")
    print(f"Baseline Match  : {args.baseline}")
    print(f"Sparring Partner: {args.sparring}")
    if getattr(args, 'sparring_extra', None):
        print(f"Sparring Extra  : {', '.join(args.sparring_extra)}")
    print(f"State Size      : {args.state_size}D | Target Matches: {args.episodes}")
    print("=" * 76)

    rollout = build_training_rollout(args, trace=False)
    if args.anchor_weights is not None:
        print(f"Anchor (L2, lambda={args.anchor_reg}): {args.anchor_weights}")
    print(
        f"Battle Arena ready. Self-play pairs: "
        f"{num_pairs - len(rollout.role_plan.sparring_pairs)} | "
        f"Sparring pairs: {len(rollout.role_plan.sparring_pairs)}"
    )

    rp = run_params(args)
    completed_matches = 0
    last_logged_m = 0
    last_eval_m = 0
    best_eval_win_rate = -1.0
    eval_wall = 0.0
    eval_matches_total = 0
    eval_calls = 0
    diag_history = []
    eval_fn = None
    started = time.perf_counter()

    while rollout.completed_matches < args.episodes:
        rollout.step()
        completed_matches = rollout.completed_matches

        # ── Progress Logging (legacy line format) ──
        if (completed_matches >= last_logged_m + args.log_every
                or completed_matches >= args.episodes):
            last_logged_m = completed_matches
            elapsed = time.perf_counter() - started
            speed = completed_matches / max(0.1, elapsed)
            arena = rollout.arena
            replay = rollout.replay
            total_wins = int(np.sum(arena.wins[0::2]))
            total_losses = int(np.sum(arena.losses[0::2]))
            total_draws = int(np.sum(arena.draws))
            w_rate = (total_wins / max(1, total_wins + total_losses)) * 100.0
            avg_atk = np.mean(arena.attacks_sent[0::2])
            avg_off = np.mean(arena.attacks_offset[0::2])
            print(
                f"Match {completed_matches:5d}/{args.episodes} | WinRate {w_rate:5.1f}% "
                f"(W:{total_wins} L:{total_losses} D:{total_draws}) | "
                f"AtkSent {avg_atk:5.1f} | AtkOffset {avg_off:4.1f} | "
                f"NormBuf {replay.normal_size:5d}/{args.normal_capacity//1000}k | "
                f"EliteBuf {replay.elite_size:4d}/{args.elite_capacity//1000}k | "
                f"Eps {rollout.cur_eps:.3f} | {speed:5.1f} m/s | "
                f"V {rollout.diag_v_ema:6.1f} r {rollout.diag_r_ema:6.1f} |e| {rollout.diag_err_ema:5.1f}",
                flush=True,
            )

        # ── Periodic Benchmark vs Baseline (eval_fast; reference or fast) ──
        if (completed_matches >= last_eval_m + args.eval_every
                or completed_matches >= args.episodes):
            last_eval_m = completed_matches
            eval_mode = getattr(args, 'eval_mode', 'fast')
            if eval_fn is None:
                from tetris_mlx.fast_trainer.eval_fast import (
                    eval_match_count,
                    evaluate_battle_vs_baseline,
                )
                eval_fn = evaluate_battle_vs_baseline
                _eval_match_count = eval_match_count
            before_inf = rollout.begin_eval()
            t_eval = time.perf_counter()
            eval_metrics = eval_fn(
                rollout.agent, rollout.baseline, rollout.engine,
                args.state_size,
                num_matches=args.eval_matches, max_steps=args.max_steps,
                mode=eval_mode,
            )
            eval_wall += time.perf_counter() - t_eval
            rollout.end_eval(before_inf)
            eval_calls += 1
            eval_matches_total += _eval_match_count(B, args.eval_matches)

            print(
                f"  [EVAL vs BASELINE] WinRate={eval_metrics['win_rate']:.1f}% "
                f"(W:{eval_metrics['learner_wins']} L:{eval_metrics['baseline_wins']} "
                f"D:{eval_metrics['draws']}) | "
                f"Atks={eval_metrics['avg_attacks']:.1f} | "
                f"Offsets={eval_metrics['avg_offsets']:.1f}",
                flush=True,
            )
            # Diagnostics for the training interval since the previous eval.
            diag = rollout.snapshot_diagnostics(reset=True)
            diag_history.append(diag)
            print(format_diag_line(diag), flush=True)

            ci_low = eval_metrics.get('win_rate_ci_low', 0.0)
            better_than_baseline = ci_low > 50.0
            if (better_than_baseline
                    and eval_metrics['win_rate'] > best_eval_win_rate):
                best_eval_win_rate = eval_metrics['win_rate']
                rollout.agent.save_npz(args.output, metadata={
                    'matches': completed_matches, **eval_metrics, **rp,
                })
                print(
                    f"  [SAVED BEST] -> {args.output} "
                    f"(BestWinRate={best_eval_win_rate:.1f}%)",
                    flush=True,
                )

    final_output = final_output_path(args.output)
    rollout.agent.save_npz(final_output, metadata={
        'matches': completed_matches, 'final': True, **rp,
    })
    print(f"  [SAVED FINAL] -> {final_output}")
    if rollout.ema_weights is not None:
        ema_output = ema_output_path(args.output)
        rollout.save_ema_npz(ema_output, metadata={
            'matches': completed_matches, 'final': True, **rp,
        })
        print(f"  [SAVED EMA] -> {ema_output}")

    total_wall = time.perf_counter() - t_main
    microbench = None
    _mb = os.environ.get('FAST_TRAINER_MICROBENCH_TFLOPS')
    if _mb:
        try:
            microbench = float(_mb)
        except ValueError:
            microbench = None
    stats = rollout.performance_stats(
        eval_wall_s=eval_wall,
        eval_matches=eval_matches_total,
        eval_calls=eval_calls,
        total_wall_s=total_wall,
        microbench_tflops=microbench,
    )
    if getattr(rollout, 'profile_enabled', False) and rollout.profile:
        stats['profile_s'] = dict(rollout.profile)
    stats['eval_mode'] = getattr(args, 'eval_mode', 'fast')
    stats['diagnostics'] = diag_history
    stats_json = getattr(args, 'stats_json', None)
    if stats_json:
        stats_path = Path(stats_json)
        if stats_path.parent and str(stats_path.parent) not in ("", "."):
            stats_path.parent.mkdir(parents=True, exist_ok=True)
        with open(stats_path, 'x', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, sort_keys=True)
            f.write("\n")
        print(f"  [SAVED STATS] -> {stats_json}")

    print(
        f"[PERF] train_matches/s={_fmt(stats['train_matches_per_s'])} "
        f"train_wall_s={_fmt(stats['train_wall_s'])} "
        f"eval_matches/s={_fmt(stats['eval_matches_per_s'])} "
        f"eval_wall_s={_fmt(stats['eval_wall_s'])} "
        f"total_wall_s={_fmt(stats['total_wall_s'])}",
        flush=True,
    )
    print(
        f"[PERF] env_steps/s={_fmt(stats['env_steps_per_s'], '.1f')} "
        f"pieces/s={_fmt(stats['pieces_per_s'], '.1f')} "
        f"({stats['pieces_counting']})",
        flush=True,
    )
    print(
        f"[PERF] syncs/step: rollout={_fmt(stats['rollout_syncs_per_step'])} "
        f"full_avg={_fmt(stats['full_step_syncs_avg'])} "
        f"full_max={stats['full_step_syncs_max']} "
        f"(rollout_total={stats['rollout_syncs_total']} "
        f"update_total={stats['update_syncs_total']})",
        flush=True,
    )
    print(
        f"[PERF] GFLOP/step fed={_fmt(stats['fed_gflops_per_step'])} "
        f"effective={_fmt(stats['effective_gflops_per_step'])} | "
        f"TFLOP/s fed={_fmt(stats['fed_tflops'])} "
        f"effective={_fmt(stats['effective_tflops'])} | "
        f"microbench_ratio={_fmt(stats['fed_microbench_ratio'])}",
        flush=True,
    )
    if getattr(rollout, 'profile_enabled', False) and rollout.profile:
        _steps = max(1, int(stats.get('steps') or 0))
        for _key in sorted(rollout.profile):
            _val = rollout.profile[_key]
            print(
                f"[PROFILE] {_key}={_val:.4f}s "
                f"({1000.0 * _val / _steps:.3f} ms/step)",
                flush=True,
            )

    print("\n1v1 Self-Play Battle Training completed successfully!")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
