<div align="center">

# 🧱 BattleTetris-MLX

*High-Performance 1v1 Battle Tetris AI on Apple Silicon — Board2D CNN Fusion, 3-Ply Beam Search & Live Web Arena*

![Apple Silicon · MLX 0.32+](https://img.shields.io/badge/Apple%20Silicon-MLX%200.32%2B-22d3ee?style=for-the-badge&logo=apple&logoColor=0d1117&labelColor=0d1117)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=0d1117)
![1-Ply Champion · S14 Board2D](https://img.shields.io/badge/1--Ply%20Champion-S14%20Board2D-f59e0b?style=for-the-badge&labelColor=0d1117)
![Search Engine · S14 3-Ply](https://img.shields.io/badge/Search%20Engine-S14%203--Ply-a855f7?style=for-the-badge&labelColor=0d1117)
![Tests · 411 Passed](https://img.shields.io/badge/Tests-411%20Passed-22c55e?style=for-the-badge&labelColor=0d1117)

[English](README.md) · [简体中文](README_CN.md)

[Live Demo](#live-demo) · [Highlights](#highlights) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Quick Start](#quick-start) · [简体中文](README_CN.md)

</div>

<p align="center">
  <img src="assets/demo_battle.gif" alt="BattleTetris-MLX Live 1v1 Demo" width="840" />
  <br />
  <em>Real-time 1v1 engine capture: S14 Champion [3-ply] (Board2D CNN + 78D) vs S9 Baseline (78D MLP) — seed 20265026, 59 steps, KO.</em>
</p>

<a id="highlights"></a>
## ✨ Highlights

- **31×–45× MLX GPU Acceleration** — Vectorized batched rollout and tournament engine: **1,200 swapped-seat matches in 13.12 s** (M3 acceptance benchmark, down from 408–599 s) on Apple M1 Pro, with bit-exact / record-identical verification (40/40 and 200/200 checks).
- **Board2D CNN + 78D Cross-Action Residual (`S14`)** — Fuses a 4-channel 10×20 spatial residual tower (`occ`, `holes`, `row_fill`, `well`) over a frozen Cross-Action 78D backbone; defeats `S12` **6/6 across 3 seeds (61.35% best)** and `S9` **72.24%**.
- **Full-Stack 3-Ply Beam Search (`S14_3ply`)** — Batched `A=40` T=1 search (`K1=6, K2=3`) with Board2D full Q at every ply; beats `S12_1ply` **81.75%**, `S14_1ply` **68.45%**, and edges out `S12_3ply` **52.98% [50.12%, 55.81%]** across dual eval seeds (borderline MODERATE WIN).
- **Zero-Dependency Local Web Arena** — Launch a glassmorphism 1v1 PK & Solo showcase UI in one command — no npm, no build step, all five champions S9–S14 plus 2-ply / 3-ply beam options (S11/S12: 3-ply; S14: 2/3-ply).

<a id="benchmarks"></a>
## 📊 Official Benchmarks & Progression

![BattleTetris-MLX benchmark progression and speed–strength frontier](assets/benchmark_progression.png)

*Left: official swapped-seat 1v1 progression with Wilson 95% CIs. Right: speed–strength Pareto frontier against `S12_1ply`. Speed is wall time per game; see table footnotes for measurement context.*

| Generation | Architecture / Method | Official 1v1 Result (Swapped-Seat Wilson 95% CI) | Speed (s/game) |
|---|---|---|---|
| **S9** | 78D MLP (1024n) | Baseline (50.0% vs itself) | 0.018¹ |
| **S10** | 78D MLP, n-step-4 / Polyak fine-tune | **56.17% vs S9** [54.54%, 57.79%] · 3,600 games | 0.019¹ |
| **S11** | Cross-Action Value Net, 2-ply teacher distillation | **55.03% vs S10** [53.88%, 56.18%] · 7,200 games | 0.034¹ |
| **S12** | Wide Cross-Action Value Net, 300k two-stage distillation | **60.88% vs S11** [59.75%, 62.00%] · 7,200 games<br>**70.40% vs S9** [67.75%, 72.92%] · 1,200 games | 0.032¹ |
| **S14** 1-ply champion | Board2D afterstate CNN + WP head over frozen S12 backbone | **61.35% vs S12** [59.39%, 63.28%] · 2,400 games<br>**72.24% vs S9** [69.63%, 74.70%] · 1,200 games | 0.041¹ |
| **S12_3ply** | S12 3-ply beam (`K1=6, K2=3, γ=1.0`) | **78.98% vs S12_1ply** [76.59%, 81.19%] · 1,200 games | 0.131 |
| **S14_3ply** | Full-stack Board2D 3-ply beam (`A=40`, `K1=6, K2=3`) | **52.98% vs S12_3ply** [50.12%, 55.81%] · 1,200 games, dual eval seed<br>**68.45% vs S14_1ply** [63.69%, 72.85%] · 400 games<br>**81.75% vs S12_1ply** [77.67%, 85.23%] · 400 games | 0.446 vs S12_1ply;<br>0.517–0.541 vs S12_3ply |

**Protocol.** All results are decisive-match win rates (draws excluded) from swapped-seat official matches with Wilson 95% CIs. The S12/S14 1-ply campaigns use 600 seeds × 2 seats = 1,200 matches per eval seed; promotion required 3 training seeds × 2 eval seeds with all 6 `ci_low > 50%`, evaluated on unbiased `_final` checkpoints. `S14_3ply` vs `S12_3ply` is a **borderline MODERATE WIN** (each single eval-seed CI contains 50%); it is a search-engine evaluation, not a new checkpoint.

¹ Clean-release fast-tournament spot checks on Apple M1 Pro (MLX 0.32.2, batch 64, max 10,000 steps, 1,200 games each): S9/S9 0.0182 s, S10/S9 0.0187 s, S11/S9 0.0336 s, S12/S9 0.0322 s, S14/S9 0.0415 s per game — the 1-ply speed column is the paired wall time against S9. The archived M3 acceptance benchmark measured 1,200 S9-vs-S7 games in 13.12 s (408–599 s legacy; 31×–45×), so absolute timings shift with machine load. The 3-ply timings come from official 3-ply runs (`S12_3ply` vs `S12_1ply`; `S14_3ply` vs `S12_1ply` and vs `S12_3ply`).

<a id="architecture"></a>
## 🧠 System Architecture

```mermaid
flowchart LR
    A["10×20 Afterstate Board<br/>bitpacked"] --> B["4-Ch Spatial Tower<br/>C1=8 → C2=16 · RMSNorm"]
    F["78D Features<br/>ctx + hold + battle + counterfactual"] --> C["Frozen S12 Cross-Action Net<br/>base + cross-action residual"]
    B --> D["Zero-Init ΔQ<br/>+ WP Head"]
    C --> E["Full Q<br/>Q_s12 + ΔQ + wp"]
    D --> E
    E --> G["1-Ply Greedy<br/>argmax over 80 actions"]
    E --> H["3-Ply Beam Search<br/>K1=6 · K2=3"]
```

<a id="live-demo"></a>
## 🎮 Live Web Arena

<p align="center">
  <img src="assets/demo_arena_ui.png" alt="BattleTetris-MLX Live Web Arena: S14 3-ply vs S12 Champion 3-ply at step 15" width="960" />
  <br />
  <em>Real browser capture: S14 [3-ply beam] vs S12 Champion [3-ply beam] — step 15, seed 20265026 (single-step mode).</em>
</p>

The local arena is a single-file browser UI served by `tools/demo_arena_server.py`. It mirrors the official `BattleArena` rules, renders colored Guideline pieces and garbage, and exposes Solo and 1v1 PK modes with live attack, lines, Q-value, latency and garbage meters. The model list is generated automatically from `checkpoints/`: S9/S10 are 1-ply; S11/S12 add a 3-ply beam option; S14 adds 2-ply and 3-ply beam options.

<a id="quick-start"></a>
## 🚀 Quick Start — Launch the Live Web Arena

**Requirements:** macOS on Apple Silicon, Python 3.11+, MLX 0.32+.

```bash
git clone https://github.com/August1021/BattleTetris-MLX.git
cd BattleTetris-MLX
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-mlx.txt
python tools/demo_arena_server.py --port 8765
```

Open **[http://127.0.0.1:8765](http://127.0.0.1:8765)**. Add `--open` to open your browser automatically, or `--device cpu` to force CPU inference. If the machine's shared GPU lock is already held, the server falls back to CPU with a notice instead of competing for the GPU.

The server is read-only with respect to project artifacts: it never trains, never writes a checkpoint, and never overwrites logs.

---

## 🛠️ CLI Reference & Project Structure

<details>
<summary>⚔️ Official Tournament & 3-Ply Duel Commands</summary>

### 1-ply official tournament (`tournament_battle_fast.py`)

```bash
# Defaults: p1 = S12, p2 = S14. 600 seeds x 2 seats = 1,200 matches.
python tools/tournament_battle_fast.py \
  --p1 checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz \
  --p2 checkpoints/ACCEPT_S14_BOARD2D_CROSS78D_BEST.npz \
  --matches 600 --seed 20265001 --mode fast \
  --label1 S12 --label2 S14
```

`--mode reference` runs the item-by-item reference path; `--json out.json` writes a `tetris.tournament_fast.v1` payload (the path must not already exist).

### Full-stack S14 beam duel (`duel_s14_3ply.py`)

```bash
# S14_3ply vs S12_3ply: 300 seeds x 2 seats = 600 games
python tools/duel_s14_3ply.py \
  --s14 checkpoints/ACCEPT_S14_BOARD2D_CROSS78D_BEST.npz \
  --p1-kind S12_3ply --s14-depth 3 --matches 300 --seed 20265001 \
  --batch-size 32 --compile --json out_s14_3ply.json
```

- `--p1-kind {S12_3ply,S14_1ply,S12_1ply}` selects the opponent; `--s14-depth {2,3}` toggles 2-ply / full 3-ply; `--matches` is the seed count (×2 seats).
- The official S14_3ply runs used `--batch-size 32 --compile`; `--reference` enables the slow canonical-80 reference labeler for equivalence checks only.
- For full-stack details and the reference harness, see `tools/s14_beam3.py` and `tools/probe_2ply_lookahead.py`.

### Other tools

- `tools/duel_board2d_vs_3ply.py` — S14 1-ply vs S12_3ply evaluator.
- `tools/duel_hybrid_3ply.py` — S14b hybrid leaf-only 3-ply evaluator.
- `tools/probe_2ply_lookahead.py` — 1-/2-/3-ply lookahead probe and reference harness.

> MLX evaluation and training share one GPU. Serialize concurrent jobs with a lock (development used `/tmp/tetris_gpu_lock.sh`, which is intentionally not shipped).

</details>

<details>
<summary>🧠 Distillation & Training Pipeline</summary>

`tools/train_board2d_distill.py` contains the complete S14 pipeline: `collect` → `merge` → `validate` → `train` → `ablate` / `select`. The 300k training/heldout data are **not** shipped; generate them with the teacher/DAgger collectors or point `--data` / `--heldout` at your own dataset directories.

```bash
# Inspect every subcommand and option
python tools/train_board2d_distill.py --help
python tools/train_board2d_distill.py train --help

# S14-style Board2D + WP training (S12 base/branch frozen)
python tools/train_board2d_distill.py train \
  --data /path/to/train300k --heldout /path/to/heldout4096 \
  --s12 checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz \
  --output checkpoints/S14_REPRO_S777001.npz \
  --c1 8 --c2 16 --seed 777001 --epochs 8 --batch-size 256 \
  --lr 1e-3 --lr-min 5e-5 --weight-decay 1e-4 --grad-clip 1.0 \
  --policy-temp 2.0 --value-weight 0.1 --huber-delta 10.0 \
  --use-winprob-head --wp-weight 0.35 \
  --stats-json /tmp/S14_REPRO_S777001_stats.json
```

- The `train` subcommand writes `*_final.npz`. Use a new output name; never overwrite a released checkpoint.
- `tools/train_mlx_distill.py` holds the shared S11/S12/S13 distillation and data-collection code used by `train_board2d_distill.py`.
- 1-ply self-play infrastructure remains available via `tools/train_mlx_selfplay.py`, `tools/train_mlx_selfplay_fast.py`, and `tetris_mlx/fast_trainer/`.

</details>

<details>
<summary>🧪 Verification & Release Checks</summary>

```bash
python tools/test_mlx_rollout_semantics.py
python tools/test_mlx_device_replay.py
```

This lightweight release intentionally ships only the current engine, scripts, demo assets and five champion checkpoints. The full development test suite and golden fixtures were used for validation and are not included in the public tree. Release-verification record (macOS arm64, MLX 0.32.2):

- Full development suite at the S15 freeze: **434 passed**, 9 historical baseline failures, 2 skipped. After the retired-model trim (S7/S8/seed_s9 and their goldens removed): **411 passed**, the same 9 historical failures, 25 skipped (23 retired-model golden tests + 1 unavailable-Keras test + 1 opt-in slow test). The 9 S14_3ply/Board2D tests all passed.
- `tools/test_mlx_rollout_semantics.py`: **ALL PASS (8/8)** (compiled rollout weights, epsilon, RNG, terminal transitions, reward wiring).
- `tools/test_mlx_device_replay.py`: **PASS**.
- **Demo Arena self-check:** all five champions loaded and returned successfully; `S14 [3-ply beam]` Solo and `S12_3ply vs S14_3ply` PK each ran 10 consecutive steps with HTTP 200 (GPU, MLX).
- **Showcase capture provenance:** `assets/demo_battle.gif` is rendered from a real `S14_3ply` vs `S9` game (seed 20265026, 59 steps, P2 top-out) using the real `tools/demo_arena_server.py` engine and shipped checkpoints; `assets/demo_arena_ui.png` is a real 1280×800 Chrome capture at step 15, seed 20265026.

</details>

<details>
<summary>📁 Repository Structure</summary>

```text
BattleTetris-MLX/
├── README.md                  # English showcase README
├── README_CN.md               # 简体中文 README
├── assets/
│   ├── demo_battle.gif        # real S14_3ply vs S9 game capture (920x520, 10 fps)
│   ├── benchmark_progression.png
│   └── demo_arena_ui.png      # live Web Arena (1280x800)
├── checkpoints/               # S9, S10, S11, S12, S14 (+ .sha256 sidecars)
├── src/
│   ├── ai/                    # MLXValueModel, CrossActionValueNet, Board2D, rewards
│   └── game/tetromino.py      # shared tetromino definitions
├── tetris_mlx/
│   ├── engine.py, battle_engine.py, context.py, rollout.py
│   └── fast_trainer/          # fast trainer, eval_fast, inference, rollout
├── tools/
│   ├── demo_arena_server.py, demo_ui/index.html
│   ├── tournament_battle_fast.py, duel_s14_3ply.py
│   ├── s13_beam3.py, s14_beam3.py, probe_2ply_lookahead.py
│   ├── train_mlx_distill.py, train_board2d_distill.py
│   ├── test_mlx_rollout_semantics.py, test_mlx_device_replay.py
│   └── self-play / probe / data helpers required by the shipped scripts
└── requirements-mlx.txt       # MLX demo/inference environment
```

The five released checkpoints are:

| Model | File | Role |
|---|---|---|
| S9 | `checkpoints/ACCEPT_S9_78D_LR1E5_BATTLE_BEST.npz` | 78D MLP baseline |
| S10 | `checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz` | 78D MLP fine-tuned champion |
| S11 | `checkpoints/ACCEPT_S11_CROSS78D_DISTILL_BEST.npz` | Cross-Action Value Net champion |
| S12 | `checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz` | Wide Cross-Action champion; S12_3ply base |
| S14 | `checkpoints/ACCEPT_S14_BOARD2D_CROSS78D_BEST.npz` | Board2D + WP champion; current 1-ply champion |

</details>

<a id="ruleset-roadmap"></a>
## 📜 Ruleset & Roadmap

### Ruleset

- **Board:** 10 columns × 20 rows; continuous 7-bag piece stream; hold slot enabled.
- **Action:** hard-drop placement `(rotation, x)` + optional hold — 80 candidate placements per decision (40 current piece + 40 swapped/hold piece).
- **No SRS kicks, no T-Spin scoring, no combo system** in the current arena/evaluator; pieces use the repository's simplified hard-drop rotation states.
- **Garbage:** one-turn fixed delay; up to 8 rows pushed with a single hole column; attack multiplier 2.0; simultaneous lock/clear with attack offsetting; first top-out loses (KO).
- **Evaluation:** swapped-seat matches, decisive-match win share, Wilson 95% CI; draws are tracked separately. Ties and timeouts are not silently converted into wins.

### Roadmap

- **Search:** reduce the `S14_3ply` cost envelope (currently 0.517–0.541 s/game vs `S12_3ply`) toward ≤0.25–0.30 s/game; confirm the borderline 52.98% edge on a third independent eval seed.
- **Rules & evaluation:** explore SRS+ rotation kicks and T-Spin/combo-aware features and search; keep feature parity checks and replay regression tests strict.
- **Performance & portability:** prototype a Rust bitboard engine with NNUE inference/training for higher throughput and cross-platform CPU deployment; retain the MLX reference stack as the oracle.
- **Ablations:** S14 data-scale (50k vs 300k), WP-head on/off, and epoch budget; publish pre-registered results rather than tuning on eval seeds.

---

*All captured gameplay, charts, model weights, and benchmark numbers in this README come from the shipped engine and verified repository results. This is an unofficial research project; Tetris is a trademark of The Tetris Company.*
