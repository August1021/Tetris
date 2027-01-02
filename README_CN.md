<div align="center">

# 🧱 BattleTetris-MLX

*基于 Apple Silicon + MLX 的高性能 1v1 俄罗斯方块对战 AI —— Board2D CNN 融合、3-Ply 束搜索与本地 Web Arena*

![Apple Silicon · MLX 0.32+](https://img.shields.io/badge/Apple%20Silicon-MLX%200.32%2B-22d3ee?style=for-the-badge&logo=apple&logoColor=0d1117&labelColor=0d1117)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=0d1117)
![1-Ply Champion · S14 Board2D](https://img.shields.io/badge/1--Ply%20Champion-S14%20Board2D-f59e0b?style=for-the-badge&labelColor=0d1117)
![Search Engine · S14 3-Ply](https://img.shields.io/badge/Search%20Engine-S14%203--Ply-a855f7?style=for-the-badge&labelColor=0d1117)
![Tests · 411 Passed](https://img.shields.io/badge/Tests-411%20Passed-22c55e?style=for-the-badge&labelColor=0d1117)

[English](README.md) · [简体中文](README_CN.md)

[在线演示](#live-demo) · [核心亮点](#highlights) · [基准数据](#benchmarks) · [系统架构](#architecture) · [快速开始](#quick-start) · [English](README.md)

</div>

<p align="center">
  <img src="assets/demo_battle.gif" alt="BattleTetris-MLX 1v1 实机对战演示" width="840" />
  <br />
  <em>真实 1v1 引擎实机录屏：S14 Champion [3-ply]（Board2D CNN + 78D）vs S9 Baseline（78D MLP）——seed 20265026，59 步，KO。</em>
</p>

<a id="highlights"></a>
## ✨ 核心亮点

- **31×–45× MLX GPU 加速** — 向量化批量 rollout 与对战引擎：在 Apple M1 Pro 上 **1,200 场换座对局仅耗时 13.12 s**（M3 验收基准，旧版为 408–599 s），并通过 bit-exact / 逐局记录一致验证（40/40 与 200/200）。
- **Board2D CNN + 78D 跨动作残差（`S14`）** — 在冻结的 Cross-Action 78D 主干之上融合 4 通道 10×20 空间残差塔（`occ`、`holes`、`row_fill`、`well`）；对 `S12` 达成 **3 个训练 seed 6/6 全胜（最佳合并 61.35%）**，对 `S9` 达到 **72.24%**。
- **全栈 3-Ply 束搜索（`S14_3ply`）** — 批量 `A=40` T=1 搜索（`K1=6, K2=3`），每一层都使用 Board2D full Q；对 `S12_1ply` 为 **81.75%**，对 `S14_1ply` 为 **68.45%**，在双 eval seed 上以 **52.98% [50.12%, 55.81%]** 边界性领先 `S12_3ply`（MODERATE WIN）。
- **零构建依赖的本地 Web Arena** — 一条命令启动玻璃拟态 1v1 PK 与 Solo 展示界面：无需 npm、无需构建步骤；完整支持五代冠军 S9–S14，以及 2-ply / 3-ply 搜索选项（S11/S12 支持 3-ply；S14 支持 2/3-ply）。

<a id="benchmarks"></a>
## 📊 官方基准与棋力演进

![BattleTetris-MLX 棋力演进与速度-棋力前沿](assets/benchmark_progression.png)

*左图：官方换座 1v1 棋力演进（Wilson 95% CI）。右图：相对 `S12_1ply` 的速度-棋力帕累托前沿。速度口径为每局墙钟时间；测量上下文见表格脚注。*

| 世代 | 架构 / 方法 | 官方 1v1 结果（换座 Wilson 95% CI） | 速度（s/局） |
|---|---|---|---|
| **S9** | 78D MLP（1024n） | 基线（对自身 50.0%） | 0.018¹ |
| **S10** | 78D MLP，n-step-4 / Polyak 微调 | **56.17% vs S9** [54.54%, 57.79%] · 3,600 局 | 0.019¹ |
| **S11** | Cross-Action Value Net，2-ply 教师蒸馏 | **55.03% vs S10** [53.88%, 56.18%] · 7,200 局 | 0.034¹ |
| **S12** | 宽版 Cross-Action Value Net，300k 两阶段蒸馏 | **60.88% vs S11** [59.75%, 62.00%] · 7,200 局<br>**70.40% vs S9** [67.75%, 72.92%] · 1,200 局 | 0.032¹ |
| **S14** 1-ply 冠军 | 冻结 S12 主干 + Board2D afterstate CNN + WP 头 | **61.35% vs S12** [59.39%, 63.28%] · 2,400 局<br>**72.24% vs S9** [69.63%, 74.70%] · 1,200 局 | 0.041¹ |
| **S12_3ply** | S12 3-ply 束搜索（`K1=6, K2=3, γ=1.0`） | **78.98% vs S12_1ply** [76.59%, 81.19%] · 1,200 局 | 0.131 |
| **S14_3ply** | 全栈 Board2D 3-ply 束搜索（`A=40`, `K1=6, K2=3`） | **52.98% vs S12_3ply** [50.12%, 55.81%] · 双 eval seed 合并 1,200 局<br>**68.45% vs S14_1ply** [63.69%, 72.85%] · 400 局<br>**81.75% vs S12_1ply** [77.67%, 85.23%] · 400 局 | 对 S12_1ply 0.446；<br>对 S12_3ply 0.517–0.541 |

**评测协议。** 所有结果为官方换座对战中的决胜局胜率（平局不计入分母）与 Wilson 95% CI。S12/S14 1-ply 的正式评估为每个 eval seed 600 seeds × 2 座位 = 1,200 局；晋升要求在 3 个训练 seed × 2 个 eval seed 上 6/6 全部 `ci_low > 50%`，并使用无偏的 `_final` checkpoint。`S14_3ply` 对 `S12_3ply` 是**边界性 MODERATE WIN**（每个单 eval seed 的 CI 均包含 50%）；这是搜索引擎评估结果，不是新 checkpoint。

¹ 干净发布树上的 fast-tournament 实测（Apple M1 Pro，MLX 0.32.2，batch 64，max 10,000 步，每组 1,200 局）：S9/S9 0.0182 s、S10/S9 0.0187 s、S11/S9 0.0336 s、S12/S9 0.0322 s、S14/S9 0.0415 s；1-ply 速度列均为与 S9 对局时的双方合计每局耗时。归档的 M3 验收基准测得 1,200 场 S9-vs-S7 对局耗时 13.12 s（旧版 408–599 s，约 31×–45×），绝对时间会随机器负载变化。3-ply 耗时来自正式 3-ply 对局（`S12_3ply` vs `S12_1ply`；`S14_3ply` vs `S12_1ply` 与 `S12_3ply`）。

<a id="architecture"></a>
## 🧠 系统架构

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
## 🎮 本地 Web Arena

<p align="center">
  <img src="assets/demo_arena_ui.png" alt="BattleTetris-MLX 本地 Web Arena：第 15 步，S14 3-ply 对 S12 Champion 3-ply" width="960" />
  <br />
  <em>真实浏览器截图：S14 [3-ply beam] vs S12 Champion [3-ply beam] —— 第 15 步，seed 20265026（单步模式）。</em>
</p>

本地 Arena 是由 `tools/demo_arena_server.py` 提供的单文件浏览器界面。它复刻官方 `BattleArena` 规则，绘制彩色 Guideline 方块与垃圾行，并提供 Solo 与 1v1 PK 模式，实时显示攻击、消行、Q 值、延迟与垃圾槽。模型列表由 `checkpoints/` 自动扫描生成：S9/S10 为 1-ply；S11/S12 增加 3-ply beam；S14 提供 2-ply 与 3-ply beam 选项。

<a id="quick-start"></a>
## 🚀 快速开始 —— 启动 Live Web Arena

**环境要求：** Apple Silicon Mac、Python 3.11+、MLX 0.32+。

```bash
git clone https://github.com/August1021/BattleTetris-MLX.git
cd BattleTetris-MLX
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-mlx.txt
python tools/demo_arena_server.py --port 8765
```

浏览器打开 **[http://127.0.0.1:8765](http://127.0.0.1:8765)**。可加 `--open` 自动打开浏览器，或加 `--device cpu` 强制使用 CPU。如果共享 GPU 锁已被其他任务占用，服务会打印提示并自动回退到 CPU，而不会争抢 GPU。

该服务对项目产物只读：不训练、不写 checkpoint，也不会覆盖日志。

---

## 🛠️ CLI 参考与项目结构

<details>
<summary>⚔️ 官方对战与 3-Ply 对决命令</summary>

### 1-ply 官方对战（`tournament_battle_fast.py`）

```bash
# 默认 p1 = S12，p2 = S14；600 seeds x 2 座位 = 1,200 局
python tools/tournament_battle_fast.py \
  --p1 checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz \
  --p2 checkpoints/ACCEPT_S14_BOARD2D_CROSS78D_BEST.npz \
  --matches 600 --seed 20265001 --mode fast \
  --label1 S12 --label2 S14
```

`--mode reference` 使用逐项参考路径；`--json out.json` 写出 `tetris.tournament_fast.v1` 记录（目标路径必须尚不存在）。

### 全栈 S14 束搜索对决（`duel_s14_3ply.py`）

```bash
# S14_3ply vs S12_3ply：300 seeds x 2 座位 = 600 局
python tools/duel_s14_3ply.py \
  --s14 checkpoints/ACCEPT_S14_BOARD2D_CROSS78D_BEST.npz \
  --p1-kind S12_3ply --s14-depth 3 --matches 300 --seed 20265001 \
  --batch-size 32 --compile --json out_s14_3ply.json
```

- `--p1-kind {S12_3ply,S14_1ply,S12_1ply}` 选择对手；`--s14-depth {2,3}` 控制 2-ply / 全栈 3-ply；`--matches` 为 seed 数（×2 座位）。
- 正式 `S14_3ply` 对局使用 `--batch-size 32 --compile`；`--reference` 是用于等价性校验的慢速 canonical-80 参考实现，不用于正式性能测试。
- 3-ply 全栈细节与参考实现见 `tools/s14_beam3.py` 与 `tools/probe_2ply_lookahead.py`。

### 其他工具

- `tools/duel_board2d_vs_3ply.py` — S14 1-ply vs S12_3ply 评估器。
- `tools/duel_hybrid_3ply.py` — S14b 仅叶节点 3-ply 混合评估器。
- `tools/probe_2ply_lookahead.py` — 1/2/3-ply 前瞻探针与参考实现框架。

> MLX 评估与训练共享同一 GPU。并发任务请用锁串行化（开发时使用 `/tmp/tetris_gpu_lock.sh`，该文件不随仓库发布）。

</details>

<details>
<summary>🧠 蒸馏与训练流水线</summary>

`tools/train_board2d_distill.py` 包含完整的 S14 流水线：`collect` → `merge` → `validate` → `train` → `ablate` / `select`。300k 训练/heldout 数据**不随仓库发布**；请使用教师/DAgger 采集器生成，或用 `--data` / `--heldout` 指向自己的数据目录。

```bash
# 查看全部子命令与参数
python tools/train_board2d_distill.py --help
python tools/train_board2d_distill.py train --help

# S14 风格 Board2D + WP 训练（S12 base/branch 冻结）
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

- `train` 会写出 `*_final.npz`；请使用新的输出文件名，不要覆盖已发布权重。
- `tools/train_mlx_distill.py` 保存 `train_board2d_distill.py` 复用的 S11/S12/S13 蒸馏与数据采集代码。
- 1-ply 自对弈训练基础设施仍保留在 `tools/train_mlx_selfplay.py`、`tools/train_mlx_selfplay_fast.py` 与 `tetris_mlx/fast_trainer/` 中。

</details>

<details>
<summary>🧪 验证与发布检查</summary>

```bash
python tools/test_mlx_rollout_semantics.py
python tools/test_mlx_device_replay.py
```

本次轻量发布只保留当前引擎、脚本、演示素材与 5 个冠军 checkpoint；完整开发测试套件与 golden fixtures 用于验收，不随公开仓库分发。发布验证记录（macOS arm64，MLX 0.32.2）：

- S15 冻结时的完整开发套件：**434 passed**，9 个历史既有失败，2 skipped。移除旧模型（S7/S8/seed_s9 及其 goldens）后：**411 passed**，同样的 9 个历史失败，25 skipped（23 个旧模型 golden 测试 + 1 个 Keras 不可用测试 + 1 个可选慢测）；9 个 S14_3ply/Board2D 测试全部通过。
- `tools/test_mlx_rollout_semantics.py`：**ALL PASS (8/8)**（编译 rollout 的权重、epsilon、RNG、终局转换与奖励接线）。
- `tools/test_mlx_device_replay.py`：**PASS**。
- **Demo Arena 自检：** 5 个冠军模型全部成功加载并正常返回；`S14 [3-ply beam]` Solo 与 `S12_3ply vs S14_3ply` PK 各连续运行 10 步均 HTTP 200（GPU/MLX）。
- **素材来源：** `assets/demo_battle.gif` 由真实 `S14_3ply` vs `S9` 对局（seed 20265026，59 步，P2 顶出）通过 `tools/demo_arena_server.py` 的真实引擎与随附权重逐帧渲染；`assets/demo_arena_ui.png` 是第 15 步、seed 20265026 的 1280×800 真实 Chrome 截图。

</details>

<details>
<summary>📁 仓库结构</summary>

```text
BattleTetris-MLX/
├── README.md                  # 英文主版 README
├── README_CN.md               # 简体中文 README
├── assets/
│   ├── demo_battle.gif        # 真实 S14_3ply vs S9 对局动图（920x520，10 fps）
│   ├── benchmark_progression.png
│   └── demo_arena_ui.png      # 实机 Web Arena（1280x800）
├── checkpoints/               # S9、S10、S11、S12、S14（及 .sha256 sidecar）
├── src/
│   ├── ai/                    # MLXValueModel、CrossActionValueNet、Board2D、奖励
│   └── game/tetromino.py      # 共享方块定义
├── tetris_mlx/
│   ├── engine.py, battle_engine.py, context.py, rollout.py
│   └── fast_trainer/          # fast trainer、eval_fast、inference、rollout
├── tools/
│   ├── demo_arena_server.py, demo_ui/index.html
│   ├── tournament_battle_fast.py, duel_s14_3ply.py
│   ├── s13_beam3.py, s14_beam3.py, probe_2ply_lookahead.py
│   ├── train_mlx_distill.py, train_board2d_distill.py
│   ├── test_mlx_rollout_semantics.py, test_mlx_device_replay.py
│   └── 当前脚本依赖的 selfplay / probe / 数据处理辅助脚本
└── requirements-mlx.txt       # MLX 演示/推理环境
```

随仓库发布的 5 个 checkpoint：

| 模型 | 文件 | 角色 |
|---|---|---|
| S9 | `checkpoints/ACCEPT_S9_78D_LR1E5_BATTLE_BEST.npz` | 78D MLP 基线 |
| S10 | `checkpoints/ACCEPT_S10_78D_NSTEP4_BATTLE_BEST.npz` | 78D MLP 微调冠军 |
| S11 | `checkpoints/ACCEPT_S11_CROSS78D_DISTILL_BEST.npz` | Cross-Action Value Net 冠军 |
| S12 | `checkpoints/ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST.npz` | 宽版 Cross-Action 冠军；S12_3ply 基座 |
| S14 | `checkpoints/ACCEPT_S14_BOARD2D_CROSS78D_BEST.npz` | Board2D + WP 冠军；当前 1-ply 冠军 |

</details>

<a id="ruleset-roadmap"></a>
## 📜 规则集与路线图

### 规则集

- **棋盘：** 10 列 × 20 行；连续 7-bag 方块序列；启用 Hold 槽。
- **动作：** 硬降落点 `(rotation, x)` + 可选 Hold —— 每个决策 80 个候选落点（当前块 40 + 换入块 40）。
- **当前 Arena/评估器不使用 SRS 踢墙、T-Spin 计分或连击（combo）系统**；方块采用仓库中简化的硬降旋转状态。
- **垃圾行：** 固定延迟 1 回合；每次最多推入 8 行、带单洞列；攻击倍率 2.0；双方同时锁块/消行并进行攻击抵消；先顶出者负（KO）。
- **评估：** 换座对局、决胜局胜率、Wilson 95% CI；平局单独统计，不会静默算作胜场。

### 路线图

- **搜索：** 继续压缩 `S14_3ply` 的成本区间（当前对 S12_3ply 为 0.517–0.541 s/局）至 ≤0.25–0.30 s/局；并在第三个独立 eval seed 上确认 52.98% 的边界优势。
- **规则与评估：** 探索 SRS+ 踢墙与 T-Spin/连击感知的特征与搜索；继续保留严格的 feature parity 检查与 replay 回归测试。
- **性能与可移植性：** 原型验证 Rust bitboard 引擎 + NNUE 推理/训练，以提升吞吐并支持跨平台 CPU 部署；MLX 参考实现继续作为 oracle。
- **消融实验：** S14 数据规模（50k vs 300k）、WP 头开关、epoch 预算；坚持预注册并公开完整结果，不在 eval seed 上调参。

---

*本 README 中的对局画面、图表、模型权重与基准数字均来自随仓库发布的引擎与已验证的仓库结果。本项目为非官方研究项目；Tetris 是 The Tetris Company 的商标。*
