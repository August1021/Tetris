#!/usr/bin/env python3
"""Local visual demo arena for the BattleTetris-MLX models.

The server is deliberately small and read-only with respect to project
artifacts: it only reads checkpoints, reuses the real battle/inference stack,
and serves a single-file browser UI.  It never trains, never writes a
checkpoint or log, and never overwrites an existing file.

Game rules
----------
1v1 play mirrors the official ``BattleArena`` loop used by the tournaments:

* continuous 7-bag stream, one independent ``BattleArena`` per game, the same
  arena RNG seed (20260904) and attack multiplier (2.0);
* both players choose from the same pre-turn snapshot, then lock and clear
  simultaneously, and ``BattleArena.process_step`` handles attack offsetting,
  the one-turn-delayed garbage push (up to 8 rows with one hole column), B2B,
  top-outs and the step limit;
* 1-ply uses the 78D candidate scorer (current track plus swap/hold track);
  cross78d 3-ply uses the S13 ``Beam3Labeler`` (K1=6, K2=3, gamma=1.0);
  S15 adds full-stack Board2D ``S14 [3-ply beam]`` / ``S14 [2-ply beam]``
  (``S14BeamLabeler`, Board2D at every ply, K1=6, K2=3, gamma=1.0);
* ``board2d_cross78d`` players are scored with their full base + spatial tower
  afterstate Q values through the official ``score_tracks`` path.

In addition to the binary/garbage board used by the environment, the arena
keeps a display-only ``color_board``: ``0`` empty, ``1..7`` = I,O,T,S,Z,J,L,
``8`` garbage.  Lock, clear and garbage-push operations are mirrored on this
board so the UI can render actual piece colors; the model never sees the
display augmentation.

Solo mode runs P1 against a neutral, empty dummy seat so the unified 78D
battle features keep their normal shape.  The dummy seat never tops out and
is hidden from the API response.

Device selection
----------------
``--device gpu`` is the default.  If ``/tmp/tetris_gpu_lock.sh``'s lock is
currently held (for example by an S14b training job), the server prints a
clear notice and automatically falls back to CPU instead of competing for
the GPU.  Pass ``--device cpu`` to force CPU up front.

Only Python's standard library, NumPy and the project's existing MLX
environment are used.  No new packages are required.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import queue
import sys
import threading
import time
import traceback
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CHECKPOINT_DIR = ROOT / "checkpoints"
UI_PATH = ROOT / "tools" / "demo_ui" / "index.html"
GPU_LOCK_SCRIPT = Path("/tmp/tetris_gpu_lock.sh")
GPU_LOCK_FILE = Path("/tmp/tetris_gpu.lock")

ROWS = 20
COLS = 10
SLOTS = 40
NEG_INF = -1e30
PIECE_NAMES = ("I", "O", "T", "S", "Z", "J", "L")

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_SEED = 20265001
DEFAULT_MAX_STEPS = 10000
# Mirrors tetris_mlx.fast_trainer.eval_fast.TOURNAMENT_ARENA_SEED.
ARENA_SEED = 20260904
# Official eval chunks are min(max_steps + 100, 10500); a few extra pieces are
# generated only so the final Next preview remains well-defined after the
# official raw-length limit is reached.
RAW_PADDING = 16
MAX_REQUEST_BYTES = 64 * 1024
MAX_STEPS_PER_REQUEST = 100

ARCH_MLP = "mlp78d"
ARCH_CROSS = "cross78d"
ARCH_CROSS_WP = "cross78d_wp"
ARCH_BOARD2D = "board2d_cross78d"
BEAM_ARCHES = (ARCH_CROSS, ARCH_CROSS_WP)
SUPPORTED_ARCHES = (ARCH_MLP, ARCH_CROSS, ARCH_CROSS_WP, ARCH_BOARD2D)

BEAM_K1 = 6
BEAM_K2 = 3
BEAM_GAMMA = 1.0


class ApiError(Exception):
    """An error that should be returned to the browser as JSON."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)


class _ModelLoadError(RuntimeError):
    pass


class _SingleThreadExecutor:
    """Run callables (and therefore all MLX work) on one persistent thread.

    MLX 0.32's compiled/engine objects are tied to the thread that created
    their streams.  ``ThreadingHTTPServer`` dispatches every connection on a
    fresh worker thread, and using a model loaded in one thread from another
    thread can abort the process with "There is no Stream(cpu, 0) in current
    thread."  Keeping catalog validation, model loading, engine use and game
    stepping on one dedicated thread avoids that entirely and also
    serializes all MLX access.
    """

    def __init__(self, name: str) -> None:
        self._tasks: queue.Queue[Any] = queue.Queue()
        self._closed = False
        self._thread = threading.Thread(
            target=self._loop, name=name, daemon=True
        )
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._tasks.get()
            if item is None:
                self._tasks.task_done()
                return
            fn, args, kwargs, result_q = item
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - propagate to caller
                result_q.put((False, None, (exc, traceback.format_exc())))
            else:
                result_q.put((True, result, None))
            finally:
                self._tasks.task_done()

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        if self._closed:
            raise RuntimeError("MLX worker is closed")
        result_q: queue.Queue[Any] = queue.Queue(maxsize=1)
        self._tasks.put((fn, args, kwargs, result_q))
        ok, result, error = result_q.get()
        if ok:
            return result
        exc, tb = error
        try:
            setattr(exc, "_arena_worker_traceback", tb)
        except Exception:
            pass
        raise exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._tasks.put(None)
        self._thread.join(timeout=30.0)


# ---------------------------------------------------------------------------
# Device and checkpoint helpers
# ---------------------------------------------------------------------------


def _gpu_lock_held() -> bool:
    """Return True when the repository's cooperative GPU lock is held.

    ``/tmp/tetris_gpu_lock.sh`` wraps commands with a blocking ``flock`` on
    ``/tmp/tetris_gpu.lock``.  A non-blocking probe tells us whether another
    process currently owns that lock.  Opening with ``a+`` never truncates
    and does not create a new lock file when the script has not been used.
    """

    if not GPU_LOCK_FILE.exists():
        return False
    try:
        with open(GPU_LOCK_FILE, "a+") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            except OSError:
                # A permissions/filesystem error should not be mistaken for a
                # busy lock; let the user's explicit device choice stand.
                return False
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                return False
    except OSError:
        return False


def _configure_mlx_device(requested: str) -> str:
    """Select and report the MLX device; return the effective device name."""

    import mlx.core as mx

    chosen = requested
    if requested == "gpu" and _gpu_lock_held():
        print(
            "[arena] GPU lock is currently held by another job "
            f"({GPU_LOCK_SCRIPT}); falling back to CPU. "
            "Pass --device cpu to skip this probe.",
            file=sys.stderr,
            flush=True,
        )
        chosen = "cpu"
    if chosen == "cpu":
        mx.set_default_device(mx.cpu)
        print("[arena] MLX device: CPU", flush=True)
    else:
        mx.set_default_device(mx.gpu)
        print("[arena] MLX device: GPU", flush=True)
    return chosen


def _file_signature(path: Path) -> tuple[int, int]:
    st = path.stat()
    return int(st.st_mtime_ns), int(st.st_size)


def _load_checkpoint_model(path: Path, arch: str) -> Any:
    """Instantiate the real project model class for one supported archive."""

    if arch == ARCH_MLP:
        from src.ai.mlx_model import MLXValueModel

        return MLXValueModel.from_npz(path, expect_state_size=78)
    if arch in BEAM_ARCHES:
        from src.ai.mlx_cross_model import CrossActionValueNet

        return CrossActionValueNet.from_npz(path)
    if arch == ARCH_BOARD2D:
        from src.ai.board2d_model import Board2DCrossActionValueNet

        # Do not call prewarm_inference()/set_inference_compiled() here: the
        # demo only evaluates a handful of single-match rows, and prewarming
        # all tournament buckets would add many seconds at startup.
        return Board2DCrossActionValueNet.from_npz(path)
    raise _ModelLoadError(f"unsupported architecture {arch!r}")


def _inspect_checkpoint(path: Path) -> str | None:
    """Cheap pre-filter: only 78D-compatible supported architectures.

    Returns the public demo architecture label, or ``None`` for legacy
    checkpoints that cannot be driven by the 78D battle feature path.  File
    corruption still raises and is reported by the catalog scanner.
    """

    with np.load(path, allow_pickle=False) as archive:
        if "weight_0" not in archive.files:
            return None
        if int(archive["weight_0"].shape[0]) != 78:
            return None

    from tetris_mlx.fast_trainer.inference import checkpoint_arch

    raw_arch = checkpoint_arch(path)
    if raw_arch in (None, "mlp", ARCH_MLP):
        return ARCH_MLP
    if raw_arch in SUPPORTED_ARCHES:
        return str(raw_arch)
    return None


def _validate_checkpoint(path: Path, arch: str) -> None:
    """Fully load a checkpoint (and discard it) to prove it is usable."""

    model = _load_checkpoint_model(path, arch)
    del model


def _make_arena_engine(batch_size: int) -> Any:
    """Create an ``MLXBatchEngine`` whose CPU landing rows are correct.

    ``MLXBatchEngine.step_compact`` has a documented CPU fallback limitation:
    its ``landing`` output is all zeros (the GPU fused-kernel path is the
    canonical one).  The 78D counterfactual features depend on ``landing`` and
    the game must lock the chosen piece at the real landing row.  We therefore
    recompute landing rows on the host with ``s13_beam3.drop_landings_numpy``
    whenever the Metal kernel path is inactive.  On GPU the original Metal
    outputs are returned untouched.
    """

    import mlx.core as mx
    from tetris_mlx.engine import MLXBatchEngine
    from tools.s13_beam3 import drop_landings_numpy

    class ArenaBatchEngine(MLXBatchEngine):
        def __init__(self, size: int) -> None:
            super().__init__(size, feature_size=30)
            self._moves_np = np.asarray(self.moves, dtype=np.int32)
            self._offs_np = np.asarray(self._action_offsets, dtype=np.int32)

        def step_compact(self, boards, piece_ids):
            out = super().step_compact(boards, piece_ids)
            if self.use_metal_kernel:
                return out
            features, valid, lines, moves, off, _landing = out
            host_boards = np.asarray(boards, dtype=np.int32)
            host_pieces = np.asarray(piece_ids, dtype=np.int32).reshape(
                (self.batch_size,)
            )
            boards_rep = np.repeat(host_boards, SLOTS, axis=0)
            pieces_rep = np.repeat(host_pieces, SLOTS)
            actions = np.tile(np.arange(SLOTS, dtype=np.int32), self.batch_size)
            landing, _ = drop_landings_numpy(
                boards_rep,
                pieces_rep,
                actions,
                self._moves_np,
                self._offs_np,
            )
            return (
                features,
                valid,
                lines,
                moves,
                off,
                mx.array(landing.reshape(self.batch_size, SLOTS), dtype=mx.int32),
            )

    return ArenaBatchEngine(batch_size)


# ---------------------------------------------------------------------------
# Model catalog and caches
# ---------------------------------------------------------------------------


_CURATED_BASE_LABELS = {
    "ACCEPT_S14_BOARD2D_CROSS78D_BEST": "S14",
    "ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST": "S12 Champion",
    "ACCEPT_S11_CROSS78D_DISTILL_BEST": "S11 [ACCEPT]",
    "ACCEPT_S10_78D_NSTEP4_BATTLE_BEST": "S10 [ACCEPT]",
    "ACCEPT_S9_78D_LR1E5_BATTLE_BEST": "S9 [ACCEPT]",
    "S14_GATE_A2_S777001_final": "S14 Gate A2",
    "S14_GATE_A_S777001_final": "S14 Gate A",
    "ACCEPT_S14_DUAL_TRACK_BEST": "S14 DUAL_TRACK [ACCEPT]",
    "ACCEPT_S14_DUAL_TRACK_BEST_final": "S14 DUAL_TRACK final [ACCEPT]",
    "ACCEPT_S12_TACTICAL_BEST": "S12 Tactical [ACCEPT]",
    "ACCEPT_S13_ANCHORED_TACTICAL_BEST": "S13 Anchored Tactical [ACCEPT]",
    "ACCEPT_S11_GRANDMASTER_BEST": "S11 Grandmaster [ACCEPT]",
    "ACCEPT_S11_GRANDMASTER_BEST_final": "S11 Grandmaster final [ACCEPT]",
}

# The current/previous champions lead, then every other ACCEPT_* checkpoint;
# non-ACCEPT featured checkpoints (S14 Gate runs, S13 WP) follow.
_CHAMPION_ORDER = [
    "ACCEPT_S14_BOARD2D_CROSS78D_BEST",
    "ACCEPT_S12_EXIT_CROSS78D_DISTILL_BEST",
    "ACCEPT_S11_CROSS78D_DISTILL_BEST",
    "ACCEPT_S10_78D_NSTEP4_BATTLE_BEST",
    "ACCEPT_S9_78D_LR1E5_BATTLE_BEST",
]
_FEATURED_ORDER = [
    "S14_GATE_A2_S777001_final",
    "S14_GATE_A_S777001_final",
    "S13_CFGB_WP_S777001_final",
    "S13_CFGA_S777001_final",
]


def _base_label(stem: str) -> str:
    if stem in _CURATED_BASE_LABELS:
        return _CURATED_BASE_LABELS[stem]
    if stem.startswith("ACCEPT_"):
        core = stem[len("ACCEPT_") :]
        return f"{core.replace('_', ' ')} [ACCEPT]"
    return stem.replace("_", " ")


def _stem_sort_key(stem: str) -> tuple[int, int, str]:
    if stem in _CHAMPION_ORDER:
        return (0, _CHAMPION_ORDER.index(stem), stem)
    if stem.startswith("ACCEPT_"):
        return (1, 0, stem)
    if stem in _FEATURED_ORDER:
        return (2, _FEATURED_ORDER.index(stem), stem)
    return (3, 0, stem)


@dataclass(frozen=True)
class ModelEntry:
    id: str
    name: str
    arch: str
    search: str
    base_id: str
    base_name: str

    def public_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "name": self.name,
            "arch": self.arch,
            "search": self.search,
        }


class ModelCatalog:
    """Scan ``checkpoints/*.npz``, validate with the real loaders, and cache.

    Table entries are rebuilt when the directory contents change.  A change
    is detected by checking every file's (mtime_ns, size); unchanged entries
    reuse the previous validation result.  Corrupt or non-loadable archives
    are skipped with a single concise warning per content signature.
    """

    def __init__(self, checkpoint_dir: Path = CHECKPOINT_DIR) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self._lock = threading.RLock()
        self._validated: dict[str, tuple[tuple[int, int], str | None]] = {}
        self._reported: set[tuple[str, tuple[int, int]]] = set()
        self._entries: list[ModelEntry] = []
        self._by_id: dict[str, ModelEntry] = {}

    def _warn_once(self, name: str, sig: tuple[int, int], exc: BaseException) -> None:
        key = (name, sig)
        if key in self._reported:
            return
        self._reported.add(key)
        print(
            f"[arena] skipping checkpoint {name}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )

    def refresh(self) -> list[ModelEntry]:
        with self._lock:
            try:
                paths = sorted(self.checkpoint_dir.glob("*.npz"))
            except OSError as exc:
                print(
                    f"[arena] cannot scan {self.checkpoint_dir}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                self._entries = []
                self._by_id = {}
                return []

            new_validated: dict[str, tuple[tuple[int, int], str | None]] = {}
            architectures: dict[str, str] = {}
            for path in paths:
                name = path.name
                try:
                    sig = _file_signature(path)
                except OSError as exc:
                    self._warn_once(name, (0, 0), exc)
                    continue

                cached = self._validated.get(name)
                if cached is not None and cached[0] == sig:
                    new_validated[name] = cached
                    if cached[1] is not None:
                        architectures[name] = cached[1]
                    continue

                arch: str | None
                try:
                    arch = _inspect_checkpoint(path)
                    if arch is not None:
                        _validate_checkpoint(path, arch)
                        end_sig = _file_signature(path)
                        if end_sig != sig:
                            raise _ModelLoadError(
                                "file changed while it was being validated"
                            )
                except Exception as exc:
                    arch = None
                    self._warn_once(name, sig, exc)

                new_validated[name] = (sig, arch)
                if arch is not None:
                    architectures[name] = arch

            self._validated = new_validated
            entries: list[tuple[tuple[int, int, str], int, ModelEntry]] = []
            for name, arch in architectures.items():
                path = self.checkpoint_dir / name
                stem = path.stem
                base_id = path.relative_to(ROOT).as_posix()
                base_name = _base_label(stem)
                sort_key = _stem_sort_key(stem)
                base_entry = ModelEntry(
                    id=base_id,
                    name=f"{base_name} ({arch})",
                    arch=arch,
                    search="1-ply",
                    base_id=base_id,
                    base_name=base_name,
                )
                entries.append((sort_key, 0, base_entry))
                if arch in BEAM_ARCHES:
                    beam_entry = ModelEntry(
                        id=f"3ply::{base_id}",
                        name=f"{base_name} [3-ply Beam]",
                        arch=arch,
                        search="3-ply",
                        base_id=base_id,
                        base_name=base_name,
                    )
                    entries.append((sort_key, 1, beam_entry))
                elif arch == ARCH_BOARD2D:
                    # S15: full-stack S14 beam search (Board2D at every ply).
                    for depth in (2, 3):
                        beam_entry = ModelEntry(
                            id=f"{depth}ply::{base_id}",
                            name=f"{base_name} [{depth}-ply beam]",
                            arch=arch,
                            search=f"{depth}-ply",
                            base_id=base_id,
                            base_name=base_name,
                        )
                        entries.append((sort_key, 1 if depth == 3 else 2, beam_entry))

            entries.sort(key=lambda row: (row[0], row[1], row[2].id))
            self._entries = [row[2] for row in entries]
            self._by_id = {entry.id: entry for entry in self._entries}
            return list(self._entries)

    def entries(self) -> list[ModelEntry]:
        with self._lock:
            return list(self._entries)

    def get(self, model_id: str) -> ModelEntry | None:
        with self._lock:
            return self._by_id.get(model_id)


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    weights: Any
    arch: str
    state_size: int


@dataclass(frozen=True)
class PlayerPolicy:
    entry: ModelEntry
    loaded: LoadedModel
    beam: Any | None

    @property
    def arch(self) -> str:
        return self.entry.arch

    @property
    def search(self) -> str:
        return self.entry.search

    @property
    def state_name(self) -> str:
        if self.entry.search in ("2-ply", "3-ply"):
            return f"{self.entry.base_name} [{self.entry.search} beam]"
        return self.entry.base_name


class ModelCache:
    """Lazy, signature-aware in-memory cache for models and beam searchers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._base: dict[str, tuple[tuple[int, int], LoadedModel]] = {}
        self._beams: dict[str, tuple[tuple[int, int], Any]] = {}

    def get_base(self, entry: ModelEntry) -> LoadedModel:
        path = ROOT / entry.base_id
        sig = _file_signature(path)
        with self._lock:
            cached = self._base.get(entry.base_id)
            if cached is not None and cached[0] == sig:
                return cached[1]
            model = _load_checkpoint_model(path, entry.arch)
            from tetris_mlx.fast_trainer.inference import (
                load_weights,
                model_state_size,
            )

            weights = load_weights(model)
            loaded = LoadedModel(
                model=model,
                weights=weights,
                arch=entry.arch,
                state_size=int(model_state_size(model)),
            )
            self._base[entry.base_id] = (sig, loaded)
            return loaded

    def get_beam(self, entry: ModelEntry) -> Any:
        if entry.arch not in BEAM_ARCHES and entry.arch != ARCH_BOARD2D:
            raise ApiError(
                400,
                f"beam search is only available for cross78d/cross78d_wp/"
                f"board2d_cross78d models; "
                f"{entry.base_id} is {entry.arch}",
            )
        path = ROOT / entry.base_id
        sig = _file_signature(path)
        with self._lock:
            cached = self._beams.get(entry.id)
            if cached is not None and cached[0] == sig:
                return cached[1]
            if entry.arch == ARCH_BOARD2D:
                # S15 full-stack S14 beam: Board2D scores root, layer 2, layer 3.
                from tools.s14_beam3 import S14BeamLabeler

                loaded = self.get_base(entry)
                depth = 2 if entry.search == "2-ply" else 3
                labeler = S14BeamLabeler(
                    board2d_model=loaded.model,
                    k1=BEAM_K1,
                    k2=BEAM_K2,
                    gamma=BEAM_GAMMA,
                    label_k=6,
                    max_states=1,
                    depth=depth,
                    compile_model=False,
                    prewarm=False,
                )
            else:
                from tools.s13_beam3 import Beam3Labeler

                labeler = Beam3Labeler(
                    str(path),
                    k1=BEAM_K1,
                    k2=BEAM_K2,
                    gamma=BEAM_GAMMA,
                    label_k=6,
                    max_states=1,
                )
            # CPU fallback engines need the corrected landing rows too.
            if not getattr(labeler.engine2, "use_metal_kernel", False):
                labeler.engine2 = _make_arena_engine(labeler.engine2.batch_size)
                labeler.moves_np = labeler.engine2._moves_np
                labeler.off_np = labeler.engine2._offs_np
            if not getattr(labeler.engine3, "use_metal_kernel", False):
                labeler.engine3 = _make_arena_engine(labeler.engine3.batch_size)
            self._beams[entry.id] = (sig, labeler)
            return labeler

    def policy(self, entry: ModelEntry) -> PlayerPolicy:
        loaded = self.get_base(entry)
        beam = self.get_beam(entry) if entry.search in ("2-ply", "3-ply") else None
        return PlayerPolicy(entry=entry, loaded=loaded, beam=beam)


# ---------------------------------------------------------------------------
# Color display mirror
# ---------------------------------------------------------------------------


def _lock_color_board(
    color_board: np.ndarray,
    piece: int,
    action: int,
    landing: int,
    moves_np: np.ndarray,
    off_np: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Place one colored piece, clear full rows and compact, like the engine."""

    out = np.array(color_board, dtype=np.int32, copy=True)
    offsets = off_np[int(piece), int(action)]
    x = int(moves_np[int(piece), int(action), 1])
    rows = int(landing) + offsets[:, 0]
    cols = x + offsets[:, 1]
    out[rows, cols] = int(piece) + 1

    full = np.all(out > 0, axis=1)
    lines = int(full.sum())
    if lines:
        keep = out[~full]
        cleared = np.zeros_like(out)
        if keep.shape[0]:
            cleared[ROWS - keep.shape[0] :] = keep
        out = cleared
    return out, lines


def _garbage_push_color_board(
    color_board: np.ndarray, push: int, hole_col: int
) -> np.ndarray:
    """Mirror BattleArena's push: shift up, append garbage rows with one hole."""

    out = np.zeros_like(color_board)
    if push <= 0:
        return np.array(color_board, dtype=np.int32, copy=True)
    out[:-push] = color_board[push:]
    out[-push:, :] = 8
    out[-push:, int(hole_col)] = 0
    return out


# ---------------------------------------------------------------------------
# One game
# ---------------------------------------------------------------------------


class ArenaGame:
    """A single incremental solo or 1v1 game backed by the official rules."""

    def __init__(
        self,
        *,
        mode: str,
        seed: int,
        policies: Sequence[PlayerPolicy],
        engine: Any,
        max_steps: int,
    ) -> None:
        from tetris_mlx.battle_engine import BattleArena
        from tetris_mlx.context import compute_lookahead_context
        from tools.train_mlx_probe import SevenBagStream

        self.mode = mode
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self.policies: list[PlayerPolicy | None] = [policies[0]]
        if mode == "pk":
            self.policies.append(policies[1])
        else:
            self.policies.append(None)
        self.engine = engine

        self.raw_limit = min(self.max_steps + 100, 10500)
        raw_full = SevenBagStream(np.random.default_rng(self.seed), 1).next(
            self.raw_limit + RAW_PADDING
        )[:, 0]
        self.raw = np.asarray(raw_full, dtype=np.int32)
        self.ctx = np.asarray(
            compute_lookahead_context(
                self.raw[: self.raw_limit, None], steps=self.raw_limit - 10
            )[:, 0, :],
            dtype=np.float32,
        )
        self.arena = BattleArena(
            batch_size=2,
            attack_multiplier=2.0,
            max_steps=self.max_steps,
            rng=np.random.default_rng(ARENA_SEED),
        )
        self.arena.reset_pair(0, reset_stats=True)

        self.moves_np = np.asarray(engine.moves, dtype=np.int32)
        self.off_np = np.asarray(engine._action_offsets, dtype=np.int32)

        self.boards = np.zeros((2, ROWS, COLS), dtype=np.int32)
        self.color_boards = np.zeros((2, ROWS, COLS), dtype=np.int32)
        self.holds: list[int | None] = [None, None]
        self.can_hold: list[bool] = [True, True]
        self.ptrs: list[int] = [0, 0]
        self.final_tops = np.zeros(2, dtype=bool)

        self.step_count = 0
        self.done = False
        self.winner: str | None = None
        self.stats: list[dict[str, Any]] = [
            {
                "pieces": 0,
                "lines": 0,
                "attack": 0,
                "last_clear": 0,
                "last_attack": 0,
                "q_value": 0.0,
                "latency_ms": 0.0,
            }
            for _ in range(2)
        ]

    # -- helpers ---------------------------------------------------------

    @property
    def active_envs(self) -> tuple[int, ...]:
        return (0, 1) if self.mode == "pk" else (0,)

    def _can_step(self) -> bool:
        if self.done or self.step_count >= self.max_steps:
            return False
        limit = self.raw_limit - 5
        return all(int(self.ptrs[e]) < limit for e in self.active_envs)

    def _finish_without_action(self) -> None:
        """Finish on raw-stream exhaustion, mirroring the official runner."""

        self.done = True
        self.winner = "done" if self.mode == "solo" else "draw"

    def _next_names(self, env: int, count: int = 5) -> list[str]:
        start = int(self.ptrs[env]) + 1
        values = self.raw[start : start + count]
        names = [PIECE_NAMES[int(v)] for v in values]
        # The raw buffer is padded so this should never trigger, but keep the
        # response shape stable even for unusual max_steps values.
        while len(names) < count:
            names.append(PIECE_NAMES[0])
        return names[:count]

    def _player_payload(self, env: int) -> dict[str, Any]:
        policy = self.policies[env]
        assert policy is not None
        stats = self.stats[env]
        q = float(stats["q_value"])
        if not np.isfinite(q):
            q = 0.0
        lat = float(stats["latency_ms"])
        if not np.isfinite(lat):
            lat = 0.0
        hold = self.holds[env]
        return {
            "name": policy.state_name,
            "arch": policy.arch,
            "search": policy.search,
            "board": self.color_boards[env].astype(int).tolist(),
            "hold": PIECE_NAMES[int(hold)] if hold is not None else None,
            "next": self._next_names(env),
            "pending_garbage": int(self.arena.pending_garbage[env]),
            "lines": int(stats["lines"]),
            "attack": int(stats["attack"]),
            "pieces": int(stats["pieces"]),
            "last_clear": int(stats["last_clear"]),
            "last_attack": int(stats["last_attack"]),
            "q_value": round(q, 4),
            "latency_ms": round(lat, 3),
            "alive": bool(not self.final_tops[env]),
        }

    def state(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "seed": self.seed,
            "step": int(self.step_count),
            "done": bool(self.done),
            "winner": self.winner,
            "p1": self._player_payload(0),
            "p2": self._player_payload(1) if self.mode == "pk" else None,
        }

    # -- one turn --------------------------------------------------------

    def _advance_one(self) -> None:
        import mlx.core as mx

        from tetris_mlx.fast_trainer.features import TrackInputs, build_eval_states
        from tetris_mlx.fast_trainer.inference import score_tracks
        from tools.probe_2ply_lookahead import (
            encode_hold_onehot_batch,
            hold_transition,
            lock_and_clear_boards,
            rank_first_actions,
        )

        self.step_count += 1
        active = np.array([True, self.mode == "pk"], dtype=bool)
        env_ids = self.active_envs
        boards_in = self.boards.copy()

        p_curr = np.zeros(2, dtype=np.int32)
        p_next = np.zeros(2, dtype=np.int32)
        p_swap = np.zeros(2, dtype=np.int32)
        ctx_curr = np.zeros((2, 24), dtype=np.float32)
        ctx_swap = np.zeros((2, 24), dtype=np.float32)
        hold_curr: list[int | None] = [None, None]
        hold_swap_codes = np.zeros(2, dtype=np.int32)
        can_hold_arr = np.zeros(2, dtype=bool)
        for env in env_ids:
            ptr = int(self.ptrs[env])
            pc = int(self.raw[ptr])
            pn = int(self.raw[ptr + 1])
            hold = self.holds[env]
            p_curr[env] = pc
            p_next[env] = pn
            p_swap[env] = pn if hold is None else int(hold)
            if ptr < len(self.ctx):
                ctx_curr[env] = self.ctx[ptr]
            if hold is None:
                if ptr + 1 < len(self.ctx):
                    ctx_swap[env] = self.ctx[ptr + 1]
            else:
                ctx_swap[env] = ctx_curr[env]
            hold_curr[env] = hold
            hold_swap_codes[env] = pc
            can_hold_arr[env] = bool(self.can_hold[env])

        hold_curr_vec = encode_hold_onehot_batch(hold_curr)
        hold_swap_vec = encode_hold_onehot_batch(hold_swap_codes.tolist())
        if self.mode == "solo":
            # A solo opponent is a neutral dummy.  Incoming attacks generated
            # by P1 would otherwise accumulate on the dummy and eventually
            # top it out, which would make BattleArena end/reset the pair and
            # silently wipe P1's pending/B2B state mid-run.  Clear the dummy's
            # queue before reading features (and again after process_step).
            self.arena.pending_garbage[1] = 0
            self.arena.b2b[1] = False
        pending = np.asarray(self.arena.pending_garbage, dtype=np.int32).copy()
        b2b = np.asarray(self.arena.b2b, dtype=bool).copy()
        attacks = np.asarray(self.arena.attacks_sent, dtype=np.int32).copy()

        boards_mx = mx.array(boards_in, dtype=mx.int32)
        p_curr_mx = mx.array(p_curr, dtype=mx.int32)
        p_swap_mx = mx.array(p_swap, dtype=mx.int32)
        f_curr, v_curr_raw, l_curr, _m1, _o1, land_curr = self.engine.step_compact(
            boards_mx, p_curr_mx
        )
        f_swap, v_swap_raw, l_swap, _m2, _o2, land_swap = self.engine.step_compact(
            boards_mx, p_swap_mx
        )
        land_curr_np = np.asarray(land_curr, dtype=np.int32)
        land_swap_np = np.asarray(land_swap, dtype=np.int32)

        active_mx = mx.array(active)
        can_hold_mx = mx.array(can_hold_arr)
        v_curr = v_curr_raw & active_mx[:, None]
        v_swap = v_swap_raw & active_mx[:, None] & can_hold_mx[:, None]
        valid = mx.stack([v_curr, v_swap], axis=0)

        curr_track = TrackInputs(
            state_size=78,
            boards=boards_mx,
            board_feat=f_curr,
            valid=v_curr,
            lines=l_curr,
            landing=land_curr,
            ctx=mx.array(ctx_curr),
            hold_onehot=mx.array(hold_curr_vec),
            pending_garbage=pending,
            b2b=b2b,
            attacks_sent=attacks,
            attack_multiplier=2.0,
        )
        swap_track = TrackInputs(
            state_size=78,
            boards=boards_mx,
            board_feat=f_swap,
            valid=v_swap,
            lines=l_swap,
            landing=land_swap,
            ctx=mx.array(ctx_swap),
            hold_onehot=mx.array(hold_swap_vec),
            pending_garbage=pending,
            b2b=b2b,
            attacks_sent=attacks,
            attack_multiplier=2.0,
        )
        state_curr = build_eval_states(curr_track)
        state_swap = build_eval_states(swap_track)
        states = mx.stack([state_curr, state_swap], axis=0)
        valid_np = np.asarray(valid, dtype=bool)

        active_policies = [self.policies[e] for e in env_ids]
        assert all(p is not None for p in active_policies)
        needs_afterstates = any(
            p.loaded.arch == ARCH_BOARD2D for p in active_policies if p is not None
        )
        afterstates = None
        if needs_afterstates:
            from src.ai.board2d_features import compute_packed_afterstates_80

            afterstates = compute_packed_afterstates_80(
                boards_in,
                p_curr,
                p_swap,
                land_curr_np,
                land_swap_np,
                valid_np[0],
                valid_np[1],
                self.moves_np,
                self.off_np,
                t_first=True,
            )

        choices: dict[int, dict[str, Any]] = {}
        states_np: np.ndarray | None = None
        for env in env_ids:
            policy = self.policies[env]
            assert policy is not None
            env_mask = np.zeros(2, dtype=bool)
            env_mask[env] = True
            t0 = time.perf_counter()
            values = score_tracks(
                states,
                valid,
                policy.loaded.weights,
                env_mask,
                mode="reference",
                afterstates=afterstates,
            )
            mx.eval(values)
            vals_np = np.asarray(values, dtype=np.float32)
            root_values_env = vals_np[:, env, :]
            root_valid_env = valid_np[:, env, :]

            ranked = rank_first_actions(root_values_env, root_valid_env, 1)
            if ranked:
                first_q, first_track, first_action = ranked[0]
            else:
                first_q, first_track, first_action = 0.0, 0, 0

            track = int(first_track)
            action = int(first_action)
            q_value = float(first_q)

            if policy.search in ("2-ply", "3-ply") and policy.beam is not None:
                if states_np is None:
                    states_np = np.asarray(states, dtype=np.float32)
                ptr = int(self.ptrs[env])
                pieces = np.zeros((1, 4), dtype=np.int32)
                ctx_levels = np.zeros((1, 4, 24), dtype=np.float32)
                for d in range(4):
                    pos = ptr + d
                    if pos < len(self.raw):
                        pieces[0, d] = int(self.raw[pos])
                    if 0 <= pos < len(self.ctx):
                        ctx_levels[0, d] = self.ctx[pos]
                opp = 1 - env
                snapshot = {
                    "boards": boards_in[env : env + 1],
                    "hold": np.asarray(
                        [-1 if self.holds[env] is None else int(self.holds[env])],
                        dtype=np.int32,
                    ),
                    "can_hold": np.asarray([bool(self.can_hold[env])], dtype=bool),
                    "pending": np.asarray([pending[env]], dtype=np.int32),
                    "b2b": np.asarray([b2b[env]], dtype=bool),
                    "attacks_sent": np.asarray([attacks[env]], dtype=np.int32),
                    "opp_boards": boards_in[opp : opp + 1],
                    "opp_pending": np.asarray([pending[opp]], dtype=np.int32),
                    "opp_b2b": np.asarray([b2b[opp]], dtype=bool),
                    "opp_attacks": np.asarray([attacks[opp]], dtype=np.int32),
                    "pieces": pieces,
                    "ctx_levels": ctx_levels,
                }
                root_states = states_np[:, env, :, :].reshape(1, 2 * SLOTS, 78)
                root_valid = root_valid_env.reshape(1, 2 * SLOTS)
                root_landing = np.stack(
                    [land_curr_np[env], land_swap_np[env]], axis=0
                ).reshape(1, 2 * SLOTS)
                root_values = root_values_env.reshape(1, 2 * SLOTS)
                labels = policy.beam.label_states(
                    snapshot,
                    root_states,
                    root_valid,
                    root_landing,
                    root_values,
                )
                actor = int(np.asarray(labels["actor_choice"]).reshape(-1)[0])
                root_scores = np.asarray(labels["root_scores"], dtype=np.float32)[0]
                if 0 <= actor < 2 * SLOTS:
                    cand_track, cand_action = divmod(actor, SLOTS)
                    if bool(root_valid_env[cand_track, cand_action]):
                        track, action = int(cand_track), int(cand_action)
                        beam_q = float(root_scores[actor])
                        q_value = beam_q if np.isfinite(beam_q) else q_value

            valid_choice = bool(root_valid_env[track, action])
            if not valid_choice:
                # No legal placement (or no valid beam/fallback choice):
                # choose slot 0 just like the official invalid-pick fallback.
                track, action = 0, 0
            latency_ms = (time.perf_counter() - t0) * 1000.0
            choices[env] = {
                "track": track,
                "action": action,
                "valid": valid_choice,
                "q": q_value,
                "latency_ms": latency_ms,
            }
            self.stats[env]["q_value"] = q_value
            self.stats[env]["latency_ms"] = latency_ms

        # Advance each side's hold state, piece pointer and stats.
        for env in env_ids:
            choice = choices[env]
            use_hold = int(choice["track"]) == 1
            new_hold, new_can_hold, advance = hold_transition(
                self.holds[env],
                bool(self.can_hold[env]),
                use_hold,
                int(p_curr[env]),
            )
            self.holds[env] = new_hold
            self.can_hold[env] = new_can_hold
            self.ptrs[env] += 1 + int(advance)
            self.stats[env]["pieces"] += 1

        # Lock + clear both chosen pieces on the model board and the color
        # mirror before BattleArena applies attacks and delayed garbage.
        next_boards = boards_in.copy()
        colors_after_lock = self.color_boards.copy()
        lines = np.zeros(2, dtype=np.int32)
        tops = np.zeros(2, dtype=bool)
        for env in env_ids:
            choice = choices[env]
            track = int(choice["track"])
            action = int(choice["action"])
            if not choice["valid"]:
                tops[env] = True
                continue
            piece = int(p_curr[env]) if track == 0 else int(p_swap[env])
            landing = int(
                (land_curr_np if track == 0 else land_swap_np)[env, action]
            )
            locked_board, cleared = lock_and_clear_boards(
                boards_in[env : env + 1],
                np.asarray([piece], dtype=np.int32),
                np.asarray([action], dtype=np.int32),
                np.asarray([landing], dtype=np.int32),
                self.moves_np,
                self.off_np,
            )
            next_boards[env] = locked_board[0]
            lines[env] = int(cleared[0])
            color_board, color_lines = _lock_color_board(
                self.color_boards[env],
                piece,
                action,
                landing,
                self.moves_np,
                self.off_np,
            )
            if color_lines != int(cleared[0]):
                raise RuntimeError(
                    "internal color-mirror mismatch: cleared rows differ from "
                    f"the model board for env {env} (color={color_lines}, "
                    f"model={int(cleared[0])})"
                )
            colors_after_lock[env] = color_board

        all_clears = np.zeros(2, dtype=bool)
        for env in env_ids:
            all_clears[env] = bool(lines[env] > 0 and not np.any(next_boards[env]))

        pre_pending = np.asarray(self.arena.pending_garbage, dtype=np.int32).copy()
        pre_hole = np.asarray(self.arena.pending_hole_col, dtype=np.int32).copy()
        pre_arena_tops = tops.copy()

        # Mirror the deterministic garbage push on the color board.  The arena
        # pushes only when the player did not top out and cleared no rows.
        colors_next = colors_after_lock.copy()
        for env in env_ids:
            if pre_arena_tops[env] or lines[env] > 0 or pre_pending[env] <= 0:
                continue
            push = min(int(pre_pending[env]), 8)
            if np.any(next_boards[env, :push] > 0):
                # The push itself tops the player out; the arena leaves the
                # board unchanged in this case.
                continue
            colors_next[env] = _garbage_push_color_board(
                colors_after_lock[env], push, int(pre_hole[env])
            )

        updated, attacks_step, _dredged, _dones, _rewards = self.arena.process_step(
            next_boards, lines, all_clears, tops
        )
        attacks_step = np.asarray(attacks_step, dtype=np.int32)
        if self.mode == "solo":
            # Keep the dummy seat alive and neutral; see the pre-step comment.
            self.arena.pending_garbage[1] = 0
            self.arena.b2b[1] = False

        for env in env_ids:
            expected_occ = np.asarray(updated[env]) > 0
            actual_occ = colors_next[env] > 0
            if not np.array_equal(expected_occ, actual_occ):
                raise RuntimeError(
                    f"internal color-mirror desync for env {env} at step "
                    f"{self.step_count}"
                )

        self.boards = np.asarray(updated, dtype=np.int32).copy()
        self.color_boards = colors_next.astype(np.int32, copy=True)
        self.final_tops = tops.copy()
        for env in env_ids:
            stats = self.stats[env]
            stats["lines"] += int(lines[env])
            stats["attack"] += int(attacks_step[env])
            stats["last_clear"] = int(lines[env])
            stats["last_attack"] = int(attacks_step[env])

        elapsed = self.step_count >= self.max_steps
        if self.mode == "solo":
            if bool(tops[0]) or elapsed:
                self.done = True
                self.winner = "done"
        else:
            dead1 = bool(tops[0])
            dead2 = bool(tops[1])
            if dead1 or dead2 or elapsed:
                self.done = True
                if dead1 and dead2:
                    self.winner = "draw"
                elif dead1:
                    self.winner = "p2"
                elif dead2:
                    self.winner = "p1"
                else:
                    self.winner = "draw"

    def step(self, steps: int) -> dict[str, Any]:
        for _ in range(int(steps)):
            if self.done:
                break
            if not self._can_step():
                self._finish_without_action()
                break
            self._advance_one()
        return self.state()


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


def _coerce_int(value: Any, name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ApiError(400, f"{name} must be an integer")
    if isinstance(value, int):
        out = value
    elif isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        out = int(value.strip())
    else:
        raise ApiError(400, f"{name} must be an integer")
    if out < minimum or out > maximum:
        raise ApiError(400, f"{name} must be between {minimum} and {maximum}")
    return int(out)


class DemoArenaService:
    """Stateful game service shared by all HTTP request threads."""

    def __init__(
        self,
        *,
        device: str = "cpu",
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> None:
        if int(max_steps) < 1:
            raise ValueError("max_steps must be >= 1")
        self.requested_device = str(device)
        self.max_steps = int(max_steps)
        self._lock = threading.RLock()
        self._worker = _SingleThreadExecutor("demo-arena-mlx")
        try:
            self._worker.submit(self._initialize_worker)
        except BaseException:
            self._worker.close()
            raise

    def _initialize_worker(self) -> None:
        """Create all MLX-owned objects on the dedicated worker thread."""

        self.device = _configure_mlx_device(self.requested_device)
        self.catalog = ModelCatalog()
        self.cache = ModelCache()
        entries = self.catalog.refresh()
        print(
            f"[arena] checkpoint catalog: {len(entries)} selectable options "
            f"({sum(1 for e in entries if e.search == '3-ply')} 3-ply Beam, "
            f"{sum(1 for e in entries if e.search == '2-ply')} 2-ply Beam)",
            flush=True,
        )
        self.engine = _make_arena_engine(2)
        self._game: ArenaGame | None = None
        self._series = {"p1": 0, "p2": 0, "draw": 0}
        self._series_key: tuple[Any, ...] | None = None

    def close(self) -> None:
        self._worker.close()

    # -- catalog ---------------------------------------------------------

    def list_models(self) -> list[dict[str, str]]:
        return self._worker.submit(self._list_models_impl)

    def _list_models_impl(self) -> list[dict[str, str]]:
        with self._lock:
            entries = self.catalog.refresh()
            return [entry.public_dict() for entry in entries]

    def _resolve_entry(self, value: Any, role: str) -> ModelEntry:
        if not isinstance(value, str) or not value.strip():
            raise ApiError(400, f"{role} must be a non-empty model id")
        model_id = value.strip()
        entry = self.catalog.get(model_id)
        if entry is None:
            self.catalog.refresh()
            entry = self.catalog.get(model_id)
        if entry is None:
            raise ApiError(
                400,
                f"unknown {role} model id {model_id!r}; "
                "fetch GET /api/models for the current list",
            )
        return entry

    # -- response --------------------------------------------------------

    def _with_series(self, state: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": state["mode"],
            "seed": state["seed"],
            "step": state["step"],
            "done": state["done"],
            "winner": state["winner"],
            "series": dict(self._series),
            "p1": state["p1"],
            "p2": state["p2"],
        }
        return out

    def _record_series(self, game: ArenaGame) -> None:
        if game.mode == "solo":
            # The solo result panel is hidden; count a completed run as P1's
            # series result so the shared schema remains meaningful.
            self._series["p1"] += 1
            return
        if game.winner == "p1":
            self._series["p1"] += 1
        elif game.winner == "p2":
            self._series["p2"] += 1
        else:
            self._series["draw"] += 1

    # -- actions ---------------------------------------------------------

    def start(self, payload: Any) -> dict[str, Any]:
        return self._worker.submit(self._start_impl, payload)

    def _start_impl(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ApiError(400, "request body must be a JSON object")
        raw_mode = payload.get("mode", "pk")
        if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in (
            "solo",
            "pk",
        ):
            raise ApiError(400, "mode must be 'solo' or 'pk'")
        mode = raw_mode.strip().lower()
        seed = _coerce_int(
            payload.get("seed", DEFAULT_SEED),
            "seed",
            minimum=0,
            maximum=2**63 - 1,
        )

        with self._lock:
            p1_entry = self._resolve_entry(payload.get("p1"), "p1")
            p2_entry: ModelEntry | None = None
            if mode == "pk":
                p2_entry = self._resolve_entry(payload.get("p2"), "p2")

            try:
                p1_policy = self.cache.policy(p1_entry)
                policies = [p1_policy]
                if p2_entry is not None:
                    policies.append(self.cache.policy(p2_entry))
                game = ArenaGame(
                    mode=mode,
                    seed=seed,
                    policies=policies,
                    engine=self.engine,
                    max_steps=self.max_steps,
                )
            except ApiError:
                raise
            except Exception as exc:
                traceback.print_exc()
                raise ApiError(
                    500,
                    f"failed to initialize game: {type(exc).__name__}: {exc}",
                ) from exc

            series_key = (
                mode,
                p1_entry.id,
                p2_entry.id if p2_entry is not None else None,
                seed,
            )
            if series_key != self._series_key:
                self._series = {"p1": 0, "p2": 0, "draw": 0}
                self._series_key = series_key
            self._game = game
            return self._with_series(game.state())

    def step(self, payload: Any) -> dict[str, Any]:
        return self._worker.submit(self._step_impl, payload)

    def _step_impl(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ApiError(400, "request body must be a JSON object")
        steps = _coerce_int(
            payload.get("steps", 1),
            "steps",
            minimum=1,
            maximum=MAX_STEPS_PER_REQUEST,
        )
        with self._lock:
            game = self._game
            if game is None:
                raise ApiError(409, "no active game; call POST /api/start first")
            was_done = game.done
            state = game.step(steps)
            if not was_done and game.done:
                self._record_series(game)
                state = game.state()
            return self._with_series(state)


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


class ArenaHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_handler(service: DemoArenaService):
    class ArenaHandler(BaseHTTPRequestHandler):
        server_version = "TetrisDemoArena/1.0"
        protocol_version = "HTTP/1.1"

        # -- output helpers ---------------------------------------------

        def _send_bytes(
            self,
            status: int,
            data: bytes,
            content_type: str,
            *,
            cache_control: str = "no-store",
        ) -> None:
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(
                payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def _send_error_json(self, status: int, message: str) -> None:
            self._send_json(int(status), {"error": str(message)})

        def _read_json(self) -> Any:
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                raise ApiError(400, "Content-Length is required")
            try:
                length = int(raw_length)
            except (TypeError, ValueError) as exc:
                raise ApiError(400, "invalid Content-Length") from exc
            if length <= 0:
                raise ApiError(400, "request body must be a JSON object")
            if length > MAX_REQUEST_BYTES:
                raise ApiError(413, "request body is too large")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ApiError(400, "incomplete request body")
            try:
                return json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ApiError(400, f"invalid JSON body: {exc}") from exc

        # -- HTTP methods ----------------------------------------------

        def do_GET(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                try:
                    data = UI_PATH.read_bytes()
                except OSError as exc:
                    self._send_error_json(
                        500,
                        f"cannot read UI file {UI_PATH}: {type(exc).__name__}: {exc}",
                    )
                    return
                self._send_bytes(200, data, "text/html; charset=utf-8")
                return
            if path == "/api/models":
                try:
                    models = service.list_models()
                except ApiError as exc:
                    self._send_error_json(exc.status, exc.message)
                    return
                except Exception as exc:
                    worker_tb = getattr(exc, "_arena_worker_traceback", None)
                    if worker_tb:
                        sys.stderr.write(worker_tb)
                        sys.stderr.flush()
                    else:
                        traceback.print_exc()
                    self._send_error_json(
                        500, f"failed to scan models: {type(exc).__name__}: {exc}"
                    )
                    return
                self._send_json(200, {"models": models})
                return
            if path == "/favicon.ico":
                self._send_bytes(204, b"", "image/x-icon")
                return
            self._send_error_json(404, f"not found: {path}")

        def do_POST(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            if path not in ("/api/start", "/api/step"):
                self._send_error_json(404, f"not found: {path}")
                return
            try:
                payload = self._read_json()
                if path == "/api/start":
                    state = service.start(payload)
                else:
                    state = service.step(payload)
            except ApiError as exc:
                self._send_error_json(exc.status, exc.message)
                return
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                worker_tb = getattr(exc, "_arena_worker_traceback", None)
                if worker_tb:
                    sys.stderr.write(worker_tb)
                    sys.stderr.flush()
                else:
                    traceback.print_exc()
                self._send_error_json(
                    500, f"internal error: {type(exc).__name__}: {exc}"
                )
                return
            self._send_json(200, state)

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(
                f"[arena-http] {self.address_string()} - {fmt % args}\n"
            )
            sys.stderr.flush()

    return ArenaHandler


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "BattleTetris-MLX visual demo arena (solo + 1v1 PK) using the real "
            "project inference stack."
        )
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument(
        "--device",
        choices=("gpu", "cpu"),
        default="gpu",
        help="MLX device (default: gpu; falls back to cpu if the training GPU lock is held)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help=f"maximum turns per game (default: {DEFAULT_MAX_STEPS})",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        dest="open_browser",
        help="open the arena URL in the default browser after binding",
    )
    args = parser.parse_args(argv)
    if not (1 <= int(args.port) <= 65535):
        parser.error("--port must be between 1 and 65535")
    if int(args.max_steps) < 1:
        parser.error("--max-steps must be >= 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        service = DemoArenaService(device=args.device, max_steps=args.max_steps)
    except Exception as exc:
        print(
            f"[arena] startup failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    try:
        server = ArenaHTTPServer((args.host, int(args.port)), _make_handler(service))
    except OSError as exc:
        print(
            f"[arena] cannot bind http://{args.host}:{args.port}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        service.close()
        return 1

    url = f"http://{args.host}:{int(args.port)}"
    print(f"[arena] serving {url}  (Ctrl+C to stop)", flush=True)
    if args.open_browser:
        try:
            webbrowser.open(url, new=2)
        except Exception as exc:  # pragma: no cover - platform browser edge
            print(
                f"[arena] could not open a browser automatically: {exc}",
                file=sys.stderr,
                flush=True,
            )
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n[arena] stopping...", flush=True)
    finally:
        server.server_close()
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
