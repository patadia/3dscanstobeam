"""Stage 2a backend: Point Transformer v3 (PTv3, Sonata, Concerto, Utonia) inference."""

from __future__ import annotations

import contextlib
import logging
import os
import time
from collections import deque
from typing import TYPE_CHECKING, Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
from scipy.spatial import cKDTree

from scan2bim.config import SemanticsConfig
from scan2bim.progress import coerce_progress_reporter
from scan2bim.schemas import PointCloudBatch
from scan2bim.semantics.common import (
    compute_class_histogram,
    ensure_branch_a_normals,
    generate_xy_tiles,
)
from scan2bim.semantics.registry import ModelSpec, get_model_spec
from scan2bim.semantics.taxonomy import (
    NUM_CANONICAL_CLASSES,
    SCANNET20_CLASS_NAMES,
    map_raw_probs_to_canonical,
    recover_ceiling_from_geometry,
)

if TYPE_CHECKING:
    from scan2bim.semantics.s3dis_infer import InferenceResult

logger = logging.getLogger(__name__)

MAX_PTV3_POINTS_PER_PASS = 380_000
MAX_VRAM_BYTES = int(4.5 * (1024**3))
_MIN_OOM_RETRY_POINTS = 16

# Empirical safe point budgets per forward pass at 4.50 GB VRAM on SM 7.5+ CUDA.
_PRESET_MAX_POINTS_45GB: dict[str, int] = {
    "ptv3_scannet": 380_000,
    "ptv3": 380_000,
    "sonata": 340_000,
    "sonata_small": 380_000,
    "concerto": 340_000,
    "concerto_large": 200_000,
    "concerto_siglip": 340_000,
    "concerto_origin": 340_000,
    "utonia": 36_000,
    "utonia_small": 80_000,
    "utonia_tiny": 160_000,
}


def _resolve_ptv3_device(device: str | None) -> torch.device:
    dev_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch_device = torch.device(dev_str)
    if torch_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device {dev_str!r}, but CUDA is not available.")
        if torch_device.index is None:
            torch_device = torch.device("cuda", torch.cuda.current_device())
    return torch_device


def _effective_ptv3_limits(
    preset: str,
    cfg: SemanticsConfig,
    is_cuda: bool,
) -> tuple[int, int]:
    """Return `(max_points_per_pass, max_tiles_per_batch)` scaled safely for VRAM budget."""
    if not is_cuda:
        return int(cfg.ptv3_max_points_per_pass), int(cfg.ptv3_batch_max_tiles)

    base_cap = _PRESET_MAX_POINTS_45GB.get(preset, int(cfg.ptv3_max_points_per_pass))
    vram_scale = max(0.25, float(cfg.max_vram_gb) / 4.5)
    scaled_cap = max(_MIN_OOM_RETRY_POINTS, int(base_cap * vram_scale))
    effective_pts = min(int(cfg.ptv3_max_points_per_pass), scaled_cap)
    # RoPE attention (utonia) pads patches across collated clouds; run 1 spatial chunk at a time.
    effective_batch = 1 if preset.startswith("utonia") else int(cfg.ptv3_batch_max_tiles)
    return effective_pts, max(1, effective_batch)


def _split_points_spatially(
    xyz: np.ndarray,
    indices: np.ndarray,
    max_points: int,
) -> list[np.ndarray]:
    """Split dense tiles deterministically along the widest XY axis to keep locality."""
    if len(indices) <= max_points:
        return [indices]

    pts_xy = xyz[indices, :2]
    span_xy = pts_xy.max(axis=0) - pts_xy.min(axis=0)
    axis = int(np.argmax(span_xy))
    coord = pts_xy[:, axis]
    med = float(np.median(coord))
    left_mask = coord <= med
    # Fallback to index midpoint if duplicate coordinates prevent shrinking one half.
    if left_mask.all() or (~left_mask).all():
        mid = len(indices) // 2
        order = np.argsort(coord, kind="mergesort")
        left_idx = indices[order[:mid]]
        right_idx = indices[order[mid:]]
    else:
        left_idx = indices[left_mask]
        right_idx = indices[~left_mask]

    return _split_points_spatially(xyz, left_idx, max_points) + _split_points_spatially(
        xyz, right_idx, max_points
    )


def _pack_tile_batches(
    chunks: list[np.ndarray],
    max_points_per_pass: int,
    max_tiles_per_batch: int,
) -> list[list[np.ndarray]]:
    """Group chunks into multi-tile batches up to per-pass point and tile budgets."""
    if max_tiles_per_batch <= 1:
        return [[c] for c in chunks]

    batches: list[list[np.ndarray]] = []
    cur_batch: list[np.ndarray] = []
    cur_pts = 0
    for chunk in chunks:
        c_pts = len(chunk)
        if cur_batch and (
            cur_pts + c_pts > max_points_per_pass or len(cur_batch) >= max_tiles_per_batch
        ):
            batches.append(cur_batch)
            cur_batch = []
            cur_pts = 0
        cur_batch.append(chunk)
        cur_pts += c_pts
    if cur_batch:
        batches.append(cur_batch)
    return batches


def _prepare_chunk_inputs(
    chunk_idx: np.ndarray,
    xyz: np.ndarray,
    rgb_u8_float: np.ndarray,
    normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz_chunk = xyz[chunk_idx]
    center = 0.5 * (xyz_chunk.min(axis=0) + xyz_chunk.max(axis=0))
    coord_f32 = (xyz_chunk - center[None, :]).astype(np.float32)
    color_f32 = rgb_u8_float[chunk_idx]
    normal_f32 = normals[chunk_idx].astype(np.float32)
    return coord_f32, color_f32, normal_f32


def _logits_to_probs(logits: Any, n_raw: int, model_id: str) -> np.ndarray:
    probs = torch.softmax(logits.float(), dim=-1).detach().cpu().numpy()
    if probs.ndim != 2 or probs.shape[1] != n_raw:
        raise RuntimeError(
            f"PTv3 model {model_id} returned shape {probs.shape}; expected (*, {n_raw})."
        )
    return probs.astype(np.float64)


def _predict_batch(
    model: Any,
    batch_indices: list[np.ndarray],
    xyz: np.ndarray,
    rgb_u8_float: np.ndarray,
    normals: np.ndarray,
    grid_size: float | None,
    n_raw: int,
    model_id: str,
) -> list[np.ndarray]:
    if len(batch_indices) == 1:
        coord, color, normal = _prepare_chunk_inputs(batch_indices[0], xyz, rgb_u8_float, normals)
        with torch.inference_mode():
            logits = model.predict(coord, color, normal, grid_size=grid_size)
        return [_logits_to_probs(logits, n_raw, model_id)]

    coords: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    nrms: list[np.ndarray] = []
    for idx in batch_indices:
        c, k, n = _prepare_chunk_inputs(idx, xyz, rgb_u8_float, normals)
        coords.append(c)
        colors.append(k)
        nrms.append(n)

    try:
        with torch.inference_mode():
            logits_list = model.predict(coords, colors, nrms, grid_size=grid_size)
    except (AttributeError, TypeError):
        # Test doubles or wrappers that only accept single (N, 3) numpy arrays.
        return [
            _predict_batch(model, [idx], xyz, rgb_u8_float, normals, grid_size, n_raw, model_id)[0]
            for idx in batch_indices
        ]

    if not isinstance(logits_list, list) or len(logits_list) != len(batch_indices):
        return [
            _predict_batch(model, [idx], xyz, rgb_u8_float, normals, grid_size, n_raw, model_id)[0]
            for idx in batch_indices
        ]
    return [_logits_to_probs(lg, n_raw, model_id) for lg in logits_list]


def _repack_queue_to_cap(
    queue: deque[list[np.ndarray]],
    xyz: np.ndarray,
    max_points: int,
) -> deque[list[np.ndarray]]:
    """Shrink all queued batches down to <= max_points after an OOM event."""
    if not queue:
        return queue
    repacked: deque[list[np.ndarray]] = deque()
    for batch in queue:
        if len(batch) > 1 and sum(len(c) for c in batch) > max_points:
            for item in batch:
                for sub in _split_points_spatially(xyz, item, max_points):
                    if len(sub) >= 4:
                        repacked.append([sub])
        elif len(batch) == 1 and len(batch[0]) > max_points:
            for sub in _split_points_spatially(xyz, batch[0], max_points):
                if len(sub) >= 4:
                    repacked.append([sub])
        else:
            repacked.append(batch)
    return repacked


def _run_ptv3_work_queue(
    model: Any,
    initial_batches: list[list[np.ndarray]],
    xyz: np.ndarray,
    rgb_u8_float: np.ndarray,
    normals: np.ndarray,
    grid_size: float | None,
    n_raw: int,
    model_id: str,
    is_cuda: bool,
    raw_prob_sum: np.ndarray,
    visit_count: np.ndarray,
    reporter: Any,
    total_scheduled_pts: int,
) -> None:
    """Process batches sequentially with persistent adaptive OOM chunk shrinking."""
    queue: deque[list[np.ndarray]] = deque(initial_batches)
    completed_pts = 0
    step_idx = 0

    while queue:
        batch = queue.popleft()
        batch_pts = sum(len(idx_arr) for idx_arr in batch)
        try:
            probs_list = _predict_batch(
                model, batch, xyz, rgb_u8_float, normals, grid_size, n_raw, model_id
            )
        except torch.cuda.OutOfMemoryError:
            if is_cuda:
                torch.cuda.empty_cache()

            if len(batch) > 1:
                mid = len(batch) // 2
                learned_cap = max(_MIN_OOM_RETRY_POINTS, int(batch_pts * 0.55))
                logger.warning(
                    "CUDA OOM on batched PTv3 pass (%d tiles, %d pts); splitting & capping <= %d.",
                    len(batch),
                    batch_pts,
                    learned_cap,
                )
                queue = _repack_queue_to_cap(queue, xyz, learned_cap)
                queue.appendleft(batch[mid:])
                queue.appendleft(batch[:mid])
                continue

            single = batch[0]
            if len(single) < _MIN_OOM_RETRY_POINTS:
                raise
            half = max(4, len(single) // 2)
            sub_chunks = [c for c in _split_points_spatially(xyz, single, half) if len(c) >= 4]
            if len(sub_chunks) <= 1:
                raise
            logger.warning(
                "CUDA OOM on PTv3 chunk (%d pts); halving spatially into %d sub-chunks.",
                len(single),
                len(sub_chunks),
            )
            queue = _repack_queue_to_cap(queue, xyz, half)
            for sub in reversed(sub_chunks):
                queue.appendleft([sub])
            continue

        step_idx += 1
        for idx_used, probs in zip(batch, probs_list, strict=True):
            raw_prob_sum[idx_used] += probs
            visit_count[idx_used] += 1
        completed_pts += batch_pts
        frac_done = min(1.0, completed_pts / max(1, total_scheduled_pts))
        est_remaining = max(0, len(queue))
        reporter.report(
            12.0 + 80.0 * frac_done,
            f"[{model_id}] Pass {step_idx} ({batch_pts:,} pts, {est_remaining} queued)",
        )


def infer_ptv3_tiled(
    branch_a: PointCloudBatch,
    *,
    model_id: str = "sonata_scannet20",
    branch_b: PointCloudBatch | None = None,
    cfg: SemanticsConfig | None = None,
    device: str | None = None,
    recover_ceiling: bool = True,
    progress_callback: Any | None = None,
) -> InferenceResult:
    """Run spatially tiled & batched PTv3 / Sonata / Concerto / Utonia inference on Branch A."""
    from scan2bim.semantics.s3dis_infer import InferenceResult

    reporter = coerce_progress_reporter(progress_callback, default_stage="Stage 2a: Semantics")

    cfg = cfg or SemanticsConfig()
    if cfg.ptv3_tile_size_m <= 0.0:
        raise ValueError(f"ptv3_tile_size_m must be > 0, got {cfg.ptv3_tile_size_m}.")
    if not (0.0 <= cfg.ptv3_tile_overlap_m < cfg.ptv3_tile_size_m):
        raise ValueError(
            f"ptv3_tile_overlap_m ({cfg.ptv3_tile_overlap_m}) must satisfy "
            f"0 <= overlap < ptv3_tile_size_m ({cfg.ptv3_tile_size_m})."
        )
    if cfg.ptv3_max_points_per_pass < 4:
        raise ValueError(
            f"ptv3_max_points_per_pass must be >= 4, got {cfg.ptv3_max_points_per_pass}."
        )
    if cfg.ptv3_batch_max_tiles < 1:
        raise ValueError(f"ptv3_batch_max_tiles must be >= 1, got {cfg.ptv3_batch_max_tiles}.")
    if cfg.max_vram_gb <= 0.0:
        raise ValueError(f"max_vram_gb must be > 0, got {cfg.max_vram_gb}.")

    xyz = np.asarray(branch_a.xyz, dtype=np.float64)
    rgb = np.asarray(branch_a.rgb, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
        raise ValueError("branch_a.xyz must be a non-empty (N, 3) array.")
    if rgb.shape != (len(xyz), 3):
        raise ValueError(f"branch_a.rgb shape {rgb.shape} does not match ({len(xyz)}, 3).")

    spec: ModelSpec = get_model_spec(model_id)
    try:
        import point_transformer_v3 as ptv3
    except ImportError as exc:
        raise RuntimeError(
            f"Model '{spec.model_id}' requires package 'point-transformer-v3'. "
            "Install it with: uv pip install point-transformer-v3 huggingface_hub"
        ) from exc

    t0 = time.perf_counter()
    torch_device = _resolve_ptv3_device(device)
    is_cuda = torch_device.type == "cuda"
    precision = "fp16" if (is_cuda and cfg.use_fp16) else "fp32"
    max_vram_bytes = int(cfg.max_vram_gb * (1024**3))

    fraction_applied = False
    dev_idx = torch_device.index if torch_device.index is not None else 0
    if is_cuda:
        try:
            torch.cuda.empty_cache()
            _, total_bytes = torch.cuda.mem_get_info(dev_idx)
            if total_bytes > 0:
                frac = min(0.95, float(max_vram_bytes) / float(total_bytes))
                if 0.0 < frac <= 1.0:
                    torch.cuda.set_per_process_memory_fraction(frac, dev_idx)
                    fraction_applied = True
                    logger.info(
                        "CUDA memory cap set to %.2f GB (%.1f%% of %.2f GB on cuda:%d)",
                        cfg.max_vram_gb,
                        frac * 100.0,
                        total_bytes / (1024**3),
                        dev_idx,
                    )
        except Exception as exc:
            logger.warning("Could not set per-process CUDA memory fraction cap: %s", exc)

    effective_max_pts, effective_max_batch = _effective_ptv3_limits(
        spec.checkpoint_or_preset, cfg, is_cuda
    )
    normals = ensure_branch_a_normals(branch_a, branch_b)
    rgb_u8_float = np.clip(rgb, 0.0, 1.0).astype(np.float32) * 255.0

    reporter.report(5.0, f"[{spec.model_id}] Loading weights & warming kernels ({precision})...")
    logger.info(
        "Loading PTv3 preset=%s head=%s on device=%s precision=%s "
        "(tile=%.1fm, max_pts=%d, max_batch=%d, max_vram=%.2f GB)",
        spec.checkpoint_or_preset,
        spec.head,
        torch_device,
        precision,
        cfg.ptv3_tile_size_m,
        effective_max_pts,
        effective_max_batch,
        cfg.max_vram_gb,
    )
    model = ptv3.load(
        spec.checkpoint_or_preset,
        device=torch_device,
        precision=precision,
        warmup=False,
        head=spec.head,
    )
    model.eval()

    n_pts = len(xyz)
    n_raw = len(SCANNET20_CLASS_NAMES)
    raw_prob_sum = np.zeros((n_pts, n_raw), dtype=np.float64)
    visit_count = np.zeros(n_pts, dtype=np.int32)
    executed_tiles = 0

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(torch_device)

    tiles = generate_xy_tiles(xyz[:, :2], cfg.ptv3_tile_size_m, cfg.ptv3_tile_overlap_m)
    chunks: list[np.ndarray] = []
    for x0, x1, y0, y1 in tiles:
        mask = (
            (xyz[:, 0] >= x0 - 1e-9)
            & (xyz[:, 0] <= x1 + 1e-9)
            & (xyz[:, 1] >= y0 - 1e-9)
            & (xyz[:, 1] <= y1 + 1e-9)
        )
        tile_idx = np.flatnonzero(mask)
        if len(tile_idx) < 4:
            continue
        executed_tiles += 1
        for sub in _split_points_spatially(xyz, tile_idx, effective_max_pts):
            if len(sub) >= 4:
                chunks.append(sub)

    batches = _pack_tile_batches(
        chunks,
        max_points_per_pass=effective_max_pts,
        max_tiles_per_batch=effective_max_batch,
    )
    g_sz = None if spec.checkpoint_or_preset == "utonia" else cfg.ptv3_grid_size_m
    total_batches = max(1, len(batches))
    total_scheduled_pts = sum(len(c) for c in chunks)
    reporter.report(
        12.0,
        f"[{spec.model_id}] Running {total_batches} GPU pass(es) across {executed_tiles} tile(s) "
        f"(cap {effective_max_pts:,} pts/pass)",
    )

    try:
        _run_ptv3_work_queue(
            model,
            batches,
            xyz,
            rgb_u8_float,
            normals,
            g_sz,
            n_raw,
            spec.model_id,
            is_cuda,
            raw_prob_sum,
            visit_count,
            reporter,
            total_scheduled_pts,
        )

        peak_vram_bytes = int(torch.cuda.max_memory_allocated(torch_device)) if is_cuda else 0
    finally:
        model.cpu()
        del model
        if is_cuda:
            torch.cuda.empty_cache()
            if fraction_applied:
                with contextlib.suppress(Exception):
                    torch.cuda.set_per_process_memory_fraction(1.0, dev_idx)

    if is_cuda and peak_vram_bytes >= max_vram_bytes:
        raise RuntimeError(
            f"Peak CUDA VRAM {peak_vram_bytes / (1024**3):.2f} GB exceeded "
            f"{cfg.max_vram_gb:.2f} GB limit."
        )

    raw_probs_out = np.empty((n_pts, n_raw), dtype=np.float32)
    visited = visit_count > 0
    if np.any(visited):
        avg = raw_prob_sum[visited] / visit_count[visited, None]
        row_sums = avg.sum(axis=1, keepdims=True)
        avg = np.where(row_sums > 0.0, avg / np.maximum(row_sums, 1e-12), 1.0 / n_raw)
        raw_probs_out[visited] = avg.astype(np.float32)

    if not np.all(visited):
        unvisited = ~visited
        if np.any(visited):
            tree = cKDTree(xyz[visited])
            _, nn_idx = tree.query(xyz[unvisited], k=1, workers=-1)
            raw_probs_out[unvisited] = raw_probs_out[visited][nn_idx]
        else:
            raw_probs_out[:] = np.float32(1.0 / n_raw)

    reporter.report(96.0, f"[{spec.model_id}] Aggregating probabilities & ceiling recovery...")
    raw_labels_out = np.argmax(raw_probs_out, axis=1).astype(np.int32)
    canon_probs, canon_labels = map_raw_probs_to_canonical(raw_probs_out, SCANNET20_CLASS_NAMES)
    if recover_ceiling:
        canon_probs, canon_labels = recover_ceiling_from_geometry(
            xyz, normals, canon_probs, canon_labels
        )

    if canon_probs.shape != (n_pts, NUM_CANONICAL_CLASSES):
        raise RuntimeError(f"Canonical probability shape mismatch: {canon_probs.shape}")

    elapsed_s = float(time.perf_counter() - t0)
    updated_a = branch_a.model_copy(
        update={
            "semantic_labels": canon_labels,
            "semantic_probs": canon_probs,
        }
    )
    ckpt_label = (
        f"{spec.checkpoint_or_preset}:{spec.head}" if spec.head else spec.checkpoint_or_preset
    )
    return InferenceResult(
        branch_a=updated_a,
        backend=spec.backend,
        checkpoint=ckpt_label,
        device=str(torch_device),
        tile_count=executed_tiles,
        peak_vram_bytes=peak_vram_bytes,
        model_id=spec.model_id,
        taxonomy=spec.taxonomy,
        raw_labels=raw_labels_out,
        raw_probs=raw_probs_out,
        raw_class_names=list(SCANNET20_CLASS_NAMES),
        elapsed_s=round(elapsed_s, 3),
        class_histogram=compute_class_histogram(canon_labels),
    )
