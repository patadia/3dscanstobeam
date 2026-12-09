"""Stage 2a Florent Poux geometric, superpoint region-growing, and hybrid backends.

Implements methodologies described by Dr. Florent Poux (`florentpoux.com`,
`@FlorentPoux`, and *3D Data Science with Python*):
1. Covariance-eigenvalue geometric descriptors (linearity, planarity, sphericity,
   omnivariance, verticality).
2. Unsupervised multi-plane RANSAC + DBSCAN clustering (`ransac_eigen_geom`).
3. Region-growing superpoint partitioning & segment classification (`superpoint_region_growing`).
4. Hybrid PTv3 + Superpoint probability regularization (`hybrid_ptv3_superpoint`).
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from scan2bim.config import SemanticsConfig
from scan2bim.progress import coerce_progress_reporter
from scan2bim.schemas import PointCloudBatch
from scan2bim.semantics.common import compute_class_histogram, ensure_branch_a_normals
from scan2bim.semantics.taxonomy import (
    GEOMETRIC_BIM_CLASS_NAMES,
    map_raw_probs_to_canonical,
    recover_ceiling_from_geometry,
)

if TYPE_CHECKING:
    from scan2bim.semantics.s3dis_infer import InferenceResult

logger = logging.getLogger(__name__)

# Class indices in GEOMETRIC_BIM_CLASS_NAMES (ceiling, floor, wall, beam, column, clutter)
_G_CEIL = 0
_G_FLOOR = 1
_G_WALL = 2
_G_BEAM = 3
_G_COL = 4
_G_CLUTTER = 5


@dataclass
class EigenDescriptors:
    """Per-point PCA covariance eigenvalue descriptors."""

    normals: np.ndarray
    eigenvalues: np.ndarray
    linearity: np.ndarray
    planarity: np.ndarray
    sphericity: np.ndarray
    omnivariance: np.ndarray
    verticality: np.ndarray


@dataclass
class SuperpointPartition:
    """Output of region-growing geometric superpoint partitioning."""

    segment_ids: np.ndarray
    num_segments: int
    segment_sizes: np.ndarray


def compute_eigen_descriptors(
    xyz: np.ndarray,
    normals: np.ndarray | None = None,
    *,
    k: int = 20,
) -> EigenDescriptors:
    """Compute vectorized local PCA covariance eigenvalues and geometric descriptors."""
    pts = np.asarray(xyz, dtype=np.float64)
    n_pts = len(pts)
    if n_pts == 0:
        empty3 = np.zeros((0, 3), dtype=np.float64)
        empty1 = np.zeros(0, dtype=np.float32)
        return EigenDescriptors(empty3, empty3, empty1, empty1, empty1, empty1, empty1)

    k_eff = min(max(4, int(k)), n_pts)
    tree = cKDTree(pts)
    eigvals = np.empty((n_pts, 3), dtype=np.float64)
    eigvecs_n = np.empty((n_pts, 3), dtype=np.float64)

    chunk_size = 50_000
    for start in range(0, n_pts, chunk_size):
        end = min(start + chunk_size, n_pts)
        _, nn_idx = tree.query(pts[start:end], k=k_eff, workers=-1)
        if k_eff == 1:
            nn_idx = nn_idx[:, None]
        nbrs = pts[nn_idx]
        mean = nbrs.mean(axis=1, keepdims=True)
        diff = nbrs - mean
        cov = np.einsum("nki,nkj->nij", diff, diff) / float(max(1, k_eff - 1))
        w, v = np.linalg.eigh(cov)
        eigvals[start:end] = np.maximum(w, 0.0)
        eigvecs_n[start:end] = v[:, :, 0]

    lam1 = eigvals[:, 2]
    lam2 = eigvals[:, 1]
    lam3 = eigvals[:, 0]
    lam_sum = np.maximum(lam1 + lam2 + lam3, 1e-12)

    e1 = lam1 / lam_sum
    e2 = lam2 / lam_sum
    e3 = lam3 / lam_sum
    e1_safe = np.maximum(e1, 1e-12)

    linearity = np.clip((e1 - e2) / e1_safe, 0.0, 1.0).astype(np.float32)
    planarity = np.clip((e2 - e3) / e1_safe, 0.0, 1.0).astype(np.float32)
    sphericity = np.clip(e3 / e1_safe, 0.0, 1.0).astype(np.float32)
    omnivariance = np.cbrt(np.maximum(e1 * e2 * e3, 0.0)).astype(np.float32)

    if normals is not None and len(normals) == n_pts:
        nrms = np.asarray(normals, dtype=np.float64)
        norms = np.linalg.norm(nrms, axis=1)
        nrms = np.where(
            norms[:, None] > 1e-6,
            nrms / np.maximum(norms[:, None], 1e-12),
            eigvecs_n,
        )
    else:
        nrms = eigvecs_n.copy()

    verticality = np.clip(1.0 - np.abs(nrms[:, 2]), 0.0, 1.0).astype(np.float32)
    evals_desc = np.column_stack((lam1, lam2, lam3)).astype(np.float64)
    return EigenDescriptors(
        normals=nrms,
        eigenvalues=evals_desc,
        linearity=linearity,
        planarity=planarity,
        sphericity=sphericity,
        omnivariance=omnivariance,
        verticality=verticality,
    )


def _fit_iterative_o3d_planes(
    xyz: np.ndarray,
    candidate_idx: np.ndarray,
    *,
    dist_thresh: float,
    min_inliers: int,
    max_planes: int,
    expected_vertical: bool,
    min_nz: float = 0.80,
    max_nz: float = 0.28,
) -> list[tuple[np.ndarray, float]]:
    """Run iterative Open3D RANSAC plane extraction returning global inlier index arrays."""
    remaining = candidate_idx.copy()
    planes: list[tuple[np.ndarray, float]] = []

    for _ in range(max_planes):
        if len(remaining) < min_inliers:
            break
        if len(remaining) > 150_000:
            step = max(1, len(remaining) // 150_000)
            sample_global = remaining[::step]
        else:
            sample_global = remaining
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz[sample_global])
        model, sample_inliers = pcd.segment_plane(
            distance_threshold=dist_thresh,
            ransac_n=3,
            num_iterations=300,
        )
        min_sample_req = max(15, int(min_inliers * (len(sample_global) / float(len(remaining)))))
        if len(sample_inliers) < min_sample_req:
            break
        plane_vec = np.asarray(model[:3], dtype=np.float64)
        n_norm = float(np.linalg.norm(plane_vec))
        if n_norm < 1e-9:
            break
        plane_unit = plane_vec / n_norm
        d_norm = float(model[3]) / n_norm
        nz = abs(float(plane_unit[2]))

        dists = np.abs(xyz[remaining] @ plane_unit + d_norm)
        inlier_mask = dists <= dist_thresh
        n_inliers = int(np.count_nonzero(inlier_mask))
        if n_inliers < min_inliers:
            break
        global_inliers = remaining[inlier_mask]

        keep = (nz <= max_nz) if expected_vertical else (nz >= min_nz)
        if keep:
            z_med = float(np.median(xyz[global_inliers, 2]))
            planes.append((global_inliers, z_med))

        remaining = remaining[~inlier_mask]
        if not keep and n_inliers >= min_inliers * 2:
            continue

    return planes


def infer_ransac_eigen_geom(
    branch_a: PointCloudBatch,
    *,
    branch_b: PointCloudBatch | None = None,
    cfg: SemanticsConfig | None = None,
    progress_callback: Any | None = None,
) -> InferenceResult:
    """Unsupervised Florent Poux pipeline: PCA eigenvalues + RANSAC planes + DBSCAN."""
    from scan2bim.semantics.s3dis_infer import InferenceResult

    reporter = coerce_progress_reporter(progress_callback, default_stage="Stage 2a: Semantics")
    cfg = cfg or SemanticsConfig()
    xyz = np.asarray(branch_a.xyz, dtype=np.float64)
    n_pts = len(xyz)
    if n_pts == 0:
        raise ValueError("branch_a.xyz must be a non-empty (N, 3) array.")

    t0 = time.perf_counter()
    reporter.report(10.0, f"[ransac_eigen_geom] Computing PCA eigenvalues ({n_pts:,} pts)...")
    normals = ensure_branch_a_normals(branch_a, branch_b)
    eigen = compute_eigen_descriptors(xyz, normals, k=cfg.geom_eigen_k)
    reporter.report(40.0, "[ransac_eigen_geom] Fitting horizontal & vertical RANSAC planes...")

    raw_probs = np.full((n_pts, len(GEOMETRIC_BIM_CLASS_NAMES)), 0.02, dtype=np.float64)
    assigned = np.zeros(n_pts, dtype=bool)

    min_slab_pts = max(25, int(0.008 * n_pts))
    min_wall_pts = max(25, int(0.005 * n_pts))

    # 1. Horizontal RANSAC slabs (floor vs ceiling)
    horiz_cand = np.flatnonzero(
        (np.abs(eigen.normals[:, 2]) >= 0.80) & (eigen.planarity >= cfg.geom_planarity_min * 0.8)
    )
    horiz_planes = _fit_iterative_o3d_planes(
        xyz,
        horiz_cand,
        dist_thresh=0.04,
        min_inliers=min_slab_pts,
        max_planes=12,
        expected_vertical=False,
    )
    z_all_min = float(np.percentile(xyz[:, 2], 5))
    z_floor_anchors = [z_m for _, z_m in horiz_planes if z_m <= z_all_min + 0.65]
    z_floor_ref = float(min(z_floor_anchors)) if z_floor_anchors else z_all_min

    for idx_arr, z_med in horiz_planes:
        if z_med >= z_floor_ref + 1.85:
            cls_id = _G_CEIL
            conf = 0.88
        elif abs(z_med - z_floor_ref) <= 0.65 or z_med < z_floor_ref + 0.35:
            cls_id = _G_FLOOR
            conf = 0.88
        else:
            # Mid-height horizontal tabletop / landing slab -> clutter/table
            cls_id = _G_CLUTTER
            conf = 0.68
        raw_probs[idx_arr] = 0.02
        raw_probs[idx_arr, cls_id] = conf
        assigned[idx_arr] = True

    # 2. Vertical wall RANSAC planes
    vert_cand = np.flatnonzero(
        (~assigned)
        & (np.abs(eigen.normals[:, 2]) <= 0.28)
        & (eigen.planarity >= cfg.geom_planarity_min)
    )
    wall_planes = _fit_iterative_o3d_planes(
        xyz,
        vert_cand,
        dist_thresh=0.035,
        min_inliers=min_wall_pts,
        max_planes=48,
        expected_vertical=True,
    )
    for idx_arr, _ in wall_planes:
        p_conf = 0.72 + 0.22 * eigen.planarity[idx_arr].astype(np.float64)
        raw_probs[idx_arr] = 0.015
        raw_probs[idx_arr, _G_WALL] = np.clip(p_conf, 0.65, 0.96)
        assigned[idx_arr] = True

    reporter.report(80.0, "[ransac_eigen_geom] Clustering residual clutter points...")
    # 3. Remaining unassigned points: eigenvalues + DBSCAN clusters
    rem_idx = np.flatnonzero(~assigned)
    if len(rem_idx) > 0:
        rem_nz = np.abs(eigen.normals[rem_idx, 2])
        rem_z = xyz[rem_idx, 2]
        rem_plan = eigen.planarity[rem_idx]
        rem_lin = eigen.linearity[rem_idx]

        # Strong uncaptured wall/slab remnants
        wall_rem = (rem_nz <= 0.25) & (rem_plan >= cfg.geom_planarity_min * 0.9)
        floor_rem = (rem_nz >= 0.85) & (rem_z <= z_floor_ref + 0.20)
        ceil_rem = (rem_nz >= 0.85) & (rem_z >= z_floor_ref + 1.95)
        beam_rem = (rem_lin >= 0.55) & (rem_z >= z_floor_ref + 2.0) & (~ceil_rem)
        col_rem = (rem_lin >= 0.60) & (rem_nz <= 0.30) & (~wall_rem)

        raw_probs[rem_idx[wall_rem], _G_WALL] = 0.62
        raw_probs[rem_idx[floor_rem], _G_FLOOR] = 0.65
        raw_probs[rem_idx[ceil_rem], _G_CEIL] = 0.65
        raw_probs[rem_idx[beam_rem], _G_BEAM] = 0.55
        raw_probs[rem_idx[col_rem], _G_COL] = 0.55

        other = rem_idx[~(wall_rem | floor_rem | ceil_rem | beam_rem | col_rem)]
        if len(other) >= 12 and len(other) <= 80_000:
            db = DBSCAN(eps=0.14, min_samples=10).fit(xyz[other])
            clustered = db.labels_ >= 0
            raw_probs[other[clustered], _G_CLUTTER] = 0.78
            raw_probs[other[~clustered], _G_CLUTTER] = 0.60
        elif len(other) > 0:
            raw_probs[other, _G_CLUTTER] = 0.72

    row_sums = raw_probs.sum(axis=1, keepdims=True)
    raw_probs_f32 = (raw_probs / np.maximum(row_sums, 1e-12)).astype(np.float32)
    raw_labels = np.argmax(raw_probs_f32, axis=1).astype(np.int32)

    canon_probs, canon_labels = map_raw_probs_to_canonical(raw_probs_f32, GEOMETRIC_BIM_CLASS_NAMES)
    elapsed_s = float(time.perf_counter() - t0)

    updated_a = branch_a.model_copy(
        update={"semantic_labels": canon_labels, "semantic_probs": canon_probs}
    )
    return InferenceResult(
        branch_a=updated_a,
        backend="florent_poux_geom",
        checkpoint="ransac_eigen",
        device="cpu",
        tile_count=len(wall_planes) + len(horiz_planes),
        peak_vram_bytes=0,
        model_id="ransac_eigen_geom",
        taxonomy="geometric_6",
        raw_labels=raw_labels,
        raw_probs=raw_probs_f32,
        raw_class_names=list(GEOMETRIC_BIM_CLASS_NAMES),
        elapsed_s=round(elapsed_s, 3),
        class_histogram=compute_class_histogram(canon_labels),
        extra={
            "horiz_planes": len(horiz_planes),
            "wall_planes": len(wall_planes),
        },
    )


def segment_region_growing_superpoints(
    xyz: np.ndarray,
    normals: np.ndarray,
    eigen: EigenDescriptors,
    *,
    angle_deg: float = 12.0,
    plane_dist_m: float = 0.03,
    k: int = 16,
    min_points: int = 12,
    _allow_coarsen: bool = True,
) -> SuperpointPartition:
    """Partition a point cloud into planar normal-consistent geometric superpoints."""
    pts = np.asarray(xyz, dtype=np.float64)
    nrms = np.asarray(normals, dtype=np.float64)
    n_pts = len(pts)
    if n_pts == 0:
        return SuperpointPartition(np.empty(0, dtype=np.int32), 0, np.empty(0, dtype=np.int32))

    # For multi-million-point scans, partition on a coarse proxy lattice and map back cleanly
    if _allow_coarsen and n_pts > 180_000:
        voxel = min(0.10, max(0.06, 0.025 * (float(n_pts) / 140_000.0) ** (1.0 / 2.2)))
        vox_coords = np.floor(pts / voxel).astype(np.int64)
        _, first_idx, inv_idx = np.unique(
            vox_coords, axis=0, return_index=True, return_inverse=True
        )
        coarse_eigen = EigenDescriptors(
            normals=eigen.normals[first_idx],
            eigenvalues=eigen.eigenvalues[first_idx],
            linearity=eigen.linearity[first_idx],
            planarity=eigen.planarity[first_idx],
            sphericity=eigen.sphericity[first_idx],
            omnivariance=eigen.omnivariance[first_idx],
            verticality=eigen.verticality[first_idx],
        )
        coarse_part = segment_region_growing_superpoints(
            pts[first_idx],
            nrms[first_idx],
            coarse_eigen,
            angle_deg=angle_deg,
            plane_dist_m=plane_dist_m,
            k=k,
            min_points=max(4, min_points // 3),
            _allow_coarsen=False,
        )
        mapped_ids = coarse_part.segment_ids[inv_idx].astype(np.int32)
        if coarse_part.num_segments > 0:
            counts = np.bincount(
                mapped_ids[mapped_ids >= 0], minlength=coarse_part.num_segments
            ).astype(np.int32)
        else:
            counts = np.empty(0, dtype=np.int32)
        return SuperpointPartition(
            segment_ids=mapped_ids,
            num_segments=coarse_part.num_segments,
            segment_sizes=counts,
        )

    k_eff = min(max(4, k), n_pts)
    tree = cKDTree(pts)
    _, nn_idx = tree.query(pts, k=k_eff, workers=-1)
    if k_eff == 1:
        nn_idx = nn_idx[:, None]

    cos_thresh = math.cos(math.radians(angle_deg))
    # Order seeds by highest planarity so smooth surfaces grow before clutter
    seed_order = np.argsort(-eigen.planarity)
    seg_ids = np.full(n_pts, -1, dtype=np.int32)
    sizes: list[int] = []
    cur_seg = 0

    for seed in seed_order.tolist():
        if seg_ids[seed] != -1:
            continue
        if eigen.planarity[seed] < 0.18:
            continue

        seed_n = nrms[seed]
        seed_p = pts[seed]
        queue: deque[int] = deque([seed])
        seg_ids[seed] = cur_seg
        members = [seed]

        while queue:
            u = queue.popleft()
            nbrs = nn_idx[u]
            unassigned = nbrs[seg_ids[nbrs] == -1]
            if unassigned.size == 0:
                continue
            u_n = nrms[u]
            dots_local = np.abs(nrms[unassigned] @ u_n)
            dots_seed = np.abs(nrms[unassigned] @ seed_n)
            plane_d = np.abs((pts[unassigned] - seed_p) @ seed_n)
            valid = (dots_local >= cos_thresh) & (dots_seed >= cos_thresh) & (
                plane_d <= plane_dist_m
            )
            for v in unassigned[valid].tolist():
                seg_ids[v] = cur_seg
                queue.append(v)
                members.append(v)

        if len(members) >= min_points:
            sizes.append(len(members))
            cur_seg += 1
        else:
            seg_ids[members] = -1

    return SuperpointPartition(
        segment_ids=seg_ids,
        num_segments=cur_seg,
        segment_sizes=np.asarray(sizes, dtype=np.int32),
    )


def infer_superpoint_region_growing(
    branch_a: PointCloudBatch,
    *,
    branch_b: PointCloudBatch | None = None,
    cfg: SemanticsConfig | None = None,
    progress_callback: Any | None = None,
) -> InferenceResult:
    """Florent Poux superpoint region-growing segmentation & segment classification."""
    from scan2bim.semantics.s3dis_infer import InferenceResult

    reporter = coerce_progress_reporter(progress_callback, default_stage="Stage 2a: Semantics")
    cfg = cfg or SemanticsConfig()
    xyz = np.asarray(branch_a.xyz, dtype=np.float64)
    n_pts = len(xyz)
    if n_pts == 0:
        raise ValueError("branch_a.xyz must be a non-empty (N, 3) array.")

    t0 = time.perf_counter()
    reporter.report(
        12.0,
        f"[superpoint_region_growing] Computing eigen descriptors ({n_pts:,} pts)...",
    )
    normals = ensure_branch_a_normals(branch_a, branch_b)
    eigen = compute_eigen_descriptors(xyz, normals, k=cfg.geom_eigen_k)
    reporter.report(45.0, "[superpoint_region_growing] Region-growing planar superpoints...")
    part = segment_region_growing_superpoints(
        xyz,
        normals,
        eigen,
        angle_deg=cfg.superpoint_angle_deg,
        plane_dist_m=cfg.superpoint_plane_dist_m,
        min_points=cfg.superpoint_min_points,
    )
    reporter.report(
        85.0,
        f"[superpoint_region_growing] Classifying {part.num_segments:,} superpoints...",
    )

    raw_probs = np.full((n_pts, len(GEOMETRIC_BIM_CLASS_NAMES)), 0.02, dtype=np.float64)
    z_ref = float(np.percentile(xyz[:, 2], 5))

    s_count = int(part.num_segments)
    valid = part.segment_ids >= 0
    if s_count > 0 and np.any(valid):
        v_ids = part.segment_ids[valid]
        seg_counts = np.maximum(np.bincount(v_ids, minlength=s_count), 1).astype(np.float64)
        seg_mean_nz = (
            np.bincount(v_ids, weights=np.abs(eigen.normals[valid, 2]), minlength=s_count)
            / seg_counts
        )
        seg_mean_plan = (
            np.bincount(v_ids, weights=eigen.planarity[valid], minlength=s_count) / seg_counts
        )
        seg_z_mean = np.bincount(v_ids, weights=xyz[valid, 2], minlength=s_count) / seg_counts

        x_min = np.full(s_count, np.inf, dtype=np.float64)
        x_max = np.full(s_count, -np.inf, dtype=np.float64)
        y_min = np.full(s_count, np.inf, dtype=np.float64)
        y_max = np.full(s_count, -np.inf, dtype=np.float64)
        z_min = np.full(s_count, np.inf, dtype=np.float64)
        z_max = np.full(s_count, -np.inf, dtype=np.float64)
        np.minimum.at(x_min, v_ids, xyz[valid, 0])
        np.maximum.at(x_max, v_ids, xyz[valid, 0])
        np.minimum.at(y_min, v_ids, xyz[valid, 1])
        np.maximum.at(y_max, v_ids, xyz[valid, 1])
        np.minimum.at(z_min, v_ids, xyz[valid, 2])
        np.maximum.at(z_max, v_ids, xyz[valid, 2])

        seg_xy_span = np.hypot(x_max - x_min, y_max - y_min)
        seg_z_span = z_max - z_min

        is_floor = (seg_mean_nz >= 0.80) & (seg_z_mean <= z_ref + 0.55) & (seg_xy_span >= 0.6)
        is_ceil = (seg_mean_nz >= 0.80) & (seg_z_mean >= z_ref + 1.85) & (seg_xy_span >= 0.6)
        is_wall = (
            (seg_mean_nz <= 0.28)
            & (seg_mean_plan >= cfg.geom_planarity_min * 0.85)
            & ((seg_z_span >= 0.45) | (seg_xy_span >= 0.55))
        )
        is_col = (seg_mean_nz <= 0.30) & (seg_z_span >= 1.2) & (seg_xy_span < 0.55)

        seg_cls = np.full(s_count, _G_CLUTTER, dtype=np.int32)
        seg_conf = np.full(s_count, 0.72, dtype=np.float64)

        seg_cls[is_col] = _G_COL
        seg_conf[is_col] = 0.65
        seg_cls[is_wall] = _G_WALL
        seg_conf[is_wall] = np.minimum(0.96, 0.72 + 0.24 * seg_mean_plan[is_wall])
        seg_cls[is_ceil] = _G_CEIL
        seg_conf[is_ceil] = 0.90
        seg_cls[is_floor] = _G_FLOOR
        seg_conf[is_floor] = 0.90

        pt_cls = seg_cls[v_ids]
        pt_conf = seg_conf[v_ids]
        raw_probs[valid] = 0.015
        raw_probs[np.flatnonzero(valid), pt_cls] = pt_conf

    unseg = ~valid
    if np.any(unseg):
        raw_probs[unseg, _G_CLUTTER] = 0.75

    row_sums = raw_probs.sum(axis=1, keepdims=True)
    raw_probs_f32 = (raw_probs / np.maximum(row_sums, 1e-12)).astype(np.float32)
    raw_labels = np.argmax(raw_probs_f32, axis=1).astype(np.int32)
    canon_probs, canon_labels = map_raw_probs_to_canonical(raw_probs_f32, GEOMETRIC_BIM_CLASS_NAMES)
    elapsed_s = float(time.perf_counter() - t0)

    updated_a = branch_a.model_copy(
        update={"semantic_labels": canon_labels, "semantic_probs": canon_probs}
    )
    return InferenceResult(
        branch_a=updated_a,
        backend="florent_poux_geom",
        checkpoint="superpoint_rg",
        device="cpu",
        tile_count=max(1, part.num_segments),
        peak_vram_bytes=0,
        model_id="superpoint_region_growing",
        taxonomy="geometric_6",
        raw_labels=raw_labels,
        raw_probs=raw_probs_f32,
        raw_class_names=list(GEOMETRIC_BIM_CLASS_NAMES),
        elapsed_s=round(elapsed_s, 3),
        class_histogram=compute_class_histogram(canon_labels),
        extra={"num_superpoints": part.num_segments},
    )


def infer_hybrid_ptv3_superpoint(
    branch_a: PointCloudBatch,
    *,
    branch_b: PointCloudBatch | None = None,
    cfg: SemanticsConfig | None = None,
    device: str | None = None,
    base_model_id: str = "sonata_scannet20",
    progress_callback: Any | None = None,
) -> InferenceResult:
    """Fuse PTv3 neural predictions with Florent Poux superpoint region-growing smoothing."""
    from scan2bim.semantics.ptv3_infer import infer_ptv3_tiled

    reporter = coerce_progress_reporter(progress_callback, default_stage="Stage 2a: Semantics")
    cfg = cfg or SemanticsConfig()
    t0 = time.perf_counter()

    # Run base PTv3 foundation model first without ceiling override (we refine at superpoint level)
    base_res = infer_ptv3_tiled(
        branch_a,
        model_id=base_model_id,
        branch_b=branch_b,
        cfg=cfg,
        device=device,
        recover_ceiling=False,
        progress_callback=reporter.subrange(0.0, 65.0),
    )
    reporter.report(
        68.0,
        "[hybrid_ptv3_superpoint] Building superpoints for probability pooling...",
    )
    xyz = np.asarray(branch_a.xyz, dtype=np.float64)
    normals = ensure_branch_a_normals(branch_a, branch_b)
    eigen = compute_eigen_descriptors(xyz, normals, k=cfg.geom_eigen_k)
    part = segment_region_growing_superpoints(
        xyz,
        normals,
        eigen,
        angle_deg=cfg.superpoint_angle_deg,
        plane_dist_m=cfg.superpoint_plane_dist_m,
        min_points=cfg.superpoint_min_points,
    )
    reporter.report(
        90.0,
        f"[hybrid_ptv3_superpoint] Pooling over {part.num_segments:,} superpoints...",
    )

    assert base_res.branch_a.semantic_probs is not None
    probs = base_res.branch_a.semantic_probs.astype(np.float64, copy=True)

    # Confidence-weighted O(N) superpoint pooling preserves crisp walls & door openings
    s_count = int(part.num_segments)
    valid = part.segment_ids >= 0
    if s_count > 0 and np.any(valid):
        v_ids = part.segment_ids[valid]
        v_idx = np.flatnonzero(valid)
        w = np.max(probs[valid], axis=1)
        seg_counts = np.maximum(np.bincount(v_ids, minlength=s_count), 1).astype(np.float64)
        seg_w_sum = np.maximum(np.bincount(v_ids, weights=w, minlength=s_count), 1e-12)
        n_cls = probs.shape[1]
        seg_p_sum = np.zeros((s_count, n_cls), dtype=np.float64)
        for cid in range(n_cls):
            seg_p_sum[:, cid] = np.bincount(
                v_ids, weights=probs[v_idx, cid] * w, minlength=s_count
            )
        seg_mean_p = seg_p_sum / seg_w_sum[:, None]
        probs[v_idx] = 0.70 * seg_mean_p[v_ids] + 0.30 * probs[v_idx]

        # Geometric sanity: horizontal planar superpoints should not claim vertical wall/door
        seg_mean_nz = (
            np.bincount(v_ids, weights=np.abs(normals[v_idx, 2]), minlength=s_count) / seg_counts
        )
        horiz_mask = seg_mean_nz[v_ids] >= 0.88
        if np.any(horiz_mask):
            h_idx = v_idx[horiz_mask]
            probs[h_idx, 2] *= 0.2
            probs[h_idx, 6] *= 0.2

    probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    probs_f32 = probs.astype(np.float32)
    labels_i32 = np.argmax(probs_f32, axis=1).astype(np.int32)
    probs_f32, labels_i32 = recover_ceiling_from_geometry(xyz, normals, probs_f32, labels_i32)

    elapsed_s = float(time.perf_counter() - t0)
    updated_a = branch_a.model_copy(
        update={"semantic_labels": labels_i32, "semantic_probs": probs_f32}
    )
    return base_res.model_copy(
        update={
            "branch_a": updated_a,
            "backend": "hybrid_ptv3_superpoint",
            "model_id": "hybrid_ptv3_superpoint",
            "elapsed_s": round(elapsed_s, 3),
            "class_histogram": compute_class_histogram(labels_i32),
            "extra": {
                "base_model_id": base_model_id,
                "num_superpoints": part.num_segments,
            },
        }
    )
