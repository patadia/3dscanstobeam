"""Stage 3b: Multi-height RANSAC wall extraction, face voting, and thickness pairing."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import open3d as o3d
from pydantic import BaseModel, ConfigDict

from scan2bim.config import GeometryConfig
from scan2bim.geometry.storey_detector import trim_storey_slab_bands
from scan2bim.schemas import PointCloudBatch, StoreyModel

logger = logging.getLogger(__name__)

_CEILING_CLASS_ID: Final[int] = 0
_FLOOR_CLASS_ID: Final[int] = 1
_WALL_CLASS_ID: Final[int] = 2
_DOOR_CLASS_ID: Final[int] = 6
_LONGITUDINAL_GAP_MAX_M: Final[float] = 2.50


class WallCandidate(BaseModel):
    """Pre-graph planar wall segment with measured or inferred thickness."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    wall_id: str
    storey_id: str
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    thickness: float
    thickness_source: Literal["measured_dual_face", "inferred_default"]
    normal_xy: tuple[float, float]
    supporting_indices: np.ndarray


@dataclass
class _FaceSegment:
    n_xy: np.ndarray
    centroid_xy: np.ndarray
    u_min: float
    u_max: float
    start_xy: np.ndarray
    end_xy: np.ndarray
    indices: np.ndarray


def _normalize_2d(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return np.array([1.0, 0.0], dtype=np.float64)
    return (vec / norm).astype(np.float64)


def _fit_3d_plane_oriented(
    pts: np.ndarray,
    nrms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 3D SVD plane to points and orient normal toward majority point normals."""
    mean_pt = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - mean_pt, full_matrices=False)
    n_3d = vh[-1].astype(np.float64)
    n_3d /= max(float(np.linalg.norm(n_3d)), 1e-12)
    if float(np.sum(nrms @ n_3d)) < 0.0:
        n_3d = -n_3d
    return mean_pt, n_3d


def _split_longitudinal_runs(
    u_vals: np.ndarray,
    global_indices: np.ndarray,
    min_points: int,
    max_gap_m: float = _LONGITUDINAL_GAP_MAX_M,
) -> list[tuple[np.ndarray, float, float]]:
    """Split a planar face along u whenever gap exceeds max_gap_m."""
    if len(u_vals) == 0:
        return []
    order = np.argsort(u_vals)
    u_sorted = u_vals[order]
    idx_sorted = global_indices[order]
    splits = np.flatnonzero(np.diff(u_sorted) > max_gap_m) + 1
    u_chunks = np.split(u_sorted, splits)
    idx_chunks = np.split(idx_sorted, splits)

    runs: list[tuple[np.ndarray, float, float]] = []
    for uc, ic in zip(u_chunks, idx_chunks, strict=True):
        if len(ic) >= min_points:
            runs.append((ic.astype(np.int64), float(uc[0]), float(uc[-1])))
    return runs


def _generate_ransac_hypotheses(
    xy_centered: np.ndarray,
    nrms_xy: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate hybrid single-point-normal and normal-compatible 2-point hypotheses."""
    m = len(xy_centered)
    h_normals: list[np.ndarray] = []
    h_offsets: list[np.ndarray] = []

    # 1. Single-point-normal hypotheses
    n_single = min(512, m)
    if n_single == m:
        idx1 = np.arange(m, dtype=np.int64)
    else:
        idx1 = rng.choice(m, size=n_single, replace=False)
    n1 = nrms_xy[idx1].astype(np.float64)
    n1_norms = np.linalg.norm(n1, axis=1)
    valid1 = n1_norms >= 1e-6
    if np.any(valid1):
        n1_u = (n1[valid1] / n1_norms[valid1, None]).astype(np.float32)
        off1 = np.sum(n1_u * xy_centered[idx1[valid1]], axis=1).astype(np.float32)
        h_normals.append(n1_u)
        h_offsets.append(off1)

    # 2. Normal-compatible 2-point pair hypotheses
    if m >= 2:
        n_pairs = 2048
        ia = rng.integers(0, m, size=n_pairs)
        ib = rng.integers(0, m, size=n_pairs)
        diff = xy_centered[ib].astype(np.float64) - xy_centered[ia].astype(np.float64)
        dists = np.linalg.norm(diff, axis=1)
        valid_d = dists >= 0.10
        if np.any(valid_d):
            ia = ia[valid_d]
            ib = ib[valid_d]
            diff = diff[valid_d]
            dists = dists[valid_d]
            n2 = np.column_stack((-diff[:, 1] / dists, diff[:, 0] / dists))
            n_sum = nrms_xy[ia].astype(np.float64) + nrms_xy[ib].astype(np.float64)
            flip = np.sum(n2 * n_sum, axis=1) < 0.0
            n2[flip] = -n2[flip]

            na_norm = np.maximum(np.linalg.norm(nrms_xy[ia], axis=1), 1e-6)
            nb_norm = np.maximum(np.linalg.norm(nrms_xy[ib], axis=1), 1e-6)
            dot_a = np.sum(n2 * (nrms_xy[ia] / na_norm[:, None]), axis=1)
            dot_b = np.sum(n2 * (nrms_xy[ib] / nb_norm[:, None]), axis=1)
            good2 = (dot_a > 0.7) & (dot_b > 0.7)
            if np.any(good2):
                n2_u = n2[good2][:512].astype(np.float32)
                ia_g = ia[good2][:512]
                off2 = np.sum(n2_u * xy_centered[ia_g], axis=1).astype(np.float32)
                h_normals.append(n2_u)
                h_offsets.append(off2)

    if not h_normals:
        return np.empty((0, 2), dtype=np.float32), np.empty(0, dtype=np.float32)
    return np.vstack(h_normals), np.concatenate(h_offsets)


def _extract_slice_faces(
    xyz: np.ndarray,
    normals: np.ndarray,
    slice_idx: np.ndarray,
    cfg: GeometryConfig,
    rng: np.random.Generator,
) -> list[_FaceSegment]:
    """Run vectorized normal-assisted iterative RANSAC on one horizontal slice."""
    n_slice = len(slice_idx)
    if n_slice < cfg.ransac_min_points:
        return []

    remaining = np.ones(n_slice, dtype=bool)
    faces: list[_FaceSegment] = []
    retried = False
    max_iters = max(64, n_slice // max(1, cfg.ransac_min_points) + 16)

    for _ in range(max_iters):
        n_rem = int(remaining.sum())
        if n_rem < cfg.ransac_min_points:
            break

        rem_local = np.flatnonzero(remaining)
        rem_global = slice_idx[rem_local]
        rem_pts = xyz[rem_global]
        rem_nrms = normals[rem_global]

        xy_mean = rem_pts[:, :2].mean(axis=0)
        xy_centered = (rem_pts[:, :2] - xy_mean[None, :]).astype(np.float32)

        if n_rem > 25_000:
            eval_sel = rng.choice(n_rem, size=25_000, replace=False)
            eval_xy = xy_centered[eval_sel]
            eval_nrms = rem_nrms[eval_sel, :2].astype(np.float32)
        else:
            eval_xy = xy_centered
            eval_nrms = rem_nrms[:, :2].astype(np.float32)

        h_normals, h_offsets = _generate_ransac_hypotheses(
            xy_centered, rem_nrms[:, :2], rng
        )
        if len(h_normals) == 0:
            break

        dists = np.abs(eval_xy @ h_normals.T - h_offsets[None, :])
        ndots = eval_nrms @ h_normals.T
        counts = np.sum((dists <= cfg.ransac_dist_m) & (ndots > 0.3), axis=0)

        top_k = min(5, len(counts))
        top_hyps = np.argpartition(counts, -top_k)[-top_k:]

        best_mask: np.ndarray | None = None
        best_count = -1
        for h_idx in top_hyps:
            n_h = h_normals[h_idx].astype(np.float64)
            n_h /= max(float(np.linalg.norm(n_h)), 1e-12)
            off_h = float(h_offsets[h_idx])
            perp = np.abs((rem_pts[:, :2] - xy_mean[None, :]) @ n_h - off_h)
            ndot = rem_nrms[:, :2] @ n_h
            mask = (perp <= cfg.ransac_dist_m) & (ndot > 0.3)
            cnt = int(mask.sum())
            if cnt > best_count:
                best_count = cnt
                best_mask = mask

        if best_mask is None or best_count < cfg.ransac_min_points:
            if not retried and n_rem >= 2 * cfg.ransac_min_points:
                retried = True
                continue
            break
        retried = False

        # Two-pass 3D SVD refit with same-side normal enforcement
        mean_pt, n_3d = _fit_3d_plane_oriented(rem_pts[best_mask], rem_nrms[best_mask])
        if abs(float(n_3d[2])) >= cfg.wall_normal_nz_max:
            remaining[rem_local[best_mask]] = False
            continue

        perp_dist = np.abs((rem_pts - mean_pt[None, :]) @ n_3d)
        same_side = (perp_dist <= cfg.ransac_dist_m) & ((rem_nrms @ n_3d) > 0.3)
        if int(same_side.sum()) < cfg.ransac_min_points:
            remaining[rem_local[best_mask]] = False
            continue

        mean_pt, n_3d = _fit_3d_plane_oriented(rem_pts[same_side], rem_nrms[same_side])
        if abs(float(n_3d[2])) >= cfg.wall_normal_nz_max:
            remaining[rem_local[same_side]] = False
            continue

        perp_dist = np.abs((rem_pts - mean_pt[None, :]) @ n_3d)
        same_side = (perp_dist <= cfg.ransac_dist_m) & ((rem_nrms @ n_3d) > 0.3)
        if int(same_side.sum()) < cfg.ransac_min_points:
            remaining[rem_local[same_side]] = False
            continue

        n_xy = _normalize_2d(n_3d[:2])
        u_dir = np.array([-n_xy[1], n_xy[0]], dtype=np.float64)
        c_xy = rem_pts[same_side, :2].mean(axis=0)
        u_vals = (rem_pts[same_side, :2] - c_xy[None, :]) @ u_dir

        runs = _split_longitudinal_runs(
            u_vals, rem_global[same_side], cfg.ransac_min_points
        )
        for run_idx, _u_min, _u_max in runs:
            pts_run = xyz[run_idx, :2]
            c_run = pts_run.mean(axis=0)
            u_run = (pts_run - c_run[None, :]) @ u_dir
            u0 = float(np.min(u_run))
            u1 = float(np.max(u_run))
            faces.append(
                _FaceSegment(
                    n_xy=n_xy.copy(),
                    centroid_xy=c_run,
                    u_min=u0,
                    u_max=u1,
                    start_xy=c_run + u0 * u_dir,
                    end_xy=c_run + u1 * u_dir,
                    indices=run_idx,
                )
            )

        remaining[rem_local[same_side]] = False

    return faces


def _strip_detached_tips(u_vals: np.ndarray) -> tuple[float, float]:
    """Strip isolated tip noise (< 5 points separated by > 0.15 m from main span)."""
    if len(u_vals) == 0:
        return 0.0, 0.0
    u_sorted = np.sort(u_vals)
    if len(u_sorted) < 5:
        return float(u_sorted[0]), float(u_sorted[-1])
    splits = np.flatnonzero(np.diff(u_sorted) > 0.15) + 1
    chunks = np.split(u_sorted, splits)
    kept = [c for c in chunks if len(c) >= 5]
    if not kept:
        kept = chunks
    return float(min(c[0] for c in kept)), float(max(c[-1] for c in kept))


def _vote_and_merge_faces(
    raw_faces: list[_FaceSegment],
    xyz: np.ndarray,
    normals: np.ndarray,
    cand_indices: np.ndarray,
    cfg: GeometryConfig,
) -> list[_FaceSegment]:
    """Merge coplanar same-side segments across slices and gather full-height support."""
    if not raw_faces:
        return []

    raw_faces_sorted = sorted(raw_faces, key=lambda f: len(f.indices), reverse=True)
    k = len(raw_faces_sorted)
    parent = list(range(k))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    cos_tol = float(np.cos(np.deg2rad(cfg.face_angle_tol_deg)))
    for i in range(k):
        fi = raw_faces_sorted[i]
        for j in range(i + 1, k):
            fj = raw_faces_sorted[j]
            if float(np.dot(fi.n_xy, fj.n_xy)) < cos_tol:
                continue
            n_avg = _normalize_2d(fi.n_xy + fj.n_xy)
            if abs(float(np.dot(fi.centroid_xy - fj.centroid_xy, n_avg))) > cfg.face_offset_tol_m:
                continue
            u_avg = np.array([-n_avg[1], n_avg[0]], dtype=np.float64)
            ai0 = float(np.dot(fi.start_xy, u_avg))
            ai1 = float(np.dot(fi.end_xy, u_avg))
            aj0 = float(np.dot(fj.start_xy, u_avg))
            aj1 = float(np.dot(fj.end_xy, u_avg))
            a_lo, a_hi = min(ai0, ai1), max(ai0, ai1)
            b_lo, b_hi = min(aj0, aj1), max(aj0, aj1)
            gap = max(a_lo, b_lo) - min(a_hi, b_hi)
            if gap <= _LONGITUDINAL_GAP_MAX_M:
                union(i, j)

    clusters: dict[int, list[_FaceSegment]] = {}
    for i, f in enumerate(raw_faces_sorted):
        clusters.setdefault(find(i), []).append(f)

    cand_xy = xyz[cand_indices, :2]
    cand_nrms_xy = normals[cand_indices, :2]

    merged_faces: list[_FaceSegment] = []
    for cluster in clusters.values():
        merged_idx = np.unique(np.concatenate([seg.indices for seg in cluster])).astype(np.int64)
        pts_xy = xyz[merged_idx, :2]
        c_xy = pts_xy.mean(axis=0)

        _, _, vh = np.linalg.svd(pts_xy - c_xy[None, :], full_matrices=False)
        u_dir = _normalize_2d(vh[0])
        n_xy = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)

        mean_nrm_xy = normals[merged_idx, :2].sum(axis=0)
        if float(np.dot(n_xy, mean_nrm_xy)) < 0.0:
            n_xy = -n_xy
        u_dir = np.array([-n_xy[1], n_xy[0]], dtype=np.float64)

        u_vals = (pts_xy - c_xy[None, :]) @ u_dir
        u_min, u_max = _strip_detached_tips(u_vals)
        if (u_max - u_min) < 0.05:
            continue

        # Gather full-height Branch B supporting points across all heights (incl. between slices)
        perp_cand = np.abs((cand_xy - c_xy[None, :]) @ n_xy)
        u_cand = (cand_xy - c_xy[None, :]) @ u_dir
        ndot_cand = cand_nrms_xy @ n_xy
        full_mask = (
            (perp_cand <= cfg.face_offset_tol_m)
            & (u_cand >= (u_min - 0.02))
            & (u_cand <= (u_max + 0.02))
            & (ndot_cand > 0.3)
        )
        support_idx = np.unique(
            np.concatenate([merged_idx, cand_indices[full_mask]])
        ).astype(np.int64)

        merged_faces.append(
            _FaceSegment(
                n_xy=n_xy,
                centroid_xy=c_xy,
                u_min=u_min,
                u_max=u_max,
                start_xy=c_xy + u_min * u_dir,
                end_xy=c_xy + u_max * u_dir,
                indices=support_idx,
            )
        )

    return merged_faces


def _gather_storey_slab_xy(
    xyz: np.ndarray,
    normals: np.ndarray | None,
    labels: np.ndarray | None,
    storey: StoreyModel,
) -> np.ndarray:
    """Gather XY points belonging to this storey's floor or ceiling for alcove checks."""
    z = xyz[:, 2]
    in_storey_band = (z >= storey.z_floor - 0.10) & (z <= storey.z_ceiling + 0.10)
    if labels is not None:
        slab_mask = in_storey_band & ((labels == _FLOOR_CLASS_ID) | (labels == _CEILING_CLASS_ID))
        if int(slab_mask.sum()) > 0:
            return xyz[slab_mask, :2]
    if normals is not None:
        near_slab = (np.abs(z - storey.z_floor) <= 0.10) | (np.abs(z - storey.z_ceiling) <= 0.10)
        slab_mask = near_slab & (np.abs(normals[:, 2]) > 0.85)
        if int(slab_mask.sum()) > 0:
            return xyz[slab_mask, :2]
    near_slab = (np.abs(z - storey.z_floor) <= 0.05) | (np.abs(z - storey.z_ceiling) <= 0.05)
    return xyz[near_slab, :2]


def _point_on_face_at_u(
    face: _FaceSegment,
    u_pair: np.ndarray,
    u_target: float,
) -> np.ndarray:
    u_face = np.array([-face.n_xy[1], face.n_xy[0]], dtype=np.float64)
    denom = float(np.dot(u_face, u_pair))
    if abs(denom) < 1e-6:
        return face.centroid_xy
    s = (u_target - float(np.dot(face.centroid_xy, u_pair))) / denom
    return face.centroid_xy + s * u_face


def extract_walls_for_storey(
    cloud: PointCloudBatch,
    storey: StoreyModel,
    trimmed_indices: np.ndarray | None = None,
    cfg: GeometryConfig | None = None,
) -> list[WallCandidate]:
    """Extract dual-face and single-sided wall candidates for a detected storey."""
    cfg = cfg or GeometryConfig()
    xyz = np.asarray(cloud.xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
        raise ValueError("cloud.xyz must be a non-empty (N, 3) array")

    if trimmed_indices is None:
        trimmed_indices = trim_storey_slab_bands(cloud, storey, cfg.slab_trim_m)
    else:
        trimmed_indices = np.asarray(trimmed_indices, dtype=np.int64)

    if len(trimmed_indices) == 0:
        return []

    normals_were_estimated = cloud.normals is None
    if not normals_were_estimated:
        normals = np.asarray(cloud.normals, dtype=np.float64)
        if normals.shape != xyz.shape:
            raise ValueError(f"Expected normals shape {xyz.shape}, got {normals.shape}")
    else:
        logger.warning("cloud.normals is None; estimating normals via Open3D for trimmed points.")
        normals = np.zeros_like(xyz, dtype=np.float64)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz[trimmed_indices])
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
        )
        if len(trimmed_indices) > 3:
            pcd.orient_normals_consistent_tangent_plane(k=min(15, len(trimmed_indices) - 1))
        normals[trimmed_indices] = np.asarray(pcd.normals, dtype=np.float64)

    labels = np.asarray(cloud.semantic_labels) if cloud.semantic_labels is not None else None
    if labels is not None:
        if labels.shape != (len(xyz),):
            raise ValueError(f"Expected semantic_labels shape ({len(xyz)},), got {labels.shape}")
        trim_labels = labels[trimmed_indices]
        sem_mask = (trim_labels == _WALL_CLASS_ID) | (trim_labels == _DOOR_CLASS_ID)
    else:
        logger.warning(
            "cloud.semantic_labels is None; falling back to vertical normal filtering only."
        )
        sem_mask = np.ones(len(trimmed_indices), dtype=bool)

    norm_mask = np.abs(normals[trimmed_indices, 2]) < cfg.wall_normal_nz_max
    cand_indices = trimmed_indices[sem_mask & norm_mask]
    if len(cand_indices) < cfg.ransac_min_points:
        return []

    z_valid_lo = float(storey.z_floor) + float(cfg.slab_trim_m)
    z_valid_hi = float(storey.z_ceiling) - float(cfg.slab_trim_m)
    half_band = 0.5 * float(cfg.slice_band_m)

    rng = np.random.default_rng(42)
    raw_faces: list[_FaceSegment] = []
    cand_z = xyz[cand_indices, 2]

    for h in cfg.slice_heights_m:
        s_lo = max(z_valid_lo, float(storey.z_floor) + float(h) - half_band)
        s_hi = min(z_valid_hi, float(storey.z_floor) + float(h) + half_band)
        if (s_hi - s_lo) < 0.05:
            continue
        slice_idx = cand_indices[(cand_z >= s_lo) & (cand_z <= s_hi)]
        if len(slice_idx) >= cfg.ransac_min_points:
            raw_faces.extend(_extract_slice_faces(xyz, normals, slice_idx, cfg, rng))

    if not raw_faces:
        return []

    faces = _vote_and_merge_faces(raw_faces, xyz, normals, cand_indices, cfg)
    if not faces:
        return []

    slab_xy = _gather_storey_slab_xy(
        xyz,
        normals if cloud.normals is not None else None,
        labels,
        storey,
    )

    t_min, t_max = float(cfg.thickness_range_m[0]), float(cfg.thickness_range_m[1])
    abs_dot_max = abs(float(cfg.opposing_dot_max))
    # Evaluate opposing-normal face pairs (or parallel-normal pairs when normals were estimated)
    candidate_pairs: list[tuple[float, int, int, np.ndarray, np.ndarray, float, float, float]] = []
    n_faces = len(faces)

    for i in range(n_faces):
        fi = faces[i]
        for j in range(i + 1, n_faces):
            fj = faces[j]
            dot_n = float(np.dot(fi.n_xy, fj.n_xy))
            if normals_were_estimated:
                if abs(dot_n) <= abs_dot_max:
                    continue
            elif dot_n >= cfg.opposing_dot_max:
                continue

            if dot_n < 0.0:
                n_pair = _normalize_2d(fi.n_xy - fj.n_xy)
            else:
                n_pair = _normalize_2d(fi.n_xy + fj.n_xy)
            u_pair = np.array([-n_pair[1], n_pair[0]], dtype=np.float64)

            ui0 = float(np.dot(fi.start_xy, u_pair))
            ui1 = float(np.dot(fi.end_xy, u_pair))
            uj0 = float(np.dot(fj.start_xy, u_pair))
            uj1 = float(np.dot(fj.end_xy, u_pair))
            i_lo, i_hi = min(ui0, ui1), max(ui0, ui1)
            j_lo, j_hi = min(uj0, uj1), max(uj0, uj1)
            ov_start = max(i_lo, j_lo)
            ov_end = min(i_hi, j_hi)
            ov_len = ov_end - ov_start

            len_i = i_hi - i_lo
            len_j = j_hi - j_lo
            min_req_ov = min(0.25, 0.30 * min(len_i, len_j))
            if ov_len <= 0.0 or ov_len < min_req_ov:
                continue

            u_mid = 0.5 * (ov_start + ov_end)
            p_i = _point_on_face_at_u(fi, u_pair, u_mid)
            p_j = _point_on_face_at_u(fj, u_pair, u_mid)
            signed_sep = float(np.dot(p_i - p_j, n_pair))
            thickness = abs(signed_sep)
            if not (t_min <= thickness <= t_max):
                continue

            # Reject face-to-face empty alcoves/corridors containing floor/ceiling points.
            # When normals were estimated, normal sign is unreliable so always check interior strip.
            if (normals_were_estimated or signed_sep < 0.0) and len(slab_xy) > 0 and ov_len > 0.12:
                v_i = float(np.dot(p_i, n_pair))
                v_j = float(np.dot(p_j, n_pair))
                v_lo, v_hi = min(v_i, v_j) + 0.02, max(v_i, v_j) - 0.02
                if v_hi > v_lo:
                    u_slab = slab_xy @ u_pair
                    v_slab = slab_xy @ n_pair
                    inside = (
                        (u_slab >= ov_start + 0.05)
                        & (u_slab <= ov_end - 0.05)
                        & (v_slab >= v_lo)
                        & (v_slab <= v_hi)
                    )
                    if int(np.sum(inside)) >= 5:
                        continue

            score = ov_len * abs(dot_n) - 0.2 * thickness
            u_union_min = min(i_lo, j_lo)
            u_union_max = max(i_hi, j_hi)
            center_offset = 0.5 * float(np.dot(p_i + p_j, n_pair))
            candidate_pairs.append(
                (score, i, j, n_pair, u_pair, center_offset, u_union_min, u_union_max)
            )

    candidate_pairs.sort(key=lambda item: item[0], reverse=True)

    used_faces: set[int] = set()
    # Store matched dual-face records so split opposing faces can be absorbed
    # Each entry: (start_xy, end_xy, thickness, source, normal_xy, indices, face_i, face_j)
    dual_records: list[dict[str, object]] = []

    for _, i, j, n_pair, u_pair, center_offset, u_min, u_max in candidate_pairs:
        if i in used_faces or j in used_faces:
            continue
        used_faces.add(i)
        used_faces.add(j)
        fi, fj = faces[i], faces[j]
        u_mid = 0.5 * (u_min + u_max)
        p_i = _point_on_face_at_u(fi, u_pair, u_mid)
        p_j = _point_on_face_at_u(fj, u_pair, u_mid)
        thickness = abs(float(np.dot(p_i - p_j, n_pair)))

        start_xy = center_offset * n_pair + u_min * u_pair
        end_xy = center_offset * n_pair + u_max * u_pair
        supp = np.unique(np.concatenate([fi.indices, fj.indices])).astype(np.int64)
        dual_records.append(
            {
                "start_xy": start_xy,
                "end_xy": end_xy,
                "thickness": thickness,
                "normal_xy": n_pair,
                "u_pair": u_pair,
                "center_offset": center_offset,
                "u_min": u_min,
                "u_max": u_max,
                "supporting_indices": supp,
                "fi": fi,
                "fj": fj,
            }
        )

    # Multi-room split-face absorption: attach unmatched coplanar face chunks onto matched walls
    cos_tol = float(np.cos(np.deg2rad(cfg.face_angle_tol_deg)))
    absorbed_faces: set[int] = set()
    for k in range(n_faces):
        if k in used_faces:
            continue
        fk = faces[k]
        len_k = float(np.linalg.norm(fk.end_xy - fk.start_xy))
        if len_k < 1e-6:
            continue
        for rec in dual_records:
            fi = rec["fi"]
            fj = rec["fj"]
            assert isinstance(fi, _FaceSegment) and isinstance(fj, _FaceSegment)
            matches_side = False
            for f_ref in (fi, fj):
                dot_k = float(np.dot(fk.n_xy, f_ref.n_xy))
                if normals_were_estimated:
                    if abs(dot_k) < cos_tol:
                        continue
                    n_k_aligned = fk.n_xy if dot_k >= 0.0 else -fk.n_xy
                else:
                    if dot_k < cos_tol:
                        continue
                    n_k_aligned = fk.n_xy
                n_avg = _normalize_2d(n_k_aligned + f_ref.n_xy)
                perp_off = abs(float(np.dot(fk.centroid_xy - f_ref.centroid_xy, n_avg)))
                if perp_off <= cfg.face_offset_tol_m:
                    matches_side = True
                    break
            if not matches_side:
                continue

            u_pair = rec["u_pair"]
            assert isinstance(u_pair, np.ndarray)
            uk0 = float(np.dot(fk.start_xy, u_pair))
            uk1 = float(np.dot(fk.end_xy, u_pair))
            k_lo, k_hi = min(uk0, uk1), max(uk0, uk1)
            w_lo = float(rec["u_min"])  # type: ignore[arg-type]
            w_hi = float(rec["u_max"])  # type: ignore[arg-type]
            ov = min(k_hi, w_hi) - max(k_lo, w_lo)
            if ov >= 0.5 * (k_hi - k_lo):
                prev_supp = rec["supporting_indices"]
                assert isinstance(prev_supp, np.ndarray)
                rec["supporting_indices"] = np.unique(
                    np.concatenate([prev_supp, fk.indices])
                ).astype(np.int64)
                absorbed_faces.add(k)
                break

    raw_candidates: list[dict[str, object]] = []
    for rec in dual_records:
        start_xy = rec["start_xy"]
        end_xy = rec["end_xy"]
        n_pair = rec["normal_xy"]
        assert isinstance(start_xy, np.ndarray)
        assert isinstance(end_xy, np.ndarray)
        assert isinstance(n_pair, np.ndarray)
        if float(np.linalg.norm(end_xy - start_xy)) < 0.05:
            continue
        raw_candidates.append(
            {
                "start_xy": (float(start_xy[0]), float(start_xy[1])),
                "end_xy": (float(end_xy[0]), float(end_xy[1])),
                "thickness": float(rec["thickness"]),  # type: ignore[arg-type]
                "thickness_source": "measured_dual_face",
                "normal_xy": (float(n_pair[0]), float(n_pair[1])),
                "supporting_indices": rec["supporting_indices"],
            }
        )

    # Unpaired single-sided fallback
    default_t = float(cfg.default_single_wall_thickness_m)
    for k in range(n_faces):
        if k in used_faces or k in absorbed_faces:
            continue
        fk = faces[k]
        n_xy = fk.n_xy
        shift_vec = (-0.5 * default_t) * n_xy
        start_xy = fk.start_xy + shift_vec
        end_xy = fk.end_xy + shift_vec
        if float(np.linalg.norm(end_xy - start_xy)) < 0.05:
            continue
        raw_candidates.append(
            {
                "start_xy": (float(start_xy[0]), float(start_xy[1])),
                "end_xy": (float(end_xy[0]), float(end_xy[1])),
                "thickness": default_t,
                "thickness_source": "inferred_default",
                "normal_xy": (float(n_xy[0]), float(n_xy[1])),
                "supporting_indices": fk.indices.astype(np.int64),
            }
        )

    # Canonical endpoint order and deterministic sorting
    for cand in raw_candidates:
        s_xy = cand["start_xy"]
        e_xy = cand["end_xy"]
        assert isinstance(s_xy, tuple) and isinstance(e_xy, tuple)
        if (round(e_xy[0], 6), round(e_xy[1], 6)) < (round(s_xy[0], 6), round(s_xy[1], 6)):
            cand["start_xy"], cand["end_xy"] = e_xy, s_xy

    raw_candidates.sort(
        key=lambda c: (
            round(c["start_xy"][0], 4),  # type: ignore[index]
            round(c["start_xy"][1], 4),  # type: ignore[index]
            round(c["end_xy"][0], 4),  # type: ignore[index]
            round(c["end_xy"][1], 4),  # type: ignore[index]
        )
    )

    return [
        WallCandidate(
            wall_id=f"{storey.storey_id}-W-{idx + 1:03d}",
            storey_id=storey.storey_id,
            start_xy=cand["start_xy"],  # type: ignore[arg-type]
            end_xy=cand["end_xy"],  # type: ignore[arg-type]
            thickness=float(cand["thickness"]),  # type: ignore[arg-type]
            thickness_source=cand["thickness_source"],  # type: ignore[arg-type]
            normal_xy=cand["normal_xy"],  # type: ignore[arg-type]
            supporting_indices=cand["supporting_indices"],  # type: ignore[arg-type]
        )
        for idx, cand in enumerate(raw_candidates)
    ]
