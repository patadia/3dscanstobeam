"""Stage 4b: Hybrid 3-signal open/closed door detector with furniture occlusion rejection."""

from __future__ import annotations

import math

import cv2
import numpy as np
from sklearn.cluster import DBSCAN

from scan2bim.config import OpeningsConfig
from scan2bim.openings.wall_unroller import DOOR_CLASS_ID, UnrolledWallGrid, unroll_wall
from scan2bim.schemas import DoorElement, PointCloudBatch, StoreyModel, WallElement

FLOOR_CLASS_ID = 1


def _extract_runs(mask_1d: np.ndarray, bridge_gap: int = 0) -> list[tuple[int, int]]:
    """Extract contiguous [start, end) index runs from a 1D boolean mask."""
    arr = np.asarray(mask_1d, dtype=np.uint8)
    if arr.size == 0:
        return []
    if bridge_gap > 0:
        k = np.ones((1, bridge_gap + 1), dtype=np.uint8)
        arr = cv2.morphologyEx(arr.reshape(1, -1), cv2.MORPH_CLOSE, k).ravel()

    padded = np.concatenate(([0], (arr > 0).astype(np.uint8), [0]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def _fit_plane_ransac_svd(
    pts: np.ndarray,
    dist_thresh: float = 0.02,
    num_iters: int = 100,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Deterministic 3-point RANSAC + SVD refinement in local (u, v, z) space."""
    n_pts = len(pts)
    if n_pts < 10:
        return None

    rng = np.random.default_rng(0)
    best_inliers = np.zeros(n_pts, dtype=bool)
    best_count = 0

    for _ in range(num_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-8:
            continue
        normal = normal / norm_len
        dists = np.abs((pts - p0) @ normal)
        inliers = dists <= dist_thresh
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_count < 10:
        return None

    inlier_pts = pts[best_inliers]
    centroid = np.mean(inlier_pts, axis=0)
    centered = inlier_pts - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)

    final_dists = np.abs((pts - centroid) @ normal)
    final_inliers = final_dists <= dist_thresh
    inlier_ratio = float(np.count_nonzero(final_inliers)) / float(n_pts)
    return centroid, normal, inlier_ratio


def _check_floor_continuity(
    u_box: np.ndarray,
    v_box: np.ndarray,
    z_box: np.ndarray,
    labels_box: np.ndarray | None,
    nz_box: np.ndarray | None,
    u1: float,
    u2: float,
    wall_thickness: float,
) -> tuple[bool, float]:
    """Signal (a): Verify continuous floor points passing through doorway threshold."""
    half_t = 0.5 * wall_thickness
    v_lim = max(half_t + 0.10, 0.25)
    roi = (
        (u_box >= u1 + 0.05)
        & (u_box <= u2 - 0.05)
        & (np.abs(z_box) <= 0.05)
        & (np.abs(v_box) <= v_lim)
    )
    if not np.any(roi):
        return False, 0.0

    z_r = z_box[roi]
    u_r = u_box[roi]
    v_r = v_box[roi]

    if labels_box is not None and nz_box is not None:
        is_floor = (labels_box[roi] == FLOOR_CLASS_ID) | (np.abs(nz_box[roi]) >= 0.75)
    elif labels_box is not None:
        is_floor = (labels_box[roi] == FLOOR_CLASS_ID) | (np.abs(z_r) <= 0.03)
    elif nz_box is not None:
        is_floor = np.abs(nz_box[roi]) >= 0.75
    else:
        is_floor = np.abs(z_r) <= 0.03

    if not np.any(is_floor):
        return False, 0.0

    u_fl = u_r[is_floor]
    v_fl = v_r[is_floor]

    v_core_half = max(half_t - 0.015, 0.04)
    core_count = int(np.count_nonzero(np.abs(v_fl) <= v_core_half))
    if core_count < 15:
        return False, 0.0

    # Width (u) continuity across 5 equal bins
    u_lo = u1 + 0.05
    u_hi = u2 - 0.05
    if u_hi <= u_lo:
        return False, 0.0
    in_width_band = np.abs(v_fl) <= half_t + 0.02
    if not np.any(in_width_band):
        return False, 0.0
    edges = np.linspace(u_lo, u_hi, 6)
    hist, _ = np.histogram(u_fl[in_width_band], bins=edges)
    covered_bins = int(np.count_nonzero(hist > 0))
    if covered_bins < 3:
        return False, 0.0

    # Through-thickness (v) span crossing both sides of wall centerline
    v_min = float(np.min(v_fl))
    v_max = float(np.max(v_fl))
    min_span = min(0.60 * wall_thickness, 0.12)
    crosses_threshold = (
        v_min < 0.0
        and v_max > 0.0
        and v_min < (half_t - 0.02)
        and v_max > -(half_t - 0.02)
        and (v_max - v_min) >= min_span
    )
    if not crosses_threshold:
        return False, 0.0

    # Require genuine v-traversal across the wall centerline (prevents two opposite rooms
    # separated by a solid wall core from faking a doorway threshold)
    center_half = max(0.035, 0.25 * wall_thickness)
    has_center_pts = int(np.count_nonzero(np.abs(v_fl) <= center_half)) >= 5
    v_band = np.sort(v_fl[np.abs(v_fl) <= half_t + 0.05])
    core_lo = -0.5 * half_t
    core_hi = 0.5 * half_t
    no_core_gap = False
    if v_band.size >= 2 and float(v_band[0]) <= core_lo and float(v_band[-1]) >= core_hi:
        seg_mask = (v_band[1:] >= core_lo) & (v_band[:-1] <= core_hi)
        if np.any(seg_mask):
            no_core_gap = float(np.max(np.diff(v_band)[seg_mask])) <= 0.08
    if not (has_center_pts or no_core_gap):
        return False, 0.0

    score = min(1.0, 0.5 * (covered_bins / 5.0) + 0.5 * min(core_count / 60.0, 1.0))
    return True, float(score)


def _check_angled_door_leaf(
    u_box: np.ndarray,
    v_box: np.ndarray,
    z_box: np.ndarray,
    u1: float,
    u2: float,
    z_top: float,
    wall_thickness: float,
) -> tuple[bool, float, list[tuple[np.ndarray, np.ndarray]]]:
    """Signal (b): Verify an angled planar door-leaf cluster hinged near a jamb."""
    half_t = 0.5 * wall_thickness
    width = u2 - u1
    confirmed_planes: list[tuple[np.ndarray, np.ndarray]] = []
    best_score = 0.0

    for u_jamb in (u1, u2):
        for side in (1.0, -1.0):
            roi = (
                (np.abs(u_box - u_jamb) <= min(width, 1.15) + 0.15)
                & (side * v_box >= half_t + 0.05)
                & (side * v_box <= half_t + 1.25)
                & (z_box >= 0.10)
                & (z_box <= z_top - 0.05)
            )
            if int(np.count_nonzero(roi)) < 80:
                continue

            pts = np.column_stack((u_box[roi], v_box[roi], z_box[roi]))
            if len(pts) > 5000:
                idx_sub = np.linspace(0, len(pts) - 1, 5000, dtype=np.int64)
                pts_cluster = pts[idx_sub]
            else:
                pts_cluster = pts

            labels = DBSCAN(eps=0.06, min_samples=15).fit_predict(pts_cluster)
            unique_lbls, counts = np.unique(labels, return_counts=True)
            valid = unique_lbls != -1
            if not np.any(valid):
                continue

            order = np.argsort(-counts[valid])
            candidate_lbls = unique_lbls[valid][order][:2]

            for lbl in candidate_lbls:
                cluster_pts = pts_cluster[labels == lbl]
                if len(cluster_pts) < 80:
                    continue

                z_span = float(
                    np.percentile(cluster_pts[:, 2], 95) - np.percentile(cluster_pts[:, 2], 5)
                )
                if z_span < 1.30:
                    continue

                outward = float(np.percentile(side * cluster_pts[:, 1], 95) - half_t)
                if outward < 0.30:
                    continue

                hinge_dists = np.hypot(
                    cluster_pts[:, 0] - u_jamb,
                    side * cluster_pts[:, 1] - half_t,
                )
                if float(np.min(hinge_dists)) > 0.18:
                    continue

                fit = _fit_plane_ransac_svd(cluster_pts, dist_thresh=0.02, num_iters=100)
                if fit is None:
                    continue
                centroid, normal, inlier_ratio = fit
                if inlier_ratio < 0.70:
                    continue

                nu, nv, nz = float(normal[0]), float(normal[1]), float(normal[2])
                if abs(nz) >= 0.25:
                    continue
                if abs(nv) >= 0.94:
                    continue

                t_len = math.hypot(nu, nv)
                if t_len < 1e-6:
                    continue
                t_leaf = np.array([-nv / t_len, nu / t_len], dtype=np.float64)
                proj_t = cluster_pts[:, :2] @ t_leaf
                leaf_length = float(np.percentile(proj_t, 95) - np.percentile(proj_t, 5))
                if leaf_length < max(0.45, 0.45 * width):
                    continue

                confirmed_planes.append((centroid, normal))
                len_ratio = min(leaf_length / max(width, 0.70), 1.0)
                score = min(1.0, 0.5 * inlier_ratio + 0.5 * len_ratio)
                best_score = max(best_score, float(score))

    return len(confirmed_planes) > 0, best_score, confirmed_planes


def _is_corridor_blocked(
    u_box: np.ndarray,
    v_box: np.ndarray,
    z_box: np.ndarray,
    u1: float,
    u2: float,
    wall_thickness: float,
    leaf_planes: list[tuple[np.ndarray, np.ndarray]],
) -> bool:
    """Reject openings whose interior corridor is blocked by non-leaf furniture."""
    if u2 - u1 <= 0.22:
        return True

    half_t = 0.5 * wall_thickness
    corridor = (
        (u_box >= u1 + 0.10)
        & (u_box <= u2 - 0.10)
        & (z_box >= 0.15)
        & (z_box <= 1.80)
        & (np.abs(v_box) <= half_t + 0.85)
    )
    if int(np.count_nonzero(corridor)) < 40:
        return False

    pts = np.column_stack((u_box[corridor], v_box[corridor], z_box[corridor]))
    non_leaf = np.ones(len(pts), dtype=bool)
    for centroid, normal in leaf_planes:
        dists = np.abs((pts - centroid) @ normal)
        non_leaf &= dists > 0.04

    pts_rem = pts[non_leaf]
    if len(pts_rem) < 40:
        return False

    edges = np.linspace(u1 + 0.10, u2 - 0.10, 11)
    hist, _ = np.histogram(pts_rem[:, 0], bins=edges)
    frac_covered = float(np.count_nonzero(hist > 0)) / 10.0
    return frac_covered >= 0.40


def _detect_open_candidates(
    cloud: PointCloudBatch,
    unrolled: UnrolledWallGrid,
    wall: WallElement,
    storey: StoreyModel,
    cfg: OpeningsConfig,
    local_u: np.ndarray,
    local_v: np.ndarray,
    local_z: np.ndarray,
    local_idx: np.ndarray,
) -> list[tuple[float, float, float, float, str, float]]:
    """Detect open-door candidates returning (u1, u2, z_bot, z_top, state, confidence)."""
    grid = unrolled.grid
    height, width = grid.shape[:2]
    res_m = float(unrolled.res_m)
    z_span = float(storey.z_ceiling - storey.z_floor)
    r0_offset = 0

    half_t = 0.5 * max(float(wall.thickness), 0.0)
    c0 = grid[:, :, 0]
    if local_u.size > 0:
        wall_core_pts = (
            (local_z >= 0.0)
            & (local_z <= z_span)
            & (np.abs(local_v) <= half_t + 0.04)
        )
        if np.any(wall_core_pts):
            cols_w = np.clip(
                np.floor((local_u[wall_core_pts] - float(unrolled.u_min)) / res_m).astype(np.int64),
                0,
                width - 1,
            )
            rows_w = np.clip(
                r0_offset + np.floor(local_z[wall_core_pts] / res_m).astype(np.int64),
                0,
                height - 1,
            )
            pix_w = rows_w * width + cols_w
            cnt_w = np.bincount(pix_w, minlength=height * width).astype(np.float32)
            nz_w = cnt_w[cnt_w > 0]
            ref_w = max(float(np.median(nz_w)), 1.0) if nz_w.size > 0 else 1.0
            c0_wall = np.clip(cnt_w / ref_w, 0.0, 1.0).reshape(height, width)
            m_occ = (c0_wall >= 0.15).astype(np.uint8)
        else:
            m_occ = np.zeros((height, width), dtype=np.uint8)
    else:
        m_occ = (c0 >= 0.15).astype(np.uint8)
    m_occ = cv2.morphologyEx(m_occ, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    m_void = m_occ == 0

    r_mid_lo = r0_offset + min(max(height - r0_offset - 1, 0), int(round(0.25 / res_m)))
    r_mid_hi = min(height, r0_offset + int(round(1.75 / res_m)))
    if r_mid_hi <= r_mid_lo:
        return []

    void_frac = np.mean(m_void[r_mid_lo:r_mid_hi, :], axis=0)
    runs = _extract_runs(void_frac >= 0.80, bridge_gap=2)
    if not runs:
        return []

    w_min, w_max = float(cfg.door_width_range_m[0]), float(cfg.door_width_range_m[1])
    h_min, h_max = float(cfg.door_height_range_m[0]), float(cfg.door_height_range_m[1])

    # Pre-project cloud points in expanded wall box for 3D confirmation
    xyz = np.asarray(cloud.xyz, dtype=np.float64)
    start_xy = np.array(unrolled.start_xy, dtype=np.float64)
    u_dir = np.array(unrolled.u_dir, dtype=np.float64)
    v_dir = np.array(unrolled.v_dir, dtype=np.float64)
    end_xy = start_xy + u_dir * float(unrolled.u_max)

    pad = half_t + 1.35
    box_mask = (
        (xyz[:, 0] >= min(start_xy[0], end_xy[0]) - pad)
        & (xyz[:, 0] <= max(start_xy[0], end_xy[0]) + pad)
        & (xyz[:, 1] >= min(start_xy[1], end_xy[1]) - pad)
        & (xyz[:, 1] <= max(start_xy[1], end_xy[1]) + pad)
        & (xyz[:, 2] >= float(storey.z_floor) - 0.10)
        & (xyz[:, 2] <= float(storey.z_ceiling) + 0.10)
    )
    box_idx = np.flatnonzero(box_mask)
    rel_box = xyz[box_idx, :2] - start_xy
    u_box = rel_box @ u_dir
    v_box = rel_box @ v_dir
    z_box = xyz[box_idx, 2] - float(storey.z_floor)

    labels_box = (
        np.asarray(cloud.semantic_labels[box_idx]) if cloud.semantic_labels is not None else None
    )
    nz_box = (
        np.asarray(cloud.normals[box_idx, 2], dtype=np.float64)
        if cloud.normals is not None
        else None
    )

    non_horiz = (
        (np.abs(cloud.normals[local_idx, 2]) < 0.65)
        if (cloud.normals is not None and local_idx.size > 0)
        else np.ones(local_idx.size, dtype=bool)
    )
    non_door_lbl = (
        (np.asarray(cloud.semantic_labels[local_idx]) != DOOR_CLASS_ID)
        if (cloud.semantic_labels is not None and local_idx.size > 0)
        else np.ones(local_idx.size, dtype=bool)
    )
    wall_face_pure = non_horiz & non_door_lbl & (np.abs(local_v) <= half_t + 0.025)
    wall_face_tight = non_horiz & (np.abs(local_v) <= half_t + 0.025)
    wall_face_wide = non_horiz & (np.abs(local_v) <= half_t + 0.06)

    candidates: list[tuple[float, float, float, float, str, float]] = []

    for c1, c2 in runs:
        coarse_w = (c2 - c1) * res_m
        if not ((w_min - 0.04) <= coarse_w <= (w_max + 0.04)):
            continue

        left_strip = m_occ[r_mid_lo:r_mid_hi, max(0, c1 - 15) : c1]
        right_strip = m_occ[r_mid_lo:r_mid_hi, c2 : min(width, c2 + 15)]
        n_l = left_strip.shape[1]
        n_r = right_strip.shape[1]
        if n_l >= 5 and n_r >= 5:
            mean_l = float(np.mean(left_strip))
            mean_r = float(np.mean(right_strip))
            if max(mean_l, mean_r) < 0.45 or 0.5 * (mean_l + mean_r) < 0.35:
                continue
        elif n_l >= 5:
            if float(np.mean(left_strip)) < 0.50:
                continue
        elif n_r >= 5:
            if float(np.mean(right_strip)) < 0.50:
                continue
        else:
            continue

        # Lintel z_top scan
        c_in_l = c1 + 2 if (c2 - c1) > 4 else c1
        c_in_r = c2 - 2 if (c2 - c1) > 4 else c2
        row_occ = np.mean(m_occ[:, c_in_l:c_in_r], axis=1)
        r_scan_start = min(height - 1, r0_offset + int(round(1.50 / res_m)))
        r_top = height
        for r in range(r_scan_start, height):
            if row_occ[r] >= 0.35 and float(np.mean(row_occ[r : min(height, r + 5)])) >= 0.50:
                r_top = r
                break
        z_top_c = min(z_span, max(0.0, (r_top - r0_offset) * res_m))

        u1_c = float(unrolled.u_min) + c1 * res_m
        u2_c = float(unrolled.u_min) + c2 * res_m

        # Sub-pixel jamb and lintel refinement
        z_jamb_mask = (local_z >= 0.25) & (local_z <= max(0.30, z_top_c - 0.05))
        l_win = z_jamb_mask & (local_u >= u1_c - 0.06) & (local_u <= u1_c + 0.06)
        if int(np.count_nonzero(wall_face_pure & l_win)) >= 10:
            u1 = float(np.percentile(local_u[wall_face_pure & l_win], 98))
        elif int(np.count_nonzero(wall_face_tight & l_win)) >= 10:
            u1 = float(np.percentile(local_u[wall_face_tight & l_win], 98))
        elif int(np.count_nonzero(wall_face_wide & l_win)) >= 10:
            u1 = float(np.percentile(local_u[wall_face_wide & l_win], 98))
        else:
            u1 = u1_c

        r_win = z_jamb_mask & (local_u >= u2_c - 0.06) & (local_u <= u2_c + 0.06)
        if int(np.count_nonzero(wall_face_pure & r_win)) >= 10:
            u2 = float(np.percentile(local_u[wall_face_pure & r_win], 2))
        elif int(np.count_nonzero(wall_face_tight & r_win)) >= 10:
            u2 = float(np.percentile(local_u[wall_face_tight & r_win], 2))
        elif int(np.count_nonzero(wall_face_wide & r_win)) >= 10:
            u2 = float(np.percentile(local_u[wall_face_wide & r_win], 2))
        else:
            u2 = u2_c

        if u2 <= u1 + 0.10:
            continue

        top_mask_tight = (
            wall_face_tight
            & (local_u >= u1 + 0.03)
            & (local_u <= u2 - 0.03)
            & (local_z >= z_top_c - 0.06)
            & (local_z <= z_top_c + 0.10)
        )
        top_mask_wide = (
            wall_face_wide
            & (local_u >= u1 + 0.03)
            & (local_u <= u2 - 0.03)
            & (local_z >= z_top_c - 0.06)
            & (local_z <= z_top_c + 0.10)
        )
        if int(np.count_nonzero(top_mask_tight)) >= 10:
            z_top = float(np.percentile(local_z[top_mask_tight], 2))
        elif int(np.count_nonzero(top_mask_wide)) >= 10:
            z_top = float(np.percentile(local_z[top_mask_wide], 2))
        else:
            z_top = z_top_c

        # Sill z_bot with floor-point immunity
        curb_mask = (
            (np.abs(local_v) <= half_t + 0.06)
            & (local_u >= u1 + 0.03)
            & (local_u <= u2 - 0.03)
            & (local_z > 0.025)
            & (local_z <= 0.12)
        )
        if cloud.semantic_labels is not None and local_idx.size > 0:
            curb_mask &= np.asarray(cloud.semantic_labels[local_idx]) != FLOOR_CLASS_ID
        if cloud.normals is not None and local_idx.size > 0:
            curb_mask &= np.abs(cloud.normals[local_idx, 2]) < 0.50

        z_bot = 0.0
        if int(np.count_nonzero(curb_mask)) >= 10:
            curb_u = local_u[curb_mask]
            n_curb_bins = max(10, int(round((u2 - u1 - 0.06) / res_m)))
            curb_edges = np.linspace(u1 + 0.03, u2 - 0.03, n_curb_bins + 1)
            curb_hist, _ = np.histogram(curb_u, bins=curb_edges)
            if float(np.count_nonzero(curb_hist > 0)) / float(n_curb_bins) >= 0.50:
                z_bot = float(np.percentile(local_z[curb_mask], 98))

        door_w = u2 - u1
        door_h = z_top - z_bot
        if not (w_min <= door_w <= w_max):
            continue
        if not (h_min <= door_h <= h_max):
            continue
        if not (0.0 <= z_bot <= float(cfg.door_z_bot_max_m)):
            continue

        has_floor, floor_score = _check_floor_continuity(
            u_box, v_box, z_box, labels_box, nz_box, u1, u2, float(wall.thickness)
        )
        has_leaf, leaf_score, leaf_planes = _check_angled_door_leaf(
            u_box, v_box, z_box, u1, u2, z_top, float(wall.thickness)
        )

        if not has_floor and not has_leaf:
            continue
        if not has_floor and has_leaf and _is_corridor_blocked(
            u_box, v_box, z_box, u1, u2, float(wall.thickness), leaf_planes
        ):
            continue

        r_bot_g = max(r0_offset, min(height - 1, r0_offset + int(round(max(z_bot, 0.25) / res_m))))
        r_top_g = max(r_bot_g + 1, min(height, r0_offset + int(round(z_top / res_m))))
        mean_c0_void = float(np.mean(c0[r_bot_g:r_top_g, c_in_l:c_in_r]))
        both_bonus = 1.0 if (has_floor and has_leaf) else 0.0
        conf = float(
            np.clip(
                0.45 * (1.0 - mean_c0_void)
                + 0.45 * max(floor_score, leaf_score)
                + 0.10 * both_bonus,
                0.0,
                0.99,
            )
        )
        candidates.append((u1, u2, z_bot, z_top, "open", conf))

    return candidates


def _compute_inward_recess_grid(
    unrolled: UnrolledWallGrid,
    wall: WallElement,
    local_u: np.ndarray,
    local_v: np.ndarray,
    local_z: np.ndarray,
    r0_offset: int,
) -> np.ndarray:
    """Compute strictly INWARD recess map R (meters >= 0) from C1 and per-side local_v."""
    grid = unrolled.grid
    height, width = grid.shape[:2]
    res_m = float(unrolled.res_m)
    c0 = grid[:, :, 0]
    c1 = grid[:, :, 1]
    m_occ = c0 >= 0.10

    z_rows = (np.arange(height, dtype=np.float64) - r0_offset + 0.5) * res_m
    bg_mask = m_occ & (z_rows[:, None] >= 0.25) & (np.abs(c1) <= 0.015)
    c1_bg = (
        float(np.clip(np.median(c1[bg_mask]), -0.015, 0.015)) if np.any(bg_mask) else 0.0
    )

    # C1 = |v| - t/2 -> inward recess means C1 < c1_bg, so c1_bg - C1 > 0
    r_c1 = np.where(m_occ, np.maximum(c1_bg - c1, 0.0), 0.0).astype(np.float32)

    if local_v.size == 0:
        return r_c1

    half_t = 0.5 * max(float(wall.thickness), 0.0)
    in_grid = (local_z >= 0.0) & (local_z <= (unrolled.z_ceiling - unrolled.z_floor))
    if not np.any(in_grid):
        return r_c1

    ug = local_u[in_grid]
    vg = local_v[in_grid]
    zg = local_z[in_grid]
    cols = np.clip(np.floor((ug - float(unrolled.u_min)) / res_m).astype(np.int64), 0, width - 1)
    rows = np.clip(r0_offset + np.floor(zg / res_m).astype(np.int64), 0, height - 1)
    pix = rows * width + cols
    num_pixels = height * width

    r_side_max = np.zeros(num_pixels, dtype=np.float32)

    for sign, mask_side in ((1.0, vg >= 0.0), (-1.0, vg < 0.0)):
        if not np.any(mask_side):
            continue
        v_s = vg[mask_side]
        z_s = zg[mask_side]
        p_s = pix[mask_side]

        target = sign * half_t
        wall_pts = (z_s >= 0.25) & (np.abs(v_s - target) <= 0.025)
        v_bg = float(np.median(v_s[wall_pts])) if np.any(wall_pts) else target

        # Inward toward centerline: for +v side, v < v_bg; for -v side, v > v_bg
        inward_vals = np.maximum(sign * (v_bg - v_s), 0.0).astype(np.float32)

        order = np.lexsort((inward_vals, p_s))
        ps_ord = p_s[order]
        vs_ord = inward_vals[order]
        uniq_p, start, cnt = np.unique(ps_ord, return_index=True, return_counts=True)
        med = 0.5 * (vs_ord[start + (cnt - 1) // 2] + vs_ord[start + cnt // 2])
        r_side_max[uniq_p] = np.maximum(r_side_max[uniq_p], med)

    return np.maximum(r_c1, r_side_max.reshape(height, width))


def _rasterize_door_prob(
    cloud: PointCloudBatch,
    unrolled: UnrolledWallGrid,
    local_u: np.ndarray,
    local_z: np.ndarray,
    local_idx: np.ndarray,
    r0_offset: int,
) -> np.ndarray:
    """Rasterize S3DIS door probability onto the (H, W) grid."""
    grid = unrolled.grid
    height, width = grid.shape[:2]
    res_m = float(unrolled.res_m)

    if cloud.semantic_probs is None and cloud.semantic_labels is None:
        return grid[:, :, 2].astype(np.float32)

    in_grid = (local_z >= 0.0) & (local_z <= (unrolled.z_ceiling - unrolled.z_floor))
    if not np.any(in_grid):
        return np.zeros((height, width), dtype=np.float32)

    ug = local_u[in_grid]
    zg = local_z[in_grid]
    ig = local_idx[in_grid]
    cols = np.clip(np.floor((ug - float(unrolled.u_min)) / res_m).astype(np.int64), 0, width - 1)
    rows = np.clip(r0_offset + np.floor(zg / res_m).astype(np.int64), 0, height - 1)
    pix = rows * width + cols
    num_pixels = height * width

    if (
        cloud.semantic_probs is not None
        and cloud.semantic_probs.ndim == 2
        and cloud.semantic_probs.shape[1] > DOOR_CLASS_ID
    ):
        pt_prob = np.clip(
            np.asarray(cloud.semantic_probs[ig, DOOR_CLASS_ID], dtype=np.float32), 0.0, 1.0
        )
    else:
        pt_prob = (np.asarray(cloud.semantic_labels[ig]) == DOOR_CLASS_ID).astype(np.float32)

    counts = np.bincount(pix, minlength=num_pixels).astype(np.float32)
    sums = np.bincount(pix, weights=pt_prob, minlength=num_pixels).astype(np.float32)
    out = np.zeros(num_pixels, dtype=np.float32)
    occ = counts > 0
    out[occ] = sums[occ] / counts[occ]
    return out.reshape(height, width)


def _detect_closed_candidates(
    cloud: PointCloudBatch,
    unrolled: UnrolledWallGrid,
    wall: WallElement,
    storey: StoreyModel,
    cfg: OpeningsConfig,
    local_u: np.ndarray,
    local_v: np.ndarray,
    local_z: np.ndarray,
    local_idx: np.ndarray,
) -> list[tuple[float, float, float, float, str, float]]:
    """Detect closed-door candidates fusing inward C1 recesses, jamb edges, and C2 prob."""
    grid = unrolled.grid
    height, width = grid.shape[:2]
    res_m = float(unrolled.res_m)
    z_span = float(storey.z_ceiling - storey.z_floor)
    r0_offset = 0

    r_mid_lo = r0_offset + min(max(height - r0_offset - 1, 0), int(round(0.25 / res_m)))
    r_mid_hi = min(height, r0_offset + int(round(1.75 / res_m)))
    if r_mid_hi <= r_mid_lo:
        return []

    c0 = grid[:, :, 0]
    c2 = grid[:, :, 2]
    m_occ = c0 >= 0.10

    recess_map = _compute_inward_recess_grid(
        unrolled, wall, local_u, local_v, local_z, r0_offset
    )
    p_door = _rasterize_door_prob(cloud, unrolled, local_u, local_z, local_idx, r0_offset)

    rec_min = float(cfg.closed_recess_range_m[0])
    rec_max = float(cfg.closed_recess_range_m[1])
    m_rec = m_occ & (recess_map >= rec_min - 0.005) & (recess_map <= rec_max + 0.015)
    m_sem = (p_door >= 0.25) | (c2 >= 0.25)
    m_closed = cv2.morphologyEx(
        (m_rec & m_sem).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
    )

    closed_frac = np.mean(m_closed[r_mid_lo:r_mid_hi, :] > 0, axis=0)
    runs = _extract_runs(closed_frac >= 0.55, bridge_gap=3)
    if not runs:
        return []

    w_min, w_max = float(cfg.door_width_range_m[0]), float(cfg.door_width_range_m[1])
    h_min, h_max = float(cfg.door_height_range_m[0]), float(cfg.door_height_range_m[1])
    half_t = 0.5 * max(float(wall.thickness), 0.0)

    prof_u = np.median(recess_map[r_mid_lo:r_mid_hi, :], axis=0)
    g_u = np.zeros(width, dtype=np.float32)
    if width >= 3:
        g_u[1:-1] = prof_u[2:] - prof_u[:-2]

    candidates: list[tuple[float, float, float, float, str, float]] = []

    for c1, c2_col in runs:
        coarse_w = (c2_col - c1) * res_m
        if not ((w_min - 0.04) <= coarse_w <= (w_max + 0.04)):
            continue

        # Refine jamb columns via horizontal gradient peak
        l_lo = max(0, c1 - 5)
        l_hi = min(width, c1 + 6)
        c1_ref = l_lo + int(np.argmax(g_u[l_lo:l_hi])) if l_hi > l_lo else c1

        r_lo = max(0, c2_col - 5)
        r_hi = min(width, c2_col + 6)
        c2_ref = r_lo + int(np.argmax(-g_u[r_lo:r_hi])) if r_hi > r_lo else c2_col

        if c2_ref <= c1_ref + 5:
            continue

        c_in_l = min(c2_ref - 1, c1_ref + 3)
        c_in_r = max(c_in_l + 1, c2_ref - 3)
        door_recess_est = float(np.median(recess_map[r_mid_lo:r_mid_hi, c_in_l:c_in_r]))
        if door_recess_est < rec_min - 0.005:
            continue

        u1_c = float(unrolled.u_min) + c1_ref * res_m
        u2_c = float(unrolled.u_min) + c2_ref * res_m

        # Determine dominant recessed side to prevent opposite-face point density bias
        dom_sign: float | None = None
        dom_side_mask: np.ndarray | None = None
        v_bg_dom = 0.0
        if local_u.size > 0:
            mid_z_pts = (local_z >= 0.25) & (local_z <= 1.75)
            in_coarse = (local_u >= u1_c + 0.04) & (local_u <= u2_c - 0.04) & mid_z_pts
            sur_coarse = (
                ((local_u >= u1_c - 0.30) & (local_u <= u1_c - 0.03))
                | ((local_u >= u2_c + 0.03) & (local_u <= u2_c + 0.30))
            ) & mid_z_pts
            best_rec = -1.0
            for sign_cand, s_cond in ((1.0, local_v >= 0.0), (-1.0, local_v < 0.0)):
                in_sc = in_coarse & s_cond
                if int(np.count_nonzero(in_sc)) < 10:
                    continue
                sur_sc = sur_coarse & s_cond
                v_bg_c = (
                    float(np.median(local_v[sur_sc]))
                    if int(np.count_nonzero(sur_sc)) >= 10
                    else sign_cand * half_t
                )
                rec_c = sign_cand * (v_bg_c - float(np.median(local_v[in_sc])))
                if rec_c > best_rec:
                    best_rec = rec_c
                    dom_sign = sign_cand
                    dom_side_mask = s_cond
                    v_bg_dom = v_bg_c

        # Sub-pixel jamb refinement on raw points (restricted to dominant recessed side)
        u1 = u1_c
        u2 = u2_c
        if local_u.size > 0:
            mid_z_pts = (local_z >= 0.25) & (local_z <= 1.75)
            for is_left, u_c in ((True, u1_c), (False, u2_c)):
                win_all = mid_z_pts & (local_u >= u_c - 0.03) & (local_u <= u_c + 0.03)
                use_dom = (
                    dom_side_mask is not None
                    and dom_sign is not None
                    and int(np.count_nonzero(win_all & dom_side_mask)) >= 10
                )
                win = (win_all & dom_side_mask) if use_dom else win_all
                if int(np.count_nonzero(win)) >= 10:
                    u_w = local_u[win]
                    v_w = local_v[win]
                    if use_dom and dom_sign is not None:
                        inward_w = dom_sign * (v_bg_dom - v_w)
                    else:
                        inward_w = half_t - np.abs(v_w)
                    shallow = inward_w < 0.5 * door_recess_est
                    deep = inward_w >= 0.5 * door_recess_est
                    if int(np.count_nonzero(shallow)) >= 3 and int(np.count_nonzero(deep)) >= 3:
                        u_ref = 0.5 * (float(np.median(u_w[shallow])) + float(np.median(u_w[deep])))
                        if is_left:
                            u1 = u_ref
                        else:
                            u2 = u_ref

        if u2 <= u1 + 0.10:
            continue

        # Verify sharp vertical jamb steps across 10 bands in [0.25, 1.75] m
        if local_u.size > 0:
            jamb_ok = True
            for is_left, u_j in ((True, u1), (False, u2)):
                out_lo, out_hi = (u_j - 0.12, u_j - 0.03) if is_left else (u_j + 0.03, u_j + 0.12)
                in_lo, in_hi = (u_j + 0.03, u_j + 0.12) if is_left else (u_j - 0.12, u_j - 0.03)
                if out_lo < float(unrolled.u_min) or out_hi > float(unrolled.u_max):
                    continue
                band_edges = np.linspace(0.25, 1.75, 11)
                sharp_bands = 0
                tested_bands = 0
                for b in range(10):
                    bz = (local_z >= band_edges[b]) & (local_z < band_edges[b + 1])
                    m_out = bz & (local_u >= out_lo) & (local_u <= out_hi)
                    m_in = bz & (local_u >= in_lo) & (local_u <= in_hi)
                    if int(np.count_nonzero(m_out)) >= 3 and int(np.count_nonzero(m_in)) >= 3:
                        tested_bands += 1
                        # Signed inward step on matching side(s)
                        step_best = 0.0
                        for sign in (1.0, -1.0):
                            so = m_out & ((local_v >= 0.0) if sign > 0 else (local_v < 0.0))
                            si = m_in & ((local_v >= 0.0) if sign > 0 else (local_v < 0.0))
                            if int(np.count_nonzero(so)) >= 2 and int(np.count_nonzero(si)) >= 2:
                                diff_v = float(np.median(local_v[so]) - np.median(local_v[si]))
                                step_best = max(step_best, sign * diff_v)
                        if step_best >= 0.015:
                            sharp_bands += 1
                if tested_bands >= 6 and sharp_bands < int(math.ceil(0.7 * tested_bands)):
                    jamb_ok = False
                    break
            if not jamb_ok:
                continue

        # Refine z_top and z_bot
        prof_z = np.median(recess_map[:, c_in_l:c_in_r], axis=1)
        r_scan_start = min(height - 1, r0_offset + int(round(1.50 / res_m)))
        r_top = height
        for r in range(r_scan_start, height):
            if (
                prof_z[r] < 0.5 * door_recess_est
                and float(np.mean(prof_z[r : min(height, r + 5)])) < 0.5 * door_recess_est
            ):
                r_top = r
                break
        z_top_c = min(z_span, max(0.0, (r_top - r0_offset) * res_m))
        z_top = z_top_c

        if local_z.size > 0 and r_top < height:
            top_win_all = (
                (local_u >= u1 + 0.04)
                & (local_u <= u2 - 0.04)
                & (local_z >= z_top_c - 0.03)
                & (local_z <= z_top_c + 0.03)
            )
            use_dom_top = (
                dom_side_mask is not None
                and dom_sign is not None
                and int(np.count_nonzero(top_win_all & dom_side_mask)) >= 10
            )
            top_win = (top_win_all & dom_side_mask) if use_dom_top else top_win_all
            if int(np.count_nonzero(top_win)) >= 10:
                if use_dom_top and dom_sign is not None:
                    inw = dom_sign * (v_bg_dom - local_v[top_win])
                else:
                    inw = half_t - np.abs(local_v[top_win])
                sh = inw < 0.5 * door_recess_est
                dp = inw >= 0.5 * door_recess_est
                if int(np.count_nonzero(sh)) >= 3 and int(np.count_nonzero(dp)) >= 3:
                    z_top = 0.5 * (
                        float(np.median(local_z[top_win][sh]))
                        + float(np.median(local_z[top_win][dp]))
                    )

        r_bot = r0_offset
        r_bot_scan = min(height - 1, r0_offset + int(round(0.25 / res_m)))
        for r in range(r_bot_scan, r0_offset - 1, -1):
            if prof_z[r] < 0.5 * door_recess_est:
                r_bot = r + 1
                break
        z_bot = max(0.0, (r_bot - r0_offset) * res_m)
        if z_bot <= 0.025:
            z_bot = 0.0

        door_w = u2 - u1
        door_h = z_top - z_bot
        if not (w_min <= door_w <= w_max):
            continue
        if not (h_min <= door_h <= h_max):
            continue
        if not (0.0 <= z_bot <= float(cfg.door_z_bot_max_m)):
            continue

        # Raw-point inward recess & semantic verification
        inside_mask = (
            (local_u >= u1 + 0.04)
            & (local_u <= u2 - 0.04)
            & (local_z >= z_bot + 0.05)
            & (local_z <= z_top - 0.05)
        )
        surround_mask = (
            ((local_u >= u1 - 0.30) & (local_u <= u1 - 0.03))
            | ((local_u >= u2 + 0.03) & (local_u <= u2 + 0.30))
        ) & (local_z >= z_bot + 0.10) & (local_z <= z_top - 0.05)

        if int(np.count_nonzero(inside_mask)) < 20 or int(np.count_nonzero(surround_mask)) < 20:
            continue

        valid_side_recesses: list[float] = []
        valid_inside_indices: list[np.ndarray] = []

        for sign, side_cond in ((1.0, local_v >= 0.0), (-1.0, local_v < 0.0)):
            in_s = inside_mask & side_cond
            sur_s = surround_mask & side_cond
            if int(np.count_nonzero(in_s)) < 20 or int(np.count_nonzero(sur_s)) < 20:
                continue

            v_in = local_v[in_s]
            v_sur = local_v[sur_s]
            med_in = float(np.median(v_in))
            med_sur = float(np.median(v_sur))

            # Must be strictly INWARD toward wall centerline
            recess_s = sign * (med_sur - med_in)
            mad_in = float(np.median(np.abs(v_in - med_in)))

            if (
                (rec_min - 0.002) <= recess_s <= (rec_max + 0.002)
                and mad_in <= 0.025
                and sign * med_in < sign * med_sur
            ):
                valid_side_recesses.append(recess_s)
                valid_inside_indices.append(local_idx[in_s])

        if not valid_side_recesses:
            continue

        recess_measured = float(max(valid_side_recesses))
        recess_indices = np.concatenate(valid_inside_indices)

        if (
            cloud.semantic_probs is not None
            and cloud.semantic_probs.ndim == 2
            and cloud.semantic_probs.shape[1] > DOOR_CLASS_ID
        ):
            mean_prob = float(np.mean(cloud.semantic_probs[recess_indices, DOOR_CLASS_ID]))
        elif cloud.semantic_labels is not None:
            mean_prob = float(np.mean(cloud.semantic_labels[recess_indices] == DOOR_CLASS_ID))
        else:
            r_b_i = max(r0_offset, min(height - 1, r0_offset + int(round(z_bot / res_m))))
            r_t_i = max(r_b_i + 1, min(height, r0_offset + int(round(z_top / res_m))))
            mean_prob = float(np.mean(c2[r_b_i:r_t_i, c1_ref:c2_ref]))

        if mean_prob < float(cfg.closed_door_prob_min):
            continue

        recess_score = float(np.clip((recess_measured - 0.01) / 0.04, 0.0, 1.0))
        jamb_grad_score = float(
            np.clip(
                0.5 * (max(float(g_u[c1_ref]), 0.0) + max(float(-g_u[c2_ref]), 0.0)) / 0.04,
                0.0,
                1.0,
            )
        )
        conf = float(
            np.clip(0.35 * recess_score + 0.25 * jamb_grad_score + 0.40 * mean_prob, 0.0, 0.99)
        )
        candidates.append((u1, u2, z_bot, z_top, "closed", conf))

    return candidates


def _nms_candidates(
    candidates: list[tuple[float, float, float, float, str, float]],
) -> list[tuple[float, float, float, float, str, float]]:
    """Suppress overlapping open/closed door detections on the same wall."""
    if len(candidates) <= 1:
        return candidates

    ordered = sorted(candidates, key=lambda item: item[5], reverse=True)
    kept: list[tuple[float, float, float, float, str, float]] = []

    for cand in ordered:
        u1_a, u2_a, zb_a, zt_a, _, _ = cand
        area_a = max(0.0, u2_a - u1_a) * max(0.0, zt_a - zb_a)
        suppress = False
        for k in kept:
            u1_b, u2_b, zb_b, zt_b, _, _ = k
            area_b = max(0.0, u2_b - u1_b) * max(0.0, zt_b - zb_b)

            inter_u = max(0.0, min(u2_a, u2_b) - max(u1_a, u1_b))
            inter_z = max(0.0, min(zt_a, zt_b) - max(zb_a, zb_b))
            inter_area = inter_u * inter_z
            union_area = area_a + area_b - inter_area
            iou = inter_area / union_area if union_area > 1e-9 else 0.0

            min_w = min(u2_a - u1_a, u2_b - u1_b)
            u_overlap_ratio = inter_u / min_w if min_w > 1e-9 else 0.0

            if iou > 0.30 or u_overlap_ratio > 0.50:
                suppress = True
                break
        if not suppress:
            kept.append(cand)

    return kept


def detect_doors_on_wall(
    cloud: PointCloudBatch,
    unrolled: UnrolledWallGrid,
    wall: WallElement,
    storey: StoreyModel,
    cfg: OpeningsConfig | None = None,
) -> list[DoorElement]:
    """Detect open and closed doors on a single unrolled host wall."""
    cfg = cfg or OpeningsConfig()

    if len(cloud.xyz) == 0 or unrolled.grid.size == 0:
        return []
    if (float(unrolled.u_max) - float(unrolled.u_min)) < float(cfg.door_width_range_m[0]):
        return []

    local_idx = np.asarray(unrolled.local_indices, dtype=np.int64)
    local_u = np.asarray(unrolled.local_u, dtype=np.float64)
    local_v = np.asarray(unrolled.local_v, dtype=np.float64)
    if local_idx.size > 0:
        local_z = np.asarray(cloud.xyz[local_idx, 2], dtype=np.float64) - float(storey.z_floor)
    else:
        local_z = np.empty(0, dtype=np.float64)

    open_cands = _detect_open_candidates(
        cloud, unrolled, wall, storey, cfg, local_u, local_v, local_z, local_idx
    )
    closed_cands = _detect_closed_candidates(
        cloud, unrolled, wall, storey, cfg, local_u, local_v, local_z, local_idx
    )

    kept = _nms_candidates(open_cands + closed_cands)
    kept.sort(key=lambda item: item[0])

    doors: list[DoorElement] = []
    start_x, start_y = float(unrolled.start_xy[0]), float(unrolled.start_xy[1])
    ux, uy = float(unrolled.u_dir[0]), float(unrolled.u_dir[1])

    for idx, (u1, u2, z_bot, z_top, door_state, conf) in enumerate(kept, start=1):
        width = round(float(u2 - u1), 4)
        height = round(float(z_top - z_bot), 4)
        sill_height = round(float(z_bot), 4)
        u_center = 0.5 * (u1 + u2)

        ins_x = float(start_x + u_center * ux)
        ins_y = float(start_y + u_center * uy)
        ins_z = float(storey.z_floor) + float(z_bot)

        family_hint = "Double-Flush" if width > float(cfg.double_door_width_m) else "Single-Flush"
        doors.append(
            DoorElement(
                door_id=f"{wall.wall_id}-D{idx:02d}",
                host_wall_id=wall.wall_id,
                family_hint=family_hint,
                insertion_xyz=(ins_x, ins_y, ins_z),
                width=width,
                height=height,
                sill_height=sill_height,
                door_state=door_state,  # type: ignore[arg-type]
                confidence=round(float(conf), 4),
            )
        )

    return doors


def _resolve_storey_for_wall(
    wall: WallElement,
    storeys: list[StoreyModel],
    storey_by_id: dict[str, StoreyModel],
) -> StoreyModel:
    """Resolve the matching StoreyModel for a wall, falling back to Z-containment."""
    if wall.storey_id in storey_by_id:
        return storey_by_id[wall.storey_id]

    wall_mid_z = (
        0.5 * (float(wall.start_xyz[2]) + float(wall.end_xyz[2])) + 0.5 * float(wall.height)
    )
    for st in storeys:
        if float(st.z_floor) <= wall_mid_z <= float(st.z_ceiling):
            return st

    return min(storeys, key=lambda st: abs(float(st.z_floor) - float(wall.start_xyz[2])))


def detect_doors(
    cloud: PointCloudBatch,
    walls: list[WallElement],
    storeys: list[StoreyModel],
    cfg: OpeningsConfig | None = None,
) -> list[DoorElement]:
    """Run per-wall unrolling and door detection across all reconstructed walls."""
    cfg = cfg or OpeningsConfig()
    if len(cloud.xyz) == 0 or not walls or not storeys:
        return []

    storey_by_id = {st.storey_id: st for st in storeys}
    wall_dir_by_id: dict[str, tuple[float, float]] = {}
    all_doors: list[DoorElement] = []

    for wall in walls:
        dx = float(wall.end_xyz[0]) - float(wall.start_xyz[0])
        dy = float(wall.end_xyz[1]) - float(wall.start_xyz[1])
        length = math.hypot(dx, dy)
        if length < float(cfg.door_width_range_m[0]):
            continue

        wall_dir_by_id[wall.wall_id] = (dx / length, dy / length)
        storey = _resolve_storey_for_wall(wall, storeys, storey_by_id)
        unrolled = unroll_wall(cloud, wall, storey, cfg)
        wall_doors = detect_doors_on_wall(cloud, unrolled, wall, storey, cfg)
        all_doors.extend(wall_doors)

    if not all_doors:
        return []

    # Cross-wall collinear duplicate suppression
    ordered = sorted(all_doors, key=lambda d: d.confidence, reverse=True)
    deduped: list[DoorElement] = []
    for cand in ordered:
        dir_a = wall_dir_by_id.get(cand.host_wall_id, (1.0, 0.0))
        suppress = False
        for kept in deduped:
            if cand.host_wall_id == kept.host_wall_id:
                continue
            dir_b = wall_dir_by_id.get(kept.host_wall_id, (1.0, 0.0))
            if abs(dir_a[0] * dir_b[0] + dir_a[1] * dir_b[1]) <= 0.95:
                continue
            dist = math.sqrt(
                (cand.insertion_xyz[0] - kept.insertion_xyz[0]) ** 2
                + (cand.insertion_xyz[1] - kept.insertion_xyz[1]) ** 2
                + (cand.insertion_xyz[2] - kept.insertion_xyz[2]) ** 2
            )
            if dist <= 0.30:
                suppress = True
                break
        if not suppress:
            deduped.append(cand)

    deduped.sort(
        key=lambda d: (
            d.host_wall_id,
            round(d.insertion_xyz[0], 4),
            round(d.insertion_xyz[1], 4),
            round(d.insertion_xyz[2], 4),
        )
    )

    return [
        door.model_copy(update={"door_id": f"D-{idx:03d}"})
        for idx, door in enumerate(deduped, start=1)
    ]
