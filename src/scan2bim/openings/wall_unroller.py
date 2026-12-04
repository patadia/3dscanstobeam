"""Stage 4a: Per-wall (u, v, z) unrolling onto 3-channel 0.01 m/px elevation grids."""

from __future__ import annotations

import math

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.ndimage import distance_transform_edt

from scan2bim.config import OpeningsConfig
from scan2bim.schemas import PointCloudBatch, StoreyModel, WallElement

DOOR_CLASS_ID = 6


class UnrolledWallGrid(BaseModel):
    """Per-wall (u, v, z) local projection and 3-channel 0.01 m/px elevation grid."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    wall_id: str
    storey_id: str
    grid: np.ndarray
    res_m: float
    u_min: float
    u_max: float
    z_floor: float
    z_ceiling: float
    start_xy: tuple[float, float]
    u_dir: tuple[float, float]
    v_dir: tuple[float, float]
    wall_thickness: float
    local_u: np.ndarray
    local_v: np.ndarray
    local_z: np.ndarray
    local_indices: np.ndarray


def _group_medians(
    pix_arr: np.ndarray,
    val_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-pixel median values using vectorized lexsort (zero Python loops)."""
    if pix_arr.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    order = np.lexsort((val_arr, pix_arr))
    p_sorted = pix_arr[order]
    v_sorted = val_arr[order]
    uniq_pix, start_idx, counts = np.unique(p_sorted, return_index=True, return_counts=True)
    mid_lo = start_idx + (counts - 1) // 2
    mid_hi = start_idx + counts // 2
    medians = (0.5 * (v_sorted[mid_lo] + v_sorted[mid_hi])).astype(np.float32)
    return uniq_pix, medians


def _compute_c1_signed_depth_residual(
    pix: np.ndarray,
    v_grid: np.ndarray,
    half_thickness: float,
    num_pixels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute nearest-face signed depth residual r = |v| - thickness/2.

    Returns (c1_flat, recess_side_flat) where recess_side_flat is:
      0: use all points on pixel
      1: preserve +v side (one-sided inward recess on +v)
     -1: preserve -v side (one-sided inward recess on -v)
    """
    c1_flat = np.zeros(num_pixels, dtype=np.float32)
    recess_side = np.zeros(num_pixels, dtype=np.int8)
    if pix.size == 0:
        return c1_flat, recess_side

    residuals = np.abs(v_grid) - half_thickness
    uniq_all, med_all = _group_medians(pix, residuals)
    c1_flat[uniq_all] = med_all

    pos_mask = v_grid >= 0.0
    neg_mask = ~pos_mask
    if np.any(pos_mask) and np.any(neg_mask):
        uniq_pos, med_pos = _group_medians(pix[pos_mask], residuals[pos_mask])
        uniq_neg, med_neg = _group_medians(pix[neg_mask], residuals[neg_mask])

        r_pos = np.full(num_pixels, np.nan, dtype=np.float32)
        r_neg = np.full(num_pixels, np.nan, dtype=np.float32)
        r_pos[uniq_pos] = med_pos
        r_neg[uniq_neg] = med_neg

        both = (~np.isnan(r_pos)) & (~np.isnan(r_neg))
        if np.any(both):
            r_min = np.minimum(r_pos[both], r_neg[both])
            r_max = np.maximum(r_pos[both], r_neg[both])
            preserve = (r_min <= -0.015) & (r_max <= 0.015)
            both_idx = np.flatnonzero(both)[preserve]
            c1_flat[both_idx] = r_min[preserve]
            pos_wins = r_pos[both_idx] <= r_neg[both_idx]
            recess_side[both_idx[pos_wins]] = 1
            recess_side[both_idx[~pos_wins]] = -1

    return c1_flat, recess_side


def _compute_rgb_edge_map(
    cloud: PointCloudBatch,
    grid_indices: np.ndarray,
    pix: np.ndarray,
    counts_flat: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Compute hole-filled Sobel RGB luminance gradient map in [0, 1] on occupied pixels."""
    if cloud.rgb is None or grid_indices.size == 0:
        return np.zeros((height, width), dtype=np.float32)

    rgb_sub = np.asarray(cloud.rgb[grid_indices], dtype=np.float32)
    if rgb_sub.ndim != 2 or rgb_sub.shape[1] < 3 or rgb_sub.size == 0:
        return np.zeros((height, width), dtype=np.float32)

    if not np.any(np.isfinite(rgb_sub)):
        return np.zeros((height, width), dtype=np.float32)

    max_val = float(np.nanmax(rgb_sub))
    if not np.isfinite(max_val):
        return np.zeros((height, width), dtype=np.float32)
    if max_val > 1.0:
        rgb_sub = rgb_sub / 255.0
    rgb_sub = np.clip(np.nan_to_num(rgb_sub[:, :3], nan=0.0), 0.0, 1.0)

    lum = (0.299 * rgb_sub[:, 0] + 0.587 * rgb_sub[:, 1] + 0.114 * rgb_sub[:, 2]).astype(
        np.float32
    )
    if float(np.ptp(lum)) < 1e-6:
        return np.zeros((height, width), dtype=np.float32)

    num_pixels = height * width
    occ_flat = counts_flat > 0
    lum_flat = np.zeros(num_pixels, dtype=np.float32)
    lum_sum = np.bincount(pix, weights=lum, minlength=num_pixels).astype(np.float32)
    lum_flat[occ_flat] = lum_sum[occ_flat] / counts_flat[occ_flat]

    lum_img = lum_flat.reshape(height, width)
    occ_mask = occ_flat.reshape(height, width)
    if not np.all(occ_mask):
        if not np.any(occ_mask):
            return np.zeros((height, width), dtype=np.float32)
        _, nearest_idx = distance_transform_edt(~occ_mask, return_indices=True)
        lum_filled = lum_img[nearest_idx[0], nearest_idx[1]]
    else:
        lum_filled = lum_img

    gx = cv2.Sobel(lum_filled, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum_filled, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    e_rgb = np.clip(grad / 2.0, 0.0, 1.0).astype(np.float32)
    e_rgb[~occ_mask] = 0.0
    return e_rgb


def unroll_wall(
    cloud: PointCloudBatch,
    wall: WallElement,
    storey: StoreyModel,
    cfg: OpeningsConfig | None = None,
) -> UnrolledWallGrid:
    """Project Branch B points onto (u, v, z) for a host wall and rasterize a 3-channel grid.

    Channels (float32, shape (H, W, 3), bottom-up row 0 = z_floor):
      - C0: median-normalized point occupancy in [0.0, 1.0]
      - C1: nearest-face signed depth residual |v| - wall.thickness / 2.0 (meters)
      - C2: clip(P_door + 0.30 * E_rgb, 0.0, 1.0)
    """
    cfg = cfg or OpeningsConfig()

    start_xy = (float(wall.start_xyz[0]), float(wall.start_xyz[1]))
    end_xy = (float(wall.end_xyz[0]), float(wall.end_xyz[1]))
    dx = end_xy[0] - start_xy[0]
    dy = end_xy[1] - start_xy[1]
    wall_length = math.hypot(dx, dy)
    if wall_length < 1e-6:
        raise ValueError(f"Wall {wall.wall_id!r} has near-zero length ({wall_length:.3e} m).")

    z_floor = float(storey.z_floor)
    z_ceiling = float(storey.z_ceiling)
    z_span = z_ceiling - z_floor
    if z_span <= 0.0:
        raise ValueError(
            f"Storey {storey.storey_id!r} has invalid z_ceiling ({z_ceiling})"
            f" <= z_floor ({z_floor})."
        )

    res_m = float(cfg.grid_res_m)
    if res_m <= 0.0:
        raise ValueError(f"grid_res_m must be positive, got {res_m}.")

    u_dir = (dx / wall_length, dy / wall_length)
    v_dir = (-u_dir[1], u_dir[0])
    u_min = 0.0
    u_max = float(wall_length)
    wall_thickness = max(float(wall.thickness), 0.0)
    half_thickness = 0.5 * wall_thickness

    width = max(1, int(np.ceil((u_max - u_min) / res_m)))
    height = max(1, int(np.ceil(z_span / res_m)))
    grid = np.zeros((height, width, 3), dtype=np.float32)

    xyz = np.asarray(cloud.xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
        return UnrolledWallGrid(
            wall_id=wall.wall_id,
            storey_id=storey.storey_id,
            grid=grid,
            res_m=res_m,
            u_min=u_min,
            u_max=u_max,
            z_floor=z_floor,
            z_ceiling=z_ceiling,
            start_xy=start_xy,
            u_dir=u_dir,
            v_dir=v_dir,
            wall_thickness=wall_thickness,
            local_u=np.empty(0, dtype=np.float64),
            local_v=np.empty(0, dtype=np.float64),
            local_z=np.empty(0, dtype=np.float64),
            local_indices=np.empty(0, dtype=np.int64),
        )

    v_half_band = half_thickness + float(cfg.wall_gather_half_width_m)

    # Coarse XY/Z bounding box pre-filter in float64 before projection
    min_x = min(start_xy[0], end_xy[0]) - v_half_band - 0.05
    max_x = max(start_xy[0], end_xy[0]) + v_half_band + 0.05
    min_y = min(start_xy[1], end_xy[1]) - v_half_band - 0.05
    max_y = max(start_xy[1], end_xy[1]) + v_half_band + 0.05

    coarse_mask = (
        (xyz[:, 0] >= min_x)
        & (xyz[:, 0] <= max_x)
        & (xyz[:, 1] >= min_y)
        & (xyz[:, 1] <= max_y)
        & (xyz[:, 2] >= z_floor - 0.05)
        & (xyz[:, 2] <= z_ceiling)
    )
    coarse_idx = np.flatnonzero(coarse_mask).astype(np.int64)

    if coarse_idx.size == 0:
        return UnrolledWallGrid(
            wall_id=wall.wall_id,
            storey_id=storey.storey_id,
            grid=grid,
            res_m=res_m,
            u_min=u_min,
            u_max=u_max,
            z_floor=z_floor,
            z_ceiling=z_ceiling,
            start_xy=start_xy,
            u_dir=u_dir,
            v_dir=v_dir,
            wall_thickness=wall_thickness,
            local_u=np.empty(0, dtype=np.float64),
            local_v=np.empty(0, dtype=np.float64),
            local_z=np.empty(0, dtype=np.float64),
            local_indices=np.empty(0, dtype=np.int64),
        )

    rel_xy = xyz[coarse_idx, :2] - np.array(start_xy, dtype=np.float64)
    u_sub = rel_xy[:, 0] * u_dir[0] + rel_xy[:, 1] * u_dir[1]
    v_sub = rel_xy[:, 0] * v_dir[0] + rel_xy[:, 1] * v_dir[1]
    z_sub = xyz[coarse_idx, 2] - z_floor

    gather_mask = (
        (u_sub >= u_min)
        & (u_sub <= u_max)
        & (np.abs(v_sub) <= v_half_band)
        & (z_sub >= -0.05)
        & (z_sub <= z_span)
    )
    local_u = u_sub[gather_mask].astype(np.float64)
    local_v = v_sub[gather_mask].astype(np.float64)
    local_z = z_sub[gather_mask].astype(np.float64)
    local_indices = coarse_idx[gather_mask].astype(np.int64)

    in_grid = local_z >= 0.0
    if np.any(in_grid):
        u_grid = local_u[in_grid]
        v_grid = local_v[in_grid]
        z_grid = local_z[in_grid]
        grid_indices = local_indices[in_grid]

        col = np.clip(np.floor((u_grid - u_min) / res_m).astype(np.int64), 0, width - 1)
        row = np.clip(np.floor(z_grid / res_m).astype(np.int64), 0, height - 1)
        pix = row * width + col
        num_pixels = height * width

        counts_flat = np.bincount(pix, minlength=num_pixels).astype(np.float32)
        nz = counts_flat[counts_flat > 0]
        if nz.size > 0:
            ref_count = max(float(np.median(nz)), 1.0)
            c0_flat = np.clip(counts_flat / ref_count, 0.0, 1.0).astype(np.float32)
        else:
            c0_flat = np.zeros(num_pixels, dtype=np.float32)

        c1_flat, recess_side = _compute_c1_signed_depth_residual(
            pix, v_grid, half_thickness, num_pixels
        )

        # C2: S3DIS door probability + 0.30 * RGB intensity edge map
        if (
            cloud.semantic_probs is not None
            and cloud.semantic_probs.ndim == 2
            and cloud.semantic_probs.shape[1] > DOOR_CLASS_ID
        ):
            pt_prob = np.clip(
                np.asarray(cloud.semantic_probs[grid_indices, DOOR_CLASS_ID], dtype=np.float32),
                0.0,
                1.0,
            )
        elif cloud.semantic_labels is not None:
            pt_prob = (np.asarray(cloud.semantic_labels[grid_indices]) == DOOR_CLASS_ID).astype(
                np.float32
            )
        else:
            pt_prob = np.zeros(grid_indices.size, dtype=np.float32)

        p_door_flat = np.zeros(num_pixels, dtype=np.float32)
        occ_flat = counts_flat > 0
        prob_sum = np.bincount(pix, weights=pt_prob, minlength=num_pixels).astype(np.float32)
        p_door_flat[occ_flat] = prob_sum[occ_flat] / counts_flat[occ_flat]

        # Preserve door probability on one-sided recessed faces against opposite-face dilution
        for side_code, side_mask in ((1, v_grid >= 0.0), (-1, v_grid < 0.0)):
            pix_mask = recess_side == side_code
            if np.any(pix_mask) and np.any(side_mask):
                s_cnt = np.bincount(pix[side_mask], minlength=num_pixels).astype(np.float32)
                s_sum = np.bincount(
                    pix[side_mask], weights=pt_prob[side_mask], minlength=num_pixels
                ).astype(np.float32)
                valid_s = pix_mask & (s_cnt > 0)
                p_door_flat[valid_s] = s_sum[valid_s] / s_cnt[valid_s]

        e_rgb = _compute_rgb_edge_map(cloud, grid_indices, pix, counts_flat, height, width)

        grid[:, :, 0] = c0_flat.reshape(height, width)
        grid[:, :, 1] = c1_flat.reshape(height, width)
        grid[:, :, 2] = np.clip(
            p_door_flat.reshape(height, width) + 0.30 * e_rgb,
            0.0,
            1.0,
        ).astype(np.float32)

    return UnrolledWallGrid(
        wall_id=wall.wall_id,
        storey_id=storey.storey_id,
        grid=grid,
        res_m=res_m,
        u_min=u_min,
        u_max=u_max,
        z_floor=z_floor,
        z_ceiling=z_ceiling,
        start_xy=start_xy,
        u_dir=u_dir,
        v_dir=v_dir,
        wall_thickness=wall_thickness,
        local_u=local_u,
        local_v=local_v,
        local_z=local_z,
        local_indices=local_indices,
    )
