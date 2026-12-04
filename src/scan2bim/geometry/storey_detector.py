"""Stage 3a: Z-histogram storey peak detection and slab-band trimming."""

from __future__ import annotations

import logging
from typing import Final

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.signal import find_peaks

from scan2bim.config import GeometryConfig
from scan2bim.schemas import PointCloudBatch, StoreyModel

logger = logging.getLogger(__name__)

_CEILING_CLASS_ID: Final[int] = 0
_FLOOR_CLASS_ID: Final[int] = 1
_HORIZONTAL_NZ_MIN: Final[float] = 0.85


class StoreyDetectionResult(BaseModel):
    """Output contract of Stage 3a storey detection and slab-band trimming."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    storeys: list[StoreyModel]
    trimmed_indices_by_storey: dict[str, np.ndarray]
    z_bin_centers: np.ndarray
    z_histogram: np.ndarray


def _refine_peaks_local_median(
    z_vals: np.ndarray,
    peak_bins: np.ndarray,
    z_bin_centers: np.ndarray,
    hist: np.ndarray,
    bin_size: float,
) -> list[tuple[float, float]]:
    """Refine histogram peak bins to sub-bin accuracy via local median."""
    if len(peak_bins) == 0 or len(z_vals) == 0:
        return []
    half_win = 1.4 * bin_size
    refined: list[tuple[float, float]] = []
    for idx in peak_bins:
        z_peak = float(z_bin_centers[int(idx)])
        local = z_vals[np.abs(z_vals - z_peak) <= half_win]
        z_med = float(np.median(local)) if len(local) > 0 else z_peak
        refined.append((z_med, float(hist[int(idx)])))
    refined.sort(key=lambda item: item[0])
    return refined


def _extract_slab_z_evidence(
    xyz: np.ndarray,
    normals: np.ndarray | None,
    semantic_labels: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return (floor_z, ceiling_z, combined_slab_z, has_class_split)."""
    n_pts = len(xyz)
    z = xyz[:, 2]

    horiz_mask: np.ndarray | None = None
    if normals is not None:
        if normals.shape != (n_pts, 3):
            raise ValueError(f"Expected normals shape ({n_pts}, 3), got {normals.shape}")
        horiz_mask = np.abs(normals[:, 2]) > _HORIZONTAL_NZ_MIN

    floor_mask = np.zeros(n_pts, dtype=bool)
    ceiling_mask = np.zeros(n_pts, dtype=bool)

    if semantic_labels is not None:
        if semantic_labels.shape != (n_pts,):
            raise ValueError(
                f"Expected semantic_labels shape ({n_pts},), got {semantic_labels.shape}"
            )
        sem_floor = semantic_labels == _FLOOR_CLASS_ID
        sem_ceiling = semantic_labels == _CEILING_CLASS_ID

        if normals is not None:
            loose_horiz = np.abs(normals[:, 2]) > 0.5
            if int(sem_floor.sum()) > 0:
                filtered = sem_floor & loose_horiz
                if int(filtered.sum()) >= max(10, int(0.5 * int(sem_floor.sum()))):
                    sem_floor = filtered
            if int(sem_ceiling.sum()) > 0:
                filtered = sem_ceiling & loose_horiz
                if int(filtered.sum()) >= max(10, int(0.5 * int(sem_ceiling.sum()))):
                    sem_ceiling = filtered

        floor_mask = sem_floor
        ceiling_mask = sem_ceiling

    min_sem = max(20, int(0.005 * n_pts))
    n_floor = int(floor_mask.sum())
    n_ceil = int(ceiling_mask.sum())

    if (n_floor + n_ceil) >= min_sem and n_floor >= 10 and n_ceil >= 10:
        floor_z = z[floor_mask]
        ceiling_z = z[ceiling_mask]
        return floor_z, ceiling_z, np.concatenate([floor_z, ceiling_z]), True

    # Horizontal normal fallback when semantics are absent or sparse on one/both slabs.
    if horiz_mask is not None and normals is not None and int(horiz_mask.sum()) >= 10:
        nz = normals[:, 2]
        if n_floor >= 10 and n_ceil < 10:
            # Determine normal sign of known floor points to infer ceiling normal sign.
            floor_nz_med = float(np.median(nz[floor_mask]))
            ceil_sign = -1.0 if floor_nz_med >= 0.0 else 1.0
            inferred_ceil = horiz_mask & ((nz * ceil_sign) > _HORIZONTAL_NZ_MIN) & (~floor_mask)
            if int(inferred_ceil.sum()) >= 10:
                floor_z = z[floor_mask]
                ceiling_z = z[inferred_ceil]
                return floor_z, ceiling_z, np.concatenate([floor_z, ceiling_z]), True

        if n_ceil >= 10 and n_floor < 10:
            ceil_nz_med = float(np.median(nz[ceiling_mask]))
            floor_sign = -1.0 if ceil_nz_med >= 0.0 else 1.0
            inferred_floor = horiz_mask & ((nz * floor_sign) > _HORIZONTAL_NZ_MIN) & (~ceiling_mask)
            if int(inferred_floor.sum()) >= 10:
                floor_z = z[inferred_floor]
                ceiling_z = z[ceiling_mask]
                return floor_z, ceiling_z, np.concatenate([floor_z, ceiling_z]), True

        pos_mask = horiz_mask & (nz > _HORIZONTAL_NZ_MIN)
        neg_mask = horiz_mask & (nz < -_HORIZONTAL_NZ_MIN)
        if int(pos_mask.sum()) >= 10 and int(neg_mask.sum()) >= 10:
            z_pos_med = float(np.median(z[pos_mask]))
            z_neg_med = float(np.median(z[neg_mask]))
            if z_pos_med <= z_neg_med:
                floor_z = z[pos_mask]
                ceiling_z = z[neg_mask]
            else:
                floor_z = z[neg_mask]
                ceiling_z = z[pos_mask]
            return floor_z, ceiling_z, np.concatenate([floor_z, ceiling_z]), True

        slab_z = z[horiz_mask]
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), slab_z, False

    logger.warning(
        "Insufficient floor/ceiling semantics or horizontal normals; using all Z values."
    )
    return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), z, False


def _pair_split_peaks(
    floor_peaks: list[tuple[float, float]],
    ceiling_peaks: list[tuple[float, float]],
    min_ceiling_height_m: float,
    z_max: float,
    height_tol_m: float = 0.0,
) -> list[StoreyModel]:
    """Pair sorted floor and ceiling peaks bottom-up into non-overlapping storeys."""
    min_h_allowed = max(
        1e-3,
        min_ceiling_height_m - min(height_tol_m, 0.25 * min_ceiling_height_m) - 1e-6,
    )
    storeys: list[StoreyModel] = []
    min_next_floor = -np.inf
    j = 0

    for i, (zf, wf) in enumerate(floor_peaks):
        if zf < min_next_floor - 0.05:
            continue
        while j < len(ceiling_peaks) and (ceiling_peaks[j][0] - zf) < min_h_allowed:
            j += 1
        if j >= len(ceiling_peaks):
            break
        zc, _ = ceiling_peaks[j]

        # Skip weak low-clutter false floor if a much stronger floor lies below zc
        # and still maintains min_ceiling_height_m (with bin/noise tolerance).
        skip_clutter = False
        for zf_next, wf_next in floor_peaks[i + 1 :]:
            if zf_next >= zc:
                break
            if (zc - zf_next) >= min_h_allowed and wf_next > 2.0 * wf:
                skip_clutter = True
                break
        if skip_clutter:
            continue

        idx = len(storeys) + 1
        storeys.append(
            StoreyModel(
                storey_id=f"L{idx}",
                name=f"Level_{idx}",
                z_floor=float(zf),
                z_ceiling=float(zc),
            )
        )
        min_next_floor = zc
        j += 1

    if not storeys and len(floor_peaks) >= 1 and len(ceiling_peaks) == 0:
        zf = float(floor_peaks[0][0])
        if (z_max - zf) >= min_h_allowed:
            logger.warning(
                "No ceiling peak detected; falling back to cloud z_max=%.3f m.",
                z_max,
            )
            storeys.append(
                StoreyModel(
                    storey_id="L1",
                    name="Level_1",
                    z_floor=zf,
                    z_ceiling=float(z_max),
                )
            )
    return storeys


def _pair_unsplit_peaks(
    peaks: list[tuple[float, float]],
    min_ceiling_height_m: float,
    height_tol_m: float = 0.0,
) -> list[StoreyModel]:
    """Pair unlabelled slab peaks into valid non-overlapping storey intervals."""
    if len(peaks) < 2:
        return []
    min_h_allowed = max(
        1e-3,
        min_ceiling_height_m - min(height_tol_m, 0.25 * min_ceiling_height_m) - 1e-6,
    )
    # Dynamic programming over sorted peaks to pick non-overlapping pairs [f, c]
    # with c - f >= min_h_allowed maximizing combined peak support, while preferring
    # clean pairings >= min_ceiling_height_m.
    n = len(peaks)
    best_score: list[tuple[float, list[tuple[float, float]]]] = [(0.0, []) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        # Option 1: skip peak i
        cand_score, cand_pairs = best_score[i + 1]
        zf, wf = peaks[i]
        for j in range(i + 1, n):
            zc, wc = peaks[j]
            dz = zc - zf
            if dz >= min_h_allowed:
                pair_weight = wf + wc
                if dz < min_ceiling_height_m:
                    pair_weight *= 0.95
                score = pair_weight + best_score[j + 1][0]
                if score > cand_score:
                    cand_score = score
                    cand_pairs = [(zf, zc)] + best_score[j + 1][1]
        best_score[i] = (cand_score, cand_pairs)

    return [
        StoreyModel(
            storey_id=f"L{idx + 1}",
            name=f"Level_{idx + 1}",
            z_floor=float(zf),
            z_ceiling=float(zc),
        )
        for idx, (zf, zc) in enumerate(best_score[0][1])
    ]


def trim_storey_slab_bands(
    cloud: PointCloudBatch,
    storey: StoreyModel,
    slab_trim_m: float = 0.08,
) -> np.ndarray:
    """Return indices strictly between z_floor + slab_trim_m and z_ceiling - slab_trim_m."""
    if slab_trim_m < 0.0:
        raise ValueError(f"slab_trim_m must be >= 0, got {slab_trim_m}")
    xyz = np.asarray(cloud.xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"Expected xyz shape (N, 3), got {xyz.shape}")
    z_low = float(storey.z_floor) + float(slab_trim_m)
    z_high = float(storey.z_ceiling) - float(slab_trim_m)
    if z_low >= z_high:
        return np.empty(0, dtype=np.int64)
    z = xyz[:, 2]
    return np.flatnonzero((z > z_low) & (z < z_high)).astype(np.int64)


def detect_storeys(
    cloud: PointCloudBatch,
    cfg: GeometryConfig | None = None,
) -> StoreyDetectionResult:
    """Detect floor/ceiling storey slabs via Z-histogram peaks and trim slab bands."""
    cfg = cfg or GeometryConfig()
    if cfg.z_bin_size_m <= 0.0:
        raise ValueError(f"z_bin_size_m must be > 0, got {cfg.z_bin_size_m}")
    if cfg.min_ceiling_height_m <= 0.0:
        raise ValueError(f"min_ceiling_height_m must be > 0, got {cfg.min_ceiling_height_m}")
    if cfg.slab_trim_m < 0.0:
        raise ValueError(f"slab_trim_m must be >= 0, got {cfg.slab_trim_m}")

    xyz = np.asarray(cloud.xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
        raise ValueError("cloud.xyz must be a non-empty (N, 3) array")

    normals = np.asarray(cloud.normals, dtype=np.float64) if cloud.normals is not None else None
    labels = np.asarray(cloud.semantic_labels) if cloud.semantic_labels is not None else None

    floor_z, ceiling_z, slab_z, has_class_split = _extract_slab_z_evidence(xyz, normals, labels)

    b = float(cfg.z_bin_size_m)
    z_min = float(np.min(xyz[:, 2]))
    z_max = float(np.max(xyz[:, 2]))
    start = float(np.floor(z_min / b) * b - 2.0 * b)
    stop = float(np.ceil(z_max / b) * b + 3.0 * b)
    edges = np.arange(start, stop, b, dtype=np.float64)
    if len(edges) < 5:
        edges = np.linspace(start, stop + 5.0 * b, 6, dtype=np.float64)
    z_bin_centers = (0.5 * (edges[:-1] + edges[1:])).astype(np.float64)

    z_hist_raw, _ = np.histogram(slab_z, bins=edges)
    z_histogram = z_hist_raw.astype(np.float64)

    min_dist_bins = max(1, int(np.floor(cfg.min_ceiling_height_m / b + 1e-9)))

    if has_class_split:
        floor_hist = np.histogram(floor_z, bins=edges)[0].astype(np.float64)
        ceiling_hist = np.histogram(ceiling_z, bins=edges)[0].astype(np.float64)

        f_max = float(floor_hist.max()) if len(floor_hist) > 0 else 0.0
        c_max = float(ceiling_hist.max()) if len(ceiling_hist) > 0 else 0.0

        f_bins, _ = find_peaks(
            floor_hist,
            distance=min_dist_bins,
            height=max(3.0, 0.02 * f_max),
            prominence=max(2.0, 0.01 * f_max),
        )
        c_bins, _ = find_peaks(
            ceiling_hist,
            distance=min_dist_bins,
            height=max(3.0, 0.02 * c_max),
            prominence=max(2.0, 0.01 * c_max),
        )

        floor_peaks = _refine_peaks_local_median(floor_z, f_bins, z_bin_centers, floor_hist, b)
        ceiling_peaks = _refine_peaks_local_median(
            ceiling_z, c_bins, z_bin_centers, ceiling_hist, b
        )
        storeys = _pair_split_peaks(
            floor_peaks,
            ceiling_peaks,
            cfg.min_ceiling_height_m,
            z_max,
            height_tol_m=b,
        )
    else:
        h_max = float(z_histogram.max()) if len(z_histogram) > 0 else 0.0
        min_h_allowed = max(
            1e-3,
            cfg.min_ceiling_height_m - min(b, 0.25 * cfg.min_ceiling_height_m) - 1e-6,
        )
        if (z_max - z_min) < 2.0 * cfg.min_ceiling_height_m:
            unsplit_dist_bins = max(1, min_dist_bins - 3)
            raw_bins, _ = find_peaks(
                z_histogram,
                distance=unsplit_dist_bins,
                height=max(3.0, 0.02 * h_max),
            )
            peaks = _refine_peaks_local_median(slab_z, raw_bins, z_bin_centers, z_histogram, b)
            if len(peaks) >= 2 and (peaks[-1][0] - peaks[0][0]) >= min_h_allowed:
                storeys = [
                    StoreyModel(
                        storey_id="L1",
                        name="Level_1",
                        z_floor=float(peaks[0][0]),
                        z_ceiling=float(peaks[-1][0]),
                    )
                ]
            else:
                storeys = []
        else:
            slab_dist_bins = max(1, int(round(0.15 / b)))
            raw_bins, _ = find_peaks(
                z_histogram,
                distance=slab_dist_bins,
                height=max(3.0, 0.05 * h_max),
                prominence=max(2.0, 0.03 * h_max),
            )
            peaks = _refine_peaks_local_median(slab_z, raw_bins, z_bin_centers, z_histogram, b)
            storeys = _pair_unsplit_peaks(peaks, cfg.min_ceiling_height_m, height_tol_m=b)

    if not storeys:
        logger.warning("No valid storeys detected from Z-histogram.")

    trimmed_indices_by_storey = {
        s.storey_id: trim_storey_slab_bands(cloud, s, slab_trim_m=cfg.slab_trim_m)
        for s in storeys
    }

    return StoreyDetectionResult(
        storeys=storeys,
        trimmed_indices_by_storey=trimmed_indices_by_storey,
        z_bin_centers=z_bin_centers,
        z_histogram=z_histogram,
    )
