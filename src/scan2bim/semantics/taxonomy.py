"""Canonical BIM semantic taxonomy mapping and geometric ceiling recovery."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

S3DIS_CLASSES: dict[int, str] = {
    0: "ceiling",
    1: "floor",
    2: "wall",
    3: "beam",
    4: "column",
    5: "window",
    6: "door",
    7: "table",
    8: "chair",
    9: "sofa",
    10: "bookcase",
    11: "board",
    12: "clutter",
}

CANONICAL_CLASSES: dict[int, str] = dict(S3DIS_CLASSES)
CANONICAL_CLASS_NAMES: tuple[str, ...] = tuple(CANONICAL_CLASSES[i] for i in range(13))
NUM_CANONICAL_CLASSES = 13

# Visual RGB palette (matching architectural BIM conventions) for UI / preview export
CANONICAL_PALETTE: dict[int, tuple[int, int, int]] = {
    0: (96, 165, 250),   # ceiling - sky blue
    1: (148, 163, 184),  # floor - slate
    2: (245, 158, 11),   # wall - amber
    3: (168, 85, 247),   # beam - purple
    4: (236, 72, 153),   # column - pink
    5: (56, 189, 248),   # window - cyan
    6: (34, 197, 94),    # door - emerald green
    7: (217, 119, 6),    # table - ochre
    8: (251, 146, 60),   # chair - orange
    9: (244, 114, 182),  # sofa - rose
    10: (163, 230, 53),  # bookcase - lime
    11: (45, 212, 191),  # board - teal
    12: (100, 116, 139), # clutter - muted gray
}

SCANNET20_CLASS_NAMES: tuple[str, ...] = (
    "wall",
    "floor",
    "cabinet",
    "bed",
    "chair",
    "sofa",
    "table",
    "door",
    "window",
    "bookshelf",
    "picture",
    "counter",
    "desk",
    "curtain",
    "refrigerator",
    "shower curtain",
    "toilet",
    "sink",
    "bathtub",
    "otherfurniture",
)

SCANNET20_TO_CANONICAL_NAME: dict[str, str] = {
    "wall": "wall",
    "floor": "floor",
    "cabinet": "clutter",
    "bed": "clutter",
    "chair": "chair",
    "sofa": "sofa",
    "table": "table",
    "door": "door",
    "window": "window",
    "bookshelf": "bookcase",
    "picture": "board",
    "counter": "clutter",
    "desk": "table",
    "curtain": "clutter",
    "refrigerator": "clutter",
    "shower curtain": "clutter",
    "toilet": "clutter",
    "sink": "clutter",
    "bathtub": "clutter",
    "otherfurniture": "clutter",
}

GEOMETRIC_BIM_CLASS_NAMES: tuple[str, ...] = (
    "ceiling",
    "floor",
    "wall",
    "beam",
    "column",
    "clutter",
)

_NAME_TO_CANONICAL_ID: dict[str, int] = {name: idx for idx, name in CANONICAL_CLASSES.items()}


def build_taxonomy_matrix(raw_class_names: tuple[str, ...] | list[str]) -> np.ndarray:
    """Build a (C_raw, 13) binary projection matrix mapping raw classes -> canonical IDs."""
    n_raw = len(raw_class_names)
    mat = np.zeros((n_raw, NUM_CANONICAL_CLASSES), dtype=np.float64)
    for raw_idx, raw_name in enumerate(raw_class_names):
        key = raw_name.strip().lower()
        if key in _NAME_TO_CANONICAL_ID:
            canon_idx = _NAME_TO_CANONICAL_ID[key]
        elif key in SCANNET20_TO_CANONICAL_NAME:
            canon_idx = _NAME_TO_CANONICAL_ID[SCANNET20_TO_CANONICAL_NAME[key]]
        else:
            canon_idx = _NAME_TO_CANONICAL_ID["clutter"]
        mat[raw_idx, canon_idx] = 1.0
    return mat


def map_raw_probs_to_canonical(
    raw_probs: np.ndarray,
    raw_class_names: tuple[str, ...] | list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, C_raw) probabilities into canonical 13-class probabilities and argmax IDs."""
    probs = np.asarray(raw_probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(raw_class_names):
        raise ValueError(
            f"raw_probs shape {probs.shape} does not match {len(raw_class_names)} classes."
        )
    proj = build_taxonomy_matrix(raw_class_names)
    canon = probs @ proj
    row_sums = canon.sum(axis=1, keepdims=True)
    fallback = 1.0 / NUM_CANONICAL_CLASSES
    canon = np.where(row_sums > 0.0, canon / np.maximum(row_sums, 1e-12), fallback)
    probs_f32 = canon.astype(np.float32)
    labels_i32 = np.argmax(probs_f32, axis=1).astype(np.int32)
    return probs_f32, labels_i32


def recover_ceiling_from_geometry(
    xyz: np.ndarray,
    normals: np.ndarray | None,
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    min_ceiling_above_floor_m: float = 1.85,
    horiz_nz_min: float = 0.82,
    slab_half_band_m: float = 0.14,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover canonical `ceiling` (class 0) points for taxonomies lacking ceiling (ScanNet-20).

    Detects upper horizontal Z peaks that are not already confident floor/furniture points and
    shifts probability mass to canonical `ceiling` (0) so downstream storey detection stays exact.
    """
    if normals is None or len(xyz) == 0:
        return probs, labels

    xyz_f64 = np.asarray(xyz, dtype=np.float64)
    nrms = np.asarray(normals, dtype=np.float64)
    if nrms.shape != xyz_f64.shape:
        return probs, labels

    horiz = np.abs(nrms[:, 2]) >= horiz_nz_min
    if int(np.count_nonzero(horiz)) < 20:
        return probs, labels

    z = xyz_f64[:, 2]
    floor_mask = horiz & (labels == 1)
    if int(np.count_nonzero(floor_mask)) >= 10:
        z_floor_ref = float(np.percentile(z[floor_mask], 15))
    else:
        z_floor_ref = float(np.percentile(z[horiz], 5))

    # Avoid reclassifying confident furniture tops (table=7, chair=8, sofa=9, bookcase=10)
    furniture_mask = np.isin(labels, [7, 8, 9, 10])
    cand_ceil = (
        horiz
        & (~floor_mask)
        & (~furniture_mask)
        & (z >= z_floor_ref + min_ceiling_above_floor_m)
    )
    if int(np.count_nonzero(cand_ceil)) < 15:
        return probs, labels

    z_cand = z[cand_ceil]
    z_min = float(z_cand.min())
    z_max = float(z_cand.max())
    if z_max - z_min < 0.04:
        slab_mask = cand_ceil
    else:
        bin_w = 0.04
        bins = np.arange(z_min - bin_w, z_max + 2.0 * bin_w, bin_w)
        hist, edges = np.histogram(z_cand, bins=bins)
        peaks, _ = find_peaks(
            hist,
            height=max(10.0, 0.12 * float(hist.max())),
            distance=max(1, int(round(1.5 / bin_w))),
        )
        centers = 0.5 * (edges[:-1] + edges[1:])
        slab_mask = np.zeros(len(xyz_f64), dtype=bool)
        if len(peaks) > 0:
            for p_idx in peaks:
                z_p = float(centers[int(p_idx)])
                slab_mask |= cand_ceil & (np.abs(z - z_p) <= slab_half_band_m)
        else:
            # Fallback: top dominant horizontal plane among ceiling candidates
            top_idx = int(np.argmax(hist))
            z_p = float(centers[top_idx])
            slab_mask = cand_ceil & (np.abs(z - z_p) <= slab_half_band_m)

    if not np.any(slab_mask):
        return probs, labels

    out_probs = probs.astype(np.float64, copy=True)
    # Shift non-ceiling probability down and promote ceiling confidence
    out_probs[slab_mask, :] *= 0.15
    out_probs[slab_mask, 0] = np.maximum(out_probs[slab_mask, 0], 0.85)
    row_sums = out_probs[slab_mask].sum(axis=1, keepdims=True)
    out_probs[slab_mask] /= np.maximum(row_sums, 1e-12)
    probs_f32 = out_probs.astype(np.float32)
    labels_i32 = np.argmax(probs_f32, axis=1).astype(np.int32)
    return probs_f32, labels_i32
