"""Shared helpers for spatial XY tiling, Branch A normal propagation, and label summaries."""

from __future__ import annotations

import logging

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from scan2bim.schemas import PointCloudBatch
from scan2bim.semantics.taxonomy import CANONICAL_CLASSES

logger = logging.getLogger(__name__)


def generate_xy_tiles(
    xy: np.ndarray,
    tile_size_m: float,
    tile_overlap_m: float,
) -> list[tuple[float, float, float, float]]:
    """Partition an XY bounding box into overlapping spatial tiles."""
    x_min, y_min = float(xy[:, 0].min()), float(xy[:, 1].min())
    x_max, y_max = float(xy[:, 0].max()), float(xy[:, 1].max())
    if (x_max - x_min) <= tile_size_m and (y_max - y_min) <= tile_size_m:
        return [(x_min, x_max, y_min, y_max)]

    stride = tile_size_m - tile_overlap_m

    def _axis_starts(lo: float, hi: float) -> list[float]:
        if (hi - lo) <= tile_size_m:
            return [lo]
        starts: list[float] = []
        cur = lo
        while cur + tile_size_m < hi - 1e-6:
            starts.append(cur)
            cur += stride
        last = max(lo, hi - tile_size_m)
        if not starts or abs(starts[-1] - last) > 1e-6:
            starts.append(last)
        return starts

    xs = _axis_starts(x_min, x_max)
    ys = _axis_starts(y_min, y_max)
    tiles: list[tuple[float, float, float, float]] = []
    for x0 in xs:
        for y0 in ys:
            tiles.append((x0, x0 + tile_size_m, y0, y0 + tile_size_m))
    return tiles


def ensure_branch_a_normals(
    branch_a: PointCloudBatch,
    branch_b: PointCloudBatch | None = None,
    *,
    radius_m: float = 0.08,
    max_nn: int = 30,
) -> np.ndarray:
    """Return valid (N, 3) unit normals for Branch A without mutating dual-branch contracts.

    Preference order:
    1. Pre-existing finite non-zero `branch_a.normals`.
    2. Nearest-neighbor transfer from oriented `branch_b.normals` via cKDTree.
    3. Local Open3D normal estimation + consistent tangent-plane fallback.
    """
    xyz_a = np.asarray(branch_a.xyz, dtype=np.float64)
    n_pts = len(xyz_a)
    if n_pts == 0:
        return np.zeros((0, 3), dtype=np.float64)

    if branch_a.normals is not None and len(branch_a.normals) == n_pts:
        nrms = np.asarray(branch_a.normals, dtype=np.float64)
        norms = np.linalg.norm(nrms, axis=1)
        if np.all(np.isfinite(nrms)) and np.all(norms > 1e-6):
            return (nrms / norms[:, None]).astype(np.float64)

    if (
        branch_b is not None
        and branch_b.normals is not None
        and len(branch_b.xyz) > 0
        and len(branch_b.normals) == len(branch_b.xyz)
    ):
        xyz_b = np.asarray(branch_b.xyz, dtype=np.float64)
        nrms_b = np.asarray(branch_b.normals, dtype=np.float64)
        tree = cKDTree(xyz_b)
        _, nn_idx = tree.query(xyz_a, k=1, workers=-1)
        nrms = nrms_b[nn_idx].copy()
        norms = np.linalg.norm(nrms, axis=1)
        bad = (~np.isfinite(norms)) | (norms <= 1e-6)
        if np.any(bad):
            nrms[bad] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            norms[bad] = 1.0
        return (nrms / norms[:, None]).astype(np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz_a)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius_m, max_nn=max_nn)
    )
    if n_pts >= 4:
        try:
            pcd.orient_normals_consistent_tangent_plane(k=min(12, n_pts - 1))
        except Exception as exc:  # pragma: no cover
            logger.debug("Tangent-plane normal orientation skipped: %s", exc)
    nrms = np.asarray(pcd.normals, dtype=np.float64)
    norms = np.linalg.norm(nrms, axis=1)
    bad = (~np.isfinite(norms)) | (norms <= 1e-6)
    if np.any(bad):
        nrms[bad] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        norms[bad] = 1.0
    return (nrms / norms[:, None]).astype(np.float64)


def compute_class_histogram(
    labels: np.ndarray,
    class_names: dict[int, str] | tuple[str, ...] | list[str] | None = None,
) -> dict[str, int]:
    """Summarize point counts per semantic class name."""
    arr = np.asarray(labels, dtype=np.int32).ravel()
    if arr.size == 0:
        return {}
    names = class_names if class_names is not None else CANONICAL_CLASSES
    uniq, counts = np.unique(arr, return_counts=True)
    hist: dict[str, int] = {}
    for cid, cnt in zip(uniq.tolist(), counts.tolist(), strict=True):
        if isinstance(names, dict):
            cname = names.get(int(cid), f"class_{cid}")
        elif 0 <= int(cid) < len(names):
            cname = str(names[int(cid)])
        else:
            cname = f"class_{cid}"
        hist[cname] = int(cnt)
    return hist
