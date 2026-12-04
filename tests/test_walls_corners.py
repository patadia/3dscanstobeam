"""Synthetic unit and acceptance tests for Milestone 3 (storeys, walls, corner graph)."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
from shapely.geometry import Polygon

from scan2bim.config import GeometryConfig
from scan2bim.geometry import (
    CornerGraphResult,
    StoreyDetectionResult,
    WallCandidate,
    build_corner_graph_and_snap,
    detect_storeys,
    extract_walls_for_storey,
    trim_storey_slab_bands,
)
from scan2bim.schemas import PointCloudBatch, StoreyModel


def _sample_plane_with_normal(
    origin: tuple[float, float, float],
    u_vec: tuple[float, float, float],
    v_vec: tuple[float, float, float],
    u_range: tuple[float, float],
    v_range: tuple[float, float],
    normal: tuple[float, float, float],
    label: int,
    spacing: float = 0.015,
    hole_u_range: tuple[float, float] | None = None,
    hole_v_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a 3D planar grid with constant normal and S3DIS semantic label."""
    us = np.arange(u_range[0], u_range[1] + 0.5 * spacing, spacing, dtype=np.float64)
    vs = np.arange(v_range[0], v_range[1] + 0.5 * spacing, spacing, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    u_flat = uu.ravel()
    v_flat = vv.ravel()

    if hole_u_range is not None and hole_v_range is not None:
        in_hole = (
            (u_flat >= hole_u_range[0])
            & (u_flat <= hole_u_range[1])
            & (v_flat >= hole_v_range[0])
            & (v_flat <= hole_v_range[1])
        )
        u_flat = u_flat[~in_hole]
        v_flat = v_flat[~in_hole]

    o = np.asarray(origin, dtype=np.float64)
    eu = np.asarray(u_vec, dtype=np.float64)
    ev = np.asarray(v_vec, dtype=np.float64)
    pts = o[None, :] + u_flat[:, None] * eu[None, :] + v_flat[:, None] * ev[None, :]
    nrm = np.asarray(normal, dtype=np.float64)
    nrm = nrm / np.linalg.norm(nrm)
    nrms = np.tile(nrm[None, :], (len(pts), 1))
    labels = np.full(len(pts), label, dtype=np.int32)
    return pts, nrms, labels


def _sample_clutter_box(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    label: int,
    spacing: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample vertical & top faces of an axis-aligned furniture/clutter block."""
    x0, x1 = x_range
    y0, y1 = y_range
    z0, z1 = z_range
    parts = [
        _sample_plane_with_normal(
            (0.0, y0, 0.0), (1, 0, 0), (0, 0, 1), (x0, x1), (z0, z1), (0, -1, 0), label, spacing
        ),
        _sample_plane_with_normal(
            (0.0, y1, 0.0), (1, 0, 0), (0, 0, 1), (x0, x1), (z0, z1), (0, 1, 0), label, spacing
        ),
        _sample_plane_with_normal(
            (x0, 0.0, 0.0), (0, 1, 0), (0, 0, 1), (y0, y1), (z0, z1), (-1, 0, 0), label, spacing
        ),
        _sample_plane_with_normal(
            (x1, 0.0, 0.0), (0, 1, 0), (0, 0, 1), (y0, y1), (z0, z1), (1, 0, 0), label, spacing
        ),
        _sample_plane_with_normal(
            (0.0, 0.0, z1), (1, 0, 0), (0, 1, 0), (x0, x1), (y0, y1), (0, 0, 1), label, spacing
        ),
    ]
    return (
        np.vstack([p[0] for p in parts]),
        np.vstack([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
    )


def _assemble_batch(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    noise_std_m: float = 0.0,
    seed: int = 42,
    include_semantics: bool = True,
) -> PointCloudBatch:
    xyz = np.vstack([p[0] for p in parts]).astype(np.float64)
    normals = np.vstack([p[1] for p in parts]).astype(np.float64)
    labels = np.concatenate([p[2] for p in parts]).astype(np.int32)

    if noise_std_m > 0.0:
        rng = np.random.default_rng(seed)
        xyz = xyz + rng.normal(0.0, noise_std_m, size=xyz.shape)

    rgb = np.full((len(xyz), 3), 0.7, dtype=np.float32)
    probs = np.zeros((len(xyz), 13), dtype=np.float32)
    probs[np.arange(len(xyz)), labels] = 0.95

    return PointCloudBatch(
        xyz=xyz,
        rgb=rgb,
        normals=normals,
        semantic_labels=labels if include_semantics else None,
        semantic_probs=probs if include_semantics else None,
    )


def _make_two_room_parts(
    *,
    z_floor: float = 0.0,
    z_ceiling: float = 3.0,
    perim_t: float = 0.20,
    part_t: float = 0.15,
    spacing: float = 0.015,
    with_doorway: bool = True,
    with_occluding_clutter: bool = True,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build two-room layout [0, 8] x [0, 4] with 0.20 m perimeter & 0.15 m partition."""
    lx, wy = 8.0, 4.0
    x_part = 4.0
    half_p = 0.5 * part_t

    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    # Floor and ceiling spanning outer envelope
    parts.append(
        _sample_plane_with_normal(
            (0.0, 0.0, z_floor),
            (1, 0, 0),
            (0, 1, 0),
            (-perim_t, lx + perim_t),
            (-perim_t, wy + perim_t),
            (0, 0, 1),
            1,
            spacing,
        )
    )
    parts.append(
        _sample_plane_with_normal(
            (0.0, 0.0, z_ceiling),
            (1, 0, 0),
            (0, 1, 0),
            (-perim_t, lx + perim_t),
            (-perim_t, wy + perim_t),
            (0, 0, -1),
            0,
            spacing,
        )
    )

    # South wall (y in [-perim_t, 0.0]), occluded on inner face if requested
    occ_u = (1.5, 2.5) if with_occluding_clutter else None
    occ_v = (z_floor, z_floor + 1.50) if with_occluding_clutter else None
    parts.append(
        _sample_plane_with_normal(
            (0.0, 0.0, 0.0),
            (1, 0, 0),
            (0, 0, 1),
            (0.0, lx),
            (z_floor, z_ceiling),
            (0, 1, 0),
            2,
            spacing,
            hole_u_range=occ_u,
            hole_v_range=occ_v,
        )
    )
    parts.append(
        _sample_plane_with_normal(
            (0.0, -perim_t, 0.0),
            (1, 0, 0),
            (0, 0, 1),
            (-perim_t, lx + perim_t),
            (z_floor, z_ceiling),
            (0, -1, 0),
            2,
            spacing,
        )
    )

    # North wall (y in [wy, wy + perim_t])
    parts.append(
        _sample_plane_with_normal(
            (0.0, wy, 0.0),
            (1, 0, 0),
            (0, 0, 1),
            (0.0, lx),
            (z_floor, z_ceiling),
            (0, -1, 0),
            2,
            spacing,
        )
    )
    parts.append(
        _sample_plane_with_normal(
            (0.0, wy + perim_t, 0.0),
            (1, 0, 0),
            (0, 0, 1),
            (-perim_t, lx + perim_t),
            (z_floor, z_ceiling),
            (0, 1, 0),
            2,
            spacing,
        )
    )

    # West wall (x in [-perim_t, 0.0])
    parts.append(
        _sample_plane_with_normal(
            (0.0, 0.0, 0.0),
            (0, 1, 0),
            (0, 0, 1),
            (0.0, wy),
            (z_floor, z_ceiling),
            (1, 0, 0),
            2,
            spacing,
        )
    )
    parts.append(
        _sample_plane_with_normal(
            (-perim_t, 0.0, 0.0),
            (0, 1, 0),
            (0, 0, 1),
            (-perim_t, wy + perim_t),
            (z_floor, z_ceiling),
            (-1, 0, 0),
            2,
            spacing,
        )
    )

    # East wall (x in [lx, lx + perim_t])
    parts.append(
        _sample_plane_with_normal(
            (lx, 0.0, 0.0),
            (0, 1, 0),
            (0, 0, 1),
            (0.0, wy),
            (z_floor, z_ceiling),
            (-1, 0, 0),
            2,
            spacing,
        )
    )
    parts.append(
        _sample_plane_with_normal(
            (lx + perim_t, 0.0, 0.0),
            (0, 1, 0),
            (0, 0, 1),
            (-perim_t, wy + perim_t),
            (z_floor, z_ceiling),
            (1, 0, 0),
            2,
            spacing,
        )
    )

    # Interior 0.15 m partition wall at x = 4.0 (optional 0.90 m doorway)
    door_u = (1.55, 2.45) if with_doorway else None
    door_v = (z_floor, z_floor + 2.10) if with_doorway else None
    parts.append(
        _sample_plane_with_normal(
            (x_part - half_p, 0.0, 0.0),
            (0, 1, 0),
            (0, 0, 1),
            (0.0, wy),
            (z_floor, z_ceiling),
            (-1, 0, 0),
            2,
            spacing,
            hole_u_range=door_u,
            hole_v_range=door_v,
        )
    )
    parts.append(
        _sample_plane_with_normal(
            (x_part + half_p, 0.0, 0.0),
            (0, 1, 0),
            (0, 0, 1),
            (0.0, wy),
            (z_floor, z_ceiling),
            (1, 0, 0),
            2,
            spacing,
            hole_u_range=door_u,
            hole_v_range=door_v,
        )
    )

    if with_occluding_clutter:
        # Bookcase occluding south wall [1.5, 2.5] up to z = 1.50 m
        parts.append(
            _sample_clutter_box(
                (1.5, 2.5), (0.02, 0.45), (z_floor, z_floor + 1.50), label=10, spacing=0.02
            )
        )
        # Desk in Room 2
        parts.append(
            _sample_clutter_box(
                (5.2, 6.4), (1.4, 2.2), (z_floor, z_floor + 0.75), label=7, spacing=0.02
            )
        )

    return parts


def test_detect_storeys_single_and_slab_trim() -> None:
    parts = [
        _sample_plane_with_normal((0, 0, 0.0), (1, 0, 0), (0, 1, 0), (0, 6), (0, 4), (0, 0, 1), 1),
        _sample_plane_with_normal(
            (0, 0, 3.0), (1, 0, 0), (0, 1, 0), (0, 6), (0, 4), (0, 0, -1), 0
        ),
        _sample_plane_with_normal((0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 6), (0, 3), (0, 1, 0), 2),
        _sample_plane_with_normal((0, 4, 0), (1, 0, 0), (0, 0, 1), (0, 6), (0, 3), (0, -1, 0), 2),
        # Baseboard/cornice noise inside slab trim band
        _sample_plane_with_normal(
            (0, 0.02, 0.04), (1, 0, 0), (0, 1, 0), (0, 6), (0.0, 0.03), (0, 0, 1), 12, spacing=0.03
        ),
        _sample_plane_with_normal(
            (0, 0.02, 2.96), (1, 0, 0), (0, 1, 0), (0, 6), (0.0, 0.03), (0, 0, -1), 12, spacing=0.03
        ),
    ]
    cloud = _assemble_batch(parts, noise_std_m=0.002)
    res: StoreyDetectionResult = detect_storeys(cloud)

    assert len(res.storeys) == 1
    storey = res.storeys[0]
    assert abs(storey.z_floor - 0.0) <= 0.01
    assert abs(storey.z_ceiling - 3.0) <= 0.01

    trimmed = res.trimmed_indices_by_storey[storey.storey_id]
    assert len(trimmed) > 0
    z_trimmed = cloud.xyz[trimmed, 2]
    assert np.all(z_trimmed > storey.z_floor + 0.08)
    assert np.all(z_trimmed < storey.z_ceiling - 0.08)

    # Also verify horizontal normal fallback when semantic_labels is None
    cloud_no_sem = _assemble_batch(parts, noise_std_m=0.002, include_semantics=False)
    res_fallback = detect_storeys(cloud_no_sem)
    assert len(res_fallback.storeys) == 1
    assert abs(res_fallback.storeys[0].z_floor - 0.0) <= 0.01
    assert abs(res_fallback.storeys[0].z_ceiling - 3.0) <= 0.01

    manual_trim = trim_storey_slab_bands(cloud, storey, slab_trim_m=0.08)
    assert np.array_equal(trimmed, manual_trim)


def test_detect_storeys_multi_storey() -> None:
    parts = [
        # Storey 1: [0.00, 3.00]
        _sample_plane_with_normal((0, 0, 0.0), (1, 0, 0), (0, 1, 0), (0, 5), (0, 4), (0, 0, 1), 1),
        _sample_plane_with_normal(
            (0, 0, 3.0), (1, 0, 0), (0, 1, 0), (0, 5), (0, 4), (0, 0, -1), 0
        ),
        _sample_plane_with_normal(
            (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 5), (0.0, 3.0), (0, 1, 0), 2
        ),
        # Storey 2: [3.25, 6.20] (0.25 m inter-storey slab)
        _sample_plane_with_normal(
            (0, 0, 3.25), (1, 0, 0), (0, 1, 0), (0, 5), (0, 4), (0, 0, 1), 1
        ),
        _sample_plane_with_normal(
            (0, 0, 6.20), (1, 0, 0), (0, 1, 0), (0, 5), (0, 4), (0, 0, -1), 0
        ),
        _sample_plane_with_normal(
            (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 5), (3.25, 6.20), (0, 1, 0), 2
        ),
    ]
    cloud = _assemble_batch(parts, noise_std_m=0.002)
    res = detect_storeys(cloud)

    assert len(res.storeys) == 2
    s1, s2 = res.storeys
    assert abs(s1.z_floor - 0.0) <= 0.01
    assert abs(s1.z_ceiling - 3.0) <= 0.01
    assert abs(s2.z_floor - 3.25) <= 0.01
    assert abs(s2.z_ceiling - 6.20) <= 0.01

    idx1 = res.trimmed_indices_by_storey[s1.storey_id]
    idx2 = res.trimmed_indices_by_storey[s2.storey_id]
    assert len(np.intersect1d(idx1, idx2)) == 0
    z1 = cloud.xyz[idx1, 2]
    z2 = cloud.xyz[idx2, 2]
    assert np.all((z1 > s1.z_floor + 0.08) & (z1 < s1.z_ceiling - 0.08))
    assert np.all((z2 > s2.z_floor + 0.08) & (z2 < s2.z_ceiling - 0.08))


def test_extract_walls_dual_thickness_and_clutter_occlusion() -> None:
    parts = _make_two_room_parts(
        perim_t=0.20, part_t=0.15, with_doorway=True, with_occluding_clutter=True
    )
    cloud = _assemble_batch(parts, noise_std_m=0.002)
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    trimmed = trim_storey_slab_bands(cloud, storey, slab_trim_m=0.08)
    cands = extract_walls_for_storey(cloud, storey, trimmed_indices=trimmed)

    # 4 perimeter 0.20 m walls + 1 interior 0.15 m partition wall = 5 walls (no clutter FPs)
    assert len(cands) == 5
    assert all(c.thickness_source == "measured_dual_face" for c in cands)

    thicknesses = sorted(c.thickness for c in cands)
    assert abs(thicknesses[0] - 0.15) <= 0.01
    for t in thicknesses[1:]:
        assert abs(t - 0.20) <= 0.01

    # Check the occluded South wall (near y = -0.10) remained unfractured ~8.4 m
    south_walls = [
        c for c in cands if abs(0.5 * (c.start_xy[1] + c.end_xy[1]) - (-0.10)) < 0.03
    ]
    assert len(south_walls) == 1
    sw = south_walls[0]
    sw_len = float(np.hypot(sw.end_xy[0] - sw.start_xy[0], sw.end_xy[1] - sw.start_xy[1]))
    assert sw_len >= 8.0


def test_extract_walls_single_sided_fallback() -> None:
    parts = [
        _sample_plane_with_normal(
            (0, 0, 0.0), (1, 0, 0), (0, 1, 0), (-0.2, 6.0), (-0.2, 4.2), (0, 0, 1), 1
        ),
        _sample_plane_with_normal(
            (0, 0, 3.0), (1, 0, 0), (0, 1, 0), (-0.2, 6.0), (-0.2, 4.2), (0, 0, -1), 0
        ),
        # Dual-face South, North, West walls (0.20 m)
        _sample_plane_with_normal((0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 6), (0, 3), (0, 1, 0), 2),
        _sample_plane_with_normal(
            (0, -0.2, 0), (1, 0, 0), (0, 0, 1), (-0.2, 6), (0, 3), (0, -1, 0), 2
        ),
        _sample_plane_with_normal((0, 4, 0), (1, 0, 0), (0, 0, 1), (0, 6), (0, 3), (0, -1, 0), 2),
        _sample_plane_with_normal(
            (0, 4.2, 0), (1, 0, 0), (0, 0, 1), (-0.2, 6), (0, 3), (0, 1, 0), 2
        ),
        _sample_plane_with_normal((0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 4), (0, 3), (1, 0, 0), 2),
        _sample_plane_with_normal(
            (-0.2, 0, 0), (0, 1, 0), (0, 0, 1), (-0.2, 4.2), (0, 3), (-1, 0, 0), 2
        ),
        # Single-sided East wall at x = 6.0 (normal pointing inward (-1, 0, 0))
        _sample_plane_with_normal(
            (6.0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 4), (0, 3), (-1, 0, 0), 2
        ),
    ]
    cloud = _assemble_batch(parts)
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    cands = extract_walls_for_storey(cloud, storey)

    assert len(cands) == 4
    inferred = [c for c in cands if c.thickness_source == "inferred_default"]
    assert len(inferred) == 1
    east = inferred[0]
    assert east.thickness == pytest.approx(0.20)
    # Centerline must be offset opposite inward normal (-1, 0) -> x = 6.0 + 0.10 = 6.10, y in [0, 4]
    assert east.start_xy[0] == pytest.approx(6.10, abs=0.01)
    assert east.end_xy[0] == pytest.approx(6.10, abs=0.01)
    assert min(east.start_xy[1], east.end_xy[1]) == pytest.approx(0.0, abs=0.02)
    assert max(east.start_xy[1], east.end_xy[1]) == pytest.approx(4.0, abs=0.02)

    # Off-origin single-sided wall: x = 16.0, y in [10.0, 14.0], normal (-1, 0, 0)
    off_parts = [
        _sample_plane_with_normal(
            (12.0, 10.0, 0.0), (1, 0, 0), (0, 1, 0), (0.0, 4.0), (0.0, 4.0), (0, 0, 1), 1
        ),
        _sample_plane_with_normal(
            (12.0, 10.0, 3.0), (1, 0, 0), (0, 1, 0), (0.0, 4.0), (0.0, 4.0), (0, 0, -1), 0
        ),
        _sample_plane_with_normal(
            (16.0, 10.0, 0.0), (0, 1, 0), (0, 0, 1), (0.0, 4.0), (0.0, 3.0), (-1, 0, 0), 2
        ),
    ]
    off_cloud = _assemble_batch(off_parts)
    off_cands = extract_walls_for_storey(off_cloud, storey)
    assert len(off_cands) == 1
    off_w = off_cands[0]
    assert off_w.thickness_source == "inferred_default"
    assert off_w.thickness == pytest.approx(0.20)
    assert off_w.start_xy[0] == pytest.approx(16.10, abs=0.01)
    assert off_w.end_xy[0] == pytest.approx(16.10, abs=0.01)
    assert min(off_w.start_xy[1], off_w.end_xy[1]) == pytest.approx(10.0, abs=0.02)
    assert max(off_w.start_xy[1], off_w.end_xy[1]) == pytest.approx(14.0, abs=0.02)


def test_extract_walls_low_ceiling_and_empty_alcove_guard() -> None:
    # Low ceiling (2.10 m) + narrow 0.25 m empty alcove containing floor points
    parts = [
        _sample_plane_with_normal(
            (0, 0, 0.0), (1, 0, 0), (0, 1, 0), (0, 4.0), (0, 0.25), (0, 0, 1), 1
        ),
        _sample_plane_with_normal(
            (0, 0, 2.10), (1, 0, 0), (0, 1, 0), (0, 4.0), (0, 0.25), (0, 0, -1), 0
        ),
        # Face-to-face alcove walls pointing inward toward each other across y in [0.0, 0.25]
        _sample_plane_with_normal(
            (0, 0.0, 0), (1, 0, 0), (0, 0, 1), (0, 4.0), (0, 2.10), (0, 1, 0), 2
        ),
        _sample_plane_with_normal(
            (0, 0.25, 0), (1, 0, 0), (0, 0, 1), (0, 4.0), (0, 2.10), (0, -1, 0), 2
        ),
    ]
    cloud = _assemble_batch(parts)
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=2.10)
    cands = extract_walls_for_storey(cloud, storey)

    # Must NOT falsely pair the 0.25 m empty alcove as a single solid wall
    assert len(cands) == 2
    assert all(c.thickness_source == "inferred_default" for c in cands)
    assert all(c.thickness == pytest.approx(0.20) for c in cands)


def test_corner_graph_l_t_x_overshoot_and_dead_end() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    # Layout:
    # - South wall: (0.22, 0.0) -> (8.20, 0.0) (0.22m L-gap, 0.20m overshoot at x=8.0)
    # - West wall:  (0.0, 0.0) -> (0.0, 3.80)  (meets South at (0,0), 0.20m short of y=4.0)
    # - North wall: (0.0, 4.0) -> (8.0, 4.0)
    # - East wall:  (8.0, 0.0) -> (8.0, 4.0)
    # - Partition T-wall: (4.0, 0.18) -> (4.0, 4.0) (0.18m T-gap to South)
    # - X-crossing internal pair inside Room 2:
    #   - Horizontal bar: (4.0, 2.0) -> (8.0, 2.0) (T at x=4, T at x=8)
    #   - Vertical bar:   (6.0, 0.0) -> (6.0, 4.0) (T at y=0, X at (6,2), T at y=4)
    # - Wing dead-end stub: 0.60 m (> 0.35 m) past East wall at (8.0, 1.0) -> (8.60, 1.0)
    cands = [
        WallCandidate(
            wall_id="w1", storey_id="L1", start_xy=(0.22, 0.0), end_xy=(8.20, 0.0),
            thickness=0.20, thickness_source="measured_dual_face", normal_xy=(0.0, 1.0),
            supporting_indices=np.array([0, 1], dtype=np.int64),
        ),
        WallCandidate(
            wall_id="w2", storey_id="L1", start_xy=(0.0, 0.0), end_xy=(0.0, 3.80),
            thickness=0.20, thickness_source="measured_dual_face", normal_xy=(1.0, 0.0),
            supporting_indices=np.array([2, 3], dtype=np.int64),
        ),
        WallCandidate(
            wall_id="w3", storey_id="L1", start_xy=(0.0, 4.0), end_xy=(8.0, 4.0),
            thickness=0.20, thickness_source="measured_dual_face", normal_xy=(0.0, -1.0),
            supporting_indices=np.array([4, 5], dtype=np.int64),
        ),
        WallCandidate(
            wall_id="w4", storey_id="L1", start_xy=(8.0, 0.0), end_xy=(8.0, 4.0),
            thickness=0.20, thickness_source="measured_dual_face", normal_xy=(-1.0, 0.0),
            supporting_indices=np.array([6, 7], dtype=np.int64),
        ),
        WallCandidate(
            wall_id="w5", storey_id="L1", start_xy=(4.0, 0.18), end_xy=(4.0, 4.0),
            thickness=0.15, thickness_source="measured_dual_face", normal_xy=(1.0, 0.0),
            supporting_indices=np.array([8, 9], dtype=np.int64),
        ),
        WallCandidate(
            wall_id="w6", storey_id="L1", start_xy=(4.0, 2.0), end_xy=(8.0, 2.0),
            thickness=0.15, thickness_source="measured_dual_face", normal_xy=(0.0, 1.0),
            supporting_indices=np.array([10, 11], dtype=np.int64),
        ),
        WallCandidate(
            wall_id="w7", storey_id="L1", start_xy=(6.0, 0.0), end_xy=(6.0, 4.0),
            thickness=0.15, thickness_source="measured_dual_face", normal_xy=(1.0, 0.0),
            supporting_indices=np.array([12, 13], dtype=np.int64),
        ),
        WallCandidate(
            wall_id="w8", storey_id="L1", start_xy=(8.0, 1.0), end_xy=(8.60, 1.0),
            thickness=0.20, thickness_source="inferred_default", normal_xy=(0.0, 1.0),
            supporting_indices=np.array([14, 15], dtype=np.int64),
        ),
    ]

    res: CornerGraphResult = build_corner_graph_and_snap(cands, storey)
    assert len(res.walls) == 8
    assert nx.is_connected(res.graph)

    # Check South wall overshoot trimmed from 8.20 -> 8.00 and left extended from 0.22 -> 0.00
    south = [w for w in res.walls if abs(w.start_xyz[1]) < 1e-6 and abs(w.end_xyz[1]) < 1e-6][0]
    assert south.start_xyz[0] == pytest.approx(0.0, abs=1e-6)
    assert south.end_xyz[0] == pytest.approx(8.0, abs=1e-6)

    # Check node junction types & degrees
    jtypes = {n: d["junction_type"] for n, d in res.graph.nodes(data=True)}
    degs = dict(res.graph.degree())
    assert degs[(0.0, 0.0)] == 2 and jtypes[(0.0, 0.0)] == "L"
    assert degs[(8.0, 0.0)] == 2 and jtypes[(8.0, 0.0)] == "L"
    assert degs[(0.0, 4.0)] == 2 and jtypes[(0.0, 4.0)] == "L"
    assert degs[(8.0, 4.0)] == 2 and jtypes[(8.0, 4.0)] == "L"
    assert degs[(4.0, 0.0)] == 3 and jtypes[(4.0, 0.0)] == "T"
    assert degs[(6.0, 2.0)] == 4 and jtypes[(6.0, 2.0)] == "X"
    # Only the 0.60 m wing stub tip has degree == 1
    dead_ends = [n for n, d in degs.items() if d == 1]
    assert dead_ends == [(8.6, 1.0)]

    # Polygons valid and zero L/T overlap
    for wid, poly in res.wall_polygons.items():
        assert isinstance(poly, Polygon)
        assert poly.is_valid and not poly.is_empty and poly.area > 0.0
        assert wid in res.supporting_indices_by_wall

    # L-corner South vs West overlap check
    west = [w for w in res.walls if abs(w.start_xyz[0]) < 1e-6 and abs(w.end_xyz[0]) < 1e-6][0]
    l_inter = res.wall_polygons[south.wall_id].intersection(res.wall_polygons[west.wall_id])
    assert l_inter.area < 1e-6
    # T-junction partition vs South overlap check
    part_w = [
        w for w in res.walls if abs(w.start_xyz[0] - 4.0) < 1e-6 and abs(w.end_xyz[0] - 4.0) < 1e-6
    ][0]
    assert (
        res.wall_polygons[part_w.wall_id].intersection(res.wall_polygons[south.wall_id]).area < 1e-6
    )


def test_corner_graph_collinear_merge_and_parallel_guard() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    # Two collinear segments with 0.20 m gap & 0.01 m perp offset -> must merge
    # Plus two parallel walls (1.50 m apart, one exact parallel, one with 1 deg noise)
    dy_1deg = 4.0 * np.tan(np.deg2rad(1.0))
    cands = [
        WallCandidate(
            wall_id="c1", storey_id="L1", start_xy=(0.0, 0.0), end_xy=(3.0, 0.0),
            thickness=0.20, thickness_source="measured_dual_face", normal_xy=(0.0, 1.0),
            supporting_indices=np.array([1, 2, 3], dtype=np.int64),
        ),
        WallCandidate(
            wall_id="c2", storey_id="L1", start_xy=(3.20, 0.01), end_xy=(6.0, 0.01),
            thickness=0.20, thickness_source="measured_dual_face", normal_xy=(0.0, 1.0),
            supporting_indices=np.array([4, 5, 6], dtype=np.int64),
        ),
        WallCandidate(
            wall_id="p1", storey_id="L1", start_xy=(0.0, 1.50), end_xy=(6.0, 1.50),
            thickness=0.20, thickness_source="measured_dual_face", normal_xy=(0.0, 1.0),
            supporting_indices=np.array([7, 8], dtype=np.int64),
        ),
        WallCandidate(
            wall_id="p2", storey_id="L1", start_xy=(0.0, 3.0), end_xy=(4.0, 3.0 + dy_1deg),
            thickness=0.20, thickness_source="measured_dual_face", normal_xy=(0.0, 1.0),
            supporting_indices=np.array([9, 10], dtype=np.int64),
        ),
    ]
    res = build_corner_graph_and_snap(cands, storey)

    # c1 + c2 merged -> 3 total walls, zero intersections between parallel walls
    assert len(res.walls) == 3
    merged_wall = [w for w in res.walls if abs(w.start_xyz[1]) < 0.1][0]
    assert len(res.supporting_indices_by_wall[merged_wall.wall_id]) == 6
    assert res.graph.number_of_edges() == 3
    assert res.graph.number_of_nodes() == 6


def test_m3_end_to_end_multi_room_acceptance() -> None:
    parts = _make_two_room_parts(
        z_floor=0.0,
        z_ceiling=3.0,
        perim_t=0.20,
        part_t=0.15,
        with_doorway=True,
        with_occluding_clutter=True,
    )
    cloud = _assemble_batch(parts, noise_std_m=0.003, seed=7)
    cfg = GeometryConfig()

    storey_res = detect_storeys(cloud, cfg)
    assert len(storey_res.storeys) == 1
    storey = storey_res.storeys[0]
    assert abs(storey.z_floor - 0.0) <= 0.01
    assert abs(storey.z_ceiling - 3.0) <= 0.01

    trimmed = storey_res.trimmed_indices_by_storey[storey.storey_id]
    cands = extract_walls_for_storey(cloud, storey, trimmed_indices=trimmed, cfg=cfg)
    assert len(cands) == 5

    graph_res = build_corner_graph_and_snap(cands, storey, cfg)
    assert len(graph_res.walls) == 5
    assert nx.is_connected(graph_res.graph)
    assert all(deg >= 2 for _, deg in graph_res.graph.degree())

    jtypes = [d["junction_type"] for _, d in graph_res.graph.nodes(data=True)]
    assert jtypes.count("L") == 4
    assert jtypes.count("T") == 2

    thicknesses = sorted(w.thickness for w in graph_res.walls)
    assert abs(thicknesses[0] - 0.15) <= 0.01
    for t in thicknesses[1:]:
        assert abs(t - 0.20) <= 0.01

    for wall in graph_res.walls:
        assert wall.thickness_source == "measured_dual_face"
        assert abs(wall.height - (storey.z_ceiling - storey.z_floor)) < 1e-9
        poly = graph_res.wall_polygons[wall.wall_id]
        assert isinstance(poly, Polygon)
        assert poly.is_valid and not poly.is_empty and poly.area > 0.0
        assert len(graph_res.supporting_indices_by_wall[wall.wall_id]) > 0


def test_detect_storeys_low_ceiling_unsplit_and_multi_storey_noise() -> None:
    # Single-storey nominal 2.10 m ceiling with +/-5 mm offset/noise, no semantics, same-sign +Z
    parts_1 = [
        _sample_plane_with_normal(
            (0, 0, 0.005), (1, 0, 0), (0, 1, 0), (0, 5), (0, 4), (0, 0, 1), 1
        ),
        _sample_plane_with_normal(
            (0, 0, 2.095), (1, 0, 0), (0, 1, 0), (0, 5), (0, 4), (0, 0, 1), 0
        ),
        _sample_plane_with_normal(
            (0, 0, 0.005), (1, 0, 0), (0, 0, 1), (0, 5), (0.0, 2.09), (0, 1, 0), 2
        ),
    ]
    cloud_1 = _assemble_batch(parts_1, noise_std_m=0.002, seed=11, include_semantics=False)
    res_1 = detect_storeys(cloud_1)
    assert len(res_1.storeys) == 1
    assert abs(res_1.storeys[0].z_floor - 0.005) <= 0.01
    assert abs(res_1.storeys[0].z_ceiling - 2.095) <= 0.01

    # Also verify normals=None, semantic_labels=None on nominal 2.10 m with +/-5 mm noise
    cloud_1_nonorm = PointCloudBatch(
        xyz=cloud_1.xyz,
        rgb=cloud_1.rgb,
        normals=None,
        semantic_labels=None,
        semantic_probs=None,
    )
    res_1_nn = detect_storeys(cloud_1_nonorm)
    assert len(res_1_nn.storeys) == 1
    assert abs(res_1_nn.storeys[0].z_floor - 0.005) <= 0.01
    assert abs(res_1_nn.storeys[0].z_ceiling - 2.095) <= 0.01

    # 2-storey 2.10 m ceiling + 0.25 m inter-slab with semantic_labels=None and normals=None
    parts_2 = [
        _sample_plane_with_normal((0, 0, 0.0), (1, 0, 0), (0, 1, 0), (0, 5), (0, 4), (0, 0, 1), 1),
        _sample_plane_with_normal(
            (0, 0, 2.10), (1, 0, 0), (0, 1, 0), (0, 5), (0, 4), (0, 0, -1), 0
        ),
        _sample_plane_with_normal(
            (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 5), (0.0, 2.10), (0, 1, 0), 2
        ),
        _sample_plane_with_normal(
            (0, 0, 2.35), (1, 0, 0), (0, 1, 0), (0, 5), (0, 4), (0, 0, 1), 1
        ),
        _sample_plane_with_normal(
            (0, 0, 4.45), (1, 0, 0), (0, 1, 0), (0, 5), (0, 4), (0, 0, -1), 0
        ),
        _sample_plane_with_normal(
            (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 5), (2.35, 4.45), (0, 1, 0), 2
        ),
    ]
    cloud_2_raw = _assemble_batch(parts_2, noise_std_m=0.002, seed=13, include_semantics=False)
    cloud_2 = PointCloudBatch(
        xyz=cloud_2_raw.xyz,
        rgb=cloud_2_raw.rgb,
        normals=None,
        semantic_labels=None,
        semantic_probs=None,
    )
    res_2 = detect_storeys(cloud_2)
    assert len(res_2.storeys) == 2
    assert abs(res_2.storeys[0].z_floor - 0.0) <= 0.01
    assert abs(res_2.storeys[0].z_ceiling - 2.10) <= 0.01
    assert abs(res_2.storeys[1].z_floor - 2.35) <= 0.01
    assert abs(res_2.storeys[1].z_ceiling - 4.45) <= 0.01


def test_corner_graph_acute_30deg_miter_and_four_wall_x_junction() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)

    # 30-degree acute triangle with 0.20 m walls
    p_apex = (6.0 * float(np.cos(np.deg2rad(30.0))), 6.0 * float(np.sin(np.deg2rad(30.0))))
    tri_cands = [
        WallCandidate(
            wall_id="t1", storey_id="L1", start_xy=(0.0, 0.0), end_xy=(6.0, 0.0),
            thickness=0.20, thickness_source="measured_dual_face", normal_xy=(0.0, 1.0),
            supporting_indices=np.array([0, 1], dtype=np.int64),
        ),
        WallCandidate(
            wall_id="t2", storey_id="L1", start_xy=(0.0, 0.0), end_xy=p_apex,
            thickness=0.20, thickness_source="measured_dual_face", normal_xy=(-0.5, 0.866),
            supporting_indices=np.array([2, 3], dtype=np.int64),
        ),
        WallCandidate(
            wall_id="t3", storey_id="L1", start_xy=(6.0, 0.0), end_xy=p_apex,
            thickness=0.20, thickness_source="measured_dual_face", normal_xy=(-0.866, -0.5),
            supporting_indices=np.array([4, 5], dtype=np.int64),
        ),
    ]
    tri_res = build_corner_graph_and_snap(tri_cands, storey)
    assert len(tri_res.walls) == 3
    assert nx.is_connected(tri_res.graph)
    assert all(d == 2 for _, d in tri_res.graph.degree())
    tri_polys = list(tri_res.wall_polygons.values())
    for poly in tri_polys:
        assert isinstance(poly, Polygon)
        assert poly.is_valid and not poly.is_empty and poly.area > 0.0
    for i in range(len(tri_polys)):
        for j in range(i + 1, len(tri_polys)):
            assert tri_polys[i].intersection(tri_polys[j]).area < 1e-6

    # 4 independent terminating walls meeting at a center X-junction (5.0, 5.0)
    center = np.array([5.0, 5.0], dtype=np.float64)
    angles_deg = [0.0, 70.0, 160.0, 260.0]
    x_cands = []
    for idx, ang in enumerate(angles_deg):
        rad = np.deg2rad(ang)
        dir_v = np.array([np.cos(rad), np.sin(rad)], dtype=np.float64)
        # Leave small 0.05 m snap gap near center on two arms to exercise snapping too
        gap = 0.05 if idx % 2 == 1 else 0.0
        p_in = center + gap * dir_v
        p_out = center + 3.0 * dir_v
        x_cands.append(
            WallCandidate(
                wall_id=f"x{idx}",
                storey_id="L1",
                start_xy=(float(p_in[0]), float(p_in[1])),
                end_xy=(float(p_out[0]), float(p_out[1])),
                thickness=0.20,
                thickness_source="measured_dual_face",
                normal_xy=(-float(dir_v[1]), float(dir_v[0])),
                supporting_indices=np.array([idx * 2, idx * 2 + 1], dtype=np.int64),
            )
        )
    x_res = build_corner_graph_and_snap(x_cands, storey)
    assert len(x_res.walls) == 4
    assert x_res.graph.degree((5.0, 5.0)) == 4
    assert x_res.graph.nodes[(5.0, 5.0)]["junction_type"] == "X"
    for poly in x_res.wall_polygons.values():
        assert isinstance(poly, Polygon)
        assert poly.is_valid and not poly.is_empty and poly.area > 0.0


def test_extract_walls_normals_none_dual_face_and_alcove_guard() -> None:
    # Two-room geometry with floor/ceiling strictly inside rooms (not under solid wall cores)
    # plus a 0.25 m empty alcove containing floor/ceiling points.
    # Wall A: South wall y in [-0.20, 0.0] (0.20 m)
    # Wall B: Partition wall x in [3.925, 4.075] (0.15 m)
    # Alcove: x in [6.0, 6.25], y in [0.0, 2.0] (0.25 m empty gap with floor/ceiling inside)
    parts = [
        # Floor & ceiling in Room 1 [0.0, 3.925] x [0.0, 4.0]
        _sample_plane_with_normal(
            (0.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0), (0.0, 3.90), (0.0, 4.0), (0, 0, 1), 1
        ),
        _sample_plane_with_normal(
            (0.0, 0.0, 3.0), (1, 0, 0), (0, 1, 0), (0.0, 3.90), (0.0, 4.0), (0, 0, -1), 0
        ),
        # Floor & ceiling in Room 2 [4.10, 8.0] x [0.0, 4.0] (covers alcove [6.0, 6.25])
        _sample_plane_with_normal(
            (0.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0), (4.10, 8.0), (0.0, 4.0), (0, 0, 1), 1
        ),
        _sample_plane_with_normal(
            (0.0, 0.0, 3.0), (1, 0, 0), (0, 1, 0), (4.10, 8.0), (0.0, 4.0), (0, 0, -1), 0
        ),
        # 0.20 m South wall (y = 0.0 and y = -0.20)
        _sample_plane_with_normal(
            (0.0, 0.0, 0.0), (1, 0, 0), (0, 0, 1), (0.0, 5.5), (0.0, 3.0), (0, 1, 0), 2
        ),
        _sample_plane_with_normal(
            (0.0, -0.20, 0.0), (1, 0, 0), (0, 0, 1), (0.0, 5.5), (0.0, 3.0), (0, -1, 0), 2
        ),
        # 0.15 m Partition wall (x = 3.925 and x = 4.075)
        _sample_plane_with_normal(
            (3.925, 0.0, 0.0), (0, 1, 0), (0, 0, 1), (0.0, 4.0), (0.0, 3.0), (-1, 0, 0), 2
        ),
        _sample_plane_with_normal(
            (4.075, 0.0, 0.0), (0, 1, 0), (0, 0, 1), (0.0, 4.0), (0.0, 3.0), (1, 0, 0), 2
        ),
        # 0.25 m Empty alcove (x = 6.0 and x = 6.25, y in [0.0, 2.0])
        _sample_plane_with_normal(
            (6.0, 0.0, 0.0), (0, 1, 0), (0, 0, 1), (0.0, 2.0), (0.0, 3.0), (1, 0, 0), 2
        ),
        _sample_plane_with_normal(
            (6.25, 0.0, 0.0), (0, 1, 0), (0, 0, 1), (0.0, 2.0), (0.0, 3.0), (-1, 0, 0), 2
        ),
    ]
    cloud_raw = _assemble_batch(parts, noise_std_m=0.001, seed=21)
    cloud = PointCloudBatch(
        xyz=cloud_raw.xyz,
        rgb=cloud_raw.rgb,
        normals=None,
        semantic_labels=cloud_raw.semantic_labels,
        semantic_probs=cloud_raw.semantic_probs,
    )
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    cands = extract_walls_for_storey(cloud, storey)

    dual = [c for c in cands if c.thickness_source == "measured_dual_face"]
    inferred = [c for c in cands if c.thickness_source == "inferred_default"]

    # Both the 0.15 m and 0.20 m solid walls must be recovered as measured_dual_face
    assert len(dual) == 2
    dual_t = sorted(c.thickness for c in dual)
    assert abs(dual_t[0] - 0.15) <= 0.01
    assert abs(dual_t[1] - 0.20) <= 0.01

    # The 0.25 m empty alcove must NOT be falsely paired as a 0.25 m wall
    assert all(abs(c.thickness - 0.25) > 0.02 for c in dual)
    assert len(inferred) == 2
