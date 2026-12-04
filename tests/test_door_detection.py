"""Unit tests for Milestone 4: wall unrolling and 3-signal door detection."""

from __future__ import annotations

import math

import numpy as np

from scan2bim.config import OpeningsConfig
from scan2bim.openings import (
    UnrolledWallGrid,
    detect_doors,
    detect_doors_on_wall,
    unroll_wall,
)
from scan2bim.schemas import PointCloudBatch, StoreyModel, WallElement

NUM_CLASSES = 13


def _make_probs(labels: np.ndarray, target_prob: float = 0.90) -> np.ndarray:
    """Create (N, 13) semantic probability matrix matching integer class labels."""
    n_pts = len(labels)
    probs = np.full((n_pts, NUM_CLASSES), (1.0 - target_prob) / (NUM_CLASSES - 1), dtype=np.float32)
    probs[np.arange(n_pts), labels] = target_prob
    return probs


def _sample_rect_uvz(
    u_lo: float,
    u_hi: float,
    z_lo: float,
    z_hi: float,
    v_val: float,
    step: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a regular 3D patch on a plane parallel to the wall (constant v)."""
    us = np.arange(u_lo, u_hi + 1e-9, step, dtype=np.float64)
    zs = np.arange(z_lo, z_hi + 1e-9, step, dtype=np.float64)
    uu, zz = np.meshgrid(us, zs)
    u_flat = uu.ravel()
    z_flat = zz.ravel()
    v_flat = np.full_like(u_flat, v_val, dtype=np.float64)
    return u_flat, v_flat, z_flat


def _uvz_to_xyz(
    u: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    start_xy: tuple[float, float],
    u_dir: tuple[float, float],
    z_floor: float = 0.0,
) -> np.ndarray:
    """Transform wall-local (u, v, z) into shifted world (x, y, z) coordinates."""
    v_dir = (-u_dir[1], u_dir[0])
    x = start_xy[0] + u * u_dir[0] + v * v_dir[0]
    y = start_xy[1] + u * u_dir[1] + v * v_dir[1]
    zw = z_floor + z
    return np.column_stack((x, y, zw)).astype(np.float64)


def _normal_uv_to_xyz(
    nu: float,
    nv: float,
    nz: float,
    n_pts: int,
    u_dir: tuple[float, float],
) -> np.ndarray:
    """Transform a wall-local normal vector into shifted world normals."""
    v_dir = (-u_dir[1], u_dir[0])
    nx = nu * u_dir[0] + nv * v_dir[0]
    ny = nu * u_dir[1] + nv * v_dir[1]
    return np.tile(np.array([[nx, ny, nz]], dtype=np.float64), (n_pts, 1))


def _build_wall_points(
    wall: WallElement,
    storey: StoreyModel,
    *,
    open_doors: list[tuple[float, float, float, float]] | None = None,
    closed_doors: list[tuple[float, float, float, float, float, float]] | None = None,
    shadow_voids: list[tuple[float, float, float, float]] | None = None,
    outward_patches: list[tuple[float, float, float, float, float, float]] | None = None,
    dual_face: bool = True,
    step: float = 0.005,
    closed_door_side: float = 1.0,
    step_opposite: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic wall points with voids, recessed doors, and outward patches.

    closed_doors items: (u1, u2, z_bot, z_top, inward_recess_m, p_door)
    outward_patches items: (u1, u2, z_bot, z_top, outward_offset_m, p_door)
    """
    open_doors = open_doors or []
    closed_doors = closed_doors or []
    shadow_voids = shadow_voids or []
    outward_patches = outward_patches or []

    sx, sy = wall.start_xyz[0], wall.start_xyz[1]
    ex, ey = wall.end_xyz[0], wall.end_xyz[1]
    length = math.hypot(ex - sx, ey - sy)
    u_dir = ((ex - sx) / length, (ey - sy) / length)
    half_t = 0.5 * wall.thickness
    z_span = storey.z_ceiling - storey.z_floor

    xyz_parts: list[np.ndarray] = []
    rgb_parts: list[np.ndarray] = []
    norm_parts: list[np.ndarray] = []
    lbl_parts: list[np.ndarray] = []
    prob_parts: list[np.ndarray] = []

    door_sign = 1.0 if closed_door_side >= 0.0 else -1.0
    sides = (1.0, -1.0) if dual_face else (door_sign,)
    for sign in sides:
        face_step = (
            step_opposite
            if (step_opposite is not None and sign != door_sign)
            else step
        )
        u_f, v_f, z_f = _sample_rect_uvz(0.0, length, 0.0, z_span, sign * half_t, step=face_step)

        keep = np.ones(len(u_f), dtype=bool)
        for u1, u2, zb, zt in open_doors + shadow_voids:
            keep &= ~((u_f >= u1) & (u_f <= u2) & (z_f >= zb) & (z_f <= zt))

        # On door_sign side, remove flush wall inside closed_doors so they sit cleanly
        if sign == door_sign:
            for u1, u2, zb, zt, _, _ in closed_doors:
                keep &= ~((u_f >= u1) & (u_f <= u2) & (z_f >= zb) & (z_f <= zt))

        u_k, v_k, z_k = u_f[keep], v_f[keep], z_f[keep]
        xyz_parts.append(_uvz_to_xyz(u_k, v_k, z_k, (sx, sy), u_dir, storey.z_floor))
        rgb_parts.append(np.full((len(u_k), 3), 0.75, dtype=np.float32))
        norm_parts.append(_normal_uv_to_xyz(0.0, sign, 0.0, len(u_k), u_dir))
        lbl = np.full(len(u_k), 2, dtype=np.int32)
        lbl_parts.append(lbl)
        prob_parts.append(_make_probs(lbl, target_prob=0.90))

    # Add closed door panels on door_sign face (recessed INWARD by `recess` toward centerline)
    for u1, u2, zb, zt, recess, p_door in closed_doors:
        u_d, v_d, z_d = _sample_rect_uvz(
            u1 + 0.005, u2 - 0.005, zb + 0.005, zt - 0.005, door_sign * (half_t - recess), step=step
        )
        xyz_parts.append(_uvz_to_xyz(u_d, v_d, z_d, (sx, sy), u_dir, storey.z_floor))
        rgb_parts.append(np.tile(np.array([[0.35, 0.25, 0.15]], dtype=np.float32), (len(u_d), 1)))
        norm_parts.append(_normal_uv_to_xyz(0.0, door_sign, 0.0, len(u_d), u_dir))
        lbl_id = 6 if p_door >= 0.5 else 2
        lbl_parts.append(np.full(len(u_d), lbl_id, dtype=np.int32))
        base_lbl = np.full(len(u_d), 2, dtype=np.int32)
        probs = _make_probs(base_lbl, target_prob=max(0.05, 1.0 - p_door))
        probs[:, 6] = p_door
        if p_door < 0.5:
            probs[:, 2] = 1.0 - p_door
        else:
            probs[:, 2] = max(0.0, 0.9 - p_door)
        prob_parts.append(probs)

    # Add outward patches (in front of +v wall face)
    for u1, u2, zb, zt, offset_out, p_door in outward_patches:
        u_p, v_p, z_p = _sample_rect_uvz(u1, u2, zb, zt, half_t + offset_out, step=step)
        xyz_parts.append(_uvz_to_xyz(u_p, v_p, z_p, (sx, sy), u_dir, storey.z_floor))
        rgb_parts.append(np.tile(np.array([[0.20, 0.45, 0.70]], dtype=np.float32), (len(u_p), 1)))
        norm_parts.append(_normal_uv_to_xyz(0.0, 1.0, 0.0, len(u_p), u_dir))
        lbl_id = 6 if p_door >= 0.5 else 12
        lbl_parts.append(np.full(len(u_p), lbl_id, dtype=np.int32))
        base_lbl_p = np.full(len(u_p), 12, dtype=np.int32)
        probs = _make_probs(base_lbl_p, target_prob=max(0.05, 1.0 - p_door))
        probs[:, 6] = p_door
        prob_parts.append(probs)

    return (
        np.vstack(xyz_parts),
        np.vstack(rgb_parts),
        np.vstack(norm_parts),
        np.concatenate(lbl_parts),
        np.vstack(prob_parts),
    )


def _make_floor_strip(
    wall: WallElement,
    storey: StoreyModel,
    u1: float,
    u2: float,
    v_lo: float,
    v_hi: float,
    step: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate floor points (label=1, nz=1.0) at z = storey.z_floor."""
    sx, sy = wall.start_xyz[0], wall.start_xyz[1]
    ex, ey = wall.end_xyz[0], wall.end_xyz[1]
    length = math.hypot(ex - sx, ey - sy)
    u_dir = ((ex - sx) / length, (ey - sy) / length)

    us = np.arange(u1, u2 + 1e-9, step, dtype=np.float64)
    vs = np.arange(v_lo, v_hi + 1e-9, step, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    u_f = uu.ravel()
    v_f = vv.ravel()
    z_f = np.zeros_like(u_f, dtype=np.float64)

    xyz = _uvz_to_xyz(u_f, v_f, z_f, (sx, sy), u_dir, storey.z_floor)
    rgb = np.full((len(u_f), 3), 0.5, dtype=np.float32)
    norms = _normal_uv_to_xyz(0.0, 0.0, 1.0, len(u_f), u_dir)
    lbl = np.full(len(u_f), 1, dtype=np.int32)
    probs = _make_probs(lbl, target_prob=0.95)
    return xyz, rgb, norms, lbl, probs


def _make_door_leaf(
    wall: WallElement,
    storey: StoreyModel,
    u_hinge: float,
    leaf_width: float,
    leaf_height: float,
    angle_deg: float,
    side: float = 1.0,
    step: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate an angled planar door-leaf point cluster hinged at (u_hinge, side * t/2)."""
    sx, sy = wall.start_xyz[0], wall.start_xyz[1]
    ex, ey = wall.end_xyz[0], wall.end_xyz[1]
    length = math.hypot(ex - sx, ey - sy)
    u_dir = ((ex - sx) / length, (ey - sy) / length)
    half_t = 0.5 * wall.thickness

    theta = math.radians(angle_deg)
    ss = np.arange(0.02, leaf_width + 1e-9, step, dtype=np.float64)
    zs = np.arange(0.03, leaf_height + 1e-9, step, dtype=np.float64)
    s_grid, z_grid = np.meshgrid(ss, zs)
    s_f = s_grid.ravel()
    z_f = z_grid.ravel()

    u_f = u_hinge + s_f * math.cos(theta)
    v_f = side * (half_t + s_f * math.sin(theta))
    xyz = _uvz_to_xyz(u_f, v_f, z_f, (sx, sy), u_dir, storey.z_floor)
    rgb = np.tile(np.array([[0.45, 0.30, 0.18]], dtype=np.float32), (len(u_f), 1))
    norms = _normal_uv_to_xyz(-math.sin(theta), side * math.cos(theta), 0.0, len(u_f), u_dir)
    lbl = np.full(len(u_f), 6, dtype=np.int32)
    probs = _make_probs(lbl, target_prob=0.85)
    return xyz, rgb, norms, lbl, probs


def _make_desk(
    wall: WallElement,
    storey: StoreyModel,
    u1: float,
    u2: float,
    depth: float = 0.65,
    height: float = 0.75,
    step: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic desk flush against the +v wall face (label=7 table)."""
    sx, sy = wall.start_xyz[0], wall.start_xyz[1]
    ex, ey = wall.end_xyz[0], wall.end_xyz[1]
    length = math.hypot(ex - sx, ey - sy)
    u_dir = ((ex - sx) / length, (ey - sy) / length)
    half_t = 0.5 * wall.thickness

    # Tabletop (horizontal at z = height)
    us = np.arange(u1, u2 + 1e-9, step, dtype=np.float64)
    vs = np.arange(half_t + 0.02, half_t + depth + 1e-9, step, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    u_top = uu.ravel()
    v_top = vv.ravel()
    z_top = np.full_like(u_top, height)
    n_top = _normal_uv_to_xyz(0.0, 0.0, 1.0, len(u_top), u_dir)

    # Front modesty panel (parallel to wall at v = half_t + depth)
    u_fr, v_fr, z_fr = _sample_rect_uvz(u1, u2, 0.15, height, half_t + depth, step=step)
    n_fr = _normal_uv_to_xyz(0.0, 1.0, 0.0, len(u_fr), u_dir)

    u_all = np.concatenate((u_top, u_fr))
    v_all = np.concatenate((v_top, v_fr))
    z_all = np.concatenate((z_top, z_fr))
    xyz = _uvz_to_xyz(u_all, v_all, z_all, (sx, sy), u_dir, storey.z_floor)
    norms = np.vstack((n_top, n_fr))
    rgb = np.tile(np.array([[0.55, 0.40, 0.25]], dtype=np.float32), (len(u_all), 1))
    lbl = np.full(len(u_all), 7, dtype=np.int32)
    probs = _make_probs(lbl, target_prob=0.90)
    return xyz, rgb, norms, lbl, probs


def _make_bookcase(
    wall: WallElement,
    storey: StoreyModel,
    u1: float,
    u2: float,
    depth: float = 0.35,
    height: float = 2.00,
    step: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a tall bookcase flush against +v wall face (label=10 bookcase)."""
    sx, sy = wall.start_xyz[0], wall.start_xyz[1]
    ex, ey = wall.end_xyz[0], wall.end_xyz[1]
    length = math.hypot(ex - sx, ey - sy)
    u_dir = ((ex - sx) / length, (ey - sy) / length)
    half_t = 0.5 * wall.thickness

    # Front panel (parallel to wall at v = half_t + depth)
    u_fr, v_fr, z_fr = _sample_rect_uvz(u1, u2, 0.05, height, half_t + depth, step=step)
    n_fr = _normal_uv_to_xyz(0.0, 1.0, 0.0, len(u_fr), u_dir)

    # Left & right shallow side panels (depth = 0.35 m perpendicular to wall)
    vs = np.arange(half_t + 0.02, half_t + depth + 1e-9, step, dtype=np.float64)
    zs = np.arange(0.05, height + 1e-9, step, dtype=np.float64)
    vv, zz = np.meshgrid(vs, zs)
    v_s = vv.ravel()
    z_s = zz.ravel()
    u_l = np.full_like(v_s, u1)
    u_r = np.full_like(v_s, u2)
    n_l = _normal_uv_to_xyz(-1.0, 0.0, 0.0, len(v_s), u_dir)
    n_r = _normal_uv_to_xyz(1.0, 0.0, 0.0, len(v_s), u_dir)

    u_all = np.concatenate((u_fr, u_l, u_r))
    v_all = np.concatenate((v_fr, v_s, v_s))
    z_all = np.concatenate((z_fr, z_s, z_s))
    xyz = _uvz_to_xyz(u_all, v_all, z_all, (sx, sy), u_dir, storey.z_floor)
    norms = np.vstack((n_fr, n_l, n_r))
    rgb = np.tile(np.array([[0.30, 0.22, 0.14]], dtype=np.float32), (len(u_all), 1))
    lbl = np.full(len(u_all), 10, dtype=np.int32)
    probs = _make_probs(lbl, target_prob=0.90)
    return xyz, rgb, norms, lbl, probs


def _merge_parts(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> PointCloudBatch:
    """Combine (xyz, rgb, normals, labels, probs) parts into a PointCloudBatch."""
    return PointCloudBatch(
        xyz=np.vstack([p[0] for p in parts]),
        rgb=np.vstack([p[1] for p in parts]),
        normals=np.vstack([p[2] for p in parts]),
        semantic_labels=np.concatenate([p[3] for p in parts]),
        semantic_probs=np.vstack([p[4] for p in parts]),
    )


def test_unroll_wall_grid_shape_and_channels() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    wall = WallElement(
        wall_id="W-001",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(8.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    cloud = _merge_parts(
        [
            _build_wall_points(
                wall,
                storey,
                open_doors=[(1.50, 2.40, 0.0, 2.10)],
                closed_doors=[(5.00, 5.90, 0.0, 2.10, 0.04, 0.85)],
            )
        ]
    )

    unrolled = unroll_wall(cloud, wall, storey)
    assert isinstance(unrolled, UnrolledWallGrid)
    assert unrolled.grid.dtype == np.float32
    assert unrolled.grid.shape == (300, 800, 3)
    assert unrolled.res_m == 0.01

    # Open door void has C0 == 0.0 at mid-height
    assert float(np.mean(unrolled.grid[40:180, 155:235, 0])) == 0.0
    # Flush wall has C0 >= 0.5 and C1 ~ 0.0
    assert float(np.mean(unrolled.grid[40:180, 20:120, 0])) >= 0.5
    assert abs(float(np.median(unrolled.grid[40:180, 20:120, 1]))) <= 0.005
    # Closed door has C1 ~ -0.04 m (inward recess) and C2 >= 0.80
    assert abs(float(np.median(unrolled.grid[40:180, 510:580, 1])) - (-0.04)) <= 0.005
    assert float(np.mean(unrolled.grid[40:180, 510:580, 2])) >= 0.80


def test_detect_open_and_closed_doors_with_desk_occlusion() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    w1 = WallElement(
        wall_id="W-001",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(8.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    w2 = WallElement(
        wall_id="W-002",
        storey_id="L1",
        start_xyz=(0.0, 5.0, 0.0),
        end_xyz=(6.0, 5.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )

    parts = [
        _build_wall_points(
            w1,
            storey,
            open_doors=[(1.20, 2.12, 0.0, 2.10)],
            closed_doors=[(5.00, 5.90, 0.0, 2.12, 0.04, 0.80)],
        ),
        _make_floor_strip(w1, storey, 1.15, 2.17, -0.35, 0.35),
        _make_door_leaf(w1, storey, 1.20, 0.90, 2.06, angle_deg=60.0, side=1.0),
        # W-002 has an occluding desk casting a full 2.05 m shadow void behind it
        _build_wall_points(w2, storey, shadow_voids=[(2.00, 3.20, 0.0, 2.05)]),
        _make_desk(w2, storey, 2.00, 3.20, depth=0.65, height=0.75),
        _make_floor_strip(w2, storey, 1.80, 3.40, 0.15, 0.90),
    ]
    cloud = _merge_parts(parts)

    doors = detect_doors(cloud, [w1, w2], [storey])
    assert len(doors) == 2
    assert all(d.host_wall_id == "W-001" for d in doors)
    assert all(d.family_hint == "Single-Flush" for d in doors)

    open_doors = [d for d in doors if d.door_state == "open"]
    closed_doors = [d for d in doors if d.door_state == "closed"]
    assert len(open_doors) == 1
    assert len(closed_doors) == 1

    od = open_doors[0]
    assert abs(od.width - 0.92) <= 0.02
    assert abs(od.height - 2.10) <= 0.02
    assert od.sill_height <= 0.02
    assert abs(od.insertion_xyz[0] - 1.66) <= 0.02
    assert abs(od.insertion_xyz[1] - 0.0) <= 0.02
    assert abs(od.insertion_xyz[2] - 0.0) <= 0.02

    cd = closed_doors[0]
    assert abs(cd.width - 0.90) <= 0.02
    assert abs(cd.height - 2.12) <= 0.02
    assert cd.sill_height <= 0.02
    assert abs(cd.insertion_xyz[0] - 5.45) <= 0.02
    assert abs(cd.insertion_xyz[1] - 0.0) <= 0.02
    assert abs(cd.insertion_xyz[2] - 0.0) <= 0.02


def test_open_door_floor_continuity_only() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    wall = WallElement(
        wall_id="W-001",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(5.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    cloud = _merge_parts(
        [
            _build_wall_points(wall, storey, open_doors=[(1.80, 2.70, 0.0, 2.10)]),
            _make_floor_strip(wall, storey, 1.75, 2.75, -0.25, 0.25),
        ]
    )

    unrolled = unroll_wall(cloud, wall, storey)
    doors = detect_doors_on_wall(cloud, unrolled, wall, storey)
    assert len(doors) == 1
    assert doors[0].door_state == "open"
    assert abs(doors[0].width - 0.90) <= 0.02
    assert abs(doors[0].height - 2.10) <= 0.02


def test_open_door_angled_leaf_only() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    wall = WallElement(
        wall_id="W-001",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(5.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    cloud = _merge_parts(
        [
            _build_wall_points(wall, storey, open_doors=[(1.50, 2.40, 0.0, 2.10)]),
            _make_door_leaf(wall, storey, 1.50, 0.88, 2.05, angle_deg=45.0, side=1.0),
        ]
    )

    unrolled = unroll_wall(cloud, wall, storey)
    doors = detect_doors_on_wall(cloud, unrolled, wall, storey)
    assert len(doors) == 1
    assert doors[0].door_state == "open"
    assert abs(doors[0].width - 0.90) <= 0.02
    assert abs(doors[0].height - 2.10) <= 0.02


def test_desk_and_tall_bookcase_shadow_voids_zero_fps() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    wall = WallElement(
        wall_id="W-001",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(7.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    cloud = _merge_parts(
        [
            _build_wall_points(
                wall,
                storey,
                shadow_voids=[(1.00, 2.20, 0.0, 2.05), (4.20, 5.20, 0.0, 2.05)],
            ),
            _make_desk(wall, storey, 1.00, 2.20, depth=0.65, height=0.75),
            _make_bookcase(wall, storey, 4.20, 5.20, depth=0.35, height=2.00),
            # Floor points strictly on the +v room side (do NOT cross threshold)
            _make_floor_strip(wall, storey, 0.80, 5.40, 0.12, 0.90),
        ]
    )

    unrolled = unroll_wall(cloud, wall, storey)
    doors = detect_doors_on_wall(cloud, unrolled, wall, storey)
    assert doors == []


def test_closed_door_rejects_flat_wall_outward_protrusion_and_low_prob() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    wall = WallElement(
        wall_id="W-001",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(8.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )

    # (a) Flat wall (0.0 m recess) with high door probability
    cloud_flat = _merge_parts(
        [
            _build_wall_points(
                wall,
                storey,
                closed_doors=[(1.50, 2.40, 0.0, 2.10, 0.00, 0.90)],
            )
        ]
    )
    assert (
        detect_doors_on_wall(cloud_flat, unroll_wall(cloud_flat, wall, storey), wall, storey) == []
    )

    # (b) Outward protrusion (+0.04 m in front of wall face) with high door probability
    cloud_outward = _merge_parts(
        [
            _build_wall_points(
                wall,
                storey,
                outward_patches=[(1.50, 2.40, 0.0, 2.10, 0.04, 0.90)],
            )
        ]
    )
    assert (
        detect_doors_on_wall(cloud_outward, unroll_wall(cloud_outward, wall, storey), wall, storey)
        == []
    )

    # (c) 0.04 m inward recessed niche with low door probability (0.10 < 0.35)
    cloud_low_prob = _merge_parts(
        [
            _build_wall_points(
                wall,
                storey,
                closed_doors=[(4.50, 5.40, 0.0, 2.10, 0.04, 0.10)],
            )
        ]
    )
    assert (
        detect_doors_on_wall(
            cloud_low_prob, unroll_wall(cloud_low_prob, wall, storey), wall, storey
        )
        == []
    )


def test_double_door_family_hint() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    wall = WallElement(
        wall_id="W-001",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(5.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    cloud = _merge_parts(
        [
            _build_wall_points(wall, storey, open_doors=[(1.50, 3.10, 0.0, 2.15)]),
            _make_floor_strip(wall, storey, 1.45, 3.15, -0.25, 0.25),
        ]
    )

    doors = detect_doors(cloud, [wall], [storey])
    assert len(doors) == 1
    assert doors[0].family_hint == "Double-Flush"
    assert abs(doors[0].width - 1.60) <= 0.02
    assert abs(doors[0].height - 2.15) <= 0.02


def test_nms_deduplication_same_opening() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    wall = WallElement(
        wall_id="W-001",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(5.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    # Open doorway with sparse recessed noise points + high door prob inside same opening
    rng = np.random.default_rng(42)
    n_noise = 120
    u_n = rng.uniform(1.85, 2.65, size=n_noise)
    z_n = rng.uniform(0.30, 2.00, size=n_noise)
    v_n = np.full(n_noise, 0.06, dtype=np.float64)
    xyz_n = _uvz_to_xyz(u_n, v_n, z_n, (0.0, 0.0), (1.0, 0.0), 0.0)
    rgb_n = np.full((n_noise, 3), 0.4, dtype=np.float32)
    norms_n = _normal_uv_to_xyz(0.0, 1.0, 0.0, n_noise, (1.0, 0.0))
    lbl_n = np.full(n_noise, 6, dtype=np.int32)
    probs_n = _make_probs(lbl_n, target_prob=0.90)

    cloud = _merge_parts(
        [
            _build_wall_points(wall, storey, open_doors=[(1.80, 2.70, 0.0, 2.10)]),
            _make_floor_strip(wall, storey, 1.75, 2.75, -0.25, 0.25),
            (xyz_n, rgb_n, norms_n, lbl_n, probs_n),
        ]
    )

    unrolled = unroll_wall(cloud, wall, storey)
    # Inject artificial closed-recess & high-prob signal on the exact same pixels to exercise NMS
    unrolled.grid[30:200, 185:265, 1] = -0.04
    unrolled.grid[30:200, 185:265, 2] = 0.85

    doors = detect_doors_on_wall(cloud, unrolled, wall, storey)
    assert len(doors) == 1


def test_thick_wall_dual_face_recess_preservation() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    wall = WallElement(
        wall_id="W-THICK",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(5.0, 0.0, 0.0),
        height=3.0,
        thickness=0.40,
        thickness_source="measured_dual_face",
    )
    cloud = _merge_parts(
        [
            _build_wall_points(
                wall,
                storey,
                closed_doors=[(2.00, 2.90, 0.0, 2.10, 0.04, 0.80)],
                dual_face=True,
            )
        ]
    )

    unrolled = unroll_wall(cloud, wall, storey)
    # Despite opposing -0.20 m wall face, one-sided -0.04 m recess is preserved in C1
    assert abs(float(np.median(unrolled.grid[40:180, 210:280, 1])) - (-0.04)) <= 0.005

    doors = detect_doors(cloud, [wall], [storey])
    assert len(doors) == 1
    assert doors[0].door_state == "closed"
    assert abs(doors[0].width - 0.90) <= 0.02
    assert abs(doors[0].height - 2.10) <= 0.02


def test_edge_cases_short_wall_and_empty_cloud() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    short_wall = WallElement(
        wall_id="W-SHORT",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(0.45, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    normal_wall = WallElement(
        wall_id="W-NORM",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(4.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    empty_cloud = PointCloudBatch(
        xyz=np.empty((0, 3), dtype=np.float64),
        rgb=np.empty((0, 3), dtype=np.float32),
    )

    # Empty cloud on valid wall
    unrolled_empty = unroll_wall(empty_cloud, normal_wall, storey)
    assert unrolled_empty.grid.shape == (300, 400, 3)
    assert float(np.sum(unrolled_empty.grid)) == 0.0
    assert detect_doors_on_wall(empty_cloud, unrolled_empty, normal_wall, storey) == []
    assert detect_doors(empty_cloud, [normal_wall], [storey]) == []

    # Short wall (< 0.70 m)
    dummy_cloud = PointCloudBatch(
        xyz=np.array([[0.2, 0.1, 1.0]], dtype=np.float64),
        rgb=np.array([[0.5, 0.5, 0.5]], dtype=np.float32),
    )
    assert detect_doors(dummy_cloud, [short_wall], [storey], OpeningsConfig()) == []

    # Empty walls / storeys
    assert detect_doors(dummy_cloud, [], [storey]) == []
    assert detect_doors(dummy_cloud, [normal_wall], []) == []


def test_tilted_wall_non_cm_storey_height_accuracy() -> None:
    import warnings

    theta = math.radians(37.0)
    ux, uy = math.cos(theta), math.sin(theta)
    sx, sy, z0 = 12.34, -7.89, 0.25
    wall_len = 7.0
    z_span = 2.843  # ceil(284.3) = 285 != round(284.3) = 284 -> exercises r0_offset == 0
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=z0, z_ceiling=z0 + z_span)
    wall = WallElement(
        wall_id="W-TILT",
        storey_id="L1",
        start_xyz=(sx, sy, z0),
        end_xyz=(sx + wall_len * ux, sy + wall_len * uy, z0),
        height=z_span,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )

    cloud = _merge_parts(
        [
            _build_wall_points(
                wall,
                storey,
                open_doors=[(1.20, 2.12, 0.0, 2.10)],
                closed_doors=[(4.50, 5.40, 0.0, 2.12, 0.04, 0.80)],
            ),
            _make_floor_strip(wall, storey, 1.15, 2.17, -0.30, 0.30),
            _make_door_leaf(wall, storey, 1.20, 0.90, 2.05, angle_deg=55.0, side=-1.0),
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        doors = detect_doors(cloud, [wall], [storey])

    assert len(doors) == 2
    open_d = [d for d in doors if d.door_state == "open"][0]
    closed_d = [d for d in doors if d.door_state == "closed"][0]

    assert abs(open_d.width - 0.92) <= 0.02
    assert abs(open_d.height - 2.10) <= 0.02
    exp_open_xy = (sx + 1.66 * ux, sy + 1.66 * uy, z0)
    assert math.dist(open_d.insertion_xyz, exp_open_xy) <= 0.02

    assert abs(closed_d.width - 0.90) <= 0.02
    assert abs(closed_d.height - 2.12) <= 0.02
    exp_closed_xy = (sx + 4.95 * ux, sy + 4.95 * uy, z0)
    assert math.dist(closed_d.insertion_xyz, exp_closed_xy) <= 0.02


def test_closed_door_dense_opposite_face_jamb_accuracy() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    wall = WallElement(
        wall_id="W-DENSE",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(5.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )

    for door_side in (1.0, -1.0):
        cloud = _merge_parts(
            [
                _build_wall_points(
                    wall,
                    storey,
                    closed_doors=[(2.00, 2.90, 0.0, 2.10, 0.04, 0.85)],
                    dual_face=True,
                    step=0.005,
                    closed_door_side=door_side,
                    step_opposite=0.0025,
                )
            ]
        )
        doors = detect_doors(cloud, [wall], [storey])
        assert len(doors) == 1
        assert doors[0].door_state == "closed"
        assert abs(doors[0].width - 0.90) <= 0.015
        assert abs(doors[0].height - 2.10) <= 0.015


def test_two_rooms_opposite_floors_desk_occlusion_zero_fps() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    wall = WallElement(
        wall_id="W-GAP",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(7.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    # Two separate rooms on opposite sides of a slightly offset centerline, leaving a v-core gap,
    # plus a desk and a deep (0.70 m) tall cabinet casting shadow voids
    cloud = _merge_parts(
        [
            _build_wall_points(
                wall,
                storey,
                shadow_voids=[(1.20, 2.30, 0.0, 2.05), (4.20, 5.20, 0.0, 2.05)],
            ),
            _make_desk(wall, storey, 1.20, 2.30, depth=0.65, height=0.75),
            _make_bookcase(wall, storey, 4.20, 5.20, depth=0.70, height=2.00),
            # Room A floor on +v reaching +0.08 m, Room B floor on -v at <= -0.11 m
            _make_floor_strip(wall, storey, 1.00, 5.40, 0.08, 0.70),
            _make_floor_strip(wall, storey, 1.00, 5.40, -0.70, -0.11),
        ]
    )
    doors = detect_doors(cloud, [wall], [storey])
    assert doors == []


def test_closed_double_door_and_solid_wall_no_doors() -> None:
    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    wall_double = WallElement(
        wall_id="W-DBL",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(6.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    cloud_dbl = _merge_parts(
        [
            _build_wall_points(
                wall_double,
                storey,
                closed_doors=[(2.00, 3.56, 0.0, 2.12, 0.05, 0.80)],
            )
        ]
    )
    doors_dbl = detect_doors(cloud_dbl, [wall_double], [storey])
    assert len(doors_dbl) == 1
    assert doors_dbl[0].door_state == "closed"
    assert doors_dbl[0].family_hint == "Double-Flush"
    assert abs(doors_dbl[0].width - 1.56) <= 0.02
    assert abs(doors_dbl[0].height - 2.12) <= 0.02

    # Solid wall with floor and no openings
    wall_solid = WallElement(
        wall_id="W-SOLID",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(5.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    cloud_solid = _merge_parts(
        [
            _build_wall_points(wall_solid, storey),
            _make_floor_strip(wall_solid, storey, 0.20, 4.80, 0.12, 0.80),
        ]
    )
    assert detect_doors(cloud_solid, [wall_solid], [storey]) == []


def test_multi_storey_and_cross_wall_dedup() -> None:
    s1 = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    s2 = StoreyModel(storey_id="L2", name="Level_2", z_floor=3.2, z_ceiling=6.2)

    # Multi-storey: doors at identical XY on L1 and L2 must both be kept
    w_l1 = WallElement(
        wall_id="W-L1",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(5.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    w_l2 = WallElement(
        wall_id="W-L2",
        storey_id="L2",
        start_xyz=(0.0, 0.0, 3.2),
        end_xyz=(5.0, 0.0, 3.2),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    cloud_ms = _merge_parts(
        [
            _build_wall_points(w_l1, s1, open_doors=[(1.50, 2.40, 0.0, 2.10)]),
            _make_floor_strip(w_l1, s1, 1.45, 2.45, -0.25, 0.25),
            _build_wall_points(w_l2, s2, open_doors=[(1.50, 2.40, 0.0, 2.10)]),
            _make_floor_strip(w_l2, s2, 1.45, 2.45, -0.25, 0.25),
        ]
    )
    doors_ms = detect_doors(cloud_ms, [w_l1, w_l2], [s1, s2])
    assert len(doors_ms) == 2
    assert {d.host_wall_id for d in doors_ms} == {"W-L1", "W-L2"}

    # Cross-wall collinear deduplication on same storey
    w_a = WallElement(
        wall_id="W-A",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(4.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    w_b = WallElement(
        wall_id="W-B",
        storey_id="L1",
        start_xyz=(1.0, 0.05, 0.0),
        end_xyz=(5.0, 0.05, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    cloud_dup = _merge_parts(
        [
            _build_wall_points(w_a, s1, open_doors=[(2.05, 2.95, 0.0, 2.10)]),
            _make_floor_strip(w_a, s1, 2.00, 3.00, -0.35, 0.35),
        ]
    )
    doors_dedup = detect_doors(cloud_dup, [w_a, w_b], [s1])
    assert len(doors_dedup) == 1
    assert doors_dedup[0].door_id == "D-001"


def test_optional_fields_rgb_modes_and_single_sided_wall() -> None:
    import warnings

    storey = StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)
    wall = WallElement(
        wall_id="W-OPT",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(7.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="inferred_default",
    )

    # Single-sided wall with 1 open door + 1 closed door, normals=None, semantic_probs=None
    parts = [
        _build_wall_points(
            wall,
            storey,
            open_doors=[(1.00, 1.90, 0.0, 2.10)],
            closed_doors=[(4.20, 5.10, 0.0, 2.10, 0.04, 0.85)],
            dual_face=False,
        ),
        _make_floor_strip(wall, storey, 0.95, 1.95, -0.25, 0.25),
    ]
    xyz = np.vstack([p[0] for p in parts])
    rgb = np.vstack([p[1] for p in parts])
    lbl = np.concatenate([p[3] for p in parts])

    # Convert RGB to [0, 255] range to verify uint8-scale handling & RGB edge boost in C2
    rgb_255 = (rgb * 255.0).astype(np.float32)
    cloud_no_probs = PointCloudBatch(
        xyz=xyz,
        rgb=rgb_255,
        normals=None,
        semantic_labels=lbl,
        semantic_probs=None,
    )
    doors = detect_doors(cloud_no_probs, [wall], [storey])
    assert len(doors) == 2
    states = {d.door_state: d for d in doors}
    assert set(states.keys()) == {"open", "closed"}
    assert abs(states["open"].width - 0.90) <= 0.02
    assert abs(states["closed"].width - 0.90) <= 0.02

    # Verify RGB edge boost in C2 with zero semantic door info vs uniform RGB vs all-NaN RGB
    cloud_rgb_only = PointCloudBatch(
        xyz=xyz,
        rgb=rgb_255,
        normals=None,
        semantic_labels=None,
        semantic_probs=None,
    )
    u_edge = unroll_wall(cloud_rgb_only, wall, storey)
    # Jamb edge around col 420 should have RGB edge boost > 0 in C2
    assert float(np.max(u_edge.grid[40:180, 415:428, 2])) > 0.05

    cloud_uniform_rgb = PointCloudBatch(
        xyz=xyz,
        rgb=np.full_like(rgb_255, 128.0),
        normals=None,
        semantic_labels=None,
        semantic_probs=None,
    )
    u_uniform = unroll_wall(cloud_uniform_rgb, wall, storey)
    assert float(np.max(u_uniform.grid[:, :, 2])) == 0.0

    cloud_nan_rgb = PointCloudBatch(
        xyz=xyz,
        rgb=np.full_like(rgb_255, np.nan),
        normals=None,
        semantic_labels=None,
        semantic_probs=None,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        u_nan = unroll_wall(cloud_nan_rgb, wall, storey)
    assert float(np.max(u_nan.grid[:, :, 2])) == 0.0
