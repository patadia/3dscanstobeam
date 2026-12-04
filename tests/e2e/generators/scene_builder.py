"""Deterministic 3D point-cloud and ground-truth structural scene builders for E2E tests."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from scan2bim.ingest.e57_loader import restore_global_shift
from scan2bim.schemas import PointCloudBatch, ScannerPose, ShiftMetadata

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

_NUM_S3DIS_CLASSES = 13

_CLASS_BASE_RGB: dict[int, tuple[float, float, float]] = {
    0: (0.90, 0.90, 0.90),  # ceiling
    1: (0.56, 0.53, 0.49),  # floor
    2: (0.82, 0.80, 0.76),  # wall
    3: (0.68, 0.66, 0.64),  # beam
    4: (0.72, 0.70, 0.68),  # column
    5: (0.35, 0.58, 0.74),  # window
    6: (0.42, 0.25, 0.14),  # door
    7: (0.55, 0.38, 0.22),  # table
    8: (0.28, 0.34, 0.48),  # chair
    9: (0.44, 0.32, 0.30),  # sofa
    10: (0.48, 0.32, 0.18),  # bookcase
    11: (0.92, 0.94, 0.96),  # board
    12: (0.45, 0.48, 0.42),  # clutter
}


@dataclass(frozen=True)
class GroundTruthStorey:
    storey_id: str
    name: str
    z_floor: float
    z_ceiling: float

    @property
    def height(self) -> float:
        return self.z_ceiling - self.z_floor


@dataclass(frozen=True)
class GroundTruthWall:
    wall_id: str
    storey_id: str
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    thickness: float
    thickness_source: Literal["measured_dual_face", "inferred_default"]
    height: float
    z_floor: float
    z_ceiling: float
    inward_normal_xy: tuple[float, float] | None = None

    @property
    def length(self) -> float:
        return math.hypot(self.end_xy[0] - self.start_xy[0], self.end_xy[1] - self.start_xy[1])

    @property
    def u_dir(self) -> tuple[float, float]:
        length = self.length
        if length == 0.0:
            return (1.0, 0.0)
        return (
            (self.end_xy[0] - self.start_xy[0]) / length,
            (self.end_xy[1] - self.start_xy[1]) / length,
        )

    @property
    def v_dir(self) -> tuple[float, float]:
        ux, uy = self.u_dir
        return (-uy, ux)


@dataclass(frozen=True)
class GroundTruthDoor:
    door_id: str
    host_wall_id: str
    door_state: Literal["open", "closed"]
    family_hint: Literal["Single-Flush", "Double-Flush"]
    u_center: float
    width: float
    height: float
    sill_height: float
    insertion_xyz: tuple[float, float, float]
    recess_m: float = 0.0
    open_angle_deg: float = 0.0


@dataclass(frozen=True)
class ClutterBox:
    clutter_id: str
    storey_id: str
    semantic_class: int
    label_name: str
    center_xyz: tuple[float, float, float]
    size_xyz: tuple[float, float, float]
    host_wall_id: str | None = None


@dataclass
class GroundTruthScene:
    storeys: list[GroundTruthStorey]
    walls: list[GroundTruthWall]
    doors: list[GroundTruthDoor]
    clutter_boxes: list[ClutterBox]
    global_shift: tuple[float, float, float]
    cloud_branch_b: PointCloudBatch
    cloud_branch_a: PointCloudBatch | None = None
    expected_masks: dict[str, np.ndarray] | None = None
    scanner_poses: list[ScannerPose] = field(default_factory=list)


@dataclass(frozen=True)
class _WallOpening:
    u_min: float
    u_max: float
    z_min: float
    z_max: float
    kind: Literal["door", "window"]
    door: GroundTruthDoor | None = None


@dataclass(frozen=True)
class _OcclusionZone:
    u_min: float
    u_max: float
    z_min: float
    z_max: float
    face_sign: float = 1.0


def _make_probs(n_pts: int, semantic_class: int, primary_prob: float = 0.85) -> np.ndarray:
    probs = np.full(
        (n_pts, _NUM_S3DIS_CLASSES),
        (1.0 - primary_prob) / (_NUM_S3DIS_CLASSES - 1),
        dtype=np.float32,
    )
    probs[:, semantic_class] = np.float32(primary_prob)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def _make_rgb(
    n_pts: int,
    base_rgb: tuple[float, float, float],
    rng: np.random.Generator,
    jitter: float = 0.015,
) -> np.ndarray:
    base = np.asarray(base_rgb, dtype=np.float32)[None, :]
    noise = rng.uniform(-jitter, jitter, size=(n_pts, 3)).astype(np.float32)
    return np.clip(base + noise, 0.0, 1.0)


def _sample_uv_points(
    u_min: float,
    u_max: float,
    w_min: float,
    w_max: float,
    spacing: float,
    rng: np.random.Generator,
    *,
    max_jitter: float = 0.0004,
) -> tuple[np.ndarray, np.ndarray]:
    if u_max <= u_min or w_max <= w_min:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    nu = max(2, int(round((u_max - u_min) / spacing)) + 1)
    nw = max(2, int(round((w_max - w_min) / spacing)) + 1)
    u_lin = np.linspace(u_min, u_max, nu, dtype=np.float64)
    w_lin = np.linspace(w_min, w_max, nw, dtype=np.float64)
    uu, ww = np.meshgrid(u_lin, w_lin, indexing="ij")
    u_flat = uu.reshape(-1)
    w_flat = ww.reshape(-1)
    jit = min(max_jitter, 0.045 * spacing)
    if jit > 0.0:
        u_flat = u_flat + rng.uniform(-jit, jit, size=len(u_flat))
        w_flat = w_flat + rng.uniform(-jit, jit, size=len(w_flat))
    return u_flat, w_flat


def _append_chunk(
    chunks: dict[str, list[np.ndarray]],
    xyz: np.ndarray,
    rgb: np.ndarray,
    normals: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    scan_index: int,
) -> None:
    if len(xyz) == 0:
        return
    chunks["xyz"].append(np.asarray(xyz, dtype=np.float64))
    chunks["rgb"].append(np.asarray(rgb, dtype=np.float32))
    norms = np.asarray(normals, dtype=np.float64)
    n_len = np.linalg.norm(norms, axis=1, keepdims=True)
    n_len = np.where(n_len > 0.0, n_len, 1.0)
    chunks["normals"].append(norms / n_len)
    chunks["labels"].append(np.asarray(labels, dtype=np.int32))
    chunks["probs"].append(np.asarray(probs, dtype=np.float32))
    chunks["scan_idx"].append(np.full(len(xyz), scan_index, dtype=np.int32))


def _wall_clip_mask(
    px0: np.ndarray,
    py0: np.ndarray,
    wall: GroundTruthWall,
    storey_walls: Sequence[GroundTruthWall],
) -> np.ndarray:
    keep = np.ones(len(px0), dtype=bool)
    for other in storey_walls:
        if other.wall_id == wall.wall_id:
            continue
        ou = other.u_dir
        ov = other.v_dir
        dx = px0 - other.start_xy[0]
        dy = py0 - other.start_xy[1]
        u_o = dx * ou[0] + dy * ou[1]
        v_o = dx * ov[0] + dy * ov[1]
        half_t = 0.5 * other.thickness
        in_u = (u_o > -half_t + 0.002) & (u_o < other.length + half_t - 0.002)
        in_v = np.abs(v_o) < (half_t + 0.002)
        keep &= ~(in_u & in_v)
    return keep


def _emit_wall_geometry(
    chunks: dict[str, list[np.ndarray]],
    wall: GroundTruthWall,
    storey_walls: Sequence[GroundTruthWall],
    openings: Sequence[_WallOpening],
    occlusions: Sequence[_OcclusionZone],
    *,
    point_spacing_m: float,
    include_moldings: bool,
    scan_index: int,
    rng: np.random.Generator,
    normal_noise_std: float = 0.0012,
) -> None:
    ux, uy = wall.u_dir
    vx, vy = wall.v_dir
    length = wall.length
    half_t = 0.5 * wall.thickness
    max_other_half_t = 0.5 * max((w.thickness for w in storey_walls), default=wall.thickness)

    if wall.thickness_source == "measured_dual_face":
        face_signs = (1.0, -1.0)
    else:
        if wall.inward_normal_xy is not None:
            dot_in = wall.inward_normal_xy[0] * vx + wall.inward_normal_xy[1] * vy
            face_signs = (1.0 if dot_in >= 0.0 else -1.0,)
        else:
            face_signs = (1.0,)

    u_min = -max_other_half_t
    u_max = length + max_other_half_t
    z_min = wall.z_floor + 0.004
    z_max = wall.z_ceiling - 0.004

    for sign in face_signs:
        u_vals, z_vals = _sample_uv_points(
            u_min, u_max, z_min, z_max, point_spacing_m, rng, max_jitter=0.0004
        )
        if len(u_vals) == 0:
            continue

        keep = np.ones(len(u_vals), dtype=bool)
        for op in openings:
            keep &= ~((u_vals > op.u_min) & (u_vals < op.u_max) & (z_vals > op.z_min) & (
                z_vals < op.z_max
            ))
        for occ in occlusions:
            if occ.face_sign * sign > 0.0:
                keep &= ~(
                    (u_vals > occ.u_min)
                    & (u_vals < occ.u_max)
                    & (z_vals >= occ.z_min)
                    & (z_vals <= occ.z_max)
                )

        u_vals = u_vals[keep]
        z_vals = z_vals[keep]
        if len(u_vals) == 0:
            continue

        v_base = sign * half_t
        px0 = wall.start_xy[0] + u_vals * ux + v_base * vx
        py0 = wall.start_xy[1] + u_vals * uy + v_base * vy

        clip_mask = _wall_clip_mask(px0, py0, wall, storey_walls)
        px0 = px0[clip_mask]
        py0 = py0[clip_mask]
        z_vals = z_vals[clip_mask]
        if len(px0) == 0:
            continue

        v_noise = np.clip(
            rng.normal(0.0, normal_noise_std, size=len(px0)), -0.004, 0.004
        )
        px = px0 + v_noise * vx
        py = py0 + v_noise * vy
        xyz = np.column_stack([px, py, z_vals])
        normals = np.tile(np.array([[sign * vx, sign * vy, 0.0]], dtype=np.float64), (len(xyz), 1))
        rgb = _make_rgb(len(xyz), _CLASS_BASE_RGB[2], rng, jitter=0.015)
        labels = np.full(len(xyz), 2, dtype=np.int32)
        probs = _make_probs(len(xyz), 2, primary_prob=0.85)
        _append_chunk(chunks, xyz, rgb, normals, labels, probs, scan_index)

    if include_moldings:
        inward_sign = face_signs[0]
        molding_bands = (
            (wall.z_floor + 0.005, wall.z_floor + 0.070),
            (wall.z_ceiling - 0.070, wall.z_ceiling - 0.005),
        )
        for zb0, zb1 in molding_bands:
            u_m, z_m = _sample_uv_points(
                0.0, length, zb0, zb1, max(point_spacing_m, 0.012), rng, max_jitter=0.0003
            )
            if len(u_m) == 0:
                continue
            keep_m = np.ones(len(u_m), dtype=bool)
            for op in openings:
                keep_m &= ~((u_m > op.u_min) & (u_m < op.u_max) & (z_m >= op.z_min) & (
                    z_m <= op.z_max
                ))
            u_m = u_m[keep_m]
            z_m = z_m[keep_m]
            if len(u_m) == 0:
                continue
            v_m = inward_sign * (half_t + 0.020)
            px_m = wall.start_xy[0] + u_m * ux + v_m * vx
            py_m = wall.start_xy[1] + u_m * uy + v_m * vy
            clip_m = _wall_clip_mask(px_m, py_m, wall, storey_walls)
            if not np.any(clip_m):
                continue
            xyz_m = np.column_stack([px_m[clip_m], py_m[clip_m], z_m[clip_m]])
            normals_m = np.tile(
                np.array([[inward_sign * vx, inward_sign * vy, 0.0]], dtype=np.float64),
                (len(xyz_m), 1),
            )
            rgb_m = _make_rgb(len(xyz_m), (0.88, 0.87, 0.85), rng, jitter=0.01)
            labels_m = np.full(len(xyz_m), 2, dtype=np.int32)
            probs_m = _make_probs(len(xyz_m), 2, primary_prob=0.82)
            _append_chunk(chunks, xyz_m, rgb_m, normals_m, labels_m, probs_m, scan_index)

    for op in openings:
        if op.kind == "door" and op.door is not None:
            _emit_door_geometry(
                chunks,
                wall,
                op.door,
                point_spacing_m=point_spacing_m,
                scan_index=scan_index,
                rng=rng,
            )
        elif op.kind == "window":
            _emit_window_geometry(
                chunks,
                wall,
                op,
                point_spacing_m=point_spacing_m,
                scan_index=scan_index,
                rng=rng,
            )


def _emit_door_geometry(
    chunks: dict[str, list[np.ndarray]],
    wall: GroundTruthWall,
    door: GroundTruthDoor,
    *,
    point_spacing_m: float,
    scan_index: int,
    rng: np.random.Generator,
) -> None:
    ux, uy = wall.u_dir
    vx, vy = wall.v_dir
    half_t = 0.5 * wall.thickness
    u1 = door.u_center - 0.5 * door.width
    u2 = door.u_center + 0.5 * door.width
    z1 = wall.z_floor + door.sill_height
    z2 = z1 + door.height

    if door.door_state == "open":
        # Threshold floor continuity strip through doorway (-t/2 - 0.60 .. +t/2 + 0.60)
        u_th, v_th = _sample_uv_points(
            u1 + 0.01,
            u2 - 0.01,
            -half_t - 0.60,
            half_t + 0.60,
            point_spacing_m,
            rng,
            max_jitter=0.0004,
        )
        if len(u_th) > 0:
            px_th = wall.start_xy[0] + u_th * ux + v_th * vx
            py_th = wall.start_xy[1] + u_th * uy + v_th * vy
            z_th = np.full(len(u_th), wall.z_floor, dtype=np.float64) + np.clip(
                rng.normal(0.0, 0.0008, size=len(u_th)), -0.003, 0.003
            )
            xyz_th = np.column_stack([px_th, py_th, z_th])
            normals_th = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (len(xyz_th), 1))
            rgb_th = _make_rgb(len(xyz_th), _CLASS_BASE_RGB[1], rng, jitter=0.015)
            labels_th = np.full(len(xyz_th), 1, dtype=np.int32)
            probs_th = _make_probs(len(xyz_th), 1, primary_prob=0.90)
            _append_chunk(chunks, xyz_th, rgb_th, normals_th, labels_th, probs_th, scan_index)

        # Sparse jamb returns at u1 and u2 (0.022 m -> < 250 pts per 0.30 m slice)
        for u_jamb, norm_sign in ((u1, -1.0), (u2, 1.0)):
            v_j, z_j = _sample_uv_points(
                -half_t + 0.005, half_t - 0.005, z1 + 0.01, z2 - 0.01, 0.022, rng, max_jitter=0.0003
            )
            if len(v_j) > 0:
                px_j = wall.start_xy[0] + u_jamb * ux + v_j * vx
                py_j = wall.start_xy[1] + u_jamb * uy + v_j * vy
                xyz_j = np.column_stack([px_j, py_j, z_j])
                normals_j = np.tile(
                    np.array([[norm_sign * ux, norm_sign * uy, 0.0]], dtype=np.float64),
                    (len(xyz_j), 1),
                )
                rgb_j = _make_rgb(len(xyz_j), _CLASS_BASE_RGB[6], rng, jitter=0.015)
                labels_j = np.full(len(xyz_j), 6, dtype=np.int32)
                probs_j = _make_probs(len(xyz_j), 6, primary_prob=0.85)
                _append_chunk(chunks, xyz_j, rgb_j, normals_j, labels_j, probs_j, scan_index)

        # Angled open door leaf(s) at 0.024 m spacing (< 500 pts per 0.30 m slice)
        angle_rad = math.radians(door.open_angle_deg if door.open_angle_deg > 0.0 else 45.0)
        if door.family_hint == "Double-Flush":
            leaf_configs = (
                (u1, 0.5 * door.width, angle_rad),
                (u2, 0.5 * door.width, math.pi - angle_rad),
            )
        else:
            leaf_configs = ((u1, door.width, angle_rad),)

        for u_hinge, w_leaf, theta in leaf_configs:
            s_vals = np.arange(0.012, w_leaf, 0.024, dtype=np.float64)
            z_vals = np.arange(z1 + 0.012, z2 - 0.005, 0.024, dtype=np.float64)
            if len(s_vals) == 0 or len(z_vals) == 0:
                continue
            ss, zz = np.meshgrid(s_vals, z_vals, indexing="ij")
            s_flat = ss.reshape(-1)
            z_flat = zz.reshape(-1)
            ldx = math.cos(theta) * ux + math.sin(theta) * vx
            ldy = math.cos(theta) * uy + math.sin(theta) * vy
            hx = wall.start_xy[0] + u_hinge * ux + half_t * vx
            hy = wall.start_xy[1] + u_hinge * uy + half_t * vy
            px_l = hx + s_flat * ldx
            py_l = hy + s_flat * ldy
            xyz_l = np.column_stack([px_l, py_l, z_flat])
            normals_l = np.tile(np.array([[-ldy, ldx, 0.0]], dtype=np.float64), (len(xyz_l), 1))
            rgb_l = _make_rgb(len(xyz_l), _CLASS_BASE_RGB[6], rng, jitter=0.015)
            labels_l = np.full(len(xyz_l), 6, dtype=np.int32)
            probs_l = _make_probs(len(xyz_l), 6, primary_prob=0.85)
            _append_chunk(chunks, xyz_l, rgb_l, normals_l, labels_l, probs_l, scan_index)
    else:
        # Closed recessed door: dual faces at +/-(half_t - recess_m)
        recess = door.recess_m if door.recess_m > 0.0 else 0.04
        v_recess = max(0.01, half_t - recess)
        for sign in (1.0, -1.0):
            u_d, z_d = _sample_uv_points(
                u1 + 0.004,
                u2 - 0.004,
                z1 + 0.004,
                z2 - 0.004,
                point_spacing_m,
                rng,
                max_jitter=0.0004,
            )
            if len(u_d) == 0:
                continue
            v_noise = np.clip(rng.normal(0.0, 0.0010, size=len(u_d)), -0.003, 0.003)
            v_pos = sign * v_recess + v_noise
            px_d = wall.start_xy[0] + u_d * ux + v_pos * vx
            py_d = wall.start_xy[1] + u_d * uy + v_pos * vy
            xyz_d = np.column_stack([px_d, py_d, z_d])
            normals_d = np.tile(
                np.array([[sign * vx, sign * vy, 0.0]], dtype=np.float64), (len(xyz_d), 1)
            )
            rgb_d = _make_rgb(len(xyz_d), _CLASS_BASE_RGB[6], rng, jitter=0.015)
            if door.family_hint == "Double-Flush":
                seam = np.abs(u_d - door.u_center) < 0.012
                rgb_d[seam] = np.array([0.22, 0.13, 0.08], dtype=np.float32)
            labels_d = np.full(len(xyz_d), 6, dtype=np.int32)
            probs_d = _make_probs(len(xyz_d), 6, primary_prob=0.85)
            _append_chunk(chunks, xyz_d, rgb_d, normals_d, labels_d, probs_d, scan_index)

        # Recessed jamb reveal strips
        for u_jamb, norm_sign in ((u1, 1.0), (u2, -1.0)):
            for sign in (1.0, -1.0):
                v0 = min(sign * v_recess, sign * half_t)
                v1 = max(sign * v_recess, sign * half_t)
                v_r, z_r = _sample_uv_points(
                    v0 + 0.002, v1 - 0.002, z1 + 0.005, z2 - 0.005, point_spacing_m, rng
                )
                if len(v_r) == 0:
                    continue
                px_r = wall.start_xy[0] + u_jamb * ux + v_r * vx
                py_r = wall.start_xy[1] + u_jamb * uy + v_r * vy
                xyz_r = np.column_stack([px_r, py_r, z_r])
                normals_r = np.tile(
                    np.array([[norm_sign * ux, norm_sign * uy, 0.0]], dtype=np.float64),
                    (len(xyz_r), 1),
                )
                rgb_r = _make_rgb(len(xyz_r), (0.34, 0.20, 0.11), rng, jitter=0.012)
                labels_r = np.full(len(xyz_r), 6, dtype=np.int32)
                probs_r = _make_probs(len(xyz_r), 6, primary_prob=0.82)
                _append_chunk(chunks, xyz_r, rgb_r, normals_r, labels_r, probs_r, scan_index)


def _emit_window_geometry(
    chunks: dict[str, list[np.ndarray]],
    wall: GroundTruthWall,
    opening: _WallOpening,
    *,
    point_spacing_m: float,
    scan_index: int,
    rng: np.random.Generator,
) -> None:
    ux, uy = wall.u_dir
    vx, vy = wall.v_dir
    v_win = max(0.01, 0.5 * wall.thickness - 0.03)
    for sign in (1.0, -1.0):
        u_w, z_w = _sample_uv_points(
            opening.u_min + 0.005,
            opening.u_max - 0.005,
            opening.z_min + 0.005,
            opening.z_max - 0.005,
            max(point_spacing_m, 0.012),
            rng,
        )
        if len(u_w) == 0:
            continue
        px_w = wall.start_xy[0] + u_w * ux + sign * v_win * vx
        py_w = wall.start_xy[1] + u_w * uy + sign * v_win * vy
        xyz_w = np.column_stack([px_w, py_w, z_w])
        normals_w = np.tile(
            np.array([[sign * vx, sign * vy, 0.0]], dtype=np.float64), (len(xyz_w), 1)
        )
        rgb_w = _make_rgb(len(xyz_w), _CLASS_BASE_RGB[5], rng, jitter=0.02)
        labels_w = np.full(len(xyz_w), 5, dtype=np.int32)
        probs_w = _make_probs(len(xyz_w), 5, primary_prob=0.85)
        _append_chunk(chunks, xyz_w, rgb_w, normals_w, labels_w, probs_w, scan_index)


def _emit_slab(
    chunks: dict[str, list[np.ndarray]],
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    z_val: float,
    normal_z: float,
    semantic_class: int,
    spacing: float,
    scan_index: int,
    rng: np.random.Generator,
    *,
    xy_mask_fn: object | None = None,
    walls_to_exclude: Sequence[GroundTruthWall] = (),
) -> None:
    xs, ys = _sample_uv_points(
        x_bounds[0], x_bounds[1], y_bounds[0], y_bounds[1], spacing, rng, max_jitter=0.0005
    )
    if len(xs) == 0:
        return
    if callable(xy_mask_fn):
        mask = xy_mask_fn(xs, ys)
        xs = xs[mask]
        ys = ys[mask]
        if len(xs) == 0:
            return
    if walls_to_exclude:
        keep = np.ones(len(xs), dtype=bool)
        for wall in walls_to_exclude:
            ux, uy = wall.u_dir
            vx, vy = wall.v_dir
            dx = xs - wall.start_xy[0]
            dy = ys - wall.start_xy[1]
            u_w = dx * ux + dy * uy
            v_w = dx * vx + dy * vy
            half_t = 0.5 * wall.thickness
            in_u = (u_w > -half_t + 0.002) & (u_w < wall.length + half_t - 0.002)
            in_v = np.abs(v_w) < (half_t - 0.005)
            keep &= ~(in_u & in_v)
        xs = xs[keep]
        ys = ys[keep]
        if len(xs) == 0:
            return
    zs = np.full(len(xs), z_val, dtype=np.float64) + np.clip(
        rng.normal(0.0, 0.0010, size=len(xs)), -0.003, 0.003
    )
    xyz = np.column_stack([xs, ys, zs])
    normals = np.tile(np.array([[0.0, 0.0, normal_z]], dtype=np.float64), (len(xyz), 1))
    rgb = _make_rgb(len(xyz), _CLASS_BASE_RGB[semantic_class], rng, jitter=0.015)
    labels = np.full(len(xyz), semantic_class, dtype=np.int32)
    probs = _make_probs(len(xyz), semantic_class, primary_prob=0.90)
    _append_chunk(chunks, xyz, rgb, normals, labels, probs, scan_index)


def _emit_clutter_box(
    chunks: dict[str, list[np.ndarray]],
    box: ClutterBox,
    spacing: float,
    scan_index: int,
    rng: np.random.Generator,
    *,
    include_bottom: bool = False,
) -> None:
    cx, cy, cz = box.center_xyz
    sx, sy, sz = box.size_xyz
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    s = max(spacing, 0.012)
    cls_id = box.semantic_class
    base_rgb = _CLASS_BASE_RGB.get(cls_id, (0.5, 0.5, 0.5))

    # Top face (+Z) and optional bottom (-Z)
    z_faces = [(hz, 1.0)]
    if include_bottom:
        z_faces.append((-hz, -1.0))
    for z_off, nz in z_faces:
        u, v = _sample_uv_points(cx - hx, cx + hx, cy - hy, cy + hy, s, rng)
        if len(u) > 0:
            xyz = np.column_stack([u, v, np.full(len(u), cz + z_off, dtype=np.float64)])
            norms = np.tile(np.array([[0.0, 0.0, nz]], dtype=np.float64), (len(xyz), 1))
            _append_chunk(
                chunks,
                xyz,
                _make_rgb(len(xyz), base_rgb, rng),
                norms,
                np.full(len(xyz), cls_id, dtype=np.int32),
                _make_probs(len(xyz), cls_id, primary_prob=0.85),
                scan_index,
            )

    # X-normal faces
    for x_off, nx in ((hx, 1.0), (-hx, -1.0)):
        u, w = _sample_uv_points(cy - hy, cy + hy, cz - hz, cz + hz, s, rng)
        if len(u) > 0:
            xyz = np.column_stack([np.full(len(u), cx + x_off, dtype=np.float64), u, w])
            norms = np.tile(np.array([[nx, 0.0, 0.0]], dtype=np.float64), (len(xyz), 1))
            _append_chunk(
                chunks,
                xyz,
                _make_rgb(len(xyz), base_rgb, rng),
                norms,
                np.full(len(xyz), cls_id, dtype=np.int32),
                _make_probs(len(xyz), cls_id, primary_prob=0.85),
                scan_index,
            )

    # Y-normal faces
    for y_off, ny in ((hy, 1.0), (-hy, -1.0)):
        u, w = _sample_uv_points(cx - hx, cx + hx, cz - hz, cz + hz, s, rng)
        if len(u) > 0:
            xyz = np.column_stack([u, np.full(len(u), cy + y_off, dtype=np.float64), w])
            norms = np.tile(np.array([[0.0, ny, 0.0]], dtype=np.float64), (len(xyz), 1))
            _append_chunk(
                chunks,
                xyz,
                _make_rgb(len(xyz), base_rgb, rng),
                norms,
                np.full(len(xyz), cls_id, dtype=np.int32),
                _make_probs(len(xyz), cls_id, primary_prob=0.85),
                scan_index,
            )


def _voxel_downsample_branch_a(
    branch_b: PointCloudBatch, voxel_m: float = 0.025
) -> PointCloudBatch:
    keys = np.floor(branch_b.xyz / voxel_m).astype(np.int64)
    _, first_idx, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    n_vox = len(first_idx)
    counts = np.bincount(inverse, minlength=n_vox).astype(np.float64)[:, None]

    xyz_a = np.zeros((n_vox, 3), dtype=np.float64)
    np.add.at(xyz_a, inverse, branch_b.xyz)
    xyz_a /= counts

    rgb_a = np.zeros((n_vox, 3), dtype=np.float64)
    np.add.at(rgb_a, inverse, branch_b.rgb.astype(np.float64))
    rgb_a = np.clip(rgb_a / counts, 0.0, 1.0).astype(np.float32)

    probs_a: np.ndarray | None = None
    labels_a: np.ndarray | None = None
    if branch_b.semantic_probs is not None:
        probs_acc = np.zeros((n_vox, branch_b.semantic_probs.shape[1]), dtype=np.float64)
        np.add.at(probs_acc, inverse, branch_b.semantic_probs.astype(np.float64))
        probs_acc /= counts
        row_sums = probs_acc.sum(axis=1, keepdims=True)
        probs_acc = np.where(row_sums > 0.0, probs_acc / row_sums, 1.0 / probs_acc.shape[1])
        probs_a = probs_acc.astype(np.float32)
        probs_a /= probs_a.sum(axis=1, keepdims=True)
        labels_a = np.argmax(probs_a, axis=1).astype(np.int32)
    elif branch_b.semantic_labels is not None:
        labels_a = branch_b.semantic_labels[first_idx].astype(np.int32)

    scan_idx_a: np.ndarray | None = None
    if branch_b.scan_indices is not None:
        scan_idx_a = branch_b.scan_indices[first_idx].astype(np.int32)

    return PointCloudBatch(
        xyz=xyz_a,
        rgb=rgb_a,
        normals=None,
        intensity=None,
        scan_indices=scan_idx_a,
        semantic_labels=labels_a,
        semantic_probs=probs_a,
    )


def _finalize_scene(
    chunks: dict[str, list[np.ndarray]],
    storeys: list[GroundTruthStorey],
    walls: list[GroundTruthWall],
    doors: list[GroundTruthDoor],
    clutter_boxes: list[ClutterBox],
    scanner_poses: list[ScannerPose],
    global_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> GroundTruthScene:
    xyz = np.concatenate(chunks["xyz"], axis=0)
    rgb = np.concatenate(chunks["rgb"], axis=0)
    normals = np.concatenate(chunks["normals"], axis=0)
    labels = np.concatenate(chunks["labels"], axis=0)
    probs = np.concatenate(chunks["probs"], axis=0)
    scan_idx = np.concatenate(chunks["scan_idx"], axis=0)

    cloud_b = PointCloudBatch(
        xyz=xyz,
        rgb=rgb,
        normals=normals,
        intensity=None,
        scan_indices=scan_idx,
        semantic_labels=labels,
        semantic_probs=probs,
    )
    cloud_a = _voxel_downsample_branch_a(cloud_b, voxel_m=0.025)
    expected_masks = {
        "window_mask": (labels == 5).copy(),
        "column_mask": (labels == 4).copy(),
        "beam_mask": (labels == 3).copy(),
    }

    poses_updated: list[ScannerPose] = []
    for pose in scanner_poses:
        cnt = int(np.sum(scan_idx == pose.scan_index))
        poses_updated.append(pose.model_copy(update={"point_count": cnt}))

    return GroundTruthScene(
        storeys=storeys,
        walls=walls,
        doors=doors,
        clutter_boxes=clutter_boxes,
        global_shift=global_shift,
        cloud_branch_b=cloud_b,
        cloud_branch_a=cloud_a,
        expected_masks=expected_masks,
        scanner_poses=poses_updated,
    )


def _new_chunks() -> dict[str, list[np.ndarray]]:
    return {"xyz": [], "rgb": [], "normals": [], "labels": [], "probs": [], "scan_idx": []}


def _make_rect_walls(
    storey: GroundTruthStorey,
    width_m: float,
    depth_m: float,
    thicknesses: Sequence[float] | float,
    *,
    single_sided_indices: Sequence[int] = (),
    id_prefix: str = "W",
    start_index: int = 1,
) -> list[GroundTruthWall]:
    if isinstance(thicknesses, int | float):
        t_list = [float(thicknesses)] * 4
    else:
        t_list = [float(x) for x in thicknesses]
    corners = [(0.0, 0.0), (width_m, 0.0), (width_m, depth_m), (0.0, depth_m)]
    single_set = set(single_sided_indices)
    walls: list[GroundTruthWall] = []
    for idx in range(4):
        p0 = corners[idx]
        p1 = corners[(idx + 1) % 4]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        length = math.hypot(dx, dy)
        inward = (-dy / length, dx / length)
        src: Literal["measured_dual_face", "inferred_default"] = (
            "inferred_default" if idx in single_set else "measured_dual_face"
        )
        walls.append(
            GroundTruthWall(
                wall_id=f"{id_prefix}-{start_index + idx:03d}",
                storey_id=storey.storey_id,
                start_xy=p0,
                end_xy=p1,
                thickness=t_list[idx],
                thickness_source=src,
                height=storey.height,
                z_floor=storey.z_floor,
                z_ceiling=storey.z_ceiling,
                inward_normal_xy=inward if src == "inferred_default" else None,
            )
        )
    return walls


def _door_insertion_xyz(wall: GroundTruthWall, u_center: float, sill_height: float) -> tuple[
    float, float, float
]:
    ux, uy = wall.u_dir
    return (
        wall.start_xy[0] + u_center * ux,
        wall.start_xy[1] + u_center * uy,
        wall.z_floor + sill_height,
    )


def build_single_room_scene(
    width_m: float = 4.0,
    depth_m: float = 3.0,
    height_m: float = 2.7,
    wall_thickness_m: float = 0.20,
    *,
    z_floor: float = 0.0,
    point_spacing_m: float = 0.009,
    include_moldings: bool = False,
    single_sided_wall_indices: Sequence[int] = (),
    seed: int = 42,
) -> GroundTruthScene:
    """Build a deterministic 4-wall single-room synthetic GroundTruthScene."""
    rng = np.random.default_rng(seed)
    storey = GroundTruthStorey(
        storey_id="L1", name="Level_1", z_floor=z_floor, z_ceiling=z_floor + height_m
    )
    walls = _make_rect_walls(
        storey,
        width_m,
        depth_m,
        wall_thickness_m,
        single_sided_indices=single_sided_wall_indices,
    )
    chunks = _new_chunks()

    slab_spacing = max(point_spacing_m, 0.015)
    pad = 0.5 * wall_thickness_m
    _emit_slab(
        chunks, (-pad, width_m + pad), (-pad, depth_m + pad), storey.z_floor, 1.0, 1,
        slab_spacing, 0, rng, walls_to_exclude=walls,
    )
    _emit_slab(
        chunks, (-pad, width_m + pad), (-pad, depth_m + pad), storey.z_ceiling, -1.0, 0,
        slab_spacing, 0, rng, walls_to_exclude=walls,
    )
    for wall in walls:
        _emit_wall_geometry(
            chunks,
            wall,
            walls,
            (),
            (),
            point_spacing_m=point_spacing_m,
            include_moldings=include_moldings,
            scan_index=0,
            rng=rng,
        )

    pose = ScannerPose(scan_index=0, translation=(0.5 * width_m, 0.5 * depth_m, z_floor + 1.5))
    return _finalize_scene(chunks, [storey], walls, [], [], [pose])


def build_multi_room_scene(
    layout: Literal["two_room", "t_junction", "x_junction", "l_shaped"] = "two_room",
    *,
    exterior_thickness_m: float = 0.20,
    interior_thickness_m: float = 0.15,
    height_m: float = 2.7,
    point_spacing_m: float = 0.009,
    include_inferred_exterior: bool = False,
    include_clutter: bool = True,
    seed: int = 43,
) -> GroundTruthScene:
    """Build deterministic multi-room layouts with L/T/X junctions and mixed wall thicknesses."""
    rng = np.random.default_rng(seed)
    storey = GroundTruthStorey(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=height_m)
    single_indices = (0,) if include_inferred_exterior else ()
    clutter: list[ClutterBox] = []

    if layout in {"two_room", "t_junction"}:
        width_m, depth_m = 6.0, 4.0
        walls = _make_rect_walls(
            storey, width_m, depth_m, exterior_thickness_m, single_sided_indices=single_indices
        )
        if layout == "two_room":
            walls.append(
                GroundTruthWall(
                    wall_id="W-005",
                    storey_id="L1",
                    start_xy=(3.0, 0.0),
                    end_xy=(3.0, 4.0),
                    thickness=interior_thickness_m,
                    thickness_source="measured_dual_face",
                    height=height_m,
                    z_floor=0.0,
                    z_ceiling=height_m,
                )
            )
        else:
            walls.extend(
                [
                    GroundTruthWall(
                        wall_id="W-005",
                        storey_id="L1",
                        start_xy=(0.0, 2.0),
                        end_xy=(6.0, 2.0),
                        thickness=interior_thickness_m,
                        thickness_source="measured_dual_face",
                        height=height_m,
                        z_floor=0.0,
                        z_ceiling=height_m,
                    ),
                    GroundTruthWall(
                        wall_id="W-006",
                        storey_id="L1",
                        start_xy=(3.0, 0.0),
                        end_xy=(3.0, 2.0),
                        thickness=interior_thickness_m,
                        thickness_source="measured_dual_face",
                        height=height_m,
                        z_floor=0.0,
                        z_ceiling=height_m,
                    ),
                ]
            )
        xy_mask = None
        pose_xy = (1.5, 2.0)
        if include_clutter:
            clutter = [
                ClutterBox("CL-001", "L1", 7, "table", (1.4, 1.1, 0.375), (1.0, 0.7, 0.75)),
                ClutterBox("CL-002", "L1", 8, "chair", (4.5, 3.0, 0.45), (0.6, 0.6, 0.90)),
            ]
    elif layout == "x_junction":
        width_m, depth_m = 6.0, 6.0
        walls = _make_rect_walls(
            storey, width_m, depth_m, exterior_thickness_m, single_sided_indices=single_indices
        )
        walls.extend(
            [
                GroundTruthWall(
                    wall_id="W-005",
                    storey_id="L1",
                    start_xy=(0.0, 3.0),
                    end_xy=(6.0, 3.0),
                    thickness=interior_thickness_m,
                    thickness_source="measured_dual_face",
                    height=height_m,
                    z_floor=0.0,
                    z_ceiling=height_m,
                ),
                GroundTruthWall(
                    wall_id="W-006",
                    storey_id="L1",
                    start_xy=(3.0, 0.0),
                    end_xy=(3.0, 6.0),
                    thickness=interior_thickness_m,
                    thickness_source="measured_dual_face",
                    height=height_m,
                    z_floor=0.0,
                    z_ceiling=height_m,
                ),
            ]
        )
        xy_mask = None
        pose_xy = (1.5, 1.5)
        if include_clutter:
            clutter = [
                ClutterBox("CL-001", "L1", 7, "table", (1.5, 1.5, 0.375), (0.9, 0.7, 0.75)),
                ClutterBox("CL-002", "L1", 10, "bookcase", (4.5, 4.5, 0.90), (0.8, 0.4, 1.80)),
            ]
    elif layout == "l_shaped":
        width_m, depth_m = 6.0, 5.0
        poly = [(0.0, 0.0), (6.0, 0.0), (6.0, 2.5), (3.0, 2.5), (3.0, 5.0), (0.0, 5.0)]
        walls = []
        for idx in range(len(poly)):
            p0 = poly[idx]
            p1 = poly[(idx + 1) % len(poly)]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            length = math.hypot(dx, dy)
            inward = (-dy / length, dx / length)
            src: Literal["measured_dual_face", "inferred_default"] = (
                "inferred_default" if (include_inferred_exterior and idx == 0) else
                "measured_dual_face"
            )
            walls.append(
                GroundTruthWall(
                    wall_id=f"W-{idx + 1:03d}",
                    storey_id="L1",
                    start_xy=p0,
                    end_xy=p1,
                    thickness=exterior_thickness_m,
                    thickness_source=src,
                    height=height_m,
                    z_floor=0.0,
                    z_ceiling=height_m,
                    inward_normal_xy=inward if src == "inferred_default" else None,
                )
            )
        pad = 0.5 * exterior_thickness_m

        def _l_mask(xs: np.ndarray, ys: np.ndarray, _pad: float = pad) -> np.ndarray:
            return (xs <= 3.0 + _pad) | (ys <= 2.5 + _pad)

        xy_mask = _l_mask
        pose_xy = (1.5, 1.5)
        if include_clutter:
            clutter = [
                ClutterBox("CL-001", "L1", 7, "table", (1.5, 3.8, 0.375), (1.0, 0.7, 0.75)),
            ]
    else:
        raise ValueError(f"Unsupported multi-room layout: {layout}")

    chunks = _new_chunks()
    slab_spacing = max(point_spacing_m, 0.015)
    pad = 0.5 * exterior_thickness_m
    _emit_slab(
        chunks, (-pad, width_m + pad), (-pad, depth_m + pad), 0.0, 1.0, 1,
        slab_spacing, 0, rng, xy_mask_fn=xy_mask, walls_to_exclude=walls,
    )
    _emit_slab(
        chunks, (-pad, width_m + pad), (-pad, depth_m + pad), height_m, -1.0, 0,
        slab_spacing, 0, rng, xy_mask_fn=xy_mask, walls_to_exclude=walls,
    )
    for wall in walls:
        _emit_wall_geometry(
            chunks,
            wall,
            walls,
            (),
            (),
            point_spacing_m=point_spacing_m,
            include_moldings=False,
            scan_index=0,
            rng=rng,
        )
    for box in clutter:
        _emit_clutter_box(chunks, box, slab_spacing, 0, rng)

    pose = ScannerPose(scan_index=0, translation=(pose_xy[0], pose_xy[1], 1.5))
    return _finalize_scene(chunks, [storey], walls, [], clutter, [pose])


def build_door_test_scene(
    *,
    room_width_m: float = 6.0,
    room_depth_m: float = 4.5,
    height_m: float = 2.7,
    wall_thickness_m: float = 0.20,
    recess_m: float = 0.04,
    point_spacing_m: float = 0.009,
    include_double_door: bool = False,
    double_door_state: Literal["open", "closed"] = "closed",
    include_bookcase_occlusion: bool = False,
    seed: int = 44,
) -> GroundTruthScene:
    """Build synthetic room with open door, closed recessed door, and desk/bookcase occlusions."""
    rng = np.random.default_rng(seed)
    storey = GroundTruthStorey(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=height_m)
    walls = _make_rect_walls(storey, room_width_m, room_depth_m, wall_thickness_m)

    open_door = GroundTruthDoor(
        door_id="D-001",
        host_wall_id=walls[0].wall_id,
        door_state="open",
        family_hint="Single-Flush",
        u_center=1.80,
        width=0.90,
        height=2.10,
        sill_height=0.0,
        insertion_xyz=_door_insertion_xyz(walls[0], 1.80, 0.0),
        recess_m=0.0,
        open_angle_deg=45.0,
    )
    closed_door = GroundTruthDoor(
        door_id="D-002",
        host_wall_id=walls[2].wall_id,
        door_state="closed",
        family_hint="Single-Flush",
        u_center=3.00,
        width=0.90,
        height=2.10,
        sill_height=0.0,
        insertion_xyz=_door_insertion_xyz(walls[2], 3.00, 0.0),
        recess_m=recess_m,
        open_angle_deg=0.0,
    )
    doors: list[GroundTruthDoor] = [open_door, closed_door]

    if include_double_door:
        doors.append(
            GroundTruthDoor(
                door_id="D-003",
                host_wall_id=walls[1].wall_id,
                door_state=double_door_state,
                family_hint="Double-Flush",
                u_center=0.5 * room_depth_m,
                width=1.60,
                height=2.10,
                sill_height=0.0,
                insertion_xyz=_door_insertion_xyz(walls[1], 0.5 * room_depth_m, 0.0),
                recess_m=recess_m if double_door_state == "closed" else 0.0,
                open_angle_deg=45.0 if double_door_state == "open" else 0.0,
            )
        )

    # Desk occlusion flush against interior of walls[0] at u=4.30 (away from open door at u=1.80)
    half_t = 0.5 * wall_thickness_m
    desk_box = ClutterBox(
        clutter_id="CL-DESK-001",
        storey_id="L1",
        semantic_class=7,
        label_name="table",
        center_xyz=(4.30, half_t + 0.355, 0.375),
        size_xyz=(1.50, 0.70, 0.75),
        host_wall_id=walls[0].wall_id,
    )
    clutter: list[ClutterBox] = [desk_box]

    openings_by_wall: dict[str, list[_WallOpening]] = {w.wall_id: [] for w in walls}
    occlusions_by_wall: dict[str, list[_OcclusionZone]] = {w.wall_id: [] for w in walls}
    for d in doors:
        openings_by_wall[d.host_wall_id].append(
            _WallOpening(
                u_min=d.u_center - 0.5 * d.width,
                u_max=d.u_center + 0.5 * d.width,
                z_min=d.sill_height,
                z_max=d.sill_height + d.height,
                kind="door",
                door=d,
            )
        )
    occlusions_by_wall[walls[0].wall_id].append(
        _OcclusionZone(u_min=4.30 - 0.75, u_max=4.30 + 0.75, z_min=0.0, z_max=0.75, face_sign=1.0)
    )

    if include_bookcase_occlusion:
        bookcase_u = 0.5 * room_depth_m
        bookcase_box = ClutterBox(
            clutter_id="CL-BOOKCASE-001",
            storey_id="L1",
            semantic_class=10,
            label_name="bookcase",
            center_xyz=(half_t + 0.205, bookcase_u, 1.00),
            size_xyz=(0.40, 1.00, 2.00),
            host_wall_id=walls[3].wall_id,
        )
        clutter.append(bookcase_box)
        # Note: walls[3] runs (0, depth) -> (0, 0), so u along walls[3] is (depth - y)
        u_bk = room_depth_m - bookcase_u
        occlusions_by_wall[walls[3].wall_id].append(
            _OcclusionZone(u_min=u_bk - 0.50, u_max=u_bk + 0.50, z_min=0.0, z_max=2.00,
                           face_sign=1.0)
        )

    chunks = _new_chunks()
    slab_spacing = max(point_spacing_m, 0.015)
    _emit_slab(
        chunks, (-half_t, room_width_m + half_t), (-half_t, room_depth_m + half_t),
        0.0, 1.0, 1, slab_spacing, 0, rng, walls_to_exclude=walls,
    )
    _emit_slab(
        chunks, (-half_t, room_width_m + half_t), (-half_t, room_depth_m + half_t),
        height_m, -1.0, 0, slab_spacing, 0, rng, walls_to_exclude=walls,
    )
    for wall in walls:
        _emit_wall_geometry(
            chunks,
            wall,
            walls,
            openings_by_wall[wall.wall_id],
            occlusions_by_wall[wall.wall_id],
            point_spacing_m=point_spacing_m,
            include_moldings=False,
            scan_index=0,
            rng=rng,
        )
    for box in clutter:
        _emit_clutter_box(chunks, box, slab_spacing, 0, rng)

    pose = ScannerPose(scan_index=0, translation=(0.5 * room_width_m, 0.5 * room_depth_m, 1.5))
    return _finalize_scene(chunks, [storey], walls, doors, clutter, [pose])


def build_multi_storey_scene(
    *,
    width_m: float = 4.5,
    depth_m: float = 3.5,
    storey_height_m: float = 2.80,
    slab_thickness_m: float = 0.25,
    wall_thickness_m: float = 0.20,
    point_spacing_m: float = 0.009,
    include_moldings: bool = True,
    seed: int = 45,
) -> GroundTruthScene:
    """Build a stacked 2-storey (L1 + L2) scene with slab trim bands and per-storey poses."""
    rng = np.random.default_rng(seed)
    z_l1_floor = 0.0
    z_l1_ceil = storey_height_m
    z_l2_floor = z_l1_ceil + slab_thickness_m
    z_l2_ceil = z_l2_floor + storey_height_m

    s1 = GroundTruthStorey("L1", "Level_1", z_l1_floor, z_l1_ceil)
    s2 = GroundTruthStorey("L2", "Level_2", z_l2_floor, z_l2_ceil)
    storeys = [s1, s2]

    w_l1 = _make_rect_walls(s1, width_m, depth_m, wall_thickness_m, id_prefix="W", start_index=1)
    w_l2 = _make_rect_walls(s2, width_m, depth_m, wall_thickness_m, id_prefix="W", start_index=5)
    walls = w_l1 + w_l2

    d1 = GroundTruthDoor(
        door_id="D-001",
        host_wall_id=w_l1[0].wall_id,
        door_state="open",
        family_hint="Single-Flush",
        u_center=2.25,
        width=0.90,
        height=2.10,
        sill_height=0.0,
        insertion_xyz=_door_insertion_xyz(w_l1[0], 2.25, 0.0),
        recess_m=0.0,
        open_angle_deg=45.0,
    )
    d2 = GroundTruthDoor(
        door_id="D-002",
        host_wall_id=w_l2[2].wall_id,
        door_state="closed",
        family_hint="Single-Flush",
        u_center=2.25,
        width=0.90,
        height=2.10,
        sill_height=0.0,
        insertion_xyz=_door_insertion_xyz(w_l2[2], 2.25, 0.0),
        recess_m=0.04,
        open_angle_deg=0.0,
    )
    doors = [d1, d2]

    chunks = _new_chunks()
    slab_spacing = max(point_spacing_m, 0.015)
    pad = 0.5 * wall_thickness_m

    for scan_idx, (storey, s_walls, s_door) in enumerate(((s1, w_l1, d1), (s2, w_l2, d2))):
        _emit_slab(
            chunks, (-pad, width_m + pad), (-pad, depth_m + pad), storey.z_floor,
            1.0, 1, slab_spacing, scan_idx, rng, walls_to_exclude=s_walls,
        )
        _emit_slab(
            chunks, (-pad, width_m + pad), (-pad, depth_m + pad), storey.z_ceiling,
            -1.0, 0, slab_spacing, scan_idx, rng, walls_to_exclude=s_walls,
        )
        for wall in s_walls:
            ops: list[_WallOpening] = []
            if wall.wall_id == s_door.host_wall_id:
                ops.append(
                    _WallOpening(
                        u_min=s_door.u_center - 0.5 * s_door.width,
                        u_max=s_door.u_center + 0.5 * s_door.width,
                        z_min=s_door.sill_height,
                        z_max=s_door.sill_height + s_door.height,
                        kind="door",
                        door=s_door,
                    )
                )
            _emit_wall_geometry(
                chunks,
                wall,
                s_walls,
                ops,
                (),
                point_spacing_m=point_spacing_m,
                include_moldings=include_moldings,
                scan_index=scan_idx,
                rng=rng,
            )

    poses = [
        ScannerPose(scan_index=0, translation=(0.5 * width_m, 0.5 * depth_m, z_l1_floor + 1.5)),
        ScannerPose(scan_index=1, translation=(0.5 * width_m, 0.5 * depth_m, z_l2_floor + 1.5)),
    ]
    return _finalize_scene(chunks, storeys, walls, doors, [], poses)


def build_semantic_clutter_scene(
    *,
    width_m: float = 5.0,
    depth_m: float = 4.0,
    height_m: float = 2.80,
    wall_thickness_m: float = 0.20,
    point_spacing_m: float = 0.009,
    seed: int = 46,
) -> GroundTruthScene:
    """Build scene containing all S3DIS classes 0..12 including window, column, beam & furniture."""
    rng = np.random.default_rng(seed)
    storey = GroundTruthStorey("L1", "Level_1", 0.0, height_m)
    walls = _make_rect_walls(storey, width_m, depth_m, wall_thickness_m)

    closed_door = GroundTruthDoor(
        door_id="D-001",
        host_wall_id=walls[2].wall_id,
        door_state="closed",
        family_hint="Single-Flush",
        u_center=2.50,
        width=0.90,
        height=2.10,
        sill_height=0.0,
        insertion_xyz=_door_insertion_xyz(walls[2], 2.50, 0.0),
        recess_m=0.04,
        open_angle_deg=0.0,
    )

    openings_by_wall: dict[str, list[_WallOpening]] = {w.wall_id: [] for w in walls}
    openings_by_wall[walls[2].wall_id].append(
        _WallOpening(
            u_min=2.05, u_max=2.95, z_min=0.0, z_max=2.10, kind="door", door=closed_door
        )
    )
    # Window on walls[0] with sill_height = 1.00 m (> 0.10 m door_z_bot_max_m)
    openings_by_wall[walls[0].wall_id].append(
        _WallOpening(u_min=1.80, u_max=3.20, z_min=1.00, z_max=2.20, kind="window", door=None)
    )

    clutter_boxes = [
        ClutterBox("CL-BEAM", "L1", 3, "beam", (2.50, 2.00, height_m - 0.15), (4.60, 0.30, 0.26)),
        ClutterBox("CL-COL", "L1", 4, "column", (1.20, 2.80, 0.5 * height_m), (0.35, 0.35,
                   height_m - 0.02)),
        ClutterBox("CL-TABLE", "L1", 7, "table", (2.60, 2.00, 0.375), (1.20, 0.70, 0.75)),
        ClutterBox("CL-CHAIR", "L1", 8, "chair", (2.60, 1.30, 0.45), (0.55, 0.55, 0.90)),
        ClutterBox("CL-SOFA", "L1", 9, "sofa", (4.00, 1.20, 0.40), (1.40, 0.80, 0.80)),
        ClutterBox("CL-BOOK", "L1", 10, "bookcase", (0.35, 1.20, 0.95), (0.38, 0.90, 1.90),
                   host_wall_id=walls[3].wall_id),
        ClutterBox("CL-BOARD", "L1", 11, "board", (4.86, 2.00, 1.40), (0.04, 1.20, 0.90),
                   host_wall_id=walls[1].wall_id),
        ClutterBox("CL-MISC", "L1", 12, "clutter", (3.80, 3.00, 0.25), (0.50, 0.50, 0.50)),
    ]

    chunks = _new_chunks()
    slab_spacing = max(point_spacing_m, 0.015)
    pad = 0.5 * wall_thickness_m
    _emit_slab(
        chunks, (-pad, width_m + pad), (-pad, depth_m + pad), 0.0, 1.0, 1, slab_spacing, 0, rng,
        walls_to_exclude=walls,
    )
    _emit_slab(
        chunks, (-pad, width_m + pad), (-pad, depth_m + pad), height_m, -1.0, 0, slab_spacing,
        0, rng, walls_to_exclude=walls,
    )
    for wall in walls:
        _emit_wall_geometry(
            chunks,
            wall,
            walls,
            openings_by_wall[wall.wall_id],
            (),
            point_spacing_m=point_spacing_m,
            include_moldings=False,
            scan_index=0,
            rng=rng,
        )
    for box in clutter_boxes:
        _emit_clutter_box(
            chunks, box, slab_spacing, 0, rng, include_bottom=(box.semantic_class == 3)
        )

    pose = ScannerPose(scan_index=0, translation=(0.5 * width_m, 0.5 * depth_m, 1.5))
    return _finalize_scene(chunks, [storey], walls, [closed_door], clutter_boxes, [pose])


def apply_global_shift_to_scene(
    scene: GroundTruthScene,
    shift_xyz: tuple[float, float, float] | np.ndarray,
    *,
    source_file: str = "synthetic_georef.e57",
) -> tuple[GroundTruthScene, ShiftMetadata]:
    """Attach a float64 global shift to a scene while keeping point clouds in local_shifted."""
    shift_arr = np.asarray(shift_xyz, dtype=np.float64).reshape(3)
    new_shift = (float(shift_arr[0]), float(shift_arr[1]), float(shift_arr[2]))
    old_shift = np.asarray(scene.global_shift, dtype=np.float64)
    delta = shift_arr - old_shift

    def _clone_batch(batch: PointCloudBatch) -> PointCloudBatch:
        return PointCloudBatch(
            xyz=batch.xyz.copy(),
            rgb=batch.rgb.copy(),
            normals=None if batch.normals is None else batch.normals.copy(),
            intensity=None if batch.intensity is None else batch.intensity.copy(),
            scan_indices=None if batch.scan_indices is None else batch.scan_indices.copy(),
            semantic_labels=(
                None if batch.semantic_labels is None else batch.semantic_labels.copy()
            ),
            semantic_probs=None if batch.semantic_probs is None else batch.semantic_probs.copy(),
        )

    new_poses = [
        pose.model_copy(
            update={
                "translation": (
                    float(pose.translation[0] + delta[0]),
                    float(pose.translation[1] + delta[1]),
                    float(pose.translation[2] + delta[2]),
                )
            }
        )
        for pose in scene.scanner_poses
    ]
    new_masks = (
        {k: v.copy() for k, v in scene.expected_masks.items()}
        if scene.expected_masks is not None
        else None
    )

    shifted_scene = GroundTruthScene(
        storeys=list(scene.storeys),
        walls=list(scene.walls),
        doors=list(scene.doors),
        clutter_boxes=list(scene.clutter_boxes),
        global_shift=new_shift,
        cloud_branch_b=_clone_batch(scene.cloud_branch_b),
        cloud_branch_a=(
            None if scene.cloud_branch_a is None else _clone_batch(scene.cloud_branch_a)
        ),
        expected_masks=new_masks,
        scanner_poses=new_poses,
    )

    meta = ShiftMetadata(
        source_file=source_file,
        units="meters",
        global_shift_float64=new_shift,
        has_rgb=True,
        scanner_pose_count=len(new_poses),
        warnings=[],
    )
    # Sanity check float64 reversibility without mutating local_shifted arrays
    _ = restore_global_shift(shifted_scene.cloud_branch_b.xyz[:1], meta)
    return shifted_scene, meta
