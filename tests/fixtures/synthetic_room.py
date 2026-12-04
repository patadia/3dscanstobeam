"""Deterministic synthetic room point-cloud generator & E57 writer for unit tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pye57


@dataclass
class SyntheticRoomConfig:
    length_x: float = 6.0
    width_y: float = 4.0
    height_z: float = 3.0
    wall_thickness: float = 0.20
    spacing_m: float = 0.015
    global_offset: tuple[float, float, float] = (345120.4512, 2468910.1834, 12.0450)
    scanner_local_origin: tuple[float, float, float] = (3.0, 2.0, 1.5)
    z_scale: float = 1.0
    num_outliers: int = 0
    seed: int = 42


def _sample_plane_grid(
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    spacing: float,
) -> tuple[np.ndarray, np.ndarray]:
    us = np.arange(u_min, u_max + spacing * 0.5, spacing, dtype=np.float64)
    vs = np.arange(v_min, v_max + spacing * 0.5, spacing, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    return uu.ravel(), vv.ravel()


def generate_synthetic_room_cloud(
    cfg: SyntheticRoomConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic room box in float64 world coordinates with RGB and intensity.

    Returns:
        xyz: (N, 3) float64 world coordinates
        rgb: (N, 3) uint8 colors in [0, 255]
        intensity: (N,) float32 in [0, 1]
    """
    cfg = cfg or SyntheticRoomConfig()
    rng = np.random.default_rng(cfg.seed)
    s = cfg.spacing_m
    lx, wy, hz = cfg.length_x, cfg.width_y, cfg.height_z

    chunks_xyz: list[np.ndarray] = []
    chunks_rgb: list[np.ndarray] = []

    # Floor (z = 0) & Ceiling (z = hz)
    fx, fy = _sample_plane_grid(0.0, lx, 0.0, wy, s)
    chunks_xyz.append(np.column_stack((fx, fy, np.zeros_like(fx))))
    chunks_rgb.append(np.tile(np.array([[140, 130, 120]], dtype=np.uint8), (len(fx), 1)))

    chunks_xyz.append(np.column_stack((fx, fy, np.full_like(fx, hz))))
    chunks_rgb.append(np.tile(np.array([[235, 235, 235]], dtype=np.uint8), (len(fx), 1)))

    # 4 inner wall faces enclosing [0, lx] x [0, wy] x [0, hz]
    # South wall (y = 0) & North wall (y = wy)
    wx, wz = _sample_plane_grid(0.0, lx, 0.0, hz, s)
    chunks_xyz.append(np.column_stack((wx, np.zeros_like(wx), wz)))
    chunks_rgb.append(np.tile(np.array([[210, 205, 195]], dtype=np.uint8), (len(wx), 1)))

    chunks_xyz.append(np.column_stack((wx, np.full_like(wx, wy), wz)))
    chunks_rgb.append(np.tile(np.array([[210, 205, 195]], dtype=np.uint8), (len(wx), 1)))

    # West wall (x = 0) & East wall (x = lx)
    w_y, w_z = _sample_plane_grid(0.0, wy, 0.0, hz, s)
    chunks_xyz.append(np.column_stack((np.zeros_like(w_y), w_y, w_z)))
    chunks_rgb.append(np.tile(np.array([[200, 198, 190]], dtype=np.uint8), (len(w_y), 1)))

    chunks_xyz.append(np.column_stack((np.full_like(w_y, lx), w_y, w_z)))
    chunks_rgb.append(np.tile(np.array([[200, 198, 190]], dtype=np.uint8), (len(w_y), 1)))

    if cfg.num_outliers > 0:
        # Isolated multipath outlier spikes far outside/inside room bounds
        outliers = rng.uniform(
            low=[lx + 1.5, wy + 1.5, hz + 1.5],
            high=[lx + 4.0, wy + 4.0, hz + 4.0],
            size=(cfg.num_outliers, 3),
        )
        chunks_xyz.append(outliers)
        chunks_rgb.append(np.tile(np.array([[255, 0, 0]], dtype=np.uint8), (cfg.num_outliers, 1)))

    xyz_local = np.vstack(chunks_xyz).astype(np.float64)
    if cfg.z_scale != 1.0:
        xyz_local *= cfg.z_scale

    offset = np.asarray(cfg.global_offset, dtype=np.float64)
    xyz_world = (xyz_local + offset[None, :]).astype(np.float64)
    rgb = np.vstack(chunks_rgb)
    intensity = rng.uniform(0.2, 0.9, size=len(xyz_world)).astype(np.float32)
    return xyz_world, rgb, intensity


def write_synthetic_e57(
    output_path: str | Path,
    cfg: SyntheticRoomConfig | None = None,
    *,
    include_rgb: bool = True,
    include_intensity: bool = True,
    include_pose: bool = True,
) -> tuple[np.ndarray, Path]:
    """Generate a synthetic room .e57 file and return (raw_float64_world_xyz, path)."""
    cfg = cfg or SyntheticRoomConfig()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    xyz_world, rgb, intensity = generate_synthetic_room_cloud(cfg)
    offset = np.asarray(cfg.global_offset, dtype=np.float64)
    scanner_world = offset + np.asarray(cfg.scanner_local_origin, dtype=np.float64) * cfg.z_scale

    # When include_pose is True, store points in scanner-local coordinates and pose translation
    # in world float64 coordinates so pye57 transform=True reconstructs xyz_world accurately.
    if include_pose:
        xyz_store = (xyz_world - scanner_world[None, :]).astype(np.float64)
        translation = scanner_world
        rotation = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)  # identity quaternion (w,x,y,z)
    else:
        xyz_store = xyz_world
        translation = None
        rotation = None

    data: dict[str, np.ndarray] = {
        "cartesianX": np.ascontiguousarray(xyz_store[:, 0], dtype=np.float64),
        "cartesianY": np.ascontiguousarray(xyz_store[:, 1], dtype=np.float64),
        "cartesianZ": np.ascontiguousarray(xyz_store[:, 2], dtype=np.float64),
    }
    if include_rgb:
        data["colorRed"] = np.ascontiguousarray(rgb[:, 0], dtype=np.uint8)
        data["colorGreen"] = np.ascontiguousarray(rgb[:, 1], dtype=np.uint8)
        data["colorBlue"] = np.ascontiguousarray(rgb[:, 2], dtype=np.uint8)
    if include_intensity:
        data["intensity"] = np.ascontiguousarray(intensity, dtype=np.float32)

    with pye57.E57(str(out), mode="w") as e57:
        e57.write_scan_raw(
            data,
            name="synthetic_room",
            rotation=rotation,
            translation=translation,
        )

    return xyz_world, out
