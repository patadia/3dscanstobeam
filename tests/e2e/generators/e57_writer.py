"""Float64-safe synthetic E57 writer supporting pye57 raw and direct libe57 E57_DOUBLE."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pye57
from pye57 import libe57


@dataclass(frozen=True)
class _ScanSpec:
    xyz: np.ndarray
    rgb_u8: np.ndarray | None
    intensity: np.ndarray | None
    normals: np.ndarray | None
    translation: np.ndarray | None
    rotation_wxyz: np.ndarray
    name: str


def _quat_wxyz_to_matrix(rotation_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(rotation_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm == 0.0:
        raise ValueError("rotation_wxyz must have non-zero norm")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _normalize_scan_spec(
    xyz: Any,
    rgb_u8: Any = None,
    intensity: Any = None,
    normals: Any = None,
    translation: Any = None,
    rotation_wxyz: Any = (1.0, 0.0, 0.0, 0.0),
    name: str = "Scan 0",
) -> _ScanSpec:
    xyz_arr = np.asarray(xyz, dtype=np.float64)
    if xyz_arr.ndim != 2 or xyz_arr.shape[1] != 3:
        raise ValueError(f"xyz must have shape (N, 3), got {xyz_arr.shape}")
    n_pts = len(xyz_arr)

    rgb_arr: np.ndarray | None = None
    if rgb_u8 is not None:
        raw_rgb = np.asarray(rgb_u8)
        if np.issubdtype(raw_rgb.dtype, np.floating):
            raise ValueError("rgb_u8 must be uint8 in 0..255, got floating array")
        if not np.issubdtype(raw_rgb.dtype, np.integer):
            raise ValueError(f"rgb_u8 must be integer in 0..255, got dtype {raw_rgb.dtype}")
        if raw_rgb.size > 0 and (int(raw_rgb.min()) < 0 or int(raw_rgb.max()) > 255):
            raise ValueError(
                "rgb_u8 values must be in 0..255, "
                f"got range [{int(raw_rgb.min())}, {int(raw_rgb.max())}]"
            )
        rgb_arr = np.asarray(raw_rgb, dtype=np.uint8)
        if rgb_arr.shape != (n_pts, 3):
            raise ValueError(f"rgb_u8 must have shape ({n_pts}, 3), got {rgb_arr.shape}")

    int_arr: np.ndarray | None = None
    if intensity is not None:
        int_arr = np.asarray(intensity, dtype=np.float32).reshape(-1)
        if int_arr.shape != (n_pts,):
            raise ValueError(f"intensity must have shape ({n_pts},), got {int_arr.shape}")

    norm_arr: np.ndarray | None = None
    if normals is not None:
        norm_arr = np.asarray(normals, dtype=np.float64)
        if norm_arr.shape != (n_pts, 3):
            raise ValueError(f"normals must have shape ({n_pts}, 3), got {norm_arr.shape}")

    rot_arr = np.asarray(rotation_wxyz, dtype=np.float64).reshape(4)
    rot_norm = float(np.linalg.norm(rot_arr))
    if not np.isfinite(rot_norm) or rot_norm == 0.0:
        raise ValueError("rotation_wxyz must be finite and have non-zero norm")
    rot_arr = rot_arr / rot_norm
    tr_arr: np.ndarray | None = None
    if translation is not None:
        tr_arr = np.asarray(translation, dtype=np.float64).reshape(3)

    return _ScanSpec(
        xyz=xyz_arr,
        rgb_u8=rgb_arr,
        intensity=int_arr,
        normals=norm_arr,
        translation=tr_arr,
        rotation_wxyz=rot_arr,
        name=name,
    )


def _write_route_a(out_path: Path, scans: list[_ScanSpec]) -> None:
    with pye57.E57(str(out_path), mode="w") as e57:
        for scan in scans:
            data: dict[str, np.ndarray] = {
                "cartesianX": np.ascontiguousarray(scan.xyz[:, 0], dtype=np.float64),
                "cartesianY": np.ascontiguousarray(scan.xyz[:, 1], dtype=np.float64),
                "cartesianZ": np.ascontiguousarray(scan.xyz[:, 2], dtype=np.float64),
            }
            if scan.rgb_u8 is not None:
                data["colorRed"] = np.ascontiguousarray(scan.rgb_u8[:, 0], dtype=np.uint8)
                data["colorGreen"] = np.ascontiguousarray(scan.rgb_u8[:, 1], dtype=np.uint8)
                data["colorBlue"] = np.ascontiguousarray(scan.rgb_u8[:, 2], dtype=np.uint8)
            if scan.intensity is not None:
                data["intensity"] = np.ascontiguousarray(scan.intensity, dtype=np.float32)

            tr = (
                scan.translation
                if scan.translation is not None
                else np.zeros(3, dtype=np.float64)
            )
            e57.write_scan_raw(
                data,
                name=scan.name,
                rotation=np.ascontiguousarray(scan.rotation_wxyz, dtype=np.float64),
                translation=np.ascontiguousarray(tr, dtype=np.float64),
            )


def _write_route_b(out_path: Path, scans: list[_ScanSpec]) -> None:
    with pye57.E57(str(out_path), mode="w") as e57:
        imf = e57.image_file
        if any(s.normals is not None for s in scans):
            imf.extensionsAdd("nor", "http://www.libe57.org/E57_NOR_surface_normals.txt")

        for scan in scans:
            n_pts = len(scan.xyz)
            scan_node = libe57.StructureNode(imf)
            scan_node.set("guid", libe57.StringNode(imf, f"{{{uuid.uuid4()}}}"))
            scan_node.set("name", libe57.StringNode(imf, scan.name))

            proto = libe57.StructureNode(imf)
            buffers = libe57.VectorSourceDestBuffer()
            keepalive: list[np.ndarray] = []

            if n_pts == 0:
                for ax in ("X", "Y", "Z"):
                    proto.set(
                        f"cartesian{ax}",
                        libe57.FloatNode(imf, 0.0, libe57.E57_DOUBLE, -1.0, 1.0),
                    )
                    arr = np.zeros(1, dtype=np.float64)
                    keepalive.append(arr)
                    buffers.append(
                        libe57.SourceDestBuffer(imf, f"cartesian{ax}", arr, 1, True, True)
                    )
                if scan.rgb_u8 is not None:
                    for ch in ("Red", "Green", "Blue"):
                        proto.set(f"color{ch}", libe57.IntegerNode(imf, 0, 0, 255))
                        arr = np.zeros(1, dtype=np.uint8)
                        keepalive.append(arr)
                        buffers.append(
                            libe57.SourceDestBuffer(imf, f"color{ch}", arr, 1, True, True)
                        )
                if scan.intensity is not None:
                    proto.set(
                        "intensity",
                        libe57.FloatNode(imf, 0.0, libe57.E57_SINGLE, 0.0, 1.0),
                    )
                    arr = np.zeros(1, dtype=np.float32)
                    keepalive.append(arr)
                    buffers.append(libe57.SourceDestBuffer(imf, "intensity", arr, 1, True, True))
                if scan.normals is not None:
                    for ax in ("X", "Y", "Z"):
                        proto.set(
                            f"nor:normal{ax}",
                            libe57.FloatNode(imf, 0.0, libe57.E57_DOUBLE, -1.0, 1.0),
                        )
                        arr = np.zeros(1, dtype=np.float64)
                        keepalive.append(arr)
                        buffers.append(
                            libe57.SourceDestBuffer(imf, f"nor:normal{ax}", arr, 1, True, True)
                        )
            else:
                bb_min = scan.xyz.min(axis=0)
                bb_max = scan.xyz.max(axis=0)
                center = 0.5 * (bb_min + bb_max)

                has_pose = scan.translation is not None or not np.allclose(
                    scan.rotation_wxyz, (1.0, 0.0, 0.0, 0.0), atol=1e-12
                )
                if has_pose:
                    tr_vec = (
                        scan.translation
                        if scan.translation is not None
                        else np.zeros(3, dtype=np.float64)
                    )
                    rot_mat = _quat_wxyz_to_matrix(scan.rotation_wxyz)
                    world_pts = scan.xyz @ rot_mat.T + tr_vec[None, :]
                    g_min = world_pts.min(axis=0)
                    g_max = world_pts.max(axis=0)

                    pose_node = libe57.StructureNode(imf)
                    rot_node = libe57.StructureNode(imf)
                    rot_unit = scan.rotation_wxyz / float(np.linalg.norm(scan.rotation_wxyz))
                    for k, v in zip(("w", "x", "y", "z"), rot_unit, strict=True):
                        rot_node.set(k, libe57.FloatNode(imf, float(v)))
                    tr_node = libe57.StructureNode(imf)
                    for k, v in zip(("x", "y", "z"), tr_vec, strict=True):
                        tr_node.set(k, libe57.FloatNode(imf, float(v)))
                    pose_node.set("rotation", rot_node)
                    pose_node.set("translation", tr_node)
                    scan_node.set("pose", pose_node)
                else:
                    g_min, g_max = bb_min, bb_max

                bbox = libe57.StructureNode(imf)
                for i, ax in enumerate(("x", "y", "z")):
                    bbox.set(f"{ax}Minimum", libe57.FloatNode(imf, float(g_min[i])))
                    bbox.set(f"{ax}Maximum", libe57.FloatNode(imf, float(g_max[i])))
                scan_node.set("cartesianBounds", bbox)

                for i, ax in enumerate(("X", "Y", "Z")):
                    proto.set(
                        f"cartesian{ax}",
                        libe57.FloatNode(
                            imf,
                            float(center[i]),
                            libe57.E57_DOUBLE,
                            float(bb_min[i]),
                            float(bb_max[i]),
                        ),
                    )
                    arr = np.ascontiguousarray(scan.xyz[:, i], dtype=np.float64)
                    keepalive.append(arr)
                    buffers.append(
                        libe57.SourceDestBuffer(imf, f"cartesian{ax}", arr, n_pts, True, True)
                    )

                if scan.rgb_u8 is not None:
                    colorbox = libe57.StructureNode(imf)
                    for ch in ("Red", "Green", "Blue"):
                        colorbox.set(f"color{ch}Minimum", libe57.IntegerNode(imf, 0))
                        colorbox.set(f"color{ch}Maximum", libe57.IntegerNode(imf, 255))
                    scan_node.set("colorLimits", colorbox)
                    for i, ch in enumerate(("Red", "Green", "Blue")):
                        proto.set(f"color{ch}", libe57.IntegerNode(imf, 0, 0, 255))
                        arr = np.ascontiguousarray(scan.rgb_u8[:, i], dtype=np.uint8)
                        keepalive.append(arr)
                        buffers.append(
                            libe57.SourceDestBuffer(imf, f"color{ch}", arr, n_pts, True, True)
                        )

                if scan.intensity is not None:
                    raw_min = float(scan.intensity.min())
                    raw_max = float(scan.intensity.max())
                    if raw_min >= 0.0 and raw_max <= 1.0:
                        i_min, i_max = 0.0, 1.0
                    else:
                        i_min, i_max = raw_min, raw_max
                    intbox = libe57.StructureNode(imf)
                    intbox.set("intensityMinimum", libe57.FloatNode(imf, i_min))
                    intbox.set("intensityMaximum", libe57.FloatNode(imf, i_max))
                    scan_node.set("intensityLimits", intbox)

                    proto.set(
                        "intensity",
                        libe57.FloatNode(imf, i_min, libe57.E57_SINGLE, i_min, i_max),
                    )
                    arr = np.ascontiguousarray(scan.intensity, dtype=np.float32)
                    keepalive.append(arr)
                    buffers.append(
                        libe57.SourceDestBuffer(imf, "intensity", arr, n_pts, True, True)
                    )

                if scan.normals is not None:
                    for i, ax in enumerate(("X", "Y", "Z")):
                        proto.set(
                            f"nor:normal{ax}",
                            libe57.FloatNode(imf, 0.0, libe57.E57_DOUBLE, -1.0, 1.0),
                        )
                        arr = np.ascontiguousarray(scan.normals[:, i], dtype=np.float64)
                        keepalive.append(arr)
                        buffers.append(
                            libe57.SourceDestBuffer(
                                imf, f"nor:normal{ax}", arr, n_pts, True, True
                            )
                        )

            codecs = libe57.VectorNode(imf, True)
            points = libe57.CompressedVectorNode(imf, proto, codecs)
            scan_node.set("points", points)
            e57.data3d.append(scan_node)

            writer = points.writer(buffers)
            writer.write(n_pts)
            writer.close()


def write_synthetic_e57(
    path: str | Path,
    xyz: np.ndarray | None = None,
    rgb_u8: np.ndarray | None = None,
    *,
    intensity: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    translation: tuple[float, float, float] | np.ndarray | None = None,
    rotation_wxyz: tuple[float, float, float, float] | np.ndarray = (1.0, 0.0, 0.0, 0.0),
    use_double_coords: bool = False,
    extra_scans: Sequence[Mapping[str, Any]] | None = None,
    empty_scan: bool = False,
    zero_scans: bool = False,
) -> Path:
    """Write a synthetic E57 file using pye57 raw or direct libe57 E57_DOUBLE precision."""
    if zero_scans and empty_scan:
        raise ValueError("zero_scans and empty_scan cannot both be True")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if zero_scans:
        with pye57.E57(str(out_path), mode="w"):
            pass
        return out_path

    if empty_scan and xyz is None:
        xyz = np.empty((0, 3), dtype=np.float64)
    elif xyz is None:
        raise ValueError("xyz is required unless zero_scans=True or empty_scan=True")

    scans: list[_ScanSpec] = [
        _normalize_scan_spec(
            xyz=xyz,
            rgb_u8=rgb_u8,
            intensity=intensity,
            normals=normals,
            translation=translation,
            rotation_wxyz=rotation_wxyz,
            name="Scan 0",
        )
    ]

    if extra_scans:
        for idx, extra in enumerate(extra_scans, start=1):
            if "xyz" not in extra:
                raise ValueError(f"extra_scans[{idx - 1}] missing required 'xyz' key")
            scans.append(
                _normalize_scan_spec(
                    xyz=extra["xyz"],
                    rgb_u8=extra.get("rgb_u8"),
                    intensity=extra.get("intensity"),
                    normals=extra.get("normals"),
                    translation=extra.get("translation"),
                    rotation_wxyz=extra.get("rotation_wxyz", (1.0, 0.0, 0.0, 0.0)),
                    name=str(extra.get("name", f"Scan {idx}")),
                )
            )

    use_route_b = (
        use_double_coords
        or empty_scan
        or any(len(s.xyz) == 0 for s in scans)
        or any(s.normals is not None for s in scans)
    )
    if use_route_b:
        _write_route_b(out_path, scans)
    else:
        _write_route_a(out_path, scans)
    return out_path
