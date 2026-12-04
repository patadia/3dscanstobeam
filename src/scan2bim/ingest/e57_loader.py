"""Stage 1a: E57 ingestion and float64 global coordinate shift management."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pye57

from scan2bim.config import IngestConfig, load_config
from scan2bim.schemas import IngestedScan, PointCloudBatch, ScannerPose, ShiftMetadata

logger = logging.getLogger(__name__)


def _normalize_rgb(
    data: dict[str, np.ndarray],
    header: object,
) -> np.ndarray | None:
    """Extract and normalize RGB channels to float32 [0, 1], or return None if absent."""
    if not all(k in data for k in ("colorRed", "colorGreen", "colorBlue")):
        return None

    r = np.asarray(data["colorRed"], dtype=np.float64)
    g = np.asarray(data["colorGreen"], dtype=np.float64)
    b = np.asarray(data["colorBlue"], dtype=np.float64)
    rgb = np.column_stack((r, g, b))

    # Determine scale from E57 colorLimits if declared, else infer from max value
    scale = 1.0
    try:
        c_max = float(getattr(header, "colorRedMaximum", 0.0) or 0.0)
        if c_max > 1.0:
            scale = c_max
    except Exception:
        c_max = 0.0

    if scale <= 1.0:
        max_val = float(np.max(rgb)) if rgb.size else 0.0
        if max_val > 255.0:
            scale = 65535.0
        elif max_val > 1.0:
            scale = 255.0

    if scale > 1.0:
        rgb = rgb / scale
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def _normalize_intensity(
    data: dict[str, np.ndarray],
    header: object,
) -> np.ndarray | None:
    """Extract and normalize intensity to float32 [0, 1], or return None if absent."""
    if "intensity" not in data:
        return None
    raw = np.asarray(data["intensity"], dtype=np.float64)
    if raw.size == 0:
        return raw.astype(np.float32)

    i_min = 0.0
    i_max = 0.0
    try:
        i_min = float(getattr(header, "intensityMinimum", 0.0) or 0.0)
        i_max = float(getattr(header, "intensityMaximum", 0.0) or 0.0)
    except Exception:
        i_min, i_max = 0.0, 0.0

    if i_max > i_min:
        norm = (raw - i_min) / (i_max - i_min)
    else:
        lo = float(np.min(raw))
        hi = float(np.max(raw))
        if hi > lo:
            norm = (raw - lo) / (hi - lo)
        elif hi > 1.0:
            norm = raw / (65535.0 if hi > 255.0 else 255.0)
        else:
            norm = raw

    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def _read_optional_normals(
    e57: pye57.E57,
    header: object,
    rotation_matrix: np.ndarray,
    has_pose: bool,
) -> np.ndarray | None:
    """Read nor:normalX/Y/Z via libe57 SourceDestBuffer if present in the E57 prototype."""
    normal_fields = ("nor:normalX", "nor:normalY", "nor:normalZ")
    point_fields = set(getattr(header, "point_fields", []))
    if not all(f in point_fields for f in normal_fields):
        return None

    try:
        from pye57 import libe57

        n_pts = header.point_count
        arrays: dict[str, np.ndarray] = {}
        buffers: list[object] = []
        for field_name in normal_fields:
            arr = np.empty(n_pts, dtype=np.float64)
            arrays[field_name] = arr
            buffers.append(
                libe57.SourceDestBuffer(e57.image_file, field_name, arr, n_pts, True, True)
            )

        has_valid_state = "cartesianInvalidState" in point_fields
        if has_valid_state:
            valid_arr = np.empty(n_pts, dtype=np.int8)
            arrays["cartesianInvalidState"] = valid_arr
            buffers.append(
                libe57.SourceDestBuffer(
                    e57.image_file, "cartesianInvalidState", valid_arr, n_pts, True, True
                )
            )

        header.points.reader(buffers).read()

        if has_valid_state:
            valid = ~np.asarray(arrays["cartesianInvalidState"], dtype=bool)
            normals = np.column_stack(
                (
                    arrays["nor:normalX"][valid],
                    arrays["nor:normalY"][valid],
                    arrays["nor:normalZ"][valid],
                )
            )
        else:
            normals = np.column_stack(
                (arrays["nor:normalX"], arrays["nor:normalY"], arrays["nor:normalZ"])
            )
    except Exception as exc:
        logger.warning("Could not read pre-existing E57 normals (%s); will estimate later.", exc)
        return None

    if has_pose:
        normals = normals @ rotation_matrix.T
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return normals / norms


def _extract_pose(
    header: object, scan_index: int, point_count: int
) -> tuple[ScannerPose | None, np.ndarray, bool]:
    """Extract scanner pose translation + 3x3 rotation safely (handling missing rotation)."""
    has_pose = False
    try:
        has_pose = bool(header.has_pose())
    except Exception:
        has_pose = False

    if not has_pose:
        return None, np.eye(3, dtype=np.float64), False

    try:
        t = np.asarray(header.translation, dtype=np.float64).reshape(3)
    except Exception:
        t = np.zeros(3, dtype=np.float64)

    try:
        r_mat = np.asarray(header.rotation_matrix, dtype=np.float64).reshape(3, 3)
    except Exception:
        r_mat = np.eye(3, dtype=np.float64)

    # Treat default zero-translation + identity-rotation placeholder as no pose
    if np.allclose(t, 0.0, atol=1e-12) and np.allclose(r_mat, np.eye(3), atol=1e-12):
        return None, np.eye(3, dtype=np.float64), False

    pose = ScannerPose(
        scan_index=scan_index,
        translation=(float(t[0]), float(t[1]), float(t[2])),
        rotation_matrix=[[float(v) for v in row] for row in r_mat],
        point_count=point_count,
    )
    return pose, r_mat, True


def save_shift_metadata(meta: ShiftMetadata, path: str | Path) -> Path:
    """Persist ShiftMetadata as formatted JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def load_shift_metadata(path: str | Path) -> ShiftMetadata:
    """Load persisted ShiftMetadata from JSON."""
    return ShiftMetadata.model_validate_json(Path(path).read_text(encoding="utf-8"))


def restore_global_shift(xyz_local: np.ndarray, shift_metadata: ShiftMetadata) -> np.ndarray:
    """Restore float64 world coordinates from local shifted coordinates."""
    shift = np.asarray(shift_metadata.global_shift_float64, dtype=np.float64)
    return np.asarray(xyz_local, dtype=np.float64) + shift[None, :]


def load_e57(
    path: str | Path,
    output_dir: str | Path | None = None,
    cfg: IngestConfig | None = None,
) -> IngestedScan:
    """Load an .e57 file as float64 XYZ, subtract global shift, and save shift_metadata.json."""
    cfg = cfg or IngestConfig()
    e57_path = Path(path)
    if not e57_path.exists():
        raise FileNotFoundError(f"E57 file not found: {e57_path}")

    warnings_list: list[str] = []
    xyz_chunks: list[np.ndarray] = []
    rgb_chunks: list[np.ndarray] = []
    normal_chunks: list[np.ndarray] = []
    intensity_chunks: list[np.ndarray] = []
    scan_index_chunks: list[np.ndarray] = []
    poses: list[ScannerPose] = []

    has_rgb_all = True
    all_have_normals = True
    all_have_intensity = True

    e57 = pye57.E57(str(e57_path))
    try:
        if e57.scan_count == 0:
            raise ValueError(f"E57 file contains no 3D scans: {e57_path}")

        for scan_idx in range(e57.scan_count):
            header = e57.get_header(scan_idx)
            raw = e57.read_scan(
                scan_idx,
                intensity=True,
                colors=True,
                transform=True,
                ignore_missing_fields=True,
            )

            xyz = np.column_stack(
                (
                    np.asarray(raw["cartesianX"], dtype=np.float64),
                    np.asarray(raw["cartesianY"], dtype=np.float64),
                    np.asarray(raw["cartesianZ"], dtype=np.float64),
                )
            )
            n_pts = len(xyz)
            if n_pts == 0:
                continue

            pose, rot_mat, has_pose = _extract_pose(header, scan_idx, n_pts)
            if pose is not None:
                poses.append(pose)

            intensity = _normalize_intensity(raw, header)
            if intensity is None:
                all_have_intensity = False
            else:
                intensity_chunks.append(intensity)

            rgb = _normalize_rgb(raw, header)
            if rgb is None:
                has_rgb_all = False
                if "NO_RGB_WARNING" not in warnings_list:
                    warnings_list.append("NO_RGB_WARNING")
                logger.warning(
                    "NO_RGB_WARNING: Scan %d in %s has no RGB channels; falling back to grayscale.",
                    scan_idx,
                    e57_path.name,
                )
                if intensity is not None:
                    rgb = np.column_stack((intensity, intensity, intensity)).astype(np.float32)
                else:
                    rgb = np.full((n_pts, 3), cfg.default_gray_fill, dtype=np.float32)

            normals = _read_optional_normals(e57, header, rot_mat, has_pose)
            if normals is None or len(normals) != n_pts:
                all_have_normals = False
            else:
                normal_chunks.append(normals)

            xyz_chunks.append(xyz)
            rgb_chunks.append(rgb)
            scan_index_chunks.append(np.full(n_pts, scan_idx, dtype=np.int32))
    finally:
        e57.close()

    if not xyz_chunks:
        raise ValueError(f"E57 file contains zero valid points: {e57_path}")

    xyz_raw = np.vstack(xyz_chunks).astype(np.float64, copy=False)
    rgb_all = np.vstack(rgb_chunks).astype(np.float32, copy=False)
    scan_indices = np.concatenate(scan_index_chunks)
    normals_all = np.vstack(normal_chunks) if all_have_normals and normal_chunks else None
    intensity_all = (
        np.concatenate(intensity_chunks) if all_have_intensity and intensity_chunks else None
    )

    bbox_min = xyz_raw.min(axis=0)
    bbox_max = xyz_raw.max(axis=0)
    bbox_extent = bbox_max - bbox_min
    if float(bbox_extent[2]) > cfg.max_bbox_height_warn_m:
        warn_msg = (
            f"SCALE_WARNING_POSSIBLE_MM: Z extent {bbox_extent[2]:.2f} exceeds "
            f"{cfg.max_bbox_height_warn_m:.1f} m threshold (possible millimeter units)."
        )
        warnings_list.append("SCALE_WARNING_POSSIBLE_MM")
        logger.warning(warn_msg)

    global_shift = bbox_min.astype(np.float64)
    xyz_shifted = (xyz_raw - global_shift[None, :]).astype(np.float64)

    shift_meta = ShiftMetadata(
        source_file=e57_path.name,
        units="meters",
        global_shift_float64=(
            float(global_shift[0]),
            float(global_shift[1]),
            float(global_shift[2]),
        ),
        has_rgb=has_rgb_all,
        scanner_pose_count=len(poses),
        warnings=warnings_list,
    )

    if output_dir is not None:
        save_shift_metadata(shift_meta, Path(output_dir) / "shift_metadata.json")

    cloud = PointCloudBatch(
        xyz=xyz_shifted,
        rgb=rgb_all,
        normals=normals_all,
        intensity=intensity_all,
        scan_indices=scan_indices,
    )
    return IngestedScan(cloud=cloud, poses=poses, shift_metadata=shift_meta)


def main() -> None:
    """CLI smoke-check for Stage 1 (ingest + dual-resolution branching)."""
    from scan2bim.preprocess.dual_branch import build_dual_branches

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Stage 1 E57 ingest & dual-branch smoke check")
    parser.add_argument("e57_path", type=Path, help="Path to input .e57 file")
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="Optional directory for shift_metadata.json"
    )
    args = parser.parse_args()

    cfg = load_config()
    ingested = load_e57(args.e57_path, output_dir=args.out_dir, cfg=cfg.ingest)
    branches = build_dual_branches(
        ingested.cloud,
        poses=ingested.poses,
        global_shift=ingested.shift_metadata.global_shift_float64,
        cfg=cfg.preprocess,
    )
    print(f"Source: {ingested.shift_metadata.source_file}")
    print(f"Global shift (float64): {ingested.shift_metadata.global_shift_float64}")
    print(
        f"Has RGB: {ingested.shift_metadata.has_rgb} | "
        f"Poses: {ingested.shift_metadata.scanner_pose_count}"
    )
    print(f"Warnings: {ingested.shift_metadata.warnings}")
    print(
        f"Points -> raw: {branches.raw_point_count:,}, "
        f"denoised: {branches.denoised_point_count:,}, "
        f"Branch A (2.5 cm): {len(branches.branch_a.xyz):,}, "
        f"Branch B (5 mm): {len(branches.branch_b.xyz):,}"
    )
    print(f"Normal orientation method: {branches.normal_orientation_method}")


if __name__ == "__main__":
    main()
