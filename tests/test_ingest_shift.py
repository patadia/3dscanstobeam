"""Milestone 1 verification tests: float64 shift protection, SOR denoising, dual-branch voxels."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from scan2bim.config import PreprocessConfig
from scan2bim.ingest.e57_loader import load_e57, load_shift_metadata, restore_global_shift
from scan2bim.preprocess.dual_branch import build_dual_branches
from tests.fixtures.synthetic_room import SyntheticRoomConfig, write_synthetic_e57


def test_float64_shift_roundtrip(tmp_path: Path) -> None:
    """Verify large >100,000 m survey offset round-trips within < 1e-6 m in float64."""
    cfg = SyntheticRoomConfig(
        global_offset=(345120.4512, 2468910.1834, 12.0450),
        spacing_m=0.05,
    )
    raw_xyz, e57_path = write_synthetic_e57(tmp_path / "large_offset.e57", cfg)

    ingested = load_e57(e57_path, output_dir=tmp_path)
    meta_path = tmp_path / "shift_metadata.json"
    assert meta_path.exists()

    loaded_meta = load_shift_metadata(meta_path)
    assert loaded_meta.has_rgb is True
    assert loaded_meta.scanner_pose_count == 1
    assert ingested.cloud.xyz.dtype == np.float64

    # Local shifted cloud must start at (0, 0, 0)
    np.testing.assert_allclose(ingested.cloud.xyz.min(axis=0), [0.0, 0.0, 0.0], atol=1e-9)

    # Restored float64 world coordinates must match raw_xyz within < 1e-6 m
    restored = restore_global_shift(ingested.cloud.xyz, loaded_meta)
    assert restored.dtype == np.float64
    max_err = float(np.max(np.abs(restored - raw_xyz)))
    assert max_err < 1e-6, f"Float64 round-trip error {max_err} exceeded 1e-6 m"


def test_missing_rgb_and_millimeter_scale_warnings(tmp_path: Path, caplog) -> None:
    """Verify NO_RGB_WARNING intensity fallback and millimeter-scale warning."""
    caplog.set_level(logging.WARNING)
    cfg = SyntheticRoomConfig(spacing_m=0.08, z_scale=1000.0)
    _, e57_path = write_synthetic_e57(
        tmp_path / "no_rgb_mm.e57",
        cfg,
        include_rgb=False,
        include_intensity=True,
        include_pose=False,
    )

    ingested = load_e57(e57_path, output_dir=tmp_path)
    assert ingested.shift_metadata.has_rgb is False
    assert "NO_RGB_WARNING" in ingested.shift_metadata.warnings
    assert "SCALE_WARNING_POSSIBLE_MM" in ingested.shift_metadata.warnings
    assert ingested.cloud.rgb.shape == (len(ingested.cloud.xyz), 3)
    assert float(ingested.cloud.rgb.min()) >= 0.0
    assert float(ingested.cloud.rgb.max()) <= 1.0
    # Grayscale channels should be identical
    np.testing.assert_allclose(ingested.cloud.rgb[:, 0], ingested.cloud.rgb[:, 1])
    np.testing.assert_allclose(ingested.cloud.rgb[:, 1], ingested.cloud.rgb[:, 2])


def test_sor_denoising_strips_multipath_outliers(tmp_path: Path) -> None:
    """Verify Statistical Outlier Removal eliminates isolated multipath spikes."""
    cfg = SyntheticRoomConfig(
        spacing_m=0.03,
        num_outliers=40,
        global_offset=(100000.0, 200000.0, 10.0),
    )
    _, e57_path = write_synthetic_e57(tmp_path / "noisy.e57", cfg)
    ingested = load_e57(e57_path)

    result = build_dual_branches(
        ingested.cloud,
        poses=ingested.poses,
        global_shift=ingested.shift_metadata.global_shift_float64,
        cfg=PreprocessConfig(),
    )
    assert result.denoised_point_count < result.raw_point_count
    # Outliers were placed at > (7.5, 5.5, 4.5); Branch B should stay within room bounds
    max_b = result.branch_b.xyz.max(axis=0)
    assert max_b[0] <= cfg.length_x + 0.1
    assert max_b[1] <= cfg.width_y + 0.1
    assert max_b[2] <= cfg.height_z + 0.1


def test_dual_branch_resolutions_and_pose_oriented_normals(tmp_path: Path) -> None:
    """Verify Branch A (2.5 cm), Branch B (5 mm), and normals oriented toward scanner pose."""
    cfg = SyntheticRoomConfig(
        spacing_m=0.005,
        length_x=3.0,
        width_y=2.5,
        height_z=2.4,
        scanner_local_origin=(1.5, 1.25, 1.2),
        global_offset=(345000.0, 2468000.0, 15.0),
    )
    _, e57_path = write_synthetic_e57(tmp_path / "dense_room.e57", cfg, include_pose=True)
    ingested = load_e57(e57_path)

    pre_cfg = PreprocessConfig(branch_a_voxel_m=0.025, branch_b_voxel_m=0.005)
    result = build_dual_branches(
        ingested.cloud,
        poses=ingested.poses,
        global_shift=ingested.shift_metadata.global_shift_float64,
        cfg=pre_cfg,
    )

    assert result.normal_orientation_method == "e57_scanner_pose"
    assert len(result.branch_b.xyz) > len(result.branch_a.xyz)
    assert result.branch_b.normals is not None
    assert result.branch_a.normals is None

    # Normals must be unit length
    norms = np.linalg.norm(result.branch_b.normals, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)

    # Normals on inner room faces should point inward toward scanner origin
    scanner_shifted = (
        np.asarray(ingested.poses[0].translation, dtype=np.float64)
        - np.asarray(ingested.shift_metadata.global_shift_float64, dtype=np.float64)
    )
    to_scanner = scanner_shifted[None, :] - result.branch_b.xyz
    dots = np.einsum("ij,ij->i", result.branch_b.normals, to_scanner)
    frac_facing_scanner = float(np.mean(dots > 0.0))
    assert frac_facing_scanner >= 0.98, f"Only {frac_facing_scanner:.2%} normals face scanner"


def test_dual_branch_tangent_plane_fallback_without_poses(tmp_path: Path) -> None:
    """Verify consistent_tangent_plane fallback when E57 has no scanner poses."""
    cfg = SyntheticRoomConfig(
        spacing_m=0.02,
        length_x=2.0,
        width_y=2.0,
        height_z=2.0,
    )
    _, e57_path = write_synthetic_e57(tmp_path / "no_pose.e57", cfg, include_pose=False)
    ingested = load_e57(e57_path)

    result = build_dual_branches(
        ingested.cloud,
        poses=ingested.poses,
        global_shift=ingested.shift_metadata.global_shift_float64,
        cfg=PreprocessConfig(),
    )
    assert result.normal_orientation_method == "consistent_tangent_plane"
    assert result.branch_b.normals is not None
    norms = np.linalg.norm(result.branch_b.normals, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)
