"""Stage 1b: Statistical Outlier Removal and Dual-Resolution Branching (Branch A & Branch B)."""

from __future__ import annotations

import logging

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from scan2bim.config import PreprocessConfig
from scan2bim.schemas import DualBranchResult, PointCloudBatch, ScannerPose

logger = logging.getLogger(__name__)


def _to_o3d_cloud(batch: PointCloudBatch) -> o3d.geometry.PointCloud:
    """Convert a PointCloudBatch to Open3D PointCloud using float64 XYZ."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(batch.xyz, dtype=np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.asarray(batch.rgb, dtype=np.float64))
    if batch.normals is not None:
        pcd.normals = o3d.utility.Vector3dVector(np.asarray(batch.normals, dtype=np.float64))
    return pcd


def _from_o3d_cloud(pcd: o3d.geometry.PointCloud) -> PointCloudBatch:
    """Convert Open3D PointCloud back to PointCloudBatch preserving float64 XYZ."""
    xyz = np.asarray(pcd.points, dtype=np.float64)
    if pcd.has_colors():
        rgb = np.clip(np.asarray(pcd.colors, dtype=np.float32), 0.0, 1.0)
    else:
        rgb = np.full((len(xyz), 3), 0.5, dtype=np.float32)
    normals = np.asarray(pcd.normals, dtype=np.float64) if pcd.has_normals() else None
    return PointCloudBatch(xyz=xyz, rgb=rgb, normals=normals)


def _orient_normals_toward_poses(
    xyz_shifted: np.ndarray,
    normals: np.ndarray,
    denoised_xyz: np.ndarray,
    denoised_scan_indices: np.ndarray,
    poses: list[ScannerPose],
    global_shift: tuple[float, float, float],
) -> np.ndarray:
    """Orient each normal toward its capturing scanner origin in shifted coordinates."""
    shift_vec = np.asarray(global_shift, dtype=np.float64)
    pose_origins = {
        pose.scan_index: np.asarray(pose.translation, dtype=np.float64) - shift_vec
        for pose in poses
    }
    tree = cKDTree(denoised_xyz)
    _, nn_idx = tree.query(xyz_shifted, workers=-1)
    assigned_scans = denoised_scan_indices[nn_idx]

    oriented = normals.copy()
    for scan_idx, origin in pose_origins.items():
        mask = assigned_scans == scan_idx
        if not np.any(mask):
            continue
        to_scanner = origin[None, :] - xyz_shifted[mask]
        dots = np.einsum("ij,ij->i", oriented[mask], to_scanner)
        flip = dots < 0.0
        if np.any(flip):
            subset = oriented[mask]
            subset[flip] *= -1.0
            oriented[mask] = subset
    return oriented


def build_dual_branches(
    cloud: PointCloudBatch,
    poses: list[ScannerPose],
    global_shift: tuple[float, float, float],
    cfg: PreprocessConfig | None = None,
) -> DualBranchResult:
    """Apply SOR denoising and split into Branch A (2.5 cm) and Branch B (5 mm + normals)."""
    cfg = cfg or PreprocessConfig()
    raw_count = len(cloud.xyz)
    if raw_count == 0:
        raise ValueError("Cannot process an empty point cloud.")

    pcd = _to_o3d_cloud(cloud)
    pcd_denoised, inlier_indices = pcd.remove_statistical_outlier(
        nb_neighbors=cfg.sor_nb_neighbors,
        std_ratio=cfg.sor_std_ratio,
    )
    denoised_count = len(inlier_indices)
    logger.info(
        "SOR denoising retained %d / %d points (nb_neighbors=%d, std_ratio=%.2f)",
        denoised_count,
        raw_count,
        cfg.sor_nb_neighbors,
        cfg.sor_std_ratio,
    )

    denoised_xyz = np.asarray(pcd_denoised.points, dtype=np.float64)
    denoised_scan_indices = (
        cloud.scan_indices[inlier_indices] if cloud.scan_indices is not None else None
    )

    # Branch A: 2-3 cm voxel cloud for 8/6 GB VRAM-safe semantic inference
    pcd_a = pcd_denoised.voxel_down_sample(voxel_size=cfg.branch_a_voxel_m)
    branch_a = _from_o3d_cloud(pcd_a)
    branch_a.normals = None  # Semantics branch operates on XYZ+RGB only

    # Branch B: 5 mm geometric precision cloud with oriented normals
    pcd_b = pcd_denoised.voxel_down_sample(voxel_size=cfg.branch_b_voxel_m)
    used_existing_normals = False
    if cfg.prefer_existing_e57_normals and pcd_b.has_normals():
        normals_b = np.asarray(pcd_b.normals, dtype=np.float64)
        norms = np.linalg.norm(normals_b, axis=1)
        if np.all(norms > 1e-6):
            pcd_b.normals = o3d.utility.Vector3dVector(normals_b / norms[:, None])
            used_existing_normals = True

    if not used_existing_normals:
        pcd_b.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=cfg.normal_radius_m,
                max_nn=cfg.normal_max_nn,
            )
        )

    branch_b_xyz = np.asarray(pcd_b.points, dtype=np.float64)
    branch_b_normals = np.asarray(pcd_b.normals, dtype=np.float64)

    # Orient normals:
    # - Multi-scan E57 with poses (or single scan with explicit pose + no pre-existing normals)
    # - Consistent tangent plane fallback when poses are missing or single scan already has normals
    use_pose_orientation = (
        len(poses) > 0
        and denoised_scan_indices is not None
        and not (used_existing_normals and len(poses) == 1)
    )
    if use_pose_orientation:
        oriented_normals = _orient_normals_toward_poses(
            xyz_shifted=branch_b_xyz,
            normals=branch_b_normals,
            denoised_xyz=denoised_xyz,
            denoised_scan_indices=denoised_scan_indices,
            poses=poses,
            global_shift=global_shift,
        )
        pcd_b.normals = o3d.utility.Vector3dVector(oriented_normals)
        orientation_method = "e57_scanner_pose"
    elif used_existing_normals:
        orientation_method = "e57_existing_normals"
    else:
        k = min(cfg.tangent_plane_k, max(3, len(branch_b_xyz) - 1))
        pcd_b.orient_normals_consistent_tangent_plane(k=k)
        orientation_method = "consistent_tangent_plane"

    branch_b = _from_o3d_cloud(pcd_b)
    return DualBranchResult(
        branch_a=branch_a,
        branch_b=branch_b,
        raw_point_count=raw_count,
        denoised_point_count=denoised_count,
        branch_a_voxel_m=cfg.branch_a_voxel_m,
        branch_b_voxel_m=cfg.branch_b_voxel_m,
        normal_orientation_method=orientation_method,
    )
