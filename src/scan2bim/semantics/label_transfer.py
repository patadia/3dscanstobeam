"""Stage 2b: cKDTree semantic label transfer to Branch B and classified LAZ export."""

from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.spatial import cKDTree

from scan2bim.ingest.e57_loader import restore_global_shift
from scan2bim.schemas import PointCloudBatch, ShiftMetadata

BEAM_CLASS_ID = 3
COLUMN_CLASS_ID = 4
WINDOW_CLASS_ID = 5
NUM_S3DIS_CLASSES = 13


class LabelTransferResult(BaseModel):
    """Output contract of Stage 2b semantic label transfer onto Branch B."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    branch_b: PointCloudBatch
    window_mask: np.ndarray
    column_mask: np.ndarray
    beam_mask: np.ndarray
    laz_path: Path | None = None


def transfer_labels_to_branch_b(
    branch_a: PointCloudBatch,
    branch_b: PointCloudBatch,
    *,
    k: int = 1,
) -> LabelTransferResult:
    """Transfer S3DIS labels and probabilities from Branch A to Branch B via cKDTree."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    xyz_a = np.asarray(branch_a.xyz, dtype=np.float64)
    xyz_b = np.asarray(branch_b.xyz, dtype=np.float64)
    if xyz_a.ndim != 2 or xyz_a.shape[1] != 3 or len(xyz_a) == 0:
        raise ValueError("branch_a.xyz must be a non-empty (N, 3) array.")
    if xyz_b.ndim != 2 or xyz_b.shape[1] != 3 or len(xyz_b) == 0:
        raise ValueError("branch_b.xyz must be a non-empty (M, 3) array.")

    if branch_a.semantic_labels is None or branch_a.semantic_probs is None:
        raise ValueError("branch_a must contain semantic_labels and semantic_probs.")

    labels_a = np.asarray(branch_a.semantic_labels, dtype=np.int32)
    probs_a = np.asarray(branch_a.semantic_probs, dtype=np.float32)
    if labels_a.shape != (len(xyz_a),):
        raise ValueError(
            f"branch_a.semantic_labels shape {labels_a.shape} does not match ({len(xyz_a)},)."
        )
    if probs_a.shape != (len(xyz_a), NUM_S3DIS_CLASSES):
        raise ValueError(
            f"branch_a.semantic_probs shape {probs_a.shape} does not match "
            f"({len(xyz_a)}, {NUM_S3DIS_CLASSES})."
        )

    tree = cKDTree(xyz_a)
    k_eff = min(k, len(xyz_a))
    dists, nn_idx = tree.query(xyz_b, k=k_eff, workers=-1)

    if k_eff == 1:
        nn_idx_1d = np.asarray(nn_idx, dtype=np.int64).reshape(len(xyz_b))
        probs_b = np.asarray(probs_a[nn_idx_1d], dtype=np.float32).copy()
        labels_b = np.asarray(labels_a[nn_idx_1d], dtype=np.int32).copy()
    else:
        dists_2d = np.asarray(dists, dtype=np.float64).reshape(len(xyz_b), k_eff)
        nn_idx_2d = np.asarray(nn_idx, dtype=np.int64).reshape(len(xyz_b), k_eff)
        weights = 1.0 / np.maximum(dists_2d, 1e-6)
        weights /= np.sum(weights, axis=1, keepdims=True)
        weighted = np.sum(
            probs_a[nn_idx_2d].astype(np.float64) * weights[:, :, None],
            axis=1,
        )
        row_sums = np.sum(weighted, axis=1, keepdims=True)
        weighted = np.where(row_sums > 0.0, weighted / np.maximum(row_sums, 1e-12), 1.0 / 13.0)
        probs_b = weighted.astype(np.float32)
        labels_b = np.argmax(probs_b, axis=1).astype(np.int32)

    beam_mask = np.asarray(labels_b == BEAM_CLASS_ID, dtype=bool)
    column_mask = np.asarray(labels_b == COLUMN_CLASS_ID, dtype=bool)
    window_mask = np.asarray(labels_b == WINDOW_CLASS_ID, dtype=bool)

    updated_b = branch_b.model_copy(
        update={
            "semantic_labels": labels_b,
            "semantic_probs": probs_b,
        }
    )
    return LabelTransferResult(
        branch_b=updated_b,
        window_mask=window_mask,
        column_mask=column_mask,
        beam_mask=beam_mask,
    )


def export_classified_laz(
    cloud: PointCloudBatch,
    output_path: str | Path,
    shift_metadata: ShiftMetadata | None = None,
    *,
    restore_shift: bool = False,
) -> Path:
    """Export a classified point cloud to compressed LAS 1.4 (.laz) via laspy/lazrs."""
    xyz_local = np.asarray(cloud.xyz, dtype=np.float64)
    if xyz_local.ndim != 2 or xyz_local.shape[1] != 3 or len(xyz_local) == 0:
        raise ValueError("cloud.xyz must be a non-empty (N, 3) array.")

    if restore_shift:
        if shift_metadata is None:
            raise ValueError("shift_metadata is required when restore_shift=True.")
        xyz = restore_global_shift(xyz_local, shift_metadata)
    else:
        xyz = xyz_local

    n_pts = len(xyz)
    rgb = np.asarray(cloud.rgb, dtype=np.float64)
    if rgb.shape != (n_pts, 3):
        raise ValueError(f"cloud.rgb shape {rgb.shape} does not match ({n_pts}, 3).")

    header = laspy.LasHeader(point_format=7, version="1.4")
    header.offsets = xyz.min(axis=0).astype(np.float64)
    header.scales = np.array([0.0001, 0.0001, 0.0001], dtype=np.float64)

    header.add_extra_dim(laspy.ExtraBytesParams(name="normalX", type=np.float32))
    header.add_extra_dim(laspy.ExtraBytesParams(name="normalY", type=np.float32))
    header.add_extra_dim(laspy.ExtraBytesParams(name="normalZ", type=np.float32))

    las = laspy.LasData(header)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]

    if cloud.semantic_labels is not None:
        labels = np.asarray(cloud.semantic_labels)
        if labels.shape != (n_pts,):
            raise ValueError(
                f"cloud.semantic_labels shape {labels.shape} does not match ({n_pts},)."
            )
        las.classification = np.clip(labels, 0, 255).astype(np.uint8)
    else:
        las.classification = np.zeros(n_pts, dtype=np.uint8)

    rgb_u16 = np.round(np.clip(rgb, 0.0, 1.0) * 65535.0).astype(np.uint16)
    las.red = rgb_u16[:, 0]
    las.green = rgb_u16[:, 1]
    las.blue = rgb_u16[:, 2]

    if cloud.normals is not None:
        normals = np.asarray(cloud.normals, dtype=np.float32)
        if normals.shape != (n_pts, 3):
            raise ValueError(f"cloud.normals shape {normals.shape} does not match ({n_pts}, 3).")
    else:
        normals = np.zeros((n_pts, 3), dtype=np.float32)

    las.normalX = normals[:, 0]
    las.normalY = normals[:, 1]
    las.normalZ = normals[:, 2]

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    las.write(str(out_path), do_compress=True, laz_backend=laspy.LazBackend.Lazrs)
    return out_path
