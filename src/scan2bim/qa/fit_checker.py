"""Stage 5a: Automated point-to-surface residual QA checker for walls and doors."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel

from scan2bim.config import QAConfig
from scan2bim.schemas import DoorElement, PointCloudBatch, QAElementMetrics, WallElement

WALL_CLASS_ID = 2
DOOR_CLASS_ID = 6
_WALL_SPATIAL_HALF_MARGIN_M = 0.15
_SLAB_EDGE_GUARD_M = 0.02
_WALL_NZ_MAX = 0.25


class QAReport(BaseModel):
    """Project-wide QA residual report summarizing per-element fit accuracy."""

    project_id: str
    pass_within_2cm_pct: float
    total_elements: int
    passed_elements: int
    review_required_elements: int
    overall_rmse_m: float
    metrics: list[QAElementMetrics]
    flagged_element_ids: list[str]


def _wall_frame(
    wall: WallElement,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    """Compute wall XY frame (p0, u_dir, v_dir, length, z_base), or None if degenerate."""
    p0 = np.asarray(wall.start_xyz[:2], dtype=np.float64)
    p1 = np.asarray(wall.end_xyz[:2], dtype=np.float64)
    delta = p1 - p0
    length = float(np.linalg.norm(delta))
    if length < 1e-9 or wall.height <= 0.0 or wall.thickness <= 0.0:
        return None
    u_dir = delta / length
    v_dir = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)
    z_base = float(min(wall.start_xyz[2], wall.end_xyz[2]))
    return p0, u_dir, v_dir, length, z_base


def _door_uvz_bounds(
    door: DoorElement,
    p0: np.ndarray,
    u_dir: np.ndarray,
    z_base: float,
) -> tuple[float, float, float, float]:
    """Compute door (u_min, u_max, z_bot, z_top) bounds in its host wall frame."""
    u_center = float(np.dot(np.asarray(door.insertion_xyz[:2], dtype=np.float64) - p0, u_dir))
    half_w = 0.5 * float(door.width)
    u_min = u_center - half_w
    u_max = u_center + half_w
    expected_z_bot = z_base + float(door.sill_height)
    if abs(float(door.insertion_xyz[2]) - expected_z_bot) <= 1e-3:
        z_bot = float(door.insertion_xyz[2])
    else:
        z_bot = expected_z_bot
    z_top = z_bot + float(door.height)
    return u_min, u_max, z_bot, z_top


def _compute_residual_stats(
    residuals: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return (rmse_m, p90_error_m, pct_within_2cm, pct_within_5cm)."""
    if residuals.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    rmse_m = float(np.sqrt(np.mean(residuals**2)))
    p90_error_m = float(np.percentile(residuals, 90))
    pct_within_2cm = float(np.mean(residuals <= 0.02) * 100.0)
    pct_within_5cm = float(np.mean(residuals <= 0.05) * 100.0)
    return rmse_m, p90_error_m, pct_within_2cm, pct_within_5cm


def _wall_residuals(
    xyz: np.ndarray,
    labels: np.ndarray | None,
    normals: np.ndarray | None,
    wall: WallElement,
    hosted_doors: list[DoorElement],
    supporting_indices_by_wall: dict[str, np.ndarray] | None,
) -> np.ndarray:
    """Compute float64 point-to-wall-face residuals for a single WallElement."""
    frame = _wall_frame(wall)
    if frame is None or len(xyz) == 0:
        return np.empty(0, dtype=np.float64)
    p0, u_dir, v_dir, length, z_base = frame
    half_t = 0.5 * float(wall.thickness)
    z_top_wall = z_base + float(wall.height)

    use_explicit = (
        supporting_indices_by_wall is not None
        and wall.wall_id in supporting_indices_by_wall
        and len(supporting_indices_by_wall[wall.wall_id]) > 0
    )

    if use_explicit:
        raw_idx = np.asarray(supporting_indices_by_wall[wall.wall_id], dtype=np.int64)
        valid_idx = raw_idx[(raw_idx >= 0) & (raw_idx < len(xyz))]
        if len(valid_idx) == 0:
            return np.empty(0, dtype=np.float64)
        pts = xyz[valid_idx]
        rel_xy = pts[:, :2] - p0[None, :]
        u_pts = rel_xy @ u_dir
        v_pts = rel_xy @ v_dir
        z_pts = pts[:, 2]
    else:
        rel_xy = xyz[:, :2] - p0[None, :]
        u_all = rel_xy @ u_dir
        v_all = rel_xy @ v_dir
        z_all = xyz[:, 2]

        if labels is None and wall.height > 2.0 * _SLAB_EDGE_GUARD_M:
            z_lo = z_base + _SLAB_EDGE_GUARD_M
            z_hi = z_top_wall - _SLAB_EDGE_GUARD_M
        else:
            z_lo = z_base
            z_hi = z_top_wall

        mask = (
            (u_all >= 0.0)
            & (u_all <= length)
            & (z_all >= z_lo)
            & (z_all <= z_hi)
            & (np.abs(v_all) <= half_t + _WALL_SPATIAL_HALF_MARGIN_M)
        )
        if normals is not None:
            mask &= np.abs(normals[:, 2]) < _WALL_NZ_MAX

        if labels is not None:
            wall_only = mask & (labels == WALL_CLASS_ID)
            if np.any(wall_only):
                mask = wall_only
            else:
                mask &= np.isin(labels, [WALL_CLASS_ID, DOOR_CLASS_ID])

        for door in hosted_doors:
            u_min, u_max, z_bot, z_top = _door_uvz_bounds(door, p0, u_dir, z_base)
            in_door = (
                (u_all >= u_min)
                & (u_all <= u_max)
                & (z_all >= z_bot)
                & (z_all <= z_top)
            )
            mask &= ~in_door

        if not np.any(mask):
            return np.empty(0, dtype=np.float64)
        u_pts = u_all[mask]
        v_pts = v_all[mask]
        z_pts = z_all[mask]

    du = np.maximum(0.0, np.maximum(-u_pts, u_pts - length))
    dz = np.maximum(0.0, np.maximum(z_base - z_pts, z_pts - z_top_wall))
    dv = np.abs(np.abs(v_pts) - half_t)
    return np.sqrt(du * du + dv * dv + dz * dz)


def _door_residuals(
    xyz: np.ndarray,
    labels: np.ndarray | None,
    normals: np.ndarray | None,
    door: DoorElement,
    host_wall: WallElement | None,
) -> np.ndarray:
    """Compute float64 residuals for a closed door leaf or open door bounding frame."""
    if host_wall is None or len(xyz) == 0:
        return np.empty(0, dtype=np.float64)
    frame = _wall_frame(host_wall)
    if frame is None or door.width <= 0.0 or door.height <= 0.0:
        return np.empty(0, dtype=np.float64)
    p0, u_dir, v_dir, _, z_base = frame
    half_t = 0.5 * float(host_wall.thickness)
    u_min, u_max, z_bot, z_top = _door_uvz_bounds(door, p0, u_dir, z_base)

    rel_xy = xyz[:, :2] - p0[None, :]
    u_all = rel_xy @ u_dir
    v_all = rel_xy @ v_dir
    z_all = xyz[:, 2]

    if door.door_state == "closed":
        mask = (
            (u_all >= u_min)
            & (u_all <= u_max)
            & (z_all >= z_bot)
            & (z_all <= z_top)
            & (np.abs(v_all) <= half_t + 0.08)
        )
        if labels is not None:
            door_mask = mask & (labels == DOOR_CLASS_ID)
            if np.any(door_mask):
                mask = door_mask
        if normals is not None:
            horiz_mask = mask & (np.abs(normals[:, 2]) < _WALL_NZ_MAX)
            if np.any(horiz_mask):
                mask = horiz_mask
        v_pts = v_all[mask]
        if len(v_pts) == 0:
            return np.empty(0, dtype=np.float64)
        v_leaf = float(np.median(v_pts))
        return np.abs(v_pts - v_leaf)

    # Open door: select points in a collar around the jambs and head frame.
    collar_mask = (
        (u_all >= u_min - 0.05)
        & (u_all <= u_max + 0.05)
        & (z_all >= z_bot + 0.02)
        & (z_all <= z_top + 0.05)
        & (np.abs(v_all) <= half_t + 0.05)
        & (
            (np.abs(u_all - u_min) <= 0.05)
            | (np.abs(u_all - u_max) <= 0.05)
            | (np.abs(z_all - z_top) <= 0.05)
        )
    )
    if not np.any(collar_mask):
        return np.empty(0, dtype=np.float64)

    if labels is not None and np.any(collar_mask & (labels == DOOR_CLASS_ID)):
        selected = collar_mask & (labels == DOOR_CLASS_ID)
    elif normals is not None:
        # Exclude exterior wall-face points (normal aligned with v_dir) when reveal/head
        # points exist, keeping jambs (n // u_dir) and head lintel (n // z).
        n_dot_v = np.abs(normals[:, 0] * v_dir[0] + normals[:, 1] * v_dir[1])
        frame_norm_mask = collar_mask & (n_dot_v < 0.7)
        selected = frame_norm_mask if np.any(frame_norm_mask) else collar_mask
    else:
        reveal_mask = collar_mask & (np.abs(v_all) < max(0.0, half_t - 0.01))
        selected = reveal_mask if np.any(reveal_mask) else collar_mask

    u_pts = u_all[selected]
    v_pts = v_all[selected]
    z_pts = z_all[selected]

    dv_box = np.maximum(0.0, np.abs(v_pts) - half_t)
    dz_jamb = np.maximum(0.0, np.maximum(z_bot - z_pts, z_pts - z_top))
    d_left = np.sqrt((u_pts - u_min) ** 2 + dz_jamb**2 + dv_box**2)
    d_right = np.sqrt((u_pts - u_max) ** 2 + dz_jamb**2 + dv_box**2)
    du_head = np.maximum(0.0, np.maximum(u_min - u_pts, u_pts - u_max))
    d_head = np.sqrt(du_head**2 + (z_pts - z_top) ** 2 + dv_box**2)
    return np.minimum(np.minimum(d_left, d_right), d_head)


def evaluate_fit_qa(
    cloud: PointCloudBatch,
    walls: list[WallElement],
    doors: list[DoorElement],
    cfg: QAConfig | None = None,
    *,
    project_id: str = "scan2bim",
    supporting_indices_by_wall: dict[str, np.ndarray] | None = None,
    output_path: str | Path | None = None,
) -> QAReport:
    """Evaluate point-to-surface residual QA for reconstructed walls and doors."""
    cfg = cfg or QAConfig()
    xyz = np.asarray(cloud.xyz, dtype=np.float64)
    if xyz.size == 0:
        xyz = np.empty((0, 3), dtype=np.float64)
    elif xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"cloud.xyz must have shape (N, 3), got {xyz.shape}.")

    labels = (
        np.asarray(cloud.semantic_labels, dtype=np.int32)
        if cloud.semantic_labels is not None
        else None
    )
    normals = (
        np.asarray(cloud.normals, dtype=np.float64) if cloud.normals is not None else None
    )

    wall_by_id: dict[str, WallElement] = {w.wall_id: w for w in walls}
    doors_by_wall: dict[str, list[DoorElement]] = {}
    for door in doors:
        doors_by_wall.setdefault(door.host_wall_id, []).append(door)

    metrics: list[QAElementMetrics] = []
    residual_chunks: list[np.ndarray] = []

    for wall in walls:
        residuals = _wall_residuals(
            xyz=xyz,
            labels=labels,
            normals=normals,
            wall=wall,
            hosted_doors=doors_by_wall.get(wall.wall_id, []),
            supporting_indices_by_wall=supporting_indices_by_wall,
        )
        rmse_m, p90_error_m, pct_within_2cm, pct_within_5cm = _compute_residual_stats(residuals)
        qa_status: Literal["PASS", "REVIEW_REQUIRED"] = (
            "REVIEW_REQUIRED"
            if (
                residuals.size == 0
                or pct_within_2cm < cfg.pass_within_2cm_pct
                or wall.thickness_source == "inferred_default"
            )
            else "PASS"
        )
        wall.qa_pct_within_2cm = pct_within_2cm
        wall.qa_status = qa_status
        metrics.append(
            QAElementMetrics(
                element_id=wall.wall_id,
                element_type="wall",
                rmse_m=rmse_m,
                p90_error_m=p90_error_m,
                pct_within_2cm=pct_within_2cm,
                pct_within_5cm=pct_within_5cm,
                qa_status=qa_status,
            )
        )
        if residuals.size > 0:
            residual_chunks.append(residuals)

    for door in doors:
        host_wall = wall_by_id.get(door.host_wall_id)
        residuals = _door_residuals(
            xyz=xyz,
            labels=labels,
            normals=normals,
            door=door,
            host_wall=host_wall,
        )
        rmse_m, p90_error_m, pct_within_2cm, pct_within_5cm = _compute_residual_stats(residuals)
        qa_status = (
            "REVIEW_REQUIRED"
            if (residuals.size == 0 or pct_within_2cm < cfg.pass_within_2cm_pct)
            else "PASS"
        )
        door.qa_status = qa_status
        metrics.append(
            QAElementMetrics(
                element_id=door.door_id,
                element_type="door",
                rmse_m=rmse_m,
                p90_error_m=p90_error_m,
                pct_within_2cm=pct_within_2cm,
                pct_within_5cm=pct_within_5cm,
                qa_status=qa_status,
            )
        )
        if residuals.size > 0:
            residual_chunks.append(residuals)

    if residual_chunks:
        all_residuals = np.concatenate(residual_chunks)
        overall_rmse_m = float(np.sqrt(np.mean(all_residuals**2)))
        pass_within_2cm_pct = float(np.mean(all_residuals <= 0.02) * 100.0)
    else:
        overall_rmse_m = 0.0
        pass_within_2cm_pct = 0.0

    total_elements = len(metrics)
    flagged_element_ids = [m.element_id for m in metrics if m.qa_status == "REVIEW_REQUIRED"]
    review_required_elements = len(flagged_element_ids)
    passed_elements = total_elements - review_required_elements

    report = QAReport(
        project_id=project_id,
        pass_within_2cm_pct=pass_within_2cm_pct,
        total_elements=total_elements,
        passed_elements=passed_elements,
        review_required_elements=review_required_elements,
        overall_rmse_m=overall_rmse_m,
        metrics=metrics,
        flagged_element_ids=flagged_element_ids,
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
