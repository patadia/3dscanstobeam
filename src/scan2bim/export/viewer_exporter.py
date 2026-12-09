"""Lightweight WebGL/SVG viewer preview exporter for single and benchmark Scan-to-BIM runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import laspy
import numpy as np

from scan2bim.qa.fit_checker import QAReport
from scan2bim.schemas import (
    DoorElement,
    PointCloudBatch,
    RevitBIMPayload,
    StoreyModel,
    WallElement,
)
from scan2bim.semantics.common import compute_class_histogram
from scan2bim.semantics.s3dis_infer import InferenceResult
from scan2bim.semantics.taxonomy import (
    CANONICAL_CLASS_NAMES,
    S3DIS_CLASSES,
)


def _stratified_sample_indices(
    labels: np.ndarray,
    max_points: int,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Subsample up to `max_points` indices while preserving rare architectural classes."""
    n_pts = len(labels)
    if n_pts <= max_points:
        return np.arange(n_pts, dtype=np.int64)

    rng = np.random.default_rng(seed)
    # Give priority minimum quotas to architectural opening/structure classes
    priority_classes = (0, 1, 2, 3, 4, 5, 6)
    chosen: list[np.ndarray] = []
    chosen_mask = np.zeros(n_pts, dtype=bool)
    min_quota = max(250, max_points // 25)

    for cid in priority_classes:
        idx = np.flatnonzero(labels == cid)
        if len(idx) == 0:
            continue
        take = min(len(idx), min_quota)
        pick = idx if take == len(idx) else rng.choice(idx, size=take, replace=False)
        chosen.append(pick)
        chosen_mask[pick] = True

    already = int(np.count_nonzero(chosen_mask))
    remaining_budget = max(0, max_points - already)
    if remaining_budget > 0:
        pool = np.flatnonzero(~chosen_mask)
        if len(pool) <= remaining_budget:
            chosen.append(pool)
        else:
            chosen.append(rng.choice(pool, size=remaining_budget, replace=False))

    out = np.sort(np.concatenate(chosen).astype(np.int64))
    if len(out) > max_points:
        out = out[:max_points]
    return out


def _serialize_walls_and_doors(
    walls: list[WallElement],
    doors: list[DoorElement],
    qa_report: QAReport,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    qa_map = {m.element_id: m for m in qa_report.metrics}
    wall_rows: list[dict[str, Any]] = []
    for w in walls:
        m = qa_map.get(w.wall_id)
        wall_rows.append(
            {
                "wall_id": w.wall_id,
                "storey_id": w.storey_id,
                "start_xyz": [round(v, 4) for v in w.start_xyz],
                "end_xyz": [round(v, 4) for v in w.end_xyz],
                "height": round(float(w.height), 4),
                "thickness": round(float(w.thickness), 4),
                "thickness_source": w.thickness_source,
                "qa_pct_within_2cm": round(
                    float(m.pct_within_2cm if m else w.qa_pct_within_2cm), 2
                ),
                "rmse_cm": round(float(m.rmse_m * 100.0) if m else 0.0, 2),
                "p90_cm": round(float(m.p90_error_m * 100.0) if m else 0.0, 2),
                "qa_status": w.qa_status,
            }
        )

    door_rows: list[dict[str, Any]] = []
    for d in doors:
        m = qa_map.get(d.door_id)
        door_rows.append(
            {
                "door_id": d.door_id,
                "host_wall_id": d.host_wall_id,
                "family_hint": d.family_hint,
                "insertion_xyz": [round(v, 4) for v in d.insertion_xyz],
                "width": round(float(d.width), 4),
                "height": round(float(d.height), 4),
                "sill_height": round(float(d.sill_height), 4),
                "door_state": d.door_state,
                "confidence": round(float(d.confidence), 3),
                "qa_status": d.qa_status,
                "rmse_cm": round(float(m.rmse_m * 100.0) if m else 0.0, 2),
            }
        )
    return wall_rows, door_rows


def export_viewer_preview(
    output_path: str | Path,
    *,
    project_id: str,
    model_id: str,
    display_name: str,
    family: str,
    infer_result: InferenceResult,
    cloud_for_preview: PointCloudBatch,
    storeys: list[StoreyModel],
    walls: list[WallElement],
    doors: list[DoorElement],
    qa_report: QAReport,
    elapsed_s: float,
    raw_point_count: int,
    branch_b_point_count: int,
    max_points: int = 65_000,
) -> Path:
    """Export compact JSON preview payload with subsampled points, labels, and BIM overlays."""
    xyz = np.asarray(cloud_for_preview.xyz, dtype=np.float64)
    rgb = np.asarray(cloud_for_preview.rgb, dtype=np.float32)
    n_pts = len(xyz)

    canon_labels = (
        np.asarray(cloud_for_preview.semantic_labels, dtype=np.int32)
        if cloud_for_preview.semantic_labels is not None
        else np.full(n_pts, 12, dtype=np.int32)
    )
    probs = cloud_for_preview.semantic_probs
    if probs is not None and len(probs) == n_pts:
        confs = np.max(np.asarray(probs, dtype=np.float32), axis=1)
    else:
        confs = np.ones(n_pts, dtype=np.float32)

    raw_labels_full = (
        np.asarray(infer_result.raw_labels, dtype=np.int32)
        if infer_result.raw_labels is not None and len(infer_result.raw_labels) == n_pts
        else canon_labels
    )
    raw_names = infer_result.raw_class_names or list(CANONICAL_CLASS_NAMES)

    sample_idx = _stratified_sample_indices(canon_labels, max_points=max_points)
    s_xyz = xyz[sample_idx]
    s_rgb = np.clip(np.round(rgb[sample_idx] * 255.0), 0, 255).astype(np.uint8)
    s_canon = canon_labels[sample_idx].astype(np.uint8)
    s_raw = raw_labels_full[sample_idx].astype(np.uint8)
    s_conf = np.clip(np.round(confs[sample_idx] * 255.0), 0, 255).astype(np.uint8)

    b_min = xyz.min(axis=0).tolist() if n_pts > 0 else [0.0, 0.0, 0.0]
    b_max = xyz.max(axis=0).tolist() if n_pts > 0 else [0.0, 0.0, 0.0]
    center = [0.5 * (b_min[i] + b_max[i]) for i in range(3)]

    wall_rows, door_rows = _serialize_walls_and_doors(walls, doors, qa_report)
    canon_hist = infer_result.class_histogram or compute_class_histogram(canon_labels)
    raw_hist = compute_class_histogram(raw_labels_full, raw_names)

    dual_count = sum(1 for w in walls if w.thickness_source == "measured_dual_face")

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "project_id": project_id,
        "model_id": model_id,
        "display_name": display_name,
        "family": family,
        "backend": infer_result.backend,
        "checkpoint": infer_result.checkpoint,
        "taxonomy": infer_result.taxonomy,
        "canonical_class_names": list(CANONICAL_CLASS_NAMES),
        "raw_class_names": list(raw_names),
        "bounds": {
            "min": [round(float(v), 4) for v in b_min],
            "max": [round(float(v), 4) for v in b_max],
            "center": [round(float(v), 4) for v in center],
        },
        "telemetry": {
            "elapsed_s": round(float(elapsed_s), 2),
            "inference_s": round(float(infer_result.elapsed_s), 2),
            "peak_vram_mb": round(float(infer_result.peak_vram_bytes) / (1024**2), 1),
            "device": infer_result.device,
            "tile_count": int(infer_result.tile_count),
            "mean_confidence": round(float(np.mean(confs)) if n_pts > 0 else 0.0, 4),
            "point_count_raw": int(raw_point_count),
            "point_count_branch_a": int(n_pts),
            "point_count_branch_b": int(branch_b_point_count),
            "canonical_histogram": canon_hist,
            "raw_histogram": raw_hist,
            "extra": infer_result.extra,
        },
        "qa": {
            "pass_within_2cm_pct": round(float(qa_report.pass_within_2cm_pct), 2),
            "overall_rmse_cm": round(float(qa_report.overall_rmse_m * 100.0), 2),
            "total_elements": int(qa_report.total_elements),
            "passed_elements": int(qa_report.passed_elements),
            "review_required_elements": int(qa_report.review_required_elements),
            "dual_face_walls": int(dual_count),
            "inferred_walls": int(len(walls) - dual_count),
        },
        "points": {
            "count": int(len(sample_idx)),
            "xyz": np.round(s_xyz, 3).ravel().tolist(),
            "rgb": s_rgb.ravel().tolist(),
            "canonical_label": s_canon.tolist(),
            "raw_label": s_raw.tolist(),
            "confidence": s_conf.tolist(),
        },
        "storeys": [st.model_dump() for st in storeys],
        "walls": wall_rows,
        "doors": door_rows,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return out


def build_preview_from_run_dir(
    run_dir: str | Path,
    *,
    max_points: int = 65_000,
) -> Path | None:
    """Build viewer_preview.json retroactively for an existing completed run directory."""
    rdir = Path(run_dir)
    preview_path = rdir / "viewer_preview.json"
    if preview_path.exists():
        return preview_path

    laz_path = rdir / "classified.laz"
    revit_path = rdir / "revit_bim_payload.json"
    qa_path = rdir / "qa_report.json"
    if not (laz_path.exists() and revit_path.exists() and qa_path.exists()):
        return None

    summary: dict[str, Any] = {}
    sum_path = rdir / "pipeline_summary.json"
    if sum_path.exists():
        summary = json.loads(sum_path.read_text(encoding="utf-8"))

    revit_payload = RevitBIMPayload.model_validate_json(revit_path.read_text(encoding="utf-8"))
    qa_report = QAReport.model_validate_json(qa_path.read_text(encoding="utf-8"))

    las = laspy.read(str(laz_path))
    xyz = np.column_stack((np.asarray(las.x), np.asarray(las.y), np.asarray(las.z))).astype(
        np.float64
    )
    if revit_payload.coordinate_mode == "world_restored":
        xyz -= np.asarray(revit_payload.global_shift_float64, dtype=np.float64)[None, :]

    n_pts = len(xyz)
    if hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
        rgb = (
            np.column_stack((np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)))
            .astype(np.float32)
            / 65535.0
        )
    else:
        rgb = np.full((n_pts, 3), 0.5, dtype=np.float32)

    labels = np.asarray(las.classification, dtype=np.int32)
    labels = np.where((labels >= 0) & (labels < 13), labels, 12).astype(np.int32)

    sample_idx = _stratified_sample_indices(labels, max_points=max_points)
    s_xyz = xyz[sample_idx]
    s_rgb = np.clip(np.round(rgb[sample_idx] * 255.0), 0, 255).astype(np.uint8)
    s_canon = labels[sample_idx].astype(np.uint8)

    b_min = xyz.min(axis=0).tolist() if n_pts > 0 else [0.0, 0.0, 0.0]
    b_max = xyz.max(axis=0).tolist() if n_pts > 0 else [0.0, 0.0, 0.0]
    center = [0.5 * (b_min[i] + b_max[i]) for i in range(3)]
    wall_rows, door_rows = _serialize_walls_and_doors(
        revit_payload.walls, revit_payload.doors, qa_report
    )
    dual_count = sum(1 for w in revit_payload.walls if w.thickness_source == "measured_dual_face")
    canon_hist = compute_class_histogram(labels)

    model_id = str(summary.get("model_id", "ptv1_s3dis"))
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "project_id": revit_payload.project_id,
        "model_id": model_id,
        "display_name": str(summary.get("model_display_name", "Point Transformer v1 (S3DIS)")),
        "family": str(summary.get("model_family", "classic_dl_s3dis")),
        "backend": str(summary.get("semantics_backend", "pure_pytorch_point_transformer")),
        "checkpoint": str(
            summary.get("semantics_checkpoint", "point-transformer.s3dis-area5.open3d")
        ),
        "taxonomy": str(summary.get("taxonomy", "s3dis_13")),
        "canonical_class_names": list(CANONICAL_CLASS_NAMES),
        "raw_class_names": [S3DIS_CLASSES[i] for i in range(13)],
        "bounds": {
            "min": [round(float(v), 4) for v in b_min],
            "max": [round(float(v), 4) for v in b_max],
            "center": [round(float(v), 4) for v in center],
        },
        "telemetry": {
            "elapsed_s": float(summary.get("elapsed_s", 0.0)),
            "inference_s": float(summary.get("inference_s", 0.0)),
            "peak_vram_mb": float(summary.get("peak_vram_mb", 0.0)),
            "device": str(summary.get("semantics_device", "cuda")),
            "tile_count": int(summary.get("tile_count", 0)),
            "mean_confidence": 1.0,
            "point_count_raw": int(summary.get("point_count_raw", n_pts)),
            "point_count_branch_a": int(summary.get("branch_a_points", n_pts)),
            "point_count_branch_b": int(summary.get("branch_b_points", n_pts)),
            "canonical_histogram": canon_hist,
            "raw_histogram": canon_hist,
            "extra": {},
        },
        "qa": {
            "pass_within_2cm_pct": round(float(qa_report.pass_within_2cm_pct), 2),
            "overall_rmse_cm": round(float(qa_report.overall_rmse_m * 100.0), 2),
            "total_elements": int(qa_report.total_elements),
            "passed_elements": int(qa_report.passed_elements),
            "review_required_elements": int(qa_report.review_required_elements),
            "dual_face_walls": int(dual_count),
            "inferred_walls": int(len(revit_payload.walls) - dual_count),
        },
        "points": {
            "count": int(len(sample_idx)),
            "xyz": np.round(s_xyz, 3).ravel().tolist(),
            "rgb": s_rgb.ravel().tolist(),
            "canonical_label": s_canon.tolist(),
            "raw_label": s_canon.tolist(),
            "confidence": [255] * int(len(sample_idx)),
        },
        "storeys": [st.model_dump() for st in revit_payload.storeys],
        "walls": wall_rows,
        "doors": door_rows,
    }
    preview_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return preview_path
