"""Shared end-to-end Scan-to-BIM pipeline runner for CLI and FastAPI."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from scan2bim.config import load_config
from scan2bim.export.dxf_exporter import export_dxf
from scan2bim.export.ifc_exporter import export_ifc4
from scan2bim.export.revit_json import build_revit_payload, export_revit_json
from scan2bim.geometry.corner_graph import build_corner_graph_and_snap
from scan2bim.geometry.storey_detector import detect_storeys, trim_storey_slab_bands
from scan2bim.geometry.wall_extractor import extract_walls_for_storey
from scan2bim.ingest.e57_loader import load_e57, save_shift_metadata
from scan2bim.openings.door_detector import detect_doors
from scan2bim.preprocess.dual_branch import build_dual_branches
from scan2bim.qa.fit_checker import evaluate_fit_qa
from scan2bim.schemas import DoorElement, WallElement
from scan2bim.semantics.label_transfer import export_classified_laz, transfer_labels_to_branch_b
from scan2bim.semantics.s3dis_infer import infer_s3dis_tiled

logger = logging.getLogger(__name__)


def run_scan2bim_pipeline(
    e57_path: str | Path,
    out_dir: str | Path,
    project_id: str = "SCAN2BIM-001",
    config_path: str | Path | None = None,
    coordinate_mode: Literal["local_shifted", "world_restored"] = "local_shifted",
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute Stages 1a-5d of the Scan-to-BIM pipeline and write all outputs."""
    def _notify(msg: str) -> None:
        if progress_callback is not None:
            progress_callback(msg)

    e57_path = Path(e57_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(config_path)
    t0 = time.perf_counter()

    # Stage 1a: E57 ingestion & float64 global shift
    _notify("Loading E57...")
    logger.info("[%s] Stage 1a  Loading E57: %s", project_id, e57_path)
    ingested = load_e57(str(e57_path), cfg=cfg.ingest)
    shift_path = save_shift_metadata(ingested.shift_metadata, out_dir / "shift_metadata.json")
    logger.info(
        "[%s]           %d points loaded; global shift %s -> %s",
        project_id,
        len(ingested.cloud.xyz),
        ingested.shift_metadata.global_shift_float64,
        shift_path.name,
    )

    # Stage 1b: Dual-branch preprocessing
    _notify("Preprocessing dual-branch point clouds...")
    logger.info(
        "[%s] Stage 1b  Dual-branch preprocessing (Branch A %.3f m / Branch B %.3f m)",
        project_id,
        cfg.preprocess.branch_a_voxel_m,
        cfg.preprocess.branch_b_voxel_m,
    )
    dual = build_dual_branches(
        ingested.cloud,
        ingested.poses,
        ingested.shift_metadata.global_shift_float64,
        cfg=cfg.preprocess,
    )
    logger.info(
        "[%s]           Branch A %d pts | Branch B %d pts",
        project_id,
        len(dual.branch_a.xyz),
        len(dual.branch_b.xyz),
    )

    # Stage 2a: S3DIS tiled inference
    _notify("Running S3DIS semantic inference...")
    logger.info(
        "[%s] Stage 2a  S3DIS tiled inference (tile %.1f m)",
        project_id,
        cfg.semantics.tile_size_m,
    )
    infer_result = infer_s3dis_tiled(dual.branch_a, cfg=cfg.semantics)
    logger.info(
        "[%s]           backend=%s checkpoint=%s device=%s tiles=%d",
        project_id,
        infer_result.backend,
        infer_result.checkpoint,
        infer_result.device,
        infer_result.tile_count,
    )

    # Stage 2b: Label transfer to Branch B + LAZ export
    _notify("Transferring labels and exporting LAZ...")
    laz_path = out_dir / "classified.laz"
    logger.info("[%s] Stage 2b  Transferring labels to Branch B -> %s", project_id, laz_path.name)
    label_result = transfer_labels_to_branch_b(infer_result.branch_a, dual.branch_b)
    export_classified_laz(
        label_result.branch_b,
        laz_path,
        ingested.shift_metadata,
        restore_shift=(coordinate_mode == "world_restored"),
    )

    # Stage 3a: Storey detection
    _notify("Detecting storeys...")
    logger.info("[%s] Stage 3a  Detecting storeys", project_id)
    storey_result = detect_storeys(label_result.branch_b, cfg=cfg.geometry)
    storeys = storey_result.storeys
    logger.info("[%s]           %d storey(s) detected", project_id, len(storeys))
    for st in storeys:
        logger.info(
            "[%s]             %s z_floor=%.3f z_ceil=%.3f",
            project_id,
            st.name,
            st.z_floor,
            st.z_ceiling,
        )

    # Stage 3b-4a: Per-storey wall extraction + corner snapping
    _notify("Extracting walls and snapping corners...")
    logger.info("[%s] Stage 3b  Extracting walls + snapping corners", project_id)
    all_walls: list[WallElement] = []
    all_supporting: dict[str, np.ndarray] = {}
    all_polygons: dict[str, Any] = {}
    for storey in storeys:
        trimmed_indices = trim_storey_slab_bands(
            label_result.branch_b,
            storey,
            slab_trim_m=cfg.geometry.slab_trim_m,
        )
        wall_candidates = extract_walls_for_storey(
            label_result.branch_b,
            storey,
            trimmed_indices=trimmed_indices,
            cfg=cfg.geometry,
        )
        snap_result = build_corner_graph_and_snap(wall_candidates, storey, cfg=cfg.geometry)
        all_walls.extend(snap_result.walls)
        all_supporting.update(snap_result.supporting_indices_by_wall)
        all_polygons.update(snap_result.wall_polygons)
        logger.info(
            "[%s]           %s: %d candidates -> %d snapped walls",
            project_id,
            storey.name,
            len(wall_candidates),
            len(snap_result.walls),
        )

    # Stage 4b: Door detection
    _notify("Detecting doors...")
    logger.info("[%s] Stage 4b  Detecting doors on %d wall(s)", project_id, len(all_walls))
    all_doors: list[DoorElement] = detect_doors(
        label_result.branch_b,
        all_walls,
        storeys,
        cfg=cfg.openings,
    )
    logger.info("[%s]           %d door(s) detected", project_id, len(all_doors))

    # Stage 5a: Point-to-surface QA
    _notify("Running QA verification...")
    logger.info("[%s] Stage 5a  Running fit QA", project_id)
    qa_path = out_dir / "qa_report.json"
    qa_report = evaluate_fit_qa(
        label_result.branch_b,
        all_walls,
        all_doors,
        cfg=cfg.qa,
        project_id=project_id,
        supporting_indices_by_wall=all_supporting,
        output_path=qa_path,
    )
    logger.info(
        "[%s]           total=%d passed=%d review=%d RMSE=%.4f m pass_2cm=%.1f%%",
        project_id,
        qa_report.total_elements,
        qa_report.passed_elements,
        qa_report.review_required_elements,
        qa_report.overall_rmse_m,
        qa_report.pass_within_2cm_pct,
    )

    # Stage 5b: IFC4 export
    _notify("Exporting IFC4, DXF, and Revit JSON...")
    ifc_path = out_dir / "output.ifc"
    logger.info("[%s] Stage 5b  Exporting IFC4 -> %s", project_id, ifc_path.name)
    export_ifc4(
        storeys,
        all_walls,
        all_doors,
        ingested.shift_metadata,
        output_path=ifc_path,
        coordinate_mode=coordinate_mode,
        project_name=project_id,
    )

    # Stage 5c: DXF export
    dxf_path = out_dir / "output.dxf"
    logger.info("[%s] Stage 5c  Exporting DXF -> %s", project_id, dxf_path.name)
    export_dxf(
        all_walls,
        all_doors,
        ingested.shift_metadata,
        output_path=dxf_path,
        wall_polygons=all_polygons,
        coordinate_mode=coordinate_mode,
    )

    # Stage 5d: Revit BIM JSON payload
    payload = build_revit_payload(
        project_id=project_id,
        storeys=storeys,
        walls=all_walls,
        doors=all_doors,
        shift_metadata=ingested.shift_metadata,
        coordinate_mode=coordinate_mode,
    )
    revit_path = out_dir / "revit_bim_payload.json"
    export_revit_json(payload, revit_path)
    logger.info("[%s] Stage 5d  Revit JSON -> %s", project_id, revit_path.name)

    elapsed = time.perf_counter() - t0
    return {
        "project_id": project_id,
        "elapsed_s": round(elapsed, 2),
        "point_count_raw": int(len(ingested.cloud.xyz)),
        "branch_a_points": int(len(dual.branch_a.xyz)),
        "branch_b_points": int(len(dual.branch_b.xyz)),
        "semantics_backend": infer_result.backend,
        "semantics_device": infer_result.device,
        "storeys": len(storeys),
        "walls": len(all_walls),
        "doors": len(all_doors),
        "qa_pass_pct": round(qa_report.pass_within_2cm_pct, 2),
        "qa_overall_rmse_m": round(qa_report.overall_rmse_m, 6),
        "qa_passed_elements": qa_report.passed_elements,
        "qa_review_required_elements": qa_report.review_required_elements,
        "outputs": {
            "shift_metadata": str(shift_path),
            "classified_laz": str(laz_path),
            "ifc4": str(ifc_path),
            "dxf": str(dxf_path),
            "revit_json": str(revit_path),
            "qa_report": str(qa_path),
        },
    }
