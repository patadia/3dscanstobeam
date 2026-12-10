"""Shared end-to-end Scan-to-BIM pipeline and multi-model benchmark runner."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from scan2bim.config import PipelineConfig, load_config
from scan2bim.export.dxf_exporter import export_dxf
from scan2bim.export.ifc_exporter import export_ifc4
from scan2bim.export.revit_json import build_revit_payload, export_revit_json
from scan2bim.export.viewer_exporter import export_viewer_preview
from scan2bim.geometry.corner_graph import build_corner_graph_and_snap
from scan2bim.geometry.storey_detector import detect_storeys, trim_storey_slab_bands
from scan2bim.geometry.wall_extractor import extract_walls_for_storey
from scan2bim.hardware import detect_compute_profile, resolve_adaptive_semantics_plan
from scan2bim.ingest.e57_loader import load_e57, save_shift_metadata
from scan2bim.openings.door_detector import detect_doors
from scan2bim.preprocess.dual_branch import build_dual_branches
from scan2bim.progress import JobLogCollector, capture_job_logs, coerce_progress_reporter
from scan2bim.qa.fit_checker import evaluate_fit_qa
from scan2bim.schemas import (
    DoorElement,
    DualBranchResult,
    IngestedScan,
    WallElement,
)
from scan2bim.semantics.label_transfer import export_classified_laz, transfer_labels_to_branch_b
from scan2bim.semantics.registry import get_model_spec, resolve_model_id
from scan2bim.semantics.router import infer_semantics_tiled
from scan2bim.semantics.s3dis_infer import infer_s3dis_tiled

logger = logging.getLogger(__name__)


def _class_share_pct(hist: dict[str, int], total: int, *names: str) -> float:
    if total <= 0:
        return 0.0
    return round(100.0 * sum(hist.get(name, 0) for name in names) / float(total), 2)


def _apply_semantics_overrides(
    cfg: PipelineConfig,
    *,
    max_vram_gb: float | None = None,
    auto_tune_gpu: bool | None = None,
) -> PipelineConfig:
    updates: dict[str, Any] = {}
    if max_vram_gb is not None:
        updates["max_vram_gb"] = float(max_vram_gb)
    if auto_tune_gpu is not None:
        updates["auto_tune_gpu"] = bool(auto_tune_gpu)
    if not updates:
        return cfg
    return cfg.model_copy(update={"semantics": cfg.semantics.model_copy(update=updates)})


def run_scan2bim_pipeline(
    e57_path: str | Path,
    out_dir: str | Path,
    project_id: str = "SCAN2BIM-001",
    config_path: str | Path | None = None,
    coordinate_mode: Literal["local_shifted", "world_restored"] = "local_shifted",
    model_id: str | None = None,
    device: str | None = None,
    max_vram_gb: float | None = None,
    auto_tune_gpu: bool | None = None,
    progress_callback: Any | None = None,
    precomputed_ingest: IngestedScan | None = None,
    precomputed_dual: DualBranchResult | None = None,
    capture_logs: bool = True,
) -> dict[str, Any]:
    """Execute Stages 1a-5d of the Scan-to-BIM pipeline and write all outputs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_collector = (
        JobLogCollector(log_file=out_dir / "process.log") if capture_logs else None
    )
    with capture_job_logs(local_collector):
        return _execute_scan2bim_pipeline(
            e57_path=Path(e57_path),
            out_dir=out_dir,
            project_id=project_id,
            config_path=config_path,
            coordinate_mode=coordinate_mode,
            model_id=model_id,
            device=device,
            max_vram_gb=max_vram_gb,
            auto_tune_gpu=auto_tune_gpu,
            progress_callback=progress_callback,
            precomputed_ingest=precomputed_ingest,
            precomputed_dual=precomputed_dual,
        )


def _execute_scan2bim_pipeline(
    *,
    e57_path: Path,
    out_dir: Path,
    project_id: str,
    config_path: str | Path | None,
    coordinate_mode: Literal["local_shifted", "world_restored"],
    model_id: str | None,
    device: str | None,
    max_vram_gb: float | None,
    auto_tune_gpu: bool | None,
    progress_callback: Any | None,
    precomputed_ingest: IngestedScan | None,
    precomputed_dual: DualBranchResult | None,
) -> dict[str, Any]:
    reporter = coerce_progress_reporter(progress_callback, default_stage="Pipeline")
    standalone = precomputed_ingest is None and precomputed_dual is None
    weights = (
        {
            "s1a": (0.0, 10.0),
            "s1b": (10.0, 22.0),
            "s2a": (22.0, 62.0),
            "s2b": (62.0, 72.0),
            "s3a": (72.0, 76.0),
            "s3b": (76.0, 86.0),
            "s4b": (86.0, 92.0),
            "s5a": (92.0, 95.0),
            "s5b": (95.0, 100.0),
        }
        if standalone
        else {
            "s1a": (0.0, 0.0),
            "s1b": (0.0, 0.0),
            "s2a": (0.0, 52.0),
            "s2b": (52.0, 65.0),
            "s3a": (65.0, 70.0),
            "s3b": (70.0, 83.0),
            "s4b": (83.0, 90.0),
            "s5a": (90.0, 94.0),
            "s5b": (94.0, 100.0),
        }
    )

    cfg = _apply_semantics_overrides(
        load_config(config_path),
        max_vram_gb=max_vram_gb,
        auto_tune_gpu=auto_tune_gpu,
    )
    chosen_model_id = resolve_model_id(model_id or cfg.semantics.model_id)
    spec = get_model_spec(chosen_model_id)
    t0 = time.perf_counter()

    # Stage 1a: E57 ingestion & float64 global shift
    if precomputed_ingest is None:
        reporter.report(
            weights["s1a"][0] + 1.0,
            "Loading E57 & shift metadata...",
            stage="Stage 1a: Ingest",
        )
        logger.info("[%s] Stage 1a  Loading E57: %s", project_id, e57_path)
        ingested = load_e57(str(e57_path), cfg=cfg.ingest)
        reporter.report(
            weights["s1a"][1],
            f"Loaded {len(ingested.cloud.xyz):,} raw points",
            stage="Stage 1a: Ingest",
        )
    else:
        ingested = precomputed_ingest

    shift_path = save_shift_metadata(ingested.shift_metadata, out_dir / "shift_metadata.json")
    logger.info(
        "[%s]           %d points loaded; global shift %s -> %s",
        project_id,
        len(ingested.cloud.xyz),
        ingested.shift_metadata.global_shift_float64,
        shift_path.name,
    )

    # Stage 1b: Dual-branch preprocessing
    if precomputed_dual is None:
        reporter.report(
            weights["s1b"][0] + 1.0,
            "Preprocessing dual-branch point clouds...",
            stage="Stage 1b: Preprocess",
        )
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
        reporter.report(
            weights["s1b"][1],
            f"Prepared Branch A ({len(dual.branch_a.xyz):,}) / B ({len(dual.branch_b.xyz):,})",
            stage="Stage 1b: Preprocess",
        )
    else:
        dual = precomputed_dual

    logger.info(
        "[%s]           Branch A %d pts | Branch B %d pts",
        project_id,
        len(dual.branch_a.xyz),
        len(dual.branch_b.xyz),
    )

    # Stage 2a: Semantic inference via configured model
    hw_profile = detect_compute_profile(device)
    hw_plan = resolve_adaptive_semantics_plan(
        cfg.semantics,
        hw_profile,
        preset=spec.checkpoint_or_preset,
    )
    s2a_rep = reporter.subrange(*weights["s2a"], stage=f"Stage 2a: {spec.display_name}")
    s2a_rep.report(0.0, f"Running {spec.display_name} semantic inference ({hw_plan.notes})...")
    tile_m = (
        hw_plan.ptv3_tile_size_m
        if spec.backend in ("ptv3_foundation", "hybrid_ptv3_superpoint")
        else hw_plan.s3dis_tile_size_m
    )
    logger.info(
        "[%s] Stage 2a  Semantic inference model=%s (device=%s tile=%.1f m, cap=%.2f GB)",
        project_id,
        spec.model_id,
        hw_plan.device_str,
        tile_m,
        hw_plan.vram_cap_gb,
    )
    if chosen_model_id == "ptv1_s3dis":
        infer_result = infer_s3dis_tiled(
            dual.branch_a, cfg=cfg.semantics, device=device, progress_callback=s2a_rep
        )
    else:
        infer_result = infer_semantics_tiled(
            dual.branch_a,
            cfg=cfg.semantics,
            model_id=chosen_model_id,
            branch_b=dual.branch_b,
            device=device,
            progress_callback=s2a_rep,
        )
    s2a_rep.report(100.0, f"[{spec.model_id}] Semantic inference finished")

    logger.info(
        "[%s]           model=%s backend=%s checkpoint=%s device=%s tiles=%d",
        project_id,
        infer_result.model_id,
        infer_result.backend,
        infer_result.checkpoint,
        infer_result.device,
        infer_result.tile_count,
    )

    # Stage 2b: Label transfer to Branch B + LAZ export
    reporter.report(
        weights["s2b"][0] + 1.0,
        f"[{spec.model_id}] Transferring labels and exporting LAZ...",
        stage="Stage 2b: Label Transfer",
    )
    laz_path = out_dir / "classified.laz"
    logger.info("[%s] Stage 2b  Transferring labels to Branch B -> %s", project_id, laz_path.name)
    label_result = transfer_labels_to_branch_b(infer_result.branch_a, dual.branch_b)
    export_classified_laz(
        label_result.branch_b,
        laz_path,
        ingested.shift_metadata,
        restore_shift=(coordinate_mode == "world_restored"),
    )
    reporter.report(
        weights["s2b"][1],
        f"[{spec.model_id}] Exported {laz_path.name}",
        stage="Stage 2b: Label Transfer",
    )

    # Stage 3a: Storey detection
    reporter.report(
        weights["s3a"][0] + 1.0,
        f"[{spec.model_id}] Detecting storeys...",
        stage="Stage 3a: Storeys",
    )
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
    s3b_rep = reporter.subrange(*weights["s3b"], stage="Stage 3b: Walls & Corners")
    s3b_rep.report(0.0, f"[{spec.model_id}] Extracting walls and snapping corners...")
    logger.info("[%s] Stage 3b  Extracting walls + snapping corners", project_id)
    all_walls: list[WallElement] = []
    all_supporting: dict[str, np.ndarray] = {}
    all_polygons: dict[str, Any] = {}
    n_storeys = max(1, len(storeys))
    for st_idx, storey in enumerate(storeys, start=1):
        s3b_rep.report(
            100.0 * ((st_idx - 0.5) / n_storeys),
            f"[{spec.model_id}] Extracting {storey.name} walls ({st_idx}/{n_storeys})...",
        )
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
        s3b_rep.report(
            100.0 * (st_idx / n_storeys),
            f"[{spec.model_id}] {storey.name}: {len(snap_result.walls)} wall(s)",
        )
        logger.info(
            "[%s]           %s: %d candidates -> %d snapped walls",
            project_id,
            storey.name,
            len(wall_candidates),
            len(snap_result.walls),
        )

    # Stage 4b: Door detection
    reporter.report(
        weights["s4b"][0] + 1.0,
        f"[{spec.model_id}] Detecting doors across {len(all_walls)} wall(s)...",
        stage="Stage 4b: Doors",
    )
    logger.info("[%s] Stage 4b  Detecting doors on %d wall(s)", project_id, len(all_walls))
    all_doors: list[DoorElement] = detect_doors(
        label_result.branch_b,
        all_walls,
        storeys,
        cfg=cfg.openings,
    )
    logger.info("[%s]           %d door(s) detected", project_id, len(all_doors))

    # Stage 5a: Point-to-surface QA
    reporter.report(
        weights["s5a"][0] + 1.0,
        f"[{spec.model_id}] Running fit QA checks...",
        stage="Stage 5a: QA",
    )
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
    s5b_rep = reporter.subrange(*weights["s5b"], stage="Stage 5: BIM Exports")
    s5b_rep.report(10.0, f"[{spec.model_id}] Exporting IFC4 model...")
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
        wall_polygons=all_polygons,
        cloud=label_result.branch_b,
    )

    # Stage 5c: DXF export
    s5b_rep.report(45.0, f"[{spec.model_id}] Exporting DXF floor plan...")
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
    s5b_rep.report(75.0, f"[{spec.model_id}] Writing Revit JSON & 3D preview...")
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
    preview_path = export_viewer_preview(
        out_dir / "viewer_preview.json",
        project_id=project_id,
        model_id=spec.model_id,
        display_name=spec.display_name,
        family=spec.family,
        infer_result=infer_result,
        cloud_for_preview=infer_result.branch_a,
        storeys=storeys,
        walls=all_walls,
        doors=all_doors,
        qa_report=qa_report,
        elapsed_s=elapsed,
        raw_point_count=len(ingested.cloud.xyz),
        branch_b_point_count=len(dual.branch_b.xyz),
    )

    probs_a = infer_result.branch_a.semantic_probs
    mean_conf = (
        round(float(np.mean(np.max(probs_a, axis=1))), 4)
        if probs_a is not None and len(probs_a) > 0
        else 1.0
    )
    hist = infer_result.class_histogram
    n_a = int(len(dual.branch_a.xyz))
    dual_walls = sum(1 for w in all_walls if w.thickness_source == "measured_dual_face")

    summary: dict[str, Any] = {
        "project_id": project_id,
        "model_id": spec.model_id,
        "model_display_name": spec.display_name,
        "model_family": spec.family,
        "taxonomy": infer_result.taxonomy,
        "status": "done",
        "elapsed_s": round(elapsed, 2),
        "inference_s": round(float(infer_result.elapsed_s), 2),
        "point_count_raw": int(len(ingested.cloud.xyz)),
        "branch_a_points": n_a,
        "branch_b_points": int(len(dual.branch_b.xyz)),
        "semantics_backend": infer_result.backend,
        "semantics_checkpoint": infer_result.checkpoint,
        "semantics_device": infer_result.device,
        "tile_count": int(infer_result.tile_count),
        "peak_vram_mb": round(float(infer_result.peak_vram_bytes) / (1024**2), 1),
        "mean_confidence": mean_conf,
        "wall_pct": _class_share_pct(hist, n_a, "wall"),
        "floor_pct": _class_share_pct(hist, n_a, "floor"),
        "ceiling_pct": _class_share_pct(hist, n_a, "ceiling"),
        "door_pct": _class_share_pct(hist, n_a, "door"),
        "clutter_pct": _class_share_pct(hist, n_a, "clutter", "chair", "table", "sofa", "bookcase"),
        "class_histogram": hist,
        "storeys": len(storeys),
        "walls": len(all_walls),
        "dual_face_walls": dual_walls,
        "inferred_walls": len(all_walls) - dual_walls,
        "doors": len(all_doors),
        "qa_pass_pct": round(qa_report.pass_within_2cm_pct, 2),
        "qa_overall_rmse_m": round(qa_report.overall_rmse_m, 6),
        "qa_overall_rmse_cm": round(qa_report.overall_rmse_m * 100.0, 2),
        "qa_passed_elements": qa_report.passed_elements,
        "qa_review_required_elements": qa_report.review_required_elements,
        "outputs": {
            "shift_metadata": str(shift_path),
            "classified_laz": str(laz_path),
            "ifc4": str(ifc_path),
            "dxf": str(dxf_path),
            "revit_json": str(revit_path),
            "qa_report": str(qa_path),
            "viewer_preview": str(preview_path),
        },
    }
    summary_path = out_dir / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    s5b_rep.report(100.0, f"[{spec.model_id}] Complete ({elapsed:.1f}s)")
    return summary


def run_multi_model_benchmark(
    e57_path: str | Path,
    out_dir: str | Path,
    model_ids: Sequence[str],
    *,
    project_id: str = "SCAN2BIM-BENCH",
    config_path: str | Path | None = None,
    coordinate_mode: Literal["local_shifted", "world_restored"] = "local_shifted",
    device: str | None = None,
    max_vram_gb: float | None = None,
    auto_tune_gpu: bool | None = None,
    resume: bool = False,
    progress_callback: Any | None = None,
    capture_logs: bool = True,
) -> dict[str, Any]:
    """Run Stages 1a-1b once and benchmark models into `out_dir/runs/<model_id>`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_collector = (
        JobLogCollector(log_file=out_dir / "process.log") if capture_logs else None
    )
    with capture_job_logs(local_collector):
        return _execute_multi_model_benchmark(
            e57_path=Path(e57_path),
            out_dir=out_dir,
            model_ids=model_ids,
            project_id=project_id,
            config_path=config_path,
            coordinate_mode=coordinate_mode,
            device=device,
            max_vram_gb=max_vram_gb,
            auto_tune_gpu=auto_tune_gpu,
            resume=resume,
            progress_callback=progress_callback,
        )


def _execute_multi_model_benchmark(
    *,
    e57_path: Path,
    out_dir: Path,
    model_ids: Sequence[str],
    project_id: str,
    config_path: str | Path | None,
    coordinate_mode: Literal["local_shifted", "world_restored"],
    device: str | None,
    max_vram_gb: float | None,
    auto_tune_gpu: bool | None,
    resume: bool,
    progress_callback: Any | None,
) -> dict[str, Any]:
    reporter = coerce_progress_reporter(progress_callback, default_stage="Benchmark")
    resolved_ids = [resolve_model_id(mid) for mid in model_ids]
    if not resolved_ids:
        raise ValueError("model_ids must contain at least one model.")

    cfg = _apply_semantics_overrides(
        load_config(config_path),
        max_vram_gb=max_vram_gb,
        auto_tune_gpu=auto_tune_gpu,
    )
    hw_profile = detect_compute_profile(device)
    t0 = time.perf_counter()

    cached_by_id: dict[str, dict[str, Any]] = {}
    if resume:
        for mid in resolved_ids:
            existing_sum = out_dir / "runs" / mid / "pipeline_summary.json"
            if existing_sum.exists():
                try:
                    cached = json.loads(existing_sum.read_text(encoding="utf-8"))
                    if cached.get("status") == "done":
                        cached_by_id[mid] = cached
                except Exception:
                    pass

    all_cached = len(cached_by_id) == len(resolved_ids)
    if all_cached:
        reporter.report(90.0, "Reusing cached benchmark outputs...")
        runs = [cached_by_id[mid] for mid in resolved_ids]
        first = runs[0]
        raw_cnt = int(first.get("point_count_raw", 0))
        a_cnt = int(first.get("branch_a_points", 0))
        b_cnt = int(first.get("branch_b_points", 0))
    else:
        reporter.report(2.0, "Loading E57 (shared across models)...", stage="Stage 1a: Ingest")
        logger.info("[%s] Stage 1a  Shared E57 load: %s", project_id, e57_path)
        ingested = load_e57(str(e57_path), cfg=cfg.ingest)
        save_shift_metadata(ingested.shift_metadata, out_dir / "shift_metadata.json")
        reporter.report(
            8.0,
            f"Loaded {len(ingested.cloud.xyz):,} points",
            stage="Stage 1a: Ingest",
        )

        reporter.report(
            10.0,
            "Dual-branch preprocessing (shared across models)...",
            stage="Stage 1b: Preprocess",
        )
        logger.info("[%s] Stage 1b  Shared dual-branch preprocessing", project_id)
        dual = build_dual_branches(
            ingested.cloud,
            ingested.poses,
            ingested.shift_metadata.global_shift_float64,
            cfg=cfg.preprocess,
        )
        raw_cnt = int(len(ingested.cloud.xyz))
        a_cnt = int(len(dual.branch_a.xyz))
        b_cnt = int(len(dual.branch_b.xyz))
        reporter.report(
            18.0,
            f"Prepared Branch A ({a_cnt:,}) & Branch B ({b_cnt:,})",
            stage="Stage 1b: Preprocess",
        )

        runs = []
        n_models = len(resolved_ids)
        for idx, mid in enumerate(resolved_ids, start=1):
            spec = get_model_spec(mid)
            run_dir = out_dir / "runs" / mid
            m_start = 18.0 + 80.0 * ((idx - 1) / n_models)
            m_end = 18.0 + 80.0 * (idx / n_models)
            m_rep = reporter.subrange(
                m_start,
                m_end,
                stage=f"Model {idx}/{n_models}: {spec.display_name}",
            )
            if mid in cached_by_id:
                logger.info("[%s] Reusing completed run for %s", project_id, mid)
                m_rep.report(100.0, f"Reused cached {spec.model_id}")
                runs.append(cached_by_id[mid])
                continue
            m_rep.report(1.0, f"Starting {spec.display_name}...")
            try:
                summary = run_scan2bim_pipeline(
                    e57_path=e57_path,
                    out_dir=run_dir,
                    project_id=project_id,
                    config_path=config_path,
                    coordinate_mode=coordinate_mode,
                    model_id=mid,
                    device=device,
                    max_vram_gb=max_vram_gb,
                    auto_tune_gpu=auto_tune_gpu,
                    progress_callback=m_rep,
                    precomputed_ingest=ingested,
                    precomputed_dual=dual,
                    capture_logs=False,
                )
                runs.append(summary)
            except Exception as exc:
                logger.exception("[%s] Model %s failed during benchmark", project_id, mid)
                m_rep.report(100.0, f"Failed {spec.model_id}: {exc}")
                runs.append(
                    {
                        "project_id": project_id,
                        "model_id": mid,
                        "model_display_name": spec.display_name,
                        "model_family": spec.family,
                        "taxonomy": spec.taxonomy,
                        "status": "failed",
                        "error": str(exc),
                    }
                )

    total_elapsed = time.perf_counter() - t0
    comparison = {
        "schema_version": "1.0",
        "project_id": project_id,
        "e57_file": str(e57_path),
        "elapsed_s": round(total_elapsed, 2),
        "hardware": hw_profile.model_dump(),
        "point_count_raw": raw_cnt,
        "branch_a_points": a_cnt,
        "branch_b_points": b_cnt,
        "runs": runs,
    }
    comp_path = out_dir / "benchmark_comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    reporter.report(
        100.0,
        f"Benchmark finished ({len(runs)} model(s) in {total_elapsed:.1f}s)",
        stage="Complete",
    )
    return comparison
