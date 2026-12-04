"""End-to-end Scan-to-BIM CLI pipeline runner.

Usage
-----
    python scripts/run_pipeline.py <e57_path> \\
        [--out-dir <dir>] \\
        [--project-id <id>] \\
        [--config <yaml>] \\
        [--coordinate-mode local_shifted|world_restored]

Outputs written to --out-dir (default: outputs/<project_id>/):
    shift_metadata.json     – float64 global coordinate shift
    classified.laz          – Branch B point cloud with S3DIS labels
    output.ifc              – IFC4 building model
    output.dxf              – 2D CAD floor-plan
    revit_bim_payload.json  – Revit API BIM JSON
    qa_report.json          – point-to-surface QA deviation report

Summary printed to stdout on completion.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Literal

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("scan2bim.cli")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_pipeline",
        description="Scan-to-BIM end-to-end pipeline (E57 → IFC4 / DXF / Revit JSON / QA).",
    )
    p.add_argument("e57", metavar="E57_FILE", help="Path to the input .e57 laser scan.")
    p.add_argument(
        "--out-dir",
        default=None,
        metavar="DIR",
        help="Output directory (default: outputs/<project_id>).",
    )
    p.add_argument(
        "--project-id",
        default="SCAN2BIM-001",
        metavar="ID",
        help="Project identifier used in BIM exports (default: SCAN2BIM-001).",
    )
    p.add_argument(
        "--config",
        default=None,
        metavar="YAML",
        help="Path to pipeline YAML config (default: configs/default.yaml).",
    )
    p.add_argument(
        "--coordinate-mode",
        choices=["local_shifted", "world_restored"],
        default="local_shifted",
        help="Export coordinate system (default: local_shifted).",
    )
    return p.parse_args(argv)


def run_pipeline(
    e57_path: str | Path,
    out_dir: str | Path,
    project_id: str = "SCAN2BIM-001",
    config_path: str | Path | None = None,
    coordinate_mode: Literal["local_shifted", "world_restored"] = "local_shifted",
) -> dict[str, object]:
    """Run the full Scan-to-BIM pipeline and return a summary dict."""
    # Import here so CLI startup is fast and import errors are surfaced clearly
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
    from scan2bim.semantics.label_transfer import export_classified_laz, transfer_labels_to_branch_b
    from scan2bim.semantics.s3dis_infer import infer_s3dis_tiled

    e57_path = Path(e57_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(config_path)
    t0 = time.perf_counter()

    # ── Stage 1a: E57 ingest ─────────────────────────────────────────────────
    logger.info("Stage 1a  Loading E57: %s", e57_path)
    ingested = load_e57(str(e57_path), cfg=cfg.ingest)
    shift_path = save_shift_metadata(ingested.shift_metadata, out_dir / "shift_metadata.json")
    logger.info(
        "          %d points loaded; global shift %s → %s",
        len(ingested.cloud.xyz),
        ingested.shift_metadata.global_shift_float64,
        shift_path.name,
    )

    # ── Stage 1b: Dual-branch preprocessing ──────────────────────────────────
    logger.info("Stage 1b  Dual-branch preprocessing (Branch A %.3f m / Branch B %.3f m voxel)",
                cfg.preprocess.branch_a_voxel_m, cfg.preprocess.branch_b_voxel_m)
    dual = build_dual_branches(
        ingested.cloud,
        ingested.poses,
        ingested.shift_metadata.global_shift_float64,
        cfg=cfg.preprocess,
    )
    logger.info(
        "          Branch A %d pts | Branch B %d pts",
        len(dual.branch_a.xyz),
        len(dual.branch_b.xyz),
    )

    # ── Stage 2a: S3DIS semantic inference ───────────────────────────────────
    logger.info("Stage 2a  S3DIS tiled inference (tile %.1f m)", cfg.semantics.tile_size_m)
    infer_result = infer_s3dis_tiled(dual.branch_a, cfg=cfg.semantics)
    logger.info(
        "          backend=%s  checkpoint=%s  device=%s  tiles=%d",
        infer_result.backend,
        infer_result.checkpoint,
        infer_result.device,
        infer_result.tile_count,
    )

    # ── Stage 2b: Label transfer + LAZ export ────────────────────────────────
    laz_path = out_dir / "classified.laz"
    logger.info("Stage 2b  Transferring labels to Branch B → %s", laz_path.name)
    label_result = transfer_labels_to_branch_b(infer_result.branch_a, dual.branch_b)
    export_classified_laz(label_result.branch_b, laz_path, ingested.shift_metadata)

    # ── Stage 3: Storey detection ─────────────────────────────────────────────
    logger.info("Stage 3   Detecting storeys")
    storey_result = detect_storeys(label_result.branch_b, cfg=cfg.geometry)
    storeys = storey_result.storeys
    logger.info("          %d storey(s) detected", len(storeys))
    for st in storeys:
        logger.info("            %s  z_floor=%.3f  z_ceil=%.3f", st.name, st.z_floor, st.z_ceiling)

    # ── Stage 3b–4a: Per-storey walls + corner snapping ──────────────────────
    logger.info("Stage 3b  Extracting walls + snapping corners")
    all_walls = []
    all_supporting: dict[str, object] = {}
    for storey in storeys:
        trimmed_indices = trim_storey_slab_bands(
            label_result.branch_b, storey, slab_trim_m=cfg.geometry.slab_trim_m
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
        logger.info(
            "          %s: %d candidates → %d snapped walls",
            storey.name,
            len(wall_candidates),
            len(snap_result.walls),
        )

    # ── Stage 4b: Door detection ──────────────────────────────────────────────
    logger.info("Stage 4b  Detecting doors on %d wall(s)", len(all_walls))
    all_doors = detect_doors(label_result.branch_b, all_walls, storeys, cfg=cfg.openings)
    logger.info("          %d door(s) detected", len(all_doors))

    # ── Stage 5a: QA ─────────────────────────────────────────────────────────
    logger.info("Stage 5a  Running fit QA")
    qa_report = evaluate_fit_qa(
        label_result.branch_b,
        all_walls,
        all_doors,
        cfg=cfg.qa,
        project_id=project_id,
        supporting_indices_by_wall=all_supporting,  # type: ignore[arg-type]
    )
    qa_path = out_dir / "qa_report.json"
    qa_path.write_text(qa_report.model_dump_json(indent=2), encoding="utf-8")
    logger.info(
        "          total=%d  passed=%d  review=%d  RMSE=%.4f m  pass_2cm=%.1f%%",
        qa_report.total_elements,
        qa_report.passed_elements,
        qa_report.review_required_elements,
        qa_report.overall_rmse_m,
        qa_report.pass_within_2cm_pct,
    )

    # ── Stage 5b: IFC4 export ─────────────────────────────────────────────────
    ifc_path = out_dir / "output.ifc"
    logger.info("Stage 5b  Exporting IFC4 → %s", ifc_path.name)
    export_ifc4(
        storeys,
        all_walls,
        all_doors,
        ingested.shift_metadata,
        out_path=ifc_path,
        coordinate_mode=coordinate_mode,
    )

    # ── Stage 5c: DXF export ──────────────────────────────────────────────────
    dxf_path = out_dir / "output.dxf"
    logger.info("Stage 5c  Exporting DXF → %s", dxf_path.name)
    export_dxf(
        all_walls,
        all_doors,
        ingested.shift_metadata,
        out_path=dxf_path,
        coordinate_mode=coordinate_mode,
    )

    # ── Stage 5d: Revit BIM JSON ──────────────────────────────────────────────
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
    logger.info("Stage 5d  Revit JSON → %s", revit_path.name)

    elapsed = time.perf_counter() - t0

    summary: dict[str, object] = {
        "project_id": project_id,
        "elapsed_s": round(elapsed, 2),
        "point_count_raw": int(len(ingested.cloud.xyz)),
        "storeys": len(storeys),
        "walls": len(all_walls),
        "doors": len(all_doors),
        "qa_pass_pct": round(qa_report.pass_within_2cm_pct, 2),
        "qa_overall_rmse_m": round(qa_report.overall_rmse_m, 6),
        "outputs": {
            "shift_metadata": str(shift_path),
            "classified_laz": str(laz_path),
            "ifc4": str(ifc_path),
            "dxf": str(dxf_path),
            "revit_json": str(revit_path),
            "qa_report": str(qa_path),
        },
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    e57_path = Path(args.e57)
    if not e57_path.exists():
        logger.error("E57 file not found: %s", e57_path)
        return 1

    out_dir = Path(args.out_dir) if args.out_dir else Path("outputs") / args.project_id

    logger.info("=" * 60)
    logger.info("Scan-to-BIM Pipeline  |  project=%s", args.project_id)
    logger.info("  Input  : %s", e57_path.resolve())
    logger.info("  OutDir : %s", out_dir.resolve())
    logger.info("  Mode   : %s", args.coordinate_mode)
    logger.info("=" * 60)

    summary = run_pipeline(
        e57_path=e57_path,
        out_dir=out_dir,
        project_id=args.project_id,
        config_path=args.config,
        coordinate_mode=args.coordinate_mode,  # type: ignore[arg-type]
    )

    # Print human-readable summary
    print("\n" + "=" * 60)
    print("  SCAN-TO-BIM PIPELINE SUMMARY")
    print("=" * 60)
    print(f"  Project ID     : {summary['project_id']}")
    print(f"  Elapsed        : {summary['elapsed_s']:.1f} s")
    print(f"  Raw points     : {summary['point_count_raw']:,}")
    print(f"  Storeys        : {summary['storeys']}")
    print(f"  Walls          : {summary['walls']}")
    print(f"  Doors          : {summary['doors']}")
    print(f"  QA pass @2 cm  : {summary['qa_pass_pct']:.1f}%")
    print(f"  QA overall RMSE: {summary['qa_overall_rmse_m']*100:.2f} cm")
    print("-" * 60)
    print("  Outputs:")
    for key, path in summary["outputs"].items():  # type: ignore[union-attr]
        exists_mark = "✓" if Path(str(path)).exists() else "✗"
        print(f"    [{exists_mark}] {key:<18} {path}")
    print("=" * 60)

    # Also write summary JSON
    summary_path = Path(str(summary["outputs"]["revit_json"])).parent / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Summary written → %s", summary_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
