"""End-to-end Scan-to-BIM CLI pipeline and multi-model benchmark runner.

Usage
-----
    python scripts/run_pipeline.py <e57_path> \\
        [--model <model_id>] \\
        [--compare-models m1,m2,...] \\
        [--all-models] \\
        [--out-dir <dir>] \\
        [--project-id <id>] \\
        [--config <yaml>] \\
        [--coordinate-mode local_shifted|world_restored]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Literal

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("scan2bim.cli")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_pipeline",
        description="Scan-to-BIM end-to-end pipeline (E57 -> IFC4 / DXF / Revit JSON / QA).",
    )
    p.add_argument("e57", nargs="?", metavar="E57_FILE", help="Path to the input .e57 laser scan.")
    p.add_argument(
        "--list-models",
        action="store_true",
        help="List all registered segmentation models and exit.",
    )
    p.add_argument(
        "--model",
        default=None,
        metavar="MODEL_ID",
        help="Single segmentation model ID (default: configured semantics.model_id).",
    )
    p.add_argument(
        "--compare-models",
        default=None,
        metavar="M1,M2,...",
        help="Comma-separated list of model IDs to benchmark on shared preprocessing.",
    )
    p.add_argument(
        "--all-models",
        action="store_true",
        help="Benchmark all currently available models on this machine.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse already completed per-model runs inside --out-dir/runs/<model_id>.",
    )
    p.add_argument(
        "--device",
        default=None,
        metavar="DEV",
        help="Execution device: auto, cuda, cuda:0, cuda:1, mps, or cpu (default: auto).",
    )
    p.add_argument(
        "--max-vram-gb",
        type=float,
        default=None,
        metavar="GB",
        help="Override CUDA VRAM limit in GB (default: auto-detected from GPU & OS headroom).",
    )
    p.add_argument(
        "--no-auto-gpu",
        action="store_true",
        help="Disable automatic GPU tier scaling and use static config parameters.",
    )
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
    model_id: str | None = None,
    device: str | None = None,
    max_vram_gb: float | None = None,
    auto_tune_gpu: bool | None = None,
) -> dict[str, object]:
    """Run a single-model Scan-to-BIM pipeline and return its summary dict."""
    from scan2bim.pipeline import run_scan2bim_pipeline
    from scan2bim.progress import make_cli_reporter

    return run_scan2bim_pipeline(
        e57_path=e57_path,
        out_dir=out_dir,
        project_id=project_id,
        config_path=config_path,
        coordinate_mode=coordinate_mode,
        model_id=model_id,
        device=device,
        max_vram_gb=max_vram_gb,
        auto_tune_gpu=auto_tune_gpu,
        progress_callback=make_cli_reporter(logger),
    )


def _print_models(device: str | None = None, max_vram_gb: float | None = None) -> None:
    from scan2bim.config import SemanticsConfig
    from scan2bim.hardware import detect_compute_profile, resolve_adaptive_semantics_plan
    from scan2bim.semantics.registry import list_models_status

    profile = detect_compute_profile(device)
    base_cfg = SemanticsConfig(
        max_vram_gb=max_vram_gb if max_vram_gb is not None else "auto",
    )
    print(
        f"\nDetected Hardware: {profile.gpu_name} | device={profile.device_str} "
        f"| tier={profile.vram_tier}"
    )
    if profile.device_type == "cuda":
        cc = profile.compute_capability or (0, 0)
        print(
            f"  VRAM: {profile.free_vram_gb:.2f} GB free / {profile.total_vram_gb:.2f} GB total "
            f"| Recommended cap: {profile.recommended_vram_cap_gb:.2f} GB | SM {cc[0]}.{cc[1]}"
        )

    print("\nRegistered Scan-to-BIM Segmentation Models:")
    print("-" * 88)
    for st in list_models_status():
        s = st.spec
        avail = "ready" if st.available else "missing-pkg"
        cache = "cached" if st.cached else "auto-download"
        plan = resolve_adaptive_semantics_plan(base_cfg, profile, preset=s.checkpoint_or_preset)
        budget_info = (
            f"pts={plan.ptv3_max_points_per_pass:,}, tile={plan.ptv3_tile_size_m:.0f}m"
            if s.backend in ("ptv3_foundation", "hybrid_ptv3_superpoint")
            else (
                f"pts={plan.s3dis_max_points_per_pass:,}, tile={plan.s3dis_tile_size_m:.1f}m"
                if s.backend == "pure_pytorch_s3dis"
                else "CPU geometric"
            )
        )
        print(
            f"  {s.model_id:<26} | {s.family:<22} | {s.taxonomy:<12} "
            f"| {avail} ({cache}) | {budget_info}"
        )
        print(f"      {s.display_name} - {s.reference}")
        if st.reason:
            print(f"      Note: {st.reason}")
    print("-" * 88)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.list_models:
        _print_models(device=args.device, max_vram_gb=args.max_vram_gb)
        return 0

    if not args.e57:
        logger.error("E57_FILE is required unless --list-models is passed.")
        return 1

    e57_path = Path(args.e57)
    if not e57_path.exists():
        logger.error("E57 file not found: %s", e57_path)
        return 1

    out_dir = Path(args.out_dir) if args.out_dir else Path("outputs") / args.project_id

    if args.all_models or args.compare_models:
        from scan2bim.pipeline import run_multi_model_benchmark
        from scan2bim.progress import make_cli_reporter
        from scan2bim.semantics.registry import list_models_status

        if args.all_models:
            model_ids = [st.spec.model_id for st in list_models_status() if st.available]
        else:
            model_ids = [m.strip() for m in str(args.compare_models).split(",") if m.strip()]

        logger.info("=" * 60)
        logger.info("Scan-to-BIM Multi-Model Benchmark | project=%s", args.project_id)
        logger.info("  Input  : %s", e57_path.resolve())
        logger.info("  Models : %s", ", ".join(model_ids))
        logger.info("  OutDir : %s", out_dir.resolve())
        logger.info("=" * 60)

        comparison = run_multi_model_benchmark(
            e57_path=e57_path,
            out_dir=out_dir,
            model_ids=model_ids,
            project_id=args.project_id,
            config_path=args.config,
            coordinate_mode=args.coordinate_mode,  # type: ignore[arg-type]
            device=args.device,
            max_vram_gb=args.max_vram_gb,
            auto_tune_gpu=False if args.no_auto_gpu else None,
            resume=args.resume,
            progress_callback=make_cli_reporter(logger),
        )
        print("\n" + "=" * 80)
        print(
            f"  BENCHMARK COMPARISON ({comparison['project_id']}) | "
            f"{comparison['elapsed_s']:.1f}s"
        )
        print("=" * 80)
        print(
            f"  {'Model ID':<26} {'Status':<8} {'Time(s)':>7} {'Walls':>6} "
            f"{'Doors':>6} {'Pass@2cm':>9} {'RMSE(cm)':>9}"
        )
        print("-" * 80)
        for row in comparison["runs"]:
            if row["status"] == "done":
                print(
                    f"  {row['model_id']:<26} {'ok':<8} {row['elapsed_s']:>7.1f} "
                    f"{row['walls']:>6d} {row['doors']:>6d} "
                    f"{row['qa_pass_pct']:>8.1f}% {row['qa_overall_rmse_cm']:>9.2f}"
                )
            else:
                print(f"  {row['model_id']:<26} {'FAILED':<8}   {row.get('error', '')[:42]}")
        print("=" * 80)
        return 0

    logger.info("=" * 60)
    logger.info(
        "Scan-to-BIM Pipeline  |  project=%s  model=%s",
        args.project_id,
        args.model or "default",
    )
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
        model_id=args.model,
        device=args.device,
        max_vram_gb=args.max_vram_gb,
        auto_tune_gpu=False if args.no_auto_gpu else None,
    )

    print("\n" + "=" * 60)
    print("  SCAN-TO-BIM PIPELINE SUMMARY")
    print("=" * 60)
    print(f"  Project ID     : {summary['project_id']}")
    print(f"  Model          : {summary['model_id']} ({summary['model_family']})")
    print(f"  Elapsed        : {summary['elapsed_s']:.1f} s")
    print(f"  Raw points     : {summary['point_count_raw']:,}")
    print(f"  Storeys        : {summary['storeys']}")
    print(f"  Walls          : {summary['walls']}")
    print(f"  Doors          : {summary['doors']}")
    print(f"  QA pass @2 cm  : {summary['qa_pass_pct']:.1f}%")
    print(f"  QA overall RMSE: {float(summary['qa_overall_rmse_m'])*100:.2f} cm")
    print("-" * 60)
    print("  Outputs:")
    for key, path in summary["outputs"].items():  # type: ignore[union-attr]
        exists_mark = "✓" if Path(str(path)).exists() else "✗"
        print(f"    [{exists_mark}] {key:<18} {path}")
    print("=" * 60)

    summary_path = Path(str(summary["outputs"]["revit_json"])).parent / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Summary written -> %s", summary_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
