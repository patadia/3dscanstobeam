"""Stage 6: FastAPI async service and interactive Scan2BIM Segmentation Lab web app.

Endpoints
---------
GET  /
    Serve interactive 3D/2D multi-model Scan2BIM comparison webpage.
GET  /api/models
    Return all registered segmentation models and availability/cache status.
GET  /api/samples
    List local .e57 files in `sample/` and completed output projects in `outputs/`.
POST /projects/{project_id}/upload
    Upload an .e57 file; returns 202 Accepted and runs pipeline in background.
POST /projects/{project_id}/benchmark
    Run one or multiple models on a local sample path or uploaded .e57 file.
GET  /projects/{project_id}/status
    Poll job status (`pending|running|done|failed`).
GET  /projects/{project_id}/bim-payload
    Return RevitBIMPayload JSON (backward compatible; resolves latest/single run).
GET  /projects/{project_id}/comparison
    Return normalized multi-model benchmark comparison JSON.
GET  /projects/{project_id}/runs/{model_id}/preview
    Serve 3D point cloud + 2D/3D BIM geometry preview JSON for interactive UI.
GET  /projects/{project_id}/runs/{model_id}/download/{artifact}
    Download output.ifc, output.dxf, classified.laz, revit_bim_payload.json, qa_report.json.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Annotated, Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from scan2bim.config import load_config
from scan2bim.export.viewer_exporter import build_preview_from_run_dir
from scan2bim.hardware import detect_compute_profile, resolve_adaptive_semantics_plan
from scan2bim.pipeline import run_multi_model_benchmark, run_scan2bim_pipeline
from scan2bim.progress import (
    JobLogCollector,
    ProgressReporter,
    capture_job_logs,
    read_log_tail,
)
from scan2bim.semantics.registry import MODEL_CATALOG, list_models_status, resolve_model_id

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_WEB_DIR = Path(__file__).resolve().parents[1] / "web"

_DOWNLOADABLE_ARTIFACTS: dict[str, str] = {
    "output.ifc": "application/octet-stream",
    "output.dxf": "application/dxf",
    "classified.laz": "application/octet-stream",
    "revit_bim_payload.json": "application/json",
    "qa_report.json": "application/json",
    "pipeline_summary.json": "application/json",
}

app = FastAPI(
    title="Scan-to-BIM Multi-Model API & Web Studio",
    description=(
        "Convert indoor laser scans (.e57) to BIM elements with PTv3, Sonata, Concerto, "
        "S3DIS, and Florent Poux geometric segmentation models."
    ),
    version="2.0.0",
)

if _WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_WEB_DIR)), name="static")

_lock = threading.Lock()
JobRecord = dict[str, Any]
_JOBS: dict[str, JobRecord] = {}


def _validate_slug(value: str, label: str = "identifier") -> str:
    if not value or not re.fullmatch(r"[A-Za-z0-9._-]+", value) or ".." in value:
        raise HTTPException(status_code=400, detail=f"Invalid {label}: {value!r}")
    return value


def _outputs_root() -> Path:
    return _REPO_ROOT / "outputs"


def _sample_root() -> Path:
    return _REPO_ROOT / "sample"


def _job(project_id: str) -> JobRecord | None:
    with _lock:
        return _JOBS.get(project_id)


def _set_job(project_id: str, record: JobRecord) -> None:
    with _lock:
        _JOBS[project_id] = record


def _resolve_project_out_dir(project_id: str) -> Path | None:
    job = _job(project_id)
    if job and job.get("out_dir"):
        candidate = Path(str(job["out_dir"]))
        if candidate.exists():
            return candidate
    disk_dir = _outputs_root() / project_id
    if disk_dir.exists() and disk_dir.is_dir():
        return disk_dir
    return None


def _resolve_model_run_dir(project_id: str, model_id: str) -> Path | None:
    base = _resolve_project_out_dir(project_id)
    if base is None:
        return None
    sub = base / "runs" / model_id
    if sub.exists():
        return sub
    # Direct single-run directory (like legacy outputs/sample_run or upload jobs)
    summary_path = base / "pipeline_summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("model_id", "ptv1_s3dis") == model_id:
                return base
        except Exception:
            pass
    if model_id == "ptv1_s3dis" and (base / "revit_bim_payload.json").exists():
        return base
    return None


def _update_job(project_id: str, **fields: Any) -> None:
    with _lock:
        cur = dict(_JOBS.get(project_id, {}))
        cur.update(fields)
        _JOBS[project_id] = cur


def _make_job_progress_reporter(
    project_id: str,
    collector: JobLogCollector,
    started_at: float,
) -> ProgressReporter:
    """Create a ProgressReporter that updates _JOBS and logs major step milestones."""
    last_logged = {"pct": -5.0, "stage": ""}

    def _sink(pct: float, msg: str, stage: str) -> None:
        _update_job(
            project_id,
            status="running",
            stage=stage or "Running",
            message=msg,
            progress_pct=round(float(pct), 1),
        )
        if (pct - last_logged["pct"] >= 3.0) or (stage != last_logged["stage"]) or pct >= 99.9:
            last_logged["pct"] = pct
            last_logged["stage"] = stage
            elapsed = time.perf_counter() - started_at
            prefix = f"{stage} | " if stage else ""
            collector.append(f"[{pct:5.1f}% | {elapsed:5.1f}s] {prefix}{msg}")

    return ProgressReporter(_sink, default_stage="Pipeline")


def _run_pipeline(
    project_id: str,
    e57_path: Path,
    out_dir: Path,
    *,
    model_id: str | None = None,
    device: str | None = None,
    max_vram_gb: float | None = None,
) -> None:
    """Execute single-model Scan-to-BIM pipeline in background task."""
    existing = _job(project_id) or {}
    collector = existing.get("collector")
    if not isinstance(collector, JobLogCollector):
        collector = JobLogCollector(log_file=out_dir / "process.log")
    started_at = float(existing.get("started_at") or time.perf_counter())

    _update_job(
        project_id,
        status="running",
        stage="Stage 1a: Ingest",
        message="Starting pipeline...",
        progress_pct=1.0,
        out_dir=str(out_dir),
        started_at=started_at,
        collector=collector,
    )
    reporter = _make_job_progress_reporter(project_id, collector, started_at)

    try:
        with capture_job_logs(collector):
            summary = run_scan2bim_pipeline(
                e57_path=e57_path,
                out_dir=out_dir,
                project_id=project_id,
                model_id=model_id,
                device=device,
                max_vram_gb=max_vram_gb,
                progress_callback=reporter,
                capture_logs=False,
            )
        _update_job(
            project_id,
            status="done",
            stage="Complete",
            progress_pct=100.0,
            finished_at=time.perf_counter(),
            message=(
                f"Complete ({summary['model_id']}): {summary['walls']} walls, "
                f"{summary['doors']} doors, QA pass {summary['qa_pass_pct']:.1f}%"
            ),
            out_dir=str(out_dir),
            payload_path=str(summary["outputs"]["revit_json"]),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("[%s] Pipeline failed", project_id)
        collector.append(f"ERROR    Pipeline failed: {exc}")
        _update_job(
            project_id,
            status="failed",
            stage="Failed",
            finished_at=time.perf_counter(),
            message=str(exc),
            out_dir=str(out_dir),
        )


def _run_benchmark_task(
    project_id: str,
    e57_path: Path,
    out_dir: Path,
    model_ids: list[str],
    *,
    device: str | None = None,
    max_vram_gb: float | None = None,
) -> None:
    """Execute multi-model Scan-to-BIM benchmark in background task."""
    existing = _job(project_id) or {}
    collector = existing.get("collector")
    if not isinstance(collector, JobLogCollector):
        collector = JobLogCollector(log_file=out_dir / "process.log")
    started_at = float(existing.get("started_at") or time.perf_counter())

    _update_job(
        project_id,
        status="running",
        stage="Stage 1a: Ingest",
        message=f"Preparing benchmark for {len(model_ids)} model(s)...",
        progress_pct=1.0,
        out_dir=str(out_dir),
        started_at=started_at,
        collector=collector,
    )
    reporter = _make_job_progress_reporter(project_id, collector, started_at)

    try:
        with capture_job_logs(collector):
            comp = run_multi_model_benchmark(
                e57_path=e57_path,
                out_dir=out_dir,
                model_ids=model_ids,
                project_id=project_id,
                device=device,
                max_vram_gb=max_vram_gb,
                progress_callback=reporter,
                capture_logs=False,
            )
        done_runs = [r for r in comp["runs"] if r.get("status") == "done"]
        if not done_runs:
            first_err = next(
                (r.get("error") for r in comp["runs"] if r.get("error")),
                "All selected models failed during benchmark.",
            )
            _update_job(
                project_id,
                status="failed",
                stage="Failed",
                progress_pct=100.0,
                finished_at=time.perf_counter(),
                message=f"All models failed: {first_err}",
                out_dir=str(out_dir),
            )
        else:
            payload_path = str(done_runs[0]["outputs"]["revit_json"])
            _update_job(
                project_id,
                status="done",
                stage="Complete",
                progress_pct=100.0,
                finished_at=time.perf_counter(),
                message=(
                    f"Benchmark complete: {len(done_runs)}/{len(comp['runs'])} model(s) "
                    f"succeeded in {comp['elapsed_s']:.1f}s"
                ),
                out_dir=str(out_dir),
                payload_path=payload_path,
            )
    except Exception as exc:  # noqa: BLE001
        logger.exception("[%s] Benchmark failed", project_id)
        collector.append(f"ERROR    Benchmark failed: {exc}")
        _update_job(
            project_id,
            status="failed",
            stage="Failed",
            finished_at=time.perf_counter(),
            message=str(exc),
            out_dir=str(out_dir),
        )


# ---------------------------------------------------------------------------
# Web & Catalog Endpoints
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def serve_webapp() -> FileResponse:
    """Serve the interactive Scan2BIM Segmentation Lab web application."""
    index_path = _WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI assets not installed.")
    return FileResponse(index_path)


@app.get("/api/system", summary="Inspect detected GPU/CPU hardware & adaptive VRAM plan")
async def get_system_hardware(
    device: str | None = Query(default=None, description="Optional device probe override"),
    max_vram_gb: float | None = Query(default=None, gt=0.0, description="Optional VRAM limit (GB)"),
) -> JSONResponse:
    """Return active GPU/CPU profile and per-model adaptive tiling/point budgets."""
    profile = detect_compute_profile(device)
    cfg = load_config().semantics
    if max_vram_gb is not None:
        cfg = cfg.model_copy(update={"max_vram_gb": float(max_vram_gb)})
    plans: dict[str, Any] = {}
    for mid, spec in MODEL_CATALOG.items():
        plan = resolve_adaptive_semantics_plan(cfg, profile, preset=spec.checkpoint_or_preset)
        plans[mid] = plan.model_dump()
    return JSONResponse(content={"hardware": profile.model_dump(), "plans": plans})


@app.get("/api/models", summary="List registered segmentation models")
async def get_models() -> JSONResponse:
    """Return every supported segmentation model with runtime/cache status."""
    statuses = list_models_status()
    return JSONResponse(content={"models": [st.model_dump() for st in statuses]})


@app.get("/api/samples", summary="List sample .e57 scans and saved output projects")
async def get_samples() -> JSONResponse:
    """List workspace sample scans and previously completed output projects."""
    samples: list[dict[str, Any]] = []
    sroot = _sample_root()
    if sroot.exists():
        for f in sorted(sroot.glob("*.e57")):
            samples.append(
                {
                    "name": f.name,
                    "path": f"sample/{f.name}",
                    "size_mb": round(f.stat().st_size / (1024**2), 2),
                }
            )

    projects: list[dict[str, Any]] = []
    oroot = _outputs_root()
    if oroot.exists():
        for d in sorted(oroot.iterdir()):
            if not d.is_dir():
                continue
            has_comp = (d / "benchmark_comparison.json").exists()
            has_single = (d / "revit_bim_payload.json").exists()
            if has_comp or has_single:
                projects.append(
                    {
                        "project_id": d.name,
                        "mode": "benchmark" if has_comp else "single",
                    }
                )

    return JSONResponse(content={"samples": samples, "projects": projects})


# ---------------------------------------------------------------------------
# Project Pipeline & Benchmark Endpoints
# ---------------------------------------------------------------------------


@app.post(
    "/projects/{project_id}/upload",
    status_code=202,
    summary="Upload an E57 file and start the pipeline",
)
async def upload_e57(
    project_id: str,
    file: UploadFile,
    background_tasks: BackgroundTasks,
    model_id: str | None = Query(default=None, description="Optional segmentation model ID"),
    device: str | None = Query(default=None, description="Device override (auto|cuda|cuda:0|cpu)"),
    max_vram_gb: float | None = Query(default=None, gt=0.0, description="VRAM limit in GB"),
) -> JSONResponse:
    """Accept an *.e57* multipart upload, save it to disk, and run the pipeline asynchronously."""
    _validate_slug(project_id, "project_id")
    if not file.filename or not file.filename.lower().endswith(".e57"):
        raise HTTPException(status_code=400, detail="Only .e57 files are accepted.")

    if model_id is not None:
        try:
            model_id = resolve_model_id(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    out_dir = Path(tempfile.mkdtemp(prefix=f"scan2bim_{project_id}_"))
    e57_path = out_dir / "input.e57"
    with e57_path.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)

    collector = JobLogCollector(log_file=out_dir / "process.log")
    collector.append(f"[  0.0% |   0.0s] Queued uploaded scan ({e57_path.name})")
    _set_job(
        project_id,
        {
            "status": "pending",
            "stage": "Queued",
            "message": "Queued",
            "progress_pct": 0.0,
            "started_at": time.perf_counter(),
            "out_dir": str(out_dir),
            "collector": collector,
        },
    )
    background_tasks.add_task(
        _run_pipeline,
        project_id,
        e57_path,
        out_dir,
        model_id=model_id,
        device=device,
        max_vram_gb=max_vram_gb,
    )

    return JSONResponse(
        status_code=202,
        content={"project_id": project_id, "status": "pending", "out_dir": str(out_dir)},
    )


@app.post(
    "/projects/{project_id}/benchmark",
    status_code=202,
    summary="Benchmark one or more segmentation models on a scan",
)
async def start_benchmark(
    project_id: str,
    background_tasks: BackgroundTasks,
    model_ids: Annotated[str, Form(description="Comma-separated segmentation model IDs")],
    sample_path: Annotated[
        str | None,
        Form(description="Workspace relative sample/*.e57 path"),
    ] = None,
    device: Annotated[str | None, Form()] = None,
    max_vram_gb: Annotated[float | None, Form()] = None,
    file: Annotated[UploadFile | None, File()] = None,
) -> JSONResponse:
    """Start a multi-model benchmark sharing Stage 1a/1b preprocessing across models."""
    _validate_slug(project_id, "project_id")
    if max_vram_gb is not None and max_vram_gb <= 0.0:
        raise HTTPException(status_code=400, detail="max_vram_gb must be > 0.")

    raw_ids = [m.strip() for m in model_ids.split(",") if m.strip()]
    if not raw_ids:
        raise HTTPException(status_code=400, detail="Select at least one model_id.")
    try:
        resolved_ids = [resolve_model_id(mid) for mid in raw_ids]
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    out_dir = _outputs_root() / project_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if file is not None and file.filename:
        if not file.filename.lower().endswith(".e57"):
            raise HTTPException(status_code=400, detail="Only .e57 files are accepted.")
        e57_path = out_dir / "input.e57"
        with e57_path.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
    elif sample_path:
        candidate = (_REPO_ROOT / sample_path).resolve()
        sample_root = _sample_root().resolve()
        if not candidate.is_file() or candidate.suffix.lower() != ".e57":
            raise HTTPException(status_code=404, detail=f"Sample E57 not found: {sample_path}")
        if sample_root not in candidate.parents and candidate.parent != _outputs_root().resolve():
            raise HTTPException(status_code=403, detail="Sample path must reside inside sample/.")
        e57_path = candidate
    else:
        raise HTTPException(status_code=400, detail="Provide either an .e57 upload or sample_path.")

    log_path = out_dir / "process.log"
    if log_path.exists():
        log_path.unlink()
    collector = JobLogCollector(log_file=log_path)
    collector.append(
        f"[  0.0% |   0.0s] Queued {len(resolved_ids)} model(s): {', '.join(resolved_ids)}"
    )
    _set_job(
        project_id,
        {
            "status": "pending",
            "stage": "Queued",
            "message": f"Queued {len(resolved_ids)} model(s)...",
            "progress_pct": 0.0,
            "started_at": time.perf_counter(),
            "out_dir": str(out_dir),
            "collector": collector,
        },
    )
    background_tasks.add_task(
        _run_benchmark_task,
        project_id,
        e57_path,
        out_dir,
        resolved_ids,
        device=device or None,
        max_vram_gb=max_vram_gb,
    )
    return JSONResponse(
        status_code=202,
        content={
            "project_id": project_id,
            "status": "pending",
            "model_ids": resolved_ids,
            "out_dir": str(out_dir),
        },
    )


@app.get("/projects/{project_id}/status", summary="Poll pipeline job status & logs")
async def get_status(
    project_id: str,
    since: int = Query(default=0, ge=0, description="Return process log lines after this index"),
) -> JSONResponse:
    """Return current job status, percentage progress, stage, elapsed seconds, and process logs."""
    _validate_slug(project_id, "project_id")
    job = _job(project_id)
    if job is not None:
        collector = job.get("collector")
        if isinstance(collector, JobLogCollector):
            logs, offset, total_logs = collector.snapshot(since)
        else:
            logs, offset, total_logs = ([], 0, 0)

        started_at = job.get("started_at")
        end_ts = job.get("finished_at") or time.perf_counter()
        elapsed_s = round(max(0.0, float(end_ts) - float(started_at)), 1) if started_at else 0.0
        default_pct = 100.0 if job["status"] == "done" else 0.0
        pct = round(float(job.get("progress_pct", default_pct)), 1)
        return JSONResponse(
            content={
                "project_id": project_id,
                "status": job["status"],
                "stage": job.get("stage", job["status"].capitalize()),
                "message": job.get("message", ""),
                "progress_pct": pct,
                "progress": pct,
                "elapsed_s": elapsed_s,
                "logs": logs,
                "log_offset": offset,
                "total_logs": total_logs,
            }
        )

    out_dir = _outputs_root() / project_id
    has_outputs = (out_dir / "benchmark_comparison.json").exists() or (
        out_dir / "revit_bim_payload.json"
    ).exists()
    if has_outputs:
        saved_logs = read_log_tail(out_dir / "process.log")
        sliced = saved_logs[since:] if since < len(saved_logs) else []
        return JSONResponse(
            content={
                "project_id": project_id,
                "status": "done",
                "stage": "Complete",
                "message": "Loaded from outputs.",
                "progress_pct": 100.0,
                "progress": 100.0,
                "elapsed_s": 0.0,
                "logs": sliced,
                "log_offset": min(since, len(saved_logs)),
                "total_logs": len(saved_logs),
            }
        )
    raise HTTPException(status_code=404, detail=f"No job found for project '{project_id}'.")


@app.get("/projects/{project_id}/logs", summary="Fetch full process logs for a project")
async def get_project_logs(project_id: str) -> JSONResponse:
    """Return available process logs from the active job buffer or persisted process.log."""
    _validate_slug(project_id, "project_id")
    job = _job(project_id)
    if job is not None and isinstance(job.get("collector"), JobLogCollector):
        logs, offset, total_logs = job["collector"].snapshot(0)
        return JSONResponse(
            content={
                "project_id": project_id,
                "status": job["status"],
                "progress_pct": round(float(job.get("progress_pct", 0.0)), 1),
                "logs": logs,
                "log_offset": offset,
                "total_logs": total_logs,
            }
        )

    out_dir = _outputs_root() / project_id
    log_path = out_dir / "process.log"
    if out_dir.exists() and log_path.exists():
        saved = read_log_tail(log_path, max_lines=1000)
        return JSONResponse(
            content={
                "project_id": project_id,
                "status": "done",
                "progress_pct": 100.0,
                "logs": saved,
                "log_offset": 0,
                "total_logs": len(saved),
            }
        )
    raise HTTPException(status_code=404, detail=f"No logs found for project '{project_id}'.")


@app.get("/projects/{project_id}/bim-payload", summary="Retrieve the Revit BIM JSON payload")
async def get_bim_payload(
    project_id: str,
    model_id: str | None = Query(default=None),
) -> JSONResponse:
    """Return `revit_bim_payload.json` for a completed project/model."""
    _validate_slug(project_id, "project_id")
    job = _job(project_id)
    if job is not None:
        status = job["status"]
        if status in ("pending", "running"):
            return JSONResponse(
                status_code=202,
                content={
                    "project_id": project_id,
                    "status": status,
                    "message": job.get("message", ""),
                },
            )
        if status == "failed":
            raise HTTPException(
                status_code=422, detail=f"Pipeline failed: {job.get('message', '')}"
            )

    if model_id is not None:
        rdir = _resolve_model_run_dir(project_id, _validate_slug(model_id, "model_id"))
        if rdir is None or not (rdir / "revit_bim_payload.json").exists():
            raise HTTPException(
                status_code=404, detail=f"BIM payload not found for {project_id}/{model_id}."
            )
        payload_txt = (rdir / "revit_bim_payload.json").read_text(encoding="utf-8")
        return JSONResponse(content=json.loads(payload_txt))

    if job is None:
        disk = _outputs_root() / project_id
        if not disk.exists():
            raise HTTPException(status_code=404, detail=f"No job found for project '{project_id}'.")
        payload_path = disk / "revit_bim_payload.json"
        if not payload_path.exists():
            raise HTTPException(status_code=404, detail=f"No payload found for '{project_id}'.")
        return JSONResponse(content=json.loads(payload_path.read_text(encoding="utf-8")))

    payload_path = job.get("payload_path")
    if not payload_path or not Path(str(payload_path)).exists():
        raise HTTPException(status_code=500, detail="BIM payload file not found on disk.")
    return JSONResponse(content=json.loads(Path(str(payload_path)).read_text(encoding="utf-8")))


@app.get("/projects/{project_id}/comparison", summary="Get multi-model benchmark comparison")
async def get_comparison(project_id: str) -> JSONResponse:
    """Return `benchmark_comparison.json` or build a single-run comparison row from disk."""
    _validate_slug(project_id, "project_id")
    base = _resolve_project_out_dir(project_id)
    if base is None:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")

    comp_path = base / "benchmark_comparison.json"
    if comp_path.exists():
        return JSONResponse(content=json.loads(comp_path.read_text(encoding="utf-8")))

    # Single-run directory fallback (e.g. outputs/sample_run)
    sum_path = base / "pipeline_summary.json"
    if sum_path.exists() or (base / "revit_bim_payload.json").exists():
        summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else {}
        preview_path = build_preview_from_run_dir(base)
        preview = (
            json.loads(preview_path.read_text(encoding="utf-8"))
            if preview_path and preview_path.exists()
            else {}
        )
        qa = preview.get("qa", {})
        tel = preview.get("telemetry", {})
        hist = tel.get("canonical_histogram", {})
        n_a = int(tel.get("point_count_branch_a", 0)) or 1
        row = {
            "project_id": project_id,
            "model_id": summary.get("model_id", preview.get("model_id", "ptv1_s3dis")),
            "model_display_name": summary.get(
                "model_display_name", preview.get("display_name", "Point Transformer v1 (S3DIS)")
            ),
            "model_family": summary.get("model_family", preview.get("family", "classic_dl_s3dis")),
            "taxonomy": summary.get("taxonomy", preview.get("taxonomy", "s3dis_13")),
            "status": "done",
            "elapsed_s": summary.get("elapsed_s", tel.get("elapsed_s", 0.0)),
            "inference_s": summary.get("inference_s", tel.get("inference_s", 0.0)),
            "peak_vram_mb": summary.get("peak_vram_mb", tel.get("peak_vram_mb", 0.0)),
            "mean_confidence": summary.get("mean_confidence", tel.get("mean_confidence", 1.0)),
            "wall_pct": summary.get("wall_pct", round(100.0 * hist.get("wall", 0) / n_a, 2)),
            "floor_pct": summary.get("floor_pct", round(100.0 * hist.get("floor", 0) / n_a, 2)),
            "ceiling_pct": summary.get(
                "ceiling_pct", round(100.0 * hist.get("ceiling", 0) / n_a, 2)
            ),
            "door_pct": summary.get("door_pct", round(100.0 * hist.get("door", 0) / n_a, 2)),
            "clutter_pct": summary.get(
                "clutter_pct", round(100.0 * hist.get("clutter", 0) / n_a, 2)
            ),
            "class_histogram": hist,
            "storeys": summary.get("storeys", len(preview.get("storeys", []))),
            "walls": summary.get("walls", len(preview.get("walls", []))),
            "dual_face_walls": summary.get("dual_face_walls", qa.get("dual_face_walls", 0)),
            "inferred_walls": summary.get("inferred_walls", qa.get("inferred_walls", 0)),
            "doors": summary.get("doors", len(preview.get("doors", []))),
            "qa_pass_pct": summary.get("qa_pass_pct", qa.get("pass_within_2cm_pct", 0.0)),
            "qa_overall_rmse_cm": summary.get(
                "qa_overall_rmse_cm",
                round(float(summary.get("qa_overall_rmse_m", 0.0)) * 100.0, 2)
                or qa.get("overall_rmse_cm", 0.0),
            ),
        }
        return JSONResponse(content={"project_id": project_id, "runs": [row]})

    raise HTTPException(status_code=404, detail=f"No runs found for project '{project_id}'.")


@app.get(
    "/projects/{project_id}/runs/{model_id}/preview",
    summary="Serve 3D point cloud + 2D/3D BIM geometry preview for a model run",
)
async def get_run_preview(project_id: str, model_id: str) -> JSONResponse:
    """Return `viewer_preview.json` (lazily built from LAZ/JSON if missing)."""
    _validate_slug(project_id, "project_id")
    _validate_slug(model_id, "model_id")
    rdir = _resolve_model_run_dir(project_id, model_id)
    if rdir is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {project_id}/{model_id}.")

    preview_path = rdir / "viewer_preview.json"
    if not preview_path.exists():
        built = build_preview_from_run_dir(rdir)
        if built is None or not built.exists():
            raise HTTPException(status_code=404, detail="Preview artifacts unavailable on disk.")
        preview_path = built

    return JSONResponse(content=json.loads(preview_path.read_text(encoding="utf-8")))


@app.get(
    "/projects/{project_id}/runs/{model_id}/download/{artifact}",
    summary="Download BIM/CAD/Point-Cloud artifacts from a model run",
)
async def download_run_artifact(project_id: str, model_id: str, artifact: str) -> FileResponse:
    """Stream IFC4, DXF, LAZ, Revit JSON, or QA report files for a model run."""
    _validate_slug(project_id, "project_id")
    _validate_slug(model_id, "model_id")
    if artifact not in _DOWNLOADABLE_ARTIFACTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported artifact {artifact!r}. Allowed: {sorted(_DOWNLOADABLE_ARTIFACTS)}",
        )
    rdir = _resolve_model_run_dir(project_id, model_id)
    if rdir is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {project_id}/{model_id}.")
    target = rdir / artifact
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Artifact not found: {artifact}")
    return FileResponse(
        path=target,
        media_type=_DOWNLOADABLE_ARTIFACTS[artifact],
        filename=f"{project_id}_{model_id}_{artifact}",
    )
