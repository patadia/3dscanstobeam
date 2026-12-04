"""Stage 6: FastAPI async service exposing the Scan-to-BIM pipeline over HTTP.

Endpoints
---------
POST /projects/{project_id}/upload
    Upload an .e57 file; returns 202 Accepted and starts the pipeline in a
    background thread.  Idempotent: re-uploading for the same project_id
    overwrites the previous job and re-runs the pipeline.

GET  /projects/{project_id}/status
    Returns the current job status as JSON:
        {"project_id": "...", "status": "pending|running|done|failed",
         "message": "..."}

GET  /projects/{project_id}/bim-payload
    Returns the full RevitBIMPayload JSON once the job is done (404 while
    pending/running, 422 if the job failed).
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.responses import JSONResponse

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
from scan2bim.schemas import (
    DoorElement,
    StoreyModel,
    WallElement,
)
from scan2bim.semantics.label_transfer import export_classified_laz, transfer_labels_to_branch_b
from scan2bim.semantics.s3dis_infer import infer_s3dis_tiled

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Scan-to-BIM API",
    description="Convert indoor laser scans (.e57) to BIM elements (IFC4, DXF, Revit JSON).",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# In-memory job registry  {project_id: JobRecord}
# ---------------------------------------------------------------------------
_lock = threading.Lock()

JobRecord = dict[str, Any]  # keys: status, message, out_dir, payload_path


def _job(project_id: str) -> JobRecord | None:
    with _lock:
        return _JOBS.get(project_id)


def _set_job(project_id: str, record: JobRecord) -> None:
    with _lock:
        _JOBS[project_id] = record


_JOBS: dict[str, JobRecord] = {}

# ---------------------------------------------------------------------------
# Pipeline runner (called in a background thread)
# ---------------------------------------------------------------------------


def _run_pipeline(project_id: str, e57_path: Path, out_dir: Path) -> None:
    """Execute the full Scan-to-BIM pipeline and store outputs in *out_dir*."""
    _set_job(project_id, {"status": "running", "message": "Loading E57…", "out_dir": str(out_dir)})
    try:
        cfg = load_config()

        # Stage 1a – ingest
        logger.info("[%s] Stage 1a: loading E57 from %s", project_id, e57_path)
        ingested = load_e57(str(e57_path), cfg=cfg.ingest)
        save_shift_metadata(ingested.shift_metadata, out_dir / "shift_metadata.json")

        # Stage 1b – dual-branch preprocessing
        _set_job(
            project_id,
            {"status": "running", "message": "Preprocessing…", "out_dir": str(out_dir)},
        )
        logger.info("[%s] Stage 1b: dual-branch preprocessing", project_id)
        dual = build_dual_branches(
            ingested.cloud,
            ingested.poses,
            ingested.shift_metadata.global_shift_float64,
            cfg=cfg.preprocess,
        )

        # Stage 2 – semantic segmentation
        _set_job(
            project_id,
            {"status": "running", "message": "Running S3DIS inference…", "out_dir": str(out_dir)},
        )
        logger.info("[%s] Stage 2: S3DIS tiled inference", project_id)
        infer_result = infer_s3dis_tiled(dual.branch_a, cfg=cfg.semantics)

        # Stage 2b – label transfer to Branch B + LAZ export
        laz_path = out_dir / "classified.laz"
        logger.info("[%s] Stage 2b: label transfer to Branch B", project_id)
        label_result = transfer_labels_to_branch_b(infer_result.branch_a, dual.branch_b)
        export_classified_laz(label_result.branch_b, laz_path, ingested.shift_metadata)

        # Stage 3 – storey detection
        _set_job(
            project_id,
            {"status": "running", "message": "Detecting storeys…", "out_dir": str(out_dir)},
        )
        logger.info("[%s] Stage 3: storey detection", project_id)
        storey_result = detect_storeys(label_result.branch_b, cfg=cfg.geometry)
        storeys: list[StoreyModel] = storey_result.storeys

        # Stage 3b–4 – per-storey wall extraction + corner snapping
        _set_job(
            project_id,
            {"status": "running", "message": "Extracting walls…", "out_dir": str(out_dir)},
        )
        all_walls: list[WallElement] = []
        for storey in storeys:
            trimmed_indices = trim_storey_slab_bands(
                label_result.branch_b, storey, slab_trim_m=cfg.geometry.slab_trim_m
            )
            wall_candidates = extract_walls_for_storey(
                label_result.branch_b, storey, trimmed_indices=trimmed_indices, cfg=cfg.geometry
            )
            snap_result = build_corner_graph_and_snap(wall_candidates, storey, cfg=cfg.geometry)
            all_walls.extend(snap_result.walls)

        # Stage 4b – door detection
        _set_job(
            project_id,
            {"status": "running", "message": "Detecting doors…", "out_dir": str(out_dir)},
        )
        logger.info("[%s] Stage 4b: door detection (%d walls)", project_id, len(all_walls))
        all_doors: list[DoorElement] = detect_doors(
            label_result.branch_b, all_walls, storeys, cfg=cfg.openings
        )

        # Stage 5a – QA
        _set_job(
            project_id,
            {"status": "running", "message": "Running QA…", "out_dir": str(out_dir)},
        )
        logger.info("[%s] Stage 5a: fit QA", project_id)
        qa_report = evaluate_fit_qa(
            label_result.branch_b, all_walls, all_doors, cfg=cfg.qa, project_id=project_id
        )
        qa_path = out_dir / "qa_report.json"
        qa_path.write_text(qa_report.model_dump_json(indent=2), encoding="utf-8")

        # Stage 5b–d – exports
        _set_job(
            project_id,
            {"status": "running", "message": "Exporting…", "out_dir": str(out_dir)},
        )
        logger.info("[%s] Stage 5b-d: exporting IFC/DXF/JSON", project_id)
        export_ifc4(
            storeys,
            all_walls,
            all_doors,
            ingested.shift_metadata,
            out_path=out_dir / "output.ifc",
            coordinate_mode="local_shifted",
        )
        export_dxf(
            all_walls,
            all_doors,
            ingested.shift_metadata,
            out_path=out_dir / "output.dxf",
            coordinate_mode="local_shifted",
        )
        payload = build_revit_payload(
            project_id=project_id,
            storeys=storeys,
            walls=all_walls,
            doors=all_doors,
            shift_metadata=ingested.shift_metadata,
            coordinate_mode="local_shifted",
        )
        payload_path = out_dir / "revit_bim_payload.json"
        export_revit_json(payload, payload_path)

        logger.info(
            "[%s] Pipeline complete: %d walls, %d doors, QA pass=%.1f%%",
            project_id,
            len(all_walls),
            len(all_doors),
            qa_report.pass_within_2cm_pct,
        )
        _set_job(
            project_id,
            {
                "status": "done",
                "message": (
                    f"Complete: {len(all_walls)} walls, {len(all_doors)} doors, "
                    f"QA pass {qa_report.pass_within_2cm_pct:.1f}%"
                ),
                "out_dir": str(out_dir),
                "payload_path": str(payload_path),
            },
        )

    except Exception as exc:  # noqa: BLE001
        logger.exception("[%s] Pipeline failed", project_id)
        _set_job(
            project_id,
            {"status": "failed", "message": str(exc), "out_dir": str(out_dir)},
        )


# ---------------------------------------------------------------------------
# Endpoints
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
) -> JSONResponse:
    """Accept an *.e57* multipart upload, save it to a temp directory, and
    launch the full Scan-to-BIM pipeline in a background thread."""
    if not file.filename or not file.filename.lower().endswith(".e57"):
        raise HTTPException(status_code=400, detail="Only .e57 files are accepted.")

    out_dir = Path(tempfile.mkdtemp(prefix=f"scan2bim_{project_id}_"))
    e57_path = out_dir / "input.e57"

    # Stream file to disk
    with e57_path.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)

    _set_job(project_id, {"status": "pending", "message": "Queued", "out_dir": str(out_dir)})
    background_tasks.add_task(_run_pipeline, project_id, e57_path, out_dir)

    return JSONResponse(
        status_code=202,
        content={"project_id": project_id, "status": "pending", "out_dir": str(out_dir)},
    )


@app.get(
    "/projects/{project_id}/status",
    summary="Poll pipeline job status",
)
async def get_status(project_id: str) -> JSONResponse:
    """Return current job status (pending | running | done | failed)."""
    job = _job(project_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"No job found for project '{project_id}'.")
    return JSONResponse(
        content={
            "project_id": project_id,
            "status": job["status"],
            "message": job.get("message", ""),
        }
    )


@app.get(
    "/projects/{project_id}/bim-payload",
    summary="Retrieve the Revit BIM JSON payload",
)
async def get_bim_payload(project_id: str) -> JSONResponse:
    """Return the ``revit_bim_payload.json`` produced by the pipeline.

    * 404 – project not found or pipeline not yet started
    * 202 – pipeline pending or still running
    * 422 – pipeline failed (error message in ``detail``)
    * 200 – pipeline complete; body is the full RevitBIMPayload JSON
    """
    job = _job(project_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"No job found for project '{project_id}'.")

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
        raise HTTPException(status_code=422, detail=f"Pipeline failed: {job.get('message', '')}")

    # done
    payload_path = job.get("payload_path")
    if not payload_path or not Path(payload_path).exists():
        raise HTTPException(status_code=500, detail="BIM payload file not found on disk.")

    payload_data = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    return JSONResponse(content=payload_data)
