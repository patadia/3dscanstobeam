"""Milestone 6 tests: FastAPI async service and end-to-end CLI pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial import cKDTree

from scan2bim.api import main as api_main
from scan2bim.api.main import _JOBS, _lock, app
from scan2bim.progress import ProgressReporter
from scan2bim.schemas import PointCloudBatch, RevitBIMPayload
from scan2bim.semantics.s3dis_infer import NUM_S3DIS_CLASSES, InferenceResult
from tests.e2e.generators import (
    build_door_test_scene,
    build_single_room_scene,
    validate_classified_laz,
    validate_dxf_file,
    validate_ifc4_file,
    validate_qa_report_file,
    validate_revit_payload_file,
    write_synthetic_e57,
)


@pytest.fixture(autouse=True)
def _clear_api_jobs() -> None:
    with _lock:
        _JOBS.clear()
    yield
    with _lock:
        _JOBS.clear()


def test_api_error_and_status_transitions(tmp_path: Path) -> None:
    """Verify 404, 400, 202 (pending/running), and 422 (failed) FastAPI responses."""
    client = TestClient(app)

    # Unknown project -> 404
    assert client.get("/projects/UNKNOWN/status").status_code == 404
    assert client.get("/projects/UNKNOWN/bim-payload").status_code == 404

    # Invalid file extension -> 400
    resp_bad = client.post(
        "/projects/BAD-EXT/upload",
        files={"file": ("scan.txt", b"not-an-e57", "text/plain")},
    )
    assert resp_bad.status_code == 400

    # Pending / running states -> 202 on bim-payload
    with _lock:
        _JOBS["IN-FLIGHT"] = {
            "status": "running",
            "message": "Extracting walls...",
            "out_dir": str(tmp_path),
        }
    r_status = client.get("/projects/IN-FLIGHT/status")
    assert r_status.status_code == 200
    assert r_status.json()["status"] == "running"

    r_payload_wait = client.get("/projects/IN-FLIGHT/bim-payload")
    assert r_payload_wait.status_code == 202
    assert r_payload_wait.json()["status"] == "running"

    # Failed state -> 422 on bim-payload
    with _lock:
        _JOBS["BROKEN"] = {
            "status": "failed",
            "message": "corrupt header",
            "out_dir": str(tmp_path),
        }
    r_payload_fail = client.get("/projects/BROKEN/bim-payload")
    assert r_payload_fail.status_code == 422
    assert "corrupt header" in r_payload_fail.json()["detail"]


def test_api_upload_and_bim_payload_e2e_with_semantic_oracle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upload a synthetic E57 with doors and float64 shift; verify all exported BIM artifacts."""
    scene = build_door_test_scene(point_spacing_m=0.015, seed=101)
    shift_xyz = (125432.25, 456789.75, 18.5)
    raw_xyz = scene.cloud_branch_b.xyz + np.asarray(shift_xyz, dtype=np.float64)[None, :]
    rgb_u8 = np.clip(np.round(scene.cloud_branch_b.rgb * 255.0), 0, 255).astype(np.uint8)
    e57_path = write_synthetic_e57(
        tmp_path / "door_room.e57",
        raw_xyz,
        rgb_u8,
        translation=(shift_xyz[0] + 2.0, shift_xyz[1] + 2.0, shift_xyz[2] + 1.2),
        use_double_coords=True,
    )

    # Shifted reference coordinates match what Stage 1a produces (min(xyz) == 0)
    shifted_gt_xyz = scene.cloud_branch_b.xyz - scene.cloud_branch_b.xyz.min(axis=0)[None, :]
    gt_tree = cKDTree(shifted_gt_xyz)
    gt_labels = scene.cloud_branch_b.semantic_labels
    assert gt_labels is not None

    def _oracle_infer(branch_a: PointCloudBatch, cfg=None, **kwargs) -> InferenceResult:
        _, idx = gt_tree.query(branch_a.xyz, workers=-1)
        labels = gt_labels[idx].astype(np.int32)
        probs = np.full((len(labels), NUM_S3DIS_CLASSES), 0.01 / 12.0, dtype=np.float32)
        probs[np.arange(len(labels)), labels] = 0.99
        out_a = PointCloudBatch(
            xyz=branch_a.xyz,
            rgb=branch_a.rgb,
            normals=branch_a.normals,
            semantic_labels=labels,
            semantic_probs=probs,
        )
        return InferenceResult(
            branch_a=out_a,
            backend="oracle_test",
            checkpoint="synthetic",
            device="cpu",
            tile_count=1,
            peak_vram_bytes=0,
        )

    monkeypatch.setattr("scan2bim.pipeline.infer_s3dis_tiled", _oracle_infer)

    client = TestClient(app)
    with e57_path.open("rb") as fh:
        resp_up = client.post(
            "/projects/API-E2E/upload",
            files={"file": ("door_room.e57", fh, "application/octet-stream")},
        )
    assert resp_up.status_code == 202
    out_dir = Path(resp_up.json()["out_dir"])

    # BackgroundTasks executes before TestClient returns
    resp_status = client.get("/projects/API-E2E/status")
    assert resp_status.status_code == 200
    assert resp_status.json()["status"] == "done"

    resp_payload = client.get("/projects/API-E2E/bim-payload")
    assert resp_payload.status_code == 200
    payload = RevitBIMPayload.model_validate(resp_payload.json())
    assert payload.project_id == "API-E2E"
    assert len(payload.storeys) == 1
    assert len(payload.walls) >= 4
    assert len(payload.doors) >= 1

    # Validate every generated output artifact on disk
    assert (out_dir / "shift_metadata.json").exists()
    laz_info = validate_classified_laz(out_dir / "classified.laz")
    assert laz_info["point_count"] > 0

    ifc_info = validate_ifc4_file(out_dir / "output.ifc")
    assert ifc_info["valid"] is True
    assert ifc_info["counts"]["IfcWall"] >= 4
    assert ifc_info["counts"]["IfcDoor"] >= 1

    dxf_info = validate_dxf_file(out_dir / "output.dxf")
    assert dxf_info["valid"] is True

    revit_model = validate_revit_payload_file(out_dir / "revit_bim_payload.json")
    assert len(revit_model.walls) == len(payload.walls)

    qa_info = validate_qa_report_file(out_dir / "qa_report.json")
    assert qa_info["valid"] is True
    assert qa_info["report"]["total_elements"] >= 4


def test_cli_run_pipeline_unmocked_real_inference_smoke(tmp_path: Path) -> None:
    """Run scripts/run_pipeline.py CLI without mocks on a compact synthetic E57."""
    # Ensure scripts/ is importable
    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import run_pipeline as cli_mod

    scene = build_single_room_scene(
        width_m=3.5, depth_m=3.0, height_m=2.6, point_spacing_m=0.025, seed=7
    )
    rgb_u8 = np.clip(np.round(scene.cloud_branch_b.rgb * 255.0), 0, 255).astype(np.uint8)
    e57_path = write_synthetic_e57(
        tmp_path / "cli_room.e57",
        scene.cloud_branch_b.xyz,
        rgb_u8,
        translation=(1.5, 1.5, 1.2),
    )

    out_dir = tmp_path / "cli_out"
    rc = cli_mod.main(
        [str(e57_path), "--out-dir", str(out_dir), "--project-id", "CLI-SMOKE"]
    )
    assert rc == 0

    for fname in (
        "shift_metadata.json",
        "classified.laz",
        "output.ifc",
        "output.dxf",
        "revit_bim_payload.json",
        "qa_report.json",
        "pipeline_summary.json",
    ):
        assert (out_dir / fname).exists(), f"Missing CLI output: {fname}"

    summary = json.loads((out_dir / "pipeline_summary.json").read_text(encoding="utf-8"))
    assert summary["project_id"] == "CLI-SMOKE"
    assert summary["point_count_raw"] > 0
    validate_classified_laz(out_dir / "classified.laz")
    validate_revit_payload_file(out_dir / "revit_bim_payload.json")


def test_api_webapp_models_benchmark_and_preview(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify web UI route, model catalog, multi-model benchmark, preview, and downloads."""
    monkeypatch.setattr(api_main, "_REPO_ROOT", tmp_path)
    (tmp_path / "sample").mkdir(parents=True, exist_ok=True)
    (tmp_path / "outputs").mkdir(parents=True, exist_ok=True)

    scene = build_single_room_scene(
        width_m=3.2, depth_m=2.8, height_m=2.5, point_spacing_m=0.03, seed=21
    )
    rgb_u8 = np.clip(np.round(scene.cloud_branch_b.rgb * 255.0), 0, 255).astype(np.uint8)
    write_synthetic_e57(
        tmp_path / "sample" / "demo_room.e57",
        scene.cloud_branch_b.xyz,
        rgb_u8,
        translation=(1.5, 1.5, 1.2),
    )

    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Scan2BIM Segmentation Lab" in r_home.text
    assert "progressBarFill" in r_home.text
    assert "processLogBox" in r_home.text
    assert "hardwarePill" in r_home.text
    assert "deviceSelect" in r_home.text

    r_sys = client.get("/api/system")
    assert r_sys.status_code == 200
    sys_json = r_sys.json()
    assert "hardware" in sys_json and "plans" in sys_json
    assert "sonata_scannet20" in sys_json["plans"]

    r_sys_cpu = client.get("/api/system?device=cpu")
    assert r_sys_cpu.status_code == 200
    assert r_sys_cpu.json()["hardware"]["device_type"] == "cpu"

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    m_ids = {m["spec"]["model_id"] for m in r_models.json()["models"]}
    assert {"sonata_scannet20", "ptv3_scannet", "ransac_eigen_geom", "ptv1_s3dis"}.issubset(m_ids)

    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    assert r_samples.json()["samples"][0]["path"] == "sample/demo_room.e57"

    r_bench = client.post(
        "/projects/WEB-BENCH/benchmark",
        data={
            "model_ids": "ransac_eigen_geom,superpoint_region_growing",
            "sample_path": "sample/demo_room.e57",
        },
    )
    assert r_bench.status_code == 202

    r_st = client.get("/projects/WEB-BENCH/status")
    assert r_st.status_code == 200
    st_json = r_st.json()
    assert st_json["status"] == "done"
    assert st_json["progress_pct"] == 100.0
    assert st_json["progress"] == 100.0
    assert st_json["stage"] == "Complete"
    assert st_json["total_logs"] > 0
    assert len(st_json["logs"]) == st_json["total_logs"]
    assert (tmp_path / "outputs" / "WEB-BENCH" / "process.log").exists()

    # Incremental polling with `since`
    since_n = max(0, st_json["total_logs"] - 2)
    r_inc = client.get(f"/projects/WEB-BENCH/status?since={since_n}")
    assert r_inc.status_code == 200
    inc_json = r_inc.json()
    assert inc_json["log_offset"] == since_n
    assert len(inc_json["logs"]) == st_json["total_logs"] - since_n

    # Persisted log endpoint works even after clearing in-memory _JOBS
    with _lock:
        _JOBS.clear()
    r_logs = client.get("/projects/WEB-BENCH/logs")
    assert r_logs.status_code == 200
    assert len(r_logs.json()["logs"]) > 0
    r_saved_st = client.get("/projects/WEB-BENCH/status")
    assert r_saved_st.status_code == 200
    assert r_saved_st.json()["progress_pct"] == 100.0
    assert len(r_saved_st.json()["logs"]) > 0

    r_comp = client.get("/projects/WEB-BENCH/comparison")
    assert r_comp.status_code == 200
    runs = r_comp.json()["runs"]
    assert len(runs) == 2
    assert all(r["status"] == "done" for r in runs)

    r_prev = client.get("/projects/WEB-BENCH/runs/ransac_eigen_geom/preview")
    assert r_prev.status_code == 200
    prev = r_prev.json()
    assert prev["points"]["count"] > 0
    assert len(prev["walls"]) >= 4

    r_dl = client.get("/projects/WEB-BENCH/runs/ransac_eigen_geom/download/output.ifc")
    assert r_dl.status_code == 200
    assert len(r_dl.content) > 100

    bad_dl = client.get("/projects/WEB-BENCH/runs/ransac_eigen_geom/download/bad.exe")
    assert bad_dl.status_code == 400


def test_progress_reporter_monotonic_subranges() -> None:
    events: list[tuple[float, str, str]] = []
    root = ProgressReporter(lambda p, m, s: events.append((p, m, s)), default_stage="Root")
    sub1 = root.subrange(10.0, 50.0, stage="Stage 2a")
    sub1.report(50.0, "halfway")
    # Attempting backward report must stay monotonic
    sub1.report(10.0, "clamped")
    sub2 = root.subrange(50.0, 100.0, stage="Stage 5")
    sub2.report(100.0, "finished")

    assert events[0] == (30.0, "halfway", "Stage 2a")
    assert events[1] == (30.0, "clamped", "Stage 2a")
    assert events[2] == (100.0, "finished", "Stage 5")
