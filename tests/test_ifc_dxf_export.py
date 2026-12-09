"""Unit and integration tests for Milestone 5 (QA fit checker and IFC4/DXF/Revit JSON export)."""

from __future__ import annotations

import math
from pathlib import Path

import ezdxf
import ifcopenshell
import ifcopenshell.util.element
import ifcopenshell.util.placement
import ifcopenshell.util.unit
import ifcopenshell.validate
import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from scan2bim.config import QAConfig
from scan2bim.export import (
    build_revit_payload,
    build_storey_slab_polygons,
    export_dxf,
    export_ifc4,
    export_revit_json,
)
from scan2bim.qa import QAReport, evaluate_fit_qa
from scan2bim.schemas import (
    DoorElement,
    PointCloudBatch,
    RevitBIMPayload,
    ShiftMetadata,
    StoreyModel,
    WallElement,
)

LARGE_SHIFT = (345120.451234, 2468910.183456, 12.045678)


def _make_shift_metadata() -> ShiftMetadata:
    return ShiftMetadata(
        source_file="synthetic_scan.e57",
        units="meters",
        global_shift_float64=LARGE_SHIFT,
        has_rgb=True,
        scanner_pose_count=2,
    )


def _make_wall_points(
    x_vals: np.ndarray,
    z_vals: np.ndarray,
    v_offset: float,
    label: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate points on a wall parallel to +X at y=v_offset with horizontal normals."""
    xx, zz = np.meshgrid(x_vals, z_vals)
    n_pts = xx.size
    pts = np.column_stack(
        [
            xx.ravel(),
            np.full(n_pts, v_offset, dtype=np.float64),
            zz.ravel(),
        ]
    )
    normals = np.tile(np.array([[0.0, 1.0 if v_offset >= 0 else -1.0, 0.0]]), (n_pts, 1))
    labels = np.full(n_pts, label, dtype=np.int32)
    return pts, normals, labels


def test_qa_analytical_wall_residuals_and_json_report(tmp_path: Path) -> None:
    """Verify exact analytical residual stats (RMSE, p90, pct_within_2cm/5cm) and JSON output."""
    wall = WallElement(
        wall_id="W-001",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(6.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    # 10 points on front face: 9 at y = 0.105 (0.005 m error), 1 at y = 0.130 (0.030 m error).
    x_pts = np.linspace(0.5, 5.5, 10)
    y_pts = np.array([0.105] * 9 + [0.130], dtype=np.float64)
    z_pts = np.full(10, 1.5, dtype=np.float64)
    xyz = np.column_stack([x_pts, y_pts, z_pts])
    normals = np.tile(np.array([[0.0, 1.0, 0.0]]), (10, 1))
    labels = np.full(10, 2, dtype=np.int32)

    cloud = PointCloudBatch(
        xyz=xyz,
        rgb=np.full((10, 3), 0.5, dtype=np.float32),
        normals=normals,
        semantic_labels=labels,
    )

    report_path = tmp_path / "qa_report.json"
    report = evaluate_fit_qa(
        cloud,
        [wall],
        [],
        cfg=QAConfig(pass_within_2cm_pct=90.0),
        project_id="PRJ-QA",
        output_path=report_path,
    )

    expected_res = np.array([0.005] * 9 + [0.030], dtype=np.float64)
    expected_rmse = float(np.sqrt(np.mean(expected_res**2)))
    expected_p90 = float(np.percentile(expected_res, 90))

    assert len(report.metrics) == 1
    m = report.metrics[0]
    assert m.element_id == "W-001"
    assert m.element_type == "wall"
    assert m.rmse_m == pytest.approx(expected_rmse, abs=1e-9)
    assert m.p90_error_m == pytest.approx(expected_p90, abs=1e-9)
    assert m.pct_within_2cm == pytest.approx(90.0, abs=1e-9)
    assert m.pct_within_5cm == pytest.approx(100.0, abs=1e-9)
    assert m.qa_status == "PASS"
    assert wall.qa_status == "PASS"
    assert wall.qa_pct_within_2cm == pytest.approx(90.0, abs=1e-9)

    assert report.passed_elements == 1
    assert report.review_required_elements == 0
    assert report.flagged_element_ids == []
    assert report_path.exists()

    roundtrip = QAReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert roundtrip.project_id == "PRJ-QA"
    assert roundtrip.overall_rmse_m == pytest.approx(expected_rmse, abs=1e-9)


def test_qa_supporting_indices_and_review_required_flagging() -> None:
    """Verify REVIEW_REQUIRED triggers for <90% within 2cm, inferred_default, and 0 points."""
    w_low_pct = WallElement(
        wall_id="W-LOW",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(5.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    w_inferred = WallElement(
        wall_id="W-INF",
        storey_id="L1",
        start_xyz=(0.0, 4.0, 0.0),
        end_xyz=(5.0, 4.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="inferred_default",
    )
    w_empty = WallElement(
        wall_id="W-EMPTY",
        storey_id="L1",
        start_xyz=(0.0, 8.0, 0.0),
        end_xyz=(5.0, 8.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    orphan_door = DoorElement(
        door_id="D-ORPHAN",
        host_wall_id="W-MISSING",
        family_hint="Single-Flush",
        insertion_xyz=(1.0, 0.0, 0.0),
        width=0.90,
        height=2.10,
        sill_height=0.0,
        door_state="closed",
        confidence=0.80,
    )

    # 8 points within 2cm (80%), 2 points at 3cm -> should fail 90% threshold.
    pts_low = np.column_stack(
        [
            np.linspace(0.5, 4.5, 10),
            np.array([0.104] * 8 + [0.130] * 2),
            np.full(10, 1.2),
        ]
    )
    # 10 points exact on inferred_default wall -> still REVIEW_REQUIRED because inferred_default.
    pts_inf = np.column_stack(
        [
            np.linspace(0.5, 4.5, 10),
            np.full(10, 4.10),
            np.full(10, 1.2),
        ]
    )
    xyz = np.vstack([pts_low, pts_inf])
    cloud = PointCloudBatch(
        xyz=xyz,
        rgb=np.full((len(xyz), 3), 0.5, dtype=np.float32),
    )

    report = evaluate_fit_qa(
        cloud,
        [w_low_pct, w_inferred, w_empty],
        [orphan_door],
        supporting_indices_by_wall={
            "W-LOW": np.arange(0, 10, dtype=np.int64),
            "W-INF": np.arange(10, 20, dtype=np.int64),
        },
    )

    metrics_by_id = {m.element_id: m for m in report.metrics}
    assert metrics_by_id["W-LOW"].pct_within_2cm == pytest.approx(80.0, abs=1e-9)
    assert metrics_by_id["W-LOW"].qa_status == "REVIEW_REQUIRED"
    assert metrics_by_id["W-INF"].pct_within_2cm == pytest.approx(100.0, abs=1e-9)
    assert metrics_by_id["W-INF"].qa_status == "REVIEW_REQUIRED"
    assert metrics_by_id["W-EMPTY"].qa_status == "REVIEW_REQUIRED"
    assert metrics_by_id["D-ORPHAN"].qa_status == "REVIEW_REQUIRED"

    assert w_low_pct.qa_status == "REVIEW_REQUIRED"
    assert w_inferred.qa_status == "REVIEW_REQUIRED"
    assert w_empty.qa_status == "REVIEW_REQUIRED"
    assert orphan_door.qa_status == "REVIEW_REQUIRED"
    assert set(report.flagged_element_ids) == {"W-LOW", "W-INF", "W-EMPTY", "D-ORPHAN"}
    assert report.passed_elements == 0
    assert report.review_required_elements == 4


def test_qa_closed_recessed_door_and_open_door_frame() -> None:
    """Verify closed recessed doors pass against leaf plane and open doors against frame."""
    wall = WallElement(
        wall_id="W-001",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(8.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
    )
    closed_door = DoorElement(
        door_id="D-CLOSED",
        host_wall_id="W-001",
        family_hint="Single-Flush",
        insertion_xyz=(2.0, 0.0, 0.0),
        width=0.90,
        height=2.10,
        sill_height=0.0,
        door_state="closed",
        confidence=0.91,
    )
    open_door = DoorElement(
        door_id="D-OPEN",
        host_wall_id="W-001",
        family_hint="Double-Flush",
        insertion_xyz=(5.5, 0.0, 0.0),
        width=1.40,
        height=2.10,
        sill_height=0.0,
        door_state="open",
        confidence=0.93,
    )

    # Wall face points (front & back), excluding openings so wall represents wall regions.
    wall_u = np.concatenate(
        [np.linspace(0.2, 1.4, 10), np.linspace(2.6, 4.6, 15), np.linspace(6.4, 7.8, 10)]
    )
    pts_f, norm_f, lbl_f = _make_wall_points(
        wall_u,
        np.linspace(0.2, 2.8, 10),
        v_offset=0.10,
        label=2,
    )
    pts_b, norm_b, lbl_b = _make_wall_points(
        wall_u,
        np.linspace(0.2, 2.8, 10),
        v_offset=-0.10,
        label=2,
    )

    # Closed door leaf recessed by 0.04 m from front face -> v = +0.06 m (not ±0.10 m).
    pts_cd, norm_cd, lbl_cd = _make_wall_points(
        np.linspace(1.65, 2.35, 10),
        np.linspace(0.15, 1.95, 10),
        v_offset=0.06,
        label=6,
    )

    # Open door jamb reveal points at u=4.80 and u=6.20, plus head lintel at z=2.10.
    z_jamb = np.linspace(0.2, 2.0, 10)
    v_jamb = np.linspace(-0.08, 0.08, 5)
    zj, vj = np.meshgrid(z_jamb, v_jamb)
    left_jamb = np.column_stack([np.full(zj.size, 4.80), vj.ravel(), zj.ravel()])
    right_jamb = np.column_stack([np.full(zj.size, 6.20), vj.ravel(), zj.ravel()])
    u_head = np.linspace(4.9, 6.1, 10)
    uh, vh = np.meshgrid(u_head, v_jamb)
    head_lintel = np.column_stack([uh.ravel(), vh.ravel(), np.full(uh.size, 2.10)])

    pts_od = np.vstack([left_jamb, right_jamb, head_lintel])
    norm_od = np.vstack(
        [
            np.tile(np.array([[1.0, 0.0, 0.0]]), (left_jamb.shape[0], 1)),
            np.tile(np.array([[-1.0, 0.0, 0.0]]), (right_jamb.shape[0], 1)),
            np.tile(np.array([[0.0, 0.0, -1.0]]), (head_lintel.shape[0], 1)),
        ]
    )
    lbl_od = np.full(len(pts_od), 6, dtype=np.int32)

    xyz = np.vstack([pts_f, pts_b, pts_cd, pts_od])
    normals = np.vstack([norm_f, norm_b, norm_cd, norm_od])
    labels = np.concatenate([lbl_f, lbl_b, lbl_cd, lbl_od])

    cloud = PointCloudBatch(
        xyz=xyz,
        rgb=np.full((len(xyz), 3), 0.5, dtype=np.float32),
        normals=normals,
        semantic_labels=labels,
    )

    report = evaluate_fit_qa(cloud, [wall], [closed_door, open_door])
    by_id = {m.element_id: m for m in report.metrics}

    assert by_id["W-001"].qa_status == "PASS"
    assert by_id["W-001"].rmse_m < 1e-6
    assert by_id["D-CLOSED"].qa_status == "PASS"
    assert by_id["D-CLOSED"].rmse_m < 1e-6
    assert by_id["D-OPEN"].qa_status == "PASS"
    assert by_id["D-OPEN"].rmse_m < 1e-6
    assert report.review_required_elements == 0


def test_ifc4_export_validation_and_float64_world_restoration(tmp_path: Path) -> None:
    """Verify valid IFC4 hierarchy, voids/fills, DoorState/QAStatus psets, and float64 shift."""
    shift_meta = _make_shift_metadata()
    storeys = [StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.0)]
    walls = [
        WallElement(
            wall_id="W-001",
            storey_id="L1",
            start_xyz=(0.0, 0.0, 0.0),
            end_xyz=(8.0, 0.0, 0.0),
            height=3.0,
            thickness=0.22,
            thickness_source="measured_dual_face",
            qa_pct_within_2cm=96.5,
            qa_status="PASS",
        )
    ]
    doors = [
        DoorElement(
            door_id="D-001",
            host_wall_id="W-001",
            family_hint="Single-Flush",
            insertion_xyz=(3.2, 0.0, 0.0),
            width=0.92,
            height=2.10,
            sill_height=0.0,
            door_state="closed",
            confidence=0.89,
            qa_status="PASS",
        ),
        DoorElement(
            door_id="D-002",
            host_wall_id="W-001",
            family_hint="Double-Flush",
            insertion_xyz=(6.0, 0.0, 0.0),
            width=1.50,
            height=2.10,
            sill_height=0.0,
            door_state="open",
            confidence=0.94,
            qa_status="REVIEW_REQUIRED",
        ),
    ]

    ifc_path = export_ifc4(
        storeys,
        walls,
        doors,
        shift_meta,
        tmp_path / "model.ifc",
        coordinate_mode="world_restored",
        project_name="TestBIM",
        validate=True,
    )
    assert ifc_path.exists()

    jlog = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(str(ifc_path), jlog, express_rules=True)
    assert jlog.statements == []

    ifc = ifcopenshell.open(str(ifc_path))
    assert ifc.schema == "IFC4"
    assert ifcopenshell.util.unit.calculate_unit_scale(ifc) == pytest.approx(1.0)
    assert len(ifc.by_type("IfcProject")) == 1
    assert len(ifc.by_type("IfcSite")) == 1
    assert len(ifc.by_type("IfcBuilding")) == 1
    assert len(ifc.by_type("IfcBuildingStorey")) == 1
    assert len(ifc.by_type("IfcSlab")) == 2
    assert len(ifc.by_type("IfcWall")) == 1
    assert len(ifc.by_type("IfcOpeningElement")) == 2
    assert len(ifc.by_type("IfcRelVoidsElement")) == 2
    assert len(ifc.by_type("IfcDoor")) == 2
    assert len(ifc.by_type("IfcRelFillsElement")) == 2

    ifc_wall = ifc.by_type("IfcWall")[0]
    wall_mat = ifcopenshell.util.placement.get_local_placement(ifc_wall.ObjectPlacement)
    assert abs(float(wall_mat[0, 3]) - LARGE_SHIFT[0]) < 1e-6
    assert abs(float(wall_mat[1, 3]) - LARGE_SHIFT[1]) < 1e-6
    assert abs(float(wall_mat[2, 3]) - LARGE_SHIFT[2]) < 1e-6

    wall_psets = ifcopenshell.util.element.get_psets(ifc_wall)
    assert wall_psets["QAStatus"]["Status"] == "PASS"
    assert wall_psets["QAStatus"]["PctWithin2cm"] == pytest.approx(96.5)
    assert wall_psets["QAStatus"]["ThicknessSource"] == "measured_dual_face"

    ifc_doors = {d.Name: d for d in ifc.by_type("IfcDoor")}
    d1_psets = ifcopenshell.util.element.get_psets(ifc_doors["D-001"])
    assert d1_psets["DoorState"]["State"] == "closed"
    assert d1_psets["DoorState"]["FamilyHint"] == "Single-Flush"
    assert d1_psets["DoorState"]["Confidence"] == pytest.approx(0.89)
    assert d1_psets["QAStatus"]["Status"] == "PASS"

    d2_psets = ifcopenshell.util.element.get_psets(ifc_doors["D-002"])
    assert d2_psets["DoorState"]["State"] == "open"
    assert d2_psets["DoorState"]["FamilyHint"] == "Double-Flush"
    assert d2_psets["QAStatus"]["Status"] == "REVIEW_REQUIRED"


def test_ifc4_export_empty_storeys_edge_case(tmp_path: Path) -> None:
    """Verify IFC4 exporter handles empty storeys and empty elements cleanly."""
    shift_meta = _make_shift_metadata()
    ifc_path = export_ifc4(
        [],
        [],
        [],
        shift_meta,
        tmp_path / "empty.ifc",
        coordinate_mode="local_shifted",
        validate=True,
    )
    ifc = ifcopenshell.open(str(ifc_path))
    assert len(ifc.by_type("IfcProject")) == 1
    assert len(ifc.by_type("IfcSite")) == 1
    assert len(ifc.by_type("IfcBuilding")) == 1


def test_dxf_export_layers_swings_polygons_and_float64(tmp_path: Path) -> None:
    """Verify DXF creates all 5 layers, handles 0 doors/flags, and restores float64 coords."""
    shift_meta = _make_shift_metadata()
    expected_layers = {
        "A-WALL-CORE",
        "A-WALL-CENTER",
        "A-DOOR",
        "A-DOOR-SWING",
        "A-QA-FLAG",
    }

    # Case 1: 0 doors, 0 REVIEW_REQUIRED flags -> all 5 layers still created.
    w_pass = WallElement(
        wall_id="W-PASS",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(4.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="measured_dual_face",
        qa_status="PASS",
    )
    dxf_no_doors = export_dxf(
        [w_pass],
        [],
        shift_meta,
        tmp_path / "no_doors.dxf",
        coordinate_mode="local_shifted",
    )
    doc_empty = ezdxf.readfile(str(dxf_no_doors))
    auditor = doc_empty.audit()
    assert auditor.errors == []
    assert doc_empty.header.get("$INSUNITS") == 6
    assert expected_layers.issubset({layer.dxf.name for layer in doc_empty.layers})

    # Case 2: Wall polygon override + Single/Double doors + QA flags + world_restored float64.
    w_flag = WallElement(
        wall_id="W-FLAG",
        storey_id="L1",
        start_xyz=(0.0, 0.0, 0.0),
        end_xyz=(6.0, 0.0, 0.0),
        height=3.0,
        thickness=0.20,
        thickness_source="inferred_default",
        qa_status="REVIEW_REQUIRED",
    )
    d_single = DoorElement(
        door_id="D-1",
        host_wall_id="W-FLAG",
        family_hint="Single-Flush",
        insertion_xyz=(1.5, 0.0, 0.0),
        width=0.90,
        height=2.10,
        sill_height=0.0,
        door_state="closed",
        confidence=0.88,
        qa_status="PASS",
    )
    d_double = DoorElement(
        door_id="D-2",
        host_wall_id="W-FLAG",
        family_hint="Double-Flush",
        insertion_xyz=(4.5, 0.0, 0.0),
        width=1.50,
        height=2.10,
        sill_height=0.0,
        door_state="open",
        confidence=0.92,
        qa_status="REVIEW_REQUIRED",
    )
    poly = box(0.0, -0.10, 6.0, 0.10)

    dxf_full = export_dxf(
        [w_flag],
        [d_single, d_double],
        shift_meta,
        tmp_path / "full.dxf",
        wall_polygons={"W-FLAG": poly},
        coordinate_mode="world_restored",
    )
    doc_full = ezdxf.readfile(str(dxf_full))
    assert doc_full.audit().errors == []
    assert expected_layers.issubset({layer.dxf.name for layer in doc_full.layers})

    msp = doc_full.modelspace()
    center_lines = [e for e in msp if e.dxf.layer == "A-WALL-CENTER"]
    core_polys = [e for e in msp if e.dxf.layer == "A-WALL-CORE"]
    swing_arcs = [e for e in msp if e.dxf.layer == "A-DOOR-SWING"]
    qa_entities = [e for e in msp if e.dxf.layer == "A-QA-FLAG"]

    assert len(center_lines) == 1
    assert len(core_polys) == 1
    assert len(swing_arcs) == 3  # 1 arc for Single-Flush + 2 arcs for Double-Flush
    assert len(qa_entities) >= 2

    start_pt = center_lines[0].dxf.start
    assert abs(float(start_pt.x) - LARGE_SHIFT[0]) < 1e-6
    assert abs(float(start_pt.y) - LARGE_SHIFT[1]) < 1e-6

    poly_pts = list(core_polys[0].get_points("xy"))
    xs = [p[0] for p in poly_pts]
    ys = [p[1] for p in poly_pts]
    assert abs(min(xs) - LARGE_SHIFT[0]) < 1e-6
    assert abs(max(xs) - (LARGE_SHIFT[0] + 6.0)) < 1e-6
    assert abs(min(ys) - (LARGE_SHIFT[1] - 0.10)) < 1e-6
    assert abs(max(ys) - (LARGE_SHIFT[1] + 0.10)) < 1e-6


def test_revit_json_roundtrip_non_mutating_and_validation(tmp_path: Path) -> None:
    """Verify RevitBIMPayload conformance, non-mutation, float64 restoration, and error guards."""
    shift_meta = _make_shift_metadata()
    storeys = [StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=3.02)]
    walls = [
        WallElement(
            wall_id="W-001",
            storey_id="L1",
            start_xyz=(0.0, 0.0, 0.0),
            end_xyz=(8.45, 0.0, 0.0),
            height=3.02,
            thickness=0.23,
            thickness_source="measured_dual_face",
            qa_pct_within_2cm=96.4,
            qa_status="PASS",
        )
    ]
    doors = [
        DoorElement(
            door_id="D-001",
            host_wall_id="W-001",
            family_hint="Single-Flush",
            insertion_xyz=(3.20, 0.0, 0.0),
            width=0.92,
            height=2.10,
            sill_height=0.0,
            door_state="closed",
            confidence=0.89,
            qa_status="PASS",
        )
    ]

    payload_restored = build_revit_payload(
        "PRJ-001",
        storeys,
        walls,
        doors,
        shift_meta,
        coordinate_mode="world_restored",
        elements=[{"type": "ceiling_cluster", "id": "C-1"}],
        scene_graph={"nodes": ["L1", "W-001", "D-001"]},
    )

    # Original inputs must remain untouched in local_shifted coordinates.
    assert storeys[0].z_floor == 0.0
    assert walls[0].start_xyz == (0.0, 0.0, 0.0)
    assert doors[0].insertion_xyz == (3.20, 0.0, 0.0)

    assert payload_restored.schema_version == "1.0"
    assert payload_restored.units == "meters"
    assert payload_restored.coordinate_mode == "world_restored"
    assert abs(payload_restored.storeys[0].z_floor - LARGE_SHIFT[2]) < 1e-6
    assert abs(payload_restored.storeys[0].z_ceiling - (LARGE_SHIFT[2] + 3.02)) < 1e-6
    assert abs(payload_restored.walls[0].start_xyz[0] - LARGE_SHIFT[0]) < 1e-6
    assert abs(payload_restored.walls[0].end_xyz[0] - (LARGE_SHIFT[0] + 8.45)) < 1e-6
    assert abs(payload_restored.doors[0].insertion_xyz[0] - (LARGE_SHIFT[0] + 3.20)) < 1e-6

    json_path = export_revit_json(payload_restored, tmp_path / "revit_bim_payload.json")
    loaded = RevitBIMPayload.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert loaded == payload_restored

    payload_local = build_revit_payload(
        "PRJ-001",
        storeys,
        walls,
        doors,
        shift_meta,
        coordinate_mode="local_shifted",
    )
    assert payload_local.walls[0].start_xyz == (0.0, 0.0, 0.0)

    with pytest.raises(ValueError, match="Unsupported coordinate_mode"):
        build_revit_payload(
            "PRJ-001",
            storeys,
            walls,
            doors,
            shift_meta,
            coordinate_mode="invalid_mode",  # type: ignore[arg-type]
        )

    bad_shift = ShiftMetadata(
        source_file="bad.e57",
        units="meters",
        global_shift_float64=(math.nan, 0.0, 0.0),
        has_rgb=False,
        scanner_pose_count=1,
    )
    with pytest.raises(ValueError, match="finite"):
        build_revit_payload(
            "PRJ-001",
            storeys,
            walls,
            doors,
            bad_shift,
            coordinate_mode="world_restored",
        )


def test_ifc4_tight_l_shaped_slab_polygons(tmp_path: Path) -> None:
    """Verify IFC4 floor/ceiling slabs follow tight non-rectangular footprints."""
    shift_meta = _make_shift_metadata()
    storeys = [StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=2.8)]
    l_segs = [
        ("W-1", (0.0, 0.0), (10.0, 0.0)),
        ("W-2", (10.0, 0.0), (10.0, 4.0)),
        ("W-3", (10.0, 4.0), (4.0, 4.0)),
        ("W-4", (4.0, 4.0), (4.0, 10.0)),
        ("W-5", (4.0, 10.0), (0.0, 10.0)),
        ("W-6", (0.0, 10.0), (0.0, 0.0)),
    ]
    walls = [
        WallElement(
            wall_id=wid,
            storey_id="L1",
            start_xyz=(p1[0], p1[1], 0.0),
            end_xyz=(p2[0], p2[1], 0.0),
            height=2.8,
            thickness=0.20,
            thickness_source="measured_dual_face",
            qa_pct_within_2cm=98.0,
            qa_status="PASS",
        )
        for wid, p1, p2 in l_segs
    ]

    # Sample L-shaped interior floor (label=1) and ceiling (label=0) + stray outside noise
    gx, gy = np.meshgrid(np.linspace(0.2, 9.8, 49), np.linspace(0.2, 9.8, 49))
    pts_x = gx.ravel()
    pts_y = gy.ravel()
    inside_l = (pts_y <= 3.9) | (pts_x <= 3.9)
    ix, iy = pts_x[inside_l], pts_y[inside_l]

    n_in = len(ix)
    noise_xy = np.array([[8.5, 8.5], [8.7, 8.5], [8.5, 8.7]], dtype=np.float64)
    xyz = np.vstack(
        [
            np.column_stack((ix, iy, np.zeros(n_in))),
            np.column_stack((noise_xy[:, 0], noise_xy[:, 1], np.zeros(len(noise_xy)))),
            np.column_stack((ix, iy, np.full(n_in, 2.8))),
        ]
    )
    labels = np.concatenate(
        [
            np.ones(n_in + len(noise_xy), dtype=np.int32),
            np.zeros(n_in, dtype=np.int32),
        ]
    )
    normals = np.vstack(
        [
            np.tile([0.0, 0.0, 1.0], (n_in + len(noise_xy), 1)),
            np.tile([0.0, 0.0, -1.0], (n_in, 1)),
        ]
    )
    cloud = PointCloudBatch(
        xyz=xyz,
        rgb=np.full((len(xyz), 3), 0.7, dtype=np.float32),
        normals=normals,
        semantic_labels=labels,
    )

    ifc_path = export_ifc4(
        storeys,
        walls,
        [],
        shift_meta,
        tmp_path / "l_shape.ifc",
        coordinate_mode="world_restored",
        cloud=cloud,
        validate=True,
    )
    jlog = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(str(ifc_path), jlog, express_rules=True)
    assert jlog.statements == []

    ifc = ifcopenshell.open(str(ifc_path))
    slabs = ifc.by_type("IfcSlab")
    assert len(slabs) == 2

    for slab in slabs:
        rep_item = slab.Representation.Representations[0].Items[0]
        local_pts = list(rep_item.SweptArea.OuterCurve.Points.CoordList)
        mat = ifcopenshell.util.placement.get_local_placement(slab.ObjectPlacement)
        ox, oy = float(mat[0, 3]), float(mat[1, 3])
        world_poly = Polygon([(ox + px, oy + py) for px, py in local_pts])
        assert world_poly.is_valid
        # L-shape area ~66 m^2 (with wall half-thickness), far tighter than 100 m^2 AABB
        assert 58.0 <= world_poly.area <= 74.0
        assert world_poly.contains(Point(LARGE_SHIFT[0] + 2.0, LARGE_SHIFT[1] + 8.0))
        assert not world_poly.contains(Point(LARGE_SHIFT[0] + 8.0, LARGE_SHIFT[1] + 8.0))

    # Wall-only mode (no point cloud) should still hug the L-shape without filling cutout corner
    wall_only = build_storey_slab_polygons(storeys, walls)
    f_poly, c_poly = wall_only["L1"]
    assert 58.0 <= f_poly.area <= 74.0
    assert 58.0 <= c_poly.area <= 74.0
    assert not f_poly.contains(Point(8.0, 8.0))
