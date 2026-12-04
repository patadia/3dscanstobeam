"""Opaque-box artifact validators and 1-to-1 ground-truth matchers for E2E tests."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

REQUIRED_DXF_LAYERS: tuple[str, ...] = (
    "A-WALL-CORE",
    "A-WALL-CENTER",
    "A-DOOR",
    "A-DOOR-SWING",
    "A-QA-FLAG",
)


class _ValidationLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        if record.levelno >= logging.ERROR:
            self.errors.append(msg)
        elif record.levelno >= logging.WARNING:
            self.warnings.append(msg)


def validate_ifc4_file(ifc_path: str | Path) -> dict[str, Any]:
    """Validate an IFC4 file's schema, spatial hierarchy, void/fill relations, and psets."""
    import ifcopenshell
    import ifcopenshell.util.element
    import ifcopenshell.util.placement
    import ifcopenshell.validate

    path = Path(ifc_path)
    if not path.exists():
        raise FileNotFoundError(f"IFC4 file not found: {path}")

    ifc = ifcopenshell.open(str(path))
    handler = _ValidationLogHandler()
    logger = logging.getLogger(f"scan2bim.e2e.ifc_validate.{id(ifc)}")
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        ifcopenshell.validate.validate(ifc, logger)
    except Exception as exc:
        handler.errors.append(f"validate() raised {type(exc).__name__}: {exc}")
    finally:
        logger.removeHandler(handler)

    entity_types = (
        "IfcProject",
        "IfcSite",
        "IfcBuilding",
        "IfcBuildingStorey",
        "IfcSlab",
        "IfcWall",
        "IfcOpeningElement",
        "IfcDoor",
        "IfcRelVoidsElement",
        "IfcRelFillsElement",
    )
    entities = {etype: list(ifc.by_type(etype)) for etype in entity_types}
    counts = {etype: len(elems) for etype, elems in entities.items()}

    def _agg_children(parent: Any) -> set[Any]:
        children: set[Any] = set()
        for rel in getattr(parent, "IsDecomposedBy", ()) or ():
            children.update(getattr(rel, "RelatedObjects", ()) or ())
        return children

    projects = entities["IfcProject"]
    sites = set(entities["IfcSite"])
    buildings = set(entities["IfcBuilding"])
    storeys = set(entities["IfcBuildingStorey"])

    proj_to_site = any(_agg_children(p) & sites for p in projects)
    site_to_bldg = any(_agg_children(s) & buildings for s in sites)
    bldg_to_storey = any(_agg_children(b) & storeys for b in buildings)

    def _contained_in_storey(el: Any) -> bool:
        for rel in getattr(el, "ContainedInStructure", ()) or ():
            if getattr(rel, "RelatingStructure", None) in storeys:
                return True
        return False

    slabs_ok = counts["IfcSlab"] >= 1 and all(_contained_in_storey(s) for s in entities["IfcSlab"])
    walls_ok = counts["IfcWall"] >= 1 and all(_contained_in_storey(w) for w in entities["IfcWall"])
    hierarchy_ok = (
        counts["IfcProject"] >= 1
        and counts["IfcSite"] >= 1
        and counts["IfcBuilding"] >= 1
        and counts["IfcBuildingStorey"] >= 1
        and proj_to_site
        and site_to_bldg
        and bldg_to_storey
        and slabs_ok
        and walls_ok
    )

    wall_set = set(entities["IfcWall"])
    opening_set = set(entities["IfcOpeningElement"])
    openings_void_walls = all(
        any(
            getattr(rel, "RelatingBuildingElement", None) in wall_set
            for rel in (getattr(op, "VoidsElements", ()) or ())
        )
        for op in entities["IfcOpeningElement"]
    )
    doors_fill_openings = all(
        any(
            getattr(rel, "RelatingOpeningElement", None) in opening_set
            for rel in (getattr(door, "FillsVoids", ()) or ())
        )
        for door in entities["IfcDoor"]
    )
    void_fill_ok = openings_void_walls and doors_fill_openings

    wall_psets: dict[str, dict[str, Any]] = {}
    door_psets: dict[str, dict[str, Any]] = {}
    wall_placements: dict[str, tuple[float, float, float]] = {}
    door_placements: dict[str, tuple[float, float, float]] = {}

    qa_status_psets_ok = True
    for wall in entities["IfcWall"]:
        key = getattr(wall, "GlobalId", None) or str(wall.id())
        psets = ifcopenshell.util.element.get_psets(wall)
        wall_psets[key] = psets
        qa_pset = psets.get("QAStatus")
        if not isinstance(qa_pset, dict) or not any(
            str(v) in {"PASS", "REVIEW_REQUIRED"} for v in qa_pset.values()
        ):
            qa_status_psets_ok = False
        if wall.ObjectPlacement is None:
            handler.errors.append(f"IfcWall {key} is missing ObjectPlacement")
            hierarchy_ok = False
        else:
            mat = ifcopenshell.util.placement.get_local_placement(wall.ObjectPlacement)
            wall_placements[key] = (float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3]))

    door_state_psets_ok = True
    for door in entities["IfcDoor"]:
        key = getattr(door, "GlobalId", None) or str(door.id())
        psets = ifcopenshell.util.element.get_psets(door)
        door_psets[key] = psets
        ds_pset = psets.get("DoorState")
        if not isinstance(ds_pset, dict) or not any(
            str(v).lower() in {"open", "closed"} for v in ds_pset.values()
        ):
            door_state_psets_ok = False
        qa_pset = psets.get("QAStatus")
        if not isinstance(qa_pset, dict) or not any(
            str(v) in {"PASS", "REVIEW_REQUIRED"} for v in qa_pset.values()
        ):
            qa_status_psets_ok = False
        if door.ObjectPlacement is None:
            handler.errors.append(f"IfcDoor {key} is missing ObjectPlacement")
            hierarchy_ok = False
        else:
            mat = ifcopenshell.util.placement.get_local_placement(door.ObjectPlacement)
            door_placements[key] = (float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3]))

    schema = str(getattr(ifc, "schema", ""))
    valid = (
        schema.upper().startswith("IFC4")
        and not handler.errors
        and hierarchy_ok
        and void_fill_ok
        and door_state_psets_ok
        and qa_status_psets_ok
    )
    return {
        "valid": valid,
        "schema": schema,
        "validation_errors": handler.errors,
        "validation_warnings": handler.warnings,
        "counts": counts,
        "hierarchy_ok": hierarchy_ok,
        "void_fill_ok": void_fill_ok,
        "door_state_psets_ok": door_state_psets_ok,
        "qa_status_psets_ok": qa_status_psets_ok,
        "wall_placements": wall_placements,
        "door_placements": door_placements,
        "wall_psets": wall_psets,
        "door_psets": door_psets,
    }


def validate_dxf_file(dxf_path: str | Path) -> dict[str, Any]:
    """Validate a layered 2D CAD DXF file and extract entity counts and XY coordinates."""
    import ezdxf

    path = Path(dxf_path)
    if not path.exists():
        raise FileNotFoundError(f"DXF file not found: {path}")

    doc = ezdxf.readfile(str(path))
    auditor = doc.audit()
    audit_errors = [str(err) for err in getattr(auditor, "errors", [])]

    layers_present = sorted(layer.dxf.name for layer in doc.layers)
    missing_layers = [name for name in REQUIRED_DXF_LAYERS if name not in doc.layers]

    entity_counts_by_layer: dict[str, int] = {}
    entity_types_by_layer: dict[str, list[str]] = {}
    coords_by_layer: dict[str, list[tuple[float, float]]] = {}
    all_pts: list[tuple[float, float]] = []

    for entity in doc.modelspace():
        layer_name = str(entity.dxf.layer)
        dxftype = str(entity.dxftype())
        entity_counts_by_layer[layer_name] = entity_counts_by_layer.get(layer_name, 0) + 1
        entity_types_by_layer.setdefault(layer_name, []).append(dxftype)
        pts = coords_by_layer.setdefault(layer_name, [])

        extracted: list[tuple[float, float]] = []
        if dxftype == "LINE":
            extracted.append((float(entity.dxf.start.x), float(entity.dxf.start.y)))
            extracted.append((float(entity.dxf.end.x), float(entity.dxf.end.y)))
        elif dxftype == "LWPOLYLINE":
            for x, y in entity.get_points("xy"):
                extracted.append((float(x), float(y)))
        elif dxftype == "POLYLINE":
            for pt in entity.points():
                extracted.append((float(pt[0]), float(pt[1])))
        elif dxftype in {"ARC", "CIRCLE"}:
            extracted.append((float(entity.dxf.center.x), float(entity.dxf.center.y)))
        elif dxftype in {"TEXT", "MTEXT", "INSERT"}:
            extracted.append((float(entity.dxf.insert.x), float(entity.dxf.insert.y)))

        pts.extend(extracted)
        all_pts.extend(extracted)

    if all_pts:
        arr = np.asarray(all_pts, dtype=np.float64)
        bbox_min_xy: tuple[float, float] | None = (float(arr[:, 0].min()), float(arr[:, 1].min()))
        bbox_max_xy: tuple[float, float] | None = (float(arr[:, 0].max()), float(arr[:, 1].max()))
    else:
        bbox_min_xy = None
        bbox_max_xy = None

    return {
        "valid": (not missing_layers) and (not audit_errors),
        "dxf_version": str(doc.dxfversion),
        "audit_errors": audit_errors,
        "layers_present": layers_present,
        "missing_layers": missing_layers,
        "entity_counts_by_layer": entity_counts_by_layer,
        "entity_types_by_layer": entity_types_by_layer,
        "total_entities": sum(entity_counts_by_layer.values()),
        "coords_by_layer": coords_by_layer,
        "bbox_min_xy": bbox_min_xy,
        "bbox_max_xy": bbox_max_xy,
    }


def validate_revit_payload_file(json_path: str | Path) -> Any:
    """Validate revit_bim_payload.json against RevitBIMPayload and referential integrity."""
    from scan2bim.schemas import RevitBIMPayload

    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Revit BIM payload JSON not found: {path}")

    payload = RevitBIMPayload.model_validate_json(path.read_text(encoding="utf-8"))
    if payload.schema_version != "1.0":
        raise ValueError(f"Unexpected schema_version: {payload.schema_version!r}")
    if payload.units != "meters":
        raise ValueError(f"Unexpected units: {payload.units!r}")
    shift_arr = np.asarray(payload.global_shift_float64, dtype=np.float64)
    if shift_arr.shape != (3,) or not np.all(np.isfinite(shift_arr)):
        raise ValueError(f"Invalid global_shift_float64: {payload.global_shift_float64!r}")

    if payload.walls:
        storey_ids = {s.storey_id for s in payload.storeys}
        dangling_walls = [w.wall_id for w in payload.walls if w.storey_id not in storey_ids]
        if dangling_walls:
            raise ValueError(f"Walls reference missing storeys: {dangling_walls}")

    if payload.doors:
        wall_ids = {w.wall_id for w in payload.walls}
        dangling_doors = [d.door_id for d in payload.doors if d.host_wall_id not in wall_ids]
        if dangling_doors:
            raise ValueError(f"Doors reference missing host walls: {dangling_doors}")

    return payload


def validate_qa_report_file(
    json_path: str | Path, *, pass_within_2cm_pct: float = 90.0
) -> dict[str, Any]:
    """Validate a QA deviation report JSON and its internal metric consistency invariants."""
    from scan2bim.schemas import QAElementMetrics

    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"QA report JSON not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []

    required_keys = (
        "project_id",
        "pass_within_2cm_pct",
        "total_elements",
        "passed_elements",
        "review_required_elements",
        "overall_rmse_m",
        "metrics",
        "flagged_element_ids",
    )
    for key in required_keys:
        if key not in data:
            errors.append(f"Missing required key: {key}")

    parsed_metrics: list[QAElementMetrics] = []
    if not errors:
        try:
            parsed_metrics = [QAElementMetrics.model_validate(m) for m in data["metrics"]]
        except Exception as exc:
            errors.append(f"Metric schema validation failed: {exc}")

    if not errors:
        total = int(data["total_elements"])
        passed = int(data["passed_elements"])
        review = int(data["review_required_elements"])
        overall_rmse = float(data["overall_rmse_m"])
        flagged_ids = list(data["flagged_element_ids"])

        raw_pass_pct = data["pass_within_2cm_pct"]
        if isinstance(raw_pass_pct, bool):
            report_pass_pct = math.nan
        else:
            try:
                report_pass_pct = float(raw_pass_pct)
            except (TypeError, ValueError):
                report_pass_pct = math.nan
        if not math.isfinite(report_pass_pct) or not (0.0 <= report_pass_pct <= 100.0):
            errors.append(f"Invalid pass_within_2cm_pct: {raw_pass_pct!r}")

        if total != len(parsed_metrics):
            errors.append(f"total_elements ({total}) != len(metrics) ({len(parsed_metrics)})")
        if passed + review != total:
            errors.append(f"passed_elements ({passed}) + review ({review}) != total ({total})")
        if not math.isfinite(overall_rmse) or overall_rmse < 0.0:
            errors.append(f"Invalid overall_rmse_m: {overall_rmse}")

        expected_flagged: set[str] = set()
        for m in parsed_metrics:
            if not math.isfinite(m.rmse_m) or m.rmse_m < 0.0:
                errors.append(f"{m.element_id}: invalid rmse_m={m.rmse_m}")
            if not math.isfinite(m.p90_error_m) or m.p90_error_m < 0.0:
                errors.append(f"{m.element_id}: invalid p90_error_m={m.p90_error_m}")
            if not (
                0.0 <= m.pct_within_2cm <= m.pct_within_5cm + 1e-6 <= 100.0 + 1e-6
            ):
                errors.append(
                    f"{m.element_id}: invalid tolerance monotonicity "
                    f"(2cm={m.pct_within_2cm}, 5cm={m.pct_within_5cm})"
                )
            if m.pct_within_2cm < pass_within_2cm_pct and m.qa_status != "REVIEW_REQUIRED":
                errors.append(
                    f"{m.element_id}: pct_within_2cm={m.pct_within_2cm} < "
                    f"{pass_within_2cm_pct} must be REVIEW_REQUIRED"
                )
            if m.qa_status == "REVIEW_REQUIRED":
                expected_flagged.add(m.element_id)

        expected_passed = sum(1 for m in parsed_metrics if m.qa_status == "PASS")
        if passed != expected_passed:
            errors.append(f"passed_elements ({passed}) != PASS metrics count ({expected_passed})")
        if len(flagged_ids) != len(set(flagged_ids)):
            errors.append(f"Duplicate entries in flagged_element_ids: {flagged_ids}")
        if set(flagged_ids) != expected_flagged:
            errors.append(
                f"flagged_element_ids {sorted(flagged_ids)} != "
                f"REVIEW_REQUIRED metrics {sorted(expected_flagged)}"
            )
        if len(flagged_ids) != len(expected_flagged):
            errors.append(
                f"len(flagged_element_ids) ({len(flagged_ids)}) != "
                f"REVIEW_REQUIRED count ({len(expected_flagged)})"
            )
        if review != len(expected_flagged):
            errors.append(
                f"review_required_elements ({review}) != REVIEW_REQUIRED count "
                f"({len(expected_flagged)})"
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "report": data,
        "metrics": parsed_metrics,
    }


def validate_classified_laz(laz_path: str | Path) -> dict[str, Any]:
    """Validate an exported classified .laz file via laspy."""
    import laspy

    path = Path(laz_path)
    if not path.exists():
        raise FileNotFoundError(f"Classified LAZ file not found: {path}")

    las = laspy.read(str(path))
    point_count = int(len(las.points))
    xyz = np.column_stack(
        [
            np.asarray(las.x, dtype=np.float64),
            np.asarray(las.y, dtype=np.float64),
            np.asarray(las.z, dtype=np.float64),
        ]
    )
    finite_xyz = point_count > 0 and bool(np.all(np.isfinite(xyz)))

    dim_names_lower = {name.lower(): name for name in las.point_format.dimension_names}
    has_rgb = {"red", "green", "blue"} <= set(dim_names_lower)

    normal_candidates = (
        ("normal_x", "normal_y", "normal_z"),
        ("nx", "ny", "nz"),
        ("normalx", "normaly", "normalz"),
    )
    normal_dims: tuple[str, str, str] | None = None
    for cand in normal_candidates:
        if all(c in dim_names_lower for c in cand):
            normal_dims = (
                dim_names_lower[cand[0]],
                dim_names_lower[cand[1]],
                dim_names_lower[cand[2]],
            )
            break
    has_normals = normal_dims is not None

    classes = np.asarray(las.classification, dtype=np.int32)
    if len(classes) > 0:
        cls_min = int(classes.min())
        cls_max = int(classes.max())
        unique_classes = sorted(int(c) for c in np.unique(classes))
        classes_in_s3dis_range = cls_min >= 0 and cls_max <= 12
    else:
        cls_min = -1
        cls_max = -1
        unique_classes = []
        classes_in_s3dis_range = False

    extra_dims = [dim.name for dim in las.point_format.extra_dimensions]
    bbox_min = tuple(float(v) for v in xyz.min(axis=0)) if point_count > 0 else None
    bbox_max = tuple(float(v) for v in xyz.max(axis=0)) if point_count > 0 else None

    valid = finite_xyz and classes_in_s3dis_range and has_rgb and has_normals
    return {
        "valid": valid,
        "point_count": point_count,
        "classification_min": cls_min,
        "classification_max": cls_max,
        "unique_classes": unique_classes,
        "classes_in_s3dis_range": classes_in_s3dis_range,
        "has_rgb": has_rgb,
        "has_normals": has_normals,
        "normal_dims": normal_dims,
        "extra_dims": extra_dims,
        "scales": tuple(float(v) for v in las.header.scales),
        "offsets": tuple(float(v) for v in las.header.offsets),
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
    }


def _wall_endpoints_xy(wall: Any) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(wall, "start_xyz"):
        p0 = np.asarray(wall.start_xyz[:2], dtype=np.float64)
        p1 = np.asarray(wall.end_xyz[:2], dtype=np.float64)
    else:
        p0 = np.asarray(wall.start_xy[:2], dtype=np.float64)
        p1 = np.asarray(wall.end_xy[:2], dtype=np.float64)
    return p0, p1


def match_walls_to_ground_truth(
    pred_walls: Sequence[Any],
    gt_walls: Sequence[Any],
    *,
    tol_thickness_m: float = 0.01,
    tol_endpoint_m: float = 0.15,
    tol_angle_deg: float = 5.0,
    tol_perp_m: float = 0.05,
) -> dict[str, Any]:
    """Perform 1-to-1 orientation-invariant wall matching via linear_sum_assignment."""
    n_pred = len(pred_walls)
    n_gt = len(gt_walls)
    pred_ids = [str(w.wall_id) for w in pred_walls]
    gt_ids = [str(w.wall_id) for w in gt_walls]

    if n_pred == 0 or n_gt == 0:
        return {
            "matched_count": 0,
            "gt_count": n_gt,
            "pred_count": n_pred,
            "recall": 0.0 if n_gt > 0 else 1.0,
            "precision": 0.0 if n_pred > 0 else 1.0,
            "unmatched_gt_ids": gt_ids,
            "unmatched_pred_ids": pred_ids,
            "wall_id_map": {},
            "matches": [],
            "max_thickness_error_m": 0.0,
            "max_endpoint_error_m": 0.0,
            "all_thickness_within_tol": True,
            "all_matched": n_pred == 0 and n_gt == 0,
        }

    gt_storeys = {str(w.storey_id) for w in gt_walls if hasattr(w, "storey_id")}

    invalid_cost = 1e6
    cost = np.full((n_pred, n_gt), invalid_cost, dtype=np.float64)
    pair_metrics: dict[tuple[int, int], dict[str, float]] = {}

    for i, pw in enumerate(pred_walls):
        p0, p1 = _wall_endpoints_xy(pw)
        p_vec = p1 - p0
        p_len = float(np.linalg.norm(p_vec))
        if p_len <= 1e-9:
            continue
        u_p = p_vec / p_len
        m_p = 0.5 * (p0 + p1)
        pw_has_known_storey = hasattr(pw, "storey_id") and str(pw.storey_id) in gt_storeys

        for j, gw in enumerate(gt_walls):
            if pw_has_known_storey and hasattr(gw, "storey_id"):
                if str(pw.storey_id) != str(gw.storey_id):
                    continue
            elif (
                hasattr(pw, "start_xyz")
                and hasattr(gw, "z_floor")
                and abs(float(pw.start_xyz[2]) - float(gw.z_floor)) > 0.15 + 1e-9
            ):
                continue

            g0, g1 = _wall_endpoints_xy(gw)
            g_vec = g1 - g0
            g_len = float(np.linalg.norm(g_vec))
            if g_len <= 1e-9:
                continue
            u_g = g_vec / g_len

            dot_val = float(np.clip(abs(np.dot(u_p, u_g)), 0.0, 1.0))
            angle_deg = math.degrees(math.acos(dot_val))
            if angle_deg > tol_angle_deg + 1e-9:
                continue

            diff = m_p - g0
            d_perp = float(np.linalg.norm(diff - np.dot(diff, u_g) * u_g))
            if d_perp > tol_perp_m + 1e-9:
                continue

            d_end_same = max(float(np.linalg.norm(p0 - g0)), float(np.linalg.norm(p1 - g1)))
            d_end_swap = max(float(np.linalg.norm(p0 - g1)), float(np.linalg.norm(p1 - g0)))
            d_end = min(d_end_same, d_end_swap)
            if d_end > tol_endpoint_m + 1e-9:
                continue

            cost[i, j] = d_end + d_perp
            pair_metrics[(i, j)] = {
                "endpoint_error_m": d_end,
                "perp_error_m": d_perp,
                "angle_error_deg": angle_deg,
            }

    row_ind, col_ind = linear_sum_assignment(cost)
    matches: list[dict[str, Any]] = []
    wall_id_map: dict[str, str] = {}
    matched_pred: set[int] = set()
    matched_gt: set[int] = set()

    for r, c in zip(row_ind, col_ind, strict=True):
        if cost[r, c] >= 1e5:
            continue
        matched_pred.add(int(r))
        matched_gt.add(int(c))
        pw = pred_walls[r]
        gw = gt_walls[c]
        t_err = abs(float(pw.thickness) - float(gw.thickness))
        m_info = pair_metrics[(int(r), int(c))]
        wall_id_map[str(pw.wall_id)] = str(gw.wall_id)
        matches.append(
            {
                "pred_wall_id": str(pw.wall_id),
                "gt_wall_id": str(gw.wall_id),
                "thickness_error_m": t_err,
                "thickness_within_tol": t_err <= tol_thickness_m + 1e-9,
                "thickness_source_match": (
                    str(pw.thickness_source) == str(gw.thickness_source)
                ),
                **m_info,
            }
        )

    matched_count = len(matches)
    max_t_err = max((m["thickness_error_m"] for m in matches), default=0.0)
    max_e_err = max((m["endpoint_error_m"] for m in matches), default=0.0)
    all_t_ok = all(m["thickness_within_tol"] for m in matches) if matches else (n_gt == 0)
    return {
        "matched_count": matched_count,
        "gt_count": n_gt,
        "pred_count": n_pred,
        "recall": matched_count / n_gt,
        "precision": matched_count / n_pred,
        "unmatched_gt_ids": [gt_ids[j] for j in range(n_gt) if j not in matched_gt],
        "unmatched_pred_ids": [pred_ids[i] for i in range(n_pred) if i not in matched_pred],
        "wall_id_map": wall_id_map,
        "matches": matches,
        "max_thickness_error_m": max_t_err,
        "max_endpoint_error_m": max_e_err,
        "all_thickness_within_tol": all_t_ok,
        "all_matched": matched_count == n_gt == n_pred,
    }


def match_doors_to_ground_truth(
    pred_doors: Sequence[Any],
    gt_doors: Sequence[Any],
    *,
    tol_dim_m: float = 0.02,
    tol_pos_m: float = 0.15,
    wall_id_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Perform 1-to-1 door matching against ground truth via linear_sum_assignment."""
    n_pred = len(pred_doors)
    n_gt = len(gt_doors)
    pred_ids = [str(d.door_id) for d in pred_doors]
    gt_ids = [str(d.door_id) for d in gt_doors]

    if n_pred == 0 or n_gt == 0:
        return {
            "matched_count": 0,
            "gt_count": n_gt,
            "pred_count": n_pred,
            "false_positives": n_pred,
            "false_negatives": n_gt,
            "recall": 0.0 if n_gt > 0 else 1.0,
            "precision": 0.0 if n_pred > 0 else 1.0,
            "unmatched_gt_ids": gt_ids,
            "unmatched_pred_ids": pred_ids,
            "matches": [],
            "max_width_error_m": 0.0,
            "max_height_error_m": 0.0,
            "all_dims_within_tol": n_gt == 0 and n_pred == 0,
            "all_states_match": n_gt == 0 and n_pred == 0,
            "all_families_match": n_gt == 0 and n_pred == 0,
            "all_matched": n_gt == 0 and n_pred == 0,
        }

    invalid_cost = 1e6
    cost = np.full((n_pred, n_gt), invalid_cost, dtype=np.float64)
    pos_errors: dict[tuple[int, int], float] = {}

    for i, pd in enumerate(pred_doors):
        p_xyz = np.asarray(pd.insertion_xyz, dtype=np.float64)
        for j, gd in enumerate(gt_doors):
            if wall_id_map is not None and wall_id_map.get(str(pd.host_wall_id)) != str(
                gd.host_wall_id
            ):
                continue
            g_xyz = np.asarray(gd.insertion_xyz, dtype=np.float64)
            pos_err = float(np.linalg.norm(p_xyz - g_xyz))
            if pos_err <= tol_pos_m + 1e-9:
                cost[i, j] = pos_err
                pos_errors[(i, j)] = pos_err

    row_ind, col_ind = linear_sum_assignment(cost)
    matches: list[dict[str, Any]] = []
    matched_pred: set[int] = set()
    matched_gt: set[int] = set()

    for r, c in zip(row_ind, col_ind, strict=True):
        if cost[r, c] >= 1e5:
            continue
        matched_pred.add(int(r))
        matched_gt.add(int(c))
        pd = pred_doors[r]
        gd = gt_doors[c]
        w_err = abs(float(pd.width) - float(gd.width))
        h_err = abs(float(pd.height) - float(gd.height))
        s_err = abs(float(pd.sill_height) - float(gd.sill_height))
        dims_ok = (w_err <= tol_dim_m + 1e-9) and (h_err <= tol_dim_m + 1e-9)
        matches.append(
            {
                "pred_door_id": str(pd.door_id),
                "gt_door_id": str(gd.door_id),
                "pos_error_m": pos_errors[(int(r), int(c))],
                "width_error_m": w_err,
                "height_error_m": h_err,
                "sill_error_m": s_err,
                "dims_within_tol": dims_ok,
                "state_match": str(pd.door_state) == str(gd.door_state),
                "family_match": str(pd.family_hint) == str(gd.family_hint),
            }
        )

    matched_count = len(matches)
    return {
        "matched_count": matched_count,
        "gt_count": n_gt,
        "pred_count": n_pred,
        "false_positives": n_pred - matched_count,
        "false_negatives": n_gt - matched_count,
        "recall": matched_count / n_gt,
        "precision": matched_count / n_pred,
        "unmatched_gt_ids": [gt_ids[j] for j in range(n_gt) if j not in matched_gt],
        "unmatched_pred_ids": [pred_ids[i] for i in range(n_pred) if i not in matched_pred],
        "matches": matches,
        "max_width_error_m": max((m["width_error_m"] for m in matches), default=0.0),
        "max_height_error_m": max((m["height_error_m"] for m in matches), default=0.0),
        "all_dims_within_tol": all(m["dims_within_tol"] for m in matches) if matches else False,
        "all_states_match": all(m["state_match"] for m in matches) if matches else False,
        "all_families_match": all(m["family_match"] for m in matches) if matches else False,
        "all_matched": matched_count == n_gt == n_pred,
    }
