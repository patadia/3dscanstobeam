"""Stage 5b: IFC4 exporter with float64 global-shift restoration and schema validation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

import ifcopenshell
import ifcopenshell.api.aggregate
import ifcopenshell.api.context
import ifcopenshell.api.feature
import ifcopenshell.api.geometry
import ifcopenshell.api.project
import ifcopenshell.api.pset
import ifcopenshell.api.root
import ifcopenshell.api.spatial
import ifcopenshell.api.unit
import ifcopenshell.validate
import numpy as np
from shapely.geometry import Polygon

from scan2bim.export.revit_json import restore_points_float64, validate_coordinate_context
from scan2bim.export.slab_footprint import build_storey_slab_polygons
from scan2bim.schemas import (
    DoorElement,
    PointCloudBatch,
    ShiftMetadata,
    StoreyModel,
    WallElement,
)

logger = logging.getLogger(__name__)


def _pose_matrix(u_xy: tuple[float, float], origin_xyz: np.ndarray) -> np.ndarray:
    """Build a 4x4 float64 homogeneous transform aligned with local +X = u_xy."""
    ux, uy = float(u_xy[0]), float(u_xy[1])
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0] = ux
    mat[0, 1] = -uy
    mat[1, 0] = uy
    mat[1, 1] = ux
    mat[0, 3] = float(origin_xyz[0])
    mat[1, 3] = float(origin_xyz[1])
    mat[2, 3] = float(origin_xyz[2])
    return mat


def _polygon_to_local_polyline(
    poly: Polygon,
) -> tuple[float, float, list[tuple[float, float]]]:
    """Convert a local Shapely Polygon into (min_x, min_y, origin-relative polyline)."""
    minx, miny, maxx, maxy = (float(v) for v in poly.bounds)
    coords = list(poly.exterior.coords)
    if len(coords) >= 2 and coords[0] == coords[-1]:
        coords = coords[:-1]
    if len(coords) < 3:
        dx = max(0.5, maxx - minx)
        dy = max(0.5, maxy - miny)
        return minx, miny, [(0.0, 0.0), (dx, 0.0), (dx, dy), (0.0, dy)]
    rel_poly = [(float(vx - minx), float(vy - miny)) for vx, vy in coords]
    return minx, miny, rel_poly


def _add_storey_slab(
    model: ifcopenshell.file,
    body_ctx: ifcopenshell.entity_instance,
    ifc_storey: ifcopenshell.entity_instance,
    *,
    name: str,
    predefined_type: str,
    direction_sense: Literal["POSITIVE", "NEGATIVE"],
    poly: Polygon,
    z_local: float,
    shift_metadata: ShiftMetadata,
    coordinate_mode: Literal["local_shifted", "world_restored"],
) -> None:
    """Create and place one IfcSlab entity aligned tightly to its 2D footprint."""
    min_x, min_y, slab_poly = _polygon_to_local_polyline(poly)
    origin_eff = restore_points_float64(
        np.array([[min_x, min_y, z_local]], dtype=np.float64),
        shift_metadata,
        coordinate_mode,
    )[0]
    slab = ifcopenshell.api.root.create_entity(
        model,
        ifc_class="IfcSlab",
        predefined_type=predefined_type,
        name=name,
    )
    rep = ifcopenshell.api.geometry.add_slab_representation(
        model,
        context=body_ctx,
        depth=0.20,
        direction_sense=direction_sense,
        polyline=slab_poly,
    )
    ifcopenshell.api.geometry.assign_representation(model, product=slab, representation=rep)
    ifcopenshell.api.spatial.assign_container(
        model, products=[slab], relating_structure=ifc_storey
    )
    ifcopenshell.api.geometry.edit_object_placement(
        model,
        product=slab,
        matrix=_pose_matrix((1.0, 0.0), origin_eff),
        is_si=True,
    )


def _resolve_slab_pair(
    storey_id: str,
    override: dict[str, Any] | None,
    computed: dict[str, tuple[Polygon, Polygon]],
) -> tuple[Polygon, Polygon]:
    if override is not None and storey_id in override:
        entry = override[storey_id]
        if isinstance(entry, tuple) and len(entry) == 2:
            return entry[0], entry[1]
        if isinstance(entry, Polygon):
            return entry, entry
    return computed[storey_id]


def export_ifc4(
    storeys: list[StoreyModel],
    walls: list[WallElement],
    doors: list[DoorElement],
    shift_metadata: ShiftMetadata,
    output_path: str | Path,
    *,
    coordinate_mode: Literal["local_shifted", "world_restored"] = "world_restored",
    project_name: str = "scan2bim",
    validate: bool = True,
    wall_polygons: dict[str, Polygon] | None = None,
    cloud: PointCloudBatch | None = None,
    slab_polygons: dict[str, Any] | None = None,
) -> Path:
    """Export storeys, walls, openings, doors, and QA/state psets to validated IFC4."""
    shift_vec = validate_coordinate_context(coordinate_mode, shift_metadata)
    shift_xy = (
        shift_vec[:2] if coordinate_mode == "world_restored" else np.zeros(2, dtype=np.float64)
    )

    model = ifcopenshell.api.project.create_file(version="IFC4")
    project = ifcopenshell.api.root.create_entity(
        model, ifc_class="IfcProject", name=project_name
    )

    length_unit = ifcopenshell.api.unit.add_si_unit(model, unit_type="LENGTHUNIT")
    area_unit = ifcopenshell.api.unit.add_si_unit(model, unit_type="AREAUNIT")
    volume_unit = ifcopenshell.api.unit.add_si_unit(model, unit_type="VOLUMEUNIT")
    ifcopenshell.api.unit.assign_unit(model, units=[length_unit, area_unit, volume_unit])

    model3d = ifcopenshell.api.context.add_context(model, context_type="Model")
    body_ctx = ifcopenshell.api.context.add_context(
        model,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=model3d,
    )

    site = ifcopenshell.api.root.create_entity(
        model, ifc_class="IfcSite", name=f"{project_name}_Site"
    )
    building = ifcopenshell.api.root.create_entity(
        model, ifc_class="IfcBuilding", name=f"{project_name}_Building"
    )
    ifcopenshell.api.aggregate.assign_object(model, products=[site], relating_object=project)
    ifcopenshell.api.aggregate.assign_object(model, products=[building], relating_object=site)

    identity = np.eye(4, dtype=np.float64)
    ifcopenshell.api.geometry.edit_object_placement(
        model, product=site, matrix=identity, is_si=True
    )
    ifcopenshell.api.geometry.edit_object_placement(
        model, product=building, matrix=identity, is_si=True
    )

    # Pre-transform wall endpoints once in float64.
    wall_coords_eff: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for wall in walls:
        pts = restore_points_float64(
            np.array([wall.start_xyz, wall.end_xyz], dtype=np.float64),
            shift_metadata,
            coordinate_mode,
        )
        wall_coords_eff[wall.wall_id] = (pts[0], pts[1])

    # Ensure every wall has a target storey even if storeys list is empty or missing an ID.
    effective_storeys = list(storeys)
    if not effective_storeys and walls:
        by_sid: dict[str, list[WallElement]] = {}
        for w in walls:
            by_sid.setdefault(w.storey_id, []).append(w)
        for sid, s_walls in by_sid.items():
            z_min = min(min(w.start_xyz[2], w.end_xyz[2]) for w in s_walls)
            z_max = max(max(w.start_xyz[2], w.end_xyz[2]) + w.height for w in s_walls)
            effective_storeys.append(
                StoreyModel(storey_id=sid, name=sid, z_floor=z_min, z_ceiling=z_max)
            )

    missing_storeys = [
        st for st in effective_storeys if slab_polygons is None or st.storey_id not in slab_polygons
    ]
    computed_slabs = (
        build_storey_slab_polygons(
            missing_storeys,
            walls,
            wall_polygons=wall_polygons,
            cloud=cloud,
        )
        if missing_storeys
        else {}
    )

    ifc_storeys: dict[str, ifcopenshell.entity_instance] = {}
    first_ifc_storey: ifcopenshell.entity_instance | None = None

    for storey in effective_storeys:
        z_pts = restore_points_float64(
            np.array([[0.0, 0.0, storey.z_floor]], dtype=np.float64),
            shift_metadata,
            coordinate_mode,
        )
        z_floor_eff = float(z_pts[0, 2])

        ifc_storey = ifcopenshell.api.root.create_entity(
            model, ifc_class="IfcBuildingStorey", name=storey.name
        )
        ifc_storey.Elevation = z_floor_eff
        ifcopenshell.api.aggregate.assign_object(
            model, products=[ifc_storey], relating_object=building
        )
        storey_mat = _pose_matrix(
            (1.0, 0.0),
            np.array([float(shift_xy[0]), float(shift_xy[1]), z_floor_eff], dtype=np.float64),
        )
        ifcopenshell.api.geometry.edit_object_placement(
            model, product=ifc_storey, matrix=storey_mat, is_si=True
        )
        ifc_storeys[storey.storey_id] = ifc_storey
        if first_ifc_storey is None:
            first_ifc_storey = ifc_storey

        floor_poly, ceil_poly = _resolve_slab_pair(storey.storey_id, slab_polygons, computed_slabs)
        _add_storey_slab(
            model,
            body_ctx,
            ifc_storey,
            name=f"{storey.storey_id}_Floor",
            predefined_type="FLOOR",
            direction_sense="NEGATIVE",
            poly=floor_poly,
            z_local=float(storey.z_floor),
            shift_metadata=shift_metadata,
            coordinate_mode=coordinate_mode,
        )
        _add_storey_slab(
            model,
            body_ctx,
            ifc_storey,
            name=f"{storey.storey_id}_Ceiling",
            predefined_type="CEILING",
            direction_sense="POSITIVE",
            poly=ceil_poly,
            z_local=float(storey.z_ceiling),
            shift_metadata=shift_metadata,
            coordinate_mode=coordinate_mode,
        )

    wall_by_id: dict[str, WallElement] = {}
    ifc_walls: dict[str, ifcopenshell.entity_instance] = {}
    wall_geom_info: dict[
        str, tuple[np.ndarray, np.ndarray, float, ifcopenshell.entity_instance]
    ] = {}

    for wall in walls:
        p1, p2 = wall_coords_eff[wall.wall_id]
        vec = p2[:2] - p1[:2]
        length = float(np.linalg.norm(vec))
        if length < 1e-6 or wall.height <= 0.0 or wall.thickness <= 0.0:
            logger.warning("Skipping degenerate wall %s (length=%.6f).", wall.wall_id, length)
            continue

        host_storey = ifc_storeys.get(wall.storey_id, first_ifc_storey)
        if host_storey is None:
            logger.warning("Skipping wall %s with no target storey.", wall.wall_id)
            continue

        u = vec / length
        ifc_wall = ifcopenshell.api.root.create_entity(
            model, ifc_class="IfcWall", predefined_type="STANDARD", name=wall.wall_id
        )
        wall_rep = ifcopenshell.api.geometry.add_wall_representation(
            model,
            context=body_ctx,
            length=float(length),
            height=float(wall.height),
            offset=-0.5 * float(wall.thickness),
            thickness=float(wall.thickness),
        )
        ifcopenshell.api.geometry.assign_representation(
            model, product=ifc_wall, representation=wall_rep
        )
        ifcopenshell.api.spatial.assign_container(
            model, products=[ifc_wall], relating_structure=host_storey
        )
        wall_mat = _pose_matrix((float(u[0]), float(u[1])), p1)
        ifcopenshell.api.geometry.edit_object_placement(
            model, product=ifc_wall, matrix=wall_mat, is_si=True
        )

        qa_pset = ifcopenshell.api.pset.add_pset(model, product=ifc_wall, name="QAStatus")
        ifcopenshell.api.pset.edit_pset(
            model,
            pset=qa_pset,
            properties={
                "Status": str(wall.qa_status),
                "PctWithin2cm": float(wall.qa_pct_within_2cm),
                "ThicknessSource": str(wall.thickness_source),
            },
        )

        wall_by_id[wall.wall_id] = wall
        ifc_walls[wall.wall_id] = ifc_wall
        wall_geom_info[wall.wall_id] = (p1, u, length, host_storey)

    for door in doors:
        if door.host_wall_id not in ifc_walls:
            logger.warning(
                "Skipping door %s: host wall %s not found.", door.door_id, door.host_wall_id
            )
            continue
        if door.width <= 1e-4 or door.height <= 1e-4:
            logger.warning("Skipping degenerate door %s.", door.door_id)
            continue

        host_wall = wall_by_id[door.host_wall_id]
        host_ifc_wall = ifc_walls[door.host_wall_id]
        p1, u, wall_len, host_storey = wall_geom_info[door.host_wall_id]

        door_center_eff = restore_points_float64(
            np.array([door.insertion_xyz], dtype=np.float64),
            shift_metadata,
            coordinate_mode,
        )[0]

        eff_width = min(float(door.width), float(wall_len))
        u_center = float(np.dot(door_center_eff[:2] - p1[:2], u))
        u_start = float(np.clip(u_center - 0.5 * eff_width, 0.0, max(0.0, wall_len - eff_width)))
        op_origin_xy = p1[:2] + u_start * u

        expected_z_bot = float(p1[2]) + float(door.sill_height)
        if abs(float(door_center_eff[2]) - expected_z_bot) <= 1e-3:
            z_base = float(door_center_eff[2])
        else:
            z_base = expected_z_bot

        op_origin = np.array([op_origin_xy[0], op_origin_xy[1], z_base], dtype=np.float64)
        op_mat = _pose_matrix((float(u[0]), float(u[1])), op_origin)

        opening = ifcopenshell.api.root.create_entity(
            model,
            ifc_class="IfcOpeningElement",
            predefined_type="OPENING",
            name=f"OPEN-{door.door_id}",
        )
        op_thickness = float(host_wall.thickness) + 0.10
        op_rep = ifcopenshell.api.geometry.add_wall_representation(
            model,
            context=body_ctx,
            length=float(eff_width),
            height=float(door.height),
            offset=-0.5 * op_thickness,
            thickness=op_thickness,
        )
        ifcopenshell.api.geometry.assign_representation(
            model, product=opening, representation=op_rep
        )
        ifcopenshell.api.geometry.edit_object_placement(
            model, product=opening, matrix=op_mat, is_si=True
        )
        ifcopenshell.api.feature.add_feature(model, feature=opening, element=host_ifc_wall)

        ifc_door = ifcopenshell.api.root.create_entity(
            model, ifc_class="IfcDoor", predefined_type="DOOR", name=door.door_id
        )
        op_type = (
            "DOUBLE_DOOR_SINGLE_SWING"
            if door.family_hint == "Double-Flush"
            else "SINGLE_SWING_LEFT"
        )
        ifc_door.OverallWidth = float(eff_width)
        ifc_door.OverallHeight = float(door.height)
        ifc_door.OperationType = op_type

        door_rep = ifcopenshell.api.geometry.add_door_representation(
            model,
            context=body_ctx,
            overall_width=float(eff_width),
            overall_height=float(door.height),
            operation_type=op_type,
            lining_properties={
                "LiningDepth": float(host_wall.thickness),
                "LiningOffset": -0.5 * float(host_wall.thickness),
            },
        )
        ifcopenshell.api.geometry.assign_representation(
            model, product=ifc_door, representation=door_rep
        )
        ifcopenshell.api.spatial.assign_container(
            model, products=[ifc_door], relating_structure=host_storey
        )
        ifcopenshell.api.feature.add_filling(model, opening=opening, element=ifc_door)
        ifcopenshell.api.geometry.edit_object_placement(
            model, product=ifc_door, matrix=op_mat, is_si=True
        )

        door_state_pset = ifcopenshell.api.pset.add_pset(
            model, product=ifc_door, name="DoorState"
        )
        ifcopenshell.api.pset.edit_pset(
            model,
            pset=door_state_pset,
            properties={
                "State": str(door.door_state),
                "FamilyHint": str(door.family_hint),
                "Confidence": float(door.confidence),
            },
        )

        door_qa_pset = ifcopenshell.api.pset.add_pset(model, product=ifc_door, name="QAStatus")
        ifcopenshell.api.pset.edit_pset(
            model,
            pset=door_qa_pset,
            properties={
                "Status": str(door.qa_status),
                "PctWithin2cm": float(host_wall.qa_pct_within_2cm),
                "ThicknessSource": str(host_wall.thickness_source),
            },
        )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.write(str(out_path))

    if validate:
        jlog = ifcopenshell.validate.json_logger()
        ifcopenshell.validate.validate(str(out_path), jlog, express_rules=True)
        if jlog.statements:
            raise ValueError(f"IFC4 schema validation failed: {jlog.statements}")

    return out_path
