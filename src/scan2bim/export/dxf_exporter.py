"""Stage 5c: Layered 2D CAD DXF exporter with float64 global-shift restoration."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Literal

import ezdxf
import numpy as np

from scan2bim.export.revit_json import restore_points_float64, validate_coordinate_context
from scan2bim.schemas import DoorElement, ShiftMetadata, WallElement

logger = logging.getLogger(__name__)

DXF_LAYERS: tuple[tuple[str, int, str], ...] = (
    ("A-WALL-CORE", 7, "Continuous"),
    ("A-WALL-CENTER", 1, "DASHED"),
    ("A-DOOR", 3, "Continuous"),
    ("A-DOOR-SWING", 4, "DASHED"),
    ("A-QA-FLAG", 2, "Continuous"),
)


def export_dxf(
    walls: list[WallElement],
    doors: list[DoorElement],
    shift_metadata: ShiftMetadata,
    output_path: str | Path,
    *,
    wall_polygons: dict[str, Any] | None = None,
    coordinate_mode: Literal["local_shifted", "world_restored"] = "world_restored",
) -> Path:
    """Export layered 2D CAD DXF with wall footprints, centerlines, door swings, and QA flags."""
    shift_vec = validate_coordinate_context(coordinate_mode, shift_metadata)
    shift_xy = (
        shift_vec[:2] if coordinate_mode == "world_restored" else np.zeros(2, dtype=np.float64)
    )

    doc = ezdxf.new("R2010", setup=True, units=ezdxf.units.M)
    doc.header["$INSUNITS"] = ezdxf.units.M

    for layer_name, color, linetype in DXF_LAYERS:
        if layer_name not in doc.layers:
            doc.layers.add(layer_name, color=color, linetype=linetype)

    msp = doc.modelspace()
    wall_frame_by_id: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for wall in walls:
        pts = restore_points_float64(
            np.array([wall.start_xyz, wall.end_xyz], dtype=np.float64),
            shift_metadata,
            coordinate_mode,
        )
        p1_xy = pts[0, :2]
        p2_xy = pts[1, :2]
        delta = p2_xy - p1_xy
        length = float(np.linalg.norm(delta))
        if length < 1e-9:
            logger.warning("Skipping degenerate wall %s in DXF export.", wall.wall_id)
            continue

        u = delta / length
        n = np.array([-u[1], u[0]], dtype=np.float64)
        wall_frame_by_id[wall.wall_id] = (u, n, float(wall.thickness))

        msp.add_line(
            (float(p1_xy[0]), float(p1_xy[1])),
            (float(p2_xy[0]), float(p2_xy[1])),
            dxfattribs={"layer": "A-WALL-CENTER"},
        )

        if wall_polygons is not None and wall.wall_id in wall_polygons:
            poly = wall_polygons[wall.wall_id]
            raw_ring = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
            if raw_ring.ndim == 2 and raw_ring.shape[1] >= 2 and len(raw_ring) >= 3:
                ring_xy = raw_ring[:, :2] + shift_xy[None, :]
                msp.add_lwpolyline(
                    [(float(x), float(y)) for x, y in ring_xy],
                    close=True,
                    dxfattribs={"layer": "A-WALL-CORE"},
                )
        else:
            half_t = 0.5 * float(wall.thickness)
            corners = [
                p1_xy - half_t * n,
                p2_xy - half_t * n,
                p2_xy + half_t * n,
                p1_xy + half_t * n,
            ]
            msp.add_lwpolyline(
                [(float(c[0]), float(c[1])) for c in corners],
                close=True,
                dxfattribs={"layer": "A-WALL-CORE"},
            )

        if wall.qa_status == "REVIEW_REQUIRED":
            mid = 0.5 * (p1_xy + p2_xy)
            msp.add_circle(
                (float(mid[0]), float(mid[1])),
                radius=0.25,
                dxfattribs={"layer": "A-QA-FLAG"},
            )
            msp.add_text(
                f"REVIEW:{wall.wall_id}",
                height=0.15,
                dxfattribs={"layer": "A-QA-FLAG"},
            ).set_placement((float(mid[0]) + 0.30, float(mid[1]) + 0.30))

    for door in doors:
        center_eff = restore_points_float64(
            np.array([door.insertion_xyz], dtype=np.float64),
            shift_metadata,
            coordinate_mode,
        )[0]
        center_xy = center_eff[:2]
        if door.host_wall_id in wall_frame_by_id:
            u, n, wall_t = wall_frame_by_id[door.host_wall_id]
        else:
            u = np.array([1.0, 0.0], dtype=np.float64)
            n = np.array([0.0, 1.0], dtype=np.float64)
            wall_t = 0.20

        w = float(door.width)
        if w <= 1e-4:
            continue

        theta_deg = math.degrees(math.atan2(float(u[1]), float(u[0])))
        half_t = 0.5 * wall_t

        # Draw door jamb ticks across host wall thickness.
        for jamb_sign in (-1.0, 1.0):
            jamb_pt = center_xy + jamb_sign * 0.5 * w * u
            j_a = jamb_pt - half_t * n
            j_b = jamb_pt + half_t * n
            msp.add_line(
                (float(j_a[0]), float(j_a[1])),
                (float(j_b[0]), float(j_b[1])),
                dxfattribs={"layer": "A-DOOR"},
            )

        if door.family_hint == "Double-Flush":
            half_w = 0.5 * w
            hinge_l = center_xy - half_w * u
            hinge_r = center_xy + half_w * u
            tip_l = hinge_l + half_w * n
            tip_r = hinge_r + half_w * n
            msp.add_line(
                (float(hinge_l[0]), float(hinge_l[1])),
                (float(tip_l[0]), float(tip_l[1])),
                dxfattribs={"layer": "A-DOOR"},
            )
            msp.add_line(
                (float(hinge_r[0]), float(hinge_r[1])),
                (float(tip_r[0]), float(tip_r[1])),
                dxfattribs={"layer": "A-DOOR"},
            )
            msp.add_arc(
                center=(float(hinge_l[0]), float(hinge_l[1])),
                radius=half_w,
                start_angle=theta_deg,
                end_angle=theta_deg + 90.0,
                dxfattribs={"layer": "A-DOOR-SWING"},
            )
            msp.add_arc(
                center=(float(hinge_r[0]), float(hinge_r[1])),
                radius=half_w,
                start_angle=theta_deg + 90.0,
                end_angle=theta_deg + 180.0,
                dxfattribs={"layer": "A-DOOR-SWING"},
            )
        else:
            hinge = center_xy - 0.5 * w * u
            tip = hinge + w * n
            msp.add_line(
                (float(hinge[0]), float(hinge[1])),
                (float(tip[0]), float(tip[1])),
                dxfattribs={"layer": "A-DOOR"},
            )
            msp.add_arc(
                center=(float(hinge[0]), float(hinge[1])),
                radius=w,
                start_angle=theta_deg,
                end_angle=theta_deg + 90.0,
                dxfattribs={"layer": "A-DOOR-SWING"},
            )

        if door.qa_status == "REVIEW_REQUIRED":
            msp.add_circle(
                (float(center_xy[0]), float(center_xy[1])),
                radius=0.20,
                dxfattribs={"layer": "A-QA-FLAG"},
            )
            msp.add_text(
                f"REVIEW:{door.door_id}",
                height=0.15,
                dxfattribs={"layer": "A-QA-FLAG"},
            ).set_placement((float(center_xy[0]) + 0.25, float(center_xy[1]) + 0.25))

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(out_path))
    return out_path
