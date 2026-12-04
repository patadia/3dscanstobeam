"""Stage 5d: Revit API BIM JSON payload builder and float64 shift restoration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from scan2bim.ingest.e57_loader import restore_global_shift
from scan2bim.schemas import (
    DoorElement,
    RevitBIMPayload,
    ShiftMetadata,
    StoreyModel,
    WallElement,
)

VALID_COORDINATE_MODES = ("local_shifted", "world_restored")


def validate_coordinate_context(
    coordinate_mode: str,
    shift_metadata: ShiftMetadata,
) -> np.ndarray:
    """Validate coordinate_mode and return float64 global shift vector."""
    if coordinate_mode not in VALID_COORDINATE_MODES:
        raise ValueError(
            f"Unsupported coordinate_mode={coordinate_mode!r}; "
            f"expected one of {VALID_COORDINATE_MODES}."
        )
    shift_arr = np.asarray(shift_metadata.global_shift_float64, dtype=np.float64)
    if coordinate_mode == "world_restored" and (
        shift_arr.shape != (3,) or not np.all(np.isfinite(shift_arr))
    ):
        raise ValueError(
            "shift_metadata.global_shift_float64 must contain 3 finite values "
            "for world_restored export."
        )
    return shift_arr


def restore_points_float64(
    points: np.ndarray,
    shift_metadata: ShiftMetadata,
    coordinate_mode: Literal["local_shifted", "world_restored"],
) -> np.ndarray:
    """Restore (N, 3) float64 points using global_shift when world_restored is requested."""
    validate_coordinate_context(coordinate_mode, shift_metadata)
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) points array, got shape {pts.shape}.")
    if coordinate_mode == "local_shifted" or len(pts) == 0:
        return pts.copy()
    return restore_global_shift(pts, shift_metadata)


def build_revit_payload(
    project_id: str,
    storeys: list[StoreyModel],
    walls: list[WallElement],
    doors: list[DoorElement],
    shift_metadata: ShiftMetadata,
    *,
    coordinate_mode: Literal["local_shifted", "world_restored"] = "local_shifted",
    elements: list[dict[str, Any]] | None = None,
    scene_graph: dict[str, Any] | None = None,
) -> RevitBIMPayload:
    """Build a RevitBIMPayload without mutating input models."""
    validate_coordinate_context(coordinate_mode, shift_metadata)

    if coordinate_mode == "world_restored":
        out_storeys: list[StoreyModel] = []
        for storey in storeys:
            z_pts = restore_points_float64(
                np.array(
                    [[0.0, 0.0, storey.z_floor], [0.0, 0.0, storey.z_ceiling]],
                    dtype=np.float64,
                ),
                shift_metadata,
                coordinate_mode,
            )
            out_storeys.append(
                storey.model_copy(
                    update={
                        "z_floor": float(z_pts[0, 2]),
                        "z_ceiling": float(z_pts[1, 2]),
                    }
                )
            )

        out_walls: list[WallElement] = []
        for wall in walls:
            endpts = restore_points_float64(
                np.array([wall.start_xyz, wall.end_xyz], dtype=np.float64),
                shift_metadata,
                coordinate_mode,
            )
            out_walls.append(
                wall.model_copy(
                    update={
                        "start_xyz": (
                            float(endpts[0, 0]),
                            float(endpts[0, 1]),
                            float(endpts[0, 2]),
                        ),
                        "end_xyz": (
                            float(endpts[1, 0]),
                            float(endpts[1, 1]),
                            float(endpts[1, 2]),
                        ),
                    }
                )
            )

        out_doors: list[DoorElement] = []
        for door in doors:
            ins = restore_points_float64(
                np.array([door.insertion_xyz], dtype=np.float64),
                shift_metadata,
                coordinate_mode,
            )
            out_doors.append(
                door.model_copy(
                    update={
                        "insertion_xyz": (
                            float(ins[0, 0]),
                            float(ins[0, 1]),
                            float(ins[0, 2]),
                        )
                    }
                )
            )
    else:
        out_storeys = [s.model_copy() for s in storeys]
        out_walls = [w.model_copy() for w in walls]
        out_doors = [d.model_copy() for d in doors]

    return RevitBIMPayload(
        schema_version="1.0",
        project_id=project_id,
        units=shift_metadata.units,
        coordinate_mode=coordinate_mode,
        global_shift_float64=shift_metadata.global_shift_float64,
        storeys=out_storeys,
        walls=out_walls,
        doors=out_doors,
        elements=[dict(item) for item in elements] if elements is not None else [],
        scene_graph=dict(scene_graph) if scene_graph is not None else {},
    )


def export_revit_json(
    payload: RevitBIMPayload,
    output_path: str | Path,
) -> Path:
    """Serialize a RevitBIMPayload to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    return out
