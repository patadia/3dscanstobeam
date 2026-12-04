"""Pydantic v2 data contracts shared across all Scan-to-BIM pipeline stages."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class ShiftMetadata(BaseModel):
    """Persisted float64 global coordinate offset subtracted at ingestion."""

    source_file: str
    units: Literal["meters"] = "meters"
    global_shift_float64: tuple[float, float, float]
    has_rgb: bool
    scanner_pose_count: int
    warnings: list[str] = Field(default_factory=list)


class ScannerPose(BaseModel):
    """Structured E57 scanner pose header in world coordinates (meters)."""

    scan_index: int
    translation: tuple[float, float, float]
    rotation_matrix: list[list[float]] = Field(
        default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    point_count: int = 0


class PointCloudBatch(BaseModel):
    """In-memory point cloud representation preserving float64 XYZ coordinates."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    xyz: np.ndarray
    rgb: np.ndarray
    normals: np.ndarray | None = None
    intensity: np.ndarray | None = None
    scan_indices: np.ndarray | None = None
    semantic_labels: np.ndarray | None = None
    semantic_probs: np.ndarray | None = None


class IngestedScan(BaseModel):
    """Output contract of Stage 1a (e57_loader.py)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    cloud: PointCloudBatch
    poses: list[ScannerPose]
    shift_metadata: ShiftMetadata


class DualBranchResult(BaseModel):
    """Output contract of Stage 1b (dual_branch.py)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    branch_a: PointCloudBatch
    branch_b: PointCloudBatch
    raw_point_count: int
    denoised_point_count: int
    branch_a_voxel_m: float
    branch_b_voxel_m: float
    normal_orientation_method: str


class StoreyModel(BaseModel):
    storey_id: str
    name: str
    z_floor: float
    z_ceiling: float


class QAElementMetrics(BaseModel):
    element_id: str
    element_type: Literal["wall", "door"]
    rmse_m: float
    p90_error_m: float
    pct_within_2cm: float
    pct_within_5cm: float
    qa_status: Literal["PASS", "REVIEW_REQUIRED"]


class WallElement(BaseModel):
    wall_id: str
    storey_id: str
    start_xyz: tuple[float, float, float]
    end_xyz: tuple[float, float, float]
    height: float
    thickness: float
    thickness_source: Literal["measured_dual_face", "inferred_default"]
    qa_pct_within_2cm: float = 100.0
    qa_status: Literal["PASS", "REVIEW_REQUIRED"] = "PASS"


class DoorElement(BaseModel):
    door_id: str
    host_wall_id: str
    family_hint: Literal["Single-Flush", "Double-Flush"]
    insertion_xyz: tuple[float, float, float]
    width: float
    height: float
    sill_height: float
    door_state: Literal["open", "closed"]
    confidence: float
    qa_status: Literal["PASS", "REVIEW_REQUIRED"] = "PASS"


class RevitBIMPayload(BaseModel):
    """Final BIM JSON contract for Revit C# add-in + Phase 2 scene-graph hooks."""

    schema_version: str = "1.0"
    project_id: str
    units: Literal["meters"] = "meters"
    coordinate_mode: Literal["local_shifted", "world_restored"] = "local_shifted"
    global_shift_float64: tuple[float, float, float]
    storeys: list[StoreyModel] = Field(default_factory=list)
    walls: list[WallElement] = Field(default_factory=list)
    doors: list[DoorElement] = Field(default_factory=list)
    elements: list[dict[str, Any]] = Field(default_factory=list)
    scene_graph: dict[str, Any] = Field(default_factory=dict)
