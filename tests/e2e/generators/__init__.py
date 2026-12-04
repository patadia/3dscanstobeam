"""Public exports for E2E synthetic generators, scene builders, and validators."""

from __future__ import annotations

from tests.e2e.generators.e57_writer import write_synthetic_e57
from tests.e2e.generators.scene_builder import (
    S3DIS_CLASSES,
    ClutterBox,
    GroundTruthDoor,
    GroundTruthScene,
    GroundTruthStorey,
    GroundTruthWall,
    apply_global_shift_to_scene,
    build_door_test_scene,
    build_multi_room_scene,
    build_multi_storey_scene,
    build_semantic_clutter_scene,
    build_single_room_scene,
)
from tests.e2e.generators.validators import (
    REQUIRED_DXF_LAYERS,
    match_doors_to_ground_truth,
    match_walls_to_ground_truth,
    validate_classified_laz,
    validate_dxf_file,
    validate_ifc4_file,
    validate_qa_report_file,
    validate_revit_payload_file,
)

__all__ = [
    "REQUIRED_DXF_LAYERS",
    "S3DIS_CLASSES",
    "ClutterBox",
    "GroundTruthDoor",
    "GroundTruthScene",
    "GroundTruthStorey",
    "GroundTruthWall",
    "apply_global_shift_to_scene",
    "build_door_test_scene",
    "build_multi_room_scene",
    "build_multi_storey_scene",
    "build_semantic_clutter_scene",
    "build_single_room_scene",
    "match_doors_to_ground_truth",
    "match_walls_to_ground_truth",
    "validate_classified_laz",
    "validate_dxf_file",
    "validate_ifc4_file",
    "validate_qa_report_file",
    "validate_revit_payload_file",
    "write_synthetic_e57",
]
