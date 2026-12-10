"""Typed pipeline configuration loader backed by configs/default.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class IngestConfig(BaseModel):
    expected_units: str = "meters"
    max_bbox_height_warn_m: float = 50.0
    default_gray_fill: float = 0.5


class PreprocessConfig(BaseModel):
    sor_nb_neighbors: int = 20
    sor_std_ratio: float = 2.0
    branch_a_voxel_m: float = 0.025
    branch_b_voxel_m: float = 0.005
    normal_radius_m: float = 0.05
    normal_max_nn: int = 30
    tangent_plane_k: int = 15
    prefer_existing_e57_normals: bool = True


class SemanticsConfig(BaseModel):
    model_id: str = "ptv1_s3dis"
    primary_checkpoint: str = "point-transformer.s3dis-area5.open3d"
    fallback_checkpoint: str = "randlanet.s3dis-area3.open3d"
    allow_fallback: bool = True
    use_fp16: bool = True
    auto_tune_gpu: bool = True
    max_vram_gb: float | Literal["auto"] | None = "auto"
    tile_size_m: float = 4.0
    tile_overlap_m: float = 1.0
    batch_size: int = 1
    ptv3_tile_size_m: float = 12.0
    ptv3_tile_overlap_m: float = 1.5
    ptv3_max_points_per_pass: int = 380_000
    ptv3_batch_max_tiles: int = 6
    ptv3_grid_size_m: float = 0.02
    geom_eigen_k: int = 20
    geom_planarity_min: float = 0.45
    superpoint_angle_deg: float = 12.0
    superpoint_plane_dist_m: float = 0.03
    superpoint_min_points: int = 12

    @field_validator("max_vram_gb", mode="before")
    @classmethod
    def _validate_max_vram_gb(cls, value: Any) -> float | Literal["auto"] | None:
        if value is None:
            return "auto"
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in ("auto", ""):
                return "auto"
            value = float(norm)
        fval = float(value)
        if fval <= 0.0:
            raise ValueError(f"max_vram_gb must be > 0 or 'auto', got {value}.")
        return fval


class GeometryConfig(BaseModel):
    z_bin_size_m: float = 0.02
    min_ceiling_height_m: float = 2.1
    slab_trim_m: float = 0.08
    wall_normal_nz_max: float = 0.25
    slice_heights_m: list[float] = Field(default_factory=lambda: [0.6, 1.3, 2.0])
    slice_band_m: float = 0.30
    ransac_dist_m: float = 0.015
    ransac_min_points: int = 500
    face_angle_tol_deg: float = 5.0
    face_offset_tol_m: float = 0.03
    opposing_dot_max: float = -0.98
    thickness_range_m: list[float] = Field(default_factory=lambda: [0.08, 0.45])
    default_single_wall_thickness_m: float = 0.20
    corner_snap_radius_m: float = 0.35


class OpeningsConfig(BaseModel):
    wall_gather_half_width_m: float = 0.15
    grid_res_m: float = 0.01
    door_width_range_m: list[float] = Field(default_factory=lambda: [0.70, 2.20])
    door_height_range_m: list[float] = Field(default_factory=lambda: [1.90, 2.45])
    door_z_bot_max_m: float = 0.10
    closed_recess_range_m: list[float] = Field(default_factory=lambda: [0.02, 0.08])
    closed_door_prob_min: float = 0.35
    double_door_width_m: float = 1.30


class QAConfig(BaseModel):
    pass_within_2cm_pct: float = 90.0


class PipelineConfig(BaseModel):
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    semantics: SemanticsConfig = Field(default_factory=SemanticsConfig)
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    openings: OpeningsConfig = Field(default_factory=OpeningsConfig)
    qa: QAConfig = Field(default_factory=QAConfig)


def load_config(path: str | Path | None = None) -> PipelineConfig:
    """Load configuration from YAML file, falling back to built-in defaults."""
    if path is None:
        default_path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
        if not default_path.exists():
            return PipelineConfig()
        path = default_path
    data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return PipelineConfig.model_validate(data)
