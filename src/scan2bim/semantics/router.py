"""Unified Stage 2a semantic segmentation router across all registered backends."""

from __future__ import annotations

import logging
from typing import Any

from scan2bim.config import SemanticsConfig
from scan2bim.schemas import PointCloudBatch
from scan2bim.semantics.geometric_florent import (
    infer_hybrid_ptv3_superpoint,
    infer_ransac_eigen_geom,
    infer_superpoint_region_growing,
)
from scan2bim.semantics.ptv3_infer import infer_ptv3_tiled
from scan2bim.semantics.registry import get_model_spec, resolve_model_id
from scan2bim.semantics.s3dis_infer import InferenceResult, infer_s3dis_tiled

logger = logging.getLogger(__name__)


def infer_semantics_tiled(
    branch_a: PointCloudBatch,
    cfg: SemanticsConfig | None = None,
    *,
    model_id: str | None = None,
    branch_b: PointCloudBatch | None = None,
    device: str | None = None,
    checkpoint: str | None = None,
    progress_callback: Any | None = None,
) -> InferenceResult:
    """Dispatch Stage 2a semantic segmentation to the requested model backend.

    When `model_id` is omitted, uses `checkpoint` (if provided) or `cfg.model_id`.
    Legacy checkpoints (e.g., local test directories or custom HuggingFace S3DIS repos)
    bypass catalog lookup and route straight to `infer_s3dis_tiled`.
    """
    cfg = cfg or SemanticsConfig()

    if model_id is None and checkpoint is not None:
        try:
            model_id = resolve_model_id(checkpoint)
        except KeyError:
            return infer_s3dis_tiled(
                branch_a,
                cfg,
                device=device,
                checkpoint=checkpoint,
                progress_callback=progress_callback,
            )

    chosen_id = resolve_model_id(model_id or cfg.model_id)
    spec = get_model_spec(chosen_id)

    if spec.backend == "pure_pytorch_s3dis":
        ckpt = checkpoint or spec.checkpoint_or_preset
        if chosen_id == "ptv1_s3dis" and not checkpoint:
            return infer_s3dis_tiled(
                branch_a, cfg, device=device, progress_callback=progress_callback
            )
        return infer_s3dis_tiled(
            branch_a, cfg, device=device, checkpoint=ckpt, progress_callback=progress_callback
        )

    if spec.backend == "ptv3_foundation":
        return infer_ptv3_tiled(
            branch_a,
            model_id=spec.model_id,
            branch_b=branch_b,
            cfg=cfg,
            device=device,
            progress_callback=progress_callback,
        )

    if spec.backend == "florent_poux_geom":
        if spec.model_id == "superpoint_region_growing":
            return infer_superpoint_region_growing(
                branch_a, branch_b=branch_b, cfg=cfg, progress_callback=progress_callback
            )
        return infer_ransac_eigen_geom(
            branch_a, branch_b=branch_b, cfg=cfg, progress_callback=progress_callback
        )

    if spec.backend == "hybrid_ptv3_superpoint":
        return infer_hybrid_ptv3_superpoint(
            branch_a,
            branch_b=branch_b,
            cfg=cfg,
            device=device,
            progress_callback=progress_callback,
        )

    raise ValueError(f"Unsupported segmentation backend: {spec.backend!r}")
