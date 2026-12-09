"""Unified model catalog and runtime availability checks for multi-model segmentation."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

ModelFamily = Literal[
    "ptv3_foundation",
    "classic_dl_s3dis",
    "florent_poux_geometric",
    "hybrid",
]

ModelBackend = Literal[
    "pure_pytorch_s3dis",
    "ptv3_foundation",
    "florent_poux_geom",
    "hybrid_ptv3_superpoint",
]


class ModelSpec(BaseModel):
    """Metadata and execution contract for a supported segmentation model."""

    model_id: str
    display_name: str
    family: ModelFamily
    backend: ModelBackend
    taxonomy: Literal["s3dis_13", "scannet_20", "geometric_6"]
    checkpoint_or_preset: str
    head: str | None = None
    requires_normals: bool = False
    supports_gpu: bool = True
    vram_estimate_gb: float = 0.0
    reference: str
    description: str


MODEL_CATALOG: dict[str, ModelSpec] = {
    "ptv1_s3dis": ModelSpec(
        model_id="ptv1_s3dis",
        display_name="Point Transformer v1 (S3DIS)",
        family="classic_dl_s3dis",
        backend="pure_pytorch_s3dis",
        taxonomy="s3dis_13",
        checkpoint_or_preset="point-transformer.s3dis-area5.open3d",
        requires_normals=False,
        supports_gpu=True,
        vram_estimate_gb=2.2,
        reference="Open3D-ML / torch-pointcloud S3DIS Area-5 (67.7% mIoU)",
        description=(
            "Vector-attention Point Transformer v1 trained natively on S3DIS 13 indoor classes "
            "using pure PyTorch k-NN blocks."
        ),
    ),
    "randlanet_s3dis": ModelSpec(
        model_id="randlanet_s3dis",
        display_name="RandLA-Net (S3DIS)",
        family="classic_dl_s3dis",
        backend="pure_pytorch_s3dis",
        taxonomy="s3dis_13",
        checkpoint_or_preset="randlanet.s3dis-area3.open3d",
        requires_normals=False,
        supports_gpu=True,
        vram_estimate_gb=1.8,
        reference="Open3D-ML / torch-pointcloud S3DIS Area-3 (70.4% mIoU)",
        description=(
            "Fast dilated local-spatial-encoding segmentation baseline with low VRAM footprint."
        ),
    ),
    "ptv3_scannet": ModelSpec(
        model_id="ptv3_scannet",
        display_name="Point Transformer v3 (ScanNet-20)",
        family="ptv3_foundation",
        backend="ptv3_foundation",
        taxonomy="scannet_20",
        checkpoint_or_preset="ptv3_scannet",
        head="scannet20",
        requires_normals=True,
        supports_gpu=True,
        vram_estimate_gb=3.2,
        reference="Wu et al. CVPR 2024 | Pointcept/PointTransformerV3 (77.0 val mIoU)",
        description=(
            "Serialized space-filling curve attention U-Net decoder (PTv3) on ScanNet-20 "
            "with geometric ceiling recovery."
        ),
    ),
    "sonata_scannet20": ModelSpec(
        model_id="sonata_scannet20",
        display_name="PTv3 Sonata (SSL + ScanNet-20)",
        family="ptv3_foundation",
        backend="ptv3_foundation",
        taxonomy="scannet_20",
        checkpoint_or_preset="sonata",
        head="scannet20",
        requires_normals=True,
        supports_gpu=True,
        vram_estimate_gb=3.8,
        reference="Wu et al. CVPR 2025 Highlight | facebook/sonata",
        description=(
            "Self-supervised PTv3 encoder trained across 140k scans to resist geometric shortcuts, "
            "paired with ScanNet-20 linear probe."
        ),
    ),
    "concerto_scannet20": ModelSpec(
        model_id="concerto_scannet20",
        display_name="PTv3 Concerto Large (2D-3D SSL)",
        family="ptv3_foundation",
        backend="ptv3_foundation",
        taxonomy="scannet_20",
        checkpoint_or_preset="concerto_large",
        head="scannet20",
        requires_normals=True,
        supports_gpu=True,
        vram_estimate_gb=4.6,
        reference="Zhang et al. NeurIPS 2025 | Pointcept/Concerto",
        description=(
            "Joint 2D-3D self-supervised PTv3 Large backbone (208M params) with ScanNet-20 head."
        ),
    ),
    "utonia_scannet20": ModelSpec(
        model_id="utonia_scannet20",
        display_name="PTv3 Utonia (3D RoPE Unified)",
        family="ptv3_foundation",
        backend="ptv3_foundation",
        taxonomy="scannet_20",
        checkpoint_or_preset="utonia",
        head="scannet20",
        requires_normals=True,
        supports_gpu=True,
        vram_estimate_gb=4.1,
        reference="Zhang et al. ICML 2026 | Pointcept/Utonia",
        description=(
            "Cross-domain PTv3 encoder with 3D rotary positional encoding (RoPE) and ScanNet-20 "
            "segmentation head."
        ),
    ),
    "ransac_eigen_geom": ModelSpec(
        model_id="ransac_eigen_geom",
        display_name="Florent Poux RANSAC + Eigenvalue",
        family="florent_poux_geometric",
        backend="florent_poux_geom",
        taxonomy="geometric_6",
        checkpoint_or_preset="ransac_eigen",
        requires_normals=True,
        supports_gpu=False,
        vram_estimate_gb=0.0,
        reference="Dr. Florent Poux | 3D Data Science with Python & Open3D Tutorials",
        description=(
            "Zero-weight unsupervised pipeline combining local PCA covariance eigenvalues "
            "(planarity/verticality/linearity), iterative RANSAC planes, and DBSCAN clustering."
        ),
    ),
    "superpoint_region_growing": ModelSpec(
        model_id="superpoint_region_growing",
        display_name="Florent Poux Superpoint Region Growing",
        family="florent_poux_geometric",
        backend="florent_poux_geom",
        taxonomy="geometric_6",
        checkpoint_or_preset="superpoint_rg",
        requires_normals=True,
        supports_gpu=False,
        vram_estimate_gb=0.0,
        reference="Florent Poux & Superpoint Concepts | Native Windows Pure-Python",
        description=(
            "Groups points into planar, normal-consistent geometric superpoints before assigning "
            "clean architectural wall/floor/ceiling/clutter labels."
        ),
    ),
    "hybrid_ptv3_superpoint": ModelSpec(
        model_id="hybrid_ptv3_superpoint",
        display_name="Hybrid PTv3 Sonata + Superpoint",
        family="hybrid",
        backend="hybrid_ptv3_superpoint",
        taxonomy="scannet_20",
        checkpoint_or_preset="sonata",
        head="scannet20",
        requires_normals=True,
        supports_gpu=True,
        vram_estimate_gb=3.8,
        reference="PTv3 Sonata SSL + Florent Poux Superpoint & Planarity Regularization",
        description=(
            "Pools PTv3 Sonata semantic probabilities inside geometric region-growing superpoints "
            "and recovers ceilings for crisp BIM walls and doors."
        ),
    ),
}

DEFAULT_MODEL_ORDER: tuple[str, ...] = (
    "sonata_scannet20",
    "ptv3_scannet",
    "concerto_scannet20",
    "utonia_scannet20",
    "hybrid_ptv3_superpoint",
    "ptv1_s3dis",
    "randlanet_s3dis",
    "ransac_eigen_geom",
    "superpoint_region_growing",
)

# Map legacy HuggingFace/config checkpoint specs -> canonical model_id
CHECKPOINT_ALIASES: dict[str, str] = {
    "point-transformer.s3dis-area5.open3d": "ptv1_s3dis",
    "torch-pointcloud/point-transformer.s3dis-area5.open3d": "ptv1_s3dis",
    "randlanet.s3dis-area3.open3d": "randlanet_s3dis",
    "torch-pointcloud/randlanet.s3dis-area3.open3d": "randlanet_s3dis",
    "ptv3_scannet": "ptv3_scannet",
    "sonata": "sonata_scannet20",
    "concerto": "concerto_scannet20",
    "concerto_large": "concerto_scannet20",
    "utonia": "utonia_scannet20",
    "ransac_eigen": "ransac_eigen_geom",
    "superpoint_rg": "superpoint_region_growing",
}


class ModelStatus(BaseModel):
    """Serialized model entry returned to CLI and Web UI."""

    spec: ModelSpec
    available: bool
    cached: bool
    reason: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


def resolve_model_id(name_or_checkpoint: str) -> str:
    """Resolve a model_id or legacy checkpoint string to a canonical MODEL_CATALOG key."""
    key = name_or_checkpoint.strip()
    if key in MODEL_CATALOG:
        return key
    if key in CHECKPOINT_ALIASES:
        return CHECKPOINT_ALIASES[key]
    raise KeyError(
        f"Unknown segmentation model {name_or_checkpoint!r}. "
        f"Available models: {sorted(MODEL_CATALOG)}"
    )


def get_model_spec(model_id: str) -> ModelSpec:
    """Return the ModelSpec for a model_id or known checkpoint alias."""
    return MODEL_CATALOG[resolve_model_id(model_id)]


def _s3dis_cached(checkpoint_spec: str, cache_dir: Path | None = None) -> bool:
    local = Path(checkpoint_spec)
    if local.is_dir():
        return (local / "config.json").exists() and (local / "model.safetensors").exists()
    root = cache_dir or (Path.home() / ".cache" / "scan2bim" / "models")
    repo_id = checkpoint_spec if "/" in checkpoint_spec else f"torch-pointcloud/{checkpoint_spec}"
    model_dir = root / repo_id.replace("/", "--")
    return (model_dir / "config.json").exists() and (model_dir / "model.safetensors").exists()


def _ptv3_pkg_available() -> bool:
    return importlib.util.find_spec("point_transformer_v3") is not None


def _ptv3_weights_cached(preset_name: str, head_name: str | None) -> bool:
    if not _ptv3_pkg_available():
        return False
    try:
        from huggingface_hub import try_to_load_from_cache
        from point_transformer_v3.presets import get_preset

        preset = get_preset(preset_name)
        files_to_check = []
        if preset.weights is not None:
            w = preset.weights
            files_to_check.append((w.repo, w.file, w.revision, w.legacy_paths))
        if head_name and head_name in preset.heads:
            hw = preset.heads[head_name].weights
            if hw is not None:
                files_to_check.append((hw.repo, hw.file, hw.revision, hw.legacy_paths))

        for repo, filename, revision, legacy_paths in files_to_check:
            legacy_hit = any(Path(lp).expanduser().is_file() for lp in legacy_paths)
            if legacy_hit:
                continue
            cached = try_to_load_from_cache(repo_id=repo, filename=filename, revision=revision)
            if not isinstance(cached, str) or not Path(cached).is_file():
                return False
        return True
    except Exception:
        return False


def list_models_status() -> list[ModelStatus]:
    """Return runtime availability & local weight-cache status for all models."""
    ptv3_installed = _ptv3_pkg_available()
    statuses: list[ModelStatus] = []
    for mid in DEFAULT_MODEL_ORDER:
        spec = MODEL_CATALOG[mid]
        if spec.backend == "pure_pytorch_s3dis":
            cached = _s3dis_cached(spec.checkpoint_or_preset)
            statuses.append(ModelStatus(spec=spec, available=True, cached=cached))
        elif spec.backend == "florent_poux_geom":
            statuses.append(ModelStatus(spec=spec, available=True, cached=True))
        else:
            if not ptv3_installed:
                statuses.append(
                    ModelStatus(
                        spec=spec,
                        available=False,
                        cached=False,
                        reason=(
                            "Install optional deps: pip install point-transformer-v3"
                        ),
                    )
                )
            else:
                cached = _ptv3_weights_cached(spec.checkpoint_or_preset, spec.head)
                statuses.append(
                    ModelStatus(
                        spec=spec,
                        available=True,
                        cached=cached,
                        reason=None if cached else "Weights download from HuggingFace on first run",
                    )
                )
    return statuses
