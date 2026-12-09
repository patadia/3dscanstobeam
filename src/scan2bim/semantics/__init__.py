"""Stage 2: Multi-model 3D semantic segmentation and Branch B label transfer."""

from scan2bim.semantics.geometric_florent import (
    EigenDescriptors,
    SuperpointPartition,
    compute_eigen_descriptors,
    infer_hybrid_ptv3_superpoint,
    infer_ransac_eigen_geom,
    infer_superpoint_region_growing,
    segment_region_growing_superpoints,
)
from scan2bim.semantics.label_transfer import (
    BEAM_CLASS_ID,
    COLUMN_CLASS_ID,
    WINDOW_CLASS_ID,
    LabelTransferResult,
    export_classified_laz,
    transfer_labels_to_branch_b,
)
from scan2bim.semantics.ptv3_infer import infer_ptv3_tiled
from scan2bim.semantics.registry import (
    DEFAULT_MODEL_ORDER,
    MODEL_CATALOG,
    ModelSpec,
    ModelStatus,
    get_model_spec,
    list_models_status,
    resolve_model_id,
)
from scan2bim.semantics.router import infer_semantics_tiled
from scan2bim.semantics.s3dis_infer import (
    S3DIS_CLASSES,
    InferenceResult,
    infer_s3dis_tiled,
)
from scan2bim.semantics.taxonomy import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_CLASSES,
    CANONICAL_PALETTE,
    GEOMETRIC_BIM_CLASS_NAMES,
    SCANNET20_CLASS_NAMES,
    map_raw_probs_to_canonical,
    recover_ceiling_from_geometry,
)

__all__ = [
    "BEAM_CLASS_ID",
    "CANONICAL_CLASSES",
    "CANONICAL_CLASS_NAMES",
    "CANONICAL_PALETTE",
    "COLUMN_CLASS_ID",
    "DEFAULT_MODEL_ORDER",
    "EigenDescriptors",
    "GEOMETRIC_BIM_CLASS_NAMES",
    "InferenceResult",
    "LabelTransferResult",
    "MODEL_CATALOG",
    "ModelSpec",
    "ModelStatus",
    "S3DIS_CLASSES",
    "SCANNET20_CLASS_NAMES",
    "SuperpointPartition",
    "WINDOW_CLASS_ID",
    "compute_eigen_descriptors",
    "export_classified_laz",
    "get_model_spec",
    "infer_hybrid_ptv3_superpoint",
    "infer_ptv3_tiled",
    "infer_ransac_eigen_geom",
    "infer_s3dis_tiled",
    "infer_semantics_tiled",
    "infer_superpoint_region_growing",
    "list_models_status",
    "map_raw_probs_to_canonical",
    "recover_ceiling_from_geometry",
    "resolve_model_id",
    "segment_region_growing_superpoints",
    "transfer_labels_to_branch_b",
]
