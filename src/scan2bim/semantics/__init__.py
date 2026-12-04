"""Stage 2: Zero-shot S3DIS semantic segmentation and Branch B label transfer."""

from scan2bim.semantics.label_transfer import (
    LabelTransferResult,
    export_classified_laz,
    transfer_labels_to_branch_b,
)
from scan2bim.semantics.s3dis_infer import (
    S3DIS_CLASSES,
    InferenceResult,
    infer_s3dis_tiled,
)

__all__ = [
    "InferenceResult",
    "LabelTransferResult",
    "S3DIS_CLASSES",
    "export_classified_laz",
    "infer_s3dis_tiled",
    "transfer_labels_to_branch_b",
]
