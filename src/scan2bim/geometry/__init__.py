"""Stage 3: Storey detection, wall plane extraction, and topological corner snapping."""

from scan2bim.geometry.corner_graph import (
    CornerGraphResult,
    build_corner_graph_and_snap,
)
from scan2bim.geometry.storey_detector import (
    StoreyDetectionResult,
    detect_storeys,
    trim_storey_slab_bands,
)
from scan2bim.geometry.wall_extractor import (
    WallCandidate,
    extract_walls_for_storey,
)

__all__ = [
    "CornerGraphResult",
    "StoreyDetectionResult",
    "WallCandidate",
    "build_corner_graph_and_snap",
    "detect_storeys",
    "extract_walls_for_storey",
    "trim_storey_slab_bands",
]
