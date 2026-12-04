"""Shared pytest configuration, marker registration, and fixtures for E2E tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from scan2bim.config import IngestConfig, PipelineConfig, PreprocessConfig, load_config
from scan2bim.schemas import PointCloudBatch
from tests.e2e.generators import scene_builder
from tests.e2e.generators.e57_writer import write_synthetic_e57
from tests.e2e.generators.scene_builder import GroundTruthScene


def pytest_configure(config: pytest.Config) -> None:
    """Register E2E custom markers so --strict-markers passes without editing pyproject.toml."""
    markers = (
        "tier1: Tier 1 isolated happy-path feature tests",
        "tier2: Tier 2 boundary-value and negative-path feature tests",
        "tier3: Tier 3 pairwise cross-feature integration tests",
        "tier4: Tier 4 real-world end-to-end workload scenarios",
        "gpu: Tests requiring a CUDA-capable GPU",
        "slow_benchmark: Slow multi-million-point or real-scan benchmark tests",
    )
    for marker_spec in markers:
        config.addinivalue_line("markers", marker_spec)


def _clone_batch(batch: PointCloudBatch) -> PointCloudBatch:
    return PointCloudBatch(
        xyz=batch.xyz.copy(),
        rgb=batch.rgb.copy(),
        normals=None if batch.normals is None else batch.normals.copy(),
        intensity=None if batch.intensity is None else batch.intensity.copy(),
        scan_indices=None if batch.scan_indices is None else batch.scan_indices.copy(),
        semantic_labels=(
            None if batch.semantic_labels is None else batch.semantic_labels.copy()
        ),
        semantic_probs=None if batch.semantic_probs is None else batch.semantic_probs.copy(),
    )


def _clone_scene(scene: GroundTruthScene) -> GroundTruthScene:
    return replace(
        scene,
        storeys=list(scene.storeys),
        walls=list(scene.walls),
        doors=list(scene.doors),
        clutter_boxes=list(scene.clutter_boxes),
        cloud_branch_b=_clone_batch(scene.cloud_branch_b),
        cloud_branch_a=None if scene.cloud_branch_a is None else _clone_batch(scene.cloud_branch_a),
        expected_masks=(
            None
            if scene.expected_masks is None
            else {k: v.copy() for k, v in scene.expected_masks.items()}
        ),
        scanner_poses=[p.model_copy(deep=True) for p in scene.scanner_poses],
    )


@pytest.fixture
def default_pipeline_config() -> PipelineConfig:
    """Fresh deep copy of default PipelineConfig per test."""
    return load_config().model_copy(deep=True)


@pytest.fixture
def default_ingest_config() -> IngestConfig:
    """Fresh IngestConfig with default parameters."""
    return IngestConfig()


@pytest.fixture
def default_preprocess_config() -> PreprocessConfig:
    """Fresh PreprocessConfig with default parameters."""
    return PreprocessConfig()


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    """Isolated temporary output directory for exported artifacts."""
    out = tmp_path / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.fixture
def tmp_e57_factory(tmp_path: Path) -> Callable[..., Path]:
    """Factory creating uniquely named temporary .e57 files via write_synthetic_e57."""
    counter = 0

    def _make_e57(*args: Any, filename: str | None = None, **kwargs: Any) -> Path:
        nonlocal counter
        fname = filename if filename is not None else f"synthetic_{counter:03d}.e57"
        counter += 1
        return write_synthetic_e57(tmp_path / fname, *args, **kwargs)

    return _make_e57


@pytest.fixture(scope="session")
def _cached_single_room_scene() -> GroundTruthScene:
    return scene_builder.build_single_room_scene(seed=42)


@pytest.fixture(scope="session")
def _cached_multi_room_scene() -> GroundTruthScene:
    return scene_builder.build_multi_room_scene(seed=43)


@pytest.fixture(scope="session")
def _cached_door_test_scene() -> GroundTruthScene:
    return scene_builder.build_door_test_scene(seed=44)


@pytest.fixture(scope="session")
def _cached_multi_storey_scene() -> GroundTruthScene:
    return scene_builder.build_multi_storey_scene(seed=45)


@pytest.fixture(scope="session")
def _cached_semantic_clutter_scene() -> GroundTruthScene:
    return scene_builder.build_semantic_clutter_scene(seed=46)


@pytest.fixture
def single_room_scene(_cached_single_room_scene: GroundTruthScene) -> GroundTruthScene:
    """Function-isolated clone of the deterministic single-room synthetic scene."""
    return _clone_scene(_cached_single_room_scene)


@pytest.fixture
def multi_room_scene(_cached_multi_room_scene: GroundTruthScene) -> GroundTruthScene:
    """Function-isolated clone of the deterministic two-room synthetic scene."""
    return _clone_scene(_cached_multi_room_scene)


@pytest.fixture
def door_test_scene(_cached_door_test_scene: GroundTruthScene) -> GroundTruthScene:
    """Function-isolated clone of the deterministic door + desk occlusion synthetic scene."""
    return _clone_scene(_cached_door_test_scene)


@pytest.fixture
def multi_storey_scene(_cached_multi_storey_scene: GroundTruthScene) -> GroundTruthScene:
    """Function-isolated clone of the deterministic two-storey (L1+L2) synthetic scene."""
    return _clone_scene(_cached_multi_storey_scene)


@pytest.fixture
def semantic_clutter_scene(_cached_semantic_clutter_scene: GroundTruthScene) -> GroundTruthScene:
    """Function-isolated clone of the deterministic all-class S3DIS clutter synthetic scene."""
    return _clone_scene(_cached_semantic_clutter_scene)


@pytest.fixture
def synthetic_scenes(
    _cached_single_room_scene: GroundTruthScene,
    _cached_multi_room_scene: GroundTruthScene,
    _cached_door_test_scene: GroundTruthScene,
    _cached_multi_storey_scene: GroundTruthScene,
    _cached_semantic_clutter_scene: GroundTruthScene,
) -> dict[str, GroundTruthScene]:
    """Dictionary mapping scene names to isolated function-scoped GroundTruthScene clones."""
    return {
        "single_room": _clone_scene(_cached_single_room_scene),
        "multi_room": _clone_scene(_cached_multi_room_scene),
        "door_test": _clone_scene(_cached_door_test_scene),
        "multi_storey": _clone_scene(_cached_multi_storey_scene),
        "semantic_clutter": _clone_scene(_cached_semantic_clutter_scene),
    }


@pytest.fixture(scope="session")
def has_cuda() -> bool:
    """Return True if PyTorch is installed and CUDA is available."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


@pytest.fixture(scope="session")
def pipeline_device(has_cuda: bool) -> str:
    """Preferred compute device ('cuda' when available, else 'cpu')."""
    return "cuda" if has_cuda else "cpu"


@pytest.fixture(scope="session")
def sample_e57_path() -> Path:
    """Path to the benchmark real scan sample/sample_es.e57 (skips if absent)."""
    path = Path(__file__).resolve().parents[2] / "sample" / "sample_es.e57"
    if not path.exists():
        pytest.skip(f"Benchmark scan missing: {path}")
    return path
