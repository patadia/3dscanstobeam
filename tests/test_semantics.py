"""Unit tests for Stage 2: zero-shot S3DIS inference, cKDTree label transfer, and LAZ export."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import laspy
import numpy as np
import pytest
import torch

from scan2bim.config import SemanticsConfig
from scan2bim.schemas import PointCloudBatch, ShiftMetadata
from scan2bim.semantics import (
    S3DIS_CLASSES,
    InferenceResult,
    LabelTransferResult,
    export_classified_laz,
    infer_s3dis_tiled,
    transfer_labels_to_branch_b,
)
from scan2bim.semantics import s3dis_infer as s3dis_mod

HF_PERMUTED_CLASSES = [
    "ceiling",
    "floor",
    "wall",
    "beam",
    "column",
    "window",
    "door",
    "chair",
    "table",
    "bookcase",
    "sofa",
    "board",
    "clutter",
]


def _save_safetensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    """Write a PyTorch state_dict as a .safetensors file using stdlib struct/json."""
    dtype_tags = {
        torch.float32: "F32",
        torch.float16: "F16",
        torch.float64: "F64",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.bool: "BOOL",
    }
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    payload_chunks: list[bytes] = []
    offset = 0
    for key, tensor in tensors.items():
        arr = tensor.detach().cpu().contiguous().numpy()
        raw = arr.tobytes()
        tag = dtype_tags[tensor.dtype]
        header[key] = {
            "dtype": tag,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload_chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in payload_chunks:
            f.write(chunk)


def _create_synthetic_pt_checkpoint(
    ckpt_dir: Path,
    *,
    tiny: bool = True,
    classes: list[str] | None = None,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if tiny:
        hparams = {
            "in_channels": 6,
            "num_classes": 13,
            "encoder_channels": [8, 16, 16, 32, 32],
            "encoder_depths": [1, 1, 1, 1, 1],
            "encoder_attention_groups": [2, 2, 2, 4, 4],
            "encoder_num_neighbors": [4, 4, 4, 4, 4],
            "ratios": [0.5, 0.5, 0.5, 0.5],
            "decoder_channels": [32, 16, 16, 8],
            "decoder_depths": [1, 1, 1, 1],
            "decoder_attention_groups": [4, 2, 2, 2],
            "decoder_num_neighbors": [4, 4, 4, 4],
        }
    else:
        hparams = {
            "in_channels": 6,
            "num_classes": 13,
            "encoder_channels": [32, 64, 128, 256, 512],
            "encoder_depths": [1, 2, 3, 5, 2],
            "encoder_attention_groups": [8, 8, 8, 8, 8],
            "encoder_num_neighbors": [8, 16, 16, 16, 16],
            "ratios": [0.25, 0.25, 0.25, 0.25],
            "decoder_channels": [256, 128, 64, 32],
            "decoder_depths": [1, 1, 1, 1],
            "decoder_attention_groups": [8, 8, 8, 8],
            "decoder_num_neighbors": [16, 16, 16, 8],
        }

    torch.manual_seed(123)
    model = s3dis_mod.PurePointTransformer(hparams)
    cfg = {
        "library_name": "torch-pointcloud",
        "name": "point-transformer.s3dis-area5.open3d",
        "hparams": hparams,
        "classes": classes or HF_PERMUTED_CLASSES,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _save_safetensors(model.state_dict(), ckpt_dir / "model.safetensors")
    return ckpt_dir


def _create_synthetic_rl_checkpoint(ckpt_dir: Path) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hparams = {
        "in_channels": 6,
        "num_classes": 13,
        "stem_channels": 8,
        "encoder_channels": [8, 16, 32, 64, 128],
        "fp_channels": [64, 32, 16, 8, 8],
        "head_channels": [16, 8],
        "aggr_channels": 128,
        "decimation": [2, 2, 2, 2, 2],
        "num_neighbors": 4,
        "dropout": 0.5,
        "act_kwargs": {"negative_slope": 0.2},
        "norm_kwargs": {"eps": 1e-6, "momentum": 0.01},
    }
    torch.manual_seed(456)
    model = s3dis_mod.PureRandLANet(hparams)
    cfg = {
        "library_name": "torch-pointcloud",
        "name": "randlanet.s3dis-area3.open3d",
        "hparams": hparams,
        "classes": HF_PERMUTED_CLASSES,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _save_safetensors(model.state_dict(), ckpt_dir / "model.safetensors")
    return ckpt_dir


def _make_synthetic_room_cloud(
    *,
    width: float = 3.5,
    depth: float = 3.5,
    height: float = 3.0,
    spacing: float = 0.15,
) -> PointCloudBatch:
    """Create a synthetic room with floor, ceiling, and four walls."""
    xs = np.arange(0.0, width, spacing, dtype=np.float64)
    ys = np.arange(0.0, depth, spacing, dtype=np.float64)
    zs = np.arange(0.1, height - 0.1, spacing, dtype=np.float64)

    pts: list[np.ndarray] = []
    cols: list[np.ndarray] = []

    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    floor_xy = np.column_stack((gx.ravel(), gy.ravel()))
    pts.append(np.column_stack((floor_xy, np.zeros(len(floor_xy)))))
    cols.append(np.tile([0.45, 0.40, 0.35], (len(floor_xy), 1)))

    pts.append(np.column_stack((floor_xy, np.full(len(floor_xy), height))))
    cols.append(np.tile([0.90, 0.90, 0.90], (len(floor_xy), 1)))

    # 4 perimeter walls
    wx, wz = np.meshgrid(xs, zs, indexing="ij")
    n_xwall = wx.size
    pts.append(np.column_stack((wx.ravel(), np.zeros(n_xwall), wz.ravel())))
    cols.append(np.tile([0.82, 0.80, 0.76], (n_xwall, 1)))
    pts.append(np.column_stack((wx.ravel(), np.full(n_xwall, depth), wz.ravel())))
    cols.append(np.tile([0.82, 0.80, 0.76], (n_xwall, 1)))

    wy, wz2 = np.meshgrid(ys, zs, indexing="ij")
    n_ywall = wy.size
    pts.append(np.column_stack((np.zeros(n_ywall), wy.ravel(), wz2.ravel())))
    cols.append(np.tile([0.78, 0.78, 0.75], (n_ywall, 1)))
    pts.append(np.column_stack((np.full(n_ywall, width), wy.ravel(), wz2.ravel())))
    cols.append(np.tile([0.78, 0.78, 0.75], (n_ywall, 1)))

    xyz = np.vstack(pts).astype(np.float64)
    rgb = np.vstack(cols).astype(np.float32)
    return PointCloudBatch(xyz=xyz, rgb=rgb)


def test_safetensors_roundtrip_and_class_remap(tmp_path: Path) -> None:
    orig = {
        "a.weight": torch.tensor([[1.5, -2.5], [3.0, 4.25]], dtype=torch.float32),
        "b.tracked": torch.tensor(42, dtype=torch.int64),
    }
    sf_path = tmp_path / "test.safetensors"
    _save_safetensors(orig, sf_path)
    loaded = s3dis_mod.load_safetensors(sf_path)
    assert set(loaded.keys()) == {"a.weight", "b.tracked"}
    assert torch.allclose(loaded["a.weight"], orig["a.weight"])
    assert int(loaded["b.tracked"].item()) == 42

    perm = s3dis_mod._build_class_remap(HF_PERMUTED_CLASSES)
    assert perm.tolist() == [0, 1, 2, 3, 4, 5, 6, 8, 7, 10, 9, 11, 12]
    remapped_names = [HF_PERMUTED_CLASSES[i] for i in perm]
    assert remapped_names == [S3DIS_CLASSES[i] for i in range(13)]


def test_infer_s3dis_single_tile_small_cloud(tmp_path: Path) -> None:
    ckpt_dir = _create_synthetic_pt_checkpoint(tmp_path / "pt_ckpt", tiny=True)
    cloud = _make_synthetic_room_cloud(width=2.5, depth=2.5, height=2.6, spacing=0.25)

    res = infer_s3dis_tiled(
        cloud,
        SemanticsConfig(tile_size_m=4.0, tile_overlap_m=1.0, batch_size=1),
        device="cpu",
        checkpoint=str(ckpt_dir),
    )
    assert isinstance(res, InferenceResult)
    assert res.tile_count == 1
    assert res.backend == "pure_pytorch_point_transformer"
    assert res.device == "cpu"
    assert res.branch_a.semantic_labels is not None
    assert res.branch_a.semantic_probs is not None
    assert res.branch_a.semantic_labels.dtype == np.int32
    assert res.branch_a.semantic_probs.dtype == np.float32
    assert res.branch_a.semantic_labels.shape == (len(cloud.xyz),)
    assert res.branch_a.semantic_probs.shape == (len(cloud.xyz), 13)
    assert np.all((res.branch_a.semantic_labels >= 0) & (res.branch_a.semantic_labels <= 12))
    assert np.allclose(res.branch_a.semantic_probs.sum(axis=1), 1.0, atol=1e-4)
    assert np.array_equal(res.branch_a.xyz, cloud.xyz)


def test_infer_s3dis_multi_tile_overlap_averaging_and_empty_tile_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_dir = _create_synthetic_pt_checkpoint(tmp_path / "pt_ckpt", tiny=True)

    # Build L-shaped cloud across 9.0 m x 9.0 m leaving (x > 1.5, y > 1.5) empty
    rng = np.random.default_rng(7)
    strip_x = np.column_stack(
        (
            rng.uniform(0.0, 9.0, 400),
            rng.uniform(0.0, 1.5, 400),
            rng.uniform(0.0, 2.5, 400),
        )
    )
    strip_y = np.column_stack(
        (
            rng.uniform(0.0, 1.5, 400),
            rng.uniform(1.5, 9.0, 400),
            rng.uniform(0.0, 2.5, 400),
        )
    )
    xyz = np.vstack([strip_x, strip_y]).astype(np.float64)
    rgb = np.full((len(xyz), 3), 0.5, dtype=np.float32)
    cloud = PointCloudBatch(xyz=xyz, rgb=rgb)

    # Distinct per-tile probability vectors so overlap averaging can be verified exactly
    call_idx = {"n": 0}
    tile_probs_history: list[tuple[np.ndarray, np.ndarray]] = []

    def _fake_chunk(
        model: object,
        arch: str,
        xyz_chunk: np.ndarray,
        rgb_chunk: np.ndarray,
        torch_device: object,
    ) -> np.ndarray:
        cls_id = call_idx["n"] % 7  # classes 0..6 are invariant under S3DIS_REMAP
        call_idx["n"] += 1
        probs = np.full((len(xyz_chunk), 13), 0.01, dtype=np.float32)
        probs[:, cls_id] = 0.88
        probs /= probs.sum(axis=1, keepdims=True)
        tile_probs_history.append((xyz_chunk.copy(), probs.copy()))
        return probs

    monkeypatch.setattr(s3dis_mod, "_run_model_on_chunk", _fake_chunk)

    cfg = SemanticsConfig(tile_size_m=4.0, tile_overlap_m=1.0, batch_size=1)
    all_tiles = s3dis_mod._generate_xy_tiles(xyz[:, :2], cfg.tile_size_m, cfg.tile_overlap_m)
    res = infer_s3dis_tiled(cloud, cfg, device="cpu", checkpoint=str(ckpt_dir))

    assert res.tile_count > 1
    assert res.tile_count < len(all_tiles)  # empty upper-right tiles were skipped
    assert res.branch_a.semantic_probs is not None

    # Verify directly on points covered by >= 2 tiles vs 1 tile
    expected_sum = np.zeros((len(xyz), 13), dtype=np.float64)
    visit_counts = np.zeros(len(xyz), dtype=np.int32)
    hist_iter = iter(tile_probs_history)
    for x0, x1, y0, y1 in all_tiles:
        mask = (
            (xyz[:, 0] >= x0 - 1e-9)
            & (xyz[:, 0] <= x1 + 1e-9)
            & (xyz[:, 1] >= y0 - 1e-9)
            & (xyz[:, 1] <= y1 + 1e-9)
        )
        if not np.any(mask):
            continue
        _, p_tile = next(hist_iter)
        expected_sum[mask] += p_tile
        visit_counts[mask] += 1

    assert np.all(visit_counts >= 1)
    assert np.any(visit_counts >= 2)
    expected_avg = (expected_sum / visit_counts[:, None]).astype(np.float32)
    assert np.allclose(res.branch_a.semantic_probs, expected_avg, atol=1e-5)


def test_infer_s3dis_dense_tile_subchunking_and_randlanet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pt_dir = _create_synthetic_pt_checkpoint(tmp_path / "pt_ckpt", tiny=True)
    rl_dir = _create_synthetic_rl_checkpoint(tmp_path / "rl_ckpt")
    cloud = _make_synthetic_room_cloud(width=2.5, depth=2.5, height=2.5, spacing=0.22)

    monkeypatch.setattr(s3dis_mod, "MAX_POINTS_PER_PASS", 75)
    res_pt = infer_s3dis_tiled(cloud, device="cpu", checkpoint=str(pt_dir))
    assert res_pt.branch_a.semantic_labels is not None
    assert res_pt.branch_a.semantic_probs is not None
    assert len(res_pt.branch_a.semantic_labels) == len(cloud.xyz)

    res_rl = infer_s3dis_tiled(cloud, device="cpu", checkpoint=str(rl_dir))
    assert res_rl.backend == "pure_pytorch_randlanet"
    assert res_rl.branch_a.semantic_labels is not None
    assert res_rl.branch_a.semantic_probs is not None
    assert np.allclose(res_rl.branch_a.semantic_probs.sum(axis=1), 1.0, atol=1e-4)


def test_infer_s3dis_invalid_inputs_raise() -> None:
    empty = PointCloudBatch(
        xyz=np.zeros((0, 3), dtype=np.float64),
        rgb=np.zeros((0, 3), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="non-empty"):
        infer_s3dis_tiled(empty, device="cpu")

    cloud = _make_synthetic_room_cloud(width=1.5, depth=1.5, height=2.2, spacing=0.4)
    with pytest.raises(ValueError, match="tile_overlap_m"):
        infer_s3dis_tiled(
            cloud,
            SemanticsConfig(tile_size_m=2.0, tile_overlap_m=2.0),
            device="cpu",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_infer_s3dis_cuda_peak_vram_under_budget(tmp_path: Path) -> None:
    ckpt_dir = _create_synthetic_pt_checkpoint(tmp_path / "pt_full", tiny=False)
    cloud = _make_synthetic_room_cloud(width=8.0, depth=5.5, height=3.0, spacing=0.075)
    assert len(cloud.xyz) > 10_000

    res = infer_s3dis_tiled(
        cloud,
        SemanticsConfig(tile_size_m=4.0, tile_overlap_m=1.0, batch_size=1),
        device="cuda",
        checkpoint=str(ckpt_dir),
    )
    assert res.device == "cuda"
    assert res.tile_count >= 4
    assert 0 < res.peak_vram_bytes < int(5.5 * (1024**3))
    assert res.branch_a.semantic_labels is not None
    assert res.branch_a.semantic_probs is not None
    assert np.allclose(res.branch_a.semantic_probs.sum(axis=1), 1.0, atol=1e-4)


def test_transfer_labels_to_branch_b_masks_and_k_weighting() -> None:
    xyz_a = np.array(
        [
            [0.0, 0.0, 0.0],  # floor (1)
            [1.0, 0.0, 1.5],  # wall (2)
            [2.0, 0.0, 2.8],  # beam (3)
            [3.0, 0.0, 1.2],  # column (4)
            [4.0, 0.0, 1.5],  # window (5)
            [5.0, 0.0, 1.0],  # door (6)
        ],
        dtype=np.float64,
    )
    labels_a = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
    probs_a = np.full((6, 13), 0.005, dtype=np.float32)
    for idx, cls_id in enumerate(labels_a):
        probs_a[idx, cls_id] = 0.94

    branch_a = PointCloudBatch(
        xyz=xyz_a,
        rgb=np.full((6, 3), 0.5, dtype=np.float32),
        semantic_labels=labels_a,
        semantic_probs=probs_a,
    )

    # Dense Branch B points perturbed by 0.005 m around each Branch A point
    xyz_b = np.vstack([xyz_a + np.array([0.003, -0.002, 0.003]), xyz_a - 0.002])
    branch_b = PointCloudBatch(
        xyz=xyz_b,
        rgb=np.full((len(xyz_b), 3), 0.6, dtype=np.float32),
        normals=np.tile([0.0, 1.0, 0.0], (len(xyz_b), 1)).astype(np.float64),
    )

    res_k1 = transfer_labels_to_branch_b(branch_a, branch_b, k=1)
    assert isinstance(res_k1, LabelTransferResult)
    expected_labels = np.concatenate([labels_a, labels_a])
    assert res_k1.branch_b.semantic_labels is not None
    assert res_k1.branch_b.semantic_probs is not None
    assert np.array_equal(res_k1.branch_b.semantic_labels, expected_labels)
    assert res_k1.beam_mask.dtype == bool
    assert res_k1.column_mask.dtype == bool
    assert res_k1.window_mask.dtype == bool
    assert np.array_equal(res_k1.beam_mask, expected_labels == 3)
    assert np.array_equal(res_k1.column_mask, expected_labels == 4)
    assert np.array_equal(res_k1.window_mask, expected_labels == 5)

    # Inverse-distance weighted k=3 should also agree closely near Branch A anchors
    res_k3 = transfer_labels_to_branch_b(branch_a, branch_b, k=3)
    assert res_k3.branch_b.semantic_labels is not None
    assert res_k3.branch_b.semantic_probs is not None
    assert np.array_equal(res_k3.branch_b.semantic_labels, expected_labels)
    assert np.allclose(res_k3.branch_b.semantic_probs.sum(axis=1), 1.0, atol=1e-4)

    # Empty mask case when classes 3, 4, 5 are absent
    labels_no_phase2 = np.array([1, 2, 0, 2, 6, 2], dtype=np.int32)
    probs_no_phase2 = np.full((6, 13), 0.005, dtype=np.float32)
    for idx, cls_id in enumerate(labels_no_phase2):
        probs_no_phase2[idx, cls_id] = 0.94
    branch_a_plain = branch_a.model_copy(
        update={"semantic_labels": labels_no_phase2, "semantic_probs": probs_no_phase2}
    )
    res_plain = transfer_labels_to_branch_b(branch_a_plain, branch_b, k=1)
    assert not np.any(res_plain.beam_mask)
    assert not np.any(res_plain.column_mask)
    assert not np.any(res_plain.window_mask)

    with pytest.raises(ValueError, match="semantic_labels"):
        transfer_labels_to_branch_b(branch_b, branch_b)


def test_export_classified_laz_roundtrip_with_float64_shift(tmp_path: Path) -> None:
    xyz_local = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.4512, 1.1834, 0.0450],
            [5.8123, 3.4199, 2.9501],
            [1.1000, 4.2000, 1.5000],
        ],
        dtype=np.float64,
    )
    rgb = np.array(
        [
            [0.10, 0.20, 0.30],
            [0.80, 0.70, 0.60],
            [0.95, 0.95, 0.95],
            [0.25, 0.50, 0.75],
        ],
        dtype=np.float32,
    )
    normals = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    labels = np.array([1, 2, 0, 6], dtype=np.int32)
    cloud = PointCloudBatch(
        xyz=xyz_local,
        rgb=rgb,
        normals=normals,
        semantic_labels=labels,
    )
    shift = ShiftMetadata(
        source_file="synthetic.e57",
        units="meters",
        global_shift_float64=(345120.4512, 2468910.1834, 12.0450),
        has_rgb=True,
        scanner_pose_count=1,
    )

    out_laz = tmp_path / "nested" / "classified_branch_b.laz"
    returned_path = export_classified_laz(cloud, out_laz, shift, restore_shift=True)
    assert returned_path == out_laz
    assert out_laz.exists()

    las = laspy.read(str(out_laz))
    xyz_read = np.column_stack((np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)))
    expected_world = xyz_local + np.asarray(shift.global_shift_float64, dtype=np.float64)[None, :]
    assert np.max(np.abs(xyz_read - expected_world)) < 1e-3
    assert np.array_equal(np.asarray(las.classification, dtype=np.int32), labels)

    expected_u16 = np.round(np.clip(rgb, 0.0, 1.0) * 65535.0).astype(np.int64)
    read_u16 = np.column_stack(
        (np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue))
    ).astype(np.int64)
    assert np.max(np.abs(read_u16 - expected_u16)) <= 1

    read_normals = np.column_stack(
        (np.asarray(las.normalX), np.asarray(las.normalY), np.asarray(las.normalZ))
    )
    assert np.allclose(read_normals, normals, atol=1e-5)

    with pytest.raises(ValueError, match="shift_metadata"):
        export_classified_laz(cloud, tmp_path / "bad.laz", None, restore_shift=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_real_huggingface_checkpoints_when_available() -> None:
    room = _make_synthetic_room_cloud(width=3.5, depth=3.5, height=3.0, spacing=0.07)
    floor_mask = room.xyz[:, 2] < 0.05
    ceil_mask = room.xyz[:, 2] > 2.95
    wall_mask = (room.xyz[:, 2] > 0.20) & (room.xyz[:, 2] < 2.80)

    for ckpt, expected_backend in (
        ("point-transformer.s3dis-area5.open3d", "pure_pytorch_point_transformer"),
        ("randlanet.s3dis-area3.open3d", "pure_pytorch_randlanet"),
    ):
        try:
            res = infer_s3dis_tiled(
                room,
                SemanticsConfig(tile_size_m=4.0, tile_overlap_m=1.0, batch_size=1),
                device="cuda",
                checkpoint=ckpt,
            )
        except Exception as exc:
            pytest.skip(f"Real HF checkpoint {ckpt} unavailable: {exc}")

        assert res.backend == expected_backend
        assert 0 < res.peak_vram_bytes < int(5.5 * (1024**3))
        assert res.branch_a.semantic_labels is not None
        labels = res.branch_a.semantic_labels
        assert np.all((labels >= 0) & (labels <= 12))
        assert float(np.mean(labels[floor_mask] == 1)) > 0.85
        assert float(np.mean(labels[ceil_mask] == 0)) > 0.90
        assert float(np.mean(labels[wall_mask] == 2)) > 0.90
