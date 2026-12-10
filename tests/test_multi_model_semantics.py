"""Tests for multi-model segmentation: taxonomy mapping, PTv3 wrapper, and Florent Poux models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scan2bim.config import SemanticsConfig
from scan2bim.pipeline import run_multi_model_benchmark
from scan2bim.schemas import PointCloudBatch
from scan2bim.semantics import (
    SCANNET20_CLASS_NAMES,
    compute_eigen_descriptors,
    infer_hybrid_ptv3_superpoint,
    infer_ptv3_tiled,
    infer_ransac_eigen_geom,
    infer_superpoint_region_growing,
    list_models_status,
    map_raw_probs_to_canonical,
    recover_ceiling_from_geometry,
    resolve_model_id,
)
from tests.e2e.generators import (
    build_single_room_scene,
    validate_revit_payload_file,
    write_synthetic_e57,
)


def _make_room_with_normals(
    *,
    width: float = 3.6,
    depth: float = 3.2,
    height: float = 2.8,
    spacing: float = 0.09,
) -> PointCloudBatch:
    xs = np.arange(0.0, width, spacing, dtype=np.float64)
    ys = np.arange(0.0, depth, spacing, dtype=np.float64)
    zs = np.arange(0.08, height - 0.08, spacing, dtype=np.float64)

    pts: list[np.ndarray] = []
    nrms: list[np.ndarray] = []

    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    n_slab = gx.size
    pts.append(np.column_stack((gx.ravel(), gy.ravel(), np.zeros(n_slab))))
    nrms.append(np.tile([0.0, 0.0, 1.0], (n_slab, 1)))

    pts.append(np.column_stack((gx.ravel(), gy.ravel(), np.full(n_slab, height))))
    nrms.append(np.tile([0.0, 0.0, -1.0], (n_slab, 1)))

    wx, wz = np.meshgrid(xs, zs, indexing="ij")
    n_x = wx.size
    pts.append(np.column_stack((wx.ravel(), np.zeros(n_x), wz.ravel())))
    nrms.append(np.tile([0.0, 1.0, 0.0], (n_x, 1)))
    pts.append(np.column_stack((wx.ravel(), np.full(n_x, depth), wz.ravel())))
    nrms.append(np.tile([0.0, -1.0, 0.0], (n_x, 1)))

    wy, wz2 = np.meshgrid(ys, zs, indexing="ij")
    n_y = wy.size
    pts.append(np.column_stack((np.zeros(n_y), wy.ravel(), wz2.ravel())))
    nrms.append(np.tile([1.0, 0.0, 0.0], (n_y, 1)))
    pts.append(np.column_stack((np.full(n_y, width), wy.ravel(), wz2.ravel())))
    nrms.append(np.tile([-1.0, 0.0, 0.0], (n_y, 1)))

    xyz = np.vstack(pts).astype(np.float64)
    normals = np.vstack(nrms).astype(np.float64)
    rgb = np.full((len(xyz), 3), 0.72, dtype=np.float32)
    return PointCloudBatch(xyz=xyz, rgb=rgb, normals=normals)


def test_scannet20_taxonomy_mapping_and_ceiling_recovery() -> None:
    # Build points: floor (z=0), tabletop (z=0.75, table class), wall (z=1.5), ceiling (z=2.8)
    xyz = np.vstack(
        [
            np.column_stack((np.linspace(0, 3, 25), np.linspace(0, 2, 25), np.zeros(25))),
            np.column_stack((np.linspace(0.5, 1.5, 20), np.full(20, 1.0), np.full(20, 0.75))),
            np.column_stack((np.linspace(0, 3, 25), np.zeros(25), np.full(25, 1.5))),
            np.column_stack((np.linspace(0, 3, 25), np.linspace(0, 2, 25), np.full(25, 2.8))),
        ]
    )
    normals = np.vstack(
        [
            np.tile([0.0, 0.0, 1.0], (25, 1)),   # floor
            np.tile([0.0, 0.0, 1.0], (20, 1)),   # tabletop (must stay table=7, NOT ceiling!)
            np.tile([0.0, 1.0, 0.0], (25, 1)),   # wall
            np.tile([0.0, 0.0, -1.0], (25, 1)),  # ceiling mapped as ScanNet otherfurniture
        ]
    )
    raw = np.full((len(xyz), 20), 1e-4, dtype=np.float32)
    raw[:25, 1] = 0.95    # floor
    raw[25:45, 6] = 0.95  # table
    raw[45:70, 0] = 0.95  # wall
    raw[70:, 19] = 0.95   # ceiling confused as otherfurniture (19 -> clutter 12)
    raw /= raw.sum(axis=1, keepdims=True)

    c_probs, c_labels = map_raw_probs_to_canonical(raw, SCANNET20_CLASS_NAMES)
    assert np.all(c_labels[:25] == 1)
    assert np.all(c_labels[25:45] == 7)
    assert np.all(c_labels[45:70] == 2)
    assert np.all(c_labels[70:] == 12)

    rec_probs, rec_labels = recover_ceiling_from_geometry(xyz, normals, c_probs, c_labels)
    assert np.all(rec_labels[:25] == 1)
    assert np.all(rec_labels[25:45] == 7)  # table preserved!
    assert np.all(rec_labels[45:70] == 2)  # wall preserved!
    assert np.all(rec_labels[70:] == 0)    # ceiling cleanly recovered as class 0!
    assert np.allclose(rec_probs.sum(axis=1), 1.0, atol=1e-4)


def test_registry_statuses_and_aliases() -> None:
    assert resolve_model_id("point-transformer.s3dis-area5.open3d") == "ptv1_s3dis"
    assert resolve_model_id("sonata") == "sonata_scannet20"
    statuses = list_models_status()
    ids = {st.spec.model_id for st in statuses}
    assert {
        "ptv1_s3dis",
        "randlanet_s3dis",
        "ptv3_scannet",
        "sonata_scannet20",
        "concerto_scannet20",
        "utonia_scannet20",
        "ransac_eigen_geom",
        "superpoint_region_growing",
        "hybrid_ptv3_superpoint",
    }.issubset(ids)


def test_florent_poux_eigen_ransac_and_superpoint_room() -> None:
    room = _make_room_with_normals(spacing=0.10)
    eigen = compute_eigen_descriptors(room.xyz, room.normals, k=15)
    assert eigen.planarity.shape == (len(room.xyz),)
    assert float(np.median(eigen.planarity)) > 0.65

    res_ransac = infer_ransac_eigen_geom(room)
    assert res_ransac.model_id == "ransac_eigen_geom"
    assert res_ransac.branch_a.semantic_labels is not None
    assert res_ransac.branch_a.semantic_probs is not None
    floor_m = room.xyz[:, 2] < 0.05
    ceil_m = room.xyz[:, 2] > 2.75
    wall_m = (room.xyz[:, 2] > 0.25) & (room.xyz[:, 2] < 2.55)
    lbl_r = res_ransac.branch_a.semantic_labels
    assert float(np.mean(lbl_r[floor_m] == 1)) > 0.85
    assert float(np.mean(lbl_r[ceil_m] == 0)) > 0.85
    assert float(np.mean(lbl_r[wall_m] == 2)) > 0.85

    res_sp = infer_superpoint_region_growing(room)
    assert res_sp.model_id == "superpoint_region_growing"
    assert res_sp.branch_a.semantic_labels is not None
    lbl_s = res_sp.branch_a.semantic_labels
    assert float(np.mean(lbl_s[floor_m] == 1)) > 0.85
    assert float(np.mean(lbl_s[ceil_m] == 0)) > 0.85
    assert float(np.mean(lbl_s[wall_m] == 2)) > 0.85


def test_ptv3_tiled_and_hybrid_superpoint_with_mock_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import point_transformer_v3 as ptv3

    room_with_n = _make_room_with_normals(spacing=0.14)
    # Branch A leaves normals=None; Stage 2a transfers normals from Branch B
    branch_a = room_with_n.model_copy(update={"normals": None})
    branch_b = room_with_n

    class _FakePTv3Model:
        def eval(self):
            return self

        def cpu(self):
            return self

        def predict(self, coord, color, normal, grid_size=None):
            n = len(coord)
            logits = torch.full((n, 20), -4.0, dtype=torch.float32)
            horiz = np.abs(normal[:, 2]) > 0.8
            low = coord[:, 2] < float(coord[:, 2].mean())
            # ScanNet-20: wall=0, floor=1; deliberately predict ceiling as otherfurniture (19)
            logits[~horiz, 0] = 5.0
            logits[horiz & low, 1] = 5.0
            logits[horiz & (~low), 19] = 5.0
            return logits

    monkeypatch.setattr(ptv3, "load", lambda *args, **kwargs: _FakePTv3Model())

    res = infer_ptv3_tiled(
        branch_a,
        model_id="sonata_scannet20",
        branch_b=branch_b,
        cfg=SemanticsConfig(tile_size_m=4.0, tile_overlap_m=1.0),
        device="cpu",
    )
    assert res.model_id == "sonata_scannet20"
    assert res.taxonomy == "scannet_20"
    assert res.raw_labels is not None
    assert res.branch_a.semantic_labels is not None
    assert np.allclose(res.branch_a.semantic_probs.sum(axis=1), 1.0, atol=1e-4)

    floor_m = room_with_n.xyz[:, 2] < 0.05
    ceil_m = room_with_n.xyz[:, 2] > 2.75
    wall_m = (room_with_n.xyz[:, 2] > 0.25) & (room_with_n.xyz[:, 2] < 2.55)
    labels = res.branch_a.semantic_labels
    assert float(np.mean(labels[floor_m] == 1)) > 0.90
    assert float(np.mean(labels[wall_m] == 2)) > 0.90
    assert float(np.mean(labels[ceil_m] == 0)) > 0.90

    # Hybrid PTv3 + Superpoint smoothing
    res_hyb = infer_hybrid_ptv3_superpoint(
        branch_a,
        branch_b=branch_b,
        cfg=SemanticsConfig(tile_size_m=4.0, tile_overlap_m=1.0),
        device="cpu",
    )
    assert res_hyb.model_id == "hybrid_ptv3_superpoint"
    assert res_hyb.extra.get("num_superpoints", 0) >= 4
    assert float(np.mean(res_hyb.branch_a.semantic_labels[ceil_m] == 0)) > 0.90


def test_multi_model_benchmark_orchestrator_e2e(tmp_path: Path) -> None:
    scene = build_single_room_scene(
        width_m=3.5, depth_m=3.0, height_m=2.6, point_spacing_m=0.025, seed=11
    )
    rgb_u8 = np.clip(np.round(scene.cloud_branch_b.rgb * 255.0), 0, 255).astype(np.uint8)
    e57_path = write_synthetic_e57(
        tmp_path / "bench_room.e57",
        scene.cloud_branch_b.xyz,
        rgb_u8,
        translation=(1.5, 1.5, 1.2),
    )

    out_dir = tmp_path / "bench_out"
    comparison = run_multi_model_benchmark(
        e57_path=e57_path,
        out_dir=out_dir,
        model_ids=["ransac_eigen_geom", "superpoint_region_growing"],
        project_id="TEST-BENCH",
        device="cpu",
    )
    assert (out_dir / "benchmark_comparison.json").exists()
    assert len(comparison["runs"]) == 2
    for row in comparison["runs"]:
        assert row["status"] == "done"
        assert row["walls"] >= 4
        mid = row["model_id"]
        rdir = out_dir / "runs" / mid
        assert (rdir / "viewer_preview.json").exists()
        preview = json.loads((rdir / "viewer_preview.json").read_text(encoding="utf-8"))
        assert preview["points"]["count"] > 0
        assert len(preview["walls"]) >= 4
        validate_revit_payload_file(rdir / "revit_bim_payload.json")


def test_ptv3_spatial_splitting_batch_packing_and_oom_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import point_transformer_v3 as ptv3

    # Case 1: Multiple compact tiles pack into batched forward passes and recover from OOM
    room = _make_room_with_normals(width=6.0, depth=3.2, height=2.8, spacing=0.20)
    assert len(room.xyz) > 650

    observed_call_sizes: list[int] = []
    oom_triggered = False
    batch_seen: list[int] = []

    class _FakeBatchPTv3Model:
        def eval(self):
            return self

        def cpu(self):
            return self

        @staticmethod
        def _score_one(coord, normal):
            n = len(coord)
            logits = torch.full((n, 20), -4.0, dtype=torch.float32)
            horiz = np.abs(normal[:, 2]) > 0.8
            low = coord[:, 2] < float(coord[:, 2].mean())
            logits[~horiz, 0] = 5.0
            logits[horiz & low, 1] = 5.0
            logits[horiz & (~low), 19] = 5.0
            return logits

        def predict(self, coord, color, normal, grid_size=None):
            nonlocal oom_triggered
            if isinstance(coord, list):
                total = sum(len(c) for c in coord)
                observed_call_sizes.append(total)
                batch_seen.append(len(coord))
                if total > 800:
                    oom_triggered = True
                    raise torch.cuda.OutOfMemoryError("simulated OOM on large batch")
                return [self._score_one(c, n) for c, n in zip(coord, normal, strict=True)]

            observed_call_sizes.append(len(coord))
            batch_seen.append(1)
            if len(coord) > 800:
                oom_triggered = True
                raise torch.cuda.OutOfMemoryError("simulated OOM on single chunk")
            return self._score_one(coord, normal)

    monkeypatch.setattr(ptv3, "load", lambda *args, **kwargs: _FakeBatchPTv3Model())

    res = infer_ptv3_tiled(
        room,
        model_id="sonata_scannet20",
        branch_b=room,
        cfg=SemanticsConfig(
            ptv3_tile_size_m=2.2,
            ptv3_tile_overlap_m=0.2,
            ptv3_max_points_per_pass=1400,
            ptv3_batch_max_tiles=4,
            max_vram_gb=4.5,
        ),
        device="cpu",
    )
    assert res.tile_count >= 4
    assert oom_triggered
    assert any(b > 1 for b in batch_seen)
    assert any(sz > 800 for sz in observed_call_sizes)
    assert res.branch_a.semantic_labels is not None
    assert np.allclose(res.branch_a.semantic_probs.sum(axis=1), 1.0, atol=1e-4)

    # Case 2: Single oversized tile hits single-chunk OOM and splits spatially
    oom_triggered = False
    observed_call_sizes.clear()
    res_oom_single = infer_ptv3_tiled(
        room,
        model_id="sonata_scannet20",
        branch_b=room,
        cfg=SemanticsConfig(
            ptv3_tile_size_m=10.0,
            ptv3_tile_overlap_m=1.5,
            ptv3_max_points_per_pass=2000,
            ptv3_batch_max_tiles=1,
            max_vram_gb=4.5,
        ),
        device="cpu",
    )
    assert oom_triggered
    assert res_oom_single.tile_count == 1
    assert any(sz <= 800 for sz in observed_call_sizes)

    # Case 3: Single oversized tile splits spatially BEFORE calling model.predict
    observed_call_sizes.clear()
    res_split = infer_ptv3_tiled(
        room,
        model_id="sonata_scannet20",
        branch_b=room,
        cfg=SemanticsConfig(
            ptv3_tile_size_m=10.0,
            ptv3_tile_overlap_m=1.5,
            ptv3_max_points_per_pass=300,
            ptv3_batch_max_tiles=1,
            max_vram_gb=4.5,
        ),
        device="cpu",
    )
    assert res_split.tile_count == 1
    assert len(observed_call_sizes) >= 3
    assert max(observed_call_sizes) <= 300

    with pytest.raises(ValueError, match="ptv3_tile_overlap_m"):
        infer_ptv3_tiled(
            room,
            cfg=SemanticsConfig(ptv3_tile_size_m=4.0, ptv3_tile_overlap_m=4.0),
            device="cpu",
        )
    with pytest.raises(ValueError, match="max_vram_gb"):
        infer_ptv3_tiled(room, cfg=SemanticsConfig(max_vram_gb=0.0), device="cpu")


def test_ptv3_preset_vram_caps_and_cuda_device_index() -> None:
    from scan2bim.semantics.ptv3_infer import _effective_ptv3_limits, _resolve_ptv3_device

    cfg = SemanticsConfig()
    ut_pts, ut_batch = _effective_ptv3_limits("utonia", cfg, is_cuda=True)
    co_pts, _ = _effective_ptv3_limits("concerto_large", cfg, is_cuda=True)
    so_pts, so_batch = _effective_ptv3_limits("sonata", cfg, is_cuda=True)
    assert ut_pts == 36_000 and ut_batch == 1
    assert co_pts == 200_000
    assert so_pts == 340_000 and so_batch == cfg.ptv3_batch_max_tiles

    # Lower max_vram_gb scales limits down proportionally after reserving weight memory
    ut_small, _ = _effective_ptv3_limits("utonia", SemanticsConfig(max_vram_gb=2.25), is_cuda=True)
    assert 12_000 <= ut_small < 36_000

    # CPU leaves explicit config untouched for mock/CPU tests
    cpu_pts, cpu_batch = _effective_ptv3_limits("utonia", cfg, is_cuda=False)
    assert cpu_pts == cfg.ptv3_max_points_per_pass and cpu_batch == cfg.ptv3_batch_max_tiles

    if torch.cuda.is_available():
        dev = _resolve_ptv3_device("cuda")
        assert dev.type == "cuda"
        assert dev.index is not None


def test_adaptive_hardware_tiers_and_multi_gpu_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scan2bim.hardware as hw_mod

    # Simulate a multi-GPU node (cuda:0 = 4 GB almost full, cuda:1 = 12 GB mostly free)
    monkeypatch.setattr(
        hw_mod,
        "_probe_cuda_devices",
        lambda: [
            {
                "index": 0,
                "device_str": "cuda:0",
                "name": "GTX 1650",
                "total_vram_gb": 4.0,
                "free_vram_gb": 2.2,
                "compute_capability": (7, 5),
            },
            {
                "index": 1,
                "device_str": "cuda:1",
                "name": "RTX 3060 12GB",
                "total_vram_gb": 12.0,
                "free_vram_gb": 11.4,
                "compute_capability": (8, 6),
            },
        ],
    )
    monkeypatch.setattr(hw_mod.torch.cuda, "is_bf16_supported", lambda: True)

    auto_prof = hw_mod.detect_compute_profile("auto")
    assert auto_prof.device_str == "cuda:1"
    assert auto_prof.vram_tier == "high_12gb"
    assert auto_prof.has_flash_or_triton_attn is True
    assert auto_prof.recommended_vram_cap_gb >= 9.0

    # Explicit cuda:0 adapts down cleanly for 4 GB desktop GPU
    low_prof = hw_mod.detect_compute_profile("cuda:0")
    assert low_prof.device_str == "cuda:0"
    assert low_prof.vram_tier == "low_4gb"
    assert low_prof.recommended_vram_cap_gb <= 2.75

    cfg = SemanticsConfig()
    plan_high_utonia = hw_mod.resolve_adaptive_semantics_plan(cfg, auto_prof, preset="utonia")
    plan_low_sonata = hw_mod.resolve_adaptive_semantics_plan(cfg, low_prof, preset="sonata")
    plan_high_sonata = hw_mod.resolve_adaptive_semantics_plan(cfg, auto_prof, preset="sonata")

    assert plan_low_sonata.ptv3_tile_size_m == 8.0
    assert plan_high_sonata.ptv3_tile_size_m >= 20.0
    assert plan_high_sonata.s3dis_tile_size_m == 8.0
    assert plan_high_sonata.ptv3_max_points_per_pass > plan_low_sonata.ptv3_max_points_per_pass
    # SM 8.6 + 12 GB boosts Utonia far past Turing 6 GB's 36k ceiling
    assert plan_high_utonia.ptv3_max_points_per_pass >= 150_000

    # 24+ GB tier
    ultra_prof = hw_mod.GPUProfile(
        device_type="cuda",
        device_str="cuda:0",
        device_index=0,
        gpu_name="RTX 4090",
        compute_capability=(8, 9),
        supports_fp16=True,
        supports_bf16=True,
        has_flash_or_triton_attn=True,
        total_vram_gb=24.0,
        free_vram_gb=23.2,
        recommended_vram_cap_gb=21.1,
        recommended_precision="fp16",
        vram_tier="ultra_24gb+",
    )
    plan_ultra = hw_mod.resolve_adaptive_semantics_plan(cfg, ultra_prof, preset="concerto_large")
    assert plan_ultra.ptv3_tile_size_m == 24.0
    assert plan_ultra.ptv3_max_points_per_pass >= 500_000

    # CPU fallback stays fp32 with zero CUDA limit
    cpu_prof = hw_mod.detect_compute_profile("cpu")
    assert cpu_prof.device_type == "cpu"
    plan_cpu = hw_mod.resolve_adaptive_semantics_plan(cfg, cpu_prof, preset="sonata")
    assert plan_cpu.precision == "fp32"
    assert plan_cpu.vram_cap_gb == 0.0
