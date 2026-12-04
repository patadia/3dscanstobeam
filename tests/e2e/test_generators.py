"""Self-tests for E2E test infrastructure, synthetic E57 writer, scene builders & validators."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import laspy
import numpy as np
import pytest
from scipy.signal import find_peaks

from scan2bim.ingest.e57_loader import load_e57, restore_global_shift
from scan2bim.preprocess.dual_branch import build_dual_branches
from scan2bim.schemas import DoorElement, RevitBIMPayload, StoreyModel, WallElement
from tests.e2e.generators import (
    REQUIRED_DXF_LAYERS,
    S3DIS_CLASSES,
    GroundTruthDoor,
    GroundTruthWall,
    apply_global_shift_to_scene,
    build_door_test_scene,
    build_multi_room_scene,
    build_multi_storey_scene,
    build_semantic_clutter_scene,
    build_single_room_scene,
    match_doors_to_ground_truth,
    match_walls_to_ground_truth,
    validate_classified_laz,
    validate_dxf_file,
    validate_ifc4_file,
    validate_qa_report_file,
    validate_revit_payload_file,
    write_synthetic_e57,
)


def _assert_scene_array_invariants(scene) -> None:
    b = scene.cloud_branch_b
    assert b.xyz.dtype == np.float64
    assert b.xyz.ndim == 2 and b.xyz.shape[1] == 3
    assert b.rgb.dtype == np.float32
    assert np.all((b.rgb >= 0.0) & (b.rgb <= 1.0))
    assert b.normals is not None and b.normals.dtype == np.float64
    norms = np.linalg.norm(b.normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert b.semantic_labels is not None and b.semantic_labels.dtype == np.int32
    assert np.all((b.semantic_labels >= 0) & (b.semantic_labels <= 12))
    assert b.semantic_probs is not None and b.semantic_probs.dtype == np.float32
    assert b.semantic_probs.shape == (len(b.xyz), 13)
    assert np.allclose(b.semantic_probs.sum(axis=1), 1.0, atol=1e-5)
    assert np.array_equal(np.argmax(b.semantic_probs, axis=1), b.semantic_labels)

    a = scene.cloud_branch_a
    assert a is not None
    assert len(a.xyz) < len(b.xyz)
    assert a.xyz.dtype == np.float64
    assert a.semantic_labels is not None and a.semantic_probs is not None
    assert np.allclose(a.semantic_probs.sum(axis=1), 1.0, atol=1e-5)
    assert np.array_equal(np.argmax(a.semantic_probs, axis=1), a.semantic_labels)


def _assert_wall_slice_and_opposing_normals(scene) -> None:
    b = scene.cloud_branch_b
    wall_mask = np.isin(b.semantic_labels, [2, 6])
    assert b.normals is not None

    for wall in scene.walls:
        ux, uy = wall.u_dir
        vx, vy = wall.v_dir
        dx = b.xyz[:, 0] - wall.start_xy[0]
        dy = b.xyz[:, 1] - wall.start_xy[1]
        u = dx * ux + dy * uy
        v = dx * vx + dy * vy
        z = b.xyz[:, 2]

        in_wall = (
            wall_mask
            & (u >= 0.0)
            & (u <= wall.length)
            & (z >= wall.z_floor + 0.08)
            & (z <= wall.z_ceiling - 0.08)
            & (np.abs(b.normals[:, 2]) < 0.25)
        )
        half_t = 0.5 * wall.thickness
        pos_face = in_wall & (np.abs(v - half_t) <= 0.015)
        neg_face = in_wall & (np.abs(v + half_t) <= 0.015)

        if wall.thickness_source == "measured_dual_face":
            for slice_h in (0.6, 1.3, 2.0):
                z_lo = wall.z_floor + slice_h - 0.15
                z_hi = wall.z_floor + slice_h + 0.15
                in_slice = (z >= z_lo) & (z <= z_hi)
                assert int(np.sum(pos_face & in_slice)) >= 500
                assert int(np.sum(neg_face & in_slice)) >= 500

            n_pos = b.normals[pos_face].mean(axis=0)
            n_neg = b.normals[neg_face].mean(axis=0)
            n_pos /= np.linalg.norm(n_pos)
            n_neg /= np.linalg.norm(n_neg)
            assert float(np.dot(n_pos, n_neg)) < -0.98
            measured_t = float(np.median(v[pos_face]) - np.median(v[neg_face]))
            assert abs(measured_t - wall.thickness) < 1e-3
        else:
            assert wall.inward_normal_xy is not None
            dot_in = wall.inward_normal_xy[0] * vx + wall.inward_normal_xy[1] * vy
            expected_face = pos_face if dot_in >= 0.0 else neg_face
            other_face = neg_face if dot_in >= 0.0 else pos_face
            assert int(np.sum(expected_face)) >= 1500
            assert int(np.sum(other_face)) == 0


def test_lazy_imports_and_markers_registered(pytestconfig: pytest.Config) -> None:
    forbidden_before_runtime = (
        "ifcopenshell",
        "ezdxf",
        "networkx",
        "shapely",
        "fastapi",
        "httpx",
        "scan2bim.semantics",
        "scan2bim.geometry",
        "scan2bim.openings",
        "scan2bim.qa",
        "scan2bim.export",
        "scan2bim.api",
        "scripts.run_pipeline",
    )
    for mod in forbidden_before_runtime:
        assert mod not in sys.modules, f"{mod} was imported eagerly at module scope"

    marker_names = {line.split(":")[0].strip() for line in pytestconfig.getini("markers")}
    for expected in ("tier1", "tier2", "tier3", "tier4", "gpu", "slow_benchmark"):
        assert expected in marker_names


def test_conftest_fixtures_isolated(
    default_pipeline_config,
    output_dir: Path,
    synthetic_scenes: dict,
    single_room_scene,
) -> None:
    assert output_dir.exists()
    assert set(synthetic_scenes.keys()) == {
        "single_room",
        "multi_room",
        "door_test",
        "multi_storey",
        "semantic_clutter",
    }
    default_pipeline_config.geometry.slab_trim_m = 0.99
    assert default_pipeline_config.geometry.slab_trim_m == 0.99

    # Mutate one clone and confirm a fresh fixture clone is unaffected
    synthetic_scenes["single_room"].cloud_branch_b.xyz[0, 0] = 9999.0
    assert abs(single_room_scene.cloud_branch_b.xyz[0, 0]) < 10.0


def test_e57_writer_route_a_posed_float64_shift(tmp_e57_factory) -> None:
    local_xyz = np.array(
        [[0.0, 0.0, 0.0], [1.234567, 2.345678, 3.0], [4.0, 3.0, 2.5]], dtype=np.float64
    )
    rgb_u8 = np.array([[200, 100, 50], [120, 180, 90], [255, 255, 255]], dtype=np.uint8)
    shift = (345120.4512, 2468910.1834, 12.0450)
    e57_path = tmp_e57_factory(local_xyz, rgb_u8, translation=shift, use_double_coords=False)

    ingested = load_e57(e57_path)
    restored = restore_global_shift(ingested.cloud.xyz, ingested.shift_metadata)
    expected_world = local_xyz + np.asarray(shift, dtype=np.float64)[None, :]
    assert float(np.max(np.abs(restored - expected_world))) < 1e-6
    assert ingested.shift_metadata.has_rgb is True
    assert ingested.shift_metadata.scanner_pose_count == 1


def test_e57_writer_route_b_double_coords_and_intensity(tmp_e57_factory) -> None:
    world_xyz = np.array(
        [
            [345120.12345678, 2468910.23456789, 12.045],
            [345121.35802468, 2468912.58024691, 15.045],
            [345124.98765432, 2468913.11111111, 14.545],
        ],
        dtype=np.float64,
    )
    rgb_u8 = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
    intensity = np.array([0.25, 0.50, 0.75], dtype=np.float32)
    normals = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    e57_path = tmp_e57_factory(
        world_xyz,
        rgb_u8,
        intensity=intensity,
        normals=normals,
        use_double_coords=True,
    )
    ingested = load_e57(e57_path)
    restored = restore_global_shift(ingested.cloud.xyz, ingested.shift_metadata)
    assert float(np.max(np.abs(restored - world_xyz))) < 1e-6
    assert ingested.cloud.intensity is not None
    assert np.allclose(ingested.cloud.intensity, intensity, atol=1e-5)


def test_e57_writer_multiscan_both_routes(tmp_e57_factory) -> None:
    xyz0 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 2.0]], dtype=np.float64)
    xyz1 = np.array([[2.0, 1.0, 0.0], [3.0, 1.0, 2.0]], dtype=np.float64)
    rgb0 = np.full((2, 3), 200, dtype=np.uint8)
    rgb1 = np.full((2, 3), 100, dtype=np.uint8)
    rot90_z = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))

    for use_double in (False, True):
        path = tmp_e57_factory(
            xyz0,
            rgb0,
            translation=(1.0, 2.0, 0.0),
            use_double_coords=use_double,
            extra_scans=[
                {
                    "xyz": xyz1,
                    "rgb_u8": rgb1,
                    "translation": (5.0, 2.0, 0.0),
                    "rotation_wxyz": rot90_z,
                }
            ],
        )
        ingested = load_e57(path)
        assert len(ingested.cloud.xyz) == 4
        assert ingested.shift_metadata.scanner_pose_count == 2
        assert ingested.cloud.scan_indices is not None
        assert np.array_equal(ingested.cloud.scan_indices, np.array([0, 0, 1, 1], dtype=np.int32))


def test_e57_writer_warnings_and_negative_cases(tmp_e57_factory, tmp_path: Path) -> None:
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 2.0]], dtype=np.float64)
    no_rgb_path = tmp_e57_factory(xyz, None, intensity=np.array([0.2, 0.8], dtype=np.float32))
    ingested_no_rgb = load_e57(no_rgb_path)
    assert ingested_no_rgb.shift_metadata.has_rgb is False
    assert "NO_RGB_WARNING" in ingested_no_rgb.shift_metadata.warnings

    tall_xyz = np.array([[0.0, 0.0, 0.0], [100.0, 100.0, 75.0]], dtype=np.float64)
    tall_path = tmp_e57_factory(tall_xyz, np.full((2, 3), 128, dtype=np.uint8))
    ingested_tall = load_e57(tall_path)
    assert "SCALE_WARNING_POSSIBLE_MM" in ingested_tall.shift_metadata.warnings

    zero_path = tmp_e57_factory(zero_scans=True)
    with pytest.raises(ValueError, match="no 3D scans"):
        load_e57(zero_path)

    empty_path = tmp_e57_factory(empty_scan=True)
    with pytest.raises(ValueError, match="zero valid points"):
        load_e57(empty_path)

    with pytest.raises(ValueError, match="cannot both be True"):
        write_synthetic_e57(tmp_path / "bad.e57", zero_scans=True, empty_scan=True)

    with pytest.raises(ValueError, match="floating"):
        write_synthetic_e57(tmp_path / "bad_rgb.e57", xyz, np.ones((2, 3), dtype=np.float32))

    oob_rgb = np.array([[300, -1, 0], [0, 0, 255]], dtype=np.int32)
    for use_double in (False, True):
        with pytest.raises(ValueError, match="0\\.\\.255"):
            write_synthetic_e57(
                tmp_path / f"oob_rgb_{use_double}.e57",
                xyz,
                oob_rgb,
                use_double_coords=use_double,
            )
        with pytest.raises(ValueError, match="non-zero norm"):
            write_synthetic_e57(
                tmp_path / f"zero_quat_{use_double}.e57",
                xyz,
                np.full((2, 3), 128, dtype=np.uint8),
                rotation_wxyz=(0.0, 0.0, 0.0, 0.0),
                use_double_coords=use_double,
            )

    nonunit_path = write_synthetic_e57(
        tmp_path / "nonunit_quat_route_b.e57",
        xyz,
        np.full((2, 3), 128, dtype=np.uint8),
        rotation_wxyz=(2.0, 0.0, 0.0, 2.0),
        use_double_coords=True,
    )
    import pye57

    with pye57.E57(str(nonunit_path)) as e57_file:
        hdr_rot = np.asarray(e57_file.get_header(0).rotation, dtype=np.float64)
    assert float(np.linalg.norm(hdr_rot)) == pytest.approx(1.0, abs=1e-9)
    assert np.allclose(hdr_rot, [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], atol=1e-9)
    ingested_nonunit = load_e57(nonunit_path)
    assert len(ingested_nonunit.poses) == 1
    rot_mat = np.asarray(ingested_nonunit.poses[0].rotation_matrix, dtype=np.float64)
    assert np.allclose(rot_mat @ rot_mat.T, np.eye(3), atol=1e-9)

    with pytest.raises(ValueError, match="xyz is required"):
        write_synthetic_e57(tmp_path / "no_xyz.e57")

    with pytest.raises(FileNotFoundError):
        load_e57(tmp_path / "does_not_exist.e57")


def test_m1_e57_to_dual_branch_round_trip(tmp_e57_factory) -> None:
    scene = build_single_room_scene(point_spacing_m=0.012, seed=101)
    pose = scene.scanner_poses[0]
    pose_tr = np.asarray(pose.translation, dtype=np.float64)
    # Subtract scanner pose so load_e57(..., transform=True) restores room coordinates cleanly
    scan_local_xyz = scene.cloud_branch_b.xyz - pose_tr[None, :]
    rgb_u8 = np.clip(np.round(scene.cloud_branch_b.rgb * 255.0), 0, 255).astype(np.uint8)

    e57_path = tmp_e57_factory(scan_local_xyz, rgb_u8, translation=pose_tr)
    ingested = load_e57(e57_path)
    dual = build_dual_branches(
        ingested.cloud, ingested.poses, ingested.shift_metadata.global_shift_float64
    )

    assert dual.normal_orientation_method == "e57_scanner_pose"
    assert dual.branch_b.xyz.dtype == np.float64
    assert dual.branch_a.xyz.dtype == np.float64
    assert len(dual.branch_b.xyz) > len(dual.branch_a.xyz) > 0
    assert dual.branch_b.normals is not None
    norms = np.linalg.norm(dual.branch_b.normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)

    pose_shifted = pose_tr - np.asarray(ingested.shift_metadata.global_shift_float64)
    to_scanner = pose_shifted[None, :] - dual.branch_b.xyz
    dots = np.sum(dual.branch_b.normals * to_scanner, axis=1)
    assert float(np.mean(dots > 0.0)) >= 0.98


def test_scene_builder_single_room_determinism_and_options() -> None:
    s1 = build_single_room_scene(include_moldings=True, single_sided_wall_indices=(0,), seed=77)
    s2 = build_single_room_scene(include_moldings=True, single_sided_wall_indices=(0,), seed=77)

    assert np.array_equal(s1.cloud_branch_b.xyz, s2.cloud_branch_b.xyz)
    assert np.array_equal(s1.cloud_branch_b.semantic_labels, s2.cloud_branch_b.semantic_labels)
    _assert_scene_array_invariants(s1)
    _assert_wall_slice_and_opposing_normals(s1)
    assert s1.walls[0].thickness_source == "inferred_default"
    assert all(w.thickness_source == "measured_dual_face" for w in s1.walls[1:])


@pytest.mark.parametrize("layout", ["two_room", "t_junction", "x_junction", "l_shaped"])
def test_scene_builder_multi_room_layouts(layout: str) -> None:
    scene = build_multi_room_scene(
        layout=layout,  # type: ignore[arg-type]
        include_inferred_exterior=(layout == "two_room"),
        include_clutter=True,
        seed=55,
    )
    _assert_scene_array_invariants(scene)
    _assert_wall_slice_and_opposing_normals(scene)
    if layout == "two_room":
        assert scene.walls[0].thickness_source == "inferred_default"
        assert scene.walls[-1].thickness == pytest.approx(0.15)
    assert len(scene.clutter_boxes) >= 1


def test_scene_builder_door_test_and_occlusions() -> None:
    scene = build_door_test_scene(
        include_double_door=True, include_bookcase_occlusion=True, seed=44
    )
    _assert_scene_array_invariants(scene)
    _assert_wall_slice_and_opposing_normals(scene)

    assert len(scene.doors) == 3
    open_door, closed_door, double_door = scene.doors
    assert open_door.door_state == "open"
    assert closed_door.door_state == "closed" and closed_door.recess_m == pytest.approx(0.04)
    assert double_door.family_hint == "Double-Flush" and double_door.width > 1.30

    b = scene.cloud_branch_b
    assert b.semantic_probs is not None
    # Verify open door: void in wall faces + threshold floor + angled leaf (< 500 pts/slice)
    w0 = scene.walls[0]
    ux, uy = w0.u_dir
    vx, vy = w0.v_dir
    dx = b.xyz[:, 0] - w0.start_xy[0]
    dy = b.xyz[:, 1] - w0.start_xy[1]
    u = dx * ux + dy * uy
    v = dx * vx + dy * vy
    z = b.xyz[:, 2]

    in_open_u = (u > open_door.u_center - 0.40) & (u < open_door.u_center + 0.40)
    in_open_wall_band = (
        in_open_u
        & (np.abs(np.abs(v) - 0.10) < 0.015)
        & (z > 0.15)
        & (z < open_door.height - 0.15)
    )
    assert int(np.sum(in_open_wall_band)) == 0

    threshold_floor = (
        in_open_u & (np.abs(v) <= 0.10) & (z <= 0.05) & (b.semantic_labels == 1)
    )
    assert int(np.sum(threshold_floor)) > 200

    # Angled open leaf must stay < 500 pts per 0.30 m slice
    leaf_pts = (b.semantic_labels == 6) & (v > 0.105) & (u > open_door.u_center - 0.5) & (
        u < open_door.u_center + 0.5
    )
    assert int(np.sum(leaf_pts)) > 500
    for h in (0.6, 1.3, 2.0):
        slice_cnt = int(np.sum(leaf_pts & (z >= h - 0.15) & (z <= h + 0.15)))
        assert slice_cnt < 500

    # Verify closed door recess +/-0.06 m and door prob >= 0.75
    w2 = scene.walls[2]
    u2 = (b.xyz[:, 0] - w2.start_xy[0]) * w2.u_dir[0] + (
        b.xyz[:, 1] - w2.start_xy[1]
    ) * w2.u_dir[1]
    v2 = (b.xyz[:, 0] - w2.start_xy[0]) * w2.v_dir[0] + (
        b.xyz[:, 1] - w2.start_xy[1]
    ) * w2.v_dir[1]
    closed_pts = (
        (u2 > closed_door.u_center - 0.35)
        & (u2 < closed_door.u_center + 0.35)
        & (z > 0.2)
        & (z < 1.9)
        & (b.semantic_labels == 6)
    )
    assert int(np.sum(closed_pts)) > 1000
    assert float(np.min(b.semantic_probs[closed_pts, 6])) >= 0.75
    assert float(np.median(np.abs(v2[closed_pts]))) == pytest.approx(0.06, abs=0.005)

    # Verify desk occlusion has 0 threshold floor points across v=0
    desk_thresh = (u > 3.6) & (u < 5.0) & (np.abs(v) < 0.08) & (z < 0.05) & (
        b.semantic_labels == 1
    )
    assert int(np.sum(desk_thresh)) == 0


def test_scene_builder_multi_storey_and_z_peaks() -> None:
    scene = build_multi_storey_scene(seed=45)
    _assert_scene_array_invariants(scene)
    _assert_wall_slice_and_opposing_normals(scene)
    assert len(scene.storeys) == 2
    assert len(scene.scanner_poses) == 2

    b = scene.cloud_branch_b
    slab_pts = b.xyz[np.isin(b.semantic_labels, [0, 1])]
    z_min, z_max = float(slab_pts[:, 2].min()), float(slab_pts[:, 2].max())
    bins = np.arange(z_min - 0.03, z_max + 0.05, 0.02)
    hist, edges = np.histogram(slab_pts[:, 2], bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    peaks, _ = find_peaks(hist, height=5000, distance=int(0.15 / 0.02))
    peak_z = sorted(float(centers[p]) for p in peaks)
    expected_z = sorted(
        [s.z_floor for s in scene.storeys] + [s.z_ceiling for s in scene.storeys]
    )
    assert len(peak_z) == 4
    for p_z, e_z in zip(peak_z, expected_z, strict=True):
        assert abs(p_z - e_z) <= 0.02


def test_scene_builder_semantic_clutter_and_global_shift() -> None:
    scene = build_semantic_clutter_scene(seed=46)
    _assert_scene_array_invariants(scene)
    _assert_wall_slice_and_opposing_normals(scene)

    labels = scene.cloud_branch_b.semantic_labels
    assert labels is not None
    unique_cls = set(int(c) for c in np.unique(labels))
    assert unique_cls == set(S3DIS_CLASSES.keys())
    assert scene.expected_masks is not None
    assert int(np.sum(scene.expected_masks["window_mask"])) > 0
    assert int(np.sum(scene.expected_masks["column_mask"])) > 0
    assert int(np.sum(scene.expected_masks["beam_mask"])) > 0
    assert np.array_equal(scene.expected_masks["window_mask"], labels == 5)
    assert np.array_equal(scene.expected_masks["column_mask"], labels == 4)
    assert np.array_equal(scene.expected_masks["beam_mask"], labels == 3)

    shift = (345120.4512, 2468910.1834, 12.0450)
    shifted, meta = apply_global_shift_to_scene(scene, shift)
    assert shifted.global_shift == shift
    assert meta.global_shift_float64 == shift
    restored = restore_global_shift(shifted.cloud_branch_b.xyz, meta)
    expected = scene.cloud_branch_b.xyz + np.asarray(shift, dtype=np.float64)[None, :]
    assert float(np.max(np.abs(restored - expected))) < 1e-9
    assert shifted.scanner_poses[0].translation == pytest.approx(
        tuple(
            scene.scanner_poses[0].translation[i] + shift[i] for i in range(3)
        ),
        abs=1e-9,
    )


def test_validators_revit_qa_laz_and_matchers(tmp_path: Path) -> None:
    # 1. Revit BIM payload validator + dangling foreign-key rejection
    payload = RevitBIMPayload(
        project_id="PRJ-TEST",
        global_shift_float64=(345120.0, 2468910.0, 12.0),
        storeys=[StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=2.7)],
        walls=[
            WallElement(
                wall_id="W-001",
                storey_id="L1",
                start_xyz=(0.0, 0.0, 0.0),
                end_xyz=(4.0, 0.0, 0.0),
                height=2.7,
                thickness=0.20,
                thickness_source="measured_dual_face",
            )
        ],
        doors=[
            DoorElement(
                door_id="D-001",
                host_wall_id="W-001",
                family_hint="Single-Flush",
                insertion_xyz=(2.0, 0.0, 0.0),
                width=0.90,
                height=2.10,
                sill_height=0.0,
                door_state="open",
                confidence=0.92,
            )
        ],
    )
    revit_path = tmp_path / "revit_bim_payload.json"
    revit_path.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    parsed_payload = validate_revit_payload_file(revit_path)
    assert parsed_payload.project_id == "PRJ-TEST"

    bad_payload = payload.model_copy(
        update={
            "doors": [
                payload.doors[0].model_copy(update={"host_wall_id": "W-MISSING"})
            ]
        }
    )
    bad_revit_path = tmp_path / "bad_revit.json"
    bad_revit_path.write_text(bad_payload.model_dump_json(indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="missing host walls"):
        validate_revit_payload_file(bad_revit_path)

    # 2. QA report validator + invariant violation detection
    qa_report = {
        "project_id": "PRJ-TEST",
        "pass_within_2cm_pct": 90.0,
        "total_elements": 2,
        "passed_elements": 1,
        "review_required_elements": 1,
        "overall_rmse_m": 0.014,
        "metrics": [
            {
                "element_id": "W-001",
                "element_type": "wall",
                "rmse_m": 0.005,
                "p90_error_m": 0.011,
                "pct_within_2cm": 97.5,
                "pct_within_5cm": 99.8,
                "qa_status": "PASS",
            },
            {
                "element_id": "W-002",
                "element_type": "wall",
                "rmse_m": 0.025,
                "p90_error_m": 0.042,
                "pct_within_2cm": 78.0,
                "pct_within_5cm": 92.0,
                "qa_status": "REVIEW_REQUIRED",
            },
        ],
        "flagged_element_ids": ["W-002"],
    }
    qa_path = tmp_path / "qa_report.json"
    qa_path.write_text(json.dumps(qa_report), encoding="utf-8")
    qa_res = validate_qa_report_file(qa_path)
    assert qa_res["valid"] is True

    bad_qa = json.loads(json.dumps(qa_report))
    bad_qa["metrics"][1]["qa_status"] = "PASS"
    bad_qa_path = tmp_path / "bad_qa.json"
    bad_qa_path.write_text(json.dumps(bad_qa), encoding="utf-8")
    bad_qa_res = validate_qa_report_file(bad_qa_path)
    assert bad_qa_res["valid"] is False

    # 3. Classified LAZ validator
    laz_path = tmp_path / "classified.laz"
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.add_extra_dim(laspy.ExtraBytesParams(name="normal_x", type=np.float32))
    header.add_extra_dim(laspy.ExtraBytesParams(name="normal_y", type=np.float32))
    header.add_extra_dim(laspy.ExtraBytesParams(name="normal_z", type=np.float32))
    las = laspy.LasData(header)
    las.x = np.array([0.0, 1.0, 2.0])
    las.y = np.array([0.0, 0.5, 1.0])
    las.z = np.array([0.0, 1.5, 2.5])
    las.classification = np.array([1, 2, 6], dtype=np.uint8)
    las.red = np.array([10000, 20000, 30000], dtype=np.uint16)
    las.green = np.array([10000, 20000, 30000], dtype=np.uint16)
    las.blue = np.array([10000, 20000, 30000], dtype=np.uint16)
    las.normal_x = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    las.normal_y = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    las.normal_z = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    las.write(str(laz_path))
    laz_res = validate_classified_laz(laz_path)
    assert laz_res["valid"] is True
    assert laz_res["point_count"] == 3
    assert laz_res["unique_classes"] == [1, 2, 6]

    # 4. Wall & door matchers (orientation invariance, tolerances, false positives)
    gt_walls = [
        GroundTruthWall("GT-W1", "L1", (0.0, 0.0), (4.0, 0.0), 0.20, "measured_dual_face", 2.7,
                        0.0, 2.7),
        GroundTruthWall("GT-W2", "L1", (4.0, 0.0), (4.0, 3.0), 0.15, "measured_dual_face", 2.7,
                        0.0, 2.7),
    ]
    pred_walls = [
        # Reversed endpoints + slight noise within tolerance
        WallElement(
            wall_id="P-W2",
            storey_id="L1",
            start_xyz=(4.01, 3.01, 0.0),
            end_xyz=(3.99, -0.01, 0.0),
            height=2.7,
            thickness=0.154,
            thickness_source="measured_dual_face",
        ),
        WallElement(
            wall_id="P-W1",
            storey_id="L1",
            start_xyz=(0.01, 0.0, 0.0),
            end_xyz=(4.02, 0.01, 0.0),
            height=2.7,
            thickness=0.196,
            thickness_source="measured_dual_face",
        ),
    ]
    w_match = match_walls_to_ground_truth(pred_walls, gt_walls, tol_thickness_m=0.01)
    assert w_match["all_matched"] is True
    assert w_match["all_thickness_within_tol"] is True
    assert w_match["wall_id_map"] == {"P-W2": "GT-W2", "P-W1": "GT-W1"}

    gt_doors = [
        GroundTruthDoor("GT-D1", "GT-W1", "open", "Single-Flush", 2.0, 0.90, 2.10, 0.0,
                        (2.0, 0.0, 0.0))
    ]
    pred_doors = [
        DoorElement(
            door_id="P-D1",
            host_wall_id="P-W1",
            family_hint="Single-Flush",
            insertion_xyz=(2.01, 0.0, 0.0),
            width=0.91,
            height=2.09,
            sill_height=0.0,
            door_state="open",
            confidence=0.9,
        ),
        DoorElement(
            door_id="P-FP",
            host_wall_id="P-W2",
            family_hint="Single-Flush",
            insertion_xyz=(4.0, 1.5, 0.0),
            width=0.90,
            height=2.10,
            sill_height=0.0,
            door_state="open",
            confidence=0.5,
        ),
    ]
    d_match = match_doors_to_ground_truth(
        pred_doors, gt_doors, tol_dim_m=0.02, wall_id_map=w_match["wall_id_map"]
    )
    assert d_match["matched_count"] == 1
    assert d_match["false_positives"] == 1
    assert d_match["all_dims_within_tol"] is True
    assert d_match["all_states_match"] is True


def test_validators_regression_boundaries_and_invariants(tmp_path: Path) -> None:
    # 1. Exact IEEE 754 tolerance boundaries on walls (0.19 vs 0.20) & doors (0.92/2.12, 0.88/2.08)
    gt_w = [
        GroundTruthWall(
            "GT-W1", "L1", (0.0, 0.0), (4.0, 0.0), 0.20, "measured_dual_face", 2.7, 0.0, 2.7
        )
    ]
    pred_w_exact = [
        WallElement(
            wall_id="P-W1",
            storey_id="L1",
            start_xyz=(0.0, 0.0, 0.0),
            end_xyz=(4.0, 0.0, 0.0),
            height=2.7,
            thickness=0.19,
            thickness_source="measured_dual_face",
        )
    ]
    assert match_walls_to_ground_truth(pred_w_exact, gt_w, tol_thickness_m=0.01)[
        "all_thickness_within_tol"
    ] is True

    pred_w_over = [pred_w_exact[0].model_copy(update={"thickness": 0.189})]
    assert match_walls_to_ground_truth(pred_w_over, gt_w, tol_thickness_m=0.01)[
        "all_thickness_within_tol"
    ] is False

    gt_d = [
        GroundTruthDoor(
            "GT-D1", "GT-W1", "open", "Single-Flush", 2.0, 0.90, 2.10, 0.0, (2.0, 0.0, 0.0)
        )
    ]
    for w_val, h_val in ((0.92, 2.12), (0.88, 2.08)):
        pred_d = [
            DoorElement(
                door_id="P-D1",
                host_wall_id="P-W1",
                family_hint="Single-Flush",
                insertion_xyz=(2.0, 0.0, 0.0),
                width=w_val,
                height=h_val,
                sill_height=0.0,
                door_state="open",
                confidence=0.9,
            )
        ]
        res_d = match_doors_to_ground_truth(pred_d, gt_d, tol_dim_m=0.02)
        assert res_d["all_dims_within_tol"] is True

    pred_d_over = [
        DoorElement(
            door_id="P-D1",
            host_wall_id="P-W1",
            family_hint="Single-Flush",
            insertion_xyz=(2.0, 0.0, 0.0),
            width=0.921,
            height=2.10,
            sill_height=0.0,
            door_state="open",
            confidence=0.9,
        )
    ]
    assert match_doors_to_ground_truth(pred_d_over, gt_d, tol_dim_m=0.02)[
        "all_dims_within_tol"
    ] is False

    # 2. Partial storey_id overlap with Z-fallback for unknown storey IDs
    gt_multi = [
        GroundTruthWall(
            "GT-L1", "L1", (0.0, 0.0), (4.0, 0.0), 0.20, "measured_dual_face", 2.7, 0.0, 2.7
        ),
        GroundTruthWall(
            "GT-L2", "L2", (0.0, 0.0), (4.0, 0.0), 0.20, "measured_dual_face", 2.7, 3.05, 5.75
        ),
    ]
    pred_partial = [
        WallElement(
            wall_id="P-L1",
            storey_id="L1",
            start_xyz=(0.0, 0.0, 0.0),
            end_xyz=(4.0, 0.0, 0.0),
            height=2.7,
            thickness=0.20,
            thickness_source="measured_dual_face",
        ),
        WallElement(
            wall_id="P-L2",
            storey_id="Storey_1",
            start_xyz=(0.0, 0.0, 3.05),
            end_xyz=(4.0, 0.0, 3.05),
            height=2.7,
            thickness=0.20,
            thickness_source="measured_dual_face",
        ),
    ]
    partial_match = match_walls_to_ground_truth(pred_partial, gt_multi)
    assert partial_match["all_matched"] is True
    assert partial_match["wall_id_map"] == {"P-L1": "GT-L1", "P-L2": "GT-L2"}

    # 3. QA report validator: duplicate flagged IDs, skewed passed_elements, out-of-range pct
    base_qa = {
        "project_id": "PRJ-REG",
        "pass_within_2cm_pct": 90.0,
        "total_elements": 2,
        "passed_elements": 1,
        "review_required_elements": 1,
        "overall_rmse_m": 0.015,
        "metrics": [
            {
                "element_id": "W-1",
                "element_type": "wall",
                "rmse_m": 0.01,
                "p90_error_m": 0.02,
                "pct_within_2cm": 96.0,
                "pct_within_5cm": 99.0,
                "qa_status": "REVIEW_REQUIRED",
            },
            {
                "element_id": "W-2",
                "element_type": "wall",
                "rmse_m": 0.01,
                "p90_error_m": 0.02,
                "pct_within_2cm": 95.0,
                "pct_within_5cm": 99.0,
                "qa_status": "PASS",
            },
        ],
        "flagged_element_ids": ["W-1"],
    }
    for bad_updates in (
        {
            "passed_elements": 0,
            "review_required_elements": 2,
            "flagged_element_ids": ["W-1", "W-1"],
        },
        {"flagged_element_ids": ["W-1", "W-1"]},
        {"pass_within_2cm_pct": -10.0},
        {"pass_within_2cm_pct": 105.0},
    ):
        qa_case = json.loads(json.dumps(base_qa))
        qa_case.update(bad_updates)
        qa_p = tmp_path / "qa_invalid.json"
        qa_p.write_text(json.dumps(qa_case), encoding="utf-8")
        assert validate_qa_report_file(qa_p)["valid"] is False

    # 4. Revit payload FK checks when parent list is empty
    wall_only_payload = RevitBIMPayload(
        project_id="PRJ-FK",
        global_shift_float64=(0.0, 0.0, 0.0),
        storeys=[],
        walls=[
            WallElement(
                wall_id="W-001",
                storey_id="L1",
                start_xyz=(0.0, 0.0, 0.0),
                end_xyz=(4.0, 0.0, 0.0),
                height=2.7,
                thickness=0.20,
                thickness_source="measured_dual_face",
            )
        ],
        doors=[],
    )
    wall_only_path = tmp_path / "revit_empty_storeys.json"
    wall_only_path.write_text(wall_only_payload.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="missing storeys"):
        validate_revit_payload_file(wall_only_path)

    door_only_payload = RevitBIMPayload(
        project_id="PRJ-FK",
        global_shift_float64=(0.0, 0.0, 0.0),
        storeys=[StoreyModel(storey_id="L1", name="Level_1", z_floor=0.0, z_ceiling=2.7)],
        walls=[],
        doors=[
            DoorElement(
                door_id="D-001",
                host_wall_id="W-001",
                family_hint="Single-Flush",
                insertion_xyz=(2.0, 0.0, 0.0),
                width=0.90,
                height=2.10,
                sill_height=0.0,
                door_state="open",
                confidence=0.9,
            )
        ],
    )
    door_only_path = tmp_path / "revit_empty_walls.json"
    door_only_path.write_text(door_only_payload.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="missing host walls"):
        validate_revit_payload_file(door_only_path)


def test_validate_ifc4_file_valid_and_negative_cases(tmp_path: Path) -> None:
    ifcopenshell = pytest.importorskip("ifcopenshell")
    from ifcopenshell import api as ifc_api

    def _build_ifc4(
        out_path: Path,
        *,
        drop_wall_placement: bool = False,
        drop_fills_rel: bool = False,
    ) -> Path:
        ifc = ifcopenshell.file(schema="IFC4")
        project = ifc_api.run("root.create_entity", ifc, ifc_class="IfcProject", name="P")
        ifc_api.run("unit.assign_unit", ifc)
        model_ctx = ifc_api.run("context.add_context", ifc, context_type="Model")
        ifc_api.run(
            "context.add_context",
            ifc,
            context_type="Model",
            context_identifier="Body",
            target_view="MODEL_VIEW",
            parent=model_ctx,
        )
        site = ifc_api.run("root.create_entity", ifc, ifc_class="IfcSite", name="Site")
        bldg = ifc_api.run("root.create_entity", ifc, ifc_class="IfcBuilding", name="Bldg")
        storey = ifc_api.run(
            "root.create_entity", ifc, ifc_class="IfcBuildingStorey", name="L1"
        )
        ifc_api.run("aggregate.assign_object", ifc, products=[site], relating_object=project)
        ifc_api.run("aggregate.assign_object", ifc, products=[bldg], relating_object=site)
        ifc_api.run("aggregate.assign_object", ifc, products=[storey], relating_object=bldg)

        slab = ifc_api.run("root.create_entity", ifc, ifc_class="IfcSlab", name="Slab")
        wall = ifc_api.run("root.create_entity", ifc, ifc_class="IfcWall", name="W-1")
        opening = ifc_api.run(
            "root.create_entity", ifc, ifc_class="IfcOpeningElement", name="Op-1"
        )
        door = ifc_api.run("root.create_entity", ifc, ifc_class="IfcDoor", name="D-1")
        ifc_api.run(
            "spatial.assign_container", ifc, products=[slab, wall, door], relating_structure=storey
        )
        for product in (slab, wall, opening, door):
            ifc_api.run("geometry.edit_object_placement", ifc, product=product)

        ifc_api.run("feature.add_feature", ifc, feature=opening, element=wall)
        if not drop_fills_rel:
            ifc_api.run("feature.add_filling", ifc, opening=opening, element=door)

        qa_wall = ifc_api.run("pset.add_pset", ifc, product=wall, name="QAStatus")
        ifc_api.run("pset.edit_pset", ifc, pset=qa_wall, properties={"Status": "PASS"})
        ds_door = ifc_api.run("pset.add_pset", ifc, product=door, name="DoorState")
        ifc_api.run("pset.edit_pset", ifc, pset=ds_door, properties={"State": "open"})
        qa_door = ifc_api.run("pset.add_pset", ifc, product=door, name="QAStatus")
        ifc_api.run("pset.edit_pset", ifc, pset=qa_door, properties={"Status": "PASS"})

        if drop_wall_placement:
            wall.ObjectPlacement = None

        ifc.write(str(out_path))
        return out_path

    valid_res = validate_ifc4_file(_build_ifc4(tmp_path / "valid.ifc"))
    assert valid_res["valid"] is True
    assert valid_res["hierarchy_ok"] is True
    assert valid_res["void_fill_ok"] is True
    assert valid_res["door_state_psets_ok"] is True
    assert valid_res["qa_status_psets_ok"] is True
    assert valid_res["validation_errors"] == []

    no_place_res = validate_ifc4_file(
        _build_ifc4(tmp_path / "no_placement.ifc", drop_wall_placement=True)
    )
    assert no_place_res["valid"] is False
    assert no_place_res["hierarchy_ok"] is False
    assert any("ObjectPlacement" in err for err in no_place_res["validation_errors"])

    broken_fill_res = validate_ifc4_file(
        _build_ifc4(tmp_path / "broken_fill.ifc", drop_fills_rel=True)
    )
    assert broken_fill_res["valid"] is False
    assert broken_fill_res["void_fill_ok"] is False


def test_validate_dxf_file_valid_and_missing_layer(tmp_path: Path) -> None:
    ezdxf = pytest.importorskip("ezdxf")

    doc = ezdxf.new("R2010")
    for layer_name in REQUIRED_DXF_LAYERS:
        if layer_name not in doc.layers:
            doc.layers.add(layer_name)
    msp = doc.modelspace()
    msp.add_lwpolyline([(0.0, 0.0), (4.0, 0.0), (4.0, 0.2), (0.0, 0.2)], close=True,
                       dxfattribs={"layer": "A-WALL-CORE"})
    msp.add_line((0.0, 0.1), (4.0, 0.1), dxfattribs={"layer": "A-WALL-CENTER"})
    msp.add_line((2.0, 0.0), (2.9, 0.0), dxfattribs={"layer": "A-DOOR"})
    msp.add_arc((2.0, 0.0), radius=0.9, start_angle=0.0, end_angle=90.0,
                dxfattribs={"layer": "A-DOOR-SWING"})
    msp.add_text("REVIEW", dxfattribs={"layer": "A-QA-FLAG", "insert": (2.0, 0.5)})

    valid_dxf = tmp_path / "valid.dxf"
    doc.saveas(str(valid_dxf))
    dxf_res = validate_dxf_file(valid_dxf)
    assert dxf_res["valid"] is True
    assert dxf_res["missing_layers"] == []
    assert dxf_res["total_entities"] == 5
    assert dxf_res["bbox_min_xy"] == (0.0, 0.0)
    assert dxf_res["bbox_max_xy"] == (4.0, 0.5)

    bad_doc = ezdxf.new("R2010")
    bad_doc.layers.add("A-WALL-CORE")
    bad_doc.modelspace().add_line((0.0, 0.0), (1.0, 0.0), dxfattribs={"layer": "A-WALL-CORE"})
    bad_dxf = tmp_path / "missing_layers.dxf"
    bad_doc.saveas(str(bad_dxf))
    bad_res = validate_dxf_file(bad_dxf)
    assert bad_res["valid"] is False
    assert bad_res["missing_layers"] == [
        "A-WALL-CENTER",
        "A-DOOR",
        "A-DOOR-SWING",
        "A-QA-FLAG",
    ]
