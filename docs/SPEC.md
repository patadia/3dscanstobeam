# Technical Specification: Automated Scan-to-BIM Pipeline (RCS -> E57 -> Walls & Doors -> IFC4 / DXF / Revit)

**Version:** 1.0 (MVP Specification)
**Target Architecture:** Dual-Resolution Semantic 3D + Deterministic Topological Graph Pipeline
**Primary Objective:** Convert `.rcs` / `.e57` indoor laser scans into survey-accurate (`±2.0 cm` target tolerance) walls with real measured thickness, watertight corners, and hosted open/closed doors exported to IFC4, 2D DXF, and Revit API JSON.

---

## 1. Executive Summary & Scope

### 1.1 Problem Statement
Manual 3D drafting from raw laser scans in Revit is slow and error-prone, forcing CAD/BIM teams to trace 2D slices manually. Pure 2D raster detection loses real wall thickness, corner topology, and flush/recessed door geometry, while raw 3D deep learning alone introduces noise along edges.

### 1.2 Solution Approach
Combine **pre-trained zero-shot 3D semantic segmentation (S3DIS)** with **deterministic 3D plane fitting, multi-height face voting, NetworkX topological corner snapping, and 2D host-wall elevation projection `(u, z)`** for hybrid open/closed door detection.

### 1.3 MVP Scope (Phase 1 — Build Now)
- **Inputs:** Lossless `.e57` point clouds converted from Autodesk `.rcs`/`.rcp` (meters, RGB + Intensity, scanner poses when available).
- **Automated Detections:** Floor/ceiling storey slabs, walls with real measured thickness, closed topological corner junctions, and hosted doors (open voids + closed recessed doors).
- **Automated QA:** Point-to-model perpendicular deviation check flagging anomalies exceeding `±2.0 cm`.
- **Outputs:**
  1. Native **IFC4** (`IfcWall`, `IfcOpeningElement`, `IfcDoor`, `IfcSlab`) via `IfcOpenShell`.
  2. Clean **2D CAD floor plan (`.dxf`)** with wall thickness layers and door swing arcs via `ezdxf`.
  3. Structured **Revit API JSON payload** for downstream C# `.NET` `.rfa` family instantiation.
  4. **QA Deviation Report (`.json` + summary plots)**.

### 1.4 Phase 2 Roadmap (Out of Scope for MVP, Design Hooks Required)
- Windows, structural columns/beams, and `IfcSpace` room occupancy polygons.
- Human-in-the-loop CloudCompare correction loop + progressive fine-tuning on internal scans.
- Scene Graph + MCP (Model Context Protocol) Vision-LLM spatial tools for open-vocabulary MEP detection (ceiling fans, HVAC diffusers, conduits).

---

## 2. Reference Videos & Architectural Knowledge Base

| Reference | URL | Key Technical Concepts Adopted in This Spec |
| :--- | :--- | :--- |
| **1. Complete Scan-to-BIM to IFC4 Workflow** (Dr. Florent Poux) | https://www.youtube.com/watch?v=AQHyML8-h0s | End-to-end deterministic pipeline: semantic classes -> vertical storey peak detection (`scipy.signal.find_peaks`) -> wall axis detection -> multi-height face voting -> real wall thickness + recovery check -> `NetworkX` corner graph -> openings cut into host walls -> IFC4 export + point-to-model fit check + automated 2D DXF/PDF drawings. |
| **2. Semi-Automated Point Cloud Labeling** (Dr. Florent Poux) | https://www.youtube.com/watch?v=PUens0tKD8M | Phase-2 QA & fine-tuning workflow in CloudCompare: fixed class index table, CSF ground filtering, RANSAC plane extraction (threshold matched to wall thickness), octree Connected Components, Cloud Layers labeling, and classified `.laz` export with normals + RGB retained. |
| **3. 3D Spatial World Model & Scene Graph** (Dr. Florent Poux) | https://www.youtube.com/watch?v=N1VHtV0iJT8 | Capture -> Understand -> Deliver -> Act architecture; hierarchical data model (Points -> Segments -> Semantics -> Instances -> Spaces -> Scene Graph); exposing deterministic spatial tools via MCP to a Vision-LLM for open-vocabulary elements without letting generative AI hallucinate geometry. |
| **4. Python Open3D Segmentation & Shape Recognition** | https://www.youtube.com/watch?v=-OSVKbSsqT0 | Practical Python implementation patterns for Open3D preprocessing, multi-order RANSAC plane segmentation, and Euclidean/DBSCAN clustering refinement on indoor point clouds. |
| **Starter Reference Repository** | https://github.com/florentPoux/3d-data-materials | Reference Python scripts and sample open datasets for Scan-to-BIM prototyping and benchmarking. |

---

## 3. End-to-End System Architecture

```text
[.RCS / .RCP] --(ReCap Pro / SDK Export)--> Lossless .E57 (Meters, RGB, Intensity, Poses)
                                                  |
                                                  v
                                    [Stage 1: Ingest & Protect]
                                    - Load via pye57 (float64)
                                    - Subtract global shift -> save shift_metadata.json
                                    - Statistical Outlier Removal (clean glass/multipath)
                                         /               \
                                        v                 v
                        [Branch A: 2-3 cm Voxel]   [Branch B: 5 mm Precision]
                        - Spatial tiling (GPU)     - Estimate / preserve normals
                        - Zero-shot S3DIS infer    - Orient normals to E57 poses / tangent plane
                        - Output: Semantic IDs            |
                                        \                 |
                                         +--> cKDTree <---+
                                           Label Projection
                                                  |
                                                  v
                                    [Stage 2: Storey & Wall Engine]
                                    - Z-histogram peak detection (Floor/Ceiling slabs)
                                    - Normal filter (|nz| < 0.25) + wall/door class mask
                                    - Multi-height slicing (0.6m, 1.3m, 2.0m) + RANSAC planes
                                    - Face voting + opposing-normal thickness pairing (0.08-0.45m)
                                    - NetworkX topological graph -> watertight wall corners
                                                  |
                                                  v
                                    [Stage 3: 3-Signal Door Engine]
                                    - Unroll each wall to 2D (u, z) grid @ 1 cm/px
                                    - Channels: Occupancy | Signed Depth Residual | RGB+Prob
                                    - Open Door: Floor-touching void + leaf/threshold check
                                    - Closed Door: 2-8 cm depth recess + S3DIS door fusion
                                    - Bind as hosted opening (u1, u2, z_bot, z_top) on host wall
                                                  |
                                                  v
                                    [Stage 4: QA & Multi-Format Export]
                                    - Restore float64 global shift
                                    - Point-to-surface residual check (flag <90% within +-2.0 cm)
                                    - Export: IFC4 (.ifc), 2D CAD (.dxf), Revit API (.json), QA (.json)
```

---

## 4. Target Repository Structure

```text
.
├── AGENTS.md
├── pyproject.toml
├── configs/
│   └── default.yaml              # All tunable thresholds & model settings
├── docs/
│   └── SPEC.md
├── sample/                       # Local sample .rcs / .e57 / .rvt benchmark data
├── scripts/
│   ├── convert_pts_to_e57.sh     # CloudCompare CLI helper if needed
│   └── run_pipeline.py           # CLI entrypoint: e57 -> ifc + dxf + json + qa
├── src/
│   └── scan2bim/
│       ├── __init__.py
│       ├── schemas.py            # Pydantic v2 data contracts
│       ├── ingest/
│       │   └── e57_loader.py     # pye57 loader + float64 shift manager
│       ├── preprocess/
│       │   └── dual_branch.py    # SOR denoising, 2-3cm & 5mm voxels, oriented normals
│       ├── semantics/
│       │   ├── s3dis_infer.py    # Open3D-ML zero-shot inference + spatial tiling
│       │   └── label_transfer.py # cKDTree label projection to 5mm cloud
│       ├── geometry/
│       │   ├── storey_detector.py # Z-histogram + scipy.signal.find_peaks
│       │   ├── wall_extractor.py  # Multi-height plane extraction, voting, thickness
│       │   └── corner_graph.py    # NetworkX centerline extension & corner snapping
│       ├── openings/
│       │   ├── wall_unroller.py  # Local (u, z) 1 cm/px 3-channel grid generator
│       │   └── door_detector.py  # Hybrid open-void + closed-recess door detection
│       ├── qa/
│       │   └── fit_checker.py    # Point-to-model residual QA & anomaly flagging
│       ├── export/
│       │   ├── ifc_exporter.py   # IfcOpenShell IFC4 generator
│       │   ├── dxf_exporter.py   # ezdxf 2D floorplan & door swings
│       │   └── revit_json.py     # Revit C# add-in JSON contract exporter
│       └── api/
│           └── main.py           # FastAPI service for async job upload & payload fetch
└── tests/
    ├── fixtures/
    │   └── synthetic_room.py     # Generates ground-truth synthetic room point cloud
    ├── test_ingest_shift.py
    ├── test_walls_corners.py
    ├── test_door_detection.py
    └── test_ifc_dxf_export.py
```

---

## 5. Detailed Module Specifications

### Module 1: RCS-to-E57 Contract & E57 Ingestion (`src/scan2bim/ingest/e57_loader.py`)
- **Upstream Conversion Rule (Pre-Ingestion):**
  - Primary: Export `.rcs`/`.rcp` from Autodesk ReCap Pro to uncompressed `.e57` in meters, preserving full point density, RGB, intensity, and scanner positions.
  - Fallback: AutoCAD `.NET`/ReCap SDK `.pts` export followed by `CloudCompare -SILENT -O scan.pts -C_EXPORT_FMT E57 -SAVE_CLOUDS`.
- **Loader Requirements:**
  - Read `.e57` using `pye57` (`ignore_missing_fields=True`).
  - Extract `cartesianX/Y/Z` as `np.float64`, normalize RGB to `[0, 1]` (if RGB missing, map normalized intensity to 3-channel grayscale and log a `NO_RGB_WARNING`), and extract scanner pose headers (`translation`, `rotation_matrix`) if structured (and preserve `nor:normalX/Y/Z` if present).
  - Verify Z-up orientation and metric scale (warn if bounding box height exceeds `50.0` units, indicating millimeters instead of meters).
  - Compute `global_shift = xyz.min(axis=0)` (`float64`), subtract it, and save to `shift_metadata.json`.

### Module 2: Preprocessing & Dual-Resolution Branching (`src/scan2bim/preprocess/dual_branch.py`)
- **Denoising:** Apply Open3D Statistical Outlier Removal (`nb_neighbors=20`, `std_ratio=2.0`) to strip multipath reflections near glass doors and mirrors.
- **Branch A (AI Semantics Cloud):** Voxel-downsample to `voxel_size = 0.025 m` (configurable `0.02-0.03 m`).
- **Branch B (Geometric Precision Cloud):** Voxel-downsample to `voxel_size = 0.005 m` (`5 mm`).
  - Estimate surface normals (`radius=0.05`, `max_nn=30`) or preserve/re-validate pre-existing normals.
  - If structured multi-station `.e57` scanner poses are available, orient normals toward the capturing scanner origin; otherwise use `orient_normals_consistent_tangent_plane`.

### Module 3: Zero-Shot 3D Semantic Segmentation (`src/scan2bim/semantics/`)
- **Default Pre-Trained Checkpoints (S3DIS 13-class schema):**
  - Primary (sharper boundaries): `point-transformer.s3dis-area5.open3d`
  - Fast fallback: `randlanet.s3dis-area3.open3d`
- **S3DIS Class Mapping:** `0: ceiling`, `1: floor`, `2: wall`, `3: beam`, `4: column`, `5: window`, `6: door`, `7-12: furniture/clutter`.
- **Memory Management (6-8 GB VRAM):** Tile large rooms along XY into overlapping blocks (default `4m x 4m` with `1m` overlap for 6 GB RTX 2060; configurable up to `6m x 6m` on 8 GB+ GPUs), run batched inference, merge class probabilities in overlap zones, and release CUDA cache between tiles.
- **Label Transfer:** Query `scipy.spatial.cKDTree` on Branch A coordinates to assign semantic class IDs and confidence scores to every point in Branch B (`5 mm`). Save intermediate classified `.laz` via `laspy` for optional CloudCompare inspection.

### Module 4: Storey Detection & Deterministic Wall Reconstruction (`src/scan2bim/geometry/`)
1. **Storey Peak Detection (`storey_detector.py`):**
   - Build a Z-axis histogram (`bin_size = 0.02 m`) weighted by floor and ceiling points.
   - Run `scipy.signal.find_peaks` with minimum inter-peak distance (`min_ceiling_height = 2.1 m`) to lock exact `z_floor` and `z_ceiling`.
   - Trim points within `0.08 m` of `z_floor` and `z_ceiling` before wall fitting to avoid baseboard/cornice skew.
2. **Multi-Height Wall Plane Extraction & Voting (`wall_extractor.py`):**
   - Filter Branch B points where `class in {wall, door}` AND vertical normal condition `abs(nz) < 0.25`.
   - Slice filtered points across multiple elevation bands (default: `z_floor + [0.6m, 1.3m, 2.0m]`, band thickness `0.30 m`).
   - Run iterative RANSAC plane segmentation (`distance_threshold = 0.015 m`, `min_points = 500`) or cluster coplanar segments across bands.
   - Apply multi-height face voting: merge coplanar segments aligned in normal direction (within `5 deg`) and perpendicular offset (within `0.03 m`) across elevation slices so furniture/whiteboard occlusions do not fracture continuous walls.
   - Wall Thickness Pairing & Recovery: Match opposing parallel wall faces (dot product of normals `< -0.98`) with perpendicular separation in `[0.08, 0.45] m` to compute real measured wall thickness and centerline. For single-sided exterior/occluded walls with no opposing face, apply a configurable default thickness (`default_single_wall_thickness = 0.20 m`) and tag `thickness_source = "inferred_default"`.
3. **Topological Corner Graph (`corner_graph.py`):**
   - Project wall centerlines onto the 2D XY plane.
   - Build a `NetworkX` graph extending collinear/intersecting wall centerlines within a snapping tolerance (`snap_radius = 0.35 m`) to form clean L-junctions, T-junctions, and X-junctions.
   - Trim dangling overshoots and output watertight wall polygons and clean start/end centerlines.

### Module 5: 3-Signal Wall-Elevation Door Detector (`src/scan2bim/openings/`)
Process doors independently per host wall so every door binds cleanly to its parent wall:
1. **Wall Unrolling (`wall_unroller.py`):**
   - For each wall, gather all Branch B points (all classes) within `±0.15 m` perpendicular to the wall centerline.
   - Transform points into wall-local coordinates `(u, v, z)` where `u` is distance along the wall, `v` is signed perpendicular offset from the fitted wall face, and `z` is height above `z_floor`.
   - Rasterize onto a `0.01 m` (`1 cm/pixel`) 2D `(u, z)` grid producing three aligned channels:
     - `C0`: Point occupancy/density map.
     - `C1`: Median signed depth residual `v` (reveals recessed closed door slabs).
     - `C2`: S3DIS door class probability + RGB intensity edge map.
2. **Open-Door Detection (Void Geometry):**
   - Find vertical rectangular low-occupancy voids starting near floor (`z_bot <= 0.10 m`) with geometric priors: width in `[0.70, 2.20] m`, height in `[1.90, 2.45] m`.
   - Reject furniture occlusions by verifying at least one confirmation signal: (a) continuous floor points passing through the doorway threshold, OR (b) an angled planar door-leaf point cluster adjacent to either jamb (`u1` or `u2`). Tag `door_state = "open"`.
3. **Closed-Door Detection (Recess + Semantic Fusion):**
   - Detect rectangular regions in `C1` with a consistent depth recess (`0.02 <= |v| <= 0.08 m`) bounded by sharp vertical jamb gradients, fused with `C2` S3DIS door probability `>= 0.35`.
   - Enforce geometric priors (`width in [0.70, 2.20] m`, `height in [1.90, 2.45] m`, `z_bot <= 0.10 m`). Tag `door_state = "closed"`.
4. **3D Back-Projection:** Convert verified `(u1, u2, z_bot, z_top)` back to shifted 3D coordinates, determine single vs. double door (`width > 1.30 m` -> double), and attach to `host_wall_id`.

### Module 6: Automated Deviation QA (`src/scan2bim/qa/fit_checker.py`)
- Compute perpendicular distance from every supporting Branch B point to its assigned reconstructed Wall plane or Door bounding frame.
- Calculate per-element metrics: `rmse_m`, `p90_error_m`, `pct_within_2cm`, `pct_within_5cm`.
- Flag `qa_status = "REVIEW_REQUIRED"` for any element where `pct_within_2cm < 90.0%` or `thickness_source == "inferred_default"`.

### Module 7: Multi-Format Export (`src/scan2bim/export/` & `src/scan2bim/api/`)
- Restore `global_shift` (`float64`) before writing final geometry (optionally support local-origin export flag for Revit internal origin workflows).
- **IFC4 (`ifc_exporter.py`):** Use `IfcOpenShell` to emit valid IFC4 hierarchy: `IfcProject -> IfcSite -> IfcBuilding -> IfcBuildingStorey -> IfcSlab` (floor/ceiling) `+ IfcWall` (with measured thickness) `+ IfcRelVoidsElement` (`IfcOpeningElement`) `+ IfcRelFillsElement` (`IfcDoor` with `DoorState` and `QAStatus` custom property sets).
- **2D CAD (`dxf_exporter.py`):** Use `ezdxf` to output layered `.dxf` (`A-WALL-CORE`, `A-WALL-CENTER`, `A-DOOR`, `A-DOOR-SWING`, `A-QA-FLAG`).
- **Revit JSON (`revit_json.py`) & FastAPI (`main.py`):** Serve validated JSON contract below via `GET /projects/{project_id}/bim-payload`.

---

## 6. Core Data Contracts (JSON Schemas)

### 6.1 `shift_metadata.json`
```json
{
  "source_file": "floor_02_scan.e57",
  "units": "meters",
  "global_shift_float64": [345120.4512, 2468910.1834, 12.0450],
  "has_rgb": true,
  "scanner_pose_count": 14
}
```

### 6.2 `revit_bim_payload.json`
```json
{
  "schema_version": "1.0",
  "project_id": "PRJ-001",
  "units": "meters",
  "coordinate_mode": "local_shifted",
  "global_shift_float64": [345120.4512, 2468910.1834, 12.0450],
  "storeys": [
    {
      "storey_id": "L1",
      "name": "Level_1",
      "z_floor": 0.0,
      "z_ceiling": 3.02
    }
  ],
  "walls": [
    {
      "wall_id": "W-001",
      "storey_id": "L1",
      "start_xyz": [0.0, 0.0, 0.0],
      "end_xyz": [8.45, 0.0, 0.0],
      "height": 3.02,
      "thickness": 0.23,
      "thickness_source": "measured_dual_face",
      "qa_pct_within_2cm": 96.4,
      "qa_status": "PASS"
    }
  ],
  "doors": [
    {
      "door_id": "D-001",
      "host_wall_id": "W-001",
      "family_hint": "Single-Flush",
      "insertion_xyz": [3.20, 0.0, 0.0],
      "width": 0.92,
      "height": 2.10,
      "sill_height": 0.0,
      "door_state": "closed",
      "confidence": 0.89,
      "qa_status": "PASS"
    }
  ]
}
```

---

## 7. Tech Stack & Python Dependencies
- **Core 3D & Point Cloud:** `pye57`, `open3d` (with `open3d-ml` / PyTorch backend), `laspy[lazrs]`, `numpy`, `scipy`
- **Geometry, Graphs & 2D Vision:** `networkx`, `shapely`, `opencv-python-headless`, `scikit-learn`
- **BIM & CAD Export:** `ifcopenshell`, `ezdxf`
- **API & Validation:** `fastapi`, `uvicorn`, `pydantic>=2.0`, `pyyaml`, `pytest`, `ruff`
- **Hardware Target:** Python `3.10+`, CUDA-enabled GPU (6–8 GB VRAM for Branch A inference; CPU multi-threading for Branch B geometry).

---

## 8. Implementation Milestones & Verification Gates

| Milestone | Scope | Automated Acceptance Test |
| :--- | :--- | :--- |
| **M1: Ingestion & Synthetic Fixture** | `e57_loader.py`, `dual_branch.py`, `synthetic_room.py` | Load synthetic `.e57` with large survey offset (`>100,000 m`), verify round-trip `float64` shift error `< 1e-6 m`, confirm Branch A (`2.5 cm`) and Branch B (`5 mm`) point clouds with oriented normals. |
| **M2: Zero-Shot S3DIS Semantics** | `s3dis_infer.py`, `label_transfer.py` | Run tiled S3DIS inference within `< 7.5 GB` peak VRAM (`< 5.5 GB` on 6 GB RTX 2060), project labels cleanly to Branch B via `cKDTree`, export classified `.laz` readable in CloudCompare. |
| **M3: Storeys, Walls & Corner Graph** | `storey_detector.py`, `wall_extractor.py`, `corner_graph.py` | On synthetic multi-room scan with known `20 cm` and `15 cm` walls + synthetic clutter blocks: recover floor/ceiling height within `±1.0 cm`, wall thickness within `±1.0 cm`, and 100% closed corner junctions in `NetworkX`. |
| **M4: 3-Signal Door Detector** | `wall_unroller.py`, `door_detector.py` | On synthetic room containing 1 open door, 1 closed recessed door (`4 cm` recess), and 1 desk occluding a wall: detect both doors with width/height error `±2.0 cm`, 0 false positives on the desk occlusion. |
| **M5: QA Checker & Exporters** | `fit_checker.py`, `ifc_exporter.py`, `dxf_exporter.py`, `revit_json.py` | Generate valid IFC4 passing `IfcOpenShell` schema validation (doors properly voiding host walls), generate `.dxf` with wall/door layers, emit valid `revit_bim_payload.json` + QA report. |
| **M6: CLI + FastAPI + Real E57 Benchmark** | `run_pipeline.py`, `api/main.py` | Run end-to-end on `sample/sample_es.e57`; generate QA deviation report showing wall/door residual metrics and flagged review elements. |

---

## 9. Phase 2 Extension Hooks (Design Now, Build Next)
- Keep S3DIS class masks for `window`, `column`, and `beam` preserved in Branch B so window sill/head extraction can reuse `wall_unroller.py` directly.
- Structure `revit_bim_payload.json` with an extensible `elements` / `scene_graph` section so future MCP tools (e.g., `slice_ceiling_band`, `query_room_objects`, `project_ortho_patch`) can expose ceiling-band clutter clusters to a Vision-LLM for ceiling fan and MEP extraction without rewriting the core geometry engine.
