# Technical Specification: Automated Scan-to-BIM Pipeline (E57 -> Multi-Model Semantics -> Walls, Slabs & Doors -> IFC4 / DXF / Revit)

**Version:** 2.0  
**Target Architecture:** Dual-Resolution Multi-Model 3D Segmentation + Deterministic Topological Graph + Adaptive Any-GPU Scheduler  
**Primary Objective:** Convert `.rcs` / `.e57` indoor laser scans into survey-accurate (`±2.0 cm` target tolerance) storey slabs, walls with real measured thickness, watertight corners, and hosted open/closed doors exported to IFC4, 2D DXF, and Revit API JSON, backed by an interactive WebGL2 Model Comparison Studio.

---

## 1. Executive Summary & Scope

### 1.1 Problem Statement
Manual 3D drafting from raw laser scans in Revit is slow and error-prone, forcing CAD/BIM teams to trace 2D slices manually. Pure 2D raster detection loses real wall thickness, corner topology, and recessed door geometry, while raw 3D neural predictions alone miss thin architectural details or suffer on non-uniform indoor scan densities and varying GPU hardware.

### 1.2 Solution Approach
Combine **multi-model zero-shot 3D semantic segmentation** (PTv3 foundation encoders, S3DIS classic networks, and Dr. Florent Poux geometric/superpoint methods) with **deterministic 3D plane fitting, multi-height face voting, NetworkX topological corner snapping, tight morphological slab footprint generation, and 2D host-wall elevation projection `(u, z)`** for hybrid open/closed door detection—automatically adapting VRAM caps, spatial tile sizes, and batch workloads to whatever GPU/CPU hardware is available.

### 1.3 Core Capabilities
- **Inputs:** Lossless `.e57` point clouds (meters, RGB + Intensity, scanner poses and pre-existing normals when available).
- **Universal Compute Adaptation (`hardware.py`):** Automatic detection of CUDA GPUs (`4 GB`–`24+ GB+`, SM 7.5 to SM 8.0+), multi-GPU best-free-VRAM selection, OS-aware VRAM reserve (Windows WDDM vs Linux), preset-specific activation sizing, adaptive OOM queue shrinking, and Apple MPS / CPU fallback.
- **Automated Detections:** Floor/ceiling levels, tight non-rectangular 2D floor & ceiling slab envelopes (`slab_footprint.py`), walls with real measured thickness, watertight corner junctions, and hosted doors (open voids + closed recessed doors).
- **Automated QA & Observability:** Point-to-surface perpendicular deviation check (`±2.0 cm` threshold), real-time `0%–100%` stage/sub-step progress tracking, and thread-scoped `process.log` streaming.
- **Outputs:**
  1. Native **IFC4** (`IfcSlab`, `IfcWall`, `IfcOpeningElement`, `IfcDoor`) validated via `IfcOpenShell`.
  2. Clean **2D CAD floor plan (`.dxf`)** with wall thickness layers and door swing arcs via `ezdxf`.
  3. Structured **Revit API JSON payload (`revit_bim_payload.json`)**.
  4. **Classified `.laz`**, **QA Deviation Report (`qa_report.json`)**, **WebGL2 Preview (`viewer_preview.json`)**, and **`process.log`**.

---

## 2. Reference Architecture & Knowledge Base

| Reference | Link / Citation | Adopted Technical Concepts |
| :--- | :--- | :--- |
| **Complete Scan-to-BIM to IFC4 Workflow** | Dr. Florent Poux (`youtube.com/watch?v=AQHyML8-h0s`) | Semantic classes -> Z-peak storey detection -> wall axis extraction -> multi-height face voting -> measured wall thickness -> `NetworkX` corner graph -> hosted openings -> IFC4 + fit QA + 2D DXF. |
| **Geometric & Superpoint 3D Data Science** | `florentpoux.com` / `@FlorentPoux` | PCA covariance eigenvalues (planarity, verticality, linearity), multi-plane RANSAC, region-growing coplanar superpoints, and hybrid neural probability pooling (`geometric_florent.py`). |
| **PTv3 / Sonata / Concerto / Utonia** | Wu et al. CVPR'24/'25; Zhang et al. NeurIPS'25 / ICML'26 | Pre-trained 3D point-transformer foundation backbones (`point-transformer-v3`) mapped from ScanNet-20 to 13 canonical BIM classes with normal-guided ceiling recovery. |

---

## 3. End-to-End System Architecture

```text
[.E57 Scan] --> [Stage 1a: Ingest & Float64 Global Shift]
                       |
                       v
                [Stage 1b: SOR Denoising + Dual-Branch Split]
                     /                           \
                    v                             v
    [Branch A: 2.5 cm XYZ+RGB]         [Branch B: 5 mm + Oriented Normals]
       |                                          |
       v                                          |
    [Stage 2a: Semantics Router + hardware.py]    |
    - Detects GPU/VRAM/SM -> resolves pass cap    |
    - Runs PTv3 / Sonata / Concerto / Utonia /    |
      S3DIS / Florent Poux Geometric / Hybrid     |
       |                                          |
       +---------> [Stage 2b: cKDTree Projection] +--> classified.laz
                                                  |
                                                  v
                                     [Stage 3a-4a: Storeys, Walls & Corner Graph]
                                     - Z-peaks + slab trimming
                                     - Multi-height RANSAC + opposing face thickness
                                     - NetworkX L/T/X corner graph + mitered wall polygons
                                                  |
                                                  v
                                     [Stage 4b: (u,z) 3-Signal Door Detector]
                                                  |
                                                  v
                                     [Stage 5a-5d: QA & Multi-Format Export]
                                     - float64 restoration
                                     - slab_footprint.py tight FLOOR/CEILING IfcSlab
                                     - output.ifc, output.dxf, revit_bim_payload.json,
                                       qa_report.json, viewer_preview.json, process.log
```

---

## 4. Module Specifications

### Module 1 & 2: Ingestion & Dual-Resolution Branching (`ingest/`, `preprocess/`)
- Reads `.e57` via `pye57` in `float64`, preserves existing normals when present, verifies Z-up/metric scale, and subtracts `min(XYZ)` global shift (`shift_metadata.json`).
- Applies Statistical Outlier Removal (`nb_neighbors=20`, `std_ratio=2.0`) and splits into **Branch A** (`0.025 m` semantic inference) and **Branch B** (`0.005 m` precision geometry with pose-oriented or tangent-plane normals).

### Module 3: Universal GPU Adaptation & Multi-Model Semantics (`hardware.py`, `semantics/`)
- **Hardware Discovery (`hardware.py`):**
  - `detect_compute_profile(device)` probes all CUDA devices (`mem_get_info`, `get_device_properties`), picks the highest free-VRAM device for `"auto"`, checks `sm_70+` FP16 / `sm_80+` `bf16` & `varlen`/`triton_d16` availability, and computes OS-safe `recommended_vram_cap_gb` (reserving Windows WDDM desktop headroom or Linux driver overhead).
  - `resolve_adaptive_semantics_plan(cfg, profile, preset)` scales spatial tiles (`8 m`–`24 m` for PTv3, `3.5 m`–`8.0 m` for S3DIS) and per-pass point budgets cleanly across `4 GB` (`low_4gb`), `6 GB` (`mid_6gb`), `8 GB` (`perf_8gb`), `12–16 GB` (`high_12gb`), `24+ GB` (`ultra_24gb+`), and CPU/MPS tiers.
- **PTv3 Execution & OOM Protection (`ptv3_infer.py`):**
  - Enforces CUDA `set_per_process_memory_fraction` on explicit `cuda:<idx>`, uses deterministic spatial XY bisection + multi-tile batch packing, and shrinks remaining queued batches automatically on `torch.cuda.OutOfMemoryError` via `_run_ptv3_work_queue`.
- **Taxonomy Normalization (`taxonomy.py`):** Maps ScanNet-20, Geometric-6, and S3DIS-13 predictions into 13 canonical BIM classes (`ceiling`, `floor`, `wall`, `beam`, `column`, `window`, `door`, `table`, `chair`, `sofa`, `bookcase`, `board`, `clutter`), applying geometry-verified horizontal normal ceiling recovery.

### Module 4 & 5: Storey, Wall, Corner Graph & Door Reconstruction (`geometry/`, `openings/`)
- Z-histogram floor/ceiling detection (`storey_detector.py`), multi-height face-voted wall extraction (`wall_extractor.py`), and `NetworkX` mitered L/T/X corner snapping (`corner_graph.py`).
- Per-wall `(u, z)` `1 cm/px` 3-channel elevation unrolling (`wall_unroller.py`) fusing open floor-continuity/door-leaf voids and closed recessed-slab signals (`door_detector.py`).

### Module 6 & 7: QA, Tight IFC4 Slabs, Live Progress & Web Studio (`qa/`, `export/`, `progress.py`, `api/`, `web/`)
- **Tight IFC4 Floor & Ceiling Slabs (`slab_footprint.py` & `ifc_exporter.py`):**
  - Instead of an oversized axis-aligned wall bounding box, `build_storey_slab_polygons(...)` derives separate tight 2D footprints for each storey's `FLOOR` and `CEILING` `IfcSlab` by morphologically closing (`0.60 m`) and hole-filling observed semantic/normal plane points anchored to wall footprints (`wall_polygons`), unioned cleanly with zero-overhang walls.
  - Translates slab polygon vertices relative to local `(min_x, min_y)` and restores `float64` placement via `edit_object_placement`, passing `ifcopenshell.validate(..., express_rules=True)`.
- **Progress & Logging (`progress.py`):** Monotonic `0%–100%` subrange `ProgressReporter` and thread-scoped `JobLogCollector` persisted to `process.log`.
- **FastAPI & WebGL2 Studio (`api/main.py`, `web/`):** Serves the single-page WebGL2 3D/2D comparison app, `/api/system` hardware telemetry, `/api/models`, `/api/samples`, `/projects/{id}/benchmark`, `/projects/{id}/status?since=`, `/projects/{id}/logs`, and artifact downloads.

---

## 5. Tech Stack
- **Core 3D & Point Cloud:** `pye57`, `open3d`, `laspy[lazrs]`, `numpy`, `scipy`
- **Deep Learning & Segmentation:** `torch` (CUDA / CPU / MPS), `point-transformer-v3`, `huggingface_hub`, `safetensors`
- **Geometry & Graphs:** `networkx`, `shapely`, `opencv-python-headless`, `scikit-learn`
- **BIM & CAD Export:** `ifcopenshell`, `ezdxf`
- **API, Config & Validation:** `fastapi`, `uvicorn`, `pydantic>=2.0`, `pyyaml`, `pytest`, `ruff`

---

## 6. Verification Suite (`scripts/run_tests.bat`)
- **Static Analysis:** `ruff check src tests scripts`
- **Synthetic E2E Generators (`tests/e2e/`):** Multi-room layouts (`two_room`, `t_junction`, `x_junction`, `l_shaped`), multi-storey, door occlusions, `float64` E57 round-trips, and artifact schema validators.
- **Unit & Integration Tests (`tests/`):**
  - `test_ingest_shift.py`, `test_walls_corners.py`, `test_door_detection.py`
  - `test_ifc_dxf_export.py` (includes L-shaped tight `IfcSlab` & `world_restored` validation)
  - `test_semantics.py` & `test_multi_model_semantics.py` (includes multi-tier GPU profile adaptation, preset VRAM caps, batch packing, and OOM queue shrink)
  - `test_api_and_e2e.py` (includes `/api/system`, incremental `/status?since=`, `/logs`, and Web UI assets)
