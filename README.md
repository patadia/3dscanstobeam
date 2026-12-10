# Scan-to-BIM Pipeline (`scan2bim-walls-doors`)

Automated **Scan-to-BIM** library and interactive **Web Studio** that converts raw indoor `.e57` laser scans into watertight architectural BIM models—**storeys**, **tight floor/ceiling slabs**, **walls with real measured thickness**, and **hosted open/closed doors**—exported to **IFC4** (`.ifc`), **2D CAD** (`.dxf`), **Revit API JSON** (`revit_bim_payload.json`), **classified LAS 1.4** (`.laz`), and an automated **point-to-surface QA report** (`qa_report.json`).

---

## Architecture

```text
[.E57 Scan]
   │
   ▼  Stage 1a  Ingest & Float64 Shift Protection (ingest/e57_loader.py)
   │            - Preserves survey coordinates in float64 -> shift_metadata.json
   │            - Subtracts global min(XYZ) shift to avoid float32 truncation
   ▼  Stage 1b  SOR Denoising & Dual-Branch Split (preprocess/dual_branch.py)
   ├───▶ Branch A (2.5 cm voxel, XYZ+RGB) ──▶ Stage 2a: Multi-Model Segmentation Router (semantics/)
   │                                                    + Auto GPU Hardware Adaptation (hardware.py)
   │                                                    - PTv3 / Sonata / Concerto Large / Utonia (ScanNet-20)
   │                                                    - Classic S3DIS (Point Transformer v1 / RandLA-Net)
   │                                                    - Florent Poux Geometric (PCA Eigenvalues + RANSAC / Superpoints)
   │                                                    - Hybrid PTv3-Sonata + Superpoint Regularization
   └───▶ Branch B (5 mm voxel + normals)  ◀── Stage 2b: cKDTree Label Transfer + classified.laz (label_transfer.py)
                                               │
                                               ▼  Stage 3a: Z-Histogram Storey Detection (storey_detector.py)
                                               ▼  Stage 3b: Multi-Height RANSAC Wall Extraction (wall_extractor.py)
                                               ▼  Stage 4a: NetworkX L/T/X Corner Snapping (corner_graph.py)
                                               ▼  Stage 4b: (u, z) Wall Unrolling & Open/Closed Doors (door_detector.py)
                                               ▼  Stage 5a: Point-to-Surface Fit QA (fit_checker.py)
                                               ├──▶ output.ifc   (IFC4 + tight non-rectangular IfcSlab footprints)
                                               ├──▶ output.dxf   (Layered 2D CAD via ezdxf)
                                               ├──▶ revit_bim_payload.json (Revit API v1.0 JSON)
                                               ├──▶ viewer_preview.json    (WebGL2 preview)
                                               └──▶ qa_report.json + process.log
```

---

## Prerequisites & GPU Support

- **OS:** Windows 10 / 11 (x64) or Linux
- **Python:** `3.10` or `3.11` (`>=3.10,<3.12`)
- **Compute / GPU Adaptation (`hardware.py`):**
  - Automatically detects **any** NVIDIA CUDA GPU (`4 GB` to `24+ GB+` VRAM, SM 7.5 Turing through SM 8.0+ Ampere/Ada/Hopper), selects the GPU with the highest live free VRAM on multi-GPU systems, and falls back cleanly to Apple MPS or CPU.
  - Dynamically reserves OS/display VRAM headroom (~20% / >=`1.25 GB` on Windows WDDM so PyTorch never spills into slow system RAM; ~10% / >=`0.60 GB` on Linux), scales per-model pass point budgets and spatial tiles, boosts Utonia budgets automatically on SM 8.0+ GPUs (`varlen`/`triton_d16`), and shrinks queued batches adaptively if a CUDA OOM occurs.
  - Tested on **RTX 2060 6 GB** (`4.50 GB` cap) with `torch 2.13.0+cu126`.
- **Package manager:** [`uv`](https://docs.astral.sh/uv/) (auto-installed by the Windows setup script if absent)
- **Git & Git LFS:** Git for Windows with [Git LFS](https://git-lfs.com/) (`sample/` scan assets are tracked via LFS)

---

## Installation (Windows)

### Clone the Repository

```powershell
git lfs install
git clone https://github.com/patadia/3dscanstobeam.git
cd 3dscanstobeam
```

### Option A: Automated Windows Installer (Recommended)

Run the PowerShell installer (or double-click `scripts\install_windows.bat`):

```powershell
# Auto-detects NVIDIA GPU (installs PyTorch CUDA cu126; falls back to CPU if no GPU)
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
```

Optional installer flags:

```powershell
# Force CPU-only PyTorch wheel
.\scripts\install_windows.ps1 -CpuOnly

# Specify a different CUDA wheel index (e.g. cu124) and run the full test suite
.\scripts\install_windows.ps1 -CudaIndex cu124 -VerifyTests
```

Or from Command Prompt (`cmd.exe`):

```cmd
scripts\install_windows.bat
```

### Option B: Manual Setup with `uv`

1. Install [`uv`](https://docs.astral.sh/uv/) (if not already installed):

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   > **Note:** On Windows, `uv.exe` installs to `%USERPROFILE%\.local\bin`. Restart your terminal or add `$env:USERPROFILE\.local\bin` to `PATH`.

2. Create a Python 3.10 virtual environment and install PyTorch (CUDA 12.6 or CPU) + project dependencies:

   ```powershell
   uv venv --python 3.10 .venv

   # For NVIDIA CUDA 12.6 GPUs:
   uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126
   # Or for CPU-only machines:
   # uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu

   # Install scan2bim-walls-doors + dev/test + PTv3 foundation models
   uv pip install --python .venv\Scripts\python.exe -e ".[dev,ptv3]"
   ```

3. Verify the installation:

   ```powershell
   .\scripts\run_tests.bat
   ```

---

## Configuration (`configs/default.yaml`)

Key parameters in [default.yaml](configs/default.yaml):

| Section | Key | Default | Description |
|---|---|---|---|
| `preprocess` | `branch_a_voxel_m` | `0.025` | Coarse semantic inference voxel size (m) |
| `preprocess` | `branch_b_voxel_m` | `0.005` | High-precision geometric voxel size (m) |
| `semantics` | `auto_tune_gpu` | `true` | Auto-scale tiles, point caps, & batch sizes to detected GPU |
| `semantics` | `max_vram_gb` | `"auto"` | `"auto"` (OS-safe reserve from free/total VRAM) or explicit GB float |
| `semantics` | `tile_size_m` | `4.0` | Baseline S3DIS tile width (auto-scaled `3.5 m`–`8.0 m` by GPU tier) |
| `semantics` | `ptv3_tile_size_m` | `12.0` | Baseline PTv3 tile width (auto-scaled `8 m`–`24 m` by GPU tier) |
| `semantics` | `ptv3_tile_overlap_m` | `1.5` | Spatial XY overlap between neighboring PTv3 tiles (m) |
| `semantics` | `ptv3_max_points_per_pass` | `380000` | Baseline pass cap (auto-scaled by preset weights & SM arch) |
| `semantics` | `ptv3_batch_max_tiles` | `6` | Maximum packed tiles per multi-cloud PTv3 forward pass |
| `geometry` | `wall_normal_nz_max` | `0.25` | Verticality filter for wall candidate points |
| `geometry` | `thickness_range_m` | `[0.08, 0.45]` | Valid opposing-face wall thickness bounds (m) |
| `geometry` | `corner_snap_radius_m` | `0.35` | Maximum L/T/X corner graph snap distance (m) |
| `openings` | `door_width_range_m` | `[0.70, 2.20]` | Valid single/double door width range (m) |
| `qa` | `pass_within_2cm_pct` | `90.0` | Element-level `<= 2.0 cm` residual pass threshold (%) |

---

## Supported Segmentation Models (`semantics/registry.py`)

Inspect detected hardware and per-model adaptive budgets locally via `--list-models`, or run via CLI / Web Studio:

| Model ID | Family | Taxonomy | Weights / Requirements | Notes |
|---|---|---|---|---|
| `sonata_scannet20` | PTv3 Foundation | ScanNet-20 (+ Ceiling Recovery) | `point-transformer-v3` | Sonata SSL backbone + ScanNet-20 probe (`~3.7 GB` @ 6 GB RTX 2060) |
| `ptv3_scannet` | PTv3 Foundation | ScanNet-20 (+ Ceiling Recovery) | `point-transformer-v3` | Supervised PTv3 U-Net (`~1.2 GB` @ 6 GB RTX 2060) |
| `concerto_scannet20` | PTv3 Foundation | ScanNet-20 (+ Ceiling Recovery) | `point-transformer-v3` | Concerto Large 208M 2D-3D SSL backbone (`~3.1 GB` @ 6 GB) |
| `utonia_scannet20` | PTv3 Foundation | ScanNet-20 (+ Ceiling Recovery) | `point-transformer-v3` | Utonia 3D RoPE encoder (caps pass size on SM 7.5, boosted on SM 8.0+) |
| `hybrid_ptv3_superpoint` | Hybrid | ScanNet-20 + Superpoints | `point-transformer-v3` + Open3D | Pools PTv3 Sonata probs inside Florent Poux planar superpoints |
| `ransac_eigen_geom` | Florent Poux Geometric | Geometric-6 | Zero weights (CPU) | PCA eigenvalues (`planarity`/`verticality`) + RANSAC + DBSCAN |
| `superpoint_region_growing` | Florent Poux Superpoint | Geometric-6 | Zero weights (CPU) | Normal/coplanarity region-growing superpoint segmentation |
| `ptv1_s3dis` | Classic DL | S3DIS-13 | `torch-pointcloud` HF | Pure-PyTorch Point Transformer v1 (`default`) |
| `randlanet_s3dis` | Classic DL | S3DIS-13 | `torch-pointcloud` HF | Pure-PyTorch RandLA-Net S3DIS fallback |

---

## Running the CLI Pipeline & Multi-Model Benchmark

Inspect detected GPU hardware + adaptive model caps:

```powershell
.venv\Scripts\python.exe scripts\run_pipeline.py --list-models
```

Run a single model or multi-model comparison (with live `%` CLI progress + `process.log`):

```powershell
# Windows wrapper
.\scripts\run_pipeline.bat `
    -InputE57 sample\sample_es.e57 `
    -CompareModels "sonata_scannet20,ptv3_scannet,hybrid_ptv3_superpoint,ransac_eigen_geom" `
    -OutDir outputs\bench_sample `
    -ProjectId BENCH-SAMPLE

# Direct Python CLI
.venv\Scripts\python.exe scripts\run_pipeline.py sample\sample_es.e57 `
    --model sonata_scannet20 `
    --device auto `
    --out-dir outputs\sonata_run `
    --project-id PRJ-001
```

### CLI Options

- `E57_FILE`: Path to input `.e57` scan (meters).
- `--list-models`: Display detected GPU/CPU hardware, adaptive per-model pass caps, and local weight cache status.
- `--model MODEL_ID`: Run a single registered model (`sonata_scannet20`, `ptv3_scannet`, `concerto_scannet20`, `utonia_scannet20`, `hybrid_ptv3_superpoint`, `ransac_eigen_geom`, `superpoint_region_growing`, `ptv1_s3dis`, `randlanet_s3dis`).
- `--compare-models M1,M2,...` / `--all-models`: Benchmark models sharing Stage 1a/1b preprocessing into `outputs/<project_id>/runs/<model_id>/` + `benchmark_comparison.json`.
- `--resume`: Reuse already-completed model runs inside `--out-dir/runs/<model_id>`.
- `--device DEV`: Device override: `auto` (picks GPU with most free VRAM), `cuda`, `cuda:0`, `cuda:1`, `mps`, or `cpu`.
- `--max-vram-gb GB`: Override the automatic CUDA VRAM ceiling in GB (e.g. `4.5`, `8.0`).
- `--no-auto-gpu`: Disable automatic GPU tier scaling and use exact YAML numeric settings.
- `--coordinate-mode {local_shifted,world_restored}`: Export local shifted meters (`default`) or `float64` survey-restored coordinates.

---

## Interactive Web Studio & FastAPI Service

Start the web studio + HTTP server on Windows:

```powershell
.\scripts\run_api.bat -BindHost 127.0.0.1 -Port 8000
```

- **Web Studio (`http://127.0.0.1:8000/`):**
  - **Detected GPU Pill & Device/VRAM Controls:** Live hardware badge (`GPU: <name> · cap/total GB · SM`) plus device selector and optional VRAM override.
  - **Live Progress Banner & Process Logs Tab:** Real-time `0%–100%` stage progress bar, `XMLHttpRequest` `.e57` upload `%`, streaming 3D preview `%`, 8-stage stepper, and filterable live/persisted `process.log` console.
  - **3D WebGL2 + 2D Floor Plan Diff + Benchmark Metrics:** Side-by-side floor plan comparison, canonical/raw/confidence color modes, class filters, and per-model IFC/DXF/LAZ/Revit downloads.
- **Swagger OpenAPI Docs:** `http://127.0.0.1:8000/docs`

### Endpoints

| Method | Path | Response Codes | Description |
|---|---|---|---|
| `GET` | `/` | `200` | Interactive **Scan2BIM Segmentation Lab** web application. |
| `GET` | `/api/system` | `200` | Detected GPU/CPU profile (`hardware.py`) and adaptive per-model plans (`?device=&max_vram_gb=`). |
| `GET` | `/api/models` | `200` | Registered segmentation models with family, taxonomy, and weight cache status. |
| `GET` | `/api/samples` | `200` | Local `.e57` files in `sample/` and saved runs in `outputs/`. |
| `POST` | `/projects/{project_id}/upload` | `202`, `400` | Multipart upload of an `.e57` file; optional `?model_id=&device=&max_vram_gb=`. |
| `POST` | `/projects/{project_id}/benchmark` | `202`, `400`, `404` | Benchmark `model_ids` on an uploaded `.e57` or `sample_path` (optional `device`, `max_vram_gb`). |
| `GET` | `/projects/{project_id}/status` | `200`, `404` | Returns `status`, `stage`, `progress_pct`, `elapsed_s`, and incremental `logs` (`?since=`). |
| `GET` | `/projects/{project_id}/logs` | `200`, `404` | Fetch active job log buffer or persisted `process.log`. |
| `GET` | `/projects/{project_id}/comparison` | `200`, `404` | Returns `benchmark_comparison.json` across models. |
| `GET` | `/projects/{project_id}/runs/{model_id}/preview` | `200`, `404` | Subsampled 3D WebGL point cloud + BIM geometry + QA preview JSON. |
| `GET` | `/projects/{project_id}/runs/{model_id}/download/{artifact}` | `200`, `400`, `404` | Download `output.ifc`, `output.dxf`, `classified.laz`, `revit_bim_payload.json`, or `qa_report.json`. |
| `GET` | `/projects/{project_id}/bim-payload` | `200`, `202`, `404`, `422` | Returns `RevitBIMPayload` JSON (`?model_id=...` optional). |

---

## Output Artifacts

Each run writes the following validated artifacts into `--out-dir`:

| File | Description |
|---|---|
| `shift_metadata.json` | Exact `float64` `global_shift_float64` offset, scanner pose count, and ingest warnings. |
| `classified.laz` | Compressed LAS 1.4 point cloud (Branch B, 5 mm resolution) with RGB, normals, and canonical class IDs (`0–12`). |
| `output.ifc` | Validated **IFC4** building model (`IfcProject` -> `IfcSite` -> `IfcBuilding` -> `IfcBuildingStorey`, tight non-rectangular `FLOOR`/`CEILING` `IfcSlab` polygons via `slab_footprint.py`, `IfcWall`, `IfcOpeningElement`, `IfcDoor`) with `Pset_Scan2BIM_QA`. |
| `output.dxf` | Layered 2D CAD floor plan (`A-WALL-CORE`, `A-WALL-CENTER`, `A-DOOR`, `A-DOOR-SWING`, `A-QA-FLAG`). |
| `revit_bim_payload.json` | Typed `RevitBIMPayload` (`storeys`, `walls`, `doors`, `global_shift_float64`) for downstream Revit C# `.NET` family placement. |
| `viewer_preview.json` | WebGL2 point cloud & BIM geometry payload consumed by the Segmentation Lab UI. |
| `qa_report.json` | Overall and per-element `rmse_m`, `p90_error_m`, `pct_within_2cm`, `pct_within_5cm`, and `PASS` / `REVIEW_REQUIRED` flags. |
| `pipeline_summary.json` | Execution summary written by the pipeline runner. |
| `process.log` | Persisted execution & percentage progress log captured during the run. |

---

## Repository Structure

```text
configs/default.yaml              # Pipeline defaults (auto GPU tier scaling enabled)
docs/SPEC.md                      # Detailed technical specification (v2.0)
scripts/
  ├── install_windows.ps1 / .bat  # Automated Windows uv + PyTorch CUDA/CPU installer
  ├── run_pipeline.ps1 / .bat     # Windows CLI pipeline runner
  ├── run_api.ps1 / .bat          # Windows FastAPI/uvicorn launcher
  ├── run_tests.ps1 / .bat        # Windows ruff + pytest runner
  ├── run_pipeline.py             # Cross-platform CLI entrypoint
  └── convert_pts_to_e57.sh       # CloudCompare .pts -> .e57 helper
src/scan2bim/
  ├── config.py                   # Pydantic config loader (auto/manual GPU validation)
  ├── hardware.py                 # Any-GPU discovery, OS VRAM reserve, & adaptive planning
  ├── progress.py                 # Composable 0-100% reporter & thread-scoped log collector
  ├── schemas.py                  # Shared Pydantic v2 data contracts
  ├── pipeline.py                 # Unified Stages 1a-5d orchestrator & multi-model benchmark
  ├── ingest/e57_loader.py        # E57 loading & float64 global shift
  ├── preprocess/dual_branch.py   # SOR + Branch A / Branch B + pose/tangent normals
  ├── semantics/
  │   ├── ptv3_infer.py           # PTv3 / Sonata / Concerto / Utonia + adaptive OOM queue
  │   ├── s3dis_infer.py          # Pure-PyTorch Point Transformer v1 / RandLA-Net
  │   ├── geometric_florent.py    # PCA Eigen+RANSAC, Superpoint RG, & Hybrid PTv3+Superpoint
  │   ├── router.py               # Unified Stage 2a model router
  │   ├── registry.py             # Model catalog & weight cache checker
  │   ├── taxonomy.py             # ScanNet-20 -> 13 BIM canonical mapping + ceiling recovery
  │   ├── common.py               # Shared XY tiling & Branch A normal helpers
  │   └── label_transfer.py       # cKDTree label transfer & classified.laz export
  ├── geometry/                   # Storey detection, wall RANSAC, NetworkX corner graph
  ├── openings/                   # Wall unroller & open/closed door detector
  ├── qa/fit_checker.py           # Point-to-surface residual QA engine
  ├── export/
  │   ├── slab_footprint.py       # Tight 2D morphological Floor/Ceiling slab envelopes
  │   ├── ifc_exporter.py         # Validated IFC4 generator (world_restored / local_shifted)
  │   ├── dxf_exporter.py         # Layered 2D CAD DXF exporter
  │   ├── revit_json.py           # Revit API JSON exporter
  │   └── viewer_exporter.py      # Subsampled 3D preview & telemetry exporter
  ├── web/                        # Scan2BIM Segmentation Lab (HTML/CSS/WebGL2 SPA)
  └── api/main.py                 # FastAPI async service, live status/logs & Web Studio host
tests/                            # Unit, integration, & synthetic E2E validator suite
```
