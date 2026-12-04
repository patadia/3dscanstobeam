# Scan-to-BIM Pipeline (`scan2bim-walls-doors`)

Automated **Scan-to-BIM** library that converts raw indoor `.e57` laser scans into watertight architectural BIM models—**storeys**, **walls with real measured thickness**, and **hosted open/closed doors**—exported to **IFC4** (`.ifc`), **2D CAD** (`.dxf`), **Revit API JSON** (`revit_bim_payload.json`), **classified LAS 1.4** (`.laz`), and an automated **point-to-surface QA report** (`qa_report.json`).

---

## Architecture

```text
[.E57 Scan]
   │
   ▼  Stage 1a  Ingest & Float64 Shift Protection (ingest/e57_loader.py)
   │            - Preserves survey coordinates in float64 -> shift_metadata.json
   │            - Subtracts global min(XYZ) shift to avoid float32 truncation
   ▼  Stage 1b  SOR Denoising & Dual-Branch Split (preprocess/dual_branch.py)
   ├───▶ Branch A (2.5 cm voxel, XYZ+RGB) ──▶ Stage 2a: Pure-PyTorch S3DIS CUDA Inference (s3dis_infer.py)
   │                                                    (4m x 4m overlapping tiles, PointTransformer / RandLA-Net)
   └───▶ Branch B (5 mm voxel + normals)  ◀── Stage 2b: cKDTree Label Transfer + classified.laz (label_transfer.py)
                                               │
                                               ▼  Stage 3a: Z-Histogram Storey Detection (storey_detector.py)
                                               ▼  Stage 3b: Multi-Height RANSAC Wall Extraction (wall_extractor.py)
                                               ▼  Stage 4a: NetworkX L/T/X Corner Snapping (corner_graph.py)
                                               ▼  Stage 4b: (u, z) Wall Unrolling & Open/Closed Doors (door_detector.py)
                                               ▼  Stage 5a: Point-to-Surface Fit QA (fit_checker.py)
                                               ├──▶ output.ifc   (IFC4 via IfcOpenShell)
                                               ├──▶ output.dxf   (Layered 2D CAD via ezdxf)
                                               ├──▶ revit_bim_payload.json (Revit API v1.0 JSON)
                                               └──▶ qa_report.json
```

---

## Prerequisites

- **OS:** Windows 10 / 11 (x64) or Linux
- **Python:** `3.10` or `3.11` (`>=3.10,<3.12`)
- **GPU (recommended):** NVIDIA CUDA GPU (tested on **RTX 2060 6 GB VRAM** with `torch 2.13.0+cu126`, `tile_size_m: 4.0`, `batch_size: 1`)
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

   # Install scan2bim-walls-doors + dev/test tools
   uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
   ```

3. Verify the installation:

   ```powershell
   .\scripts\run_tests.bat
   ```

> **Note on Pretrained S3DIS Weights:** On first semantic inference run, `s3dis_infer.py` downloads `torch-pointcloud/point-transformer.s3dis-area5.open3d` (with `randlanet.s3dis-area3.open3d` fallback) from HuggingFace into `%USERPROFILE%\.cache\scan2bim\models` (overridable via `SCAN2BIM_CACHE_DIR`).

---

## Windows Helper Scripts (`scripts/`)

All `.bat` wrappers invoke their matching `.ps1` script with `-ExecutionPolicy Bypass`, so they work even when Windows PowerShell `Restricted` policy is active.

| Script | Purpose | Example |
|---|---|---|
| [install_windows.bat](scripts/install_windows.bat) / [install_windows.ps1](scripts/install_windows.ps1) | Full Windows environment + CUDA PyTorch + editable install | `.\scripts\install_windows.bat` |
| [run_pipeline.bat](scripts/run_pipeline.bat) / [run_pipeline.ps1](scripts/run_pipeline.ps1) | Run CLI pipeline on an `.e57` scan | `.\scripts\run_pipeline.bat -InputE57 sample\sample_es.e57 -OutDir outputs\sample_run -ProjectId SAMPLE-001` |
| [run_api.bat](scripts/run_api.bat) / [run_api.ps1](scripts/run_api.ps1) | Launch FastAPI + `uvicorn` HTTP server | `.\scripts\run_api.bat -Port 8000` |
| [run_tests.bat](scripts/run_tests.bat) / [run_tests.ps1](scripts/run_tests.ps1) | Run `ruff check` and `pytest` | `.\scripts\run_tests.bat` |
| [run_pipeline.py](scripts/run_pipeline.py) | Cross-platform Python CLI entrypoint | `.venv\Scripts\python.exe scripts\run_pipeline.py sample\sample_es.e57` |
| [convert_pts_to_e57.sh](scripts/convert_pts_to_e57.sh) | CloudCompare CLI helper to convert `.pts` -> `.e57` (Linux/macOS/WSL) | `./scripts/convert_pts_to_e57.sh scan.pts` |

---

## Configuration (`configs/default.yaml`)

Key parameters in [default.yaml](configs/default.yaml):

| Section | Key | Default | Description |
|---|---|---|---|
| `preprocess` | `branch_a_voxel_m` | `0.025` | Coarse semantic inference voxel size (m) |
| `preprocess` | `branch_b_voxel_m` | `0.005` | High-precision geometric voxel size (m) |
| `semantics` | `primary_checkpoint` | `point-transformer.s3dis-area5.open3d` | Primary S3DIS HuggingFace / local checkpoint |
| `semantics` | `fallback_checkpoint` | `randlanet.s3dis-area3.open3d` | Fallback S3DIS checkpoint |
| `semantics` | `tile_size_m` | `4.0` | Spatial tile width (`4.0` safe for 6 GB VRAM; `6.0` for >= 8 GB) |
| `geometry` | `wall_normal_nz_max` | `0.25` | Verticality filter for wall candidate points |
| `geometry` | `thickness_range_m` | `[0.08, 0.45]` | Valid opposing-face wall thickness bounds (m) |
| `geometry` | `corner_snap_radius_m` | `0.35` | Maximum L/T/X corner graph snap distance (m) |
| `openings` | `door_width_range_m` | `[0.70, 2.20]` | Valid single/double door width range (m) |
| `qa` | `pass_within_2cm_pct` | `90.0` | Element-level `<= 2.0 cm` residual pass threshold (%) |

---

## Running the CLI Pipeline

Using the Windows runner script:

```powershell
.\scripts\run_pipeline.bat `
    -InputE57 path\to\scan.e57 `
    -OutDir outputs\project_001 `
    -ProjectId PRJ-001 `
    -CoordinateMode local_shifted
```

Or directly via `.venv\Scripts\python.exe`:

```powershell
.venv\Scripts\python.exe scripts\run_pipeline.py path\to\scan.e57 `
    --out-dir outputs\project_001 `
    --project-id PRJ-001 `
    --coordinate-mode local_shifted
```

### CLI Options

- `E57_FILE`: Path to input `.e57` scan (meters).
- `--out-dir DIR`: Output directory (default: `outputs/<project_id>`).
- `--project-id ID`: Project identifier embedded in exports (default: `SCAN2BIM-001`).
- `--config YAML`: Custom YAML config overriding `configs/default.yaml`.
- `--coordinate-mode {local_shifted,world_restored}`:
  - `local_shifted` (default): Exports shifted local meter coordinates (origin near `0, 0, 0`) alongside `global_shift_float64`.
  - `world_restored`: Restores original survey coordinates in `float64` prior to export.

---

## Running the FastAPI Service

Start the async HTTP server on Windows:

```powershell
.\scripts\run_api.bat -BindHost 127.0.0.1 -Port 8000
```

Interactive Swagger docs are automatically available at `http://127.0.0.1:8000/docs`.

### Endpoints

| Method | Path | Response Codes | Description |
|---|---|---|---|
| `POST` | `/projects/{project_id}/upload` | `202`, `400` | Multipart upload of an `.e57` file (`file=@scan.e57`); optional `?coordinate_mode=local_shifted\|world_restored`. Starts background pipeline execution. |
| `GET` | `/projects/{project_id}/status` | `200`, `404` | Returns `{"project_id", "status": "pending\|running\|done\|failed", "message"}`. |
| `GET` | `/projects/{project_id}/bim-payload` | `200`, `202`, `404`, `422` | Returns `RevitBIMPayload` JSON when `done` (`202` while running, `422` on failure). |

### Example HTTP Workflow (PowerShell)

```powershell
# 1. Upload E57 scan
curl.exe -X POST "http://127.0.0.1:8000/projects/DEMO-001/upload" `
     -F "file=@path\to\scan.e57"

# 2. Poll job status
Invoke-RestMethod "http://127.0.0.1:8000/projects/DEMO-001/status"

# 3. Fetch final Revit BIM JSON payload
Invoke-RestMethod "http://127.0.0.1:8000/projects/DEMO-001/bim-payload" |
    ConvertTo-Json -Depth 10 | Out-File revit_bim_payload.json -Encoding utf8
```

---

## Output Artifacts

Each run writes the following validated artifacts into `--out-dir`:

| File | Description |
|---|---|
| `shift_metadata.json` | Exact `float64` `global_shift_float64` offset, scanner pose count, and ingest warnings. |
| `classified.laz` | Compressed LAS 1.4 point cloud (Branch B, 5 mm resolution) with RGB, normals, and S3DIS class IDs (`0–12`). |
| `output.ifc` | Validated **IFC4** building model (`IfcProject` -> `IfcSite` -> `IfcBuilding` -> `IfcBuildingStorey`, `IfcSlab`, `IfcWall`, `IfcOpeningElement`, `IfcDoor`) with `Pset_Scan2BIM_QA`. |
| `output.dxf` | Layered 2D CAD floor plan (`A-WALL-CORE`, `A-WALL-CENTER`, `A-DOOR`, `A-DOOR-SWING`, `A-QA-FLAG`). |
| `revit_bim_payload.json` | Typed `RevitBIMPayload` (`storeys`, `walls`, `doors`, `global_shift_float64`) for downstream Revit C# `.NET` family placement. |
| `qa_report.json` | Overall and per-element `rmse_m`, `p90_error_m`, `pct_within_2cm`, `pct_within_5cm`, and `PASS` / `REVIEW_REQUIRED` flags. |
| `pipeline_summary.json` | Execution summary written by `scripts/run_pipeline.py`. |

---

## Repository Structure

```text
configs/default.yaml              # Pipeline defaults (RTX 2060 6 GB safe)
docs/SPEC.md                      # Detailed technical specification
scripts/
  ├── install_windows.ps1         # Automated Windows uv + PyTorch CUDA installer
  ├── install_windows.bat         # Windows Batch wrapper for install_windows.ps1
  ├── run_pipeline.ps1            # Windows PowerShell CLI pipeline runner
  ├── run_api.ps1                 # Windows PowerShell FastAPI/uvicorn launcher
  ├── run_tests.ps1               # Windows PowerShell ruff + pytest runner
  ├── run_pipeline.py             # CLI entrypoint
  └── convert_pts_to_e57.sh       # CloudCompare .pts -> .e57 helper
src/scan2bim/
  ├── config.py                   # Pydantic config loader
  ├── schemas.py                  # Shared Pydantic v2 data contracts
  ├── pipeline.py                 # Unified Stages 1a-5d orchestrator
  ├── ingest/e57_loader.py        # E57 loading & float64 global shift
  ├── preprocess/dual_branch.py   # SOR + Branch A / Branch B + normals
  ├── semantics/                  # Pure-PyTorch S3DIS inference & LAZ export
  ├── geometry/                   # Storey detection, wall RANSAC, corner graph
  ├── openings/                   # Wall unroller & open/closed door detector
  ├── qa/fit_checker.py           # Point-to-surface residual QA engine
  ├── export/                     # IFC4, DXF, Revit JSON exporters
  └── api/main.py                 # FastAPI async HTTP service
tests/                            # Unit, integration, and E2E validator suite
```
