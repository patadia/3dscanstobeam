# Project Rules: Scan-to-BIM High-Precision Walls & Doors Pipeline

## Core Engineering Invariants
1. **Float64 Coordinate Protection:** Never cast raw georeferenced `.e57` XYZ coordinates directly to `float32`. Always compute and subtract a `float64` global shift (`xyz.min(axis=0)`) during ingestion, persist it to `shift_metadata.json`, and restore it right before IFC4, DXF, and Revit JSON export.
2. **Dual-Resolution Architecture:** Never compute final wall planes, thicknesses, or door jamb coordinates on heavily downsampled clouds. Run AI semantic inference on a 2–3 cm voxel grid (Branch A), transfer labels via `scipy.spatial.cKDTree` onto a 5 mm precision cloud with oriented normals (Branch B), and execute all geometric measurements on Branch B.
3. **Deterministic Geometry First:** AI predicts semantic labels (`wall`, `door`, `floor`, `ceiling`, etc.). All final wall axes, thicknesses, corner junctions, and door openings must be derived deterministically from point-cloud geometry and validated by a point-to-model deviation check (±2.0 cm tolerance). Never allow an LLM to hallucinate coordinates.
4. **VRAM Budget (6–8 GB GPU):** Design all 3D inference loaders with spatial chunking/tiling and configurable batch sizes so zero-shot inference runs reliably on a single 6–8 GB GPU (local target: RTX 2060 6 GB) without OOM errors.
5. **Modular Contracts:** Every pipeline stage must read/write typed Pydantic schemas or standard point-cloud formats (`.laz`/`.ply`/`.json`) so any stage can be tested or re-run independently.

## Coding & Verification Standards
- Language: Python 3.10+ with strict type hints, `pydantic` v2 schemas, `pytest` unit tests, and `ruff` linting.
- Always generate synthetic point-cloud unit tests (e.g., synthetic room box with known wall thickness and open/closed door cutouts) to prove geometric accuracy within ±1.0 cm before running on real `.e57` scans.
- Implement one milestone at a time. After completing each milestone, run automated verification tests and report measured tolerances before proceeding.
