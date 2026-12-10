"""Automatic GPU / compute hardware detection and adaptive VRAM inference planning."""

from __future__ import annotations

import logging
import platform
from typing import TYPE_CHECKING, Any, Literal

import torch
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from scan2bim.config import SemanticsConfig

logger = logging.getLogger(__name__)

VramTier = Literal[
    "cpu",
    "mps",
    "low_4gb",
    "mid_6gb",
    "perf_8gb",
    "high_12gb",
    "ultra_24gb+",
]

# Empirically calibrated baseline point capacities per forward pass at 4.50 GB cap (SM 7.5).
_PTV3_BASELINE_45GB: dict[str, dict[str, Any]] = {
    "ptv3_scannet": {"pts": 380_000, "weights_gb": 0.35, "max_pts": 1_200_000},
    "ptv3": {"pts": 380_000, "weights_gb": 0.35, "max_pts": 1_200_000},
    "sonata": {"pts": 340_000, "weights_gb": 0.55, "max_pts": 900_000},
    "sonata_small": {"pts": 380_000, "weights_gb": 0.30, "max_pts": 1_000_000},
    "concerto": {"pts": 340_000, "weights_gb": 0.55, "max_pts": 900_000},
    "concerto_large": {"pts": 200_000, "weights_gb": 1.05, "max_pts": 650_000},
    "concerto_siglip": {"pts": 340_000, "weights_gb": 0.55, "max_pts": 900_000},
    "concerto_origin": {"pts": 340_000, "weights_gb": 0.55, "max_pts": 900_000},
    "utonia": {"pts": 36_000, "weights_gb": 0.65, "max_pts": 480_000, "sm80_boost": 3.5},
    "utonia_small": {"pts": 80_000, "weights_gb": 0.35, "max_pts": 600_000, "sm80_boost": 3.0},
    "utonia_tiny": {"pts": 160_000, "weights_gb": 0.25, "max_pts": 800_000, "sm80_boost": 2.5},
}


class GPUProfile(BaseModel):
    """Detected runtime compute device profile."""

    device_type: Literal["cuda", "mps", "cpu"]
    device_str: str
    device_index: int | None = None
    gpu_name: str
    gpu_count: int = 0
    available_devices: list[dict[str, Any]] = Field(default_factory=list)
    compute_capability: tuple[int, int] | None = None
    supports_fp16: bool = False
    supports_bf16: bool = False
    has_flash_or_triton_attn: bool = False
    total_vram_gb: float = 0.0
    free_vram_gb: float = 0.0
    recommended_vram_cap_gb: float = 0.0
    recommended_precision: Literal["bf16", "fp16", "fp32"] = "fp32"
    vram_tier: VramTier = "cpu"
    platform_name: str = Field(default_factory=lambda: platform.system().lower())


class AdaptiveInferencePlan(BaseModel):
    """Resolved execution parameters tailored to the active hardware and model preset."""

    device_str: str
    precision: Literal["bf16", "fp16", "fp32"]
    vram_cap_gb: float
    ptv3_tile_size_m: float
    ptv3_tile_overlap_m: float
    ptv3_max_points_per_pass: int
    ptv3_batch_max_tiles: int
    s3dis_tile_size_m: float
    s3dis_tile_overlap_m: float
    s3dis_max_points_per_pass: int
    auto_tuned: bool = True
    notes: str = ""


def _classify_vram_tier(total_vram_gb: float, device_type: str) -> VramTier:
    if device_type == "cpu":
        return "cpu"
    if device_type == "mps":
        return "mps"
    if total_vram_gb < 5.0:
        return "low_4gb"
    if total_vram_gb < 7.2:
        return "mid_6gb"
    if total_vram_gb < 10.5:
        return "perf_8gb"
    if total_vram_gb < 20.0:
        return "high_12gb"
    return "ultra_24gb+"


def compute_recommended_vram_cap_gb(
    total_vram_gb: float,
    free_vram_gb: float,
    *,
    platform_name: str | None = None,
) -> float:
    """Compute a safe PyTorch CUDA memory cap preserving OS/compositor headroom."""
    if total_vram_gb <= 0.0:
        return 0.0
    os_name = (platform_name or platform.system()).lower()
    is_win = os_name.startswith("win")
    if is_win:
        reserve = max(1.25, 0.20 * total_vram_gb) if total_vram_gb <= 8.5 else max(
            1.50, 0.12 * total_vram_gb
        )
        nominal = min(total_vram_gb * 0.88, total_vram_gb - reserve)
        # Keep classic 6.0 GB Windows RTX cards cleanly at 4.50 GB.
        if 5.5 <= total_vram_gb <= 6.5:
            nominal = min(nominal, 4.50)
    else:
        reserve = max(0.60, 0.10 * total_vram_gb)
        nominal = min(total_vram_gb * 0.92, total_vram_gb - reserve)

    nominal = max(min(total_vram_gb * 0.65, 1.5), nominal)
    if free_vram_gb > 0.0:
        live_cap = max(min(total_vram_gb * 0.45, 1.0), free_vram_gb * 0.92)
        return round(min(nominal, live_cap), 2)
    return round(nominal, 2)


def _check_ptv3_fast_attention(compute_cap: tuple[int, int] | None) -> bool:
    if compute_cap is None:
        return False
    # Varlen (FlashAttention-2) & triton_d16 in point-transformer-v3 require SM 8.0+.
    return compute_cap >= (8, 0)


def _probe_cuda_devices() -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    if not torch.cuda.is_available():
        return devices
    count = int(torch.cuda.device_count())
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        try:
            free_b, total_b = torch.cuda.mem_get_info(idx)
        except Exception:
            total_b = int(props.total_memory)
            free_b = total_b
        cc = (int(props.major), int(props.minor))
        devices.append(
            {
                "index": idx,
                "device_str": f"cuda:{idx}",
                "name": str(props.name),
                "total_vram_gb": round(float(total_b) / (1024**3), 2),
                "free_vram_gb": round(float(free_b) / (1024**3), 2),
                "compute_capability": cc,
            }
        )
    return devices


def detect_compute_profile(device: str | None = None) -> GPUProfile:
    """Inspect available CUDA/MPS/CPU compute devices and return a GPUProfile."""
    req = (device or "auto").strip().lower()
    sys_name = platform.system().lower()
    cuda_devices = _probe_cuda_devices()

    if req == "cpu":
        return GPUProfile(
            device_type="cpu",
            device_str="cpu",
            gpu_name="CPU",
            gpu_count=len(cuda_devices),
            available_devices=cuda_devices,
            recommended_precision="fp32",
            vram_tier="cpu",
            platform_name=sys_name,
        )

    if req.startswith("mps") or (
        req == "auto" and not cuda_devices and getattr(torch.backends, "mps", None)
        and torch.backends.mps.is_available()
    ):
        if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise RuntimeError(f"Requested MPS device {device!r}, but MPS is not available.")
        return GPUProfile(
            device_type="mps",
            device_str="mps",
            gpu_name="Apple Silicon (MPS)",
            gpu_count=len(cuda_devices),
            available_devices=cuda_devices,
            supports_fp16=True,
            recommended_precision="fp16",
            vram_tier="mps",
            platform_name=sys_name,
        )

    if req.startswith("cuda") or req == "auto":
        if not cuda_devices:
            if req.startswith("cuda"):
                raise RuntimeError(f"Requested CUDA device {device!r}, but CUDA is not available.")
            return GPUProfile(
                device_type="cpu",
                device_str="cpu",
                gpu_name="CPU",
                gpu_count=0,
                available_devices=[],
                recommended_precision="fp32",
                vram_tier="cpu",
                platform_name=sys_name,
            )

        if ":" in req:
            try:
                chosen_idx = int(req.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError(f"Invalid CUDA device specifier: {device!r}") from exc
            if not (0 <= chosen_idx < len(cuda_devices)):
                raise RuntimeError(
                    f"Requested CUDA device cuda:{chosen_idx}, but only {len(cuda_devices)} "
                    "CUDA device(s) detected."
                )
        else:
            # Auto-pick GPU with highest live free VRAM (tie-break by total VRAM, then index).
            best = max(
                cuda_devices,
                key=lambda d: (
                    float(d["free_vram_gb"]),
                    float(d["total_vram_gb"]),
                    -int(d["index"]),
                ),
            )
            chosen_idx = int(best["index"])

        chosen = cuda_devices[chosen_idx]
        cc: tuple[int, int] = chosen["compute_capability"]
        total_gb = float(chosen["total_vram_gb"])
        free_gb = float(chosen["free_vram_gb"])
        supports_fp16 = cc >= (7, 0)
        supports_bf16 = bool(cc >= (8, 0) and torch.cuda.is_bf16_supported())
        rec_cap = compute_recommended_vram_cap_gb(total_gb, free_gb, platform_name=sys_name)
        tier = _classify_vram_tier(total_gb, "cuda")
        return GPUProfile(
            device_type="cuda",
            device_str=f"cuda:{chosen_idx}",
            device_index=chosen_idx,
            gpu_name=str(chosen["name"]),
            gpu_count=len(cuda_devices),
            available_devices=cuda_devices,
            compute_capability=cc,
            supports_fp16=supports_fp16,
            supports_bf16=supports_bf16,
            has_flash_or_triton_attn=_check_ptv3_fast_attention(cc),
            total_vram_gb=total_gb,
            free_vram_gb=free_gb,
            recommended_vram_cap_gb=rec_cap,
            recommended_precision="fp16" if supports_fp16 else "fp32",
            vram_tier=tier,
            platform_name=sys_name,
        )

    raise ValueError(
        f"Unsupported device string {device!r}; use 'auto', 'cuda', 'cuda:N', or 'cpu'."
    )


def _auto_ptv3_tile_m(vram_cap_gb: float) -> tuple[float, float]:
    if vram_cap_gb < 3.5:
        return 8.0, 1.0
    if vram_cap_gb < 6.0:
        return 12.0, 1.5
    if vram_cap_gb < 10.0:
        return 16.0, 2.0
    if vram_cap_gb < 16.0:
        return 20.0, 2.0
    return 24.0, 2.5


def _auto_s3dis_limits(vram_cap_gb: float, device_type: str) -> tuple[float, float, int]:
    if device_type != "cuda":
        return 4.0, 1.0, 35_000
    if vram_cap_gb < 3.5:
        return 3.5, 0.75, 30_000
    if vram_cap_gb < 6.0:
        return 4.0, 1.0, 45_000
    if vram_cap_gb < 10.0:
        return 6.0, 1.25, 65_000
    return 8.0, 1.5, 90_000


def _auto_ptv3_pass_points(
    preset: str,
    vram_cap_gb: float,
    profile: GPUProfile,
) -> tuple[int, int]:
    """Compute safe `(max_points_per_pass, max_tiles_per_batch)` for a PTv3 preset."""
    if profile.device_type != "cuda":
        return 120_000, 1

    spec = _PTV3_BASELINE_45GB.get(
        preset, {"pts": 300_000, "weights_gb": 0.55, "max_pts": 800_000}
    )
    base_pts = int(spec["pts"])
    weights_gb = float(spec["weights_gb"])
    max_pts = int(spec["max_pts"])

    # Compute usable activation budget relative to our 4.50 GB calibration baseline.
    base_act = max(0.5, 4.50 - weights_gb)
    avail_act = max(0.35, vram_cap_gb - weights_gb)
    scale = avail_act / base_act

    if preset.startswith("utonia") and profile.has_flash_or_triton_attn:
        scale *= float(spec.get("sm80_boost", 3.0))

    raw_pts = int(round((base_pts * scale) / 1000.0)) * 1000
    pts_cap = max(12_000, min(max_pts, raw_pts))

    if preset.startswith("utonia") and not profile.has_flash_or_triton_attn:
        batch_cap = 1
    elif vram_cap_gb < 3.5:
        batch_cap = 2
    elif vram_cap_gb < 6.0:
        batch_cap = 4 if preset == "concerto_large" else 6
    elif vram_cap_gb < 10.0:
        batch_cap = 6
    else:
        batch_cap = 8

    return pts_cap, batch_cap


def resolve_adaptive_semantics_plan(
    cfg: SemanticsConfig,
    profile: GPUProfile,
    *,
    preset: str = "sonata",
) -> AdaptiveInferencePlan:
    """Resolve adaptive VRAM limit, tiling, point budgets, and precision for any GPU."""
    fields_set = getattr(cfg, "model_fields_set", set())

    raw_vram = cfg.max_vram_gb
    if raw_vram is None or raw_vram == "auto":
        vram_cap_gb = (
            profile.recommended_vram_cap_gb if profile.device_type == "cuda" else 0.0
        )
    else:
        vram_cap_gb = float(raw_vram)
        if vram_cap_gb <= 0.0:
            raise ValueError(f"max_vram_gb must be > 0, got {vram_cap_gb}.")
        # Never set manual cap higher than live physical memory allows if auto_tune_gpu is enabled.
        if (
            cfg.auto_tune_gpu
            and profile.device_type == "cuda"
            and profile.total_vram_gb > 0.0
        ):
            vram_cap_gb = min(vram_cap_gb, profile.total_vram_gb * 0.95)

    precision: Literal["bf16", "fp16", "fp32"]
    if profile.device_type == "cuda" and cfg.use_fp16 and profile.supports_fp16:
        precision = "fp16"
    else:
        precision = "fp32"

    # Explicit overrides stay intact; otherwise auto-tune scales cleanly to the GPU tier.
    if cfg.auto_tune_gpu and profile.device_type == "cuda":
        auto_tile_m, auto_overlap_m = _auto_ptv3_tile_m(vram_cap_gb)
        auto_pts, auto_batch = _auto_ptv3_pass_points(preset, vram_cap_gb, profile)
        auto_s3_tile, auto_s3_ov, auto_s3_pts = _auto_s3dis_limits(
            vram_cap_gb, profile.device_type
        )
    else:
        auto_tile_m, auto_overlap_m = float(cfg.ptv3_tile_size_m), float(cfg.ptv3_tile_overlap_m)
        auto_pts, auto_batch = int(cfg.ptv3_max_points_per_pass), int(cfg.ptv3_batch_max_tiles)
        auto_s3_tile, auto_s3_ov, auto_s3_pts = _auto_s3dis_limits(
            vram_cap_gb, profile.device_type
        )

    ptv3_tile_m = (
        float(cfg.ptv3_tile_size_m)
        if "ptv3_tile_size_m" in fields_set
        else auto_tile_m
    )
    ptv3_overlap_m = (
        float(cfg.ptv3_tile_overlap_m)
        if "ptv3_tile_overlap_m" in fields_set
        else min(auto_overlap_m, max(0.0, ptv3_tile_m * 0.25))
    )
    if "ptv3_max_points_per_pass" in fields_set:
        # Respect explicit user point cap; when running CUDA with auto-tune, prevent OOM blowup.
        cap_with_auto = (
            cfg.auto_tune_gpu
            and profile.device_type == "cuda"
            and "max_vram_gb" not in fields_set
        )
        ptv3_max_pts = (
            min(int(cfg.ptv3_max_points_per_pass), auto_pts)
            if cap_with_auto
            else int(cfg.ptv3_max_points_per_pass)
        )
    else:
        ptv3_max_pts = auto_pts

    ptv3_batch = (
        int(cfg.ptv3_batch_max_tiles)
        if "ptv3_batch_max_tiles" in fields_set
        else auto_batch
    )
    if (
        cfg.auto_tune_gpu
        and profile.device_type == "cuda"
        and preset.startswith("utonia")
        and not profile.has_flash_or_triton_attn
    ):
        ptv3_batch = 1

    s3_tile_m = (
        float(cfg.tile_size_m)
        if "tile_size_m" in fields_set
        else auto_s3_tile
    )
    s3_overlap_m = (
        float(cfg.tile_overlap_m)
        if "tile_overlap_m" in fields_set
        else min(auto_s3_ov, max(0.0, s3_tile_m * 0.35))
    )

    note = (
        f"{profile.gpu_name} ({profile.vram_tier}, {profile.total_vram_gb:.1f} GB total / "
        f"{profile.free_vram_gb:.1f} GB free, cap={vram_cap_gb:.2f} GB)"
        if profile.device_type == "cuda"
        else f"{profile.gpu_name} ({precision})"
    )
    return AdaptiveInferencePlan(
        device_str=profile.device_str,
        precision=precision,
        vram_cap_gb=round(vram_cap_gb, 2),
        ptv3_tile_size_m=ptv3_tile_m,
        ptv3_tile_overlap_m=ptv3_overlap_m,
        ptv3_max_points_per_pass=ptv3_max_pts,
        ptv3_batch_max_tiles=ptv3_batch,
        s3dis_tile_size_m=s3_tile_m,
        s3dis_tile_overlap_m=s3_overlap_m,
        s3dis_max_points_per_pass=auto_s3_pts,
        auto_tuned=bool(cfg.auto_tune_gpu),
        notes=note,
    )
