"""Stage 2a: Zero-shot tiled S3DIS semantic segmentation on CUDA/CPU PyTorch."""

from __future__ import annotations

import json
import logging
import os
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial import cKDTree

from scan2bim.config import SemanticsConfig
from scan2bim.hardware import detect_compute_profile, resolve_adaptive_semantics_plan
from scan2bim.progress import coerce_progress_reporter
from scan2bim.schemas import PointCloudBatch
from scan2bim.semantics.common import compute_class_histogram, generate_xy_tiles
from scan2bim.semantics.registry import CHECKPOINT_ALIASES
from scan2bim.semantics.taxonomy import NUM_CANONICAL_CLASSES, S3DIS_CLASSES

logger = logging.getLogger(__name__)

NUM_S3DIS_CLASSES = NUM_CANONICAL_CLASSES
MAX_POINTS_PER_PASS = 45_000
MAX_VRAM_BYTES = int(5.5 * (1024**3))

_SAFETENSORS_DTYPES: dict[str, np.dtype[Any]] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "F64": np.dtype("<f8"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("<i1"),
    "U8": np.dtype("<u1"),
    "BOOL": np.dtype("?"),
}


class InferenceResult(BaseModel):
    """Output contract of Stage 2a semantic segmentation inference."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    branch_a: PointCloudBatch
    backend: str
    checkpoint: str
    device: str
    tile_count: int
    peak_vram_bytes: int
    model_id: str = "ptv1_s3dis"
    taxonomy: str = "s3dis_13"
    raw_labels: np.ndarray | None = None
    raw_probs: np.ndarray | None = None
    raw_class_names: list[str] | None = None
    elapsed_s: float = 0.0
    class_histogram: dict[str, int] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)


def load_safetensors(path: str | Path) -> dict[str, torch.Tensor]:
    """Parse a .safetensors file using Python stdlib struct/json and NumPy."""
    sf_path = Path(path)
    with sf_path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file (truncated header length): {sf_path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_raw = f.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError(f"Invalid safetensors file (truncated JSON header): {sf_path}")
        header: dict[str, Any] = json.loads(header_raw.decode("utf-8"))
        data_base = 8 + header_len

        tensors: dict[str, torch.Tensor] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype_str = meta["dtype"]
            if dtype_str not in _SAFETENSORS_DTYPES:
                raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for key {name!r}")
            np_dtype = _SAFETENSORS_DTYPES[dtype_str]
            shape = tuple(int(dim) for dim in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            n_bytes = end - start
            f.seek(data_base + start)
            buf = f.read(n_bytes)
            if len(buf) != n_bytes:
                raise ValueError(f"Truncated tensor payload for {name!r} in {sf_path}")
            arr = np.frombuffer(buf, dtype=np_dtype).reshape(shape).copy()
            tensors[name] = torch.from_numpy(arr)
    return tensors


def _default_cache_dir() -> Path:
    base = os.getenv("SCAN2BIM_CACHE_DIR")
    if base:
        return Path(base) / "models"
    return Path.home() / ".cache" / "scan2bim" / "models"


def _download_file(url: str, dest: Path, timeout_s: float = 120.0) -> Path:
    """Download a file atomically using urllib.request."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "scan2bim/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_path.open("wb") as out_f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


def resolve_checkpoint(
    checkpoint_spec: str,
    cache_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], str]:
    """Load config.json and model.safetensors from a local directory or HuggingFace repo."""
    local_dir = Path(checkpoint_spec)
    if local_dir.is_dir():
        cfg_path = local_dir / "config.json"
        weights_path = local_dir / "model.safetensors"
        if not cfg_path.exists() or not weights_path.exists():
            raise FileNotFoundError(
                f"Local checkpoint dir {local_dir} must contain config.json and model.safetensors."
            )
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        state_dict = load_safetensors(weights_path)
        return config, state_dict, str(local_dir)

    repo_id = checkpoint_spec if "/" in checkpoint_spec else f"torch-pointcloud/{checkpoint_spec}"
    root = cache_dir or _default_cache_dir()
    model_dir = root / repo_id.replace("/", "--")
    cfg_path = model_dir / "config.json"
    weights_path = model_dir / "model.safetensors"

    if not cfg_path.exists() or cfg_path.stat().st_size == 0:
        _download_file(f"https://huggingface.co/{repo_id}/resolve/main/config.json", cfg_path)
    if not weights_path.exists() or weights_path.stat().st_size == 0:
        _download_file(
            f"https://huggingface.co/{repo_id}/resolve/main/model.safetensors",
            weights_path,
        )

    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    state_dict = load_safetensors(weights_path)
    return config, state_dict, repo_id


def _build_class_remap(ckpt_classes: list[str] | None) -> np.ndarray:
    """Build column permutation mapping checkpoint outputs to canonical S3DIS_CLASSES order."""
    if not ckpt_classes or len(ckpt_classes) != NUM_S3DIS_CLASSES:
        return np.arange(NUM_S3DIS_CLASSES, dtype=np.int64)
    lowered = [c.strip().lower() for c in ckpt_classes]
    perm = []
    for idx in range(NUM_S3DIS_CLASSES):
        name = S3DIS_CLASSES[idx]
        if name not in lowered:
            return np.arange(NUM_S3DIS_CLASSES, dtype=np.int64)
        perm.append(lowered.index(name))
    return np.asarray(perm, dtype=np.int64)


def _knn_indices_and_dists(
    support_xyz: torch.Tensor,
    query_xyz: torch.Tensor,
    k: int,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact k-NN indices and Euclidean distances using memory-bounded chunks."""
    n_sup = support_xyz.shape[0]
    n_qry = query_xyz.shape[0]
    k_eff = min(k, n_sup)
    eff_chunk = min(chunk_size, max(128, 32_000_000 // max(1, n_sup)))

    p_sq = (support_xyz * support_xyz).sum(dim=1)
    idx_out = torch.empty((n_qry, k_eff), dtype=torch.long, device=query_xyz.device)
    dist_out = torch.empty((n_qry, k_eff), dtype=query_xyz.dtype, device=query_xyz.device)

    for start in range(0, n_qry, eff_chunk):
        end = min(start + eff_chunk, n_qry)
        q = query_xyz[start:end]
        q_sq = (q * q).sum(dim=1, keepdim=True)
        dist2 = q_sq + p_sq.unsqueeze(0) - 2.0 * (q @ support_xyz.t())
        dist2.clamp_min_(0.0)
        vals, idx = torch.topk(dist2, k=k_eff, dim=1, largest=False)
        idx_out[start:end] = idx
        dist_out[start:end] = torch.sqrt(vals)
    return idx_out, dist_out


def _farthest_point_sample(xyz: torch.Tensor, n_sample: int) -> torch.Tensor:
    """Deterministic greedy farthest-point sampling on the tensor's active device."""
    n_pts = xyz.shape[0]
    if n_sample >= n_pts:
        return torch.arange(n_pts, dtype=torch.long, device=xyz.device)

    centroids = torch.empty((n_sample,), dtype=torch.long, device=xyz.device)
    min_dists = torch.full((n_pts,), float("inf"), dtype=xyz.dtype, device=xyz.device)
    farthest = torch.zeros((), dtype=torch.long, device=xyz.device)

    for i in range(n_sample):
        centroids[i] = farthest
        anchor = xyz[farthest]
        diff = xyz - anchor.unsqueeze(0)
        d2 = (diff * diff).sum(dim=1)
        min_dists = torch.minimum(min_dists, d2)
        farthest = torch.argmax(min_dists)
    return centroids


class _NormWrapper(nn.Module):
    """Wrapper matching torch-pointcloud `*.norms.i.module.*` BatchNorm1d keys."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        super().__init__()
        self.module = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)


class _MLP(nn.Module):
    """Linear -> BatchNorm1d -> Activation stack matching torch-pointcloud `lins`/`norms` keys."""

    def __init__(
        self,
        dims: list[int],
        *,
        norm_last: bool = True,
        act_last: bool = True,
        has_norms: bool = True,
        act_fn: str = "relu",
        negative_slope: float = 0.2,
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        n_layers = len(dims) - 1
        self.lins = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1], bias=bias) for i in range(n_layers)]
        )
        n_norms = 0 if not has_norms else (n_layers if norm_last else max(0, n_layers - 1))
        self.norms = nn.ModuleList(
            [
                _NormWrapper(dims[i + 1], eps=bn_eps, momentum=bn_momentum)
                for i in range(n_norms)
            ]
        )
        self.act_last = act_last
        if act_fn == "leaky_relu":
            self.act: nn.Module = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        else:
            self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_layers = len(self.lins)
        for i, lin in enumerate(self.lins):
            x = lin(x)
            if i < len(self.norms):
                x = self.norms[i](x)
            if i < n_layers - 1 or self.act_last:
                x = self.act(x)
        return x


class _PointTransformerConv(nn.Module):
    """Vector-attention Point Transformer convolution matching torch-pointcloud weights."""

    def __init__(self, channels: int, groups: int, k: int, pos_sign: int = 1) -> None:
        super().__init__()
        self.channels = channels
        self.groups = groups
        self.k = k
        self.pos_sign = pos_sign

        self.lin = nn.Linear(channels, channels)
        self.lin_src = nn.Linear(channels, channels)
        self.lin_dst = nn.Linear(channels, channels)
        self.pos_nn = _MLP([3, 3, channels], norm_last=False, act_last=False)
        self.attn_nn = nn.Sequential(
            _NormWrapper(channels),
            nn.ReLU(inplace=True),
            _MLP(
                [channels, channels // groups, channels // groups],
                norm_last=False,
                act_last=False,
            ),
        )

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        n_pts = pos.shape[0]
        idx, _ = _knn_indices_and_dists(pos, pos, self.k)
        k_eff = idx.shape[1]

        x_dst = self.lin_dst(x)
        x_src = self.lin_src(x)
        x_v = self.lin(x)

        rel_pos = (
            pos[idx] - pos.unsqueeze(1) if self.pos_sign >= 0 else pos.unsqueeze(1) - pos[idx]
        )

        delta = self.pos_nn(rel_pos.reshape(-1, 3)).reshape(n_pts, k_eff, self.channels)
        rel = x_dst.unsqueeze(1) - x_src[idx] + delta
        attn_logits = self.attn_nn(rel.reshape(-1, self.channels)).reshape(
            n_pts, k_eff, self.channels // self.groups
        )
        alpha = torch.softmax(attn_logits, dim=1)

        v_nbr = (x_v[idx] + delta).reshape(
            n_pts, k_eff, self.groups, self.channels // self.groups
        )
        out = (v_nbr * alpha.unsqueeze(2)).sum(dim=1).reshape(n_pts, self.channels)
        return out


class _PTBottleneck(nn.Module):
    """Residual Point Transformer bottleneck block."""

    def __init__(self, channels: int, groups: int, k: int, pos_sign: int = 1) -> None:
        super().__init__()
        self.lin1 = nn.Linear(channels, channels)
        self.norm1 = _NormWrapper(channels)
        self.transformer = _PointTransformerConv(channels, groups=groups, k=k, pos_sign=pos_sign)
        self.norm2 = _NormWrapper(channels)
        self.lin3 = nn.Linear(channels, channels)
        self.norm3 = _NormWrapper(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        y = self.relu(self.norm1(self.lin1(x)))
        y = self.relu(self.norm2(self.transformer(y, pos)))
        y = self.norm3(self.lin3(y))
        return self.relu(y + x)


class _TransitionDown(nn.Module):
    """FPS downsampling + k-NN local max-pooling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ratio: float,
        k: int,
        pos_sign: int = 1,
    ) -> None:
        super().__init__()
        self.ratio = ratio
        self.k = k
        self.pos_sign = pos_sign
        self.mlp = _MLP([3 + in_channels, out_channels], norm_last=True, act_last=True)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_sub = max(1, int(round(pos.shape[0] * self.ratio)))
        fps_idx = _farthest_point_sample(pos, n_sub)
        p_sub = pos[fps_idx]

        idx, _ = _knn_indices_and_dists(pos, p_sub, self.k)
        k_eff = idx.shape[1]
        if self.pos_sign >= 0:
            rel_p = pos[idx] - p_sub.unsqueeze(1)
        else:
            rel_p = p_sub.unsqueeze(1) - pos[idx]

        cat = torch.cat([rel_p, x[idx]], dim=-1)
        feat = self.mlp(cat.reshape(-1, cat.shape[-1])).reshape(n_sub, k_eff, -1)
        x_sub = feat.max(dim=1).values
        return x_sub, p_sub


class _EncoderStage(nn.Module):
    """Point Transformer encoder stage with optional TransitionDown."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int,
        groups: int,
        k: int,
        ratio: float | None,
        pos_sign: int = 1,
    ) -> None:
        super().__init__()
        self.downsample = (
            _TransitionDown(in_channels, out_channels, ratio=ratio, k=k, pos_sign=pos_sign)
            if ratio is not None
            else None
        )
        self.blocks = nn.ModuleList(
            [
                _PTBottleneck(out_channels, groups=groups, k=k, pos_sign=pos_sign)
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.downsample is not None:
            x, pos = self.downsample(x, pos)
        for blk in self.blocks:
            x = blk(x, pos)
        return x, pos


class _Encoder(nn.Module):
    def __init__(self, stages: list[_EncoderStage]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(stages)


class _GlobalTransition(nn.Module):
    """Global average context fusion at the U-Net bottleneck."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.mlp_global = _MLP(
            [channels, channels], norm_last=False, act_last=True, has_norms=False
        )
        self.mlp = _MLP([2 * channels, channels], norm_last=True, act_last=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.mlp_global(x.mean(dim=0, keepdim=True)).expand_as(x)
        return self.mlp(torch.cat([x, g], dim=-1))


class _TransitionUp(nn.Module):
    """3-NN inverse-distance interpolation + skip connection."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.mlp = _MLP([in_channels, out_channels], norm_last=True, act_last=True)
        self.mlp_skip = _MLP([out_channels, out_channels], norm_last=True, act_last=True)

    def forward(
        self,
        x_coarse: torch.Tensor,
        pos_coarse: torch.Tensor,
        x_skip: torch.Tensor,
        pos_fine: torch.Tensor,
    ) -> torch.Tensor:
        proj_coarse = self.mlp(x_coarse)
        idx3, dist3 = _knn_indices_and_dists(pos_coarse, pos_fine, k=3)
        weights = 1.0 / (dist3 + 1e-8)
        weights = weights / weights.sum(dim=1, keepdim=True)
        interp = (proj_coarse[idx3] * weights.unsqueeze(-1)).sum(dim=1)
        return interp + self.mlp_skip(x_skip)


class _DecoderStage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int,
        groups: int,
        k: int,
        pos_sign: int = 1,
    ) -> None:
        super().__init__()
        self.upsample = _TransitionUp(in_channels, out_channels)
        self.blocks = nn.ModuleList(
            [
                _PTBottleneck(out_channels, groups=groups, k=k, pos_sign=pos_sign)
                for _ in range(depth)
            ]
        )

    def forward(
        self,
        x_coarse: torch.Tensor,
        pos_coarse: torch.Tensor,
        x_skip: torch.Tensor,
        pos_fine: torch.Tensor,
    ) -> torch.Tensor:
        x = self.upsample(x_coarse, pos_coarse, x_skip, pos_fine)
        for blk in self.blocks:
            x = blk(x, pos_fine)
        return x


class _PTDecoder(nn.Module):
    def __init__(
        self,
        bottleneck_channels: int,
        bottleneck_groups: int,
        bottleneck_k: int,
        stages: list[_DecoderStage],
        pos_sign: int = 1,
    ) -> None:
        super().__init__()
        self.global_transition = _GlobalTransition(bottleneck_channels)
        self.global_block = _PTBottleneck(
            bottleneck_channels, groups=bottleneck_groups, k=bottleneck_k, pos_sign=pos_sign
        )
        self.blocks = nn.ModuleList(stages)


class PurePointTransformer(nn.Module):
    """Pure-PyTorch Point Transformer matching torch-pointcloud S3DIS weights."""

    def __init__(self, hparams: dict[str, Any] | None = None, *, pos_sign: int = -1) -> None:
        super().__init__()
        hp = hparams or {}
        in_channels = int(hp.get("in_channels", 6))
        num_classes = int(hp.get("num_classes", NUM_S3DIS_CLASSES))
        enc_ch = list(hp.get("encoder_channels", [32, 64, 128, 256, 512]))
        enc_depths = list(hp.get("encoder_depths", [1, 2, 3, 5, 2]))
        enc_groups = list(hp.get("encoder_attention_groups", [8, 8, 8, 8, 8]))
        enc_knn = list(hp.get("encoder_num_neighbors", [8, 16, 16, 16, 16]))
        ratios = list(hp.get("ratios", [0.25, 0.25, 0.25, 0.25]))
        dec_ch = list(hp.get("decoder_channels", [256, 128, 64, 32]))
        dec_depths = list(hp.get("decoder_depths", [1, 1, 1, 1]))
        dec_groups = list(hp.get("decoder_attention_groups", [8, 8, 8, 8]))
        dec_knn = list(hp.get("decoder_num_neighbors", [16, 16, 16, 8]))

        self.embeddings = _MLP([in_channels, enc_ch[0]], norm_last=True, act_last=True)

        enc_stages: list[_EncoderStage] = []
        for idx in range(len(enc_ch)):
            in_c = enc_ch[0] if idx == 0 else enc_ch[idx - 1]
            ratio = None if idx == 0 else float(ratios[idx - 1])
            enc_stages.append(
                _EncoderStage(
                    in_channels=in_c,
                    out_channels=enc_ch[idx],
                    depth=int(enc_depths[idx]),
                    groups=int(enc_groups[idx]),
                    k=int(enc_knn[idx]),
                    ratio=ratio,
                    pos_sign=pos_sign,
                )
            )
        # TransitionDown always uses neighbor_xyz - center_xyz (+1)
        for stage in enc_stages:
            if stage.downsample is not None:
                stage.downsample.pos_sign = 1
        self.encoder = _Encoder(enc_stages)

        dec_stages: list[_DecoderStage] = []
        prev_c = enc_ch[-1]
        for idx, out_c in enumerate(dec_ch):
            dec_stages.append(
                _DecoderStage(
                    in_channels=prev_c,
                    out_channels=int(out_c),
                    depth=int(dec_depths[idx]),
                    groups=int(dec_groups[idx]),
                    k=int(dec_knn[idx]),
                    pos_sign=pos_sign,
                )
            )
            prev_c = int(out_c)
        self.decoder = _PTDecoder(
            bottleneck_channels=enc_ch[-1],
            bottleneck_groups=int(enc_groups[-1]),
            bottleneck_k=int(enc_knn[-1]),
            stages=dec_stages,
            pos_sign=pos_sign,
        )
        self.head = _MLP([dec_ch[-1], dec_ch[-1], num_classes], norm_last=False, act_last=False)

    def forward(self, pos: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(torch.cat([pos, features], dim=-1))
        skips: list[tuple[torch.Tensor, torch.Tensor]] = []
        p_cur = pos
        for stage in self.encoder.blocks:
            x, p_cur = stage(x, p_cur)
            skips.append((x, p_cur))

        x = self.decoder.global_transition(x)
        x = self.decoder.global_block(x, p_cur)

        for idx, stage in enumerate(self.decoder.blocks):
            x_skip, p_fine = skips[-(idx + 2)]
            x = stage(x, p_cur, x_skip, p_fine)
            p_cur = p_fine

        return self.head(x)


class _LSEBlock(nn.Module):
    """Local Spatial Encoding block for RandLA-Net."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        bn_eps: float,
        bn_momentum: float,
        negative_slope: float,
    ) -> None:
        super().__init__()
        self.mlp = _MLP(
            [in_channels, out_channels],
            norm_last=True,
            act_last=True,
            act_fn="leaky_relu",
            negative_slope=negative_slope,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_pts, k_nbr, c_in = x.shape
        return self.mlp(x.reshape(n_pts * k_nbr, c_in)).reshape(n_pts, k_nbr, -1)


class _AttentivePooling(nn.Module):
    """Attentive pooling over k nearest neighbor features."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        bn_eps: float,
        bn_momentum: float,
        negative_slope: float,
    ) -> None:
        super().__init__()
        self.fc = nn.Linear(in_channels, in_channels, bias=False)
        self.mlp = _MLP(
            [in_channels, out_channels],
            norm_last=True,
            act_last=True,
            act_fn="leaky_relu",
            negative_slope=negative_slope,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )

    def forward(self, feat_nbr: torch.Tensor) -> torch.Tensor:
        scores = torch.softmax(self.fc(feat_nbr), dim=1)
        agg = torch.sum(feat_nbr * scores, dim=1)
        return self.mlp(agg)


class _RandLALFA(nn.Module):
    """Dual LocSE + Attentive Pooling block inside RandLA-Net."""

    def __init__(
        self,
        d_out: int,
        *,
        bn_eps: float,
        bn_momentum: float,
        negative_slope: float,
    ) -> None:
        super().__init__()
        half = d_out // 2
        self.lse1 = _LSEBlock(
            10, half, bn_eps=bn_eps, bn_momentum=bn_momentum, negative_slope=negative_slope
        )
        self.att_pooling_1 = _AttentivePooling(
            d_out, half, bn_eps=bn_eps, bn_momentum=bn_momentum, negative_slope=negative_slope
        )
        self.lse2 = _LSEBlock(
            half, half, bn_eps=bn_eps, bn_momentum=bn_momentum, negative_slope=negative_slope
        )
        self.att_pooling_2 = _AttentivePooling(
            d_out, d_out, bn_eps=bn_eps, bn_momentum=bn_momentum, negative_slope=negative_slope
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_dist: torch.Tensor,
    ) -> torch.Tensor:
        p_i = pos.unsqueeze(1).expand(-1, nbr_idx.shape[1], -1)
        p_j = pos[nbr_idx]
        diff = p_i - p_j
        geom = torch.cat([nbr_dist.unsqueeze(-1), diff, p_i, p_j], dim=-1)

        rel1 = self.lse1(geom)
        f1 = torch.cat([x[nbr_idx], rel1], dim=-1)
        f1_pool = self.att_pooling_1(f1)

        rel2 = self.lse2(rel1)
        f2 = torch.cat([f1_pool[nbr_idx], rel2], dim=-1)
        return self.att_pooling_2(f2)


class _RandLAEncoderBlock(nn.Module):
    """Dilated Residual Block (LFA + shortcut) for RandLA-Net."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        bn_eps: float,
        bn_momentum: float,
        negative_slope: float,
    ) -> None:
        super().__init__()
        d_mid = out_channels // 2
        d_quarter = d_mid // 2
        self.mlp1 = _MLP(
            [in_channels, d_quarter],
            norm_last=True,
            act_last=True,
            act_fn="leaky_relu",
            negative_slope=negative_slope,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )
        self.lfa = _RandLALFA(
            d_mid,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
            negative_slope=negative_slope,
        )
        self.mlp2 = _MLP(
            [d_mid, out_channels],
            norm_last=True,
            act_last=False,
            act_fn="leaky_relu",
            negative_slope=negative_slope,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )
        self.shortcut = _MLP(
            [in_channels, out_channels],
            norm_last=True,
            act_last=False,
            act_fn="leaky_relu",
            negative_slope=negative_slope,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )
        self.act = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_dist: torch.Tensor,
    ) -> torch.Tensor:
        residual = self.shortcut(x)
        f = self.mlp1(x)
        f = self.lfa(f, pos, nbr_idx, nbr_dist)
        f = self.mlp2(f)
        return self.act(f + residual)


class _RandLAEncoder(nn.Module):
    def __init__(self, blocks: list[_RandLAEncoderBlock]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)


class _RandLAFPBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        bn_eps: float,
        bn_momentum: float,
        negative_slope: float,
    ) -> None:
        super().__init__()
        self.mlp = _MLP(
            [in_channels, out_channels],
            norm_last=True,
            act_last=True,
            act_fn="leaky_relu",
            negative_slope=negative_slope,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class _RandLADecoder(nn.Module):
    def __init__(self, fp_blocks: list[_RandLAFPBlock]) -> None:
        super().__init__()
        self.fp_blocks = nn.ModuleList(fp_blocks)


class _RandLAHead(nn.Module):
    """Head matching `head.lins.{0,1,2}` and `head.norms.{0,1}.module.*` keys."""

    def __init__(
        self,
        in_channels: int,
        head_channels: list[int],
        num_classes: int,
        *,
        dropout: float,
        bn_eps: float,
        bn_momentum: float,
        negative_slope: float,
    ) -> None:
        super().__init__()
        dims = [in_channels, *head_channels, num_classes]
        self.lins = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.norms = nn.ModuleList(
            [
                _NormWrapper(dims[i + 1], eps=bn_eps, momentum=bn_momentum)
                for i in range(len(head_channels))
            ]
        )
        self.act = nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
        self.drop = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(len(self.norms)):
            x = self.act(self.norms[i](self.lins[i](x)))
        x = self.drop(x)
        return self.lins[-1](x)


class PureRandLANet(nn.Module):
    """Pure-PyTorch RandLA-Net matching torch-pointcloud S3DIS weights."""

    def __init__(self, hparams: dict[str, Any] | None = None) -> None:
        super().__init__()
        hp = hparams or {}
        in_channels = int(hp.get("in_channels", 6))
        num_classes = int(hp.get("num_classes", NUM_S3DIS_CLASSES))
        stem_channels = int(hp.get("stem_channels", 8))
        enc_ch = list(hp.get("encoder_channels", [32, 128, 256, 512, 1024]))
        fp_ch = list(hp.get("fp_channels", [512, 256, 128, 32, 32]))
        head_ch = list(hp.get("head_channels", [64, 32]))
        aggr_ch = int(hp.get("aggr_channels", 1024))
        self.decimation = [int(d) for d in hp.get("decimation", [4, 4, 4, 4, 2])]
        self.num_neighbors = int(hp.get("num_neighbors", 16))
        dropout = float(hp.get("dropout", 0.5))
        neg_slope = float(hp.get("act_kwargs", {}).get("negative_slope", 0.2))
        norm_kw = hp.get("norm_kwargs", {})
        bn_eps = float(norm_kw.get("eps", 1e-6))
        bn_momentum = float(norm_kw.get("momentum", 0.01))

        self.stem = _MLP(
            [in_channels, stem_channels],
            norm_last=True,
            act_last=True,
            act_fn="leaky_relu",
            negative_slope=neg_slope,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )

        enc_blocks: list[_RandLAEncoderBlock] = []
        prev_c = stem_channels
        for out_c in enc_ch:
            enc_blocks.append(
                _RandLAEncoderBlock(
                    prev_c,
                    int(out_c),
                    bn_eps=bn_eps,
                    bn_momentum=bn_momentum,
                    negative_slope=neg_slope,
                )
            )
            prev_c = int(out_c)
        self.encoder = _RandLAEncoder(enc_blocks)

        self.aggr = _MLP(
            [enc_ch[-1], aggr_ch],
            norm_last=True,
            act_last=True,
            act_fn="leaky_relu",
            negative_slope=neg_slope,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )

        # Skip features aligned at decoder levels: pool3, pool2, pool1, pool0, f0
        skip_dims = [enc_ch[3], enc_ch[2], enc_ch[1], enc_ch[0], enc_ch[0]]
        fp_blocks: list[_RandLAFPBlock] = []
        dec_in = aggr_ch
        for out_c, skip_c in zip(fp_ch, skip_dims, strict=True):
            fp_blocks.append(
                _RandLAFPBlock(
                    dec_in + int(skip_c),
                    int(out_c),
                    bn_eps=bn_eps,
                    bn_momentum=bn_momentum,
                    negative_slope=neg_slope,
                )
            )
            dec_in = int(out_c)
        self.decoder = _RandLADecoder(fp_blocks)
        self.head = _RandLAHead(
            fp_ch[-1],
            [int(c) for c in head_ch],
            num_classes,
            dropout=dropout,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
            negative_slope=neg_slope,
        )

    def forward(self, pos: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        n_pts = pos.shape[0]
        gen = torch.Generator(device=pos.device)
        gen.manual_seed(42)
        perm = torch.randperm(n_pts, generator=gen, device=pos.device)
        inv_perm = torch.argsort(perm)

        p_cur = pos[perm]
        x_in = torch.cat([p_cur, features[perm]], dim=-1)
        x_cur = self.stem(x_in)

        skips: list[torch.Tensor] = []
        interp_indices: list[torch.Tensor] = []

        for stage_idx, block in enumerate(self.encoder.blocks):
            nbr_idx, nbr_dist = _knn_indices_and_dists(p_cur, p_cur, self.num_neighbors)
            f_enc = block(x_cur, p_cur, nbr_idx, nbr_dist)
            if stage_idx == 0:
                skips.append(f_enc)

            n_sub = max(1, p_cur.shape[0] // self.decimation[stage_idx])
            p_sub = p_cur[:n_sub]
            pool_idx, _ = _knn_indices_and_dists(p_cur, p_sub, self.num_neighbors)
            x_pool = f_enc[pool_idx].max(dim=1).values

            up_idx, _ = _knn_indices_and_dists(p_sub, p_cur, k=1)
            interp_indices.append(up_idx.squeeze(1))

            if stage_idx < len(self.encoder.blocks) - 1:
                skips.append(x_pool)
            x_cur = x_pool
            p_cur = p_sub

        x_dec = self.aggr(x_cur)
        for idx, fp_block in enumerate(self.decoder.fp_blocks):
            up_idx = interp_indices[-(idx + 1)]
            x_up = x_dec[up_idx]
            x_skip = skips[-(idx + 1)]
            x_dec = fp_block(torch.cat([x_up, x_skip], dim=-1))

        logits_perm = self.head(x_dec)
        return logits_perm[inv_perm]


def _generate_xy_tiles(
    xy: np.ndarray,
    tile_size_m: float,
    tile_overlap_m: float,
) -> list[tuple[float, float, float, float]]:
    """Partition the XY bounding box into overlapping spatial tiles."""
    return generate_xy_tiles(xy, tile_size_m, tile_overlap_m)


def _instantiate_model(
    config: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    checkpoint_name: str,
) -> tuple[nn.Module, str]:
    """Build the matching pure-PyTorch architecture and load weights strictly."""
    lib_name = str(config.get("name", checkpoint_name)).lower()
    hparams = dict(config.get("hparams", {}))
    if "randlanet" in lib_name or "stem.lins.0.weight" in state_dict:
        model: nn.Module = PureRandLANet(hparams)
        arch = "pure_pytorch_randlanet"
    else:
        model = PurePointTransformer(hparams)
        arch = "pure_pytorch_point_transformer"
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, arch


def _run_model_on_chunk(
    model: nn.Module,
    arch: str,
    xyz_chunk: np.ndarray,
    rgb_chunk: np.ndarray,
    torch_device: torch.device,
) -> np.ndarray:
    """Preprocess tile/chunk inputs according to model conventions and run inference."""
    if arch == "pure_pytorch_randlanet":
        pos_np = xyz_chunk.astype(np.float64, copy=True)
        pos_np[:, :2] -= pos_np[:, :2].mean(axis=0, keepdims=True)
        pos_f32 = pos_np.astype(np.float32)
        feat_f32 = (np.clip(rgb_chunk, 0.0, 1.0) * 255.0).astype(np.float32)
    else:
        center = 0.5 * (xyz_chunk.min(axis=0) + xyz_chunk.max(axis=0))
        pos_f32 = (xyz_chunk - center[None, :]).astype(np.float32)
        feat_f32 = np.clip(rgb_chunk, 0.0, 1.0).astype(np.float32)

    pos_t = torch.from_numpy(pos_f32).to(torch_device, non_blocking=False)
    feat_t = torch.from_numpy(feat_f32).to(torch_device, non_blocking=False)
    try:
        with torch.inference_mode():
            logits = model(pos_t, feat_t)
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy().astype(np.float32)
    finally:
        del pos_t, feat_t
    return probs


def _infer_with_checkpoint(
    branch_a: PointCloudBatch,
    cfg: SemanticsConfig,
    ckpt_spec: str,
    torch_device: torch.device,
    progress_callback: Any | None = None,
    *,
    tile_size_m: float | None = None,
    tile_overlap_m: float | None = None,
    max_points_per_pass: int | None = None,
    vram_cap_gb: float = 5.5,
    reported_device: str | None = None,
) -> InferenceResult:
    """Load a checkpoint and run spatial XY tiled inference across Branch A."""
    reporter = coerce_progress_reporter(progress_callback, default_stage="Stage 2a: Semantics")
    t0 = time.perf_counter()
    reporter.report(4.0, f"Loading S3DIS checkpoint {ckpt_spec}...")
    config, state_dict, resolved_ckpt = resolve_checkpoint(ckpt_spec)
    class_perm = _build_class_remap(config.get("classes"))
    model, arch = _instantiate_model(config, state_dict, ckpt_spec)
    model.to(torch_device)
    reporter.report(10.0, f"Running tiled {arch} inference...")

    is_cuda = torch_device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(torch_device)

    xyz = np.asarray(branch_a.xyz, dtype=np.float64)
    rgb = np.asarray(branch_a.rgb, dtype=np.float32)
    n_pts = len(xyz)

    eff_tile_m = float(tile_size_m if tile_size_m is not None else cfg.tile_size_m)
    eff_ov_m = float(tile_overlap_m if tile_overlap_m is not None else cfg.tile_overlap_m)
    eff_pts_cap = int(
        min(MAX_POINTS_PER_PASS, max_points_per_pass)
        if MAX_POINTS_PER_PASS != 45_000 and max_points_per_pass is not None
        else (max_points_per_pass if max_points_per_pass is not None else MAX_POINTS_PER_PASS)
    )
    tiles = _generate_xy_tiles(xyz[:, :2], eff_tile_m, eff_ov_m)
    prob_sum = np.zeros((n_pts, NUM_S3DIS_CLASSES), dtype=np.float64)
    visit_count = np.zeros(n_pts, dtype=np.int32)
    executed_tiles = 0
    total_tiles = max(1, len(tiles))

    rng = np.random.default_rng(42)

    try:
        for t_idx, (x0, x1, y0, y1) in enumerate(tiles, start=1):
            mask = (
                (xyz[:, 0] >= x0 - 1e-9)
                & (xyz[:, 0] <= x1 + 1e-9)
                & (xyz[:, 1] >= y0 - 1e-9)
                & (xyz[:, 1] <= y1 + 1e-9)
            )
            tile_idx = np.flatnonzero(mask)
            if len(tile_idx) == 0:
                reporter.report(
                    10.0 + 84.0 * (t_idx / total_tiles),
                    f"[{arch}] Tile {t_idx}/{total_tiles} (empty)",
                )
                continue

            executed_tiles += 1
            if len(tile_idx) > eff_pts_cap:
                shuffled = tile_idx[rng.permutation(len(tile_idx))]
                chunks = [
                    shuffled[s : s + eff_pts_cap]
                    for s in range(0, len(shuffled), eff_pts_cap)
                ]
            else:
                chunks = [tile_idx]

            for chunk_idx in chunks:
                probs_ckpt = _run_model_on_chunk(
                    model, arch, xyz[chunk_idx], rgb[chunk_idx], torch_device
                )
                probs_canon = probs_ckpt[:, class_perm]
                prob_sum[chunk_idx] += probs_canon
                visit_count[chunk_idx] += 1
                if is_cuda:
                    torch.cuda.empty_cache()

            reporter.report(
                10.0 + 84.0 * (t_idx / total_tiles),
                f"[{arch}] Tile {t_idx}/{total_tiles} ({len(tile_idx):,} pts)",
            )

        peak_vram_bytes = int(torch.cuda.max_memory_allocated(torch_device)) if is_cuda else 0
    finally:
        model.cpu()
        del model, state_dict
        if is_cuda:
            torch.cuda.empty_cache()

    max_vram_bytes = int(vram_cap_gb * (1024**3))
    if is_cuda and max_vram_bytes > 0 and peak_vram_bytes >= max_vram_bytes:
        raise RuntimeError(
            f"Peak CUDA VRAM {peak_vram_bytes / (1024**3):.2f} GB exceeded "
            f"{vram_cap_gb:.2f} GB limit."
        )

    probs_out = np.empty((n_pts, NUM_S3DIS_CLASSES), dtype=np.float32)
    visited = visit_count > 0
    if np.any(visited):
        avg = prob_sum[visited] / visit_count[visited, None]
        row_sums = avg.sum(axis=1, keepdims=True)
        avg = np.where(row_sums > 0.0, avg / np.maximum(row_sums, 1e-12), 1.0 / NUM_S3DIS_CLASSES)
        probs_out[visited] = avg.astype(np.float32)

    if not np.all(visited):
        unvisited = ~visited
        if np.any(visited):
            tree = cKDTree(xyz[visited])
            _, nn_idx = tree.query(xyz[unvisited], k=1, workers=-1)
            probs_out[unvisited] = probs_out[visited][nn_idx]
        else:
            probs_out[:] = np.float32(1.0 / NUM_S3DIS_CLASSES)

    labels_out = np.argmax(probs_out, axis=1).astype(np.int32)
    elapsed_s = float(time.perf_counter() - t0)
    resolved_mid = CHECKPOINT_ALIASES.get(
        ckpt_spec,
        "randlanet_s3dis" if "randlanet" in arch else "ptv1_s3dis",
    )
    updated_a = branch_a.model_copy(
        update={
            "semantic_labels": labels_out,
            "semantic_probs": probs_out,
        }
    )
    return InferenceResult(
        branch_a=updated_a,
        backend=arch,
        checkpoint=resolved_ckpt,
        device=reported_device or str(torch_device),
        tile_count=executed_tiles,
        peak_vram_bytes=peak_vram_bytes,
        model_id=resolved_mid,
        taxonomy="s3dis_13",
        raw_labels=labels_out.copy(),
        raw_probs=probs_out.copy(),
        raw_class_names=[S3DIS_CLASSES[i] for i in range(NUM_S3DIS_CLASSES)],
        elapsed_s=round(elapsed_s, 3),
        class_histogram=compute_class_histogram(labels_out),
    )


def infer_s3dis_tiled(
    branch_a: PointCloudBatch,
    cfg: SemanticsConfig | None = None,
    *,
    device: str | None = None,
    checkpoint: str | None = None,
    progress_callback: Any | None = None,
) -> InferenceResult:
    """Run spatially tiled S3DIS 13-class semantic inference on Branch A."""
    cfg = cfg or SemanticsConfig()
    if cfg.tile_size_m <= 0.0:
        raise ValueError(f"tile_size_m must be > 0, got {cfg.tile_size_m}.")
    if not (0.0 <= cfg.tile_overlap_m < cfg.tile_size_m):
        raise ValueError(
            f"tile_overlap_m ({cfg.tile_overlap_m}) must satisfy 0 <= overlap < tile_size_m "
            f"({cfg.tile_size_m})."
        )
    if cfg.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {cfg.batch_size}.")

    xyz = np.asarray(branch_a.xyz, dtype=np.float64)
    rgb = np.asarray(branch_a.rgb, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0:
        raise ValueError("branch_a.xyz must be a non-empty (N, 3) array.")
    if rgb.shape != (len(xyz), 3):
        raise ValueError(f"branch_a.rgb shape {rgb.shape} does not match ({len(xyz)}, 3).")

    profile = detect_compute_profile(device)
    plan = resolve_adaptive_semantics_plan(cfg, profile, preset="s3dis")
    torch_device = torch.device(plan.device_str)
    reported_device = (
        "cuda" if (device == "cuda" and profile.device_type == "cuda") else plan.device_str
    )
    s3_kwargs: dict[str, Any] = {
        "tile_size_m": plan.s3dis_tile_size_m,
        "tile_overlap_m": plan.s3dis_tile_overlap_m,
        "max_points_per_pass": plan.s3dis_max_points_per_pass,
        "vram_cap_gb": plan.vram_cap_gb if plan.vram_cap_gb > 0 else 5.5,
        "reported_device": reported_device,
    }
    if profile.device_type == "cuda":
        logger.info(
            "S3DIS adaptive hardware plan: %s | tile=%.1fm, max_pts=%d, cap=%.2f GB",
            plan.notes,
            plan.s3dis_tile_size_m,
            plan.s3dis_max_points_per_pass,
            plan.vram_cap_gb,
        )

    if checkpoint is not None:
        return _infer_with_checkpoint(
            branch_a,
            cfg,
            checkpoint,
            torch_device,
            progress_callback=progress_callback,
            **s3_kwargs,
        )

    try:
        return _infer_with_checkpoint(
            branch_a,
            cfg,
            cfg.primary_checkpoint,
            torch_device,
            progress_callback=progress_callback,
            **s3_kwargs,
        )
    except Exception as exc:
        logger.warning(
            "Primary checkpoint %s failed (%s); falling back to %s.",
            cfg.primary_checkpoint,
            exc,
            cfg.fallback_checkpoint,
        )
        return _infer_with_checkpoint(
            branch_a,
            cfg,
            cfg.fallback_checkpoint,
            torch_device,
            progress_callback=progress_callback,
            **s3_kwargs,
        )
