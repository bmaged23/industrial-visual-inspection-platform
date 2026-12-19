"""Normal-only anomaly models: PaDiM and PatchCore (spec page 4).

Native PyTorch implementations following the original papers, with torchvision backbones:

* PaDiM (Defard et al. 2020): ResNet-18 layers 1-3, a fixed random subset of 100 feature
  dimensions, a Gaussian per feature-map location, Mahalanobis distance. Means and covariances
  are accumulated as running sums so the full normal training split fits in bounded memory.
* PatchCore (Roth et al. 2022): WideResNet-50-2 layers 2 and 3, 3x3 local average pooling, a
  greedy-coreset memory bank (ratio 0.1) and nearest-neighbour patch distance.

Deviation from the spec: the spec names Anomalib for these two. Anomalib downloads its timm
backbones from the Hugging Face Hub, which the development sandbox cannot reach, so these
implementations keep the pipeline testable everywhere. EfficientAD uses Anomalib
(``models/anomalib_adapter.py``). STATUS.md records this.

Scores are raw distances, not probabilities. Maps are returned in network-input coordinates;
the caller maps them back to original pixels with ``Letterbox.invert_map``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models as tvm

from visioninspect.data.frames import FrameStore
from visioninspect.data.loaders import FrameDataset, normal_only, stratified_normal_sample
from visioninspect.metrics.aupro import AUPROAccumulator
from visioninspect.metrics.ranking import auroc, average_precision
from visioninspect.mlops.provenance import environment


class FeatureExtractor(nn.Module):
    def __init__(self, backbone: str, layers: list[str], pretrained: bool = True):
        super().__init__()
        if backbone == "resnet18":
            w = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = tvm.resnet18(weights=w)
        elif backbone == "wide_resnet50_2":
            w = tvm.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
            net = tvm.wide_resnet50_2(weights=w)
        else:
            raise ValueError(f"unsupported backbone {backbone}")
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.blocks = nn.ModuleDict({k: getattr(net, k) for k in ("layer1", "layer2", "layer3")})
        self.layers = layers
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x) -> list[torch.Tensor]:
        feats, h = [], self.stem(x)
        for name in ("layer1", "layer2", "layer3"):
            h = self.blocks[name](h)
            if name in self.layers:
                feats.append(h)
            if name == self.layers[-1]:
                break
        return feats


def gaussian_blur(maps: torch.Tensor, sigma: float = 4.0) -> torch.Tensor:
    """Separable Gaussian smoothing of N x 1 x H x W maps (as in both papers)."""
    k = int(2 * round(3 * sigma) + 1)
    t = torch.arange(k, dtype=maps.dtype, device=maps.device) - k // 2
    g = torch.exp(-(t**2) / (2 * sigma**2))
    g = (g / g.sum()).view(1, 1, 1, k)
    pad = k // 2
    x = F.conv2d(F.pad(maps, (pad, pad, 0, 0), mode="reflect"), g)
    return F.conv2d(F.pad(x, (0, 0, pad, pad), mode="reflect"), g.transpose(2, 3))


class PaDiM(nn.Module):
    def __init__(
        self,
        backbone="resnet18",
        layers=("layer1", "layer2", "layer3"),
        n_features=100,
        pretrained=True,
        seed=42,
        eps=0.01,
    ):
        super().__init__()
        self.extractor = FeatureExtractor(backbone, list(layers), pretrained)
        self.n_features, self.seed, self.eps = n_features, seed, eps
        self.register_buffer("idx", torch.empty(0, dtype=torch.long))
        self.register_buffer("mean", torch.empty(0))
        self.register_buffer("inv_cov", torch.empty(0))
        self._sum = self._outer = None
        self.count = 0

    def embed(self, x):
        feats = self.extractor(x)
        size = feats[0].shape[-2:]
        e = torch.cat([F.interpolate(f, size=size, mode="nearest") for f in feats], 1)
        if self.idx.numel() == 0:
            g = torch.Generator().manual_seed(self.seed)
            self.idx = torch.randperm(e.shape[1], generator=g)[: self.n_features].to(e.device)
        return e[:, self.idx]  # N x D x H x W

    @torch.no_grad()
    def partial_fit(self, x):
        e = self.embed(x).double()
        n, d, h, w = e.shape
        e = e.permute(2, 3, 0, 1).reshape(h * w, n, d)  # L x N x D
        if self._sum is None:
            self._sum = torch.zeros(h * w, d, dtype=torch.float64, device=e.device)
            self._outer = torch.zeros(h * w, d, d, dtype=torch.float64, device=e.device)
        self._sum += e.sum(1)
        self._outer += torch.einsum("lnd,lne->lde", e, e)
        self.count += n

    @torch.no_grad()
    def finalize(self):
        if self.count < 2:
            raise ValueError("PaDiM needs at least two training images")
        mean = self._sum / self.count
        cov = (self._outer - self.count * torch.einsum("ld,le->lde", mean, mean)) / (self.count - 1)
        cov += self.eps * torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)
        self.mean = mean.float()
        self.inv_cov = torch.linalg.inv(cov).float()
        if not torch.isfinite(self.inv_cov).all():
            raise FloatingPointError("covariance inversion produced non-finite values")
        self._sum = self._outer = None

    @torch.no_grad()
    def forward(self, x):
        e = self.embed(x)
        n, d, h, w = e.shape
        diff = e.permute(0, 2, 3, 1).reshape(n, h * w, d) - self.mean[None]
        m = torch.einsum("nld,lde,nle->nl", diff, self.inv_cov, diff).clamp(min=0).sqrt()
        maps = F.interpolate(
            m.view(n, 1, h, w), size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        maps = gaussian_blur(maps)
        return maps.amax(dim=(1, 2, 3)), maps[:, 0]


def greedy_coreset(
    feats: torch.Tensor, ratio: float, seed: int = 42, proj_dim: int = 128, device=None
) -> torch.Tensor:
    """Indices of a greedy k-centre coreset, distances in a random projection (PatchCore)."""
    n = feats.shape[0]
    k = max(1, int(n * ratio))
    if k >= n:
        return torch.arange(n)
    g = torch.Generator(device="cpu").manual_seed(seed)
    if feats.shape[1] > proj_dim:
        proj = torch.randn(feats.shape[1], proj_dim, generator=g).to(feats) / proj_dim**0.5
        z = torch.cat([c @ proj for c in feats.split(1 << 16)])
    else:
        z = feats
    if device is not None:
        z = z.to(device)
    sel = [int(torch.randint(n, (1,), generator=g))]
    dmin = torch.cdist(z, z[sel]).squeeze(1)
    for _ in range(k - 1):
        i = int(torch.argmax(dmin))
        sel.append(i)
        dmin = torch.minimum(dmin, torch.cdist(z, z[i : i + 1]).squeeze(1))
    return torch.tensor(sel)


class PatchCore(nn.Module):
    def __init__(
        self,
        backbone="wide_resnet50_2",
        layers=("layer2", "layer3"),
        coreset_sampling_ratio=0.1,
        pretrained=True,
        seed=42,
    ):
        super().__init__()
        self.extractor = FeatureExtractor(backbone, list(layers), pretrained)
        self.ratio, self.seed = coreset_sampling_ratio, seed
        self.register_buffer("bank", torch.empty(0))
        self._chunks: list[torch.Tensor] = []
        self.patch_hw = None

    def embed(self, x):
        feats = [F.avg_pool2d(f, 3, 1, 1) for f in self.extractor(x)]
        size = feats[0].shape[-2:]
        e = torch.cat(
            [F.interpolate(f, size=size, mode="bilinear", align_corners=False) for f in feats], 1
        )
        self.patch_hw = size
        return e

    @torch.no_grad()
    def partial_fit(self, x):
        e = self.embed(x)
        self._chunks.append(e.permute(0, 2, 3, 1).reshape(-1, e.shape[1]).cpu())

    @torch.no_grad()
    def finalize(self):
        feats = torch.cat(self._chunks)
        self._chunks = []
        dev = torch.device("cuda") if torch.cuda.is_available() else None
        idx = greedy_coreset(feats, self.ratio, self.seed, device=dev)
        self.bank = feats[idx].contiguous()
        del feats

    @torch.no_grad()
    def forward(self, x):
        e = self.embed(x)
        n, d, h, w = e.shape
        q = e.permute(0, 2, 3, 1).reshape(-1, d)
        bank = self.bank.to(q.device)
        dist = torch.cat([torch.cdist(c, bank).min(1).values for c in q.split(4096)])
        maps = F.interpolate(
            dist.view(n, 1, h, w), size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        maps = gaussian_blur(maps)
        return maps.amax(dim=(1, 2, 3)), maps[:, 0]


def build(cfg: dict, pretrained: bool = True) -> nn.Module:
    if cfg["model"] == "padim":
        return PaDiM(
            cfg.get("backbone", "resnet18"),
            cfg.get("layers") or ("layer1", "layer2", "layer3"),
            cfg.get("n_features", 100),
            pretrained,
            cfg.get("seed", 42),
        )
    if cfg["model"] == "patchcore":
        return PatchCore(
            cfg.get("backbone", "wide_resnet50_2"),
            cfg.get("layers") or ("layer2", "layer3"),
            cfg.get("coreset_sampling_ratio", 0.1),
            pretrained,
            cfg.get("seed", 42),
        )
    raise ValueError(cfg["model"])


@torch.no_grad()
def score_frames(model, loader, device):
    """Image scores, labels and an AUPRO accumulator over valid pixels, in input coordinates."""
    scores, labels, maps_all = [], [], []
    for b in loader:
        s, maps = model(b["image"].to(device))
        scores.append(s.cpu().numpy())
        labels.append(b["label"].numpy())
        maps_all.append((maps.cpu().numpy(), b["defect"].numpy()[:, 0], b["valid"].numpy()[:, 0]))
    return np.concatenate(scores), np.concatenate(labels), maps_all


def fit_anomaly(cfg: dict, manifest: pd.DataFrame, data_root, out_dir, smoke=False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.get("seed", 42))
    pretrained = cfg.get("pretrained", True) and not smoke
    size = tuple(cfg.get("input_size", (256, 256)))
    if smoke:
        size = (64, 64)
    store = FrameStore(data_root)
    n_max = cfg.get("max_train_frames")
    fit_df = (
        stratified_normal_sample(manifest, n_max, cfg.get("seed", 42))
        if n_max
        else normal_only(manifest)
    )
    assert fit_df["binary_label"].sum() == 0, "anomaly models fit on normal frames only"
    val_df = manifest[manifest["split"] == "val"]
    bs = cfg.get("batch_size", 8)
    workers = 0 if smoke else cfg.get("num_workers", 4)
    fl = DataLoader(FrameDataset(fit_df, store, size), bs, shuffle=False, num_workers=workers)
    vl = DataLoader(FrameDataset(val_df, store, size), bs, shuffle=False, num_workers=workers)

    model = build(cfg, pretrained).to(device)
    t0 = time.time()
    for b in fl:
        model.partial_fit(b["image"].to(device))
    model.finalize()
    fit_s = time.time() - t0
    s, y, maps = score_frames(model, vl, device)
    lo = float(min(m[0].min() for m in maps))
    hi = float(max(m[0].max() for m in maps))
    acc = AUPROAccumulator(lo, hi if hi > lo else lo + 1, 8192)
    for m, d, v in maps:
        for mi, di, vi in zip(m, d, v, strict=True):
            acc.update(mi, di, vi)
    try:
        a5, a30 = acc.compute(0.05), acc.compute(0.30)
    except ValueError:
        a5 = a30 = None
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": cfg,
            "input_size": size,
            "score_range_val": [lo, hi],
        },
        out / "model.pt",
    )
    pd.DataFrame(
        {"image_path": val_df["image_path"].to_numpy(), "label": y, "image_score": s}
    ).to_parquet(out / "val_scores.parquet", index=False)
    summary = {
        "model": cfg["model"],
        "fit_frames": len(fit_df),
        "fit_cutline_frames": int(fit_df["cutline_mask_path"].notna().sum()),
        "fit_seconds": fit_s,
        "val_frames": len(val_df),
        "val_auroc": auroc(y, s),
        "val_ap": average_precision(y, s),
        "val_aupro_5": a5,
        "val_aupro_30": a30,
        "score_range_val": [lo, hi],
        "pretrained": pretrained,
        "input_size": size,
        "device": str(device),
        "memory_bank": list(model.bank.shape) if hasattr(model, "bank") else None,
        "environment": environment(),
        "config": cfg,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    store.close()
    return summary


def load_anomaly(path, device="cpu") -> tuple[nn.Module, dict]:
    """Rebuild a fitted model from ``model.pt`` (buffers are sized at fit time)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build(ck["config"], pretrained=False)
    sd = ck["state_dict"]
    for name, value in sd.items():
        if name.startswith("extractor."):
            continue
        setattr(model, name, value)
    model.extractor.load_state_dict(
        {k[len("extractor.") :]: v for k, v in sd.items() if k.startswith("extractor.")}
    )
    return model.to(device).eval(), ck
