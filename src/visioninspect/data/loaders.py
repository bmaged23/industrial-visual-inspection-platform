"""Shared PyTorch loaders (spec M1.3).

* Binary target is a true defect only; cutline-only frames are negatives.
* Grayscale is repeated to 3 channels and ImageNet-normalised for pretrained encoders.
* Aspect-preserving letterbox resize; the valid-pixel mask travels with every sample so
  metrics can exclude padding.
* Training-only horizontal/vertical flips and mild brightness/contrast jitter; geometric
  transforms are applied identically to image, masks and valid mask. Validation and test
  samples are never augmented.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from visioninspect.data.constants import IMAGENET_MEAN, IMAGENET_STD
from visioninspect.data.frames import FrameStore
from visioninspect.postprocessing.localization import Letterbox


@dataclass(frozen=True)
class AugmentConfig:
    hflip: float = 0.5
    vflip: float = 0.5
    brightness: float = 0.10  # multiplicative, +-
    contrast: float = 0.10  # about the mean, +-


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 H x W gray -> float 3 x H x W, ImageNet-normalised."""
    x = torch.from_numpy(img.astype(np.float32) / 255.0)[None].repeat(3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    return (x - mean) / std


class FrameDataset(Dataset):
    """Returns dict(image, label, defect, cutline, valid, index).

    ``size`` is the network input (width, height). ``augment`` is only for training.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        store: FrameStore,
        size: tuple[int, int],
        augment: AugmentConfig | None = None,
        seed: int = 42,
    ):
        self.df = manifest.reset_index(drop=True)
        self.store = store
        self.size = size
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Augmentations depend on (seed, epoch, index): reproducible with any worker count."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.df)

    def _augment(self, img, masks, i):
        a = self.augment
        rng = np.random.default_rng((self.seed, self.epoch, i))
        if rng.random() < a.hflip:
            img, masks = img[:, ::-1], [m[:, ::-1] for m in masks]
        if rng.random() < a.vflip:
            img, masks = img[::-1], [m[::-1] for m in masks]
        f = img.astype(np.float32)
        f *= 1 + rng.uniform(-a.brightness, a.brightness)
        mean = f.mean()
        f = (f - mean) * (1 + rng.uniform(-a.contrast, a.contrast)) + mean
        return np.clip(f, 0, 255).astype(np.uint8), [np.ascontiguousarray(m) for m in masks]

    def __getitem__(self, i: int) -> dict:
        row = self.df.iloc[i]
        img, defect, cut = self.store.sample(row)
        lb = Letterbox((img.shape[1], img.shape[0]), self.size)
        img = lb.apply(img)
        masks = [
            lb.apply(m.astype(np.uint8), interpolation=cv2.INTER_NEAREST).astype(bool)
            for m in (defect, cut)
        ] + [lb.valid_mask()]
        if self.augment is not None:
            img, masks = self._augment(img, masks, i)
        return {
            "image": to_tensor(np.ascontiguousarray(img)),
            "label": torch.tensor(float(row["binary_label"])),
            "defect": torch.from_numpy(masks[0].astype(np.float32))[None],
            "cutline": torch.from_numpy(masks[1].astype(np.float32))[None],
            "valid": torch.from_numpy(masks[2])[None],
            "index": i,
        }


def positive_weight(labels) -> float:
    """BCE pos_weight = N_neg / N_pos on the training split (spec table, page 3)."""
    y = np.asarray(labels)
    pos = int(y.sum())
    if pos == 0:
        raise ValueError("training split has no positive frames")
    return float((len(y) - pos) / pos)


def balanced_sampler(labels, seed: int = 42) -> WeightedRandomSampler:
    """Training-only class-balanced sampler (optional imbalance handling)."""
    y = np.asarray(labels).astype(int)
    w = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1))
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(y), True, g)


def normal_only(manifest: pd.DataFrame) -> pd.DataFrame:
    """Training frames for anomaly models: normal, including genuine normal cutlines.

    Asserts the result has no defect frame (spec M2.1).
    """
    out = manifest[(manifest["split"] == "train") & (manifest["binary_label"] == 0)]
    assert not out["binary_label"].any()
    if "label_conflict" in out:
        out = out[~out["label_conflict"]]
    return out


def stratified_normal_sample(manifest: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Deterministic normal-frame subsample stratified by sequence and cutline status (M2.2)."""
    df = normal_only(manifest).copy()
    if n >= len(df):
        return df
    df["_cut"] = df["cutline_mask_path"].notna()
    parts = []
    for _, g in df.groupby(["sequence_id", "_cut"], sort=True):
        k = max(1, round(n * len(g) / len(df)))
        parts.append(g.sample(min(k, len(g)), random_state=seed))
    return pd.concat(parts).drop(columns="_cut").sort_values(["sequence_id", "frame_index"])
