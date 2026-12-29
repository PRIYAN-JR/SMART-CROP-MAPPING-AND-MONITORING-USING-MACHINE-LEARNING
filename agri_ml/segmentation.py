from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision.models import ResNet18_Weights, resnet18


CLASS_NAMES = ["Background", "Maize crop", "Weed"]
BANDS = ("R", "G", "B")


def get_sample_paths(dataset_root: Path, sample_id: str) -> tuple[list[Path], Path]:
    date = sample_id[:10]
    folder = dataset_root / date
    rgb = [folder / "images" / f"{sample_id}_{band}.png" for band in BANDS]
    mask = folder / "semantics" / f"{sample_id}.png"
    missing = [path for path in [*rgb, mask] if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing WeedsGalore file: {missing[0]}")
    return rgb, mask


def load_rgb_array(paths: list[Path]) -> np.ndarray:
    channels = [np.asarray(Image.open(path).convert("L"), dtype=np.uint8) for path in paths]
    return np.stack(channels, axis=-1)


class WeedsGaloreBinaryDataset(Dataset):
    """Official WeedsGalore split, with source class 1 as maize and >1 grouped as weeds."""

    def __init__(self, dataset_root: Path, split: str, image_size: int = 256, augment: bool = False):
        self.root = dataset_root
        self.ids = (dataset_root / "splits" / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        self.image_size = image_size
        self.augment = augment
        if not self.ids:
            raise ValueError(f"WeedsGalore {split} split is empty.")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample_id = self.ids[index]
        rgb_paths, mask_path = get_sample_paths(self.root, sample_id)
        rgb = Image.fromarray(load_rgb_array(rgb_paths), mode="RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        mask = Image.open(mask_path).convert("L").resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST
        )
        image_array = np.asarray(rgb, dtype=np.float32) / 255.0
        mask_array = np.asarray(mask, dtype=np.uint8)
        # The dataset author's official loader defines background=0, crop=1,
        # weed=2 by grouping original weed classes (>1) into one task label.
        mask_array = np.where(mask_array == 0, 0, np.where(mask_array == 1, 1, 2)).astype(np.int64)
        if self.augment:
            k = int(torch.randint(0, 4, ()).item())
            image_array = np.rot90(image_array, k, axes=(0, 1))
            mask_array = np.rot90(mask_array, k, axes=(0, 1))
            if bool(torch.randint(0, 2, ()).item()):
                image_array = image_array[:, ::-1]
                mask_array = mask_array[:, ::-1]
            image_array = np.ascontiguousarray(image_array)
            mask_array = np.ascontiguousarray(mask_array)
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mean = torch.tensor((0.485, 0.456, 0.406), dtype=image_tensor.dtype).view(3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225), dtype=image_tensor.dtype).view(3, 1, 1)
        image_tensor = (image_tensor - mean) / std
        mask_tensor = torch.from_numpy(mask_array.copy()).long()
        return image_tensor, mask_tensor


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class MaizeWeedUNet(nn.Module):
    """RGB U-Net with a ResNet18 encoder for WeedsGalore segmentation."""

    def __init__(self, pretrained: bool = False, class_count: int = 3):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.dec3 = ConvBlock(512 + 256, 256)
        self.dec2 = ConvBlock(256 + 128, 128)
        self.dec1 = ConvBlock(128 + 64, 64)
        self.dec0 = ConvBlock(64 + 64, 32)
        self.head = nn.Conv2d(32, class_count, 1)

    @staticmethod
    def upsample(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stem = self.relu(self.bn1(self.conv1(x)))
        e1 = self.layer1(self.maxpool(stem))
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)
        d3 = self.dec3(torch.cat([self.upsample(e4, e3), e3], dim=1))
        d2 = self.dec2(torch.cat([self.upsample(d3, e2), e2], dim=1))
        d1 = self.dec1(torch.cat([self.upsample(d2, e1), e1], dim=1))
        d0 = self.dec0(torch.cat([self.upsample(d1, stem), stem], dim=1))
        logits = self.head(d0)
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
