from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

REQUIRED_COLUMNS = {
    "sequence_id", "image_path", "observed_at", "label", "latitude", "longitude", "split"
}
SPLITS = {"train", "val", "test"}
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def read_manifest(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("The manifest has no observations.")
    frame["observed_at"] = pd.to_datetime(frame["observed_at"], errors="coerce")
    if frame["observed_at"].isna().any():
        raise ValueError("Every observed_at value must be a valid date such as 2026-06-01.")
    if not set(frame["split"].dropna().unique()).issubset(SPLITS):
        raise ValueError("split must be train, val, or test.")
    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Manifest fields cannot be empty.")
    if frame.groupby("sequence_id")["split"].nunique().gt(1).any():
        raise ValueError("All observations in a sequence_id must use the same split.")
    for column in ("latitude", "longitude"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any():
            raise ValueError(f"{column} must contain numeric coordinates for each sequence.")
    if not frame["latitude"].between(-90, 90).all() or not frame["longitude"].between(-180, 180).all():
        raise ValueError("Latitude or longitude is outside its valid range.")
    return frame.sort_values(["sequence_id", "observed_at"]).reset_index(drop=True)


class CropSequenceDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, root: Path, split: str, classes: list[str]):
        self.root = root
        self.classes = classes
        self.class_to_index = {name: index for index, name in enumerate(classes)}
        selected = frame[frame["split"] == split]
        self.sequences = []
        for sequence_id, rows in selected.groupby("sequence_id", sort=True):
            rows = rows.sort_values("observed_at")
            label = str(rows.iloc[-1]["label"])
            if label not in self.class_to_index:
                continue
            image_paths = []
            for relative_path in rows["image_path"]:
                image_path = root / str(relative_path)
                if not image_path.is_file():
                    raise FileNotFoundError(f"Image not found: {image_path}")
                image_paths.append(image_path)
            last = rows.iloc[-1]
            self.sequences.append({
                "sequence_id": str(sequence_id),
                "image_paths": image_paths,
                "label": self.class_to_index[label],
                "latitude": float(last["latitude"]),
                "longitude": float(last["longitude"]),
                "observed_at": last["observed_at"].isoformat(),
            })

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int):
        item = self.sequences[index]
        images = []
        for image_path in item["image_paths"]:
            with Image.open(image_path) as image:
                images.append(IMAGE_TRANSFORM(image.convert("RGB")))
        return {**item, "images": images}


def collate_sequences(items: list[dict]) -> dict:
    lengths = torch.tensor([len(item["images"]) for item in items], dtype=torch.long)
    batch_size, max_steps = len(items), int(lengths.max().item())
    images = torch.zeros(batch_size, max_steps, 3, 224, 224)
    for batch_index, item in enumerate(items):
        for step, image in enumerate(item["images"]):
            images[batch_index, step] = image
    return {
        "images": images,
        "lengths": lengths,
        "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
        "sequence_ids": [item["sequence_id"] for item in items],
        "latitudes": [item["latitude"] for item in items],
        "longitudes": [item["longitude"] for item in items],
        "observed_at": [item["observed_at"] for item in items],
    }
