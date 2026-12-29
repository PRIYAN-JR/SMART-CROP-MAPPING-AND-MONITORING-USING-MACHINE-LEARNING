from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from agri_ml.segmentation import CLASS_NAMES, MaizeWeedUNet, WeedsGaloreBinaryDataset

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "segmentation" / "weedsgalore" / "weedsgalore-dataset"
MODEL_PATH = ROOT / "models" / "weedsgalore_rgb_unet.pt"
HISTORY_PATH = ROOT / "outputs" / "weed_segmentation_history.csv"
EVALUATION_PATH = ROOT / "outputs" / "weed_segmentation_evaluation.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))


def class_weights(dataset: WeedsGaloreBinaryDataset) -> torch.Tensor:
    counts = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    for sample_id in dataset.ids:
        mask_path = DATASET / sample_id[:10] / "semantics" / f"{sample_id}.png"
        source = np.asarray(Image.open(mask_path).convert("L"))
        mapped = np.where(source == 0, 0, np.where(source == 1, 1, 2))
        counts += np.bincount(mapped.ravel(), minlength=len(CLASS_NAMES))
    # Balance rare crop/weed pixels against the large background area.
    weights = 1.0 / np.maximum(counts, 1)
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def confusion_matrix(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions = logits.argmax(dim=1).cpu().numpy().ravel()
            targets = labels.numpy().ravel()
            matrix += np.bincount(
                len(CLASS_NAMES) * targets + predictions,
                minlength=len(CLASS_NAMES) ** 2,
            ).reshape(len(CLASS_NAMES), len(CLASS_NAMES))
    return matrix


def metrics_from_confusion(matrix: np.ndarray) -> dict:
    true_positive = np.diag(matrix).astype(np.float64)
    union = matrix.sum(axis=0) + matrix.sum(axis=1) - true_positive
    iou = np.divide(true_positive, union, out=np.full_like(true_positive, np.nan), where=union > 0)
    total = matrix.sum()
    return {
        "pixel_accuracy": float(true_positive.sum() / total) if total else float("nan"),
        "foreground_mean_iou": float(np.nanmean(iou[1:])) if np.isfinite(iou[1:]).any() else float("nan"),
        "class_iou": {name: (float(value) if np.isfinite(value) else None) for name, value in zip(CLASS_NAMES, iou)},
        "confusion_matrix_rows_true_cols_predicted": matrix.tolist(),
    }


def run(epochs: int, batch_size: int, image_size: int, learning_rate: float, seed: int) -> None:
    if not DATASET.is_dir():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = WeedsGaloreBinaryDataset(DATASET, "train", image_size, augment=True)
    val_data = WeedsGaloreBinaryDataset(DATASET, "val", image_size, augment=False)
    test_data = WeedsGaloreBinaryDataset(DATASET, "test", image_size, augment=False)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=0)

    model = MaizeWeedUNet(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_data).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    best_score = -1.0
    history: list[dict] = []
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}; samples: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}", flush=True)
    print("Input: RGB only; target: background / maize / all weeds. Using dataset-provided train/val/test splits.", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            cross_entropy = criterion(logits, masks)
            probabilities = torch.softmax(logits, dim=1)
            one_hot = F.one_hot(masks, num_classes=len(CLASS_NAMES)).permute(0, 3, 1, 2).float()
            intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
            denominator = probabilities.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
            dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
            loss = cross_entropy + 0.5 * (1.0 - dice[1:].mean())
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach().item())
        val_metrics = metrics_from_confusion(confusion_matrix(model, val_loader, device))
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, len(train_loader)),
            "val_pixel_accuracy": val_metrics["pixel_accuracy"],
            "val_foreground_mean_iou": val_metrics["foreground_mean_iou"],
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        score = val_metrics["foreground_mean_iou"]
        if np.isfinite(score) and score > best_score:
            best_score = score
            torch.save(
                {
                    "state_dict": model.cpu().state_dict(),
                    "image_size": image_size,
                    "class_names": CLASS_NAMES,
                    "input_bands": ["R", "G", "B"],
                    "encoder": "ResNet18 ImageNet pretrained backbone, fine-tuned here",
                    "source_dataset": "WeedsGalore",
                    "task": "semantic segmentation: background, maize, weeds",
                    "best_epoch": epoch,
                    "validation_foreground_mean_iou": float(score),
                },
                MODEL_PATH,
            )
            model.to(device)

    pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    test_metrics = metrics_from_confusion(confusion_matrix(model, test_loader, device))
    test_metrics.update(
        {
            "dataset": "WeedsGalore",
            "task": "RGB semantic segmentation (background / maize / weeds)",
            "evaluation_split": "official source-provided test split",
            "sample_counts": {"train": len(train_data), "validation": len(val_data), "test": len(test_data)},
            "best_epoch": checkpoint["best_epoch"],
            "best_validation_foreground_mean_iou": checkpoint["validation_foreground_mean_iou"],
            "input_size": image_size,
            "seed": seed,
            "device": str(device),
            "model_file": str(MODEL_PATH.relative_to(ROOT)),
            "warning": "This is a single-field benchmark segmentation result, not four-crop classification or field-independent generalization.",
        }
    )
    EVALUATION_PATH.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print("TEST", json.dumps(test_metrics), flush=True)
    print(f"Saved model: {MODEL_PATH}", flush=True)
    print(f"Saved evaluation: {EVALUATION_PATH}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an RGB maize/weed segmenter on WeedsGalore.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.epochs, args.batch_size, args.image_size, args.learning_rate, args.seed)


if __name__ == "__main__":
    main()




