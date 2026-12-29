from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def gather(crop: str) -> tuple[list[dict], list[str]]:
    crop_dir = ROOT / "data/health_images" / crop
    if not crop_dir.is_dir():
        raise SystemExit(f"No prepared health images for {crop}: {crop_dir}")
    manifest_path = ROOT / "data/crop_health_manifest.csv"
    if crop == "Soybean" and not manifest_path.is_file():
        manifest_path = ROOT / "data/soybean_health_manifest.csv"
    rows = []
    if manifest_path.is_file():
        table = pd.read_csv(manifest_path, dtype=str).fillna("")
        table = table[table["crop"] == crop] if "crop" in table.columns else table.iloc[0:0]
        for row in table.to_dict("records"):
            path = ROOT / row["image_path"]
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                rows.append({"path": path, "label": row["label"], "evaluation_split": row.get("evaluation_split", "")})
    else:
        for class_dir in sorted(p for p in crop_dir.iterdir() if p.is_dir()):
            for path in sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES):
                rows.append({"path": path, "label": class_dir.name, "evaluation_split": ""})
    classes = sorted({row["label"] for row in rows})
    if len(classes) < 2:
        raise SystemExit(f"{crop}: need at least two source-label folders; found {classes}")
    return rows, classes


def split_indices(labels: np.ndarray, seed: int, supplied: list[str] | None = None) -> dict[str, np.ndarray]:
    if supplied and len(supplied) == len(labels) and set(supplied) <= {"train", "validation", "test"}:
        result = {name: np.asarray([i for i, value in enumerate(supplied) if value == name], dtype=np.int64)
                  for name in ("train", "validation", "test")}
        if all(len(result[name]) > 0 for name in result):
            for name, indices in result.items():
                present = set(labels[indices])
                if present != set(labels):
                    raise SystemExit(f"The supplied {name} split for this crop lacks at least one class.")
            return result
    indices = np.arange(len(labels))
    try:
        train_val, test = train_test_split(indices, test_size=0.15, random_state=seed, stratify=labels)
        train, val = train_test_split(train_val, test_size=0.1765, random_state=seed, stratify=labels[train_val])
    except ValueError as exc:
        raise SystemExit(f"Cannot make a stratified 70/15/15 split for this dataset: {exc}") from exc
    return {"train": train, "validation": val, "test": test}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a crop-specific leaf-health CNN using real labeled image folders.")
    parser.add_argument("--crop", required=True, help="Folder name under data/health_images (for example Cotton).")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    rows, classes = gather(args.crop)
    class_index = {name: index for index, name in enumerate(classes)}
    healthy_class_present = any("healthy" in name.lower() or "control" in name.lower() for name in classes)
    general_health_coverage = healthy_class_present
    labels = np.asarray([class_index[row["label"]] for row in rows], dtype=np.int64)
    supplied_splits = [row.get("evaluation_split", "") for row in rows]
    splits = split_indices(labels, args.seed, supplied_splits)
    if args.crop == "Groundnut":
        split_method = "Publisher-provided train/test folders preserved; validation carved stratified from publisher training images. No field IDs are available for farm-level grouping."
    elif args.crop == "Wheat":
        split_method = "Publisher-provided train/validation/test folders preserved. No verified field IDs are available for farm-level grouping."
    elif args.crop == "Soybean":
        split_method = "Existing stratified random image split preserved; source provides no verified field IDs for farm-level grouping."
    else:
        split_method = "Exact duplicate content removed, then stratified random image split at approximately 70/15/15; no verified field IDs for farm-level grouping."
    print(f"{args.crop}: {len(rows):,} images, {len(classes)} source classes", flush=True)
    print("Class counts:", dict(Counter(row["label"] for row in rows)), flush=True)
    print("Split counts:", {name: len(ix) for name, ix in splits.items()}, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.to(device)
    model.eval()
    transform = transforms.Compose([
        transforms.Resize(192), transforms.CenterCrop(160), transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    features = torch.empty((len(rows), 512), dtype=torch.float32)
    print(f"Encoding images on {device}; this uses a frozen pretrained ResNet-18 feature extractor.", flush=True)
    with torch.inference_mode():
        for start in range(0, len(rows), 24):
            tensors = []
            for row in rows[start : start + 24]:
                try:
                    with Image.open(row["path"]) as image:
                        tensors.append(transform(image.convert("RGB")))
                except Exception as exc:
                    raise SystemExit(f"Could not decode image {row['path']}: {exc}") from exc
            batch = torch.stack(tensors).to(device)
            encoded = model.avgpool(model.layer4(model.layer3(model.layer2(model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(batch)))))))))
            features[start : start + len(tensors)] = torch.flatten(encoded, 1).cpu()
            completed = min(start + len(tensors), len(rows))
            if completed % 480 < len(tensors) or completed == len(rows):
                print(f"Encoded {completed:,}/{len(rows):,}", flush=True)

    y = torch.tensor(labels, dtype=torch.long)
    train_x, train_y = features[splits["train"]], y[splits["train"]]
    val_x, val_y = features[splits["validation"]], y[splits["validation"]]
    test_x, test_y = features[splits["test"]], y[splits["test"]]
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=2e-3, weight_decay=1e-3)
    counts = np.bincount(labels[splits["train"]], minlength=len(classes))
    weights_tensor = counts.sum() / np.maximum(counts, 1)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights_tensor / weights_tensor.mean(), dtype=torch.float32, device=device))

    model_dir, output_dir = ROOT / "models", ROOT / "outputs"
    model_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    slug = args.crop.lower().replace(" ", "_").replace("(", "").replace(")", "")
    model_path = model_dir / f"{slug}_health_cnn.pt"
    report_path = output_dir / f"{slug}_health_evaluation.json"
    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.eval()
        permutation = torch.randperm(len(train_x))
        total_loss, total_correct, seen = 0.0, 0, 0
        for batch_indices in permutation.split(64):
            xb, yb = train_x[batch_indices].to(device), train_y[batch_indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.fc(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(yb)
            total_correct += int((logits.argmax(1) == yb).sum())
            seen += len(yb)
        with torch.inference_mode():
            val_pred = model.fc(val_x.to(device)).argmax(1).cpu().numpy()
        val_accuracy = float(accuracy_score(val_y.numpy(), val_pred))
        history.append({"epoch": epoch, "train_loss": total_loss / max(seen, 1),
                        "train_accuracy": total_correct / max(seen, 1), "validation_accuracy": val_accuracy})
        print(f"Epoch {epoch}/{args.epochs}: train={total_correct/max(seen,1):.1%}; validation={val_accuracy:.1%}", flush=True)
        if val_accuracy > best:
            best = val_accuracy
            torch.save({
                "state_dict": model.state_dict(), "classes": classes, "input_size": 160,
                "model_name": f"{args.crop} crop-health image classifier",
                "health_scope": (f"{args.crop} disease-only specialist; healthy plants are not represented"
                                 if args.crop == "Sorghum" and not healthy_class_present
                                 else f"{args.crop} leaf-image source categories only; not a field severity estimate"),
                "healthy_class_present": healthy_class_present,
                "general_health_coverage": general_health_coverage,
                "evaluation_split": split_method,
                "source_note": "See outputs/*_health_evaluation.json and data/HEALTH_DATASET_RESEARCH.md for source provenance and license.",
            }, model_path)

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    with torch.inference_mode():
        test_logits = model.fc(test_x.to(device))
        test_pred = test_logits.argmax(1).cpu().numpy()
    truth = test_y.numpy()
    report = {
        "crop": args.crop, "model": f"{args.crop} crop-health image classifier", "classes": classes,
        "test_accuracy": float(accuracy_score(truth, test_pred)), "test_images": len(splits["test"]),
        "healthy_class_present": healthy_class_present,
        "general_health_coverage": general_health_coverage,
        "majority_class_baseline": float(np.bincount(truth, minlength=len(classes)).max() / len(splits["test"])),
        "split_method": split_method,
        "class_counts": dict(Counter(row["label"] for row in rows)),
        "confusion_matrix": confusion_matrix(truth, test_pred, labels=list(range(len(classes)))).tolist(),
        "classification_report": classification_report(truth, test_pred, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0),
        "history": history, "model_path": model_path.relative_to(ROOT).as_posix(),
        "limitations": [
            "This crop-health model uses source-labeled leaf photographs, not aerial/UAV imagery unless the selected dataset provenance explicitly states otherwise.",
            "Class names preserve the source conditions; the model does not estimate severity or provide a calibrated disease probability.",
            "Random image holdout can overstate transfer to new farms, varieties, cameras, lighting, and crop stages.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Held-out accuracy: {report['test_accuracy']:.1%} vs majority baseline {report['majority_class_baseline']:.1%}", flush=True)
    print(f"Saved {model_path} and {report_path}", flush=True)


if __name__ == "__main__":
    main()
