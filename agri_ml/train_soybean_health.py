from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data/health_images/Soybean"
MODEL_PATH = ROOT / "models/soybean_health_cnn.pt"
REPORT_PATH = ROOT / "outputs/soybean_health_evaluation.json"
CLASSES = ["Healthy", "Mosaic disease", "Rust disease", "Pest attack"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    rows = []
    for class_index, name in enumerate(CLASSES):
        folder = DATA_ROOT / name
        paths = sorted(path for path in folder.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        if not paths:
            raise SystemExit(f"No extracted images found for {name}: {folder}")
        rows.extend((path, class_index) for path in paths)
    y = np.array([label for _, label in rows])
    indices = np.arange(len(rows))
    trainval, test = train_test_split(indices, test_size=0.15, random_state=42, stratify=y)
    train, val = train_test_split(trainval, test_size=0.1765, random_state=42, stratify=y[trainval])
    splits = {"train": train.tolist(), "val": val.tolist(), "test": test.tolist()}
    manifest_path = ROOT / "data/soybean_health_manifest.csv"
    if manifest_path.is_file():
        import pandas as pd
        manifest = pd.read_csv(manifest_path)
        split_by_path = {rows[index][0].relative_to(ROOT).as_posix(): split_name
                         for split_name, selected in splits.items() for index in selected}
        manifest["evaluation_split"] = manifest["image_path"].map(split_by_path).fillna("not_used")
        manifest["split_limitation"] = "stratified random image split; no verified field IDs"
        manifest.to_csv(manifest_path, index=False)
    print("Images by class:", {name: int((y == index).sum()) for index, name in enumerate(CLASSES)}, flush=True)
    print("Split counts:", {key: len(value) for key, value in splits.items()}, flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    # Keep the frozen generic image encoder fixed and train only the health head.
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    model.to(device).eval()
    model.fc.train()
    transform = transforms.Compose([transforms.Resize(192), transforms.CenterCrop(160), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    paths = [str(path) for path, _ in rows]
    features = torch.empty(len(rows), 512)
    labels = torch.tensor(y, dtype=torch.long)
    print(f"Encoding {len(rows):,} UAV images on {device}", flush=True)
    with torch.inference_mode():
        for start in range(0, len(rows), 24):
            batch = []
            for index in range(start, min(start + 24, len(rows))):
                with Image.open(rows[index][0]) as image:
                    batch.append(transform(image.convert("RGB")))
            encoded = model.avgpool(model.layer4(model.layer3(model.layer2(model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(torch.stack(batch).to(device))))))))))
            features[start:start + len(batch)] = torch.flatten(encoded, 1).cpu()
            if start % 480 < 24 or start + 24 >= len(rows):
                print(f"Encoded {min(start + 24, len(rows)):,}/{len(rows):,}", flush=True)

    train_x, train_y = features[train], labels[train]
    val_x, val_y = features[val], labels[val]
    test_x, test_y = features[test], labels[test]
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=2e-3, weight_decay=1e-3)
    counts = np.bincount(y[train], minlength=len(CLASSES))
    class_weights = counts.sum() / np.maximum(counts, 1)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights / class_weights.mean(), dtype=torch.float32, device=device))
    best, history = -1.0, []
    MODEL_PATH.parent.mkdir(exist_ok=True)
    for epoch in range(1, 31):
        model.eval()
        permutation = torch.randperm(len(train_x))
        train_correct = total_loss = seen = 0
        for batch_ix in permutation.split(32):
            x, target = train_x[batch_ix].to(device), train_y[batch_ix].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.fc(x)
            loss = loss_fn(logits, target)
            loss.backward()
            optimizer.step()
            train_correct += int((logits.argmax(1) == target).sum())
            total_loss += float(loss.detach()) * len(target)
            seen += len(target)
        model.eval()
        with torch.inference_mode():
            val_pred = model.fc(val_x.to(device)).argmax(1).cpu().numpy()
        val_accuracy = accuracy_score(val_y.numpy(), val_pred)
        history.append({"epoch": epoch, "train_loss": total_loss / max(seen, 1),
                        "train_accuracy": train_correct / max(seen, 1), "validation_accuracy": val_accuracy})
        print(f"Epoch {epoch}/30: train={train_correct/max(seen,1):.1%}; validation={val_accuracy:.1%}", flush=True)
        if val_accuracy > best:
            best = val_accuracy
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "input_size": 160,
                        "model_name": "MH-SoyaHealthVision UAV health categories",
                        "source_dataset": "MH-SoyaHealthVision, Maharashtra, India; UAV subset only",
                        "source_doi": "10.17632/hkbgh5s3b7.1", "license": "CC BY 4.0",
                        "evaluation_split": "stratified random image split; source has no verified field IDs for grouping",
                        "health_scope": "Soybean only; Healthy, Mosaic disease, Rust disease, Pest attack"}, MODEL_PATH)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True)["state_dict"])
    model.eval()
    with torch.inference_mode():
        test_logits = model.fc(test_x.to(device))
        test_pred = test_logits.argmax(1).cpu().numpy()
    result = {
        "model": "MH-SoyaHealthVision UAV health categories", "classes": CLASSES,
        "test_accuracy": float(accuracy_score(test_y.numpy(), test_pred)), "test_images": len(test),
        "majority_class_baseline": float(np.bincount(test_y.numpy(), minlength=len(CLASSES)).max() / len(test)),
        "split_method": "Stratified random image split; field-safe splitting is unavailable because verified field IDs are not supplied in the downloaded folder structure.",
        "source_dataset": "MH-SoyaHealthVision UAV subset, Maharashtra, India",
        "source_doi": "10.17632/hkbgh5s3b7.1", "license": "CC BY 4.0",
        "confusion_matrix": confusion_matrix(test_y.numpy(), test_pred, labels=list(range(len(CLASSES)))).tolist(),
        "classification_report": classification_report(test_y.numpy(), test_pred, labels=list(range(len(CLASSES))), target_names=CLASSES, output_dict=True, zero_division=0),
        "history": history,
        "limitations": [
            "Soybean only; this model cannot classify health for the other seven project crops.",
            "The source combines UAV imagery from Maharashtra, India, but image-level folder labels do not include field/date IDs for a field-safe holdout.",
            "Model classes follow source folders (healthy, mosaic, rust, pest). This classifier does not estimate disease severity.",
            "Evaluation is a stratified random image split and can overstate generalization if images from the same flight or field appear in both partitions.",
        ],
    }
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Holdout accuracy: {result['test_accuracy']:.1%} ({len(test)} images)", flush=True)
    print(f"Saved {MODEL_PATH}", flush=True)
    print(f"Saved {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()


