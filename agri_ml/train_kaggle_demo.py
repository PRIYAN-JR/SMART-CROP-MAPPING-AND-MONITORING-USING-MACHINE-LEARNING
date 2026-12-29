from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights

from agri_ml.model import CropCNNLSTM


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "kaggle_crop_images" / "crop_images"
MANIFEST_PATH = PROJECT_ROOT / "data" / "kaggle_demo_manifest.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "kaggle_crop_demo_cnn_lstm.pt"
METRICS_PATH = PROJECT_ROOT / "outputs" / "kaggle_crop_demo_evaluation.json"
REPORT_PATH = PROJECT_ROOT / "outputs" / "kaggle_crop_demo_report.md"
DATASET_URL = "https://www.kaggle.com/datasets/aman2000jaiswal/agriculture-crop-images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {"maize": "Maize", "rice": "Rice", "wheat": "Wheat", "sugarcane": "Sugarcane"}
PULSE_SOURCE_NAME = "Common Bean RGB Imagery Dataset"


class KaggleCropImages(Dataset):
    def __init__(self, rows: pd.DataFrame, class_to_index: dict[str, int], training: bool):
        self.rows = rows.reset_index(drop=True)
        self.class_to_index = class_to_index
        if training:
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows.iloc[index]
        with Image.open(PROJECT_ROOT / row["image_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.class_to_index[row["label"]]


def collect_samples(seed: int) -> pd.DataFrame:
    if not DATASET_ROOT.is_dir():
        raise SystemExit(f"Kaggle image folders not found: {DATASET_ROOT}")
    rows = []
    for source_class, display_class in CLASS_NAMES.items():
        folder = DATASET_ROOT / source_class
        paths = sorted(p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not paths:
            raise SystemExit(f"No original images found for class {source_class!r} in {folder}")
        for path in paths:
            rows.append({
                "image_path": path.relative_to(PROJECT_ROOT).as_posix(),
                "label": display_class,
                "original_label": source_class,
                "source_dataset": "Kaggle Agriculture crop images",
                "source_country": "",
                "source_url": DATASET_URL,
                "source_image_id": path.stem,
                "license": "Other (specified in Kaggle dataset description)",
                "split": "",
                "sequence_id": path.stem,
                "field_group_id": "",
                "observed_at": "",
                "sequence_steps": 1,
                "sequence_note": "single image; no temporal observations provided",
            })
    source_manifest = PROJECT_ROOT / "data" / "manifest.csv"
    if not source_manifest.is_file():
        raise SystemExit(f"Existing UAV crop manifest not found: {source_manifest}")
    pulse_rows = pd.read_csv(source_manifest, keep_default_na=False)
    pulse_rows = pulse_rows[
        (pulse_rows["source_dataset"] == PULSE_SOURCE_NAME)
        & (pulse_rows["label"] == "Pulses")
    ].copy()
    pulse_rows = pulse_rows[pulse_rows["image_path"].map(lambda path: (PROJECT_ROOT / path).is_file())]
    # Keep one genuine Common Bean UAV image per plot. The plot groups then stay
    # disjoint when the stratified split is created below.
    plots = pulse_rows.drop_duplicates("field_group_id")["field_group_id"].dropna()
    selected_plots = plots.sample(n=min(41, len(plots)), random_state=seed).tolist()
    for plot_id in selected_plots:
        row = pulse_rows[pulse_rows["field_group_id"] == plot_id].sort_values(["observed_at", "image_path"]).iloc[0]
        rows.append({
            "image_path": row["image_path"],
            "label": "Pulses",
            "original_label": row["original_label"],
            "source_dataset": PULSE_SOURCE_NAME,
            "source_country": "Colombia",
            "source_url": "https://zenodo.org/records/20544633",
            "source_image_id": row["source_image_id"],
            "license": "CC BY 4.0",
            "split": "",
            "sequence_id": row["sequence_id"],
            "field_group_id": plot_id,
            "observed_at": row["observed_at"],
            "sequence_steps": 1,
            "sequence_note": "one real observation per plot; no temporal sequence used in this demo",
        })
    return pd.DataFrame(rows)


def make_splits(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = frame.copy()
    out["split"] = ""
    # Keep repeated observations from known UAV plots together; Kaggle classes have no field IDs.
    rng = np.random.default_rng(seed)
    for label, rows in out.groupby("label"):
        grouped = rows[rows["field_group_id"].fillna("").astype(str).str.strip().ne("")]
        ungrouped = rows.drop(index=grouped.index)
        if not grouped.empty:
            groups = np.array(sorted(grouped["field_group_id"].astype(str).unique()))
            rng.shuffle(groups)
            n = len(groups)
            n_train = max(1, int(round(n * .70)))
            n_val = max(1, int(round(n * .15))) if n >= 7 else 0
            train_groups = set(groups[:n_train])
            val_groups = set(groups[n_train:n_train+n_val])
            test_groups = set(groups[n_train+n_val:])
            out.loc[grouped[grouped.field_group_id.astype(str).isin(train_groups)].index, "split"] = "train"
            out.loc[grouped[grouped.field_group_id.astype(str).isin(val_groups)].index, "split"] = "val"
            out.loc[grouped[grouped.field_group_id.astype(str).isin(test_groups)].index, "split"] = "test"
        if not ungrouped.empty:
            ix = ungrouped.index.to_numpy().copy()
            rng.shuffle(ix)
            n_train = max(1, int(round(len(ix) * .70)))
            n_val = max(1, int(round(len(ix) * .15))) if len(ix) >= 7 else 0
            out.loc[ix[:n_train], "split"] = "train"
            out.loc[ix[n_train:n_train+n_val], "split"] = "val"
            out.loc[ix[n_train+n_val:], "split"] = "test"
    if (out.split == "").any():
        raise ValueError("A crop sample was not assigned to a split")
    return out.sort_values(["label", "image_path"]).reset_index(drop=True)


def sequence_batch(images: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    # Each Kaggle image is treated as a one-frame sequence; no dates are fabricated.
    images = images.to(device).unsqueeze(1)
    lengths = torch.ones(images.shape[0], dtype=torch.long)
    return images, lengths


def run_epoch(model, loader, optimizer, loss_fn, device, training: bool) -> tuple[float, float]:
    model.train(training)
    model.cnn.eval()  # frozen ImageNet encoder; train the LSTM head on this small demo set
    loss_total = correct = count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            sequence, lengths = sequence_batch(images, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(sequence, lengths)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_total += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
    return loss_total / max(count, 1), correct / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small Kaggle crop-image demo CNN-LSTM.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="Do not load ImageNet ResNet18 weights.")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    frame = make_splits(collect_samples(args.seed), args.seed)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(MANIFEST_PATH, index=False)
    classes = sorted(frame["label"].unique().tolist())
    class_to_index = {name: i for i, name in enumerate(classes)}
    loaders = {}
    split_counts = {}
    for split in ("train", "val", "test"):
        subset = frame[frame["split"] == split]
        dataset = KaggleCropImages(subset, class_to_index, training=(split == "train"))
        loaders[split] = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=0,
        )
        split_counts[split] = subset["label"].value_counts().reindex(classes, fill_value=0).to_dict()

    weights = ResNet18_Weights.DEFAULT if not args.no_pretrained else None
    model = CropCNNLSTM(len(classes), pretrained=False)
    if weights is not None:
        # Use official torchvision weights for reproducible transfer learning.
        from torchvision.models import resnet18
        backbone = resnet18(weights=weights)
        backbone.fc = nn.Identity()
        model.cnn.load_state_dict(backbone.state_dict())
    for parameter in model.cnn.parameters():
        parameter.requires_grad = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        list(model.lstm.parameters()) + list(model.classifier.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )
    loss_fn = nn.CrossEntropyLoss()
    best_val_accuracy = -1.0
    history = []
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Classes: {classes}; device: {device}; split counts: {split_counts}")
    print("Input note: each image is a one-frame sequence; this run does not learn temporal change.")
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(model, loaders["train"], optimizer, loss_fn, device, True)
        val_loss, val_accuracy = run_epoch(model, loaders["val"], optimizer, loss_fn, device, False)
        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
        }
        history.append(metrics)
        print(
            f"Epoch {epoch}/{args.epochs} | train loss {train_loss:.4f} | train acc {train_accuracy:.1%}"
            f" | val loss {val_loss:.4f} | val acc {val_accuracy:.1%}"
        )
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save({
                "state_dict": model.state_dict(),
                "classes": classes,
                "sequence_length": 1,
                "dataset_scope": "mixed-source semester demonstration; not UAV validated",
                "dataset_name": "Kaggle Agriculture crop images",
                "dataset_url": DATASET_URL,
                "demo_only": True,
                "temporal_learning": False,
                "uav_verified": False,
            }, MODEL_PATH)

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loaders["test"]:
            sequence, lengths = sequence_batch(images, device)
            prediction = model(sequence, lengths).argmax(dim=1).cpu()
            y_true.extend(labels.tolist())
            y_pred.extend(prediction.tolist())
    report = classification_report(y_true, y_pred, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
    summary = {
        "project_scope": "semester demonstration only",
        "dataset_name": "Kaggle Agriculture crop images plus Common Bean and HTP-Soy UAV images",
        "dataset_url": DATASET_URL,
        "downloaded_archive_bytes": 59_700_000,
        "extracted_download_bytes": 62_886_719,
        "license_as_listed": {"Kaggle dataset": "Other (specified in Kaggle dataset description)", "Common Bean UAV dataset": "CC BY 4.0", "HTP-Soy": "CC0 1.0"},
        "imagery_viewpoint": "Kaggle classes have mixed aerial-to-ground views with UAV origin unverified; Pulses class uses real Common Bean UAV RGB plot images",
        "classes": classes,
        "excluded_dataset_classes": [],
        "unsupported_target_classes": [],
        "split_counts": split_counts,
        "split_method": "crop-stratified random image split for Kaggle classes without field IDs; known UAV plot groups stay entirely within one split",
        "sequence_length": 1,
        "temporal_learning": False,
        "uav_validated": False,
        "test_accuracy": accuracy_score(y_true, y_pred),
        "test_confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist(),
        "test_classification_report": report,
        "history": history,
        "device": str(device),
        "pretrained_resnet18": weights is not None,
        "model_path": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "manifest_path": str(MANIFEST_PATH.relative_to(PROJECT_ROOT)),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_lines = [
        "# Kaggle crop-image semester demo report",
        "",
        f"Dataset: [Agriculture crop images on Kaggle]({DATASET_URL})",
        "",
        "## Experiment",
        "",
        "- Active classes: Maize, Pulses, Rice, Sugarcane, and Wheat. Pulses uses real UAV RGB images.",
        "- Kaggle images: original class folders only; augmented copies were excluded. One real Common Bean image per distinct plot was added for Pulses.",
        "- Split: random split for Kaggle images without field IDs; known UAV plot groups remain disjoint across splits.",
        "- Architecture: frozen ImageNet ResNet18 image encoder plus LSTM classifier.",
        "- Sequence length: one image. No dates or repeat-field sequences are present, so temporal learning was not measured.",
        "- Viewpoint: Kaggle images have mixed views and unverified UAV origin. Pulses uses a separately verified UAV source; cross-source accuracy is not a UAV-field benchmark.",
        "- Sources/licenses: Kaggle lists `Other (specified in description)`; Common Bean is CC BY 4.0 and HTP-Soy is CC0. Review Kaggle terms before redistributing images.",
        "",
        "## Results",
        "",
        f"- Held-out image accuracy: **{summary['test_accuracy']:.1%}** ({sum(sum(d.values()) for d in [split_counts['test']])} images).",
        "- The held-out sample is small, cross-source and not field-independent for Kaggle images; the score demonstrates the interface, not reliable deployment performance.",
        "",
        "| Class | Precision | Recall | F1 | Test images |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in classes:
        item = report[name]
        report_lines.append(
            f"| {name} | {item['precision']:.1%} | {item['recall']:.1%} | {item['f1-score']:.1%} | {int(item['support'])} |"
        )
    report_lines.extend([
        "",
        "## Limits",
        "",
        "This is a semester-review prototype combining mixed-view Kaggle Rice/Wheat/Maize images with Common Bean UAV Pulses images. It is not a consistently UAV-captured dataset and is not evidence of temporal monitoring. The single-image upload workflow does not link repeated dates. Do not treat the score as field-independent or deployment performance.",
        "",
    ])
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Test accuracy: {summary['test_accuracy']:.1%}")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved evaluation to {METRICS_PATH}")
    print(f"Saved report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
