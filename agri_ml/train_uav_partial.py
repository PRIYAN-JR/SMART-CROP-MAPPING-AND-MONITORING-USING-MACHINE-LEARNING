from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from agri_ml.model import CropCNNLSTM

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.csv"
MODEL_PATH = ROOT / "models" / "uav_rice_pulses_cnn_lstm.pt"
REPORT_PATH = ROOT / "outputs" / "uav_rice_pulses_evaluation.json"
CLASSES = ["Pulses", "Rice"]
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)


def assign_splits(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Hold every bean plot in one split; rice has no source field IDs."""
    frame = frame.copy()
    frame["split"] = ""
    bean = frame[frame.label == "Pulses"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, hold_idx = next(splitter.split(bean, groups=bean.field_group_id))
    train_groups = set(bean.iloc[train_idx].field_group_id)
    hold_groups = set(bean.iloc[hold_idx].field_group_id)
    val_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed).split(
        bean[bean.field_group_id.isin(hold_groups)],
        groups=bean[bean.field_group_id.isin(hold_groups)].field_group_id,
    ))
    hold_frame = bean[bean.field_group_id.isin(hold_groups)]
    val_groups = set(hold_frame.iloc[val_idx].field_group_id)
    test_groups = set(hold_frame.iloc[test_idx].field_group_id)
    frame.loc[frame.field_group_id.isin(train_groups), "split"] = "train"
    frame.loc[frame.field_group_id.isin(val_groups), "split"] = "val"
    frame.loc[frame.field_group_id.isin(test_groups), "split"] = "test"

    # RiGaD does not provide field IDs. Its independently named source images
    # are split at image level, so the evaluation is not field-independent.
    rice = frame[frame.label == "Rice"]
    train_rows, hold_rows = train_test_split(
        rice, test_size=0.30, random_state=seed, stratify=rice.original_label
    )
    val_rows, test_rows = train_test_split(
        hold_rows, test_size=0.50, random_state=seed, stratify=hold_rows.original_label
    )
    frame.loc[train_rows.index, "split"] = "train"
    frame.loc[val_rows.index, "split"] = "val"
    frame.loc[test_rows.index, "split"] = "test"
    return frame


class UAVSequences(Dataset):
    def __init__(self, rows: pd.DataFrame, split: str, features: dict[str, torch.Tensor]):
        selected = rows[rows.split == split]
        self.groups = []
        for seq_id, observations in selected.groupby("sequence_id", dropna=False, sort=True):
            observations = observations.sort_values("observed_at", na_position="last")
            if pd.isna(seq_id):
                seq_id = str(observations.iloc[0].source_image_id)
            paths = [str(p) for p in observations.image_path]
            self.groups.append({"sequence_id": str(seq_id), "paths": paths,
                                "label": CLASSES.index(str(observations.iloc[0].label)),
                                "field_group_id": str(observations.iloc[0].field_group_id or "")})
        self.features = features

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        item = self.groups[index]
        features = [self.features[path] for path in item["paths"]]
        return features, item["label"], item["sequence_id"]


def collate(batch):
    lengths = torch.tensor([len(item[0]) for item in batch], dtype=torch.long)
    images = torch.zeros(len(batch), int(lengths.max()), 512)
    for i, (sequence, _, _) in enumerate(batch):
            images[i, :len(sequence)] = torch.stack(sequence)
    return images, lengths, torch.tensor([item[1] for item in batch]), [item[2] for item in batch]


def evaluate(model, loader, device):
    model.eval()
    truth, pred, ids = [], [], []
    with torch.no_grad():
        for images, lengths, labels, sequence_ids in loader:
            logits = model(images.to(device), lengths, encoded=True)
            truth.extend(labels.tolist())
            pred.extend(logits.argmax(1).cpu().tolist())
            ids.extend(sequence_ids)
    return truth, pred, ids


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train a genuine UAV Rice/Pulses CNN-LSTM.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    frame = pd.read_csv(MANIFEST)
    frame = frame[frame.label.isin(CLASSES)].copy()
    frame["sequence_id"] = frame["field_group_id"]
    # Rice has no repeated tile/date identity; keep each image as a one-frame sample.
    rice_mask = frame.label == "Rice"
    frame.loc[rice_mask, "sequence_id"] = frame.loc[rice_mask, "source_image_id"]
    frame = assign_splits(frame, args.seed)
    frame.to_csv(ROOT / "data" / "uav_rice_pulses_manifest.csv", index=False)

    model = CropCNNLSTM(len(CLASSES), pretrained=False)
    # Reuse the already downloaded, publicly available ImageNet-initialized CNN.
    demo_path = ROOT / "models" / "kaggle_crop_demo_cnn_lstm.pt"
    if demo_path.is_file():
        demo = torch.load(demo_path, map_location="cpu", weights_only=True)
        cnn = {key.removeprefix("cnn."): value for key, value in demo["state_dict"].items() if key.startswith("cnn.")}
        model.cnn.load_state_dict(cnn)
    for parameter in model.cnn.parameters():
        parameter.requires_grad = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])
    unique_paths = frame.image_path.drop_duplicates().tolist()
    features: dict[str, torch.Tensor] = {}
    model.cnn.eval()
    print(f"Encoding {len(unique_paths):,} unique UAV images once on {device}...", flush=True)
    with torch.no_grad():
        for start in range(0, len(unique_paths), 16):
            paths = unique_paths[start:start + 16]
            tensors = []
            for relative in paths:
                path = ROOT / str(relative)
                with Image.open(path) as image:
                    tensors.append(transform(image.convert("RGB")))
            encoded = model.cnn(torch.stack(tensors).to(device)).cpu()
            features.update({str(path): encoded[i] for i, path in enumerate(paths)})
            done = min(start + len(paths), len(unique_paths))
            if done % 512 < 16 or done == len(unique_paths):
                print(f"Encoded {done:,}/{len(unique_paths):,}", flush=True)

    datasets = {split: UAVSequences(frame, split, features) for split in ("train", "val", "test")}
    if any(not len(ds) for ds in datasets.values()):
        raise SystemExit(f"Empty split: { {k: len(v) for k,v in datasets.items()} }")
    loaders = {split: DataLoader(ds, batch_size=args.batch_size, shuffle=split == "train", num_workers=0, collate_fn=collate)
               for split, ds in datasets.items()}

    optimizer = torch.optim.AdamW(list(model.lstm.parameters()) + list(model.classifier.parameters()), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    best_val = -1
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train(); model.cnn.eval()
        total_loss = correct = count = 0
        for images, lengths, labels, _ in loaders["train"]:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images, lengths, encoded=True)
            loss = loss_fn(logits, labels); loss.backward(); optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item(); count += len(labels)
        val_y, val_p, _ = evaluate(model, loaders["val"], device)
        val_acc = accuracy_score(val_y, val_p)
        history.append({"epoch": epoch, "train_loss": total_loss / max(count, 1),
                        "train_accuracy": correct / max(count, 1), "validation_accuracy": val_acc})
        print(f"Epoch {epoch}/{args.epochs} train={correct/max(count,1):.1%} val={val_acc:.1%}", flush=True)
        if val_acc > best_val:
            best_val = val_acc
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES,
                        "sequence_mode": "real plot-date series for Common Bean; one-frame RiGaD rice samples",
                        "model_name": "UAV Rice/Pulses CNN-LSTM"}, MODEL_PATH)

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    y, p, ids = evaluate(model, loaders["test"], device)
    report = classification_report(y, p, labels=list(range(len(CLASSES))), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    results = {"model": "UAV Rice/Pulses CNN-LSTM", "classes": CLASSES,
               "test_accuracy": accuracy_score(y, p), "test_sequences": len(y),
               "evaluation_status": "source-confounded development split; not a generalization estimate",
               "evaluation_method": "held-out sequence split; bean plots grouped; rice images split individually because no field IDs are published",
               "source_confounding": "Rice and Pulses each come from a distinct source dataset, so the classifier may identify dataset/camera appearance instead of crop traits.",
               "confusion_matrix": confusion_matrix(y, p, labels=list(range(len(CLASSES)))).tolist(),
               "classification_report": report, "history": history,
               "split_sequence_counts": {s: len(ds) for s, ds in datasets.items()},
               "temporal_sequences": {"Pulses": int(frame[(frame.label == "Pulses") & (frame.split == "test")].sequence_id.nunique()),
                                     "Rice": 0},
               "limitations": ["Only Rice and Common Bean (mapped to Pulses) have compatible crop labels in the verified RGB UAV classification data.",
                               "RiGaD rice has no field IDs; rice was split by image, so evaluation is not field-independent.",
                               "Rice inputs are single-frame; real temporal sequences are used for Common Bean only.",
                               "The data sources differ; source/camera appearance may confound crop recognition.",
                               "No Wheat or Maize crop-class model is claimed; the maize dataset is a separate segmentation task."],
               "test_sequence_ids": ids}
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Test accuracy: {results['test_accuracy']:.1%} on {len(y)} sequences")
    print(f"Model: {MODEL_PATH}\nReport: {REPORT_PATH}")


if __name__ == "__main__":
    main()
