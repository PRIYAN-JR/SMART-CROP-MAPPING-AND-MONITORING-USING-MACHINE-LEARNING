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
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from agri_ml.model import CropCNNLSTM

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Cotton", "Maize", "Pulses", "Rice", "Wheat"]
MANIFEST_PATH = ROOT / "data/uav_activefivecrop_manifest.csv"
MODEL_PATH = ROOT / "models/uav_activefivecrop_cnn_lstm.pt"
REPORT_PATH = ROOT / "outputs/uav_activefivecrop_evaluation.json"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def make_frame(seed: int) -> pd.DataFrame:
    main = pd.read_csv(ROOT / "data/manifest.csv", keep_default_na=False)
    main = main[main.label.isin(["Pulses", "Rice"])].copy()
    soy = pd.read_csv(ROOT / "data/soybean_uav_manifest.csv", keep_default_na=False)
    added = pd.read_csv(ROOT / "data/uav_additional_crop_manifest.csv", keep_default_na=False)
    newest = pd.read_csv(ROOT / "data/uav_new_three_crop_manifest.csv", keep_default_na=False)
    frame = pd.concat([main, soy, added, newest], ignore_index=True, sort=False)
    frame = frame[frame.label.isin(CLASSES)].copy()
    frame = frame[frame.image_path.map(lambda path: (ROOT / str(path)).is_file())].copy()
    for column in ("field_group_id", "observed_at", "source_image_id", "sequence_id"):
        if column not in frame:
            frame[column] = ""
        frame[column] = frame[column].fillna("").astype(str)
    if "split_group_id" not in frame:
        frame["split_group_id"] = ""
    frame["split_group_id"] = frame["split_group_id"].fillna("").astype(str)
    fallback_sequence = frame.sequence_id.where(frame.sequence_id.ne(""),
                                                frame.source_image_id.where(frame.source_image_id.ne(""), frame.image_path))
    fallback = frame.field_group_id.where(frame.field_group_id.ne(""), fallback_sequence)
    frame["split_group_id"] = frame.split_group_id.where(frame.split_group_id.ne(""), fallback)
    # Preserve true field/plot time series, selecting one original photo per plot-date.
    frame["sequence_id"] = np.where(frame.field_group_id.ne(""), frame.field_group_id,
                                    frame.source_image_id.where(frame.source_image_id.ne(""), frame.image_path))
    frame = frame.sort_values(["label", "sequence_id", "observed_at", "source_image_id"])
    repeated_plot = frame.field_group_id.ne("") & frame.observed_at.ne("")
    deduplicated = frame[repeated_plot].drop_duplicates(["field_group_id", "observed_at"])
    frame = pd.concat([deduplicated, frame[~repeated_plot]], ignore_index=True)
    frame["split"] = frame.get("split", pd.Series("", index=frame.index)).fillna("").astype(str)
    rng = np.random.default_rng(seed)
    for label, rows in frame.groupby("label"):
        # Keep the official tile-level source split for the mask-derived Maize set.
        if rows.split.ne("").all():
            group_splits = rows.groupby("split_group_id").split.nunique()
            if (group_splits > 1).any():
                raise ValueError(f"Source split leakage for {label}: one group crosses splits")
            continue
        groups = np.array(sorted(rows.split_group_id.unique()))
        rng.shuffle(groups)
        if len(groups) < 3:
            raise ValueError(f"Need at least 3 independent split groups for {label}; found {len(groups)}")
        n_train = max(1, int(round(0.70 * len(groups))))
        n_val = max(1, int(round(0.15 * len(groups))))
        if n_train + n_val >= len(groups):
            n_train, n_val = len(groups) - 2, 1
        assignment = {group: "train" for group in groups[:n_train]}
        assignment.update({group: "val" for group in groups[n_train:n_train + n_val]})
        assignment.update({group: "test" for group in groups[n_train + n_val:]})
        frame.loc[rows.index, "split"] = rows.split_group_id.map(assignment)
    frame = frame.sort_values(["label", "split", "sequence_id", "observed_at"]).reset_index(drop=True)
    frame.to_csv(MANIFEST_PATH, index=False)
    return frame


class Sequences(Dataset):
    def __init__(self, frame: pd.DataFrame, split: str, features: dict[str, torch.Tensor]):
        self.items = []
        self.features = features
        for seq, rows in frame[frame.split.eq(split)].groupby("sequence_id", sort=True):
            rows = rows.sort_values("observed_at")
            self.items.append((str(seq), [str(p) for p in rows.image_path], CLASSES.index(str(rows.iloc[0].label))))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        seq, paths, label = self.items[index]
        return [self.features[path] for path in paths], label, seq


def collate(batch):
    lengths = torch.tensor([len(item[0]) for item in batch], dtype=torch.long)
    tensor = torch.zeros(len(batch), int(lengths.max()), 512)
    for index, (sequence, _, _) in enumerate(batch):
        tensor[index, :len(sequence)] = torch.stack(sequence)
    return tensor, lengths, torch.tensor([item[1] for item in batch]), [item[2] for item in batch]


def evaluate(model, loader, device):
    model.eval()
    y, pred, ids = [], [], []
    with torch.inference_mode():
        for images, lengths, labels, sequences in loader:
            logits = model(images.to(device), lengths, encoded=True)
            y.extend(labels.tolist())
            pred.extend(logits.argmax(1).cpu().tolist())
            ids.extend(sequences)
    return y, pred, ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=160)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    frame = make_frame(args.seed)
    print("Images per label/split:", frame.groupby(["label", "split"]).size().to_dict(), flush=True)
    print("Split groups per label:", frame.groupby(["label", "split"]).split_group_id.nunique().to_dict(), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Use only generic ImageNet initialization; do not transfer features from
    # the separate Kaggle review-demo model into this verified-UAV pipeline.
    model = CropCNNLSTM(len(CLASSES), pretrained=True)
    for parameter in model.cnn.parameters():
        parameter.requires_grad = False
    model.to(device).eval()
    transform = transforms.Compose([
        transforms.Resize(args.image_size), transforms.CenterCrop(args.image_size),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    paths = frame.image_path.drop_duplicates().tolist()
    features = {}
    print(f"Encoding {len(paths):,} source UAV frames on {device}", flush=True)
    with torch.inference_mode():
        for start in range(0, len(paths), 24):
            batch = []
            for relative in paths[start:start + 24]:
                with Image.open(ROOT / str(relative)) as image:
                    batch.append(transform(image.convert("RGB")))
            encoded = model.cnn(torch.stack(batch).to(device)).cpu()
            features.update({str(path): encoded[index] for index, path in enumerate(paths[start:start + 24])})
            if start % 480 < 24 or start + 24 >= len(paths):
                print(f"Encoded {min(start + 24, len(paths)):,}/{len(paths):,}", flush=True)
    datasets = {split: Sequences(frame, split, features) for split in ("train", "val", "test")}
    if any(not len(dataset) for dataset in datasets.values()):
        raise ValueError(f"A dataset split is empty: { {key: len(value) for key, value in datasets.items()} }")
    loaders = {split: DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train", num_workers=0, collate_fn=collate)
               for split, dataset in datasets.items()}
    optimizer = torch.optim.AdamW(list(model.lstm.parameters()) + list(model.classifier.parameters()), lr=1e-3)
    class_counts = np.bincount([item[2] for item in datasets["train"].items], minlength=len(CLASSES))
    class_weights = class_counts.sum() / np.maximum(class_counts, 1)
    class_weights = class_weights / class_weights.mean()
    loss_function = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    best = -1.0
    history = []
    MODEL_PATH.parent.mkdir(exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.cnn.eval()
        total_loss = correct = count = 0
        for images, lengths, labels, _ in loaders["train"]:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images, lengths, encoded=True)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += int((logits.argmax(1) == labels).sum())
            count += len(labels)
        vy, vp, _ = evaluate(model, loaders["val"], device)
        val_accuracy = accuracy_score(vy, vp)
        record = {"epoch": epoch, "train_loss": total_loss / max(count, 1),
                  "train_accuracy": correct / max(count, 1), "validation_accuracy": val_accuracy}
        history.append(record)
        print(f"Epoch {epoch}/{args.epochs}: train={record['train_accuracy']:.1%}; validation={val_accuracy:.1%}", flush=True)
        if val_accuracy > best:
            best = val_accuracy
            torch.save({
                "state_dict": model.state_dict(), "classes": CLASSES,
                "sequence_mode": "repeated field/date sequences only where source metadata supplies them; otherwise single-frame observations",
                "model_name": "Five-class active verified UAV CNN-LSTM", "uav_verified": True,
                "encoder_initialization": "ImageNet-pretrained ResNet18; no Kaggle-review-model weights used",
                "training_data_manifest": str(MANIFEST_PATH.relative_to(ROOT)),
                "input_size": args.image_size,
            }, MODEL_PATH)
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    y, pred, ids = evaluate(model, loaders["test"], device)
    report = classification_report(y, pred, labels=list(range(len(CLASSES))), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    temporal_test = {
        label: int(frame[(frame.label == label) & (frame.split == "test") &
                         frame.field_group_id.ne("")].sequence_id.nunique())
        for label in CLASSES
    }
    result = {
        "model": "Five-class active verified UAV CNN-LSTM", "classes": CLASSES,
        "test_accuracy": float(accuracy_score(y, pred)), "test_sequences": len(y),
        "evaluation_status": "exploratory; highly source-confounded and not a field-generalization estimate",
        "evaluation_method": "grouped plot/date splits for Common Bean; official source tile split for WeedsGalore maize; spatial-block holdout within the wheat and Cotton source fields; image-source groups where field IDs are unavailable",
        "source_confounding": "Each crop class is dominated by its own source, country, sensor and capture style. Cotton class is field-scene context (its masks label weeds), not cotton plant segmentation. Scores may identify dataset appearance rather than crop identity.",
        "encoder_initialization": "ImageNet-pretrained ResNet18; the separate Kaggle review model was not used for this training run",
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(len(CLASSES)))).tolist(),
        "classification_report": report, "history": history,
        "split_sequence_counts": {split: len(dataset) for split, dataset in datasets.items()},
        "split_image_counts": frame.groupby(["label", "split"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "temporal_test_sequences": temporal_test,
        "limitations": [
            "The training sources are from different countries and sensor domains; the combined model is not validated for Indian field deployment.",
            "Wheat is one German RGB flight/date; its within-field spatial-block split is not a held-out field test and provides no wheat temporal learning.",
            "Maize patches use source class-1 maize segmentation masks from WeedsGalore and are single-frame samples from Germany.",
            "Rice has no field IDs in RiGaD and its split is image-level.",
            "Cotton coordinates/timestamps come from source filenames; spatial-block holdout stays within one Greek field and one flight.",
            "Common Bean (mapped to Pulses) has real repeated plot/date observations. No temporal sequences are claimed for added data without source IDs and dates.",
            "Cotton is labeled at the source field-scene level; its pixel annotation labels weeds and is not cotton-plant ground truth.",
            "No downloadable, licensed UAV imagery with verifiable Jute or Sugarcane labels was found; those labels remain outside this UAV model.",
            "Sorghum, Groundnut, and Soybean are archived and excluded from this active five-crop model.",
        ],
        "test_sequence_ids": ids,
    }
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Test accuracy {result['test_accuracy']:.1%} ({len(y)} sequences)", flush=True)
    print(f"Saved {MODEL_PATH}", flush=True)
    print(f"Saved {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
