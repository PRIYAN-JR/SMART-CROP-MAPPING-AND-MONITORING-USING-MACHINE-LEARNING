from __future__ import annotations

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
MANIFEST = ROOT / "data/uav_eightcrop_manifest.csv"
MODEL_PATH = ROOT / "models/bean_health_cnn_lstm.pt"
REPORT_PATH = ROOT / "outputs/bean_health_evaluation.json"
CLASSES = ["Control (non-inoculated)", "CBB-inoculated treatment"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def make_frame() -> pd.DataFrame:
    frame = pd.read_csv(MANIFEST, keep_default_na=False)
    frame = frame[frame.source_dataset.eq("Common Bean RGB Imagery Dataset")].copy()
    source = frame.original_label.astype(str)
    frame = frame[source.str.startswith("Control (non-inoculated)") | source.str.startswith("Common Bacterial Blight (CBB) inoculation")].copy()
    frame["health_label"] = np.where(
        frame.original_label.str.startswith("Control (non-inoculated)"), CLASSES[0], CLASSES[1]
    )
    frame["image_path"] = frame.image_path.astype(str)
    frame["field_group_id"] = frame.field_group_id.astype(str)
    frame["observed_at"] = frame.observed_at.astype(str)
    frame = frame[frame.image_path.map(lambda path: (ROOT / path).is_file())]
    # Hold out all of the 2024 experiment as an unseen season. Use 2022 and 2023
    # for model fitting; split validation by whole plots to prevent date leakage.
    frame["season"] = frame.observed_at.str[:4]
    frame = frame[frame.season.isin(["2022", "2023", "2024"])].copy()
    frame["split"] = "train"
    frame.loc[frame.season.eq("2024"), "split"] = "test"
    rng = np.random.default_rng(42)
    for label, rows in frame[frame.season.ne("2024")].groupby("health_label"):
        groups = np.array(sorted(rows.field_group_id.unique()))
        rng.shuffle(groups)
        n_val = max(1, round(0.15 * len(groups)))
        validation_groups = set(groups[:n_val])
        frame.loc[rows.index[rows.field_group_id.isin(validation_groups)], "split"] = "val"
    frame = frame.sort_values(["field_group_id", "observed_at", "image_path"]).reset_index(drop=True)
    frame.to_csv(ROOT / "data/bean_health_manifest.csv", index=False)
    return frame


class PlotSequences(Dataset):
    def __init__(self, frame: pd.DataFrame, split: str, features: dict[str, torch.Tensor]):
        self.features = features
        self.items = []
        for plot_id, rows in frame[frame.split.eq(split)].groupby("field_group_id", sort=True):
            rows = rows.sort_values("observed_at")
            labels = rows.health_label.unique()
            if len(labels) != 1:
                raise ValueError(f"Treatment label changes within plot {plot_id}")
            self.items.append((str(plot_id), rows.image_path.tolist(), CLASSES.index(labels[0])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        plot, paths, label = self.items[index]
        return [self.features[path] for path in paths], label, plot


def collate(batch):
    lengths = torch.tensor([len(item[0]) for item in batch], dtype=torch.long)
    tensors = torch.zeros(len(batch), int(lengths.max()), 512)
    for index, (sequence, _, _) in enumerate(batch):
        tensors[index, :len(sequence)] = torch.stack(sequence)
    return tensors, lengths, torch.tensor([item[1] for item in batch]), [item[2] for item in batch]


def evaluate(model, loader, device):
    model.eval()
    y, pred, ids = [], [], []
    with torch.inference_mode():
        for features, lengths, labels, plot_ids in loader:
            logits = model(features.to(device), lengths, encoded=True)
            y.extend(labels.tolist())
            pred.extend(logits.argmax(1).cpu().tolist())
            ids.extend(plot_ids)
    return y, pred, ids


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    frame = make_frame()
    print("Image counts:", frame.groupby(["health_label", "split"]).size().to_dict(), flush=True)
    print("Plot counts:", frame.groupby(["health_label", "split"]).field_group_id.nunique().to_dict(), flush=True)
    transform = transforms.Compose([
        transforms.Resize(160), transforms.CenterCrop(160), transforms.ToTensor(), transforms.Normalize(MEAN, STD)
    ])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CropCNNLSTM(2, pretrained=True)
    for parameter in model.cnn.parameters():
        parameter.requires_grad = False
    model.to(device).eval()
    paths = frame.image_path.drop_duplicates().tolist()
    features = {}
    with torch.inference_mode():
        for start in range(0, len(paths), 24):
            batch = []
            for relative in paths[start:start + 24]:
                with Image.open(ROOT / relative) as image:
                    batch.append(transform(image.convert("RGB")))
            embeddings = model.cnn(torch.stack(batch).to(device)).cpu()
            features.update({path: embeddings[index] for index, path in enumerate(paths[start:start + 24])})
            print(f"Encoded {min(start + 24, len(paths))}/{len(paths)} images", flush=True)
    datasets = {split: PlotSequences(frame, split, features) for split in ("train", "val", "test")}
    loaders = {split: DataLoader(ds, batch_size=16, shuffle=split == "train", num_workers=0, collate_fn=collate)
               for split, ds in datasets.items()}
    class_counts = np.bincount([item[2] for item in datasets["train"].items], minlength=2)
    weights = class_counts.sum() / np.maximum(class_counts, 1)
    weights = weights / weights.mean()
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(list(model.lstm.parameters()) + list(model.classifier.parameters()), lr=1e-3)
    best = -1
    history = []
    MODEL_PATH.parent.mkdir(exist_ok=True)
    for epoch in range(1, 16):
        model.train()
        model.cnn.eval()
        total = correct = seen = 0
        for x, lengths, y, _ in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, lengths, encoded=True)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            total += float(loss) * len(y)
            correct += int((logits.argmax(1) == y).sum())
            seen += len(y)
        vy, vp, _ = evaluate(model, loaders["val"], device)
        val_acc = accuracy_score(vy, vp)
        history.append({"epoch": epoch, "train_loss": total / max(seen, 1),
                        "train_accuracy": correct / max(seen, 1), "validation_accuracy": val_acc})
        print(f"Epoch {epoch}/15: train={correct/max(seen,1):.1%}; validation={val_acc:.1%}", flush=True)
        if val_acc > best:
            best = val_acc
            torch.save({
                "state_dict": model.state_dict(), "classes": CLASSES, "input_size": 160,
                "model_name": "Common Bean UAV CNN-LSTM experimental treatment screening",
                "health_scope": "Common Bean only; distinguishes non-inoculated control from CBB-inoculated experimental treatment; not disease confirmation or severity grading",
                "training_manifest": "data/bean_health_manifest.csv",
                "sequence_mode": "ordered observations for one plot; dates and plot identifiers come from source metadata",
                "encoder_initialization": "ImageNet-pretrained ResNet18; CNN frozen during sequence-head training",
            }, MODEL_PATH)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True)["state_dict"])
    y, pred, ids = evaluate(model, loaders["test"], device)
    result = {
        "model": "Common Bean UAV CNN-LSTM experimental treatment screening",
        "classes": CLASSES, "test_accuracy": float(accuracy_score(y, pred)), "test_plots": len(y),
        "test_year": "2024", "train_years": ["2022", "2023"],
        "validation_method": "Entire 2024 season held out for final testing; train/validation split by whole plot IDs in 2022-2023",
        "classification_report": classification_report(y, pred, labels=[0, 1], target_names=CLASSES, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(), "history": history,
        "test_plot_ids": ids,
        "limitations": [
            "The source labels indicate assigned inoculation treatment, not expert-confirmed disease on each image.",
            "This model distinguishes Common Bacterial Blight (CBB)-inoculated experimental treatment from non-inoculated controls; it does not grade severity or diagnose disease.",
            "The dataset is common bean from experimental trials near Palmira, Colombia; do not generalize to other crops, regions, farms, or cameras.",
            "The sequence label describes the plot treatment. Treatment membership is not a per-date disease-severity ground truth.",
            "Images must be from the same plot and observation dates supplied in chronological order.",
        ],
    }
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Held-out 2024 accuracy: {result['test_accuracy']:.1%} ({len(y)} plots)", flush=True)
    print(f"Saved {MODEL_PATH}", flush=True)
    print(f"Saved {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
