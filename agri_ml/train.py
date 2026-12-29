from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from agri_ml.data import CropSequenceDataset, collate_sequences, read_manifest
from agri_ml.model import CropCNNLSTM


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = total = correct = 0
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            labels = batch["labels"].to(device)
            logits = model(images, batch["lengths"])
            total_loss += loss_fn(logits, labels).item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += len(labels)
    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description="Train the crop CNN-LSTM model from a labeled image manifest.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet ResNet18 weights (downloads once).")
    parser.add_argument("--output", type=Path, default=Path("models/crop_cnn_lstm.pt"))
    args = parser.parse_args()

    frame = read_manifest(args.manifest)
    classes = sorted(frame[frame["split"] == "train"]["label"].astype(str).unique())
    if len(classes) < 2:
        raise SystemExit("Training needs at least two labeled classes in the train split.")
    train_data = CropSequenceDataset(frame, Path.cwd(), "train", classes)
    val_data = CropSequenceDataset(frame, Path.cwd(), "val", classes)
    if not train_data:
        raise SystemExit("The train split contains no usable sequences.")
    if not val_data:
        raise SystemExit("The val split contains no usable sequences with training labels.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate_sequences)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate_sequences)
    model = CropCNNLSTM(len(classes), pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = total = 0
        for batch in train_loader:
            images, labels = batch["images"].to(device), batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images, batch["lengths"]), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)
            total += len(labels)
        val_loss, val_accuracy = evaluate(model, val_loader, loss_fn, device)
        print(f"Epoch {epoch}/{args.epochs} | train loss {running_loss / max(total, 1):.4f} | val loss {val_loss:.4f} | val accuracy {val_accuracy:.1%}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({"state_dict": model.state_dict(), "classes": classes}, args.output)
    metrics_path = args.output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps({"best_validation_accuracy": best_accuracy, "classes": classes}, indent=2), encoding="utf-8")
    print(f"Saved model: {args.output}\nSaved validation summary: {metrics_path}")


if __name__ == "__main__":
    main()
