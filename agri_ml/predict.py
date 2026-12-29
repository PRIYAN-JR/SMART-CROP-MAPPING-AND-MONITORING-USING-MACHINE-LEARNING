from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from agri_ml.data import CropSequenceDataset, collate_sequences, read_manifest
from agri_ml.model import CropCNNLSTM


def main():
    parser = argparse.ArgumentParser(description="Predict crop condition for sequences in the test split.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/crop_cnn_lstm.pt"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions.csv"))
    args = parser.parse_args()
    if not args.model.is_file():
        raise SystemExit(f"Model file not found: {args.model}. Train the model first.")
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    frame = read_manifest(args.manifest)
    dataset = CropSequenceDataset(frame, Path.cwd(), args.split, classes)
    if not dataset:
        raise SystemExit(f"The {args.split} split contains no sequences.")
    loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate_sequences)
    model = CropCNNLSTM(len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    results = []
    with torch.no_grad():
        for batch in loader:
            probabilities = model(batch["images"].to(device), batch["lengths"]).softmax(dim=1).cpu()
            confidences, indices = probabilities.max(dim=1)
            for i, class_index in enumerate(indices.tolist()):
                results.append({
                    "sequence_id": batch["sequence_ids"][i],
                    "predicted_label": classes[class_index],
                    "confidence": float(confidences[i]),
                    "latitude": batch["latitudes"][i],
                    "longitude": batch["longitudes"][i],
                    "last_observed_at": batch["observed_at"][i],
                })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output, index=False)
    print(f"Saved {len(results)} predictions to {args.output}")


if __name__ == "__main__":
    main()
