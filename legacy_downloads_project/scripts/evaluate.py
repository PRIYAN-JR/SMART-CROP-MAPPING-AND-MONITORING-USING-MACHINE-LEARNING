from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from agri_ml.data import IGNORE_INDEX, CropSequenceDataset, collate_sequences, read_manifest
from agri_ml.predict import load_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained crop model on the held-out test split.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    frame = read_manifest(args.manifest)
    model, checkpoint, device = load_model(args.model)
    classes = checkpoint.get("crop_classes", [])
    if not classes:
        raise SystemExit("Selected checkpoint has no trained crop classifier.")
    data = CropSequenceDataset(frame, Path.cwd(), "test", classes, checkpoint.get("health_classes", []))
    if not data:
        raise SystemExit("No readable held-out test samples are available.")
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, collate_fn=collate_sequences)
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            logits = model(batch["images"].to(device), batch["lengths"])["crop_logits"]
            targets = batch["crop_targets"].numpy()
            predictions = logits.argmax(1).cpu().numpy()
            for true, pred in zip(targets, predictions):
                if true != IGNORE_INDEX:
                    matrix[int(true), int(pred)] += 1
    total = int(matrix.sum())
    if total == 0:
        raise SystemExit("Test split contains no labels matching the model's crop classes.")
    rows = []
    for index, name in enumerate(classes):
        tp = int(matrix[index, index]); support = int(matrix[index].sum())
        predicted = int(matrix[:, index].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"class": name, "precision": precision, "recall": recall, "f1": f1, "support": support})
    accuracy = float(np.trace(matrix) / total)
    macro_p = float(np.mean([r["precision"] for r in rows]))
    macro_r = float(np.mean([r["recall"] for r in rows]))
    macro_f1 = float(np.mean([r["f1"] for r in rows]))
    report = {"model": str(args.model), "dataset": "manifest test split", "test_samples": total,
              "accuracy": accuracy, "precision_macro": macro_p, "recall_macro": macro_r,
              "f1_macro": macro_f1, "classes": classes, "per_class": rows,
              "confusion_matrix": matrix.tolist(), "confusion_matrix_axis": "rows=true, columns=predicted",
              "device": str(device)}
    out = args.output or Path("outputs") / f"evaluation_{args.model.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2)); print(f"Saved evaluation: {out}")


if __name__ == "__main__": main()
