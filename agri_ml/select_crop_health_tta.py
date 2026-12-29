from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

from agri_ml.train_crop_health import ROOT, gather, split_indices
from agri_ml.refine_crop_health import CropImages, load_model, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose horizontal-flip inference by validation accuracy, then evaluate the held-out test set.")
    parser.add_argument("--crops", nargs="+", default=["Cotton", "Groundnut", "Maize", "Pulses", "Rice", "Soybean", "Wheat"])
    args = parser.parse_args()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for crop in args.crops:
        rows, discovered_classes = gather(crop)
        slug = crop.lower().replace(" ", "_").replace("(", "").replace(")", "")
        model_path = ROOT / "models" / f"{slug}_health_cnn.pt"
        report_path = ROOT / "outputs" / f"{slug}_health_evaluation.json"
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        classes = checkpoint.get("classes", discovered_classes)
        if set(classes) != set(discovered_classes):
            raise SystemExit(f"Saved class list does not match manifest for {crop}: saved={classes}; manifest={discovered_classes}")
        labels_by_id = {name: i for i, name in enumerate(classes)}
        labels = np.asarray([labels_by_id[row["label"]] for row in rows], dtype=np.int64)
        splits = split_indices(labels, 42, [row.get("evaluation_split", "") for row in rows])
        val_loader = DataLoader(CropImages(rows, splits["validation"], labels_by_id, False), batch_size=32, shuffle=False, num_workers=0)
        test_loader = DataLoader(CropImages(rows, splits["test"], labels_by_id, False), batch_size=32, shuffle=False, num_workers=0)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        model = load_model(model_path, classes, device)
        val_logits, truth_val = predictions(model, val_loader, device, flip_tta=False)
        flip_logits, _ = predictions(model, val_loader, device, flip_tta=True)
        val_single = float(accuracy_score(truth_val, val_logits.argmax(1)))
        val_flip = float(accuracy_score(truth_val, flip_logits.argmax(1)))
        selected_tta = val_flip > val_single
        test_single_logits, truth_test = predictions(model, test_loader, device, flip_tta=False)
        test_flip_logits, _ = predictions(model, test_loader, device, flip_tta=True)
        previous_test = float(accuracy_score(truth_test, test_single_logits.argmax(1)))
        test_logits = test_flip_logits if selected_tta else test_single_logits
        predicted = test_logits.argmax(1)
        report["classes"] = classes
        report["test_accuracy"] = float(accuracy_score(truth_test, predicted))
        report["test_images"] = int(len(truth_test))
        report["majority_class_baseline"] = float(np.bincount(truth_test, minlength=len(classes)).max() / len(truth_test))
        report["confusion_matrix"] = confusion_matrix(truth_test, predicted, labels=list(range(len(classes)))).tolist()
        report["classification_report"] = classification_report(truth_test, predicted, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
        report["inference_refinement"] = {
            "method": "horizontal-flip test-time ensemble; selected using validation only",
            "validation_accuracy_single": val_single,
            "validation_accuracy_flip_ensemble": val_flip,
            "horizontal_flip_tta_selected": selected_tta,
            "previous_test_accuracy_without_tta": previous_test,
            "test_accuracy_after_validation_selected_tta": report["test_accuracy"],
        }
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        checkpoint["horizontal_flip_tta"] = selected_tta
        torch.save(checkpoint, model_path)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"{crop}: validation {val_single:.1%} single / {val_flip:.1%} flip; selected TTA={selected_tta}; test {previous_test:.1%} -> {report['test_accuracy']:.1%}", flush=True)


if __name__ == "__main__":
    main()
