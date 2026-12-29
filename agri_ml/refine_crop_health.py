from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from agri_ml.train_crop_health import ROOT, gather, split_indices

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class CropImages(Dataset):
    def __init__(self, rows: list[dict], indices: np.ndarray, label_ids: dict[str, int], training: bool):
        self.rows = [rows[int(i)] for i in indices]
        self.label_ids = label_ids
        self.transform = transforms.Compose(
            ([transforms.RandomResizedCrop(160, scale=(0.82, 1.0)), transforms.RandomHorizontalFlip(),
              transforms.RandomRotation(12), transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10, hue=0.025)]
             if training else [transforms.Resize(192), transforms.CenterCrop(160)])
            + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(row["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.label_ids[row["label"]]


def predictions(model: nn.Module, loader: DataLoader, device: torch.device, flip_tta: bool = False) -> tuple[np.ndarray, np.ndarray]:
    all_logits, all_truth = [], []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            if flip_tta:
                logits = (logits + model(torch.flip(images, dims=[3]))) / 2
            all_logits.append(logits.cpu())
            all_truth.append(labels)
    return torch.cat(all_logits).numpy(), torch.cat(all_truth).numpy()


def load_model(path: Path, classes: list[str], device: torch.device) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a crop-health ResNet safely against the existing validation split.")
    parser.add_argument("--crop", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows, discovered_classes = gather(args.crop)
    slug = args.crop.lower().replace(" ", "_").replace("(", "").replace(")", "")
    model_path = ROOT / "models" / f"{slug}_health_cnn.pt"
    report_path = ROOT / "outputs" / f"{slug}_health_evaluation.json"
    if not model_path.is_file() or not report_path.is_file():
        raise SystemExit(f"Existing model and evaluation must both exist before refinement: {model_path}")
    saved_checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    classes = saved_checkpoint.get("classes", discovered_classes)
    if set(classes) != set(discovered_classes):
        raise SystemExit(f"Saved class list does not match manifest for {args.crop}: saved={classes}; manifest={discovered_classes}")
    label_ids = {name: index for index, name in enumerate(classes)}
    labels = np.asarray([label_ids[row["label"]] for row in rows], dtype=np.int64)
    supplied = [row.get("evaluation_split", "") for row in rows]
    splits = split_indices(labels, args.seed, supplied)
    train_loader = DataLoader(CropImages(rows, splits["train"], label_ids, True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(CropImages(rows, splits["validation"], label_ids, False), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(CropImages(rows, splits["test"], label_ids, False), batch_size=args.batch_size, shuffle=False, num_workers=0)

    original_report = json.loads(report_path.read_text(encoding="utf-8"))
    original_model = load_model(model_path, classes, device)
    old_single_logits, val_truth = predictions(original_model, val_loader, device)
    old_flip_logits, _ = predictions(original_model, val_loader, device, flip_tta=True)
    old_single = float(accuracy_score(val_truth, old_single_logits.argmax(1)))
    old_flip = float(accuracy_score(val_truth, old_flip_logits.argmax(1)))
    old_tta = old_flip > old_single
    old_val = max(old_single, old_flip)
    print(f"{args.crop}: {len(rows):,} images, {len(classes)} labels; device={device}; existing validation={old_val:.1%} (TTA={old_tta})", flush=True)

    model = load_model(model_path, classes, device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW([
        {"params": model.layer4.parameters(), "lr": 1.0e-5},
        {"params": model.fc.parameters(), "lr": 3.0e-4},
    ], weight_decay=1.0e-4)
    counts = np.bincount(labels[splits["train"]], minlength=len(classes))
    class_weights = counts.sum() / np.maximum(counts, 1)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights / class_weights.mean(), dtype=torch.float32, device=device))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    candidate_path = model_path.with_name(model_path.stem + ".refinement_candidate.pt")
    best_val, best_tta, stale, history = -1.0, False, 0, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        for module in (model.bn1, model.layer1, model.layer2, model.layer3):
            module.eval()
        total_loss = total_correct = seen = 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(targets)
            total_correct += int((logits.argmax(1) == targets).sum())
            seen += len(targets)
        scheduler.step()

        val_logits, val_truth = predictions(model, val_loader, device)
        flipped_logits, _ = predictions(model, val_loader, device, flip_tta=True)
        val_single = float(accuracy_score(val_truth, val_logits.argmax(1)))
        val_flip = float(accuracy_score(val_truth, flipped_logits.argmax(1)))
        epoch_tta = val_flip > val_single
        val_accuracy = max(val_single, val_flip)
        history.append({"epoch": epoch, "train_loss": total_loss / max(seen, 1), "train_accuracy": total_correct / max(seen, 1),
                        "validation_accuracy": val_accuracy, "validation_single_accuracy": val_single,
                        "validation_flip_tta_accuracy": val_flip})
        print(f"Epoch {epoch}/{args.epochs}: train={total_correct/max(seen,1):.1%}; validation={val_accuracy:.1%}; flip-TTA={epoch_tta}", flush=True)
        if val_accuracy > best_val:
            best_val, best_tta, stale = val_accuracy, epoch_tta, 0
            torch.save({"state_dict": model.state_dict(), "classes": classes, "input_size": 160,
                        "model_name": f"{args.crop} crop-health image classifier (fine-tuned)",
                        "horizontal_flip_tta": best_tta, "health_scope": f"{args.crop} source-image categories only; not a field severity estimate",
                        "evaluation_split": original_report.get("split_method", "existing project split retained"),
                        "source_note": "See outputs/*_health_evaluation.json and data/HEALTH_DATASET_RESEARCH.md for provenance."}, candidate_path)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stop after {args.patience} non-improving epochs.", flush=True)
                break

    candidate_model = load_model(candidate_path, classes, device)
    # Only the validation set determines whether to promote the candidate.
    promoted = best_val > old_val + 1e-6
    selected_tta = best_tta if promoted else old_tta
    if promoted:
        candidate_path.replace(model_path)
        selected_model = candidate_model
        selected_model_name = "fine-tuned from previous crop model"
    else:
        candidate_path.unlink(missing_ok=True)
        selected_model = original_model
        selected_model_name = "existing model retained; candidate did not improve validation"
        existing_checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        existing_checkpoint["horizontal_flip_tta"] = selected_tta
        torch.save(existing_checkpoint, model_path)
    selected_logits, test_truth = predictions(selected_model, test_loader, device, flip_tta=selected_tta)
    test_pred = selected_logits.argmax(1)
    truth_counts = np.bincount(test_truth, minlength=len(classes))
    class_names = [str(i) for i in range(len(classes))]
    report = {
        **original_report,
        "test_accuracy": float(accuracy_score(test_truth, test_pred)),
        "test_images": len(test_truth),
        "majority_class_baseline": float(truth_counts.max() / max(len(test_truth), 1)),
        "confusion_matrix": confusion_matrix(test_truth, test_pred, labels=list(range(len(classes)))).tolist(),
        "classification_report": classification_report(test_truth, test_pred, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0),
        "refinement": {"selected_model": selected_model_name, "promoted_using_validation_only": promoted,
                       "previous_validation_accuracy": old_val, "candidate_best_validation_accuracy": best_val,
                       "validation_selected_horizontal_flip_tta": selected_tta,
                       "history": history, "method": "fine-tune ResNet-18 layer4 with geometric/color augmentation; preserve existing split; candidate promoted only when validation accuracy improves"},
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected model: {selected_model_name}; held-out test={report['test_accuracy']:.1%} vs baseline={report['majority_class_baseline']:.1%}; TTA={selected_tta}", flush=True)


if __name__ == "__main__":
    main()
