from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/sorghum_uav_nitrogen_manifest.csv"
MODEL_PATH = ROOT / "models/sorghum_uav_nitrogen_cnn.pt"
REPORT_PATH = ROOT / "outputs/sorghum_uav_nitrogen_evaluation.json"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TRANSFORM = transforms.Compose([transforms.Resize(192), transforms.CenterCrop(160), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class NitrogenRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = models.resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.regressor = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, images):
        return self.regressor(self.encoder(images)).squeeze(1)


def encode_images(table: pd.DataFrame, device: torch.device, encoder: nn.Module) -> torch.Tensor:
    result = torch.empty((len(table), 512), dtype=torch.float32)
    encoder.eval()
    with torch.inference_mode():
        for start in range(0, len(table), 16):
            batch = []
            for name in table.iloc[start:start + 16]["image_path"]:
                with Image.open(ROOT / name) as image:
                    batch.append(TRANSFORM(image.convert("RGB")))
            result[start:start + len(batch)] = encoder(torch.stack(batch).to(device)).cpu()
            print(f"Encoded {min(start + len(batch),len(table))}/{len(table)} UAV plot images", flush=True)
    return result


def main() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    if not MANIFEST.is_file():
        raise SystemExit(f"Run scripts/prepare_sorghum_uav_nitrogen.py first: {MANIFEST}")
    table = pd.read_csv(MANIFEST)
    if len(table) != 470 or table["target_nitrogen_percent"].isna().any():
        raise SystemExit("Expected 470 source-labeled Sorghum UAV observations with non-missing nitrogen values.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    encoder.fc = nn.Identity()
    encoder.to(device).eval()
    features = encode_images(table, device, encoder)

    train_mask = table["evaluation_split"].eq("train").to_numpy()
    val_mask = table["evaluation_split"].eq("validation").to_numpy()
    test1_mask = table["evaluation_split"].eq("test1").to_numpy()
    test2_mask = table["evaluation_split"].eq("test2").to_numpy()
    targets = torch.tensor(table["target_nitrogen_percent"].to_numpy(dtype=np.float32))
    train_x, train_y = features[train_mask], targets[train_mask]
    val_x, val_y = features[val_mask], targets[val_mask]
    mean = float(train_y.mean())
    scale = float(train_y.std(unbiased=False).clamp_min(1e-6))
    z_train = (train_y - mean) / scale
    z_val = (val_y - mean) / scale

    head = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, 1)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.03)
    loss_fn = nn.SmoothL1Loss()
    rng = torch.Generator().manual_seed(42)
    best_val_mae, best_state, stale, history = float("inf"), None, 0, []
    for epoch in range(1, 201):
        head.train()
        order = torch.randperm(len(train_x), generator=rng)
        for indices in order.split(32):
            xb, yb = train_x[indices].to(device), z_train[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(head(xb).squeeze(1), yb)
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            val_pred = head(val_x.to(device)).squeeze(1).cpu().numpy() * scale + mean
        val_mae = float(mean_absolute_error(val_y.numpy(), val_pred))
        history.append({"epoch": epoch, "validation_mae_percent_n": val_mae})
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch}: validation MAE={val_mae:.4f} %N", flush=True)
        if val_mae < best_val_mae:
            best_val_mae, best_state, stale = val_mae, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= 20:
                break

    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()
    model = NitrogenRegressor().to(device)
    model.encoder.load_state_dict(encoder.state_dict())
    model.regressor.load_state_dict(best_state)
    model.eval()

    def evaluate(mask: np.ndarray) -> dict:
        truth = targets[mask].numpy()
        with torch.inference_mode():
            z_hat = head(features[mask].to(device)).squeeze(1).cpu().numpy()
        pred = z_hat * scale + mean
        baseline = np.full_like(truth, mean)
        return {
            "n": len(truth), "mae_percent_n": float(mean_absolute_error(truth, pred)),
            "rmse_percent_n": float(np.sqrt(mean_squared_error(truth, pred))),
            "r2": float(r2_score(truth, pred)) if len(truth) > 1 else None,
            "mean_baseline_mae_percent_n": float(mean_absolute_error(truth, baseline)),
            "observed_percent_n": truth.tolist(), "predicted_percent_n": pred.tolist(),
        }

    val_result, test1, test2 = evaluate(val_mask), evaluate(test1_mask), evaluate(test2_mask)
    active = val_result["mae_percent_n"] < val_result["mean_baseline_mae_percent_n"]
    checkpoint = {
        "state_dict": model.state_dict(), "model_name": "Sorghum UAV biomass nitrogen regression",
        "target": "laboratory-measured biomass nitrogen content (%N)", "input_size": 160,
        "source_url": "https://zenodo.org/records/13733947", "source_license": "CC BY 4.0",
        "active": active, "target_mean": mean, "target_scale": scale,
        "limitations": ["This predicts source biomass nitrogen content, not disease, severity, or a generic health grade.",
                        "CSV has no image filename IDs; pairing uses documented row ordinal to image number based on complete one-to-one counts.",
                        "No verified plot IDs are provided; validation is image-level and may include observations from the same plot.",
                        "Input should be a plot-level UAV RGB crop image comparable to this dataset; it is not validated on arbitrary drone frames or farms."],
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save(checkpoint, MODEL_PATH)
    report = {
        "model": checkpoint["model_name"], "target": checkpoint["target"], "active_by_validation_baseline": active,
        "validation": val_result, "test1_2021_22": test1, "independent_test2_2022_23": test2,
        "split_method": "2021-22 source Train split stratified 80/20 by source observation date; source Test1 retained; the 2022-23 Test2 retained as an independent season.",
        "source": "RGB images of sorghum fields gathered by UAV flights; 470 RGB plot images and lab nitrogen labels, CC BY 4.0, ICRISAT Patancheru, Telangana, India.",
        "history": history, "model_path": MODEL_PATH.relative_to(ROOT).as_posix(),
        "limitations": checkpoint["limitations"],
    }
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Validation MAE={val_result['mae_percent_n']:.4f}; Test1 MAE={test1['mae_percent_n']:.4f}, R2={test1['r2']:.3f}; independent Test2 MAE={test2['mae_percent_n']:.4f}, R2={test2['r2']:.3f}; active={active}", flush=True)
    print(f"Saved {MODEL_PATH} and {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
