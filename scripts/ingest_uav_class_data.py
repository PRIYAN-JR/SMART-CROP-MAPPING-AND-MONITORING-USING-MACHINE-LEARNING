from __future__ import annotations

import csv
import math
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ExifTags

ROOT = Path(__file__).resolve().parents[1]
PIX4D_ZIP = ROOT / "data/raw/uav_small/wheat_pix4d/wheat_rgb_uav.zip"
WHEAT_OUT = ROOT / "data/images/Wheat_PIX4D"
WEEDS = ROOT / "data/segmentation/weedsgalore/weedsgalore-dataset"
MAIZE_OUT = ROOT / "data/images/WeedsGalore_Maize"
MANIFEST = ROOT / "data/uav_additional_crop_manifest.csv"
PIX4D_BYTES = 3_328_813_724

FIELDS = [
    "image_path", "label", "original_label", "source_dataset", "source_archive",
    "source_image_id", "field_group_id", "observed_at", "sequence_id", "latitude",
    "longitude", "split", "license", "source_country", "split_group_id",
    "capture_type", "image_bands",
]


def _dms(value) -> float:
    return float(value[0]) + float(value[1]) / 60 + float(value[2]) / 3600


def _gps(exif) -> tuple[float, float, str]:
    gps = exif.get_ifd(34853)
    if not gps:
        return math.nan, math.nan, ""
    lat = _dms(gps[2]) * (-1 if gps.get(1) == "S" else 1)
    lon = _dms(gps[4]) * (-1 if gps.get(3) == "W" else 1)
    return lat, lon, str(gps.get(29, "")).replace(":", "-")


def ingest_wheat() -> list[dict]:
    if not PIX4D_ZIP.is_file() or PIX4D_ZIP.stat().st_size != PIX4D_BYTES:
        raise RuntimeError(f"Verified wheat archive missing or size mismatch: {PIX4D_ZIP}")
    WHEAT_OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with ZipFile(PIX4D_ZIP) as archive:
        members = [m for m in archive.infolist() if not m.is_dir() and m.filename.lower().endswith(".jpg")]
        if len(members) != 374:
            raise RuntimeError(f"Expected 374 source UAV JPEGs; found {len(members)}")
        for member in members:
            filename = Path(member.filename).name
            if filename != member.filename.rsplit("/", 1)[-1]:
                raise RuntimeError(f"Unexpected unsafe image path: {member.filename}")
            destination = WHEAT_OUT / filename
            if not destination.is_file():
                with archive.open(member) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)
            with Image.open(destination) as image:
                exif = image.getexif()
                lat, lon, gps_date = _gps(exif)
                date = gps_date or str(exif.get(306, ""))[:10].replace(":", "-")
                # Group spatially adjacent frames together to reduce overlap leakage.
                # This is a derived spatial block, not a claimed plot/field identifier.
                if math.isfinite(lat) and math.isfinite(lon):
                    block = f"pix4d_spatial_{math.floor(lat / 0.0025)}_{math.floor(lon / 0.004)}"
                else:
                    block = ""
                rows.append({
                    "image_path": destination.relative_to(ROOT).as_posix(),
                    "label": "Wheat",
                    "original_label": "Winter wheat field (source label)",
                    "source_dataset": "PIX4Dfields RGB dataset of wheat",
                    "source_archive": PIX4D_ZIP.relative_to(ROOT).as_posix(),
                    "source_image_id": member.filename,
                    "field_group_id": "",
                    "observed_at": date,
                    "sequence_id": f"wheat_{destination.stem}",
                    "latitude": lat,
                    "longitude": lon,
                    "split": "",
                    "license": "PIX4D personal/professional training terms; no redistribution",
                    "source_country": "Germany (Rostock source dataset)",
                    "split_group_id": block or f"wheat_image_{destination.stem}",
                    "capture_type": "UAV RGB, senseFly S.O.D.A.",
                    "image_bands": "Red, Green, Blue",
                })
    return rows


def _scaled_band(path: Path) -> np.ndarray:
    band = np.asarray(Image.open(path), dtype=np.float32)
    low, high = np.percentile(band, [1, 99])
    return np.clip((band - low) / max(float(high - low), 1.0) * 255, 0, 255).astype(np.uint8)


def ingest_maize() -> list[dict]:
    output_dir = MAIZE_OUT
    output_dir.mkdir(parents=True, exist_ok=True)
    split_by_id = {}
    for split in ("train", "val", "test"):
        for sample_id in (WEEDS / "splits" / f"{split}.txt").read_text(encoding="utf-8").splitlines():
            if sample_id in split_by_id:
                raise RuntimeError(f"Duplicate source tile across official splits: {sample_id}")
            split_by_id[sample_id] = split
    rows = []
    for sample_id, split in sorted(split_by_id.items()):
        folder = WEEDS / sample_id[:10]
        mask = np.asarray(Image.open(folder / "semantics" / f"{sample_id}.png").convert("L"))
        # The source dataset's own task mapping defines semantic label 1 as maize.
        candidates = []
        window = 224
        for top in (0, 188, 376):
            for left in (0, 188, 376):
                crop = mask[top:top + window, left:left + window]
                maize_pixels = int(np.count_nonzero(crop == 1))
                if maize_pixels >= 25:
                    candidates.append((maize_pixels, top, left))
        if not candidates:
            continue
        # One best source-labeled maize patch per original tile avoids duplicate views.
        pixels, top, left = max(candidates)
        bands = []
        for band_name in ("R", "G", "B"):
            path = folder / "images" / f"{sample_id}_{band_name}.png"
            if not path.is_file():
                raise FileNotFoundError(path)
            bands.append(_scaled_band(path))
        rgb = np.stack(bands, axis=-1)
        patch = Image.fromarray(rgb[top:top + window, left:left + window], mode="RGB")
        output_name = f"{sample_id}_maize.png"
        destination = output_dir / output_name
        patch.save(destination, optimize=True)
        date = sample_id[:10]
        rows.append({
            "image_path": destination.relative_to(ROOT).as_posix(),
            "label": "Maize",
            "original_label": "WeedsGalore semantic class 1: Maize crop",
            "source_dataset": "WeedsGalore",
            "source_archive": "data/segmentation/weedsgalore/weedsgalore-dataset",
            "source_image_id": sample_id,
            "field_group_id": "",
            "observed_at": date,
            "sequence_id": f"maize_{sample_id}",
            "latitude": "",
            "longitude": "",
            "split": split,
            "license": "CC BY 4.0",
            "source_country": "Germany",
            "split_group_id": f"weedsgalore_tile_{sample_id}",
            "capture_type": "UAV multispectral sensor; RGB bands extracted from source",
            "image_bands": "R, G, B (16-bit source bands scaled to 8-bit per source tile)",
            "maize_mask_pixels_in_patch": pixels,
            "patch_xy": f"{left},{top}",
        })
    return rows


def main() -> None:
    rows = ingest_wheat() + ingest_maize()
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS + ["maize_mask_pixels_in_patch", "patch_xy"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Created {MANIFEST}")
    print(f"Wheat RGB UAV frames: {sum(r['label'] == 'Wheat' for r in rows)}")
    print(f"Source-mask-labeled maize UAV patches: {sum(r['label'] == 'Maize' for r in rows)}")
    print("No class was assigned from paper figures, Kaggle imagery, or visual guesswork.")


if __name__ == "__main__":
    main()
