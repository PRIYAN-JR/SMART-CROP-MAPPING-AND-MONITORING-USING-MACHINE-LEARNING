from __future__ import annotations

"""Prepare field-level RGB samples and leakage-safe splits from AgriFieldNet."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

CLASS_MAP = {36: ("Rice", "Rice"), 1: ("Wheat", "Wheat"), 9: ("Maize", "Maize"),
             3: ("Pulses", "Lentil"), 5: ("Pulses", "Green pea"), 13: ("Pulses", "Gram")}
ROOT = Path(__file__).resolve().parents[1]
MANIFEST_FIELDS = ["image_path", "source_type", "dataset_name", "sequence_id", "field_id",
                   "observation_date", "crop_label", "original_crop_label", "health_label",
                   "latitude", "longitude", "split"]


def find_assets(raw: Path):
    label_root = raw / "ref_agrifieldnet_competition_v1_labels_train"
    source_root = raw / "ref_agrifieldnet_competition_v1_source"
    if not label_root.exists():
        raise SystemExit(f"Train labels not found under {label_root}. Run scripts/download_dataset.py first.")
    pairs = []
    for field_path in sorted(label_root.glob("**/field_ids.tif")):
        label_path = field_path.with_name("raster_labels.tif")
        if not label_path.is_file():
            continue
        chip_id = field_path.parent.name.rsplit("_", 1)[-1]
        source_dir = source_root / f"ref_agrifieldnet_competition_v1_train_source_s2_{chip_id}"
        band_paths = [source_dir / f"{band}.tif" for band in ("B04", "B03", "B02")]
        if all(path.is_file() for path in band_paths):
            pairs.append((field_path, label_path, band_paths))
    if not pairs:
        raise SystemExit("No matching label/source chips found. Ensure the official download includes B02, B03, B04, field_ids.tif and raster_labels.tif.")
    return pairs


def split_groups(fields: dict[int, int], seed: int):
    by_class: dict[int, list[int]] = defaultdict(list)
    for field_id, crop_id in fields.items():
        by_class[crop_id].append(field_id)
    rng = random.Random(seed)
    result = {}
    for crop_id, ids in by_class.items():
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(n * .15)) if n >= 3 else 0
        n_val = max(1, round(n * .15)) if n - n_test >= 3 else 0
        for field_id in ids[:n_test]: result[field_id] = "test"
        for field_id in ids[n_test:n_test + n_val]: result[field_id] = "val"
        for field_id in ids[n_test + n_val:]: result[field_id] = "train"
    return result


def rgb_composite(paths):
    bands = []
    for path in paths:
        with rasterio.open(path) as ds:
            bands.append(ds.read(1).astype(np.float32))
    # Shared reflectance scale: Sentinel-2 L2A stored integer reflectance values.
    rgb = np.stack(bands, axis=-1)
    rgb = np.clip(rgb / 3000.0, 0, 1)
    return (rgb * 255).round().astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/agrifieldnet/ref_agrifieldnet_competition_v1"))
    parser.add_argument("--images", type=Path, default=Path("data/images/agrifieldnet"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-per-class", type=int, default=750)
    args = parser.parse_args()
    raw = args.raw if args.raw.is_absolute() else ROOT / args.raw
    image_dir = args.images if args.images.is_absolute() else ROOT / args.images
    manifest_path = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    pairs = find_assets(raw)

    field_labels: dict[int, int] = {}
    tile_records = []
    for field_path, label_path, bands in pairs:
        with rasterio.open(field_path) as fd, rasterio.open(label_path) as ld:
            fields, labels = fd.read(1), ld.read(1)
        if fields.shape != labels.shape:
            raise SystemExit(f"Field/label dimensions mismatch in {field_path.parent}")
        ids = np.unique(fields[(fields > 0) & (labels > 0)])
        for fid in ids:
            values = labels[fields == fid]
            values = values[values > 0]
            if not len(values): continue
            crop_id = int(np.bincount(values.astype(np.int64)).argmax())
            if crop_id not in CLASS_MAP: continue
            previous = field_labels.get(int(fid))
            if previous is not None and previous != crop_id:
                raise SystemExit(f"Inconsistent source crop labels for field ID {fid}: {previous} vs {crop_id}")
            field_labels[int(fid)] = crop_id
        tile_records.append((field_path, label_path, bands, fields, labels))
    if not field_labels:
        raise SystemExit("No target-class fields found in source label chips.")
    splits = split_groups(field_labels, args.seed)
    cap = args.max_per_class
    field_counts = defaultdict(int)
    field_allowed = set()
    for crop_id in sorted(set(field_labels.values())):
        target, ids = CLASS_MAP[crop_id][0], [fid for fid, c in field_labels.items() if c == crop_id]
        # A per-original-class cap keeps each field only once and avoids duplicated pixels.
        random.Random(args.seed + crop_id).shuffle(ids)
        for fid in ids:
            if field_counts[target] >= cap: break
            field_allowed.add(fid); field_counts[target] += 1

    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    written_fields = set()
    for field_path, label_path, bands, field_raster, labels in tile_records:
        rgb = rgb_composite(bands)
        for fid in np.unique(field_raster):
            fid = int(fid)
            if fid <= 0 or fid not in field_allowed: continue
            crop_id = field_labels[fid]
            mask = (field_raster == fid) & (labels == crop_id)
            yy, xx = np.where(mask)
            if len(xx) < 8: continue
            # Use one real chip intersection per field, no synthetic temporal observations.
            if fid in written_fields: continue
            x0, x1 = max(0, int(xx.min()) - 3), min(rgb.shape[1], int(xx.max()) + 4)
            y0, y1 = max(0, int(yy.min()) - 3), min(rgb.shape[0], int(yy.max()) + 4)
            crop = rgb[y0:y1, x0:x1].copy()
            crop[~mask[y0:y1, x0:x1]] = 0
            if crop.shape[0] < 8 or crop.shape[1] < 8: continue
            sample_id = f"afn_field_{fid}"
            destination = image_dir / f"{sample_id}.png"
            Image.fromarray(crop, "RGB").resize((224, 224), Image.Resampling.BILINEAR).save(destination)
            high_label, original = CLASS_MAP[crop_id]
            try: image_value = destination.relative_to(ROOT).as_posix()
            except ValueError: image_value = str(destination.resolve())
            rows.append({"image_path": image_value, "source_type": "satellite",
                         "dataset_name": "AgriFieldNet Competition Dataset v1", "sequence_id": sample_id,
                         "field_id": str(fid), "observation_date": "", "crop_label": high_label,
                         "original_crop_label": original, "health_label": "", "latitude": "", "longitude": "",
                         "split": splits[fid]})
            written_fields.add(fid)
    if not rows:
        raise SystemExit("No field image samples were generated from the downloaded chips.")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep any prior UAV/other rows while replacing only our generated AgriFieldNet rows.
    existing = []
    if manifest_path.is_file():
        with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
            existing = [row for row in csv.DictReader(handle) if row.get("dataset_name") != "AgriFieldNet Competition Dataset v1"]
    all_rows = existing + rows
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader(); writer.writerows(all_rows)
    counts = {name: sum(r["crop_label"] == name for r in rows) for name in ("Rice", "Wheat", "Maize", "Pulses")}
    split_counts = {name: sum(r["split"] == name for r in rows) for name in ("train", "val", "test")}
    summary = {"dataset": "AgriFieldNet Competition Dataset v1", "source_type": "satellite",
               "source": "Sentinel-2 12-band single-snapshot; RGB composite B04/B03/B02",
               "license": "CC BY 4.0 (per Zindi AgriFieldNet India Challenge terms)",
               "attribution": "Radiant Earth Foundation & IDinsight (2022), AgriFieldNet Competition Dataset v1, DOI 10.34911/rdnt.wu92p1",
               "regions": ["Uttar Pradesh", "Rajasthan", "Odisha", "Bihar"],
               "source_label_mapping": {"36": {"original": "Rice", "project": "Rice"}, "1": {"original": "Wheat", "project": "Wheat"}, "9": {"original": "Maize", "project": "Maize"}, "3": {"original": "Lentil", "project": "Pulses"}, "5": {"original": "Green pea", "project": "Pulses"}, "13": {"original": "Gram", "project": "Pulses"}},
               "group_split": "field_id stratified within crop ID, 70/15/15 approximate",
               "target_counts": counts, "split_counts": split_counts,
               "fields_written": len(rows), "health_labels": 0, "temporal_sequences": 0,
               "coordinates": "not exported; source sample centroids are not used", "seed": args.seed}
    (manifest_path.parent / "dataset_info.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__": main()
