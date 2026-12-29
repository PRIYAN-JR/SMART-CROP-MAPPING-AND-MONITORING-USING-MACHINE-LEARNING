from __future__ import annotations

import csv
import hashlib
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCES = {
    "sorghum": DATA / "raw/uav_small/sorghum_icrisat/sorghum_uav_rgb.zip",
    "groundnut": DATA / "raw/uav_small/groundnut_peanut/groundnut_peanut_uav.zip",
    "cotton": DATA / "raw/uav_small/cotton_cofly/cotton_cofly_uav.zip",
}
OUTPUT = DATA / "uav_new_three_crop_manifest.csv"
FIELDS = [
    "image_path", "label", "original_label", "source_dataset", "source_archive",
    "source_image_id", "field_group_id", "observed_at", "sequence_id", "latitude",
    "longitude", "split", "license", "source_country", "split_group_id",
    "capture_type", "image_bands", "source_season", "source_split", "source_task",
    "source_metadata", "source_annotation_available", "capture_timestamp", "altitude_m",
]
LICENSE = "CC BY 4.0"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MACOSX_PREFIX = "__MACOSX/"


def valid_member(name: str) -> bool:
    normalized = name.replace("\\", "/")
    path = PurePosixPath(normalized)
    return not path.is_absolute() and ".." not in path.parts and not normalized.startswith(MACOSX_PREFIX)


def rgb_image(zf: ZipFile, name: str) -> bool:
    try:
        with zf.open(name) as handle, Image.open(handle) as image:
            image.verify()
        with zf.open(name) as handle, Image.open(handle) as image:
            return image.mode in {"RGB", "RGBA"} and image.width >= 64 and image.height >= 64
    except Exception:
        return False


def extract_original(zf: ZipFile, member_name: str, source_name: str, extension: str) -> str:
    key = hashlib.sha256(member_name.encode("utf-8")).hexdigest()[:20]
    folder = DATA / "images" / source_name
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{key}{extension.lower()}"
    if not destination.is_file():
        with zf.open(member_name) as source, destination.open("wb") as output:
            while block := source.read(1024 * 1024):
                output.write(block)
    return destination.relative_to(ROOT).as_posix()


def sorghum_rows() -> list[dict]:
    archive = SOURCES["sorghum"]
    if not archive.is_file():
        raise FileNotFoundError(archive)
    rows = []
    with ZipFile(archive) as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if info.is_dir() or not valid_member(name) or Path(name).suffix.lower() != ".png":
                continue
            parts = name.split("/")
            if len(parts) < 4 or parts[-2].lower() not in {"train", "test1", "test2"}:
                continue
            if not rgb_image(zf, info.filename):
                continue
            source_split = parts[-2]
            season = parts[-3]
            model_split = {"train": "train", "test1": "val", "test2": "test"}[source_split.lower()]
            relative = extract_original(zf, info.filename, "Sorghum_ICRISAT", ".png")
            rows.append({
                "image_path": relative,
                "label": "Sorghum",
                "original_label": "Sorghum (crop-level source identity); N trait labels remain in the source CSV",
                "source_dataset": "ICRISAT Sorghum UAV RGB dataset",
                "source_archive": archive.relative_to(ROOT).as_posix(),
                "source_image_id": info.filename,
                "field_group_id": "",
                "observed_at": "",
                "sequence_id": f"sorghum_{hashlib.sha1(info.filename.encode()).hexdigest()[:16]}",
                "latitude": "",
                "longitude": "",
                "split": model_split,
                "license": LICENSE,
                "source_country": "India (ICRISAT, Patancheru, Telangana)",
                "split_group_id": f"sorghum_source_image_{hashlib.sha1(info.filename.encode()).hexdigest()[:16]}",
                "capture_type": "UAV RGB plot image derived from field-flight orthomosaics",
                "image_bands": "Red, Green, Blue",
                "source_season": season,
                "source_split": source_split,
                "source_task": "Sorghum crop imagery; source study measures canopy nitrogen",
                "source_metadata": "Source archive contains season/date/N CSVs; no explicit filename-to-row or plot-ID mapping, so dates and N values are not attached to individual image records.",
                "source_annotation_available": "Nitrogen ground-truth CSV included in the source archive; row mapping not used",
                "capture_timestamp": "",
                "altitude_m": "",
            })
    if len(rows) != 470:
        raise RuntimeError(f"Expected 470 RGB sorghum plot images outside macOS metadata; found {len(rows)}")
    return rows


def groundnut_rows() -> list[dict]:
    archive = SOURCES["groundnut"]
    if not archive.is_file():
        raise FileNotFoundError(archive)
    groups: dict[str, dict] = {}
    with ZipFile(archive) as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            lower = name.lower()
            if info.is_dir() or not valid_member(name) or "/rgb/" not in lower or Path(name).suffix.lower() != ".png":
                continue
            if not rgb_image(zf, info.filename):
                continue
            # Decode pixels for exact-content deduplication across repeated plot exports.
            with zf.open(info.filename) as handle, Image.open(handle) as image:
                rgb = image.convert("RGB")
                content_hash = hashlib.sha256(f"{rgb.width}x{rgb.height}".encode() + rgb.tobytes()).hexdigest()
            task = "Growth habit" if "growth-habit-dataset" in lower else "Mainstem prominence" if "mainstem-prominence-dataset" in lower else ""
            if not task:
                continue
            path_parts = name.split("/")
            source_split = next((part.lower() for part in path_parts if part.lower() in {"train", "test"}), "")
            trait = path_parts[-2]
            record = groups.get(content_hash)
            if record is None:
                relative = extract_original(zf, info.filename, "Groundnut_UGA", ".png")
                record = groups[content_hash] = {
                    "image_path": relative,
                    "source_image_ids": [],
                    "original_labels": [],
                    "source_splits": set(),
                    "source_tasks": set(),
                    "source_test": False,
                    "content_hash": content_hash,
                }
            record["source_image_ids"].append(info.filename)
            record["original_labels"].append(f"{task}: {trait}")
            record["source_splits"].add(source_split)
            record["source_tasks"].add(task)
            record["source_test"] |= source_split == "test"
    rows = []
    for content_hash, record in sorted(groups.items()):
        # Honor the source's test fold if a pixel-identical image occurs in both folds.
        source_split_values = sorted(value for value in record["source_splits"] if value)
        if record["source_test"]:
            split = "test"
        else:
            split = "val" if int(content_hash[:8], 16) % 10 == 0 else "train"
        rows.append({
            "image_path": record["image_path"],
            "label": "Groundnut",
            "original_label": "; ".join(sorted(set(record["original_labels"]))),
            "source_dataset": "University of Georgia Peanut UAV RGB plot dataset",
            "source_archive": archive.relative_to(ROOT).as_posix(),
            "source_image_id": "; ".join(sorted(set(record["source_image_ids"]))),
            "field_group_id": "",
            "observed_at": "",
            "sequence_id": f"groundnut_{content_hash[:16]}",
            "latitude": "",
            "longitude": "",
            "split": split,
            "license": LICENSE,
            "source_country": "United States (University of Georgia, Georgia)",
            "split_group_id": f"groundnut_rgb_content_{content_hash[:16]}",
            "capture_type": "UAV RGB plot-level image",
            "image_bands": "Red, Green, Blue",
            "source_season": "2022 growing season",
            "source_split": "; ".join(source_split_values),
            "source_task": "; ".join(sorted(record["source_tasks"])),
            "source_metadata": "Peanut growth-habit and mainstem-prominence trait folders are preserved; crop label is Groundnut from the dataset identity.",
            "source_annotation_available": "",
            "capture_timestamp": "",
            "altitude_m": "",
        })
    if not rows:
        raise RuntimeError("No true RGB groundnut images found in the archive")
    return rows


GPS_RE = re.compile(r"Lat=([-+]?\d+(?:\.\d+)?),Lon=([-+]?\d+(?:\.\d+)?),Alt=([-+]?\d+(?:\.\d+)?)")
DATE_RE = re.compile(r"_DATE_(\d{2})_(\d{2})_(\d{4})_(\d{2})_(\d{2})_(\d{2})")


def cotton_rows() -> list[dict]:
    archive = SOURCES["cotton"]
    if not archive.is_file():
        raise FileNotFoundError(archive)
    rows = []
    with ZipFile(archive) as zf:
        members = [info for info in zf.infolist() if not info.is_dir() and valid_member(info.filename.replace("\\", "/"))
                   and info.filename.replace("\\", "/").lower().startswith("cofly-weeddb/images/")
                   and Path(info.filename).suffix.lower() in IMAGE_EXTENSIONS]
        mask_names = {Path(info.filename.replace("\\", "/")).name.lower() for info in zf.infolist()
                      if not info.is_dir() and info.filename.replace("\\", "/").lower().startswith("cofly-weeddb/labels/")}
        for info in members:
            if not rgb_image(zf, info.filename):
                continue
            name = info.filename.replace("\\", "/")
            basename = Path(name).name
            gps = GPS_RE.search(basename)
            date = DATE_RE.search(basename)
            if not gps or not date:
                raise RuntimeError(f"Cotton source filename lacks its embedded GPS/date fields: {basename}")
            lat, lon, altitude = map(float, gps.groups())
            day, month, year, hour, minute, second = map(int, date.groups())
            captured = datetime(year, month, day, hour, minute, second)
            # Coarse spatial blocks are derived from embedded source GPS; they are not plot IDs.
            block = f"cofly_spatial_{math.floor(lat / 0.0005)}_{math.floor(lon / 0.0005)}"
            relative = extract_original(zf, info.filename, "Cotton_CoFly", ".png")
            rows.append({
                "image_path": relative,
                "label": "Cotton",
                "original_label": "Cotton field scene (source crop context); weed masks do not annotate cotton plants",
                "source_dataset": "CoFly-WeedDB cotton-field UAV RGB dataset",
                "source_archive": archive.relative_to(ROOT).as_posix(),
                "source_image_id": name,
                "field_group_id": "",
                "observed_at": captured.date().isoformat(),
                "sequence_id": f"cotton_{hashlib.sha1(name.encode()).hexdigest()[:16]}",
                "latitude": lat,
                "longitude": lon,
                "split": "",
                "license": LICENSE,
                "source_country": "Greece (Larissa)",
                "split_group_id": block,
                "capture_type": "DJI Phantom 4 Pro UAV RGB, coverage flight at approximately 5 m",
                "image_bands": "Red, Green, Blue",
                "source_season": "",
                "source_split": "",
                "source_task": "Cotton-field weed detection; crop label is source field context",
                "source_metadata": "Coordinates and capture timestamp parsed directly from the original source filename.",
                "source_annotation_available": "Paired weed mask" if basename.lower() in mask_names else "No paired mask",
                "capture_timestamp": captured.isoformat(),
                "altitude_m": altitude,
            })
    if len(rows) != 366:
        raise RuntimeError(f"Expected 366 original RGB source frames; found {len(rows)}")
    return rows


def main() -> None:
    rows = sorghum_rows() + groundnut_rows() + cotton_rows()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Created {OUTPUT.relative_to(ROOT)}")
    for label in ("Sorghum", "Groundnut", "Cotton"):
        group = [row for row in rows if row["label"] == label]
        print(f"{label}: {len(group):,} verified RGB source images; model splits: ")
        print("  " + str({split: sum(row["split"] == split for row in group) for split in ("train", "val", "test")}))
        print(f"  dates with direct source mappings: {sum(bool(row['observed_at']) for row in group):,}; rows with coordinates: {sum(bool(row['latitude']) for row in group):,}")
    print("No paper figures, pseudo-RGB, masks, overlays, or satellite imagery were used as classifier inputs.")


if __name__ == "__main__":
    main()
