"""Extract the selected small UAV datasets and build a provenance manifest.

This deliberately records missing dates, field coordinates, and train/validation/
test splits as blank. Those fields are not present for every source observation.
"""
from __future__ import annotations

import csv
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "uav_small"
IMAGES = ROOT / "data" / "images"
MANIFEST = ROOT / "data" / "manifest.csv"

FIELDS = [
    "image_path",
    "label",
    "original_label",
    "source_dataset",
    "source_archive",
    "source_image_id",
    "field_group_id",
    "observed_at",
    "sequence_id",
    "latitude",
    "longitude",
    "split",
    "license",
]


def add_row(rows: list[dict[str, str]], **values: str) -> None:
    rows.append({field: values.get(field, "") for field in FIELDS})


def extract_rice(rows: list[dict[str, str]]) -> None:
    archive = RAW / "rice_rigad" / "rice_seedling_dataset.zip"
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            member = Path(info.filename)
            if info.is_dir() or "__MACOSX" in member.parts or member.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            parts = [part.strip() for part in member.parts if part.strip()]
            if len(parts) < 3:
                continue
            source_label = re.sub(r"^\d+\.\s*", "", parts[-2]).strip().lower()
            # RiGaD's first two folders explicitly identify rice seedlings.
            # Its "undefined objects" folder is retained with no crop label.
            crop_label = "Rice" if source_label in {"single rice seed plants", "clustered rice seed plants"} else ""
            relative = Path("RiGaD", *parts[-2:])
            destination = IMAGES / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, destination.open("wb") as dst:
                dst.write(src.read())
            add_row(
                rows,
                image_path=destination.relative_to(ROOT).as_posix(),
                label=crop_label,
                original_label=source_label,
                source_dataset="RiGaD Rice UAV Dataset",
                source_archive="data/raw/uav_small/rice_rigad/rice_seedling_dataset.zip",
                source_image_id=member.as_posix(),
                license="CC BY 4.0",
            )


def bean_original_label(image_number: int, year: int) -> str:
    if year == 2022:
        if image_number <= 60:
            return "Control (non-inoculated)"
        if image_number <= 96:
            return "Common Bacterial Blight (CBB) inoculation"
        return "Angular Leaf Spot (ALS) inoculation; unsuccessful per README"
    if image_number <= 36:
        return "Control (non-inoculated)"
    if image_number <= 72:
        return "Common Bacterial Blight (CBB) inoculation - Block 1"
    return "Common Bacterial Blight (CBB) inoculation - Block 2"


def extract_beans(rows: list[dict[str, str]]) -> None:
    for year in (2022, 2023, 2024):
        archive = RAW / "common_bean" / f"common_bean_{year}.zip"
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                member = Path(info.filename)
                if info.is_dir() or member.suffix.lower() != ".png":
                    continue
                parts = member.parts
                # Archive paths follow YEAR/YEAR_MM_DD/YEAR_MM_DD_00_00_PLOT.png.
                match = re.match(r"\d{4}_(\d{2})_(\d{2})_\d+_\d+_(\d+)\.png$", member.name)
                if not match or len(parts) < 3:
                    continue
                month, day, plot_number = match.groups()
                observed_at = f"{year}-{month}-{day}"
                destination = IMAGES / "CommonBean" / str(year) / member.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, destination.open("wb") as dst:
                    dst.write(src.read())
                add_row(
                    rows,
                    image_path=destination.relative_to(ROOT).as_posix(),
                    label="Pulses",
                    original_label=bean_original_label(int(plot_number), year),
                    source_dataset="Common Bean RGB Imagery Dataset",
                    source_archive=f"data/raw/uav_small/common_bean/common_bean_{year}.zip",
                    source_image_id=member.as_posix(),
                    field_group_id=f"common-bean-{year}-plot-{plot_number}",
                    observed_at=observed_at,
                    sequence_id=f"common-bean-{year}-plot-{plot_number}",
                    license="CC BY 4.0",
                )


def main() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    extract_rice(rows)
    extract_beans(rows)
    with MANIFEST.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} image records to {MANIFEST}")
    print(f"Extracted {sum(row['source_dataset'].startswith('RiGaD') for row in rows)} RiGaD images")
    print(f"Extracted {sum(row['source_dataset'].startswith('Common Bean') for row in rows)} common bean images")
    print("Coordinates and train/validation/test splits are blank where source data does not provide defensible values.")


if __name__ == "__main__":
    main()
