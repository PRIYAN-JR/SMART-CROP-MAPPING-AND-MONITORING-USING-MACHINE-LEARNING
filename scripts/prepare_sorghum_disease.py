from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/health/sorghum_disease_mendeley/Sorghum_Disease_Image_Dataset.zip"
DEST = ROOT / "data/health_images/Sorghum"
MANIFEST = ROOT / "data/crop_health_manifest.csv"
SOURCE_URL = "https://data.mendeley.com/datasets/fgb3cmfrg2/1"
LICENSE = "CC BY 4.0"
ALLOWED = {".jpg", ".jpeg", ".png"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(f"Missing downloaded source archive: {SOURCE}")
    DEST.mkdir(parents=True, exist_ok=True)
    existing = []
    with SOURCE.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    with zipfile.ZipFile(SOURCE) as archive:
        for entry in archive.infolist():
            if entry.is_dir() or Path(entry.filename).suffix.lower() not in ALLOWED:
                continue
            parts = PurePosixPath(entry.filename.replace("\\", "/")).parts
            if len(parts) < 2:
                continue
            label = parts[-2]
            relative = Path(label) / Path(parts[-1]).name
            target = (DEST / relative).resolve()
            if not target.is_relative_to(DEST.resolve()):
                raise RuntimeError(f"Unsafe archive path: {entry.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != entry.file_size:
                with archive.open(entry) as source, target.open("wb") as output:
                    while block := source.read(1024 * 1024):
                        output.write(block)
            existing.append({
                "image_path": target.relative_to(ROOT).as_posix(),
                "label": label,
                "original_label": label,
                "source_image_id": entry.filename,
                "sha256": sha256(target),
            })

    # Remove exact duplicate files before assigning evaluation splits.
    unique_by_hash: dict[str, dict] = {}
    for row in existing:
        unique_by_hash.setdefault(row["sha256"], row)
    rows = list(unique_by_hash.values())
    labels = [row["label"] for row in rows]
    indices = list(range(len(rows)))
    train_val, test = train_test_split(indices, test_size=0.15, random_state=42, stratify=labels)
    train, validation = train_test_split(
        train_val, test_size=0.1765, random_state=42,
        stratify=[labels[index] for index in train_val],
    )
    split_for = {index: "train" for index in train}
    split_for.update({index: "validation" for index in validation})
    split_for.update({index: "test" for index in test})

    fields = ["image_path", "crop", "label", "original_label", "source_split", "evaluation_split",
              "source_dataset", "source_image_id", "source_archive", "source_url", "license",
              "country", "observation_date", "sha256"]
    other_rows = []
    if MANIFEST.is_file():
        with MANIFEST.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            for values in reader:
                # Discard malformed rows from any interrupted append and rebuild Sorghum
                # rows from the source archive below. Keep all valid earlier crop records.
                if len(values) == len(fields) and values[1] != "Sorghum":
                    other_rows.append(dict(zip(fields, values)))
    with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(other_rows)
        for index, row in enumerate(rows):
            writer.writerow({
                **row, "crop": "Sorghum", "source_split": "not provided",
                "evaluation_split": split_for[index],
                "source_dataset": "Sorghum Disease Image Dataset (Mendeley Data)",
                "source_archive": SOURCE.relative_to(ROOT).as_posix(),
                "source_url": SOURCE_URL, "license": LICENSE,
                "country": "not specified by source", "observation_date": "not provided",
            })
    summary = {
        "source_url": SOURCE_URL, "license": LICENSE, "archive_sha256": archive_hash,
        "archive_bytes": SOURCE.stat().st_size, "archive_images": len(existing),
        "unique_images": len(rows), "exact_duplicate_images_excluded": len(existing) - len(rows),
        "classes": {label: sum(row["label"] == label for row in rows) for label in sorted(set(labels))},
        "evaluation_split_counts": {name: sum(value == name for value in split_for.values())
                                     for name in ("train", "validation", "test")},
        "healthy_class_present": False,
        "split_method": "Exact duplicate files removed by SHA-256, then stratified random image split 70/15/15; no verified field IDs supplied.",
    }
    (SOURCE.parent / "prepared_manifest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
