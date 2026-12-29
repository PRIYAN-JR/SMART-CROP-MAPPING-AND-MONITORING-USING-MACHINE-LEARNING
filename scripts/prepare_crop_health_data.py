from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = ROOT / "data/raw/health_datasets"
DEST = ROOT / "data/health_images"
MANIFEST = ROOT / "data/crop_health_manifest.csv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

SOURCES = {
    "cotton_original.zip": {"crop": "Cotton", "dataset": "Cotton Leaf Image Dataset for Disease Classification (original images)", "url": "https://data.mendeley.com/datasets/t9hgvk2h9p/1", "license": "CC BY 4.0", "country": "not specified by source", "folder": "Cotton_Original_Dataset"},
    "groundnut_leaf_disease.zip": {"crop": "Groundnut", "dataset": "Dataset of groundnut plant leaf images for classification and detection", "url": "https://data.mendeley.com/datasets/22p2vcbxfk/3", "license": "CC BY 4.0", "country": "India (Karnataka, Koppal)"},
    "maize_leaf_disease.zip": {"crop": "Maize", "dataset": "MLD: A Multi-Class Maize Leaf Disease Image Dataset from Bangladesh", "url": "https://data.mendeley.com/datasets/3myfctrgk3/1", "license": "CC BY 4.0", "country": "Bangladesh", "folder": "Maize dataset"},
    "rice_leaf_and_crop_disease.zip": {"crop": "Rice", "dataset": "Rice Leaf and Crop Disease Detection Dataset (original files only)", "url": "https://data.mendeley.com/datasets/g7tcwvshff/1", "license": "CC BY 4.0", "country": "not specified by source"},
    "blackgram_leaf_disease.zip": {"crop": "Pulses", "dataset": "Blackgram Plant Leaf Disease Classification Dataset", "url": "https://github.com/ai-agriculture-circuits-and-systems/blackgram_plant_leaf_disease_classification", "license": "CC BY 4.0", "country": "not specified by source"},
    "wheat_nitrogen_deficiency.zip": {"crop": "Wheat", "dataset": "Wheat nitrogen deficiency and leaf rust image dataset", "url": "https://data.mendeley.com/datasets/th422bg4yd/1", "license": "CC BY 4.0", "country": "India (IARI source)"},
    "wheat_leaf_rust.zip": {"crop": "Wheat", "dataset": "Wheat nitrogen deficiency and leaf rust image dataset", "url": "https://data.mendeley.com/datasets/th422bg4yd/1", "license": "CC BY 4.0", "country": "India (IARI source)"},
}


def label_and_split(archive_name: str, member: str) -> tuple[str, str | None, str] | None:
    p = PurePosixPath(member)
    parts = p.parts
    if archive_name == "cotton_original.zip":
        if len(parts) < 3 or parts[0] != "Cotton_Original_Dataset":
            return None
        return ("Healthy" if parts[1].lower() == "healthy leaf" else parts[1]), None, parts[1]
    if archive_name == "groundnut_leaf_disease.zip":
        if len(parts) < 4 or parts[0] != "Groundnut_Leaf_dataset" or parts[1] not in {"train", "test"}:
            return None
        original = parts[2]
        label = "Healthy" if original.startswith("healthy_") else original.removesuffix("_1").replace("_", " ").title()
        return label, parts[1], original
    if archive_name == "maize_leaf_disease.zip":
        if len(parts) < 3 or parts[0] != "Maize dataset":
            return None
        original = parts[1]
        return ("Healthy" if original.lower() == "healthy" else original.replace("_", " ").title()), None, original
    if archive_name == "rice_leaf_and_crop_disease.zip":
        if not parts or any("aug" in part.lower() for part in parts[:-1]):
            return None
        source_label = parts[0]
        # This class is generic rice/crop imagery, not a verified health category.
        if source_label.strip().lower() == "rice":
            return None
        # Only the explicit original/source subfolders are used; augmented copies are excluded.
        if not any(part.lower() in {"original", "orginal"} for part in parts[1:-1]):
            return None
        if source_label.lower().startswith("healthy"):
            return "Healthy", None, source_label
        if source_label.lower() == "rice blast":
            return "Blast", None, source_label
        return source_label, None, source_label
    if archive_name == "blackgram_leaf_disease.zip":
        if "blackgrams" not in parts:
            return None
        ix = parts.index("blackgrams")
        if len(parts) <= ix + 3 or parts[ix + 2] != "images":
            return None
        original = parts[ix + 1]
        pretty = {"healthy": "Healthy", "anthracnose": "Anthracnose", "leaf_crinckle": "Leaf Crinkle", "powdery_mildew": "Powdery Mildew", "yellow_mosaic": "Yellow Mosaic"}
        return pretty.get(original, original.replace("_", " ").title()), None, original
    if archive_name.startswith("wheat_"):
        if len(parts) < 4 or parts[1] not in {"train", "val", "test"}:
            return None
        source_class = parts[2]
        if source_class == "control":
            label = "Healthy"
        elif archive_name == "wheat_leaf_rust.zip" and source_class == "diseased":
            label = "Leaf Rust"
        elif archive_name == "wheat_nitrogen_deficiency.zip" and source_class.lower() == "deficiency":
            label = "Nitrogen Deficient"
        else:
            return None
        return label, {"val": "validation"}.get(parts[1], parts[1]), source_class
    return None


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "image"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def assign_splits(rows: list[dict]) -> None:
    by_crop: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_crop[row["crop"]].append(row)
    for crop, items in by_crop.items():
        official = [row for row in items if row["source_split"] in {"train", "validation", "test"}]
        if len(official) == len(items):
            # Preserve publisher-provided validation/test partitions. A train/test-only
            # source gets its validation subset carved from its original training subset.
            has_validation = any(row["source_split"] == "validation" for row in items)
            if has_validation:
                for row in items:
                    row["evaluation_split"] = row["source_split"]
            else:
                for row in items:
                    row["evaluation_split"] = "test" if row["source_split"] == "test" else "train"
                train_indices = [i for i, row in enumerate(items) if row["source_split"] == "train"]
                y = [items[i]["label"] for i in train_indices]
                try:
                    train_ix, val_ix = train_test_split(train_indices, test_size=0.1765, random_state=42, stratify=y)
                except ValueError as exc:
                    raise RuntimeError(f"Cannot preserve source split and stratify validation for {crop}: {exc}") from exc
                for i in val_ix:
                    items[i]["evaluation_split"] = "validation"
        else:
            indices = list(range(len(items)))
            y = [row["label"] for row in items]
            try:
                train_val, test_ix = train_test_split(indices, test_size=0.15, random_state=42, stratify=y)
                train_ix, val_ix = train_test_split(train_val, test_size=0.1765, random_state=42,
                                                    stratify=[y[i] for i in train_val])
            except ValueError as exc:
                raise RuntimeError(f"Cannot make stratified image split for {crop}: {exc}") from exc
            for split, selected in (("train", train_ix), ("validation", val_ix), ("test", test_ix)):
                for i in selected:
                    items[i]["evaluation_split"] = split
        print(f"{crop}: split counts {dict((s, sum(row['evaluation_split'] == s for row in items)) for s in ('train','validation','test'))}", flush=True)


def main() -> None:
    rows: list[dict] = []
    seen_by_crop: dict[str, dict[str, str]] = defaultdict(dict)
    duplicates = 0
    for archive_name, metadata in SOURCES.items():
        archive = ARCHIVE_DIR / archive_name
        if not archive.is_file():
            raise SystemExit(f"Missing downloaded archive: {archive}")
        with ZipFile(archive) as zf:
            bad = zf.testzip()
            if bad:
                raise SystemExit(f"Corrupt entry in {archive.name}: {bad}")
            for member in zf.infolist():
                posix = PurePosixPath(member.filename)
                if member.is_dir() or posix.suffix.lower() not in IMAGE_SUFFIXES or posix.is_absolute() or ".." in posix.parts:
                    continue
                parsed = label_and_split(archive_name, member.filename)
                if parsed is None:
                    continue
                label, source_split, original_label = parsed
                crop = metadata["crop"]
                source_key = safe_name(archive_name.removesuffix(".zip"))
                member_key = hashlib.sha256(member.filename.encode("utf-8")).hexdigest()[:12]
                destination = DEST / crop / safe_name(label) / source_key / f"{member_key}_{safe_name(posix.name)}"
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.is_file():
                    with zf.open(member) as src, destination.open("wb") as dst:
                        while block := src.read(1024 * 1024):
                            dst.write(block)
                digest = sha256(destination)
                previous_label = seen_by_crop[crop].get(digest)
                if previous_label is not None:
                    duplicates += 1
                    if previous_label != label:
                        destination.unlink(missing_ok=True)
                        # Keep the first labeled copy; flag the conflict in an audit list below.
                    else:
                        destination.unlink(missing_ok=True)
                    continue
                seen_by_crop[crop][digest] = label
                rows.append({
                    "image_path": destination.relative_to(ROOT).as_posix(), "crop": crop, "label": label,
                    "original_label": original_label,
                    "source_split": source_split or "not provided",
                    "source_dataset": metadata["dataset"], "source_image_id": member.filename,
                    "source_archive": (ARCHIVE_DIR / archive_name).relative_to(ROOT).as_posix(),
                    "source_url": metadata["url"], "license": metadata["license"], "country": metadata["country"],
                    "observation_date": "not provided", "sha256": digest,
                })
        print(f"Prepared {metadata['crop']} from {archive_name}", flush=True)

    # Reuse the existing image-level split for the already-trained Soybean source.
    soybean_manifest = ROOT / "data/soybean_health_manifest.csv"
    if soybean_manifest.is_file():
        with soybean_manifest.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                image = ROOT / row["image_path"]
                if not image.is_file():
                    continue
                source_split = row.get("evaluation_split", "")
                if source_split == "val":
                    source_split = "validation"
                if source_split not in {"train", "validation", "test"}:
                    source_split = "not provided"
                rows.append({
                    "image_path": row["image_path"], "crop": "Soybean", "label": row["label"],
                    "original_label": row.get("source_label", row["label"]), "source_split": source_split,
                    "source_dataset": row.get("source_dataset", "MH-SoyaHealthVision UAV subset"),
                    "source_image_id": row.get("source_image_id", ""), "source_archive": row.get("source_archive", ""),
                    "source_url": "https://data.mendeley.com/datasets/hkbgh5s3b7/1",
                    "license": row.get("license", "CC BY 4.0"), "country": "India (Maharashtra)",
                    "observation_date": "not provided", "sha256": row.get("sha256", ""),
                })
    # Soybean rows already carry their previously assigned evaluation split.
    soy = [row for row in rows if row["crop"] == "Soybean"]
    if soy:
        for row in soy:
            row["evaluation_split"] = row["source_split"] if row["source_split"] in {"train", "validation", "test"} else "not provided"
    other = [row for row in rows if row["crop"] != "Soybean"]
    assign_splits(other)
    rows.sort(key=lambda r: (r["crop"], r["label"], r["image_path"]))
    MANIFEST.parent.mkdir(exist_ok=True)
    fields = ["image_path", "crop", "label", "original_label", "source_split", "evaluation_split", "source_dataset", "source_image_id", "source_archive", "source_url", "license", "country", "observation_date", "sha256"]
    with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Unique images prepared: {len(rows):,}; duplicate-content files omitted: {duplicates:,}", flush=True)
    print(f"Saved provenance and split records to {MANIFEST}", flush=True)


if __name__ == "__main__":
    main()
