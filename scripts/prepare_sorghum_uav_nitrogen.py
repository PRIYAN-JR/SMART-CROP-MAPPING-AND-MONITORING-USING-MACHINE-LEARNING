from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import datetime
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/uav_small/sorghum_icrisat/sorghum_uav_rgb.zip"
DEST = ROOT / "data/sorghum_uav_nitrogen"
MANIFEST = ROOT / "data/sorghum_uav_nitrogen_manifest.csv"
PREFIX = "UAV-RGB images for N prediction in rabi sorghum/"
LICENSE = "CC BY 4.0"

SPLITS = [
    ("train", "rabi 2021-22/Train", "rabi 2021-22/Groundtruth_rabi2021-22_TRAIN.csv", "trainval"),
    ("test1", "rabi 2021-22/Test1", "rabi 2021-22/Groundtruth_rabi2021-22_TEST1.csv", "test1"),
    ("test2", "rabi 2022-23/Test2", "rabi 2022-23/Groundtruth_rabi2022-23_TEST2.csv", "test2"),
]


def date_to_iso(value: str, season: str) -> str:
    value = value.strip()
    for fmt in ("%d-%m-%Y", "%d-%m-%y"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass
    if re.fullmatch(r"\d{1,2}-[A-Za-z]{3}", value):
        year = 2021 if "2021" in season else 2022
        return datetime.strptime(f"{value}-{year}", "%d-%b-%Y").date().isoformat()
    raise ValueError(f"Unrecognized source date {value!r} in {season}")


def digest_and_extract(zf: ZipFile, member: str, output: Path) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with zf.open(member) as src, output.open("wb") as dst:
        while block := src.read(1024 * 1024):
            digest.update(block)
            dst.write(block)
    return digest.hexdigest()


def main() -> None:
    if not ARCHIVE.is_file():
        raise SystemExit(f"Missing verified Sorghum UAV archive: {ARCHIVE}")
    rows: list[dict] = []
    with ZipFile(ARCHIVE) as zf:
        bad = zf.testzip()
        if bad:
            raise SystemExit(f"Corrupt archive member: {bad}")
        members = set(zf.namelist())
        readme_member = PREFIX + "readme.txt"
        readme = zf.read(readme_member).decode("utf-8", errors="replace")
        (DEST / "source_readme.txt").parent.mkdir(parents=True, exist_ok=True)
        (DEST / "source_readme.txt").write_text(readme, encoding="utf-8")

        for split, image_folder, csv_file, official_split in SPLITS:
            csv_member = PREFIX + csv_file
            table = pd.read_csv(io.BytesIO(zf.read(csv_member)))
            if not {"SEASON", "DATE", "NITROGEN"}.issubset(table.columns):
                raise SystemExit(f"Unexpected label columns in {csv_file}: {list(table.columns)}")
            files: list[str] = []
            for member in members:
                posix = PurePosixPath(member)
                if member.startswith(PREFIX + image_folder + "/") and posix.suffix.lower() == ".png":
                    if posix.name.startswith("._"):
                        continue
                    files.append(member)
            indexed = {}
            for member in files:
                match = re.fullmatch(r"image(\d+)\.png", PurePosixPath(member).name, flags=re.IGNORECASE)
                if not match:
                    raise SystemExit(f"Unexpected Sorghum image filename; cannot map by source row: {member}")
                index = int(match.group(1))
                if index in indexed:
                    raise SystemExit(f"Duplicate numbered image {index} in {image_folder}")
                indexed[index] = member
            expected = set(range(1, len(table) + 1))
            if set(indexed) != expected:
                raise SystemExit(f"Cannot justify row-number pairing for {image_folder}: {len(table)} labels, image IDs {min(indexed, default=0)}..{max(indexed, default=0)}")
            if len(indexed) != len(table):
                raise SystemExit(f"Label/image count mismatch for {image_folder}: {len(table)} vs {len(indexed)}")

            split_rows = []
            for ordinal, (_, label_row) in enumerate(table.iterrows(), start=1):
                season = str(label_row["SEASON"]).strip()
                source_date = str(label_row["DATE"]).strip()
                nitrogen = float(label_row["NITROGEN"])
                if not 0 <= nitrogen <= 10:
                    raise SystemExit(f"Out-of-range source nitrogen value at row {ordinal}: {nitrogen}")
                member = indexed[ordinal]
                safe_rel = Path("images") / split / f"image{ordinal:03d}.png"
                output = DEST / safe_rel
                sha = digest_and_extract(zf, member, output)
                source_split = "train" if split == "train" else "test"
                split_rows.append({
                    "image_path": (DEST / safe_rel).relative_to(ROOT).as_posix(),
                    "crop": "Sorghum", "target_nitrogen_percent": nitrogen, "original_label": str(label_row["NITROGEN"]),
                    "season": season, "observation_date": date_to_iso(source_date, season),
                    "source_observation_date": source_date, "source_split": source_split,
                    "evaluation_split": "", "split_name": split, "source_group": split,
                    "source_dataset": "RGB images of sorghum fields gathered by UAV flights",
                    "source_image_id": PurePosixPath(member).name, "source_row_index": ordinal,
                    "label_image_mapping": "CSV row ordinal matched to complete image1..imageN sequence; row-wise association inferred from one-to-one count and source description; source CSV does not contain filename IDs",
                    "source_archive": ARCHIVE.relative_to(ROOT).as_posix(),
                    "source_url": "https://zenodo.org/records/13733947", "license": LICENSE,
                    "country": "India (ICRISAT, Patancheru, Telangana)", "sha256": sha,
                    "official_source_partition": official_split,
                })
            if split == "train":
                indices = list(range(len(split_rows)))
                labels = [row["observation_date"] for row in split_rows]
                train_ix, val_ix = train_test_split(indices, test_size=0.20, random_state=42, stratify=labels)
                train_set, val_set = set(train_ix), set(val_ix)
                for i, row in enumerate(split_rows):
                    row["evaluation_split"] = "train" if i in train_set else "validation"
            else:
                for row in split_rows:
                    row["evaluation_split"] = split
            rows.extend(split_rows)
            print(f"{split}: {len(split_rows)} source images and {len(split_rows)} labels; evaluation partitions {dict((key, sum(r['evaluation_split']==key for r in split_rows)) for key in ('train','validation','test1','test2'))}", flush=True)

    fields = list(rows[0])
    with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    notes = {
        "dataset": "RGB images of sorghum fields gathered by UAV flights",
        "source": "https://zenodo.org/records/13733947",
        "license": LICENSE,
        "archive_sha256": "08db36d81b22c568a4ffda889ace5a87ee6b541f4bc9f218bcc08fe39f19e1ea",
        "image_label_pairing": "The source CSV contains no filename column. Each official folder has a complete image1.png..imageN.png series and exactly N ground-truth rows; rows are paired by numeric order. This association is explicitly inferred and documented in every manifest row.",
        "split": "2021-22 Train images split into stratified 80/20 train/validation by observation date (seed 42); official Test1 retained; 2022-23 Test2 held as independent season.",
        "limitations": ["The dataset gives no plot IDs, so this project cannot group repeated images from the same plot across train/validation.", "Nitrogen content is a measured biomass trait (%N), not a disease or overall crop-health diagnosis.", "Ordinal image/CSV association is inferred from one-to-one counts and image numbering because the CSV omits filenames; inspect the manifest before treating results as field-ready."],
        "images": len(rows),
    }
    (DEST / "dataset_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(f"Extracted {len(rows)} images; saved {MANIFEST}", flush=True)


if __name__ == "__main__":
    main()
