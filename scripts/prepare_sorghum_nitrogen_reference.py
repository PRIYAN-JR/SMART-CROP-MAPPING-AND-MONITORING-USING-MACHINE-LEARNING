from __future__ import annotations

import csv
import io
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/uav_small/sorghum_icrisat/sorghum_uav_rgb.zip"
OUTPUT = ROOT / "data/sorghum_uav_nitrogen_reference.csv"
PREFIX = "UAV-RGB images for N prediction in rabi sorghum/"
LABEL_FILES = [
    ("trainval", "rabi 2021-22/Groundtruth_rabi2021-22_TRAIN.csv"),
    ("test1", "rabi 2021-22/Groundtruth_rabi2021-22_TEST1.csv"),
    ("test2", "rabi 2022-23/Groundtruth_rabi2022-23_TEST2.csv"),
]


def main() -> None:
    rows = []
    with ZipFile(ARCHIVE) as zf:
        for split, source_file in LABEL_FILES:
            source_path = PREFIX + source_file
            frame = pd.read_csv(io.BytesIO(zf.read(source_path)))
            if not {"SEASON", "DATE", "NITROGEN"}.issubset(frame.columns):
                raise SystemExit(f"Missing expected ground-truth columns: {source_path}")
            for index, record in frame.iterrows():
                rows.append({
                    "season": str(record["SEASON"]).strip(),
                    "source_date": str(record["DATE"]).strip(),
                    "nitrogen_percent": float(record["NITROGEN"]),
                    "source_partition": split,
                    "source_row_index": index + 1,
                    "image_filename": "",
                    "plot_id": "",
                })
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} lab measurements, preserving source dates and leaving image/plot IDs blank: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
