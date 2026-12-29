from __future__ import annotations

import csv
import hashlib
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/uav_small/soybean_health"
DEST = ROOT / "data/health_images/Soybean"
MANIFEST = ROOT / "data/soybean_health_manifest.csv"
ARCHIVES = {
    "Healthy": "Healthy_Soyabean.zip",
    "Mosaic disease": "Soyabean_Mosaic.zip",
    "Rust disease": "Soyabean_Rust.zip",
    "Pest attack": "Soyabean_Pest_Attack.zip",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    records = []
    seen = set()
    for label, archive_name in ARCHIVES.items():
        archive = SOURCE / archive_name
        if not archive.is_file():
            raise SystemExit(f"Missing source archive: {archive}")
        if not zipfile.is_zipfile(archive):
            print(f"Skipping incomplete archive for now: {archive.name}", flush=True)
            continue
        output_dir = DEST / label
        output_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                relative = PurePosixPath(member.filename)
                if member.is_dir() or Path(relative.name).suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unsafe archive path: {member.filename}")
                digest = hashlib.sha256()
                output = output_dir / archive.stem / Path(*relative.parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                if output.exists():
                    with output.open("rb") as existing:
                        while block := existing.read(1024 * 1024):
                            digest.update(block)
                else:
                    with bundle.open(member) as source, output.open("wb") as target:
                        while block := source.read(1024 * 1024):
                            digest.update(block)
                            target.write(block)
                content_hash = digest.hexdigest()
                if content_hash in seen:
                    output.unlink()
                    continue
                seen.add(content_hash)
                records.append({
                    "image_path": output.relative_to(ROOT).as_posix(),
                    "label": label,
                    "source_dataset": "MH-SoyaHealthVision UAV subset",
                    "source_archive": archive.relative_to(ROOT).as_posix(),
                    "source_image_id": member.filename,
                    "source_crop": "Soybean",
                    "source_country": "India (Maharashtra)",
                    "source_label": label,
                    "license": "CC BY 4.0",
                    "source_doi": "10.17632/hkbgh5s3b7.1",
                    "sha256": content_hash,
                })
        print(f"Prepared {label}: {sum(row['label'] == label for row in records):,} unique images", flush=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]) if records else ["image_path", "label"])
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {len(records):,} image records to {MANIFEST}", flush=True)


if __name__ == "__main__":
    main()

