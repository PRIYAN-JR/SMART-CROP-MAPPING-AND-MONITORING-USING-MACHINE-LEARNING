from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/raw/uav_small/soybean_health"
FILES = [
    ("Healthy_Soyabean.zip", "2f806a62-701c-43a2-9001-018c5ed57516", 341_468_700),
    ("Soyabean_Mosaic.zip", "079101b2-6130-4469-a47d-7581c33744fc", 1_085_291_631),
    ("Soyabean_Rust.zip", "95a75ac9-e100-424e-86f3-826a59b9c3b9", 1_828_803_832),
    ("Soyabean_Pest_Attack.zip", "7e3df128-9806-475e-a912-937da04371a4", 1_187_954_158),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    records = []
    for name, file_id, expected_size in FILES:
        path = DEST / name
        url = f"https://data.mendeley.com/public-files/datasets/hkbgh5s3b7/files/{file_id}/file_downloaded"
        if not path.is_file() or path.stat().st_size != expected_size:
            command = [
                "curl.exe", "--resolve", "data.mendeley.com:443:162.159.130.86", "-L", "--fail", "--show-error", "--retry", "20",
                "--retry-all-errors", "--retry-delay", "2", "-C", "-",
                "--output", str(path), url,
            ]
            print(f"Downloading/resuming {name} (expected {expected_size:,} bytes)", flush=True)
            subprocess.run(command, check=True)
        if path.stat().st_size != expected_size:
            raise RuntimeError(f"{name} has {path.stat().st_size:,} bytes; expected {expected_size:,}")
        record = {"file": name, "bytes": expected_size, "sha256": sha256(path), "url": url}
        records.append(record)
        print(f"Verified {name}: {expected_size:,} bytes; SHA-256 {record['sha256']}", flush=True)
    manifest = {
        "dataset": "MH-SoyaHealthVision UAV subset",
        "doi": "10.17632/hkbgh5s3b7.1",
        "license": "CC BY 4.0",
        "source_country": "India (Maharashtra)",
        "files": records,
    }
    (DEST / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("All four UAV health-category archives are downloaded and size-verified.", flush=True)


if __name__ == "__main__":
    main()

