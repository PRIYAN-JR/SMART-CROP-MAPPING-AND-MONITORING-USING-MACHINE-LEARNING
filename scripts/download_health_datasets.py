from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/raw/health_datasets"
SOURCES = [
    {
        "crop": "Cotton",
        "dataset": "Cotton Leaf Image Dataset for Disease Classification (original images only)",
        "doi": "10.17632/t9hgvk2h9p.1",
        "url": "https://data.mendeley.com/public-files/datasets/t9hgvk2h9p/files/a3bc3269-5c19-4394-824b-50be764a27c4/file_downloaded",
        "name": "cotton_original.zip",
        "bytes": 60_910_234,
        "sha256": "f1c666c029d7284e86f79597154bfb5270efd79d4fd352a7b2803ccdd1bbc4c3",
        "resolve": "data.mendeley.com:443:162.159.130.86",
    },
    {
        "crop": "Groundnut",
        "dataset": "Dataset of groundnut plant leaf images for classification and detection",
        "doi": "10.17632/22p2vcbxfk.3",
        "url": "https://data.mendeley.com/public-files/datasets/22p2vcbxfk/files/77344123-bac8-44b6-983b-9063fb16a31a/file_downloaded",
        "name": "groundnut_leaf_disease.zip",
        "bytes": 117_033_315,
        "sha256": "b15a69b3ce431ae239e96d94fd2d68b02f6a4fb95e70c7c419c8860e42b387c3",
        "resolve": "data.mendeley.com:443:162.159.130.86",
    },
    {
        "crop": "Maize",
        "dataset": "MLD: A Multi-Class Maize Leaf Disease Image Dataset from Bangladesh",
        "doi": "10.17632/3myfctrgk3.1",
        "url": "https://data.mendeley.com/public-files/datasets/3myfctrgk3/files/691a1e78-dd69-43ee-a624-77df3e2f6a84/file_downloaded",
        "name": "maize_leaf_disease.zip",
        "bytes": 27_340_926,
        "sha256": "f15846ec615e6239ea9e282beb0b5506edfec1fb19975dad01df4a5942d1633f",
        "resolve": "data.mendeley.com:443:162.159.130.86",
    },
    {
        "crop": "Rice",
        "dataset": "Rice Leaf and Crop Disease Detection Dataset (raw source files; augmented images excluded)",
        "doi": "10.17632/g7tcwvshff.1",
        "url": "https://data.mendeley.com/public-files/datasets/g7tcwvshff/files/dd1289cd-339b-4f81-9dcd-f82d3a4fe0e5/file_downloaded",
        "name": "rice_leaf_and_crop_disease.zip",
        "bytes": 976_965_280,
        "sha256": "e4cc1f4bd98609167a1929d05bd4cc69ad5e80ea5b70dbcc47e97e77883678c5",
        "resolve": "data.mendeley.com:443:162.159.130.86",
    },
    {
        "crop": "Pulses (Black Gram)",
        "dataset": "Blackgram Plant Leaf Disease Classification Dataset",
        "doi": "https://github.com/ai-agriculture-circuits-and-systems/blackgram_plant_leaf_disease_classification",
        "url": "https://codeload.github.com/ai-agriculture-circuits-and-systems/blackgram_plant_leaf_disease_classification/zip/refs/heads/main",
        "name": "blackgram_leaf_disease.zip",
        "bytes": None,
        "sha256": None,
    },
    {
        "crop": "Wheat",
        "dataset": "Wheat nitrogen deficiency and leaf rust image dataset",
        "doi": "10.17632/th422bg4yd.1",
        "files": [
            {
                "url": "https://data.mendeley.com/public-files/datasets/th422bg4yd/files/02fb50d1-f503-4959-87e9-94bae0771eb8/file_downloaded",
                "name": "wheat_nitrogen_deficiency.zip",
                "bytes": 281_808_189,
                "sha256": "a2d174f38f8a234a73a3a16b295fc278f43faf98c42d82315e49ef3832ac3dcb",
            },
            {
                "url": "https://data.mendeley.com/public-files/datasets/th422bg4yd/files/e8dc9987-db3b-4b0e-9363-613d599bf0bd/file_downloaded",
                "name": "wheat_leaf_rust.zip",
                "bytes": 253_660_637,
                "sha256": "1ad34f9e57d3510d81646cb027aaf5e72db0978d2278b25ca91819a6df9409bb",
            },
        ],
        "resolve": "data.mendeley.com:443:162.159.130.86",
    },
]
DOWNLOAD_CAP = 10_000_000_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def download_file(source: dict, file_source: dict) -> dict:
    path = DEST / file_source["name"]
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl.exe", "-L", "--fail", "--show-error", "--retry", "8", "--retry-all-errors", "--retry-delay", "2", "-C", "-", "--output", str(path)]
    if source.get("resolve"):
        cmd[1:1] = ["--resolve", source["resolve"]]
    cmd.append(file_source["url"])
    expected = file_source.get("bytes")
    print(f"{source['crop']}: downloading {source['dataset']} / {file_source['name']} ({expected or 'size will be recorded'} bytes)", flush=True)
    subprocess.run(cmd, check=True)
    actual = path.stat().st_size
    actual_hash = sha256(path)
    display_name = file_source.get("name", source.get("name", source["crop"]))
    if expected is not None and actual != expected:
        raise RuntimeError(f"{display_name}: expected {expected:,} bytes; received {actual:,}")
    if file_source.get("sha256") and actual_hash != file_source["sha256"]:
        raise RuntimeError(f"{display_name}: SHA-256 mismatch: {actual_hash}")
    result = {**source, "name": file_source["name"], "url": file_source["url"], "path": path.relative_to(ROOT).as_posix(), "bytes": actual, "sha256": actual_hash}
    print(f"{source['crop']}: saved and checksum verified, {actual:,} bytes", flush=True)
    return result


def main() -> None:
    planned = sum(sum(f["bytes"] for f in x.get("files", [x]) if f.get("bytes") is not None) for x in SOURCES)
    if planned > DOWNLOAD_CAP:
        raise SystemExit(f"Planned known archive sizes exceed the {DOWNLOAD_CAP:,}-byte download cap.")
    if DEST.exists():
        for source in SOURCES:
            for f in source.get("files", [source]):
                path = DEST / f["name"]
                if path.is_file():
                    if f.get("bytes") is not None and path.stat().st_size == f["bytes"] and (not f.get("sha256") or sha256(path) == f["sha256"]):
                        print(f"{source['crop']}: existing {f['name']} is already verified", flush=True)
                        continue
                    path.unlink()
    results = []
    for source in SOURCES:
        for file_source in source.get("files", [source]):
            path = DEST / file_source["name"]
            if path.is_file() and file_source.get("bytes") is not None and path.stat().st_size == file_source["bytes"]:
                digest = sha256(path)
                if not file_source.get("sha256") or digest == file_source["sha256"]:
                    results.append({**source, "name": file_source["name"], "url": file_source["url"], "path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": digest})
                    continue
            results.append(download_file(source, file_source))
    actual_total = sum(x["bytes"] for x in results)
    if actual_total > DOWNLOAD_CAP:
        raise RuntimeError(f"Actual dataset downloads total {actual_total:,} bytes, above the cap.")
    (DEST / "download_manifest.json").write_text(json.dumps({"download_total_bytes": actual_total, "download_total_gib": actual_total / (1024**3), "license": "CC BY 4.0; see each source record", "sources": results}, indent=2), encoding="utf-8")
    print(f"Verified total: {actual_total:,} bytes ({actual_total / (1024**3):.2f} GiB).", flush=True)


if __name__ == "__main__":
    main()
