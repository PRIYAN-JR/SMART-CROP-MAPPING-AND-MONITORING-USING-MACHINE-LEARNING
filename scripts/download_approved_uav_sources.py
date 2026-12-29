from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import os
import threading
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    ("sorghum", "https://zenodo.org/api/records/13733947/files/UAV-RGB%20images%20for%20N%20prediction%20in%20rabi%20sorghum.zip/content", 1876000868, "f538c2f722a3444a201330a48eadf8fa", "data/raw/uav_small/sorghum_icrisat/sorghum_uav_rgb.zip"),
    ("groundnut", "https://zenodo.org/api/records/17274013/files/Datasets.zip/content", 423033290, "8b19b06876388f6f9d32c4519ba668d4", "data/raw/uav_small/groundnut_peanut/groundnut_peanut_uav.zip"),
    ("cotton", "https://zenodo.org/api/records/6697343/files/CoFly-WeedDB.zip/content", 1198780322, "006db24a62311a9bdf5636b92a8c0da3", "data/raw/uav_small/cotton_cofly/cotton_cofly_uav.zip"),
]
CHUNK = 32 * 1024 * 1024
WORKERS = 8


def verified(path: Path, expected_size: int, expected_md5: str) -> bool:
    if not path.is_file() or path.stat().st_size != expected_size:
        return False
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected_md5


def fetch_chunk(source, index):
    name, url, size, _, _ = source
    start = index * CHUNK
    end = min(size - 1, start + CHUNK - 1)
    expected = end - start + 1
    folder = ROOT / "data/raw/uav_small/.download_chunks" / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{index:04d}.part"
    if path.is_file() and path.stat().st_size == expected:
        return name, index
    for attempt in range(5):
        try:
            with requests.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(30, 600)) as response:
                if response.status_code != 206:
                    raise RuntimeError(f"{name}: range returned HTTP {response.status_code}")
                expected_range = f"bytes {start}-{end}/{size}"
                if response.headers.get("Content-Range") != expected_range:
                    raise RuntimeError(f"{name}: unexpected Content-Range {response.headers.get('Content-Range')}")
                temp = path.with_suffix(".tmp")
                count = 0
                with temp.open("wb") as handle:
                    for block in response.iter_content(1024 * 1024):
                        if block:
                            handle.write(block)
                            count += len(block)
                if count != expected:
                    raise RuntimeError(f"{name}: range {index} returned {count} bytes, expected {expected}")
                os.replace(temp, path)
                return name, index
        except Exception:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def main():
    tasks = []
    for source in SOURCES:
        name, _, size, checksum, rel = source
        dest = ROOT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if verified(dest, size, checksum):
            print(f"{name}: already complete; size and MD5 verified", flush=True)
            continue
        for index in range((size + CHUNK - 1) // CHUNK):
            tasks.append((source, index))
    tasks.sort(key=lambda task: task[1])
    print(f"Downloading approved UAV sources: {len(tasks)} ranges; 32 MiB per range; {WORKERS} concurrent workers", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(fetch_chunk, *task) for task in tasks]
        for complete, future in enumerate(as_completed(futures), 1):
            name, index = future.result()
            print(f"{name}: byte range {index + 1} complete ({complete}/{len(tasks)})", flush=True)
    for name, _, size, checksum, rel in SOURCES:
        dest = ROOT / rel
        if verified(dest, size, checksum):
            continue
        folder = ROOT / "data/raw/uav_small/.download_chunks" / name
        temp = dest.with_suffix(".zip.part")
        with temp.open("wb") as output:
            for index in range((size + CHUNK - 1) // CHUNK):
                with (folder / f"{index:04d}.part").open("rb") as part:
                    while block := part.read(8 * 1024 * 1024):
                        output.write(block)
        if not verified(temp, size, checksum):
            raise RuntimeError(f"{name}: final archive size or MD5 verification failed")
        os.replace(temp, dest)
        print(f"{name}: {size:,} bytes, MD5 verified, saved as {rel}", flush=True)
    print("Verified download staging chunks retained for resumability", flush=True)


if __name__ == "__main__":
    main()
