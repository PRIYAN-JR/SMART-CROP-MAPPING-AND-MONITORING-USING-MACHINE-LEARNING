from __future__ import annotations
import concurrent.futures
import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/api/records/13733947/files/UAV-RGB%20images%20for%20N%20prediction%20in%20rabi%20sorghum.zip/content"
SIZE = 1_876_000_868
MD5 = "f538c2f722a3444a201330a48eadf8fa"
ARCHIVE = ROOT / "data/raw/uav_small/sorghum_icrisat/sorghum_uav_rgb.zip"
PART_DIR = ARCHIVE.parent / "sorghum_uav_rgb_nitrogen.parts"
CHUNK = 32 * 1024 * 1024
WORKERS = 6


def digest_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def fetch_part(index: int) -> tuple[int, int]:
    start = index * CHUNK
    end = min(SIZE, start + CHUNK) - 1
    target = PART_DIR / f"part_{index:03d}.bin"
    temporary = target.with_suffix(".tmp")
    expected = end - start + 1
    if target.exists() and target.stat().st_size == expected:
        return index, expected
    if temporary.exists() and temporary.stat().st_size > expected:
        temporary.unlink()
    attempt = 0
    while True:
        offset = start + (temporary.stat().st_size if temporary.exists() else 0)
        req = urllib.request.Request(URL, headers={"Range": f"bytes={offset}-{end}", "User-Agent": "SmartAgricultureProject/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                content_range = response.headers.get("Content-Range", "")
                if response.status != 206 or not content_range.startswith(f"bytes {offset}-{end}/"):
                    raise RuntimeError(f"Unexpected range response {response.status}: {content_range}")
                try:
                    data = response.read()
                except Exception as exc:
                    data = getattr(exc, "partial", b"")
                    if not data:
                        raise
                    with temporary.open("ab") as stream:
                        stream.write(data)
                    print(f"Part {index + 1}: kept {temporary.stat().st_size:,}/{expected:,} bytes and resuming", flush=True)
                    continue
            if data:
                with temporary.open("ab") as stream:
                    stream.write(data)
            current = temporary.stat().st_size if temporary.exists() else 0
            if current > expected:
                temporary.unlink()
                raise RuntimeError(f"Part {index} exceeded expected size {expected}")
            if current == expected:
                temporary.replace(target)
                return index, expected
            if not data:
                raise RuntimeError(f"Part {index} made no progress at {current}/{expected} bytes")
        except Exception as exc:
            attempt += 1
            if attempt >= 8:
                raise RuntimeError(f"Part {index} failed after retries: {exc}") from exc
            delay = min(60, 3 * attempt)
            print(f"Part {index + 1} retry {attempt}/8 after {exc}; wait {delay}s", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"Part {index} finished without verified bytes")


def main() -> None:
    if ARCHIVE.is_file() and ARCHIVE.stat().st_size == SIZE and digest_file(ARCHIVE, "md5") == MD5:
        record = {"crop": "Sorghum", "dataset": "RGB images of sorghum fields gathered by UAV flights", "doi": "10.5281/zenodo.13733947", "url": URL, "bytes": SIZE, "md5": MD5, "sha256": digest_file(ARCHIVE, "sha256"), "license": "CC BY 4.0", "path": ARCHIVE.relative_to(ROOT).as_posix(), "download_verified": True, "training_note": "The archive is already included in the verified-UAV source collection. Do not duplicate it; labels are not joined to image filenames in the source archive."}
        (ROOT / "data/raw/uav_small/sorghum_nitrogen.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"Existing Sorghum archive verified; no duplicate download: {ARCHIVE}", flush=True)
        return
    PART_DIR.mkdir(parents=True, exist_ok=True)
    count = math.ceil(SIZE / CHUNK)
    print(f"Resumable download: {SIZE:,} bytes in {count} verified ranges; {WORKERS} workers", flush=True)
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(fetch_part, i) for i in range(count)]
        for future in concurrent.futures.as_completed(futures):
            index, size = future.result()
            completed += size
            print(f"Range {index + 1}/{count} ready; {completed:,}/{SIZE:,} bytes ({completed/SIZE:.1%})", flush=True)
    with ARCHIVE.open("wb") as out:
        for index in range(count):
            with (PART_DIR / f"part_{index:03d}.bin").open("rb") as src:
                while block := src.read(4 * 1024 * 1024):
                    out.write(block)
    actual_size = ARCHIVE.stat().st_size
    md5 = digest_file(ARCHIVE, "md5")
    if actual_size != SIZE or md5 != MD5:
        raise SystemExit(f"Integrity failure: size={actual_size}, md5={md5}")
    for part in PART_DIR.glob("*"):
        part.unlink()
    PART_DIR.rmdir()
    record = {"crop": "Sorghum", "dataset": "RGB images of sorghum fields gathered by UAV flights", "doi": "10.5281/zenodo.13733947", "url": URL, "bytes": SIZE, "md5": MD5, "sha256": digest_file(ARCHIVE, "sha256"), "license": "CC BY 4.0", "path": ARCHIVE.relative_to(ROOT).as_posix(), "download_verified": True}
    (ARCHIVE.parent / "sorghum_uav_rgb_nitrogen.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Verified archive: {actual_size:,} bytes MD5 {md5}", flush=True)

if __name__ == "__main__":
    main()
