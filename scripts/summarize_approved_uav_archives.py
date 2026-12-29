from collections import Counter
from pathlib import PurePosixPath
from zipfile import ZipFile
import csv
import io

from PIL import Image

ROOT = PurePosixPath("data/raw/uav_small")
ARCHIVES = {
    "sorghum": "sorghum_icrisat/sorghum_uav_rgb.zip",
    "groundnut": "groundnut_peanut/groundnut_peanut_uav.zip",
    "cotton": "cotton_cofly/cotton_cofly_uav.zip",
}

for source, relative in ARCHIVES.items():
    archive_path = ROOT / relative
    print(f"\n=== {source} ===")
    with ZipFile(archive_path) as archive:
        names = [info.filename.replace("\\", "/") for info in archive.infolist() if not info.is_dir()]
        if source == "sorghum":
            roots = sorted({"/".join(name.split("/")[:3]) for name in names if name.endswith(".png") and not name.startswith("__MACOSX/")})
            print("Image folders:", roots)
            docs = [name for name in names if name.lower().endswith(("readme.txt", ".csv")) and not name.startswith("__MACOSX/")]
            for doc in docs:
                print(f"\n--- {doc} ---")
                content = archive.read(doc).decode("utf-8-sig", errors="replace")
                print("\n".join(content.splitlines()[:8]))
        elif source == "groundnut":
            rgb = [name for name in names if "/RGB/" in name and name.lower().endswith(".png")]
            labels = Counter("/".join(name.split("/")[:-1]) for name in rgb)
            print(f"RGB samples: {len(rgb):,}")
            for folder, count in sorted(labels.items()):
                print(f"  {count:5d} {folder}")
            doc = next((name for name in names if name.lower().endswith("readme.txt")), None)
            if doc:
                print("\n--- README ---")
                print("\n".join(archive.read(doc).decode("utf-8-sig", errors="replace").splitlines()[:30]))
            if rgb:
                with archive.open(rgb[0]) as file, Image.open(file) as image:
                    print("Sample RGB image:", rgb[0], image.format, image.mode, image.size)
        else:
            folders = Counter(name.split("/")[1] for name in names if name.startswith("CoFly-WeedDB/") and len(name.split("/")) > 2)
            print("Folders/files by subfolder:", dict(folders))
            images = [name for name in names if name.startswith("CoFly-WeedDB/images/") and name.lower().endswith(".png")]
            masks = [name for name in names if name.startswith("CoFly-WeedDB/labels/") and name.lower().endswith(".png")]
            overlays = [name for name in names if name.startswith("CoFly-WeedDB/overlay/") and name.lower().endswith(".png")]
            print(f"Source RGB candidate files: {len(images)}; annotation masks: {len(masks)}; overlays: {len(overlays)}")
            print("Sample RGB name:", images[0] if images else "none")
            if images:
                with archive.open(images[0]) as file, Image.open(file) as image:
                    print("Sample image:", image.format, image.mode, image.size)
            if masks:
                with archive.open(masks[0]) as file, Image.open(file) as image:
                    print("Sample mask:", image.format, image.mode, image.size)
