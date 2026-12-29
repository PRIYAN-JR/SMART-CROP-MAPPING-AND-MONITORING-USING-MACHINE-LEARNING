from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    "Sorghum": ROOT / "data/raw/uav_small/sorghum_icrisat/sorghum_uav_rgb.zip",
    "Groundnut": ROOT / "data/raw/uav_small/groundnut_peanut/groundnut_peanut_uav.zip",
    "Cotton": ROOT / "data/raw/uav_small/cotton_cofly/cotton_cofly_uav.zip",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

for label, path in ARCHIVES.items():
    print(f"\n=== {label}: {path.name} ({path.stat().st_size:,} bytes) ===")
    with ZipFile(path) as archive:
        members = [member for member in archive.infolist() if not member.is_dir()]
        counts = Counter(Path(member.filename).suffix.lower() for member in members)
        image_members = [member for member in members if Path(member.filename).suffix.lower() in IMAGE_EXTENSIONS]
        print(f"Files: {len(members):,}; image-like files: {len(image_members):,}; extensions: {dict(counts)}")
        print("Top-level paths:")
        roots = sorted({member.filename.replace("\\", "/").split("/", 1)[0] for member in members})
        for root in roots[:40]:
            print(f"  {root}")
        print("First 100 image paths:")
        for member in image_members[:100]:
            print(f"  {member.filename} ({member.file_size:,} bytes)")
        text_members = [member for member in members if Path(member.filename).suffix.lower() in {".txt", ".md", ".csv", ".json", ".xml"}]
        print("Metadata/doc paths:")
        for member in text_members[:100]:
            print(f"  {member.filename} ({member.file_size:,} bytes)")
