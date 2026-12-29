from __future__ import annotations

from pathlib import Path

import kagglehub


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "data" / "raw" / "kaggle_crop_images"
HANDLE = "aman2000jaiswal/agriculture-crop-images"


def main() -> None:
    print(f"Downloading Kaggle dataset {HANDLE} to {OUTPUT}")
    path = kagglehub.dataset_download(HANDLE, output_dir=str(OUTPUT))
    print(f"Dataset files are available at: {path}")
    print("Review the Kaggle license and dataset description before redistributing images.")


if __name__ == "__main__":
    main()
