from __future__ import annotations

"""Download the official AgriFieldNet collections using an MLHub API key."""
import argparse
import os
from pathlib import Path

MAIN = "ref_agrifieldnet_competition_v1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/agrifieldnet"))
    parser.add_argument("--bands", nargs="+", default=["B02", "B03", "B04"],
                        choices=["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"])
    args = parser.parse_args()
    if not os.environ.get("MLHUB_API_KEY"):
        print("AgriFieldNet download not started: MLHUB_API_KEY is missing.")
        print("Manual step: create/sign in to a Radiant MLHub account, create an API key, then in PowerShell run:")
        print("  $secureKey = Read-Host 'Paste your Radiant MLHub API key' -AsSecureString")
        print("  $env:MLHUB_API_KEY = [System.Net.NetworkCredential]::new('', $secureKey).Password")
        print("Then rerun: .venv\\Scripts\\python.exe scripts\\download_dataset.py")
        raise SystemExit(2)
    try:
        from radiant_mlhub import Dataset
    except ImportError as exc:
        raise SystemExit("Downloader package missing. See README.md for the Python 3.12 optional MLHub client install commands (the legacy client pins Shapely 1.8, which lacks a compatible wheel here).") from exc
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output)
    dataset = Dataset.fetch(MAIN)
    dataset.download(collection_filter={
        f"{MAIN}_labels_train": ["field_ids", "raster_labels"],
        f"{MAIN}_source": args.bands,
    })
    print(f"Downloaded official AgriFieldNet training labels and {', '.join(args.bands)} bands to {args.output.resolve()}")
    print("Source: Radiant Earth Foundation & IDinsight, AgriFieldNet Competition Dataset v1; see project README for attribution and terms.")


if __name__ == "__main__":
    main()
