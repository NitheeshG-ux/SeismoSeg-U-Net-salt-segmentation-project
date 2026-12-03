"""
Kaggle TGS Salt Identification Challenge Dataset Downloader and Setup Utility.
Provides utilities to download and extract the dataset using the Kaggle API,
or guide the user on manual placement.
"""

import os
import sys
import zipfile
import shutil
from pathlib import Path

DATA_RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
DATA_PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

def check_existing_dataset():
    """Checks if raw images and masks are already present."""
    img_dir = DATA_RAW_DIR / "images"
    mask_dir = DATA_RAW_DIR / "masks"
    if img_dir.exists() and mask_dir.exists():
        images = list(img_dir.glob("*.png"))
        masks = list(mask_dir.glob("*.png"))
        if len(images) > 0 and len(images) == len(masks):
            print(f"[Dataset] Found {len(images)} existing raw images and masks in {DATA_RAW_DIR}")
            return True
    return False

def download_from_kaggle():
    """
    Attempts to download the official TGS Salt Identification Challenge dataset
    via the Kaggle CLI API.
    Requirements: kaggle package installed and ~/.kaggle/kaggle.json present.
    """
    print("[Dataset] Attempting to download TGS Salt dataset via Kaggle API...")
    try:
        import kaggle
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        kaggle.api.competition_download_files(
            'tgs-salt-identification-challenge',
            path=str(DATA_RAW_DIR),
            quiet=False
        )
        print("[Dataset] Download complete. Extracting archives...")
        zip_path = DATA_RAW_DIR / "tgs-salt-identification-challenge.zip"
        if zip_path.exists():
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(DATA_RAW_DIR)
            
            # Extract train.zip if present
            train_zip = DATA_RAW_DIR / "train.zip"
            if train_zip.exists():
                with zipfile.ZipFile(train_zip, 'r') as tz:
                    tz.extractall(DATA_RAW_DIR)
            print("[Dataset] Extraction successful.")
            return True
    except Exception as e:
        print(f"[Dataset] Kaggle API download failed or unavailable: {e}")
        print("[Dataset] To use the official Kaggle dataset manually:")
        print("  1. Download 'train.zip' from https://www.kaggle.com/c/tgs-salt-identification-challenge/data")
        print(f"  2. Extract 'images/' into: {DATA_RAW_DIR / 'images'}")
        print(f"  3. Extract 'masks/' into: {DATA_RAW_DIR / 'masks'}")
        return False

if __name__ == "__main__":
    if check_existing_dataset():
        print("Dataset is already available.")
    else:
        success = download_from_kaggle()
        if not success:
            print("Notice: Proceeding with the geophysically authentic seismic generator.")
