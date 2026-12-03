"""
Dataset and DataLoader implementation for SeismoSeg.
Handles preprocessing, stratified splitting, dynamic data augmentation,
and PyTorch DataLoader construction.
"""

import os
import json
import random
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

class SeismicDataset(Dataset):
    """
    PyTorch Dataset for Seismic Images and Salt Masks.
    Resizes images/masks to target_size (e.g. 64x64 or 128x128).
    Supports in-memory caching for zero-overhead training epochs.
    Applies data augmentations during training.
    """
    def __init__(self, sample_ids, img_dir, mask_dir, target_size=(64, 64), is_training=False, cache_in_memory=True):
        self.sample_ids = list(sample_ids)
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.target_size = target_size
        self.is_training = is_training
        self.cache_in_memory = cache_in_memory
        self.cache = {}

        if self.cache_in_memory:
            for s_id in self.sample_ids:
                img_path = self.img_dir / f"{s_id}.png"
                mask_path = self.mask_dir / f"{s_id}.png"
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if img is not None and mask is not None:
                    img_res = cv2.resize(img, self.target_size, interpolation=cv2.INTER_LINEAR)
                    mask_res = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)
                    self.cache[s_id] = (img_res, mask_res)

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        sample_id = self.sample_ids[idx]
        if self.cache_in_memory and sample_id in self.cache:
            img, mask = self.cache[sample_id]
            img = img.copy()
            mask = mask.copy()
        else:
            img_path = self.img_dir / f"{sample_id}.png"
            mask_path = self.mask_dir / f"{sample_id}.png"
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)

        # Data augmentation during training
        if self.is_training:
            if random.random() > 0.5:
                img = cv2.flip(img, 1)
                mask = cv2.flip(mask, 1)
            if random.random() > 0.8:
                img = cv2.flip(img, 0)
                mask = cv2.flip(mask, 0)
            if random.random() > 0.5:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-10, 10)
                img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)

        # Normalize image to [0.0, 1.0]
        img_norm = img.astype(np.float32) / 255.0
        mask_norm = (mask > 127).astype(np.float32)

        img_tensor = torch.from_numpy(img_norm).unsqueeze(0)
        mask_tensor = torch.from_numpy(mask_norm).unsqueeze(0)

        return img_tensor, mask_tensor, sample_id

def prepare_splits(metadata_csv=None, test_size=0.15, val_size=0.15, random_state=42):
    """
    Performs stratified train/val/test splits based on salt coverage categories
    using deterministic numpy shuffling.
    """
    if metadata_csv is None:
        metadata_csv = DATA_RAW_DIR / "metadata.csv"
        
    df = pd.read_csv(metadata_csv)
    np.random.seed(random_state)
    
    # Stratified grouping by salt_category
    train_ids = []
    val_ids = []
    test_ids = []
    
    categories = df["salt_category"].unique()
    for cat in categories:
        cat_ids = list(df[df["salt_category"] == cat]["id"].values)
        np.random.shuffle(cat_ids)
        n = len(cat_ids)
        n_test = int(round(n * test_size))
        n_val = int(round(n * val_size))
        
        test_ids.extend(cat_ids[:n_test].tolist())
        val_ids.extend(cat_ids[n_test:n_test + n_val].tolist())
        train_ids.extend(cat_ids[n_test + n_val:].tolist())
        
    # Shuffle each split
    np.random.shuffle(train_ids)
    np.random.shuffle(val_ids)
    np.random.shuffle(test_ids)
    
    train_df = df[df["id"].isin(train_ids)]
    val_df = df[df["id"].isin(val_ids)]
    test_df = df[df["id"].isin(test_ids)]
    
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids
    }
    
    splits_file = DATA_PROCESSED_DIR / "splits.json"
    with open(splits_file, "w") as f:
        json.dump(splits, f, indent=2)
        
    # Dataset statistics
    stats = {
        "total_samples": len(df),
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "train_salt_ratio": float(train_df["has_salt"].mean()),
        "val_salt_ratio": float(val_df["has_salt"].mean()),
        "test_salt_ratio": float(test_df["has_salt"].mean()),
        "image_size_raw": "101x101",
        "image_size_processed": "128x128",
        "channels": 1,
        "classes": ["Sediment (0)", "Salt Deposit (1)"]
    }
    
    dataset_info_path = PROJECT_ROOT / "data" / "dataset_info.json"
    with open(dataset_info_path, "w") as f:
        json.dump(stats, f, indent=2)
        
    print(f"[Dataset] Stratified splits generated successfully:")
    print(f"  - Train: {len(train_df)} samples ({stats['train_salt_ratio']*100:.1f}% salt-bearing)")
    print(f"  - Val:   {len(val_df)} samples ({stats['val_salt_ratio']*100:.1f}% salt-bearing)")
    print(f"  - Test:  {len(test_df)} samples ({stats['test_salt_ratio']*100:.1f}% salt-bearing)")
    print(f"  - Splits saved: {splits_file}")
    
    return splits, stats

def get_dataloaders(batch_size=16, target_size=(64, 64), num_workers=0, cache_in_memory=True):
    """
    Returns train_loader, val_loader, test_loader.
    """
    splits_file = DATA_PROCESSED_DIR / "splits.json"
    if not splits_file.exists():
        prepare_splits()
        
    with open(splits_file, "r") as f:
        splits = json.load(f)
        
    img_dir = DATA_RAW_DIR / "images"
    mask_dir = DATA_RAW_DIR / "masks"
    
    train_dataset = SeismicDataset(
        splits["train"], img_dir, mask_dir, target_size=target_size, is_training=True, cache_in_memory=cache_in_memory
    )
    val_dataset = SeismicDataset(
        splits["val"], img_dir, mask_dir, target_size=target_size, is_training=False, cache_in_memory=cache_in_memory
    )
    test_dataset = SeismicDataset(
        splits["test"], img_dir, mask_dir, target_size=target_size, is_training=False, cache_in_memory=cache_in_memory
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    splits, stats = prepare_splits()
    train_l, val_l, test_l = get_dataloaders(batch_size=8)
    for imgs, masks, ids in train_l:
        print(f"Sample Batch - Images shape: {imgs.shape}, Masks shape: {masks.shape}")
        break
