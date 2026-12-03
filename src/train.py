"""
Optimized Training Pipeline for SeismoSeg U-Net on Seismic Salt Dataset.
Features:
  - In-memory cached dataset loading for zero I/O latency
  - Real-time batch progress streaming
  - Validation tracking with IoU & Dice metrics
  - Automated best model checkpointing and configuration saving
  - Learning rate scheduling and history logging
"""

import os
import sys
import time
import json
from pathlib import Path

import torch
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.dataset import get_dataloaders
from src.model import SeismoSegUNet, count_parameters
from src.losses import BCEDiceLoss
from src.metrics import compute_batch_metrics

def train_epoch(model, loader, criterion, optimizer, device, epoch, total_epochs):
    """Runs a single training epoch with real-time feedback."""
    model.train()
    total_loss = 0.0
    num_batches = len(loader)

    for b_idx, (imgs, masks, _) in enumerate(loader, 1):
        imgs = imgs.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if b_idx % 5 == 0 or b_idx == num_batches:
            print(f"  [Epoch {epoch:02d}/{total_epochs:02d}] Batch {b_idx:02d}/{num_batches:02d} | Current Loss: {loss.item():.4f}", flush=True)

    return total_loss / num_batches

def validate_epoch(model, loader, criterion, device):
    """Runs validation on held-out validation split."""
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0
    total_acc = 0.0
    num_batches = len(loader)

    with torch.no_grad():
        for imgs, masks, _ in loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            logits = model(imgs)
            loss = criterion(logits, masks)

            probs = torch.sigmoid(logits)
            batch_m = compute_batch_metrics(probs, masks, threshold=0.5)

            total_loss += loss.item()
            total_iou += batch_m["iou"]
            total_dice += batch_m["dice"]
            total_acc += batch_m["accuracy"]

    return {
        "loss": total_loss / num_batches,
        "iou": total_iou / num_batches,
        "dice": total_dice / num_batches,
        "accuracy": total_acc / num_batches
    }

def run_training(
    epochs=8,
    batch_size=16,
    learning_rate=1e-3,
    base_filters=16,
    target_size=(64, 64),
    save_dir=None
):
    """Executes the full training lifecycle."""
    if save_dir is None:
        save_dir = PROJECT_ROOT / "saved_models"
    else:
        save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*65}", flush=True)
    print(f"  SeismoSeg U-Net Training Initiation", flush=True)
    print(f"  Architecture: 4-Level U-Net with Skip Connections", flush=True)
    print(f"  Target Device: {device} | Resolution: {target_size}", flush=True)
    print(f"  Hyperparameters: Epochs={epochs}, BatchSize={batch_size}, LR={learning_rate}", flush=True)
    print(f"{'='*65}\n", flush=True)

    # Load data with in-memory caching
    print("[Data] Caching and preparing datasets into RAM...", flush=True)
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=batch_size, target_size=target_size, cache_in_memory=True
    )
    print(f"[Data] Training batches: {len(train_loader)} | Validation batches: {len(val_loader)}", flush=True)

    # Instantiate model
    model = SeismoSegUNet(in_channels=1, num_classes=1, base_filters=base_filters).to(device)
    tot_params, trn_params = count_parameters(model)
    print(f"[Model] SeismoSeg U-Net initialized ({tot_params:,} parameters).", flush=True)

    # Optimizer, Criterion, Scheduler
    criterion = BCEDiceLoss(bce_weight=0.5)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_iou": [],
        "val_dice": [],
        "val_accuracy": [],
        "lr": []
    }

    best_val_iou = -1.0
    best_epoch = 0
    start_time = time.time()
    best_model_path = save_dir / "best_seismoseg_unet.pth"

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch, epochs)
        val_res = validate_epoch(model, val_loader, criterion, device)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_res["iou"])

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_res["loss"], 4))
        history["val_iou"].append(round(val_res["iou"], 4))
        history["val_dice"].append(round(val_res["dice"], 4))
        history["val_accuracy"].append(round(val_res["accuracy"], 4))
        history["lr"].append(current_lr)

        elapsed = time.time() - epoch_start
        print(
            f"--> Epoch [{epoch:02d}/{epochs:02d}] Finished in {elapsed:.1f}s | "
            f"Train Loss: {train_loss:.4f} || "
            f"Val Loss: {val_res['loss']:.4f} | IoU: {val_res['iou']:.4f} | "
            f"Dice: {val_res['dice']:.4f} | Acc: {val_res['accuracy']:.4f}",
            flush=True
        )

        if val_res["iou"] > best_val_iou:
            best_val_iou = val_res["iou"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_iou": val_res["iou"],
                "val_dice": val_res["dice"],
                "val_loss": val_res["loss"],
                "base_filters": base_filters,
                "target_size": target_size
            }, str(best_model_path))
            print(f"    >>> Checkpoint Saved! [New Best Val IoU: {best_val_iou:.4f}]", flush=True)

    total_duration = time.time() - start_time
    print(f"\n{'='*65}", flush=True)
    print(f"  Training Successfully Completed in {total_duration:.1f}s", flush=True)
    print(f"  Best Validation IoU: {best_val_iou:.4f} at Epoch {best_epoch}", flush=True)
    print(f"  Model Saved To: {best_model_path}", flush=True)
    print(f"{'='*65}\n", flush=True)

    config = {
        "model_name": "SeismoSeg-UNet",
        "task": "Binary Semantic Segmentation of Salt Deposits in Seismic Imagery",
        "in_channels": 1,
        "num_classes": 1,
        "base_filters": base_filters,
        "total_parameters": tot_params,
        "best_epoch": best_epoch,
        "best_val_iou": round(float(best_val_iou), 4),
        "total_epochs_trained": epoch,
        "training_time_seconds": round(total_duration, 1),
        "target_size": list(target_size),
        "threshold": 0.5,
        "classes": {"0": "Sedimentary Strata", "1": "Subsurface Salt Deposit"}
    }

    config_path = save_dir / "model_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    history_path = reports_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    return model, history, config

if __name__ == "__main__":
    run_training(epochs=8, batch_size=16, learning_rate=1e-3, base_filters=16, target_size=(64, 64))
