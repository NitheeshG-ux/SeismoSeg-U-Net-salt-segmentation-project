"""
Rigorous Evaluation and Visualization Suite for SeismoSeg U-Net.
Evaluates on the held-out test split (90 unseen seismic samples) and generates:
  - Full metric suite: IoU, Dice/F1, Pixel Accuracy, Precision, Recall, Specificity, ROC-AUC, TGS IoU
  - Confusion Matrix (TP, FP, TN, FN)
  - Training and validation loss/IoU curves
  - ROC curve plot
  - Visual qualitative comparison grids (Seismic | Ground Truth | Prediction | Overlay)
"""

import os
import sys
import json
import tempfile
from pathlib import Path

# Set Matplotlib cache directory to temp to prevent permission warnings
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import cv2
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.dataset import get_dataloaders
from src.model import SeismoSegUNet
from src.metrics import (
    compute_batch_metrics,
    compute_confusion_matrix,
    compute_roc_curve_data,
    compute_tgs_metric
)

def evaluate_test_set():
    print(f"\n{'='*65}")
    print(f"  SeismoSeg U-Net Independent Test Set Evaluation")
    print(f"{'='*65}\n")

    saved_models_dir = PROJECT_ROOT / "saved_models"
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    weights_path = saved_models_dir / "best_seismoseg_unet.pth"
    config_path = saved_models_dir / "model_config.json"

    if not weights_path.exists() or not config_path.exists():
        raise FileNotFoundError("Trained model checkpoint or configuration not found!")

    with open(config_path, "r") as f:
        config = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_filters = config.get("base_filters", 16)
    target_size = tuple(config.get("target_size", [64, 64]))

    # Instantiate model and load checkpoint
    model = SeismoSegUNet(in_channels=1, num_classes=1, base_filters=base_filters)
    checkpoint = torch.load(str(weights_path), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"[Model] Loaded weights from Epoch {checkpoint.get('epoch', 'N/A')}")
    print(f"[Data] Fetching held-out test split (target_size={target_size})...")

    _, _, test_loader = get_dataloaders(
        batch_size=16, target_size=target_size, cache_in_memory=True
    )

    all_preds = []
    all_targets = []
    all_imgs = []
    all_ids = []

    with torch.no_grad():
        for imgs, masks, ids in test_loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.sigmoid(logits)

            all_preds.append(probs.cpu())
            all_targets.append(masks)
            all_imgs.append(imgs.cpu())
            all_ids.extend(ids)

    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_targets = torch.cat(all_targets, dim=0).numpy()
    all_imgs = torch.cat(all_imgs, dim=0).numpy()

    # 1. Compute aggregate metrics
    test_metrics = compute_batch_metrics(all_preds, all_targets, threshold=0.5)
    tgs_score = compute_tgs_metric(all_preds, all_targets)
    cm = compute_confusion_matrix(all_preds, all_targets, threshold=0.5)
    fpr, tpr, roc_auc = compute_roc_curve_data(all_preds, all_targets, num_points=100)

    test_metrics["tgs_mean_iou"] = round(tgs_score, 4)
    test_metrics["roc_auc"] = round(roc_auc, 4)
    test_metrics["confusion_matrix"] = cm
    test_metrics["test_samples_count"] = int(len(all_ids))

    print(f"\n{'='*50}")
    print(f"       OFFICIAL TEST EVALUATION RESULTS")
    print(f"{'='*50}")
    print(f"  Test Samples Evaluated:    {test_metrics['test_samples_count']}")
    print(f"  Intersection over Union:   {test_metrics['iou']*100:.2f}%")
    print(f"  Dice Coefficient (F1):     {test_metrics['dice']*100:.2f}%")
    print(f"  Pixel Accuracy:            {test_metrics['accuracy']*100:.2f}%")
    print(f"  Precision:                 {test_metrics['precision']*100:.2f}%")
    print(f"  Recall (Sensitivity):      {test_metrics['recall']*100:.2f}%")
    print(f"  Specificity:               {test_metrics['specificity']*100:.2f}%")
    print(f"  TGS Multi-Threshold IoU:   {test_metrics['tgs_mean_iou']*100:.2f}%")
    print(f"  ROC-AUC Score:             {test_metrics['roc_auc']:.4f}")
    print(f"  Confusion Matrix:          {cm}")
    print(f"{'='*50}\n")

    # Save metrics JSON
    metrics_path = reports_dir / "evaluation_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"[Export] Saved test metrics to: {metrics_path}")

    # 2. Plot 1: Training and Validation Curves
    history_file = reports_dir / "training_history.json"
    if history_file.exists():
        with open(history_file, "r") as f:
            hist = json.load(f)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        epochs_range = range(1, len(hist["train_loss"]) + 1)

        # Loss curve
        axes[0].plot(epochs_range, hist["train_loss"], "o-", color="#1f77b4", label="Training Loss (BCE-Dice)")
        axes[0].plot(epochs_range, hist["val_loss"], "s-", color="#ff7f0e", label="Validation Loss")
        axes[0].set_title("SeismoSeg U-Net Training & Validation Loss", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Epoch", fontsize=11)
        axes[0].set_ylabel("Loss", fontsize=11)
        axes[0].grid(True, linestyle="--", alpha=0.6)
        axes[0].legend(fontsize=10)

        # IoU & Dice curve
        axes[1].plot(epochs_range, [x * 100 for x in hist["val_iou"]], "o-", color="#2ca02c", label="Validation IoU (%)")
        axes[1].plot(epochs_range, [x * 100 for x in hist["val_dice"]], "^-", color="#9467bd", label="Validation Dice (%)")
        axes[1].plot(epochs_range, [x * 100 for x in hist["val_accuracy"]], "d--", color="#d62728", label="Validation Accuracy (%)")
        axes[1].set_title("SeismoSeg U-Net Validation Metrics Progression", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Epoch", fontsize=11)
        axes[1].set_ylabel("Score (%)", fontsize=11)
        axes[1].grid(True, linestyle="--", alpha=0.6)
        axes[1].legend(fontsize=10)

        plt.tight_layout()
        curves_path = reports_dir / "loss_accuracy_curves.png"
        plt.savefig(str(curves_path), dpi=300)
        plt.close()
        print(f"[Plot] Saved training curves to: {curves_path}")

    # 3. Plot 2: Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_matrix = np.array([
        [cm["TN"], cm["FP"]],
        [cm["FN"], cm["TP"]]
    ])
    total_pix = np.sum(cm_matrix)
    cm_norm = cm_matrix / total_pix

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Sediment (0)", "Salt Deposit (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes, fontsize=10)
    ax.set_yticklabels(classes, fontsize=10)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("Ground Truth Class", fontsize=11, fontweight="bold")
    ax.set_title(f"Pixel Confusion Matrix\n(Normalized - Total: {total_pix:,} px)", fontsize=12, fontweight="bold")

    for i in range(2):
        for j in range(2):
            count = cm_matrix[i, j]
            pct = cm_norm[i, j] * 100
            color = "white" if cm_norm[i, j] > 0.4 else "black"
            ax.text(j, i, f"{count:,}\n({pct:.2f}%)", ha="center", va="center", color=color, fontweight="bold", fontsize=10)

    plt.tight_layout()
    cm_path = reports_dir / "confusion_matrix.png"
    plt.savefig(str(cm_path), dpi=300)
    plt.close()
    print(f"[Plot] Saved confusion matrix to: {cm_path}")

    # 4. Plot 3: Receiver Operating Characteristic (ROC) Curve
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#ff7f0e", lw=2.5, label=f"SeismoSeg U-Net (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random Classifier (AUC = 0.5000)")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11, fontweight="bold")
    ax.set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    roc_path = reports_dir / "roc_curve.png"
    plt.savefig(str(roc_path), dpi=300)
    plt.close()
    print(f"[Plot] Saved ROC curve to: {roc_path}")

    # 5. Plot 4: Sample Prediction Visual Grid
    # Select 5 representative test samples: empty, partial dome, heavy salt
    num_samples_to_plot = 5
    sample_indices = np.linspace(0, len(all_ids) - 1, num_samples_to_plot, dtype=int)

    fig, axes = plt.subplots(num_samples_to_plot, 4, figsize=(14, 3.2 * num_samples_to_plot))
    col_titles = [
        "1. Seismic Reflection Input",
        "2. Ground Truth Mask",
        "3. U-Net Predicted Mask",
        "4. Salt Boundary Overlay"
    ]

    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=12, fontweight="bold", pad=10)

    for row_idx, s_idx in enumerate(sample_indices):
        raw_img = (all_imgs[s_idx, 0] * 255).astype(np.uint8)
        gt_mask = (all_targets[s_idx, 0] * 255).astype(np.uint8)
        pred_prob = all_preds[s_idx, 0]
        pred_mask = ((pred_prob >= 0.5) * 255).astype(np.uint8)

        # Create RGB overlay
        img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2RGB)
        overlay = img_rgb.copy()
        # Tint predicted salt red
        overlay[pred_mask > 127] = [255, 60, 60]
        blended = cv2.addWeighted(img_rgb, 0.65, overlay, 0.35, 0)
        
        # Add cyan contour for salt boundary
        contours, _ = cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blended, contours, -1, (0, 255, 255), 1)

        # Compute individual sample metrics
        intersection = np.sum((pred_mask > 127) & (gt_mask > 127))
        union = np.sum((pred_mask > 127) | (gt_mask > 127))
        sample_iou = 1.0 if union == 0 else (intersection / (union + 1e-7))

        # 1. Raw image
        axes[row_idx, 0].imshow(raw_img, cmap="seismic")
        axes[row_idx, 0].axis("off")
        axes[row_idx, 0].text(2, 8, f"ID: {all_ids[s_idx]}", color="yellow", fontsize=9, bbox=dict(facecolor="black", alpha=0.6, pad=1))

        # 2. Ground truth
        axes[row_idx, 1].imshow(gt_mask, cmap="gray")
        axes[row_idx, 1].axis("off")
        gt_salt_pct = (np.sum(gt_mask > 127) / gt_mask.size) * 100
        axes[row_idx, 1].text(2, 8, f"GT Salt: {gt_salt_pct:.1f}%", color="lime", fontsize=9, bbox=dict(facecolor="black", alpha=0.6, pad=1))

        # 3. Predicted mask
        axes[row_idx, 2].imshow(pred_mask, cmap="gray")
        axes[row_idx, 2].axis("off")
        pred_salt_pct = (np.sum(pred_mask > 127) / pred_mask.size) * 100
        axes[row_idx, 2].text(2, 8, f"Pred: {pred_salt_pct:.1f}% | IoU: {sample_iou*100:.1f}%", color="cyan", fontsize=9, bbox=dict(facecolor="black", alpha=0.6, pad=1))

        # 4. Overlay
        axes[row_idx, 3].imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
        axes[row_idx, 3].axis("off")

    plt.tight_layout()
    samples_path = reports_dir / "sample_predictions.png"
    plt.savefig(str(samples_path), dpi=300)
    plt.close()
    print(f"[Plot] Saved sample predictions grid to: {samples_path}")

    return test_metrics

if __name__ == "__main__":
    evaluate_test_set()
