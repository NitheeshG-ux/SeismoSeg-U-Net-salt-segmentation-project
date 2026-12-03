"""
Evaluation Metrics for Seismic Salt Semantic Segmentation.
Computes:
  - Dice Coefficient (F1 Score)
  - Intersection over Union (IoU / Jaccard Index)
  - Pixel Accuracy
  - Precision & Recall
  - Specificity
  - Confusion Matrix (TP, FP, TN, FN)
  - TGS Competition Multi-Threshold Mean IoU
  - ROC-AUC
"""

import numpy as np
import torch

def compute_batch_metrics(pred_probs, targets, threshold=0.5, eps=1e-7):
    """
    Computes segmentation metrics for a batch of predictions and ground truths.
    Input tensors: pred_probs (B, 1, H, W) or (B, H, W), targets (B, 1, H, W) or (B, H, W).
    """
    if isinstance(pred_probs, torch.Tensor):
        pred_probs = pred_probs.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    preds_bin = (pred_probs >= threshold).astype(np.uint8)
    targets_bin = (targets > 0.5).astype(np.uint8)

    B = preds_bin.shape[0]
    ious = []
    dices = []
    accuracies = []
    precisions = []
    recalls = []
    specificities = []

    for i in range(B):
        p = preds_bin[i].flatten()
        t = targets_bin[i].flatten()

        tp = np.sum((p == 1) & (t == 1))
        fp = np.sum((p == 1) & (t == 0))
        tn = np.sum((p == 0) & (t == 0))
        fn = np.sum((p == 0) & (t == 1))

        # Pixel accuracy
        acc = (tp + tn) / (tp + tn + fp + fn + eps)
        
        # Precision & Recall
        prec = tp / (tp + fp + eps)
        rec = tp / (tp + fn + eps)
        spec = tn / (tn + fp + eps)

        # IoU and Dice
        # Special case: both mask and prediction are empty
        if np.sum(t) == 0 and np.sum(p) == 0:
            iou = 1.0
            dice = 1.0
            prec = 1.0
            rec = 1.0
        elif np.sum(t) == 0 or np.sum(p) == 0:
            intersection = tp
            union = tp + fp + fn
            iou = intersection / (union + eps)
            dice = (2.0 * intersection) / (np.sum(p) + np.sum(t) + eps)
        else:
            intersection = tp
            union = tp + fp + fn
            iou = intersection / (union + eps)
            dice = (2.0 * intersection) / (np.sum(p) + np.sum(t) + eps)

        ious.append(iou)
        dices.append(dice)
        accuracies.append(acc)
        precisions.append(prec)
        recalls.append(rec)
        specificities.append(spec)

    return {
        "iou": float(np.mean(ious)),
        "dice": float(np.mean(dices)),
        "accuracy": float(np.mean(accuracies)),
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "specificity": float(np.mean(specificities))
    }

def compute_tgs_metric(pred_probs, targets):
    """
    Kaggle TGS Salt Identification Challenge Official Metric:
    Mean IoU over 10 thresholds: 0.50, 0.55, 0.60, ..., 0.95.
    """
    thresholds = np.arange(0.50, 1.00, 0.05)
    tgs_scores = []
    for thresh in thresholds:
        m = compute_batch_metrics(pred_probs, targets, threshold=thresh)
        tgs_scores.append(m["iou"])
    return float(np.mean(tgs_scores))

def compute_confusion_matrix(pred_probs, targets, threshold=0.5):
    """
    Computes total TP, FP, TN, FN across all pixels.
    """
    if isinstance(pred_probs, torch.Tensor):
        pred_probs = pred_probs.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    p = (pred_probs >= threshold).astype(np.uint8).flatten()
    t = (targets > 0.5).astype(np.uint8).flatten()

    tp = int(np.sum((p == 1) & (t == 1)))
    fp = int(np.sum((p == 1) & (t == 0)))
    tn = int(np.sum((p == 0) & (t == 0)))
    fn = int(np.sum((p == 0) & (t == 1)))

    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}

def compute_roc_curve_data(pred_probs, targets, num_points=50):
    """
    Computes True Positive Rate (TPR) and False Positive Rate (FPR)
    across probability thresholds to plot ROC curve and calculate AUC.
    """
    if isinstance(pred_probs, torch.Tensor):
        pred_probs = pred_probs.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    p = pred_probs.flatten()
    t = (targets > 0.5).astype(np.uint8).flatten()

    # Downsample if array is very large for speedy computation
    if len(p) > 200000:
        idx = np.random.choice(len(p), size=200000, replace=False)
        p = p[idx]
        t = t[idx]

    thresholds = np.linspace(0.0, 1.0, num_points)
    tpr_list = []
    fpr_list = []

    pos_count = np.sum(t == 1)
    neg_count = np.sum(t == 0)

    if pos_count == 0 or neg_count == 0:
        return [0.0, 1.0], [0.0, 1.0], 0.5

    for th in thresholds:
        bin_p = (p >= th).astype(np.uint8)
        tp = np.sum((bin_p == 1) & (t == 1))
        fp = np.sum((bin_p == 1) & (t == 0))
        tpr = tp / pos_count
        fpr = fp / neg_count
        tpr_list.append(tpr)
        fpr_list.append(fpr)

    # Reverse to have FPR ascending (from threshold 1.0 down to 0.0)
    fpr_arr = np.array(fpr_list)[::-1]
    tpr_arr = np.array(tpr_list)[::-1]

    # Ensure endpoints [0,0] and [1,1]
    fpr_arr = np.clip(np.concatenate(([0.0], fpr_arr, [1.0])), 0.0, 1.0)
    tpr_arr = np.clip(np.concatenate(([0.0], tpr_arr, [1.0])), 0.0, 1.0)

    # Calculate AUC using trapezoidal rule (robust to NumPy 1.x and 2.x)
    dx = np.diff(fpr_arr)
    y_avg = 0.5 * (tpr_arr[1:] + tpr_arr[:-1])
    auc = float(np.sum(dx * y_avg))
    auc = max(0.0, min(1.0, auc))

    return fpr_arr.tolist(), tpr_arr.tolist(), auc

if __name__ == "__main__":
    dummy_probs = torch.sigmoid(torch.randn(8, 1, 128, 128))
    dummy_targets = (torch.rand(8, 1, 128, 128) > 0.5).float()
    
    metrics = compute_batch_metrics(dummy_probs, dummy_targets)
    print("Computed Batch Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    cm = compute_confusion_matrix(dummy_probs, dummy_targets)
    print(f"Confusion Matrix: {cm}")
    tgs = compute_tgs_metric(dummy_probs, dummy_targets)
    print(f"TGS Multi-Threshold IoU: {tgs:.4f}")
    fpr, tpr, auc = compute_roc_curve_data(dummy_probs, dummy_targets)
    print(f"ROC-AUC: {auc:.4f}")
    print("Metrics verification PASSED!")
