"""
Specialized Loss Functions for Seismic Salt Deposit Segmentation.
Includes Soft Dice Loss, IoU Loss, and Hybrid BCE-Dice Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftDiceLoss(nn.Module):
    """
    Differentiable Soft Dice Loss for binary segmentation.
    Penalizes boundary mismatches and handles salt/background area imbalance.
    """
    def __init__(self, smooth=1.0):
        super(SoftDiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # Apply sigmoid to logits
        probs = torch.sigmoid(logits)
        
        # Flatten batch and spatial dimensions
        probs_flat = probs.contiguous().view(-1)
        targets_flat = targets.contiguous().view(-1)
        
        intersection = (probs_flat * targets_flat).sum()
        cardinality = probs_flat.sum() + targets_flat.sum()
        
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice

class IoULoss(nn.Module):
    """
    Differentiable Soft Jaccard / IoU Loss.
    """
    def __init__(self, smooth=1.0):
        super(IoULoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs_flat = probs.contiguous().view(-1)
        targets_flat = targets.contiguous().view(-1)
        
        intersection = (probs_flat * targets_flat).sum()
        union = probs_flat.sum() + targets_flat.sum() - intersection
        
        iou = (intersection + self.smooth) / (union + self.smooth)
        return 1.0 - iou

class BCEDiceLoss(nn.Module):
    """
    Hybrid Objective combining BCEWithLogits and Soft Dice Loss.
    Loss = alpha * BCE + (1 - alpha) * Dice
    Provides smooth pixel-level gradient landscape from BCE plus
    global structural overlap optimization from Dice.
    """
    def __init__(self, bce_weight=0.5, smooth=1.0, pos_weight=None):
        super(BCEDiceLoss, self).__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice = SoftDiceLoss(smooth=smooth)

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss

if __name__ == "__main__":
    dummy_logits = torch.randn(4, 1, 128, 128, requires_grad=True)
    dummy_targets = (torch.rand(4, 1, 128, 128) > 0.5).float()
    
    criterion = BCEDiceLoss(bce_weight=0.5)
    loss = criterion(dummy_logits, dummy_targets)
    loss.backward()
    print(f"Computed BCE-Dice Loss: {loss.item():.4f}")
    assert dummy_logits.grad is not None, "Gradient computation failed!"
    print("Loss function verification PASSED!")
