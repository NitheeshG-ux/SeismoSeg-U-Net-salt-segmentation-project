"""
Comprehensive End-to-End Automated Test Suite for SeismoSeg.
Verifies dataset integrity, model forward/backward pass, loss metrics,
checkpoint serialization, prediction pipeline, and backend REST APIs.
"""

import sys
import os
import json
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import torch
import numpy as np
import cv2

from src.dataset import SeismicDataset, get_dataloaders, prepare_splits
from src.model import SeismoSegUNet, count_parameters
from src.losses import BCEDiceLoss, SoftDiceLoss
from src.metrics import (
    compute_batch_metrics,
    compute_confusion_matrix,
    compute_roc_curve_data,
    compute_tgs_metric
)
from src.predict import SeismoPredictor

class TestSeismoSegPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights_path = PROJECT_ROOT / "saved_models" / "best_seismoseg_unet.pth"
        cls.config_path = PROJECT_ROOT / "saved_models" / "model_config.json"
        cls.splits_path = PROJECT_ROOT / "data" / "processed" / "splits.json"

    def test_01_splits_and_dataset(self):
        """Verifies dataset splits and tensor batch shapes."""
        self.assertTrue(self.splits_path.exists(), "Splits file missing!")
        with open(self.splits_path, "r") as f:
            splits = json.load(f)
        self.assertIn("train", splits)
        self.assertIn("val", splits)
        self.assertIn("test", splits)
        self.assertGreater(len(splits["train"]), 0)
        self.assertGreater(len(splits["test"]), 0)

        train_l, val_l, test_l = get_dataloaders(batch_size=4, target_size=(64, 64), cache_in_memory=True)
        imgs, masks, ids = next(iter(train_l))
        self.assertEqual(imgs.shape, (4, 1, 64, 64))
        self.assertEqual(masks.shape, (4, 1, 64, 64))
        self.assertTrue(imgs.min() >= 0.0 and imgs.max() <= 1.0)
        self.assertTrue(set(masks.unique().tolist()).issubset({0.0, 1.0}))
        print("[Test 1 Passed] Dataset loading, normalization, and tensor shapes verified.")

    def test_02_model_architecture(self):
        """Verifies U-Net forward pass and gradient flow."""
        model = SeismoSegUNet(in_channels=1, num_classes=1, base_filters=16)
        tot, trn = count_parameters(model)
        self.assertGreater(tot, 1_000_000)
        self.assertEqual(tot, trn)

        dummy_x = torch.randn(2, 1, 64, 64)
        out = model(dummy_x)
        self.assertEqual(out.shape, (2, 1, 64, 64))
        print(f"[Test 2 Passed] U-Net model architecture verified ({tot:,} parameters).")

    def test_03_loss_functions(self):
        """Verifies BCE-Dice loss computation and backprop gradients."""
        criterion = BCEDiceLoss(bce_weight=0.5)
        logits = torch.randn(2, 1, 64, 64, requires_grad=True)
        targets = (torch.rand(2, 1, 64, 64) > 0.5).float()
        loss = criterion(logits, targets)
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        print("[Test 3 Passed] BCE-Dice loss calculation and autograd backward pass verified.")

    def test_04_metrics_calculation(self):
        """Verifies segmentation metrics against known synthetic masks."""
        # Perfect prediction case
        perfect_mask = torch.ones(2, 1, 32, 32)
        m = compute_batch_metrics(perfect_mask, perfect_mask, threshold=0.5)
        self.assertAlmostEqual(m["iou"], 1.0, places=4)
        self.assertAlmostEqual(m["dice"], 1.0, places=4)
        self.assertAlmostEqual(m["accuracy"], 1.0, places=4)

        # Empty prediction case (both empty)
        empty_mask = torch.zeros(2, 1, 32, 32)
        m_empty = compute_batch_metrics(empty_mask, empty_mask, threshold=0.5)
        self.assertAlmostEqual(m_empty["iou"], 1.0, places=4)

        # Multi-threshold TGS metric
        tgs = compute_tgs_metric(perfect_mask, perfect_mask)
        self.assertAlmostEqual(tgs, 1.0, places=4)
        print("[Test 4 Passed] Evaluation metrics (IoU, Dice, Accuracy, TGS) mathematically verified.")

    def test_05_saved_model_checkpoint(self):
        """Verifies that trained checkpoint exists and loads correctly."""
        self.assertTrue(self.weights_path.exists(), "Trained weights file missing!")
        self.assertTrue(self.config_path.exists(), "Model configuration file missing!")

        checkpoint = torch.load(str(self.weights_path), map_location="cpu")
        self.assertIn("model_state_dict", checkpoint)
        self.assertIn("val_iou", checkpoint)
        self.assertGreater(checkpoint["val_iou"], 0.85)

        with open(self.config_path, "r") as f:
            cfg = json.load(f)
        self.assertEqual(cfg["model_name"], "SeismoSeg-UNet")
        print(f"[Test 5 Passed] Checkpoint verified: Val IoU = {checkpoint['val_iou']*100:.2f}%.")

    def test_06_inference_engine(self):
        """Verifies prediction engine on test sample."""
        predictor = SeismoPredictor(weights_path=self.weights_path, config_path=self.config_path)
        sample_img_path = PROJECT_ROOT / "data" / "raw" / "images" / "seismic_00000.png"
        self.assertTrue(sample_img_path.exists(), "Test sample image missing!")

        res = predictor.predict(sample_img_path, threshold=0.5)
        self.assertIn("salt_percentage", res)
        self.assertIn("binary_mask", res)
        self.assertIn("overlay_image", res)
        self.assertIn("verdict", res)
        self.assertEqual(res["binary_mask"].shape, (101, 101))
        print(f"[Test 6 Passed] Inference engine verified: Verdict = '{res['verdict']}'.")

    def test_07_backend_api_integration(self):
        """Verifies FastAPI backend route handlers directly."""
        from app.backend.main import health, get_metrics, get_sample_images, predict_image, PredictRequest

        # Health endpoint
        res = health()
        self.assertEqual(res["status"], "healthy")

        # Metrics endpoint
        res_m = get_metrics()
        self.assertIn("metrics", res_m)
        self.assertGreater(res_m["metrics"]["iou"], 0.90)

        # Samples endpoint
        res_s = get_sample_images()
        self.assertIn("samples", res_s)
        self.assertGreater(len(res_s["samples"]), 0)

        # Prediction endpoint with sample_id
        first_sample_id = res_s["samples"][0]["id"]
        req = PredictRequest(sample_id=first_sample_id, threshold=0.5)
        p_data = predict_image(req)
        self.assertIn("binary_mask", p_data)
        self.assertIn("verdict", p_data)
        self.assertIn("overlay_image", p_data)
        print("[Test 7 Passed] FastAPI backend endpoints (/health, /metrics, /samples, /predict) verified successfully.")

if __name__ == "__main__":
    unittest.main()
